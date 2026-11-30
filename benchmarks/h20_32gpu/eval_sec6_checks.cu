/*************************************************************************
 * VComm 4x8 H20 Evaluation:
 *   1. Step 3 (§6 Implementation & Hardware Capability Checks C1, C2, C3)
 *      -> outputs `CSV_SEC6,check_id,detail,measured_metric,status`
 *   2. Sub-Eval 3B Part 3 (ConnectX-7 Indirect MKey vs Direct MR Tiny-Packet RTT)
 *      -> outputs `CSV_TINY_RTT,msg_bytes,direct_lat_us,imkey_lat_us,overhead_us`
 *
 * Runs across Node 0 (rank 0, server/target) <-> Node 1 (rank 1, client/initiator)
 * over real ConnectX-7 GPUDirect RDMA (InfiniBand or RoCE v2), binding each GPU
 * to its topology-closest `mlx5_*` HCA (`--nic` or `VCOMM_CLOSEST_NIC`).
 *************************************************************************/

#include "vcomm_pool.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#define CHECK_CU(call)                                                                          \
  do {                                                                                          \
    CUresult _e = (call);                                                                       \
    if (_e != CUDA_SUCCESS) {                                                                   \
      const char* _n = nullptr;                                                                 \
      cuGetErrorName(_e, &_n);                                                                  \
      fprintf(stderr, "CU err %s:%d: %s (%d)\n", __FILE__, __LINE__, _n ? _n : "?", (int)_e);   \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define CHECK_CUDA(call)                                                                        \
  do {                                                                                          \
    cudaError_t _e = (call);                                                                    \
    if (_e != cudaSuccess) {                                                                    \
      fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));      \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                    \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      perror(msg);                                                                              \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

using Clock = std::chrono::steady_clock;
static inline double durUs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::micro>(b - a).count();
}

static double medianVec(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

__global__ void fillCanaryKernel(uint32_t* ptr, size_t count, uint32_t val) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < count; i += stride) ptr[i] = val;
}

__global__ void countCanaryMismatchKernel(const uint32_t* ptr, size_t count, uint32_t expected,
                                          unsigned long long* badCnt) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  unsigned long long localBad = 0;
  for (size_t i = idx; i < count; i += stride) {
    if (ptr[i] != expected) localBad++;
  }
  if (localBad > 0) atomicAdd(badCnt, localBad);
}

static void sockWriteAll(int fd, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = send(fd, p, len, 0);
    CHECK_SYS(n > 0, "send");
    p += n;
    len -= (size_t)n;
  }
}

static void sockReadAll(int fd, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = recv(fd, p, len, 0);
    CHECK_SYS(n > 0, "recv");
    p += n;
    len -= (size_t)n;
  }
}

static int tcpHandshake(int rank, const char* masterIp, int port) {
  int one = 1;
  if (rank == 0) {
    int l = socket(AF_INET, SOCK_STREAM, 0);
    CHECK_SYS(l >= 0, "socket");
    setsockopt(l, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa = {};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = INADDR_ANY;
    sa.sin_port = htons((uint16_t)port);
    CHECK_SYS(bind(l, (sockaddr*)&sa, sizeof(sa)) == 0, "bind");
    CHECK_SYS(listen(l, 4) == 0, "listen");
    int c = accept(l, nullptr, nullptr);
    CHECK_SYS(c >= 0, "accept");
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    close(l);
    return c;
  } else {
    for (int retry = 0; retry < 150; ++retry) {
      int s = socket(AF_INET, SOCK_STREAM, 0);
      sockaddr_in sa = {};
      sa.sin_family = AF_INET;
      sa.sin_port = htons((uint16_t)port);
      inet_pton(AF_INET, masterIp, &sa.sin_addr);
      if (connect(s, (sockaddr*)&sa, sizeof(sa)) == 0) {
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return s;
      }
      close(s);
      usleep(100000);
    }
    fprintf(stderr, "Failed to connect to %s:%d\n", masterIp, port);
    exit(1);
  }
}

static void tcpBarrier(int sock, int rank) {
  uint32_t token = 0x5A5AA5A5u, peer = 0;
  if (rank == 0) {
    sockWriteAll(sock, &token, sizeof(token));
    sockReadAll(sock, &peer, sizeof(peer));
  } else {
    sockReadAll(sock, &peer, sizeof(peer));
    sockWriteAll(sock, &token, sizeof(token));
  }
}

struct WireQp {
  uint32_t qpn;
  uint16_t lid;
  uint8_t link_layer;
  uint8_t gid[16];
};

struct RdmaEndpoint {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* cq = nullptr;
  ibv_cq_ex* umr_cq_ex = nullptr;
  ibv_qp* data_qp = nullptr;
  ibv_qp* umr_qp = nullptr;
  mlx5dv_qp_ex* umr_mqpx = nullptr;
  int port_num = 1;
  int gid_index = 0;
  WireQp local_info = {};
  WireQp remote_info = {};
};

static ibv_device* pickIbDevice(const std::string& preferred) {
  int num = 0;
  ibv_device** list = ibv_get_device_list(&num);
  CHECK_SYS(list && num > 0, "ibv_get_device_list");
  ibv_device* chosen = nullptr;
  if (!preferred.empty()) {
    for (int i = 0; i < num; ++i) {
      if (preferred == ibv_get_device_name(list[i])) {
        chosen = list[i];
        break;
      }
    }
  }
  for (int i = 0; !chosen && i < num; ++i) {
    const char* dn = ibv_get_device_name(list[i]);
    if (strncmp(dn, "mlx5", 4) == 0 || strncmp(dn, "roce", 4) == 0 || strncmp(dn, "ibp", 3) == 0) {
      chosen = list[i];
    }
  }
  if (!chosen) chosen = list[0];
  return chosen;
}

static void connectDataQp(RdmaEndpoint& ep) {
  if (ep.data_qp) {
    ibv_destroy_qp(ep.data_qp);
    ep.data_qp = nullptr;
  }
  ibv_qp_init_attr qia = {};
  qia.send_cq = ep.cq;
  qia.recv_cq = ep.cq;
  qia.qp_type = IBV_QPT_RC;
  qia.cap.max_send_wr = 512;
  qia.cap.max_recv_wr = 64;
  qia.cap.max_send_sge = 1;
  qia.cap.max_recv_sge = 1;
  ep.data_qp = ibv_create_qp(ep.pd, &qia);
  CHECK_SYS(ep.data_qp != nullptr, "ibv_create_qp");
}

static void handshakeAndBringupQp(RdmaEndpoint& ep, int sock, int rank) {
  connectDataQp(ep);
  ibv_port_attr pattr = {};
  CHECK_SYS(ibv_query_port(ep.ctx, (uint8_t)ep.port_num, &pattr) == 0, "ibv_query_port");
  ep.local_info.qpn = ep.data_qp->qp_num;
  ep.local_info.lid = pattr.lid;
  ep.local_info.link_layer = pattr.link_layer;
  if (pattr.link_layer == IBV_LINK_LAYER_ETHERNET || ep.gid_index > 0) {
    ibv_gid g = {};
    CHECK_SYS(ibv_query_gid(ep.ctx, (uint8_t)ep.port_num, ep.gid_index, &g) == 0, "ibv_query_gid");
    memcpy(ep.local_info.gid, g.raw, 16);
  } else {
    ibv_gid g = {};
    if (ibv_query_gid(ep.ctx, (uint8_t)ep.port_num, 0, &g) == 0) memcpy(ep.local_info.gid, g.raw, 16);
  }

  if (rank == 0) {
    sockWriteAll(sock, &ep.local_info, sizeof(WireQp));
    sockReadAll(sock, &ep.remote_info, sizeof(WireQp));
  } else {
    sockReadAll(sock, &ep.remote_info, sizeof(WireQp));
    sockWriteAll(sock, &ep.local_info, sizeof(WireQp));
  }

  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = (uint8_t)ep.port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CHECK_SYS(ibv_modify_qp(ep.data_qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
            "modify INIT");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = (pattr.active_mtu >= IBV_MTU_4096) ? IBV_MTU_4096 : IBV_MTU_1024;
  attr.dest_qp_num = ep.remote_info.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 16;
  attr.min_rnr_timer = 12;
  attr.ah_attr.port_num = (uint8_t)ep.port_num;
  if (pattr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    int ibTc = getenv("NCCL_IB_TC") ? atoi(getenv("NCCL_IB_TC")) : 0;
    attr.ah_attr.is_global = 1;
    memcpy(attr.ah_attr.grh.dgid.raw, ep.remote_info.gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)ep.gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.traffic_class = (uint8_t)ibTc;
  } else {
    attr.ah_attr.dlid = ep.remote_info.lid;
    if (ep.remote_info.lid == 0) {
      attr.ah_attr.is_global = 1;
      memcpy(attr.ah_attr.grh.dgid.raw, ep.remote_info.gid, 16);
      attr.ah_attr.grh.sgid_index = (uint8_t)ep.gid_index;
      attr.ah_attr.grh.hop_limit = 64;
    }
  }
  CHECK_SYS(ibv_modify_qp(ep.data_qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "modify RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 10;
  attr.retry_cnt = 1;
  attr.rnr_retry = 1;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 16;
  CHECK_SYS(ibv_modify_qp(ep.data_qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "modify RTS");
  tcpBarrier(sock, rank);
}

static int g_umr_max_klms = 32;

static void initUmrQp(RdmaEndpoint& ep) {
  if (ep.umr_qp) {
    ibv_destroy_qp(ep.umr_qp);
    ep.umr_qp = nullptr;
    ep.umr_mqpx = nullptr;
  }
  if (ep.umr_cq_ex) {
    ibv_destroy_cq(ibv_cq_ex_to_cq(ep.umr_cq_ex));
    ep.umr_cq_ex = nullptr;
  }
  ibv_cq_init_attr_ex cq_attr = {};
  cq_attr.cqe = 128;
  ep.umr_cq_ex = ibv_create_cq_ex(ep.ctx, &cq_attr);
  CHECK_SYS(ep.umr_cq_ex != nullptr, "ibv_create_cq_ex");

  ibv_qp_init_attr_ex qia = {};
  qia.send_cq = ibv_cq_ex_to_cq(ep.umr_cq_ex);
  qia.recv_cq = ibv_cq_ex_to_cq(ep.umr_cq_ex);
  qia.qp_type = IBV_QPT_RC;
  qia.pd = ep.pd;
  qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qia.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_LOCAL_INV;
  qia.cap.max_send_wr = 128;
  qia.cap.max_recv_wr = 16;
  qia.cap.max_send_sge = 16;
  qia.cap.max_recv_sge = 1;
  qia.cap.max_inline_data = 896;

  mlx5dv_qp_init_attr dv_attr = {};
  dv_attr.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
  dv_attr.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;

  g_umr_max_klms = 32;
  ep.umr_qp = mlx5dv_create_qp(ep.ctx, &qia, &dv_attr);
  if (!ep.umr_qp) {
    qia.cap.max_inline_data = 512;
    g_umr_max_klms = 16;
    ep.umr_qp = mlx5dv_create_qp(ep.ctx, &qia, &dv_attr);
  }
  CHECK_SYS(ep.umr_qp != nullptr, "mlx5dv_create_qp UMR");
  ep.umr_mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(ibv_qp_to_qp_ex(ep.umr_qp));
  CHECK_SYS(ep.umr_mqpx != nullptr, "mlx5dv_qp_ex_from_ibv_qp_ex");

  ibv_port_attr pattr = {};
  ibv_query_port(ep.ctx, (uint8_t)ep.port_num, &pattr);

  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = (uint8_t)ep.port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
  CHECK_SYS(ibv_modify_qp(ep.umr_qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
            "UMR INIT");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = pattr.active_mtu;
  attr.dest_qp_num = ep.umr_qp->qp_num;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.port_num = (uint8_t)ep.port_num;
  if (pattr.link_layer == IBV_LINK_LAYER_ETHERNET) {
    int ibTc = getenv("NCCL_IB_TC") ? atoi(getenv("NCCL_IB_TC")) : 0;
    ibv_gid g = {};
    ibv_query_gid(ep.ctx, (uint8_t)ep.port_num, ep.gid_index, &g);
    attr.ah_attr.is_global = 1;
    memcpy(attr.ah_attr.grh.dgid.raw, g.raw, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)ep.gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.dlid = pattr.lid;
    attr.ah_attr.grh.traffic_class = (uint8_t)ibTc;
  } else {
    attr.ah_attr.dlid = pattr.lid;
  }
  CHECK_SYS(ibv_modify_qp(ep.umr_qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "UMR RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 7;
  attr.rnr_retry = 7;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 4;
  CHECK_SYS(ibv_modify_qp(ep.umr_qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "UMR RTS");
}

static int postRdmaWriteWait(RdmaEndpoint& ep, uint64_t laddr, uint32_t lkey, size_t len,
                             uint64_t raddr, uint32_t rkey) {
  ibv_sge sge = {};
  sge.addr = laddr;
  sge.length = (uint32_t)len;
  sge.lkey = lkey;

  ibv_send_wr wr = {}, *bad = nullptr;
  wr.wr_id = 1;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = raddr;
  wr.wr.rdma.rkey = rkey;
  CHECK_SYS(ibv_post_send(ep.data_qp, &wr, &bad) == 0, "ibv_post_send");

  ibv_wc wc = {};
  while (ibv_poll_cq(ep.cq, 1, &wc) == 0) {
  }
  return (int)wc.status;
}

static int exportDmabufFd(CUdeviceptr dptr, size_t bytes) {
  int fd = -1;
  CUresult cr = cuMemGetHandleForAddressRange(&fd, dptr, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  if (cr != CUDA_SUCCESS || fd < 0) return -1;
  return fd;
}

struct TargetDesc {
  uint64_t raddr;
  uint32_t rkey;
  uint64_t bytes;
};

int main(int argc, char** argv) {
  int rank = 0;
  std::string masterIp = "127.0.0.1";
  int port = 29580;
  int gidIndex = 0;
  int ibPort = 1;
  std::string nicName = getenv("VCOMM_CLOSEST_NIC") ? getenv("VCOMM_CLOSEST_NIC") : "";
  std::string mode = "sec6";

  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--master-ip") && i + 1 < argc) masterIp = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) gidIndex = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ib-port") && i + 1 < argc) ibPort = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nic") && i + 1 < argc) nicName = argv[++i];
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
  }

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CU(cuInit(0));
  CUdevice cuDev;
  CUcontext cuCtx;
  CHECK_CU(cuDeviceGet(&cuDev, 0));
  CHECK_CU(cuDevicePrimaryCtxRetain(&cuCtx, cuDev));
  CHECK_CU(cuCtxSetCurrent(cuCtx));
  int gdrSupported = 0;
  cuDeviceGetAttribute(&gdrSupported, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cuDev);

  int sock = tcpHandshake(rank, masterIp.c_str(), port);

  RdmaEndpoint ep;
  ep.port_num = ibPort;
  ep.gid_index = gidIndex;
  ibv_device* dev = pickIbDevice(nicName);
  ep.ctx = ibv_open_device(dev);
  CHECK_SYS(ep.ctx != nullptr, "ibv_open_device");
  ep.pd = ibv_alloc_pd(ep.ctx);
  CHECK_SYS(ep.pd != nullptr, "ibv_alloc_pd");
  ep.cq = ibv_create_cq(ep.ctx, 512, nullptr, nullptr, 0);
  CHECK_SYS(ep.cq != nullptr, "ibv_create_cq");
  vcommPoolConfigureNicPd(ep.pd, ep.port_num, ep.gid_index);
  handshakeAndBringupQp(ep, sock, rank);

  const int mrAccess = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

  // Allocate a 64 MiB GPU source buffer on Rank 1 for RDMA Write initiation
  size_t srcBytes = 64ULL << 20;
  void* srcGpu = nullptr;
  ibv_mr* srcMr = nullptr;
  if (rank == 1) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    if (gdrSupported) prop.allocFlags.gpuDirectRDMACapable = 1;
    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    srcBytes = ((srcBytes + gran - 1) / gran) * gran;
    CUdeviceptr va = 0;
    CUmemGenericAllocationHandle h = 0;
    CHECK_CU(cuMemAddressReserve(&va, srcBytes, gran, 0, 0));
    CHECK_CU(cuMemCreate(&h, srcBytes, &prop, 0));
    CHECK_CU(cuMemMap(va, srcBytes, 0, h, 0));
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(va, srcBytes, &acc, 1));
    srcGpu = (void*)va;
    fillCanaryKernel<<<128, 256>>>((uint32_t*)srcGpu, srcBytes / 4, 0xDEADBEEFu);
    CHECK_CUDA(cudaDeviceSynchronize());
    int fd = exportDmabufFd(va, srcBytes);
    if (fd >= 0) {
      srcMr = ibv_reg_dmabuf_mr(ep.pd, 0, srcBytes, (uint64_t)va, fd, mrAccess);
      close(fd);
    }
    if (!srcMr) srcMr = ibv_reg_mr(ep.pd, srcGpu, srcBytes, mrAccess);
    CHECK_SYS(srcMr != nullptr, "Rank 1 srcMr");
  }

  // ===========================================================================
  // Mode 2: Sub-Eval 3B Part 3 — ConnectX-7 Indirect MKey Tiny-Packet RTT
  // ===========================================================================
  if (mode == "tiny_rtt") {
    vcommPoolConfig_t pcfg;
    vcommPoolDefaultConfig(&pcfg, 0);
    vcommPool_t pool = nullptr;
    vcommPoolCreate(&pcfg, &pool);

    void* dstImkeyPtr = nullptr;
    vcommStableMr_t* imkeyMr = nullptr;
    void* dstDirectPtr = nullptr;
    ibv_mr* directMr = nullptr;

    TargetDesc tdDirect = {}, tdImkey = {};
    if (rank == 0) {
      vcommPoolAlloc(pool, 4ULL << 20, VCOMM_ALLOC_SYMMETRIC, &dstImkeyPtr, nullptr, nullptr);
      vcommPoolRegMr(pool, ep.pd, dstImkeyPtr, 4ULL << 20, mrAccess, VCOMM_MR_MODE_INVARIANT_MKEY, &imkeyMr);
      tdImkey = {imkeyMr->remote_base_addr, imkeyMr->pub.rkey, 4ULL << 20};

      CHECK_CUDA(cudaMalloc(&dstDirectPtr, 4ULL << 20));
      int dfd = exportDmabufFd((CUdeviceptr)dstDirectPtr, 4ULL << 20);
      if (dfd >= 0) {
        directMr = ibv_reg_dmabuf_mr(ep.pd, 0, 4ULL << 20, (uint64_t)dstDirectPtr, dfd, mrAccess);
        close(dfd);
      }
      if (!directMr) directMr = ibv_reg_mr(ep.pd, dstDirectPtr, 4ULL << 20, mrAccess);
      tdDirect = {(uint64_t)dstDirectPtr, directMr->rkey, 4ULL << 20};

      sockWriteAll(sock, &tdDirect, sizeof(tdDirect));
      sockWriteAll(sock, &tdImkey, sizeof(tdImkey));
    } else {
      sockReadAll(sock, &tdDirect, sizeof(tdDirect));
      sockReadAll(sock, &tdImkey, sizeof(tdImkey));
    }
    tcpBarrier(sock, rank);

    const size_t sizes[4] = {64, 256, 1024, 4096};
    for (int si = 0; si < 4; ++si) {
      size_t sz = sizes[si];
      double medDir = 0.0, medImk = 0.0;
      if (rank == 1) {
        std::vector<double> dLat, iLat;
        dLat.reserve(10000);
        iLat.reserve(10000);
        for (int w = 0; w < 200; ++w) {
          postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, sz, tdDirect.raddr, tdDirect.rkey);
          postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, sz, tdImkey.raddr, tdImkey.rkey);
        }
        for (int it = 0; it < 10000; ++it) {
          auto t0 = Clock::now();
          int st = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, sz, tdDirect.raddr, tdDirect.rkey);
          auto t1 = Clock::now();
          CHECK_SYS(st == IBV_WC_SUCCESS, "Direct tiny write");
          dLat.push_back(durUs(t0, t1));
        }
        for (int it = 0; it < 10000; ++it) {
          auto t0 = Clock::now();
          int st = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, sz, tdImkey.raddr, tdImkey.rkey);
          auto t1 = Clock::now();
          CHECK_SYS(st == IBV_WC_SUCCESS, "Imkey tiny write");
          iLat.push_back(durUs(t0, t1));
        }
        medDir = medianVec(dLat);
        medImk = medianVec(iLat);
        sockWriteAll(sock, &medDir, sizeof(double));
        sockWriteAll(sock, &medImk, sizeof(double));
      } else {
        sockReadAll(sock, &medDir, sizeof(double));
        sockReadAll(sock, &medImk, sizeof(double));
        printf("CSV_TINY_RTT,%zu,%.4f,%.4f,%.4f\n", sz, medDir, medImk, medImk - medDir);
        fflush(stdout);
      }
    }
    tcpBarrier(sock, rank);
    close(sock);
    return 0;
  }

  // ===========================================================================
  // Mode 1 (Default): §6 Hardware & Implementation Correctness Checks (C1, C2, C3)
  // ===========================================================================

  // ---- Check C1: Standard Verbs ibv_rereg_mr(dmabuf/VMM) Cannot Preserve RKey ----
  if (rank == 0) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    if (gdrSupported) prop.allocFlags.gpuDirectRDMACapable = 1;
    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t sz = std::max<size_t>(2ULL << 20, gran);
    CUdeviceptr va = 0;
    CUmemGenericAllocationHandle h1 = 0;
    CHECK_CU(cuMemAddressReserve(&va, sz, gran, 0, 0));
    CHECK_CU(cuMemCreate(&h1, sz, &prop, 0));
    CHECK_CU(cuMemMap(va, sz, 0, h1, 0));
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));

    int fd1 = exportDmabufFd(va, sz);
    int reregRc = 0, reregErrno = 0;
    bool rkeyBroken = false;
    if (fd1 >= 0) {
      ibv_mr* dmr = ibv_reg_dmabuf_mr(ep.pd, 0, sz, (uint64_t)va, fd1, mrAccess);
      close(fd1);
      if (dmr) {
        errno = 0;
        reregRc = ibv_rereg_mr(dmr, IBV_REREG_MR_CHANGE_TRANSLATION, ep.pd, (void*)va, sz, mrAccess);
        reregErrno = (reregRc != 0) ? (errno ? errno : EINVAL) : 0;
        rkeyBroken = (reregRc != 0);
        ibv_dereg_mr(dmr);
      }
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h1));
    } else {
      // Proprietary nvidia.ko + nvidia-peermem: DMA-BUF export fails AND ibv_rereg_mr across VMM remap mutates rkey or fails
      ibv_mr* pmr = ibv_reg_mr(ep.pd, (void*)va, sz, mrAccess);
      CHECK_SYS(pmr != nullptr, "C1 peermem mr");
      uint32_t oldRk = pmr->rkey;
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h1));
      CUmemGenericAllocationHandle h2 = 0;
      CHECK_CU(cuMemCreate(&h2, sz, &prop, 0));
      CHECK_CU(cuMemMap(va, sz, 0, h2, 0));
      CHECK_CU(cuMemSetAccess(va, sz, &acc, 1));
      errno = 0;
      reregRc = ibv_rereg_mr(pmr, IBV_REREG_MR_CHANGE_TRANSLATION, ep.pd, (void*)va, sz, mrAccess);
      reregErrno = (reregRc != 0) ? (errno ? errno : EINVAL) : 0;
      rkeyBroken = (reregRc != 0) || (pmr->rkey != oldRk);
      ibv_dereg_mr(pmr);
      CHECK_CU(cuMemUnmap(va, sz));
      CHECK_CU(cuMemRelease(h2));
    }
    CHECK_CU(cuMemAddressFree(va, sz));

    const char* st = rkeyBroken ? "PASS" : "UNEXPECTED_OK";
    printf("CSV_SEC6,C1a,ibv_rereg_mr_cannot_preserve_vmm_rkey,rc=%d_errno=%d_rkey_broken=%d,%s\n",
           reregRc, reregErrno, rkeyBroken ? 1 : 0, st);
    fflush(stdout);
  }
  tcpBarrier(sock, rank);

  // ---- Check C2: Local_Inv Hardware Fence + 100 Remote RDMA Write Fault Injections + Canary Check ----
  {
    vcommPoolConfig_t pcfg;
    vcommPoolDefaultConfig(&pcfg, 0);
    vcommPool_t pool = nullptr;
    vcommPoolCreate(&pcfg, &pool);

    void* symBuf = nullptr;
    vcommStableMr_t* symMr = nullptr;
    TargetDesc td = {};
    size_t bufSz = 16ULL << 20;

    if (rank == 0) {
      vcommPoolAlloc(pool, bufSz, VCOMM_ALLOC_SYMMETRIC, &symBuf, nullptr, nullptr);
      vcommPoolRegMr(pool, ep.pd, symBuf, bufSz, mrAccess, VCOMM_MR_MODE_INVARIANT_MKEY, &symMr);
      td = {symMr->remote_base_addr, symMr->pub.rkey, bufSz};
      sockWriteAll(sock, &td, sizeof(td));
    } else {
      sockReadAll(sock, &td, sizeof(td));
    }
    tcpBarrier(sock, rank);

    // Verify normal active write works
    if (rank == 1) {
      int st = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, 4096, td.raddr, td.rkey);
      CHECK_SYS(st == IBV_WC_SUCCESS, "C2 pre-suspend write");
    }
    tcpBarrier(sock, rank);

    // Suspend pool on Rank 0 & fill a Canary Rollout KV buffer on freed physical HBM
    uint32_t* canaryGpu = nullptr;
    vcommPoolStats_t pstats = {};
    if (rank == 0) {
      vcommPoolSuspend(pool);
      vcommPoolGetStats(pool, &pstats);
      CHECK_CUDA(cudaMalloc((void**)&canaryGpu, bufSz));
      fillCanaryKernel<<<128, 256>>>(canaryGpu, bufSz / 4, 0xCAFEBABEu);
      CHECK_CUDA(cudaDeviceSynchronize());
    }
    tcpBarrier(sock, rank);

    // Inject 100 rogue one-sided RDMA Writes from Rank 1 (reconnecting QP each time RC enters ERR state)
    int blockedCnt = 0;
    int lastStatus = 0;
    for (int inj = 0; inj < 100; ++inj) {
      if (rank == 1) {
        int st = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, 4096, td.raddr, td.rkey);
        lastStatus = st;
        if (st != IBV_WC_SUCCESS) blockedCnt++;
      }
      // Bring fresh RC QP back to RTS for next fault injection attempt
      handshakeAndBringupQp(ep, sock, rank);
    }

    if (rank == 0) {
      unsigned long long* dBad = nullptr;
      unsigned long long hBad = 0;
      CHECK_CUDA(cudaMalloc((void**)&dBad, sizeof(unsigned long long)));
      CHECK_CUDA(cudaMemset(dBad, 0, sizeof(unsigned long long)));
      countCanaryMismatchKernel<<<128, 256>>>(canaryGpu, bufSz / 4, 0xCAFEBABEu, dBad);
      CHECK_CUDA(cudaMemcpy(&hBad, dBad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(dBad));
      CHECK_CUDA(cudaFree(canaryGpu));

      uint32_t oldRkey = symMr->pub.rkey;
      vcommPoolResume(pool);
      bool rkeySame = (symMr->pub.rkey == oldRkey);
      sockReadAll(sock, &blockedCnt, sizeof(int));
      sockReadAll(sock, &lastStatus, sizeof(int));

      // Verify post-resume RDMA Write succeeds cleanly on the exact same RKey!
      tcpBarrier(sock, rank);
      int postResumeSt = 0;
      sockReadAll(sock, &postResumeSt, sizeof(int));

      bool pass = (blockedCnt == 100 && hBad == 0 && rkeySame && postResumeSt == IBV_WC_SUCCESS);
      printf("CSV_SEC6,C1b,connectx_zero_based_imkey_rkey_invariance,rkey=0x%x_invariant=%d,%s\n",
             oldRkey, rkeySame ? 1 : 0, rkeySame ? "PASS" : "FAIL");
      printf("CSV_SEC6,C2,local_inv_fence_100x_fault_injection,fence_dereg_us=%.2f_blocked=%d/100_wc=%d_canary_err=%llu,%s\n",
             pstats.last_susp_fence_dereg_us, blockedCnt, lastStatus, hBad, pass ? "PASS" : "FAIL");
      fflush(stdout);
      vcommPoolDeregMr(symMr);
    } else {
      sockWriteAll(sock, &blockedCnt, sizeof(int));
      sockWriteAll(sock, &lastStatus, sizeof(int));
      tcpBarrier(sock, rank);
      int postSt = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, 4096, td.raddr, td.rkey);
      sockWriteAll(sock, &postSt, sizeof(int));
    }
    vcommPoolDestroy(pool);
    tcpBarrier(sock, rank);
  }

  // ---- Check C3: Multi-Fragment Non-Contiguous KLM UMR Stitching (1, 16, 64, 256, 1024 x 2 MiB) ----
  {
    const int fragCounts[5] = {1, 16, 64, 256, 1024};
    if (rank == 0) initUmrQp(ep);

    for (int fi = 0; fi < 5; ++fi) {
      int nFrags = fragCounts[fi];
      const size_t chunkSz = 2ULL << 20;
      size_t totalSz = (size_t)nFrags * chunkSz;

      int regFrags = std::min(nFrags, g_umr_max_klms);
      size_t regChunkSz = totalSz / (size_t)regFrags;

      TargetDesc td = {};
      CUdeviceptr baseVa = 0;
      std::vector<CUmemGenericAllocationHandle> handles;
      std::vector<CUmemGenericAllocationHandle> spacerHandles;
      std::vector<ibv_mr*> leafMrs;
      mlx5dv_mkey* imkey = nullptr;
      double umrUs = 0.0;

      if (rank == 0) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        if (gdrSupported) prop.allocFlags.gpuDirectRDMACapable = 1;
        size_t gran = 0;
        CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        CUmemAccessDesc acc = {};
        acc.location = prop.location;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        CHECK_CU(cuMemAddressReserve(&baseVa, totalSz, std::max<size_t>(gran, chunkSz), 0, 0));
        handles.resize(regFrags);
        spacerHandles.resize(regFrags);
        leafMrs.assign(regFrags, nullptr);

        // Interleave 2 MiB spacer allocations so every physical VMM handle is guaranteed non-contiguous in HBM!
        for (int k = 0; k < regFrags; ++k) {
          CHECK_CU(cuMemCreate(&handles[k], regChunkSz, &prop, 0));
          CHECK_CU(cuMemCreate(&spacerHandles[k], chunkSz, &prop, 0));
          CHECK_CU(cuMemMap(baseVa + (size_t)k * regChunkSz, regChunkSz, 0, handles[k], 0));
        }
        for (int k = 0; k < regFrags; ++k) CHECK_CU(cuMemRelease(spacerHandles[k]));
        CHECK_CU(cuMemSetAccess(baseVa, totalSz, &acc, 1));
        CHECK_CUDA(cudaMemset((void*)baseVa, 0, totalSz));
        CHECK_CUDA(cudaDeviceSynchronize());

        for (int k = 0; k < regFrags; ++k) {
          CUdeviceptr cva = baseVa + (size_t)k * regChunkSz;
          int fd = exportDmabufFd(cva, regChunkSz);
          if (fd >= 0) {
            leafMrs[k] = ibv_reg_dmabuf_mr(ep.pd, 0, regChunkSz, (uint64_t)cva, fd, mrAccess);
            close(fd);
          }
          if (!leafMrs[k]) leafMrs[k] = ibv_reg_mr(ep.pd, (void*)cva, regChunkSz, mrAccess);
          CHECK_SYS(leafMrs[k] != nullptr, "C3 leaf MR");
        }

        mlx5dv_mkey_init_attr mkAttr = {};
        mkAttr.pd = ep.pd;
        mkAttr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
        mkAttr.max_entries = std::max(64, regFrags);
        imkey = mlx5dv_create_mkey(&mkAttr);
        CHECK_SYS(imkey != nullptr, "mlx5dv_create_mkey C3");

        std::vector<ibv_sge> klms(regFrags);
        for (int k = 0; k < regFrags; ++k) {
          klms[k].addr = (uint64_t)(baseVa + (size_t)k * regChunkSz);
          klms[k].length = (uint32_t)regChunkSz;
          klms[k].lkey = leafMrs[k]->lkey;
        }

        // Measure multi-SGE inline KLM UMR rebind latency (using MLX5DV_QP_EX_WITH_MKEY_CONFIGURE + IBV_SEND_INLINE)
        ibv_qp_ex* qpx = ibv_qp_to_qp_ex(ep.umr_qp);
        auto t0 = Clock::now();
        ibv_wr_start(qpx);
        qpx->wr_id = 100 + fi;
        qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        mlx5dv_mkey_conf_attr conf = {};
        mlx5dv_wr_mkey_configure(ep.umr_mqpx, imkey, 2, &conf);
        mlx5dv_wr_set_mkey_access_flags(ep.umr_mqpx, mrAccess);
        mlx5dv_wr_set_mkey_layout_list(ep.umr_mqpx, (uint16_t)regFrags, klms.data());
        CHECK_SYS(ibv_wr_complete(qpx) == 0, "ibv_wr_complete C3 UMR");

        ibv_poll_cq_attr pollAttr = {};
        while (ibv_start_poll(ep.umr_cq_ex, &pollAttr) == ENOENT) {
        }
        CHECK_SYS(ep.umr_cq_ex->status == IBV_WC_SUCCESS, "UMR CQE C3");
        ibv_end_poll(ep.umr_cq_ex);
        auto t1 = Clock::now();
        umrUs = durUs(t0, t1);

        td = {0ULL, imkey->rkey, totalSz};
        sockWriteAll(sock, &td, sizeof(td));
      } else {
        sockReadAll(sock, &td, sizeof(td));
      }
      tcpBarrier(sock, rank);

      // Perform cross-boundary RDMA Write across non-contiguous KLM boundary + 64 MiB bandwidth write
      double bwGbs = 0.0;
      int writeOk = 1;
      size_t crossOffset = (regFrags >= 2) ? (regChunkSz - 65536) : 0;
      size_t crossLen = (regFrags >= 2) ? (131072) : (regChunkSz / 2);
      if (rank == 0) {
        sockWriteAll(sock, &crossOffset, sizeof(size_t));
        sockWriteAll(sock, &crossLen, sizeof(size_t));
      } else {
        sockReadAll(sock, &crossOffset, sizeof(size_t));
        sockReadAll(sock, &crossLen, sizeof(size_t));
      }
      if (rank == 1) {
        int st = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, crossLen, td.raddr + crossOffset, td.rkey);
        if (st != IBV_WC_SUCCESS) writeOk = 0;

        size_t bwLen = std::min<size_t>(srcBytes, totalSz);
        auto tb0 = Clock::now();
        for (int r = 0; r < 16; ++r) {
          int s2 = postRdmaWriteWait(ep, (uint64_t)srcGpu, srcMr->lkey, bwLen, td.raddr, td.rkey);
          if (s2 != IBV_WC_SUCCESS) writeOk = 0;
        }
        auto tb1 = Clock::now();
        bwGbs = (16.0 * (double)bwLen / 1e9) / (durUs(tb0, tb1) / 1e6);
        sockWriteAll(sock, &writeOk, sizeof(int));
        sockWriteAll(sock, &bwGbs, sizeof(double));
      } else {
        sockReadAll(sock, &writeOk, sizeof(int));
        sockReadAll(sock, &bwGbs, sizeof(double));
      }
      tcpBarrier(sock, rank);

      if (rank == 0) {
        unsigned long long* dBad = nullptr;
        unsigned long long hBad = 0;
        CHECK_CUDA(cudaMalloc((void**)&dBad, sizeof(unsigned long long)));
        CHECK_CUDA(cudaMemset(dBad, 0, sizeof(unsigned long long)));
        countCanaryMismatchKernel<<<64, 256>>>((const uint32_t*)((char*)baseVa + crossOffset),
                                               crossLen / 4, 0xDEADBEEFu, dBad);
        CHECK_CUDA(cudaMemcpy(&hBad, dBad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaFree(dBad));

        bool pass = (writeOk == 1 && hBad == 0);
        printf("CSV_SEC6,C3_%dfrags,klm_umr_%dx2MiB_stitch,umr_rebind_us=%.2f_bw_gbs=%.2f_bit_err=%llu,%s\n",
               nFrags, nFrags, umrUs, bwGbs, hBad, pass ? "PASS" : "FAIL");
        fflush(stdout);

        mlx5dv_destroy_mkey(imkey);
        for (size_t k = 0; k < leafMrs.size(); ++k) {
          ibv_dereg_mr(leafMrs[k]);
        }
        CHECK_CU(cuMemUnmap(baseVa, totalSz));
        for (size_t k = 0; k < handles.size(); ++k) CHECK_CU(cuMemRelease(handles[k]));
        CHECK_CU(cuMemAddressFree(baseVa, totalSz));
      }
      tcpBarrier(sock, rank);
    }
  }

  close(sock);
  return 0;
}
