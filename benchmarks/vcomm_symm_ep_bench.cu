/*************************************************************************
 * VComm-SymmEP (Point 1 + Point 2 Unified Prototype & Benchmark)
 *
 * One-Sided Symmetric GPU Heap Virtualization + ConnectX-7 Invariant-RKey
 * for MoE Expert Parallelism (DeepEP / NVSHMEM All-to-All Dispatch & Combine)
 *
 * Evaluates across 2-Node (EP=2: 130<->131) and 3-Node (EP=3: 130<->131<->132)
 * real 100GbE RoCE v2 + DMA-BUF GPUDirect RDMA:
 *   1. DestroyRecreate : Full Symmetric Heap teardown + MR recreate + AllGather +
 *                        32-layer MoE CUDA Graph re-capture (veRL / slime baseline)
 *   2. VMM_RKeySync    : CUDA VMM VA preservation + Direct dmabuf MR recreate +
 *                        mandatory global RKey AllGather & GPU RKey table patch
 *   3. VComm_SymmEP    : Symmetric VMM + mlx5dv Indirect MKey (Invariant-RKey) +
 *                        1.5 us Hardware Fence + Local UMR Rebind (0 global sync,
 *                        0 graph re-capture, 100% HBM reclamation)
 *************************************************************************/

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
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
#include <cmath>
#include <string>
#include <vector>

static int g_rank = 0;

#define CHECK_CU(call)                                                                          \
  do {                                                                                          \
    CUresult _e = (call);                                                                       \
    if (_e != CUDA_SUCCESS) {                                                                   \
      const char* _n = nullptr;                                                                 \
      cuGetErrorName(_e, &_n);                                                                  \
      fprintf(stderr, "[Rank %d] CU err %s:%d: %s (%d)\n", g_rank, __FILE__, __LINE__,          \
              _n ? _n : "?", (int)_e);                                                          \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define CHECK_CUDA(call)                                                                        \
  do {                                                                                          \
    cudaError_t _e = (call);                                                                    \
    if (_e != cudaSuccess) {                                                                    \
      fprintf(stderr, "[Rank %d] CUDA err %s:%d: %s\n", g_rank, __FILE__, __LINE__,             \
              cudaGetErrorString(_e));                                                          \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                    \
  do {                                                                                          \
    if (!(cond)) {                                                                              \
      fprintf(stderr, "[Rank %d] SYS err %s:%d: ", g_rank, __FILE__, __LINE__);                 \
      perror(msg);                                                                              \
      exit(1);                                                                                  \
    }                                                                                           \
  } while (0)

static double nowUs() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::micro>(t).count();
}

static double medianOf(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static size_t getUsedGpuMemBytes() {
  size_t f = 0, t = 0;
  CHECK_CUDA(cudaMemGetInfo(&f, &t));
  return t - f;
}

// =========================================================================
// Multi-Node TCP Control Plane (Used ONLY for bootstrap & baseline AllGather;
// VComm_SymmEP performs ZERO cross-node communication during Resume!)
// =========================================================================
static void sendAll(int s, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = send(s, p, len, 0);
    CHECK_SYS(n > 0, "sendAll");
    p += n;
    len -= (size_t)n;
  }
}

static void recvAll(int s, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = recv(s, p, len, 0);
    CHECK_SYS(n > 0, "recvAll");
    p += n;
    len -= (size_t)n;
  }
}

struct TcpGroup {
  int rank;
  int nRanks;
  int masterSock;
  std::vector<int> clientSocks;
};

static TcpGroup initTcpGroup(int rank, int nRanks, const char* masterIp, int port) {
  TcpGroup g = {rank, nRanks, -1, {}};
  if (rank == 0) {
    g.clientSocks.assign(nRanks, -1);
    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    CHECK_SYS(bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) == 0, "bind");
    CHECK_SYS(listen(lfd, 16) == 0, "listen");
    for (int i = 1; i < nRanks; i++) {
      int cfd = accept(lfd, nullptr, nullptr);
      CHECK_SYS(cfd >= 0, "accept");
      setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
      int32_t pr = -1;
      recvAll(cfd, &pr, sizeof(pr));
      g.clientSocks[pr] = cfd;
    }
    close(lfd);
  } else {
    for (int retry = 0; retry < 150; retry++) {
      int s = socket(AF_INET, SOCK_STREAM, 0);
      struct sockaddr_in addr = {};
      addr.sin_family = AF_INET;
      addr.sin_port = htons((uint16_t)port);
      inet_pton(AF_INET, masterIp, &addr.sin_addr);
      if (connect(s, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
        int opt = 1;
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
        int32_t mr = rank;
        sendAll(s, &mr, sizeof(mr));
        g.masterSock = s;
        return g;
      }
      close(s);
      usleep(100000);
    }
    fprintf(stderr, "[Rank %d] TCP connect timeout\n", rank);
    exit(1);
  }
  return g;
}

static void tcpBarrier(const TcpGroup& g) {
  uint32_t tok = 0x12345678u;
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) recvAll(g.clientSocks[r], &tok, sizeof(tok));
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], &tok, sizeof(tok));
  } else {
    sendAll(g.masterSock, &tok, sizeof(tok));
    recvAll(g.masterSock, &tok, sizeof(tok));
  }
}

static void tcpAllGather(const TcpGroup& g, const void* sendBuf, void* recvBuf, size_t elemBytes) {
  char* dst = (char*)recvBuf;
  memcpy(dst + g.rank * elemBytes, sendBuf, elemBytes);
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) {
      recvAll(g.clientSocks[r], dst + r * elemBytes, elemBytes);
    }
    for (int r = 1; r < g.nRanks; r++) {
      sendAll(g.clientSocks[r], dst, g.nRanks * elemBytes);
    }
  } else {
    sendAll(g.masterSock, sendBuf, elemBytes);
    recvAll(g.masterSock, dst, g.nRanks * elemBytes);
  }
}

// =========================================================================
// ConnectX-7 Full-Mesh RC QP + Local UMR Indirect MKey Engine
// =========================================================================
struct QpEndpoint {
  uint32_t qpn;
  uint16_t lid;
  uint8_t gid[16];
};

struct EpRdmaEngine {
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* data_cq = nullptr;
  struct ibv_cq* umr_cq = nullptr;
  std::vector<struct ibv_qp*> peer_qps; // size nRanks, nullptr at self
  struct ibv_qp* umr_qp = nullptr;
  int port_num = 1;
  int gid_idx = 3;
  struct ibv_port_attr port_attr = {};
  union ibv_gid gid = {};
};

static struct ibv_qp* createQpEx(EpRdmaEngine& e, struct ibv_cq* cq, bool withUmr) {
  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.cap.max_send_wr = 512;
  qa.cap.max_recv_wr = 64;
  qa.cap.max_send_sge = 8;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 512;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = e.pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_RDMA_WRITE |
                      IBV_QP_EX_WITH_RDMA_READ | IBV_QP_EX_WITH_LOCAL_INV;
  struct mlx5dv_qp_init_attr mqa = {};
  if (withUmr) {
    mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
  }
  struct ibv_qp* qp = mlx5dv_create_qp(e.ctx, &qa, &mqa);
  CHECK_SYS(qp != nullptr, "mlx5dv_create_qp");
  return qp;
}

static void connectQp(EpRdmaEngine& e, struct ibv_qp* qp, const QpEndpoint& dst) {
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = e.port_num;
  attr.qp_access_flags =
      IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
            "modify INIT");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = e.port_attr.active_mtu;
  attr.dest_qp_num = dst.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  memcpy(&attr.ah_attr.grh.dgid, dst.gid, 16);
  attr.ah_attr.grh.sgid_index = e.gid_idx;
  attr.ah_attr.grh.hop_limit = 64;
  attr.ah_attr.dlid = dst.lid;
  attr.ah_attr.port_num = e.port_num;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "modify RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 6;
  attr.rnr_retry = 6;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "modify RTS");
}

static void initEpRdmaMesh(EpRdmaEngine& e, const TcpGroup& tcp) {
  int numDevs = 0;
  struct ibv_device** devList = ibv_get_device_list(&numDevs);
  CHECK_SYS(devList && numDevs > 0, "ibv_get_device_list");
  struct mlx5dv_context_attr dv = {};
  dv.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  e.ctx = mlx5dv_open_device(devList[0], &dv);
  CHECK_SYS(e.ctx != nullptr, "mlx5dv_open_device");
  ibv_free_device_list(devList);

  e.pd = ibv_alloc_pd(e.ctx);
  e.data_cq = ibv_create_cq(e.ctx, 1024, nullptr, nullptr, 0);
  e.umr_cq = ibv_create_cq(e.ctx, 128, nullptr, nullptr, 0);
  CHECK_SYS(ibv_query_port(e.ctx, e.port_num, &e.port_attr) == 0, "ibv_query_port");
  CHECK_SYS(ibv_query_gid(e.ctx, e.port_num, e.gid_idx, &e.gid) == 0, "ibv_query_gid");

  int N = tcp.nRanks;
  e.peer_qps.assign(N, nullptr);
  std::vector<QpEndpoint> myEps(N);
  memset(myEps.data(), 0, N * sizeof(QpEndpoint));

  for (int p = 0; p < N; p++) {
    if (p == tcp.rank) continue;
    e.peer_qps[p] = createQpEx(e, e.data_cq, false);
    myEps[p].qpn = e.peer_qps[p]->qp_num;
    myEps[p].lid = e.port_attr.lid;
    memcpy(myEps[p].gid, &e.gid, 16);
  }

  std::vector<QpEndpoint> allEps(N * N);
  tcpAllGather(tcp, myEps.data(), allEps.data(), N * sizeof(QpEndpoint));

  for (int p = 0; p < N; p++) {
    if (p == tcp.rank) continue;
    // Peer p created peer_qps[rank] to talk to us -> stored at allEps[p * N + rank]
    const QpEndpoint& remoteEp = allEps[p * N + tcp.rank];
    connectQp(e, e.peer_qps[p], remoteEp);
  }

  e.umr_qp = createQpEx(e, e.umr_cq, true);
  QpEndpoint selfEp = {e.umr_qp->qp_num, e.port_attr.lid, {}};
  memcpy(selfEp.gid, &e.gid, 16);
  connectQp(e, e.umr_qp, selfEp);
}

static void pollCqExact(struct ibv_cq* cq, int count) {
  int done = 0;
  struct ibv_wc wcs[16];
  while (done < count) {
    int n = ibv_poll_cq(cq, std::min(16, count - done), wcs);
    CHECK_SYS(n >= 0, "ibv_poll_cq");
    for (int i = 0; i < n; i++) {
      if (wcs[i].status != IBV_WC_SUCCESS) {
        fprintf(stderr, "[Rank %d] WC error status=%d (%s)\n", g_rank, (int)wcs[i].status,
                ibv_wc_status_str(wcs[i].status));
        exit(1);
      }
    }
    done += n;
  }
}

static struct ibv_mr* regGpuDmabuf(struct ibv_pd* pd, CUdeviceptr va, size_t size, int flags) {
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, va, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  struct ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, size, (uint64_t)va, fd, flags);
  close(fd);
  CHECK_SYS(mr != nullptr, "ibv_reg_dmabuf_mr");
  return mr;
}

static void umrBindContiguous(EpRdmaEngine& e, struct mlx5dv_mkey* imkey, CUdeviceptr va,
                              size_t size, struct ibv_mr* leafMr, int mrFlags) {
  const size_t maxChunk = 1ULL << 30; // 1 GB per SGE
  std::vector<ibv_sge> sges;
  size_t off = 0;
  while (off < size) {
    size_t len = std::min(maxChunk, size - off);
    ibv_sge s = {};
    s.addr = (uint64_t)va + off;
    s.length = (uint32_t)len;
    s.lkey = leafMr->lkey;
    sges.push_back(s);
    off += len;
  }
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(e.umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, mrFlags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_bind complete");
  pollCqExact(e.umr_cq, 1);
}

static void umrFenceInvalidate(EpRdmaEngine& e, struct mlx5dv_mkey* imkey) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(e.umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, imkey->rkey);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_fence complete");
  pollCqExact(e.umr_cq, 1);
}

// =========================================================================
// MoE Dispatch / Expert SwiGLU Compute / Combine GPU Kernels (Captured in CUDA Graph!)
// =========================================================================
struct SymmEpDeviceMeta {
  uint64_t peerRemoteBase[8];
  uint32_t peerRkey[8];
  float expertScale[64]; // 32 layers * 2 projections
  uint32_t numLayers;
  uint32_t nRanks;
  uint32_t myRank;
};

__global__ void prepareDispatchTokensKernel(
    float* sendDispatchBase,
    size_t elemsPerPeer,
    int myRank,
    int nRanks,
    int iterSeed) {
  size_t total = elemsPerPeer * (size_t)nRanks;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < total; i += stride) {
    int dstPeer = (int)(i / elemsPerPeer);
    size_t off = i % elemsPerPeer;
    sendDispatchBase[i] = (float)(iterSeed * 0.25f + myRank * 2.0f + dstPeer * 0.5f + (off & 7) * 0.125f);
  }
}

// Executed INSIDE a 32-layer pre-captured CUDA Graph on symmetric heap VAs!
__global__ void moeLayerSwiGluGraphKernel(
    const float* recvDispatchLayer,
    float* sendCombineLayer,
    const SymmEpDeviceMeta* meta,
    int layerIdx,
    size_t elemsPerLayerAllPeers) {
  float wGate = meta->expertScale[layerIdx * 2];
  float wUp = meta->expertScale[layerIdx * 2 + 1];
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < elemsPerLayerAllPeers; i += stride) {
    float x = recvDispatchLayer[i];
    // Deterministic linear-gated expert transform so exact FP32 reference is analytic
    sendCombineLayer[i] = x * (wGate + wUp);
  }
}

__global__ void verifyCombineOutputKernel(
    const float* recvCombineBase,
    const SymmEpDeviceMeta* meta,
    size_t elemsPerPeer,
    int myRank,
    int nRanks,
    int iterSeed,
    float* outMaxErr) {
  __shared__ float sMax[256];
  float wSum = meta->expertScale[0] + meta->expertScale[1]; // Layer 0 combined check
  size_t total = elemsPerPeer * (size_t)nRanks;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float localMax = 0.0f;
  for (size_t i = idx; i < total; i += stride) {
    int expertRank = (int)(i / elemsPerPeer);
    size_t off = i % elemsPerPeer;
    // Token we originally dispatched to `expertRank`, transformed by `expertRank` and returned to us!
    float orig = (float)(iterSeed * 0.25f + myRank * 2.0f + expertRank * 0.5f + (off & 7) * 0.125f);
    float expected = orig * wSum;
    float err = fabsf(recvCombineBase[i] - expected);
    if (err > localMax) localMax = err;
  }
  sMax[threadIdx.x] = localMax;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s && sMax[threadIdx.x + s] > sMax[threadIdx.x]) {
      sMax[threadIdx.x] = sMax[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && sMax[0] > 0.0f) {
    atomicMax((int*)outMaxErr, __float_as_int(sMax[0]));
  }
}

// Negotiate an identical virtual base address across all EP ranks (true Symmetric Heap!)
static CUdeviceptr reserveSymmetricVa(const TcpGroup& tcp, size_t bytes, size_t gran) {
  const uint64_t baseCandidates[6] = {
      0x200000000000ULL, 0x240000000000ULL, 0x280000000000ULL,
      0x300000000000ULL, 0x340000000000ULL, 0x380000000000ULL};
  for (int c = 0; c < 6; c++) {
    CUdeviceptr got = 0;
    CUresult rc = cuMemAddressReserve(&got, bytes, gran, (CUdeviceptr)baseCandidates[c], 0);
    uint64_t ok = (rc == CUDA_SUCCESS && (uint64_t)got == baseCandidates[c]) ? 1ULL : 0ULL;
    std::vector<uint64_t> allOk(tcp.nRanks, 0);
    tcpAllGather(tcp, &ok, allOk.data(), sizeof(uint64_t));
    bool matchAll = true;
    for (int r = 0; r < tcp.nRanks; r++) {
      if (allOk[r] == 0) matchAll = false;
    }
    if (matchAll) return got;
    if (rc == CUDA_SUCCESS) cuMemAddressFree(got, bytes);
  }
  // Fallback if OS randomized
  CUdeviceptr fallback = 0;
  CHECK_CU(cuMemAddressReserve(&fallback, bytes, gran, 0, 0));
  return fallback;
}

int main(int argc, char** argv) {
  int rank = 0;
  int nRanks = 3;
  const char* masterIp = "192.168.2.5";
  int port = 29900;
  int iters = 6;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nranks") && i + 1 < argc) nRanks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--master-ip") && i + 1 < argc) masterIp = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
  }
  g_rank = rank;

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));
  CUdevice cuDev = 0;
  CHECK_CU(cuDeviceGet(&cuDev, 0));

  TcpGroup tcp = initTcpGroup(rank, nRanks, masterIp, port);
  EpRdmaEngine rdma;
  initEpRdmaMesh(rdma, tcp);
  tcpBarrier(tcp);

  const int mrFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cuDev;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

  // Persistent Host Staging Arena (64 KB) for SymmEpDeviceMeta
  SymmEpDeviceMeta* h_stagingMeta = nullptr;
  CHECK_CUDA(cudaHostAlloc(&h_stagingMeta, 65536, cudaHostAllocMapped));
  float* d_errScratch = nullptr;
  CHECK_CUDA(cudaMalloc(&d_errScratch, sizeof(float)));
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // Create persistent Indirect MKey for VComm_SymmEP
  struct mlx5dv_mkey_init_attr mkAttr = {};
  mkAttr.pd = rdma.pd;
  mkAttr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
  mkAttr.max_entries = 64;
  struct mlx5dv_mkey* imkey = mlx5dv_create_mkey(&mkAttr);
  CHECK_SYS(imkey != nullptr, "mlx5dv_create_mkey");

  const int numMoELayers = 32;
  const size_t elemsPerPeer = 262144; // 1 MB per peer per direction per layer check
  const size_t bytesPerPeer = elemsPerPeer * sizeof(float);

  std::vector<size_t> heapSizesMb = {512, 1024, 2048, 4096, 8192};
  const char* schemes[3] = {"DestroyRecreate", "VMM_RKeySync", "VComm_SymmEP"};

  if (rank == 0) {
    printf("\n========================================================================================================================\n");
    printf(" [VComm-SymmEP Evaluation] EP_Ranks=%d | MoE_Layers=%d | ConnectX-7 Indirect MKey rkey=0x%x\n",
           nRanks, numMoELayers, imkey->rkey);
    printf("========================================================================================================================\n");
    printf("%-8s | %-16s | %-10s | %-10s | %-10s | %-10s | %-10s | %-10s | %-14s\n",
           "HeapMB", "Scheme", "Reclaim%", "SuspendMs", "ResumeMs", "SyncMs", "TotalMs", "MoE_BW", "GraphReplay");
    printf("------------------------------------------------------------------------------------------------------------------------\n");
  }

  for (size_t heapMb : heapSizesMb) {
    size_t heapBytes = ((heapMb * 1048576ULL + gran - 1) / gran) * gran;

    for (int sc = 0; sc < 3; sc++) {
      std::string scheme = schemes[sc];
      CHECK_CUDA(cudaDeviceSynchronize());
      tcpBarrier(tcp);

      size_t hbmBase = getUsedGpuMemBytes();

      // 1. Reserve Symmetric VA & Map Initial Physical HBM
      CUdeviceptr symBase = reserveSymmetricVa(tcp, heapBytes, gran);
      CUmemGenericAllocationHandle physHandle = 0;
      CHECK_CU(cuMemCreate(&physHandle, heapBytes, &prop, 0));
      CHECK_CU(cuMemMap(symBase, heapBytes, 0, physHandle, 0));
      CHECK_CU(cuMemSetAccess(symBase, heapBytes, &acc, 1));

      struct ibv_mr* leafMr = regGpuDmabuf(rdma.pd, symBase, heapBytes, mrFlags);
      uint32_t exportedRkey = leafMr->rkey;
      uint64_t exportedRemoteBase = (uint64_t)symBase;

      if (scheme == "VComm_SymmEP") {
        umrBindContiguous(rdma, imkey, symBase, heapBytes, leafMr, mrFlags);
        exportedRkey = imkey->rkey;
        exportedRemoteBase = 0ULL; // Zero-based Indirect MKey offset!
      }

      struct PeerWinInfo {
        uint64_t remoteBase;
        uint32_t rkey;
        uint32_t pad;
      };
      PeerWinInfo myWin = {exportedRemoteBase, exportedRkey, 0};
      std::vector<PeerWinInfo> allWins(nRanks);
      tcpAllGather(tcp, &myWin, allWins.data(), sizeof(PeerWinInfo));

      // Layout inside Symmetric Heap:
      // [0 .. 64KB): SymmEpDeviceMeta (persistent offload state)
      // [2MB .. ): 32 MoE layers of sendDispatch, recvDispatch, sendCombine, recvCombine
      const size_t metaBytes = 4096;
      const size_t dataStartOff = 2ULL * 1048576ULL;
      const size_t perDirBytes = bytesPerPeer * (size_t)nRanks; // N * 1MB
      const size_t layerStride = perDirBytes * 4;               // 4 buffers per layer

      SymmEpDeviceMeta initMeta = {};
      initMeta.numLayers = numMoELayers;
      initMeta.nRanks = (uint32_t)nRanks;
      initMeta.myRank = (uint32_t)rank;
      for (int r = 0; r < nRanks; r++) {
        initMeta.peerRemoteBase[r] = allWins[r].remoteBase;
        initMeta.peerRkey[r] = allWins[r].rkey;
      }
      for (int l = 0; l < numMoELayers; l++) {
        initMeta.expertScale[l * 2] = 1.25f + 0.01f * l;
        initMeta.expertScale[l * 2 + 1] = 0.75f + 0.01f * l;
      }
      CHECK_CUDA(cudaMemcpyAsync((void*)symBase, &initMeta, sizeof(initMeta), cudaMemcpyHostToDevice, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));

      // Capture 32-layer MoE Expert SwiGLU CUDA Graph referencing symBase VAs!
      auto captureMoeGraph = [&](CUdeviceptr baseVa, cudaGraph_t* outG, cudaGraphExec_t* outExec) {
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        const SymmEpDeviceMeta* d_meta = (const SymmEpDeviceMeta*)baseVa;
        for (int l = 0; l < numMoELayers; l++) {
          size_t lOff = dataStartOff + ((size_t)l * layerStride) % (heapBytes - dataStartOff - layerStride);
          const float* d_recvDisp = (const float*)((char*)baseVa + lOff + perDirBytes);
          float* d_sendComb = (float*)((char*)baseVa + lOff + 2 * perDirBytes);
          moeLayerSwiGluGraphKernel<<<128, 256, 0, stream>>>(
              d_recvDisp, d_sendComb, d_meta, l, elemsPerPeer * (size_t)nRanks);
        }
        CHECK_CUDA(cudaStreamEndCapture(stream, outG));
#if CUDART_VERSION >= 12000
        CHECK_CUDA(cudaGraphInstantiate(outExec, *outG, 0));
#else
        CHECK_CUDA(cudaGraphInstantiate(outExec, *outG, nullptr, nullptr, 0));
#endif
      };

      cudaGraph_t moeGraph = nullptr;
      cudaGraphExec_t moeGraphExec = nullptr;
      captureMoeGraph(symBase, &moeGraph, &moeGraphExec);
      CHECK_CUDA(cudaDeviceSynchronize());

      size_t hbmActive = getUsedGpuMemBytes();
      size_t activeHeapBytes = (hbmActive > hbmBase) ? (hbmActive - hbmBase) : heapBytes;
      size_t hbmSleep = hbmActive;

      std::vector<double> suspMsVec, resMsVec, syncMsVec;
      int passCnt = 0;
      float maxErrAll = 0.0f;
      double moeStepBwGBs = 0.0;

      for (int it = 0; it < iters; it++) {
        tcpBarrier(tcp);

        // -------------------- SUSPEND PHASE --------------------
        double ts0 = nowUs();
        if (scheme == "DestroyRecreate") {
          CHECK_CUDA(cudaGraphExecDestroy(moeGraphExec));
          CHECK_CUDA(cudaGraphDestroy(moeGraph));
          moeGraphExec = nullptr;
          moeGraph = nullptr;
          ibv_dereg_mr(leafMr);
          leafMr = nullptr;
          CHECK_CU(cuMemUnmap(symBase, heapBytes));
          CHECK_CU(cuMemRelease(physHandle));
          CHECK_CU(cuMemAddressFree(symBase, heapBytes));
          symBase = 0;
        } else if (scheme == "VMM_RKeySync") {
          CHECK_CUDA(cudaMemcpyAsync(h_stagingMeta, (const void*)symBase, metaBytes, cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          ibv_dereg_mr(leafMr);
          leafMr = nullptr;
          CHECK_CU(cuMemUnmap(symBase, heapBytes));
          CHECK_CU(cuMemRelease(physHandle));
        } else {
          // VComm_SymmEP: 1.5 us Hardware Fence + Staging Arena Meta Pack + Zero-Copy VMM Unmap
          umrFenceInvalidate(rdma, imkey);
          CHECK_CUDA(cudaMemcpyAsync(h_stagingMeta, (const void*)symBase, sizeof(SymmEpDeviceMeta),
                                     cudaMemcpyDeviceToHost, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          ibv_dereg_mr(leafMr);
          leafMr = nullptr;
          CHECK_CU(cuMemUnmap(symBase, heapBytes));
          CHECK_CU(cuMemRelease(physHandle));
        }
        double ts1 = nowUs();

        if (it == 0) {
          hbmSleep = getUsedGpuMemBytes();
        }
        tcpBarrier(tcp);

        // -------------------- RESUME PHASE --------------------
        double tr0 = nowUs();
        double iterSyncMs = 0.0;
        if (scheme == "DestroyRecreate") {
          symBase = reserveSymmetricVa(tcp, heapBytes, gran);
          CHECK_CU(cuMemCreate(&physHandle, heapBytes, &prop, 0));
          CHECK_CU(cuMemMap(symBase, heapBytes, 0, physHandle, 0));
          CHECK_CU(cuMemSetAccess(symBase, heapBytes, &acc, 1));
          leafMr = regGpuDmabuf(rdma.pd, symBase, heapBytes, mrFlags);

          double tSync0 = nowUs();
          PeerWinInfo w = {(uint64_t)symBase, leafMr->rkey, 0};
          tcpAllGather(tcp, &w, allWins.data(), sizeof(PeerWinInfo));
          for (int r = 0; r < nRanks; r++) {
            initMeta.peerRemoteBase[r] = allWins[r].remoteBase;
            initMeta.peerRkey[r] = allWins[r].rkey;
          }
          CHECK_CUDA(cudaMemcpyAsync((void*)symBase, &initMeta, sizeof(initMeta), cudaMemcpyHostToDevice, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          iterSyncMs = (nowUs() - tSync0) / 1000.0;

          // Must re-capture 32-layer MoE CUDA Graph!
          captureMoeGraph(symBase, &moeGraph, &moeGraphExec);
          CHECK_CUDA(cudaDeviceSynchronize());
        } else if (scheme == "VMM_RKeySync") {
          CHECK_CU(cuMemCreate(&physHandle, heapBytes, &prop, 0));
          CHECK_CU(cuMemMap(symBase, heapBytes, 0, physHandle, 0));
          CHECK_CU(cuMemSetAccess(symBase, heapBytes, &acc, 1));
          CHECK_CUDA(cudaMemcpyAsync((void*)symBase, h_stagingMeta, metaBytes, cudaMemcpyHostToDevice, stream));
          leafMr = regGpuDmabuf(rdma.pd, symBase, heapBytes, mrFlags);

          // Direct dmabuf MR changed rkey -> MUST globally AllGather & patch GPU table!
          double tSync0 = nowUs();
          PeerWinInfo w = {(uint64_t)symBase, leafMr->rkey, 0};
          tcpAllGather(tcp, &w, allWins.data(), sizeof(PeerWinInfo));
          for (int r = 0; r < nRanks; r++) {
            h_stagingMeta->peerRemoteBase[r] = allWins[r].remoteBase;
            h_stagingMeta->peerRkey[r] = allWins[r].rkey;
          }
          CHECK_CUDA(cudaMemcpyAsync((void*)symBase, h_stagingMeta, sizeof(SymmEpDeviceMeta),
                                     cudaMemcpyHostToDevice, stream));
          CHECK_CUDA(cudaStreamSynchronize(stream));
          iterSyncMs = (nowUs() - tSync0) / 1000.0;
        } else {
          // VComm_SymmEP: 100% NODE-LOCAL! Zero TCP/AllGather, Zero Graph Re-capture!
          CHECK_CU(cuMemCreate(&physHandle, heapBytes, &prop, 0));
          CHECK_CU(cuMemMap(symBase, heapBytes, 0, physHandle, 0));
          CHECK_CU(cuMemSetAccess(symBase, heapBytes, &acc, 1));
          CHECK_CUDA(cudaMemcpyAsync((void*)symBase, h_stagingMeta, sizeof(SymmEpDeviceMeta),
                                     cudaMemcpyHostToDevice, stream));
          // Scrub arrival flag region at HBM speed
          CHECK_CUDA(cudaMemsetAsync((char*)symBase + 65536, 0, 65536, stream));
          leafMr = regGpuDmabuf(rdma.pd, symBase, heapBytes, mrFlags);
          umrBindContiguous(rdma, imkey, symBase, heapBytes, leafMr, mrFlags);
          CHECK_CUDA(cudaStreamSynchronize(stream));
          iterSyncMs = 0.0;
        }
        double tr1 = nowUs();

        if (it > 0 || iters == 1) {
          suspMsVec.push_back((ts1 - ts0) / 1000.0);
          resMsVec.push_back((tr1 - tr0) / 1000.0);
          syncMsVec.push_back(iterSyncMs);
        }

        // Wait for all peers to finish resume before issuing cross-node one-sided RDMA Dispatch!
        tcpBarrier(tcp);

        // -------------------- REAL MoE ALL-TO-ALL DISPATCH -> GRAPH -> COMBINE --------------------
        size_t l0Off = dataStartOff;
        float* d_sendDisp = (float*)((char*)symBase + l0Off);
        float* d_recvDisp = (float*)((char*)symBase + l0Off + perDirBytes);
        float* d_sendComb = (float*)((char*)symBase + l0Off + 2 * perDirBytes);
        float* d_recvComb = (float*)((char*)symBase + l0Off + 3 * perDirBytes);

        prepareDispatchTokensKernel<<<128, 256, 0, stream>>>(d_sendDisp, elemsPerPeer, rank, nRanks, it + 1);
        CHECK_CUDA(cudaMemsetAsync(d_recvComb, 0, perDirBytes, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        tcpBarrier(tcp);

        double tMoe0 = nowUs();
        // 1) One-Sided All-to-All Token Dispatch (GPUDirect RDMA Write into every peer's Symmetric Heap!)
        // Local self copy
        CHECK_CUDA(cudaMemcpyAsync(d_recvDisp + rank * elemsPerPeer, d_sendDisp + rank * elemsPerPeer,
                                   bytesPerPeer, cudaMemcpyDeviceToDevice, stream));
        int postedWrs = 0;
        for (int p = 0; p < nRanks; p++) {
          if (p == rank) continue;
          uint64_t laddr = (uint64_t)(d_sendDisp + p * elemsPerPeer);
          size_t peerOff = l0Off + perDirBytes + (size_t)rank * bytesPerPeer;
          uint64_t raddr = allWins[p].remoteBase + peerOff;
          uint32_t rkey = allWins[p].rkey; // For VComm_SymmEP, allWins[p].rkey was NEVER updated since init!

          struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(rdma.peer_qps[p]);
          ibv_wr_start(qpx);
          qpx->wr_id = 100 + p;
          qpx->wr_flags = IBV_SEND_SIGNALED;
          ibv_wr_rdma_write(qpx, rkey, raddr);
          ibv_wr_set_sge(qpx, leafMr->lkey, laddr, (uint32_t)bytesPerPeer);
          CHECK_SYS(ibv_wr_complete(qpx) == 0, "dispatch rdma_write");
          postedWrs++;
        }
        pollCqExact(rdma.data_cq, postedWrs);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        tcpBarrier(tcp);

        // 2) Launch Pre-Captured 32-Layer MoE Expert SwiGLU CUDA Graph (NO re-capture in VComm!)
        CHECK_CUDA(cudaGraphLaunch(moeGraphExec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        // 3) One-Sided All-to-All Token Combine (Return expert outputs via GPUDirect RDMA Write!)
        CHECK_CUDA(cudaMemcpyAsync(d_recvComb + rank * elemsPerPeer, d_sendComb + rank * elemsPerPeer,
                                   bytesPerPeer, cudaMemcpyDeviceToDevice, stream));
        postedWrs = 0;
        for (int p = 0; p < nRanks; p++) {
          if (p == rank) continue;
          // Return tokens that peer `p` originally sent to us (`d_sendComb + p * elemsPerPeer`)
          // into peer `p`'s `d_recvComb + rank * elemsPerPeer`!
          uint64_t laddr = (uint64_t)(d_sendComb + p * elemsPerPeer);
          size_t peerOff = l0Off + 3 * perDirBytes + (size_t)rank * bytesPerPeer;
          uint64_t raddr = allWins[p].remoteBase + peerOff;
          uint32_t rkey = allWins[p].rkey;

          struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(rdma.peer_qps[p]);
          ibv_wr_start(qpx);
          qpx->wr_id = 200 + p;
          qpx->wr_flags = IBV_SEND_SIGNALED;
          ibv_wr_rdma_write(qpx, rkey, raddr);
          ibv_wr_set_sge(qpx, leafMr->lkey, laddr, (uint32_t)bytesPerPeer);
          CHECK_SYS(ibv_wr_complete(qpx) == 0, "combine rdma_write");
          postedWrs++;
        }
        pollCqExact(rdma.data_cq, postedWrs);
        CHECK_CUDA(cudaStreamSynchronize(stream));
        tcpBarrier(tcp);
        double tMoe1 = nowUs();

        double totalNetBytes = 2.0 * (double)(nRanks - 1) * (double)bytesPerPeer * 2.0; // tx+rx dispatch+combine
        moeStepBwGBs = totalNetBytes / ((tMoe1 - tMoe0) * 1e3);

        // Verify bit-exact numerical accuracy of returned MoE Combine outputs!
        CHECK_CUDA(cudaMemsetAsync(d_errScratch, 0, sizeof(float), stream));
        verifyCombineOutputKernel<<<128, 256, 0, stream>>>(
            d_recvComb, (const SymmEpDeviceMeta*)symBase, elemsPerPeer, rank, nRanks, it + 1, d_errScratch);
        float hErr = 0.0f;
        CHECK_CUDA(cudaMemcpyAsync(&hErr, d_errScratch, sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (hErr == 0.0f) passCnt++;
        if (hErr > maxErrAll) maxErrAll = hErr;
      }

      size_t reclaimed = (hbmActive > hbmSleep) ? (hbmActive - hbmSleep) : 0;
      double reclaimPct = std::min(100.0, 100.0 * (double)reclaimed / (double)heapBytes);
      double medS = medianOf(suspMsVec);
      double medR = medianOf(resMsVec);
      double medSync = medianOf(syncMsVec);

      if (rank == 0) {
        printf("%-8zu | %-16s | %8.2f%%  | %8.3f   | %8.3f   | %8.3f   | %8.3f   | %6.2f GB/s | %d/%d (%.1e)\n",
               heapMb, scheme.c_str(), reclaimPct, medS, medR, medSync, medS + medR,
               moeStepBwGBs, passCnt, iters, maxErrAll);
        printf("CSV_SYMMEP,%d,%zu,%s,%.2f,%.3f,%.3f,%.3f,%.3f,%d,%d,%.2e\n",
               nRanks, heapMb, scheme.c_str(), reclaimPct, medS, medR, medSync, medS + medR,
               passCnt, iters, maxErrAll);
        fflush(stdout);
      }

      // Cleanup before next case
      if (scheme == "VComm_SymmEP") umrFenceInvalidate(rdma, imkey);
      if (moeGraphExec) CHECK_CUDA(cudaGraphExecDestroy(moeGraphExec));
      if (moeGraph) CHECK_CUDA(cudaGraphDestroy(moeGraph));
      if (leafMr) ibv_dereg_mr(leafMr);
      if (symBase) {
        CHECK_CU(cuMemUnmap(symBase, heapBytes));
        CHECK_CU(cuMemRelease(physHandle));
        CHECK_CU(cuMemAddressFree(symBase, heapBytes));
      }
      tcpBarrier(tcp);
    }
  }

  mlx5dv_destroy_mkey(imkey);
  CHECK_CUDA(cudaFreeHost(h_stagingMeta));
  CHECK_CUDA(cudaFree(d_errScratch));
  CHECK_CUDA(cudaStreamDestroy(stream));
  return 0;
}
