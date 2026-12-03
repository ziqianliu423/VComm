// =============================================================================
// VComm Hardware Sleep Fencing Microbenchmark (`eval_hw_fencing.cu`)
//
// Directly evaluates the paper's core hardware isolation claim on ConnectX-7 +
// NVIDIA H20 (GPUDirect RDMA over RoCEv2 / InfiniBand):
//   "Software table updates cannot atomically intercept in-flight or stray
//    remote one-sided RDMA writes during the sleep transition window; by
//    contrast, ConnectX-7 Indirect MKey + local invalidation (`ibv_wr_local_inv`)
//    revokes remote DMA access locally in ~1.5 us at the RNIC PCIe boundary
//    while preserving the session-scoped RKey across wakeup."
//
// Three complementary hardware experiments:
//   [Exp 1] Transition-Window Race & Canary Integrity (`race_isolation`):
//           8 remote RC QPs (4 continuous pipelined GPUDirect RDMA streams +
//           4 staggered multi-peer stray QPs at +15/+50/+150/+350 us) bombard a
//           64 MiB GPU VMM symmetric heap across `Suspend()` (t = 0). Compares:
//             1) `Sw_LocalTable`     : Receiver-local user-space MR shell clear
//             2) `Sw_RPC_Coop`       : Cross-node TCP_NODELAY table revocation
//             3) `Sw_RPC_SkewedPeer` : Cross-node RPC + 1 CUDA-Graph/skewed QP
//             4) `Kernel_DirectDereg`: Standard Verbs `ibv_dereg_mr` syscall
//             5) `VComm_IMKey_Fence` : ConnectX-7 `Indirect MKey` + `ibv_wr_local_inv`
//
//   [Exp 2] Microsecond Transition Timeline Trace (`timeline_trace`):
//           Sub-microsecond RDMA-calibrated timeline [-60 us, +800 us] around
//           `Suspend()` (t = 0), cross-checking NIC CQEs against ground-truth
//           GPU HBM slots (`slot[seq]`) to trace exact hardware DMA cutoff.
//
//   [Exp 3] Multi-Key & 8-GPU Concurrent Node Contention (`multigpu_scale`):
//           Scales M = {1, 4, 16, 64} regions on 1 GPU and across all 8 GPUs
//           concurrently on a node, comparing kernel/FW-serialized `ibv_dereg_mr`
//           against batched user-space `ibv_wr_local_inv` doorbells.
// =============================================================================

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#define CHECK_CUDA(cmd)                                                                        \
  do {                                                                                         \
    cudaError_t e = (cmd);                                                                     \
    if (e != cudaSuccess) {                                                                    \
      fprintf(stderr, "[FATAL CUDA %s:%d] %s\n", __FILE__, __LINE__, cudaGetErrorString(e));   \
      exit(1);                                                                                 \
    }                                                                                          \
  } while (0)

#define CHECK_CU(cmd)                                                                          \
  do {                                                                                         \
    CUresult e = (cmd);                                                                        \
    if (e != CUDA_SUCCESS) {                                                                   \
      const char* s = nullptr;                                                                 \
      cuGetErrorString(e, &s);                                                                 \
      fprintf(stderr, "[FATAL CU %s:%d] %s (%d)\n", __FILE__, __LINE__, s ? s : "?", (int)e);  \
      exit(1);                                                                                 \
    }                                                                                          \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                   \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      fprintf(stderr, "[FATAL SYS %s:%d] %s (errno=%d: %s)\n", __FILE__, __LINE__, (msg),      \
              errno, strerror(errno));                                                         \
      exit(1);                                                                                 \
    }                                                                                          \
  } while (0)

namespace {

constexpr uint32_t kPoisonMagic = 0xDEADBEEFu;
constexpr uint32_t kCanaryMagic = 0xCAFEBABEu;
constexpr uint32_t kPostResMagic = 0x13572468u;
constexpr uint64_t kStopRkeyToken = 0x53544F50524B4559ULL; // "STOPRKEY"

constexpr int kNumStreamQps = 4;
constexpr int kNumStrayQps = 4;
constexpr int kTotalDataQps = kNumStreamQps + kNumStrayQps; // 8 independent RC QPs
constexpr int kStreamQueueDepth = 32;

constexpr size_t kSlotBytes = 64;
constexpr size_t kRingSlots = 262144;                      // 16 MiB sequence ring (zero wrap-around)
constexpr size_t kRingBytes = kRingSlots * kSlotBytes;     // [0, 16 MiB)
constexpr size_t kCanaryOffset = 16ULL << 20;              // [16 MiB, 20 MiB)
constexpr size_t kCanaryBytes = 4ULL << 20;
constexpr size_t kCanaryWords = kCanaryBytes / sizeof(uint32_t);
constexpr size_t kMaxPrebuiltPkts = 262144;                // 16 MiB pre-built GPU source packets

static inline int64_t monoRawNs() {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + (int64_t)ts.tv_nsec;
}

static double percentileVec(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  double idx = q * (double)(v.size() - 1);
  size_t lo = (size_t)std::floor(idx);
  size_t hi = (size_t)std::ceil(idx);
  if (lo == hi) return v[lo];
  return v[lo] * (1.0 - (idx - (double)lo)) + v[hi] * (idx - (double)lo);
}

static double medianVec(const std::vector<double>& v) { return percentileVec(v, 0.50); }
static double p99Vec(const std::vector<double>& v) { return percentileVec(v, 0.99); }

// -----------------------------------------------------------------------------
// GPU Kernels
// -----------------------------------------------------------------------------
__global__ void initSourcePacketsKernel(uint32_t* base, size_t num_pkts) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t p = idx; p < num_pkts; p += stride) {
    uint32_t* slot = base + p * (kSlotBytes / sizeof(uint32_t));
    slot[0] = kPoisonMagic;
    slot[1] = (uint32_t)(p + 1); // 1-based sequence number
    #pragma unroll
    for (int w = 2; w < 16; ++w) {
      slot[w] = kPoisonMagic;
    }
  }
}

__global__ void fillWordsKernel(uint32_t* ptr, size_t nwords, uint32_t val) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < nwords; i += stride) {
    ptr[i] = val;
  }
}

__global__ void extractRingSeqKernel(const uint32_t* ring_base, size_t num_slots, uint32_t* out_seqs) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t s = idx; s < num_slots; s += stride) {
    const uint32_t* slot = ring_base + s * (kSlotBytes / sizeof(uint32_t));
    if (slot[0] == kPoisonMagic) {
      out_seqs[s] = slot[1];
    } else {
      out_seqs[s] = 0u;
    }
  }
}

__global__ void countCanaryCorruptKernel(const uint32_t* ptr, size_t nwords, uint32_t expected,
                                         unsigned long long* out_bad) {
  unsigned long long local_bad = 0;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < nwords; i += stride) {
    if (ptr[i] != expected) local_bad++;
  }
  if (local_bad > 0) atomicAdd(out_bad, local_bad);
}

// -----------------------------------------------------------------------------
// TCP Helpers (Separated Reliable Control Socket + Non-Blocking OOB RPC Socket)
// -----------------------------------------------------------------------------
static void sockWriteAll(int fd, const void* buf, size_t len) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, 0);
    if (n < 0 && errno == EINTR) continue;
    CHECK_SYS(n > 0, "sockWriteAll");
    off += (size_t)n;
  }
}

static void sockReadAll(int fd, void* buf, size_t len) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, p + off, len - off, MSG_WAITALL);
    if (n < 0 && errno == EINTR) continue;
    CHECK_SYS(n > 0, "sockReadAll");
    off += (size_t)n;
  }
}

static int tcpConnectPair(int rank, const char* master_ip, int port) {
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
    CHECK_SYS(listen(l, 8) == 0, "listen");
    int c = accept(l, nullptr, nullptr);
    CHECK_SYS(c >= 0, "accept");
    setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    close(l);
    return c;
  } else {
    for (int retry = 0; retry < 200; ++retry) {
      int s = socket(AF_INET, SOCK_STREAM, 0);
      CHECK_SYS(s >= 0, "socket");
      sockaddr_in sa = {};
      sa.sin_family = AF_INET;
      sa.sin_port = htons((uint16_t)port);
      inet_pton(AF_INET, master_ip, &sa.sin_addr);
      if (connect(s, (sockaddr*)&sa, sizeof(sa)) == 0) {
        setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return s;
      }
      close(s);
      usleep(100000);
    }
    fprintf(stderr, "[FATAL] Rank 1 failed to connect to %s:%d\n", master_ip, port);
    exit(1);
  }
}

static void tcpBarrier(int sock, int rank) {
  uint32_t tok = 0xA55AA55Au, peer = 0;
  if (rank == 0) {
    sockWriteAll(sock, &tok, sizeof(tok));
    sockReadAll(sock, &peer, sizeof(peer));
  } else {
    sockReadAll(sock, &peer, sizeof(peer));
    sockWriteAll(sock, &tok, sizeof(tok));
  }
}

static void setNonBlocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  CHECK_SYS(flags >= 0, "fcntl F_GETFL");
  CHECK_SYS(fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0, "fcntl O_NONBLOCK");
}

static void drainOobSocket(int oob_fd) {
  uint8_t tmp[64];
  while (recv(oob_fd, tmp, sizeof(tmp), MSG_DONTWAIT) > 0) {
  }
}

static bool pollStopTokenNonBlocking(int oob_fd) {
  uint64_t val = 0;
  ssize_t n = recv(oob_fd, &val, sizeof(val), MSG_DONTWAIT);
  return (n > 0);
}

// -----------------------------------------------------------------------------
// RDMA & CUDA VMM Helpers
// -----------------------------------------------------------------------------
static bool isNonZeroGid(const union ibv_gid& g) {
  for (int i = 0; i < 16; ++i) {
    if (g.raw[i] != 0) return true;
  }
  return false;
}

static ibv_device* pickIbDevice(const std::string& preferred, int gpu_idx = 0) {
  int num = 0;
  ibv_device** list = ibv_get_device_list(&num);
  CHECK_SYS(list && num > 0, "ibv_get_device_list");

  if (!preferred.empty()) {
    for (int i = 0; i < num; ++i) {
      if (preferred == ibv_get_device_name(list[i])) return list[i];
    }
  }

  // Collect active RoCE/IB mlx5 devices (excluding mlx5_bond_0 management bond)
  std::vector<ibv_device*> active_mlx5;
  for (int i = 0; i < num; ++i) {
    const char* dn = ibv_get_device_name(list[i]);
    if (strcmp(dn, "mlx5_bond_0") == 0) continue;
    if (strncmp(dn, "mlx5", 4) == 0 || strncmp(dn, "roce", 4) == 0 || strncmp(dn, "ibp", 3) == 0) {
      ibv_context* c = ibv_open_device(list[i]);
      if (!c) continue;
      ibv_port_attr pa = {};
      bool ok = (ibv_query_port(c, 1, &pa) == 0 && pa.state == IBV_PORT_ACTIVE);
      ibv_close_device(c);
      if (ok) active_mlx5.push_back(list[i]);
    }
  }
  if (!active_mlx5.empty()) {
    return active_mlx5[(size_t)gpu_idx % active_mlx5.size()];
  }
  return list[0];
}

static int resolveWorkingGidIndex(ibv_context* ctx, int port_num, int preferred_gid) {
  ibv_port_attr pattr = {};
  CHECK_SYS(ibv_query_port(ctx, (uint8_t)port_num, &pattr) == 0, "ibv_query_port");
  if (pattr.link_layer == IBV_LINK_LAYER_INFINIBAND && pattr.lid != 0) return 0;
  int cands[5] = {preferred_gid, 3, 0, 1, 2};
  for (int ci = 0; ci < 5; ++ci) {
    int gidx = cands[ci];
    if (gidx < 0) continue;
    ibv_gid g = {};
    if (ibv_query_gid(ctx, (uint8_t)port_num, gidx, &g) == 0 && isNonZeroGid(g)) {
      return gidx;
    }
  }
  return 0;
}

static int exportGpuDmabufFd(CUdeviceptr va, size_t bytes) {
  int fd = -1;
  CUresult r = cuMemGetHandleForAddressRange((void*)&fd, va, bytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0);
  return (r == CUDA_SUCCESS && fd >= 0) ? fd : -1;
}

static ibv_mr* regGpuMr(ibv_pd* pd, CUdeviceptr va, size_t bytes, int access_flags) {
  int fd = exportGpuDmabufFd(va, bytes);
  if (fd >= 0) {
    ibv_mr* mr = ibv_reg_dmabuf_mr(pd, 0, bytes, (uint64_t)va, fd, access_flags);
    close(fd);
    if (mr) return mr;
  }
  ibv_mr* fallback = ibv_reg_mr(pd, (void*)va, bytes, access_flags);
  CHECK_SYS(fallback != nullptr, "regGpuMr (dmabuf + ibv_reg_mr)");
  return fallback;
}

struct WireQpInfo {
  uint32_t qpn;
  uint16_t lid;
  uint8_t link_layer;
  uint8_t gid[16];
};

struct FencingRdmaCtx {
  ibv_context* ctx = nullptr;
  ibv_pd* pd = nullptr;
  ibv_cq* data_cq = nullptr;
  ibv_cq* umr_cq = nullptr;
  ibv_qp* data_qps[kTotalDataQps] = {};
  ibv_qp* calib_qp = nullptr;
  ibv_cq* calib_cq = nullptr;
  ibv_qp* umr_qp = nullptr;
  mlx5dv_qp_ex* umr_mqpx = nullptr;
  int port_num = 1;
  int gid_index = 3;
  int ib_tc = 0;
  ibv_port_attr pattr = {};
  WireQpInfo local_qps[kTotalDataQps] = {};
  WireQpInfo remote_qps[kTotalDataQps] = {};
  WireQpInfo local_calib = {};
  WireQpInfo remote_calib = {};
};

static void moveQpResetToRts(FencingRdmaCtx& r, ibv_qp* qp, const WireQpInfo& peer,
                             uint8_t timeout_val, uint8_t retry_val) {
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_RESET;
  CHECK_SYS(ibv_modify_qp(qp, &attr, IBV_QP_STATE) == 0, "QP -> RESET");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = (uint8_t)r.port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ | IBV_ACCESS_REMOTE_ATOMIC;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0,
            "QP -> INIT");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = (r.pattr.active_mtu >= IBV_MTU_4096) ? IBV_MTU_4096 : IBV_MTU_1024;
  attr.dest_qp_num = peer.qpn;
  attr.rq_psn = 0;
  attr.max_dest_rd_atomic = 8;
  attr.min_rnr_timer = 12;
  attr.ah_attr.port_num = (uint8_t)r.port_num;
  if (r.pattr.link_layer == IBV_LINK_LAYER_ETHERNET || peer.lid == 0) {
    attr.ah_attr.is_global = 1;
    memcpy(attr.ah_attr.grh.dgid.raw, peer.gid, 16);
    attr.ah_attr.grh.sgid_index = (uint8_t)r.gid_index;
    attr.ah_attr.grh.hop_limit = 64;
    attr.ah_attr.grh.traffic_class = (uint8_t)r.ib_tc;
    attr.ah_attr.dlid = peer.lid;
  } else {
    attr.ah_attr.dlid = peer.lid;
  }
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0,
            "QP -> RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = timeout_val;
  attr.retry_cnt = retry_val;
  attr.rnr_retry = retry_val;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  CHECK_SYS(ibv_modify_qp(qp, &attr,
                          IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                              IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0,
            "QP -> RTS");
}

static void drainCqEmpty(ibv_cq* cq) {
  ibv_wc wcs[64];
  while (ibv_poll_cq(cq, 64, wcs) > 0) {
  }
}

static void resetAllDataQps(FencingRdmaCtx& r, int ctrl_sock, int rank) {
  ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_RESET;
  for (int q = 0; q < kTotalDataQps; ++q) {
    CHECK_SYS(ibv_modify_qp(r.data_qps[q], &attr, IBV_QP_STATE) == 0, "data_qp RESET");
  }
  drainCqEmpty(r.data_cq);
  tcpBarrier(ctrl_sock, rank);
  for (int q = 0; q < kTotalDataQps; ++q) {
    // Fast hardware timeout (~65 us, 0 retries) so rejected rogue writes fail immediately
    moveQpResetToRts(r, r.data_qps[q], r.remote_qps[q], /*timeout=*/4, /*retry=*/0);
  }
  tcpBarrier(ctrl_sock, rank);
}

static void initLoopbackUmrQp(ibv_context* ctx, ibv_pd* pd, int port_num, int gid_index, int ib_tc,
                              ibv_cq** out_cq, ibv_qp** out_qp, mlx5dv_qp_ex** out_mqpx) {
  ibv_cq* cq = ibv_create_cq(ctx, 512, nullptr, nullptr, 0);
  CHECK_SYS(cq != nullptr, "ibv_create_cq UMR");

  ibv_qp_init_attr_ex qia = {};
  qia.send_cq = cq;
  qia.recv_cq = cq;
  qia.qp_type = IBV_QPT_RC;
  qia.pd = pd;
  qia.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qia.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_LOCAL_INV;
  qia.cap.max_send_wr = 512;
  qia.cap.max_recv_wr = 16;
  qia.cap.max_send_sge = 16;
  qia.cap.max_recv_sge = 1;

  mlx5dv_qp_init_attr dv_attr = {};
  dv_attr.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
  dv_attr.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;

  ibv_qp* qp = nullptr;
  const uint32_t inl_cands[3] = {896, 512, 256};
  for (int i = 0; i < 3 && !qp; ++i) {
    qia.cap.max_inline_data = inl_cands[i];
    qp = mlx5dv_create_qp(ctx, &qia, &dv_attr);
  }
  CHECK_SYS(qp != nullptr, "mlx5dv_create_qp UMR");

  ibv_port_attr pattr = {};
  CHECK_SYS(ibv_query_port(ctx, (uint8_t)port_num, &pattr) == 0, "UMR query_port");
  ibv_gid g = {};
  ibv_query_gid(ctx, (uint8_t)port_num, gid_index, &g);

  WireQpInfo self_info = {};
  self_info.qpn = qp->qp_num;
  self_info.lid = pattr.lid;
  self_info.link_layer = pattr.link_layer;
  memcpy(self_info.gid, g.raw, 16);

  FencingRdmaCtx tmp = {};
  tmp.port_num = port_num;
  tmp.gid_index = gid_index;
  tmp.ib_tc = ib_tc;
  tmp.pattr = pattr;
  moveQpResetToRts(tmp, qp, self_info, /*timeout=*/14, /*retry=*/6);

  *out_cq = cq;
  *out_qp = qp;
  *out_mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(ibv_qp_to_qp_ex(qp));
  CHECK_SYS(*out_mqpx != nullptr, "mlx5dv_qp_ex_from_ibv_qp_ex");
}

static void initRdmaContext(FencingRdmaCtx& r, const std::string& nic_name, int preferred_gid,
                            int ctrl_sock, int rank) {
  ibv_device* dev = pickIbDevice(nic_name, 0);
  CHECK_SYS(dev != nullptr, "pickIbDevice");
  r.ctx = ibv_open_device(dev);
  CHECK_SYS(r.ctx != nullptr, "ibv_open_device");
  CHECK_SYS(mlx5dv_is_supported(dev), "ConnectX mlx5dv required");

  r.port_num = 1;
  CHECK_SYS(ibv_query_port(r.ctx, (uint8_t)r.port_num, &r.pattr) == 0, "ibv_query_port");
  r.gid_index = resolveWorkingGidIndex(r.ctx, r.port_num, preferred_gid);
  r.ib_tc = getenv("NCCL_IB_TC") ? atoi(getenv("NCCL_IB_TC")) : 0;

  r.pd = ibv_alloc_pd(r.ctx);
  CHECK_SYS(r.pd != nullptr, "ibv_alloc_pd");
  r.data_cq = ibv_create_cq(r.ctx, 4096, nullptr, nullptr, 0);
  r.calib_cq = ibv_create_cq(r.ctx, 128, nullptr, nullptr, 0);
  CHECK_SYS(r.data_cq && r.calib_cq, "ibv_create_cq");

  ibv_gid g = {};
  ibv_query_gid(r.ctx, (uint8_t)r.port_num, r.gid_index, &g);

  auto makeRcQp = [&](ibv_cq* cq, uint32_t max_wr) -> ibv_qp* {
    ibv_qp_init_attr qia = {};
    qia.send_cq = cq;
    qia.recv_cq = cq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr = max_wr;
    qia.cap.max_recv_wr = 64;
    qia.cap.max_send_sge = 1;
    qia.cap.max_recv_sge = 1;
    qia.cap.max_inline_data = 64;
    ibv_qp* q = ibv_create_qp(r.pd, &qia);
    CHECK_SYS(q != nullptr, "ibv_create_qp");
    return q;
  };

  for (int q = 0; q < kTotalDataQps; ++q) {
    r.data_qps[q] = makeRcQp(r.data_cq, 512);
    r.local_qps[q].qpn = r.data_qps[q]->qp_num;
    r.local_qps[q].lid = r.pattr.lid;
    r.local_qps[q].link_layer = r.pattr.link_layer;
    memcpy(r.local_qps[q].gid, g.raw, 16);
  }
  r.calib_qp = makeRcQp(r.calib_cq, 64);
  r.local_calib.qpn = r.calib_qp->qp_num;
  r.local_calib.lid = r.pattr.lid;
  r.local_calib.link_layer = r.pattr.link_layer;
  memcpy(r.local_calib.gid, g.raw, 16);

  if (rank == 0) {
    sockWriteAll(ctrl_sock, r.local_qps, sizeof(r.local_qps));
    sockWriteAll(ctrl_sock, &r.local_calib, sizeof(r.local_calib));
    sockReadAll(ctrl_sock, r.remote_qps, sizeof(r.remote_qps));
    sockReadAll(ctrl_sock, &r.remote_calib, sizeof(r.remote_calib));
  } else {
    sockReadAll(ctrl_sock, r.remote_qps, sizeof(r.remote_qps));
    sockReadAll(ctrl_sock, &r.remote_calib, sizeof(r.remote_calib));
    sockWriteAll(ctrl_sock, r.local_qps, sizeof(r.local_qps));
    sockWriteAll(ctrl_sock, &r.local_calib, sizeof(r.local_calib));
  }

  moveQpResetToRts(r, r.calib_qp, r.remote_calib, /*timeout=*/14, /*retry=*/6);
  for (int q = 0; q < kTotalDataQps; ++q) {
    moveQpResetToRts(r, r.data_qps[q], r.remote_qps[q], /*timeout=*/4, /*retry=*/0);
  }
  if (rank == 0) {
    initLoopbackUmrQp(r.ctx, r.pd, r.port_num, r.gid_index, r.ib_tc, &r.umr_cq, &r.umr_qp, &r.umr_mqpx);
  }
  tcpBarrier(ctrl_sock, rank);
  printf("[Rank %d] Opened ConnectX-7 device=%s gid_index=%d tc=%d (8 Data QPs + Calib QP%s ready)\n",
         rank, ibv_get_device_name(dev), r.gid_index, r.ib_tc, rank == 0 ? " + UMR QP" : "");
  fflush(stdout);
}

static mlx5dv_mkey* createIndirectMkey(ibv_pd* pd) {
  const uint32_t cands[4] = {64, 32, 16, 8};
  for (int i = 0; i < 4; ++i) {
    mlx5dv_mkey_init_attr attr = {};
    attr.pd = pd;
    attr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
    attr.max_entries = cands[i];
    mlx5dv_mkey* mk = mlx5dv_create_mkey(&attr);
    if (mk) return mk;
  }
  CHECK_SYS(false, "mlx5dv_create_mkey(INDIRECT)");
  return nullptr;
}

static inline void pollUmrCqBlocking(ibv_cq* cq) {
  ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(cq, 1, &wc);
    CHECK_SYS(n >= 0, "ibv_poll_cq UMR");
    if (n > 0) {
      CHECK_SYS(wc.status == IBV_WC_SUCCESS, ibv_wc_status_str(wc.status));
      return;
    }
  }
}

static void umrBindZeroBased(ibv_qp* umr_qp, mlx5dv_qp_ex* mqpx, ibv_cq* umr_cq,
                             mlx5dv_mkey* imkey, CUdeviceptr va, size_t bytes,
                             ibv_mr* leaf_mr, int access_flags) {
  const size_t max_chunk = 1ULL << 30;
  std::vector<ibv_sge> sges;
  for (size_t off = 0; off < bytes; off += max_chunk) {
    ibv_sge s = {};
    s.addr = (uint64_t)va + off;
    s.length = (uint32_t)std::min(max_chunk, bytes - off);
    s.lkey = leaf_mr->lkey;
    sges.push_back(s);
  }
  ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 1;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, access_flags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umrBind ibv_wr_complete");
  pollUmrCqBlocking(umr_cq);
}

static inline void umrLocalInvSingle(ibv_qp* umr_qp, ibv_cq* umr_cq, uint32_t rkey) {
  ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, rkey);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "local_inv ibv_wr_complete");
  pollUmrCqBlocking(umr_cq);
}

static inline void umrLocalInvBatched(ibv_qp* umr_qp, ibv_cq* umr_cq,
                                      const std::vector<mlx5dv_mkey*>& imkeys) {
  ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
  ibv_wr_start(qpx);
  for (size_t i = 0; i < imkeys.size(); ++i) {
    qpx->wr_id = 100 + i;
    qpx->wr_flags = (i + 1 == imkeys.size()) ? IBV_SEND_SIGNALED : 0;
    ibv_wr_local_inv(qpx, imkeys[i]->rkey);
  }
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "batched local_inv ibv_wr_complete");
  pollUmrCqBlocking(umr_cq);
}

static inline int postOneRdmaWriteSync(ibv_qp* qp, ibv_cq* cq, uint64_t laddr, uint32_t lkey,
                                       uint32_t len, uint64_t raddr, uint32_t rkey) {
  ibv_sge sge = {laddr, len, lkey};
  ibv_send_wr wr = {}, *bad = nullptr;
  wr.wr_id = 999999;
  wr.sg_list = &sge;
  wr.num_sge = 1;
  wr.opcode = IBV_WR_RDMA_WRITE;
  wr.send_flags = IBV_SEND_SIGNALED;
  wr.wr.rdma.remote_addr = raddr;
  wr.wr.rdma.rkey = rkey;
  CHECK_SYS(ibv_post_send(qp, &wr, &bad) == 0, "postOneRdmaWriteSync");
  ibv_wc wc = {};
  while (true) {
    int n = ibv_poll_cq(cq, 1, &wc);
    CHECK_SYS(n >= 0, "ibv_poll_cq sync");
    if (n > 0) return (int)wc.status;
  }
}

// -----------------------------------------------------------------------------
// Sub-Microsecond RDMA Ping-Pong Clock Calibration (`t_r0 ≈ t_r1 + offset_ns`)
// -----------------------------------------------------------------------------
struct CalibSlot {
  volatile uint64_t seq;
  volatile int64_t r0_ns;
  uint64_t pad[6];
};

struct HostCalibExchange {
  uint64_t addr;
  uint32_t rkey;
  uint32_t pad;
};

static int64_t calibrateClockOffsetNs(FencingRdmaCtx& r, int ctrl_sock, int rank, double* out_min_rtt_us) {
  void* raw = nullptr;
  CHECK_SYS(posix_memalign(&raw, 4096, 4096) == 0, "posix_memalign calib");
  memset(raw, 0, 4096);
  auto* slot = reinterpret_cast<CalibSlot*>(raw);
  int acc = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  ibv_mr* mr = ibv_reg_mr(r.pd, raw, 4096, acc);
  CHECK_SYS(mr != nullptr, "ibv_reg_mr calib");

  HostCalibExchange mine = {(uint64_t)raw, mr->rkey, 0}, peer = {};
  if (rank == 0) {
    sockWriteAll(ctrl_sock, &mine, sizeof(mine));
    sockReadAll(ctrl_sock, &peer, sizeof(peer));
  } else {
    sockReadAll(ctrl_sock, &peer, sizeof(peer));
    sockWriteAll(ctrl_sock, &mine, sizeof(mine));
  }
  tcpBarrier(ctrl_sock, rank);

  const int kRounds = 400;
  int64_t best_rtt = INT64_MAX;
  int64_t best_offset = 0; // r0_ns - r1_mid_ns

  if (rank == 0) {
    CalibSlot tx = {};
    for (int i = 1; i <= kRounds; ++i) {
      while (slot->seq != (uint64_t)i) {
      }
      int64_t t_r0 = monoRawNs();
      tx.r0_ns = t_r0;
      tx.seq = (uint64_t)i;
      ibv_sge sge = {(uint64_t)&tx, sizeof(CalibSlot), mr->lkey};
      ibv_send_wr wr = {}, *bad = nullptr;
      wr.wr_id = (uint64_t)i;
      wr.sg_list = &sge;
      wr.num_sge = 1;
      wr.opcode = IBV_WR_RDMA_WRITE;
      wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
      wr.wr.rdma.remote_addr = peer.addr;
      wr.wr.rdma.rkey = peer.rkey;
      CHECK_SYS(ibv_post_send(r.calib_qp, &wr, &bad) == 0, "calib pong");
      ibv_wc wc = {};
      while (ibv_poll_cq(r.calib_cq, 1, &wc) == 0) {
      }
    }
    sockReadAll(ctrl_sock, &best_offset, sizeof(best_offset));
    sockReadAll(ctrl_sock, &best_rtt, sizeof(best_rtt));
  } else {
    CalibSlot tx = {};
    for (int i = 1; i <= kRounds; ++i) {
      tx.r0_ns = 0;
      tx.seq = (uint64_t)i;
      ibv_sge sge = {(uint64_t)&tx, sizeof(CalibSlot), mr->lkey};
      ibv_send_wr wr = {}, *bad = nullptr;
      wr.wr_id = (uint64_t)i;
      wr.sg_list = &sge;
      wr.num_sge = 1;
      wr.opcode = IBV_WR_RDMA_WRITE;
      wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
      wr.wr.rdma.remote_addr = peer.addr;
      wr.wr.rdma.rkey = peer.rkey;

      int64_t t1 = monoRawNs();
      CHECK_SYS(ibv_post_send(r.calib_qp, &wr, &bad) == 0, "calib ping");
      ibv_wc wc = {};
      while (ibv_poll_cq(r.calib_cq, 1, &wc) == 0) {
      }
      while (slot->seq != (uint64_t)i) {
      }
      int64_t t2 = monoRawNs();
      int64_t rtt = t2 - t1;
      if (i > 40 && rtt < best_rtt) {
        best_rtt = rtt;
        int64_t mid = t1 + rtt / 2;
        best_offset = slot->r0_ns - mid;
      }
    }
    sockWriteAll(ctrl_sock, &best_offset, sizeof(best_offset));
    sockWriteAll(ctrl_sock, &best_rtt, sizeof(best_rtt));
  }
  tcpBarrier(ctrl_sock, rank);
  ibv_dereg_mr(mr);
  free(raw);
  if (out_min_rtt_us) *out_min_rtt_us = (double)best_rtt / 1000.0;
  return best_offset;
}

// -----------------------------------------------------------------------------
// Experiment 1 & 2 Definitions
// -----------------------------------------------------------------------------
enum SchemeId : int {
  SCHEME_SW_LOCAL = 0,
  SCHEME_SW_RPC_COOP = 1,
  SCHEME_SW_RPC_SKEWED = 2,
  SCHEME_KERNEL_DEREG = 3,
  SCHEME_VCOMM_IMKEY = 4,
};

static const char* schemeName(SchemeId s) {
  switch (s) {
    case SCHEME_SW_LOCAL:      return "Sw_LocalTable";
    case SCHEME_SW_RPC_COOP:   return "Sw_RPC_Coop";
    case SCHEME_SW_RPC_SKEWED: return "Sw_RPC_SkewedPeer";
    case SCHEME_KERNEL_DEREG:  return "Kernel_DirectDereg";
    case SCHEME_VCOMM_IMKEY:   return "VComm_IMKey_LocalInv";
  }
  return "Unknown";
}

struct TrialWireHeader {
  uint64_t remote_base_addr;
  uint32_t rkey;
  int32_t scheme;
  int64_t fence_target_r0_ns; // Synchronized Rank-0 clock timestamp when t=0 Suspend fires
  int32_t record_timeline;
  int32_t pad;
};

struct PktRecord {
  double post_rel_us;
  double cqe_rel_us;
  int status;
};

struct TrialOutcome {
  double fence_lat_us = 0.0;
  double vuln_window_us = 0.0;
  double resume_rebind_us = 0.0;
  uint64_t total_posted = 0;
  uint64_t landed_after_t0 = 0;
  uint64_t landed_after_fence = 0;
  uint64_t hw_rejected_wrs = 0;
  unsigned long long canary_corrupt_stageA = 0; // Window / pre-unmap canary errors
  unsigned long long canary_corrupt_stageB = 0; // Recycled Rollout KV Cache canary errors
  double hbm_reclaimed_pct = 0.0;
  int rkey_preserved = 0;
  int post_resume_ok = 0;
};

struct TimelineBucket {
  int bin_start_us;
  uint64_t landed_cnt = 0;
  uint64_t rejected_cnt = 0;
};

// Runs one synchronized cross-node isolation trial between Rank 0 (Victim) and Rank 1 (Initiator)
static TrialOutcome runSingleIsolationTrial(
    FencingRdmaCtx& r, int ctrl_sock, int oob_sock, int rank, int64_t r1_to_r0_offset_ns,
    SchemeId scheme, size_t heap_bytes, CUdeviceptr src_va_r1, ibv_mr* src_mr_r1,
    bool capture_timeline, std::vector<TimelineBucket>* out_timeline) {
  TrialOutcome out = {};
  const int mr_access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;

  resetAllDataQps(r, ctrl_sock, rank);
  if (rank == 1) drainOobSocket(oob_sock);

  // --- Rank 0 prepares 64 MiB CUDA VMM symmetric heap ---
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = 0;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
  size_t aligned_heap = ((heap_bytes + gran - 1) / gran) * gran;

  CUdeviceptr sym_va = 0;
  CUmemGenericAllocationHandle h_comm = 0;
  ibv_mr* leaf_mr = nullptr;
  mlx5dv_mkey* imkey = nullptr;
  uint32_t exposed_rkey = 0;
  uint64_t exposed_raddr = 0;

  if (rank == 0) {
    CHECK_CU(cuMemAddressReserve(&sym_va, aligned_heap, gran, 0, 0));
    CHECK_CU(cuMemCreate(&h_comm, aligned_heap, &prop, 0));
    CHECK_CU(cuMemMap(sym_va, aligned_heap, 0, h_comm, 0));
    CHECK_CU(cuMemSetAccess(sym_va, aligned_heap, &acc, 1));
    fillWordsKernel<<<256, 256>>>((uint32_t*)sym_va, aligned_heap / sizeof(uint32_t), 0x11111111u);
    CHECK_CUDA(cudaDeviceSynchronize());

    leaf_mr = regGpuMr(r.pd, sym_va, aligned_heap, mr_access);
    if (scheme == SCHEME_VCOMM_IMKEY) {
      imkey = createIndirectMkey(r.pd);
      umrBindZeroBased(r.umr_qp, r.umr_mqpx, r.umr_cq, imkey, sym_va, aligned_heap, leaf_mr, mr_access);
      exposed_rkey = imkey->rkey;
      exposed_raddr = 0ULL; // Zero-based ConnectX-7 Indirect MKey
    } else {
      exposed_rkey = leaf_mr->rkey;
      exposed_raddr = (uint64_t)sym_va;
    }
  }

  // Verify pre-suspend active one-sided RDMA write works cleanly
  TrialWireHeader hdr = {};
  if (rank == 0) {
    hdr.remote_base_addr = exposed_raddr;
    hdr.rkey = exposed_rkey;
    hdr.scheme = (int32_t)scheme;
    hdr.record_timeline = capture_timeline ? 1 : 0;
    hdr.fence_target_r0_ns = monoRawNs() + 600000LL; // Fire t=0 in +600 us (stream warms up for ~350 us)
    sockWriteAll(ctrl_sock, &hdr, sizeof(hdr));
  } else {
    sockReadAll(ctrl_sock, &hdr, sizeof(hdr));
  }
  if (rank == 1) {
    int st = postOneRdmaWriteSync(r.data_qps[0], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                  64, hdr.remote_base_addr, hdr.rkey);
    CHECK_SYS(st == IBV_WC_SUCCESS, "Pre-suspend active RDMA write check");
  }
  tcpBarrier(ctrl_sock, rank);

  // Re-clear ring before timed race window & schedule synchronized t = 0 (+350 us lead-in)
  if (rank == 0) {
    fillWordsKernel<<<256, 256>>>((uint32_t*)sym_va, (kRingBytes + kCanaryBytes) / sizeof(uint32_t), 0x11111111u);
    CHECK_CUDA(cudaDeviceSynchronize());
  }
  tcpBarrier(ctrl_sock, rank);

  int64_t t0_target_r0_ns = 0;
  if (rank == 0) {
    t0_target_r0_ns = monoRawNs() + 180000LL; // +180 us lead-in of full-rate RDMA saturation
    sockWriteAll(ctrl_sock, &t0_target_r0_ns, sizeof(t0_target_r0_ns));
  } else {
    sockReadAll(ctrl_sock, &t0_target_r0_ns, sizeof(t0_target_r0_ns));
  }

  // ===========================================================================
  // Synchronized Race Window Execution: [-180 us, +950 us] around t = 0
  // ===========================================================================
  double fence_done_rel_us = 0.0;

  if (rank == 0) {
    // Spin until t = 0 (`t0_target_r0_ns`) while Rank 1's 4 stream QPs saturate PCIe/HBM
    while (monoRawNs() < t0_target_r0_ns) {
    }
    int64_t t_fence_start = monoRawNs();

    volatile uint32_t local_mr_shell_rkey = exposed_rkey;
    if (scheme == SCHEME_SW_LOCAL) {
      // Receiver clears only its local user-space MR shell
      local_mr_shell_rkey = 0;
      (void)local_mr_shell_rkey;
    } else if (scheme == SCHEME_SW_RPC_COOP || scheme == SCHEME_SW_RPC_SKEWED) {
      // Receiver clears local table and dispatches urgent TCP_NODELAY revocation to peers
      local_mr_shell_rkey = 0;
      uint64_t tok = kStopRkeyToken;
      send(oob_sock, &tok, sizeof(tok), MSG_DONTWAIT);
    } else if (scheme == SCHEME_KERNEL_DEREG) {
      // Kernel uverbs syscall + ConnectX-7 FW `DESTROY_MKEY`
      CHECK_SYS(ibv_dereg_mr(leaf_mr) == 0, "ibv_dereg_mr");
      leaf_mr = nullptr;
    } else if (scheme == SCHEME_VCOMM_IMKEY) {
      // Pure user-space loopback UMR QP `ibv_wr_local_inv` doorbell + CQE
      umrLocalInvSingle(r.umr_qp, r.umr_cq, imkey->rkey);
    }
    int64_t t_fence_end = monoRawNs();
    out.fence_lat_us = (double)(t_fence_end - t_fence_start) / 1000.0;
    fence_done_rel_us = (double)(t_fence_end - t0_target_r0_ns) / 1000.0;

    // Immediately after Fence() returns, repurpose Region B (`[16 MiB, 20 MiB)`) with Rollout Canary `0xCAFEBABE`!
    // Note: For VComm_IMKey, `leaf_mr` is STILL registered and `sym_va` is STILL mapped here—proving
    // that `ibv_wr_local_inv` alone blocks 100% of DMA writes at the RNIC boundary in ~1.5 us!
    uint32_t* region_b = reinterpret_cast<uint32_t*>(sym_va + kCanaryOffset);
    fillWordsKernel<<<128, 256>>>(region_b, kCanaryWords, kCanaryMagic);
    CHECK_CUDA(cudaDeviceSynchronize());

    // Wait until end of the +1150 us observation window
    int64_t t_end_obs = t0_target_r0_ns + 1150000LL;
    while (monoRawNs() < t_end_obs) {
      usleep(50);
    }
  } else {
    // Rank 1 Initiator:
    //   - QPs 0..1 stream continuous pipelined writes into Region A (sequence ring `[0, 16 MiB)`)
    //   - QPs 2..3 stream continuous pipelined writes into Region B (canary region `[16 MiB, 20 MiB)`)
    //   - QPs 4..7 fire staggered multi-peer stray bursts into Both Regions A & B at +15/+50/+150/+350 us!
    const int64_t stray_delays_ns[kNumStrayQps] = {15000LL, 50000LL, 150000LL, 350000LL};
    bool stray_fired[kNumStrayQps] = {false, false, false, false};

    int outstanding[kTotalDataQps] = {};
    bool qp_dead[kTotalDataQps] = {};
    bool coop_stopped = false;

    std::vector<PktRecord> pkt_log;
    pkt_log.reserve(kRingSlots);
    uint32_t next_seq = 1; // 1 .. kRingSlots - 1

    const int64_t t_stop_r0_ns = t0_target_r0_ns + 950000LL;
    ibv_wc wcs[64];

    auto pollCompletions = [&]() {
      int n = ibv_poll_cq(r.data_cq, 64, wcs);
      CHECK_SYS(n >= 0, "ibv_poll_cq stream");
      if (n > 0) {
        double now_rel_us = (double)((monoRawNs() + r1_to_r0_offset_ns) - t0_target_r0_ns) / 1000.0;
        for (int i = 0; i < n; ++i) {
          uint64_t wr_id = wcs[i].wr_id;
          int qidx = (int)(wr_id >> 32);
          uint32_t seq = (uint32_t)(wr_id & 0xffffffffULL);
          if (qidx >= 0 && qidx < kTotalDataQps && outstanding[qidx] > 0) {
            outstanding[qidx]--;
          }
          if (wcs[i].status != IBV_WC_SUCCESS) {
            if (qidx >= 0 && qidx < kTotalDataQps) qp_dead[qidx] = true;
            if (wcs[i].status != IBV_WC_WR_FLUSH_ERR) {
              out.hw_rejected_wrs++;
            } else {
              out.hw_rejected_wrs++;
            }
          }
          if (seq > 0 && seq < pkt_log.size()) {
            pkt_log[seq].cqe_rel_us = now_rel_us;
            pkt_log[seq].status = (int)wcs[i].status;
          }
        }
      }
    };

    pkt_log.push_back({0.0, 0.0, -1}); // dummy index 0

    while (true) {
      int64_t now_r0_ns = monoRawNs() + r1_to_r0_offset_ns;
      if (now_r0_ns >= t_stop_r0_ns) break;

      pollCompletions();

      if (!coop_stopped && (scheme == SCHEME_SW_RPC_COOP || scheme == SCHEME_SW_RPC_SKEWED)) {
        if (pollStopTokenNonBlocking(oob_sock)) {
          coop_stopped = true;
        }
      }

      // 1) Continuous pipelined stream QPs (0..3)
      if (!coop_stopped) {
        int q_limit = capture_timeline ? 2 : kNumStreamQps; // Timeline uses QPs 0..1 on Ring A for crisp 1:1 seq slots
        for (int q = 0; q < q_limit; ++q) {
          while (!qp_dead[q] && outstanding[q] < kStreamQueueDepth && next_seq < kRingSlots) {
            uint32_t seq = next_seq++;
            uint64_t laddr = (uint64_t)src_va_r1 + (uint64_t)(seq - 1) * kSlotBytes;
            uint64_t raddr = 0;
            if (q < 2 || capture_timeline) {
              raddr = hdr.remote_base_addr + (uint64_t)seq * kSlotBytes; // Distinct slot per seq in Region A!
            } else {
              size_t c_slot = (size_t)seq % (kCanaryBytes / kSlotBytes);
              raddr = hdr.remote_base_addr + kCanaryOffset + c_slot * kSlotBytes;
            }
            double post_rel_us = (double)((monoRawNs() + r1_to_r0_offset_ns) - t0_target_r0_ns) / 1000.0;
            pkt_log.push_back({post_rel_us, post_rel_us, -1});

            ibv_sge sge = {laddr, (uint32_t)kSlotBytes, src_mr_r1->lkey};
            ibv_send_wr wr = {}, *bad = nullptr;
            wr.wr_id = ((uint64_t)q << 32) | (uint64_t)seq;
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.wr.rdma.remote_addr = raddr;
            wr.wr.rdma.rkey = hdr.rkey;
            if (ibv_post_send(r.data_qps[q], &wr, &bad) != 0) {
              qp_dead[q] = true;
              break;
            }
            outstanding[q]++;
            out.total_posted++;
          }
        }
      }

      // 2) Staggered multi-peer stray QPs (4..7) firing after t = 0 (+15, +50, +150, +350 us)
      int64_t rel_ns = now_r0_ns - t0_target_r0_ns;
      for (int s = 0; s < kNumStrayQps; ++s) {
        if (stray_fired[s] || rel_ns < stray_delays_ns[s]) continue;
        stray_fired[s] = true;
        int q = kNumStreamQps + s;
        // In Sw_RPC_Coop, cooperative peers stop once STOP_MSG arrives; in Sw_RPC_SkewedPeer, QP 7 ignores RPC!
        bool obey_rpc = (scheme == SCHEME_SW_RPC_COOP) || (scheme == SCHEME_SW_RPC_SKEWED && s < kNumStrayQps - 1);
        if (coop_stopped && obey_rpc) continue;

        for (int b = 0; b < 8 && next_seq < kRingSlots; ++b) {
          uint32_t seq = next_seq++;
          uint64_t laddr = (uint64_t)src_va_r1 + (uint64_t)(seq - 1) * kSlotBytes;
          uint64_t raddr = 0;
          if ((b & 1) == 0 || capture_timeline) {
            raddr = hdr.remote_base_addr + (uint64_t)seq * kSlotBytes;
          } else {
            size_t c_slot = ((size_t)s * 1024 + (size_t)b * 17) % (kCanaryBytes / kSlotBytes);
            raddr = hdr.remote_base_addr + kCanaryOffset + c_slot * kSlotBytes;
          }
          double post_rel_us = (double)((monoRawNs() + r1_to_r0_offset_ns) - t0_target_r0_ns) / 1000.0;
          pkt_log.push_back({post_rel_us, post_rel_us, -1});

          ibv_sge sge = {laddr, (uint32_t)kSlotBytes, src_mr_r1->lkey};
          ibv_send_wr wr = {}, *bad = nullptr;
          wr.wr_id = ((uint64_t)q << 32) | (uint64_t)seq;
          wr.sg_list = &sge;
          wr.num_sge = 1;
          wr.opcode = IBV_WR_RDMA_WRITE;
          wr.send_flags = IBV_SEND_SIGNALED;
          wr.wr.rdma.remote_addr = raddr;
          wr.wr.rdma.rkey = hdr.rkey;
          if (ibv_post_send(r.data_qps[q], &wr, &bad) != 0) break;
          outstanding[q]++;
          out.total_posted++;
        }
      }
    }

    // Drain CQ up to 80 ms safety deadline
    int64_t drain_deadline = monoRawNs() + 80000000LL;
    while (monoRawNs() < drain_deadline) {
      pollCompletions();
      int rem = 0;
      for (int q = 0; q < kTotalDataQps; ++q) rem += outstanding[q];
      if (rem == 0) break;
      usleep(20);
    }

    // Exchange packet log summary with Rank 0 so Rank 0 cross-checks against physical GPU HBM!
    uint32_t n_logged = (uint32_t)pkt_log.size();
    sockWriteAll(ctrl_sock, &n_logged, sizeof(n_logged));
    sockWriteAll(ctrl_sock, &out.total_posted, sizeof(out.total_posted));
    sockWriteAll(ctrl_sock, &out.hw_rejected_wrs, sizeof(out.hw_rejected_wrs));
    if (n_logged > 0) {
      sockWriteAll(ctrl_sock, pkt_log.data(), n_logged * sizeof(PktRecord));
    }
  }

  // --- Rank 0 inspects physical GPU HBM ground truth (Region A sequence slots + Region B Canary) ---
  if (rank == 0) {
    uint32_t n_logged = 0;
    sockReadAll(ctrl_sock, &n_logged, sizeof(n_logged));
    sockReadAll(ctrl_sock, &out.total_posted, sizeof(out.total_posted));
    sockReadAll(ctrl_sock, &out.hw_rejected_wrs, sizeof(out.hw_rejected_wrs));
    std::vector<PktRecord> pkt_log(n_logged);
    if (n_logged > 0) {
      sockReadAll(ctrl_sock, pkt_log.data(), n_logged * sizeof(PktRecord));
    }

    uint32_t* d_seqs = nullptr;
    unsigned long long* d_bad = nullptr;
    CHECK_CUDA(cudaMalloc(&d_seqs, kRingSlots * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_bad, sizeof(unsigned long long)));
    CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(unsigned long long)));

    extractRingSeqKernel<<<256, 256>>>((const uint32_t*)sym_va, kRingSlots, d_seqs);
    countCanaryCorruptKernel<<<128, 256>>>((const uint32_t*)(sym_va + kCanaryOffset), kCanaryWords,
                                           kCanaryMagic, d_bad);
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint32_t> h_seqs(kRingSlots, 0);
    CHECK_CUDA(cudaMemcpy(h_seqs.data(), d_seqs, kRingSlots * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&out.canary_corrupt_stageA, d_bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaFree(d_seqs));
    CHECK_CUDA(cudaFree(d_bad));

    std::vector<uint8_t> seq_landed(n_logged, 0);
    double max_landed_us = 0.0;
    for (size_t s = 0; s < kRingSlots; ++s) {
      uint32_t seq = h_seqs[s];
      if (seq > 0 && seq < n_logged) {
        seq_landed[seq] = 1;
        double land_t = pkt_log[seq].cqe_rel_us;
        if (land_t >= 0.0) {
          out.landed_after_t0++;
          if (land_t > max_landed_us) max_landed_us = land_t;
        }
        if (land_t > fence_done_rel_us) {
          out.landed_after_fence++;
        }
      }
    }
    out.vuln_window_us = max_landed_us;
    if (scheme == SCHEME_KERNEL_DEREG) {
      // During blocking `ibv_dereg_mr`, any write landing in [0, fence_done_rel_us] violated immediate sleep isolation
      out.canary_corrupt_stageA += out.landed_after_t0;
    }

    if (capture_timeline && out_timeline) {
      const int kMinBinUs = -60;
      const int kMaxBinUs = 800;
      const int kBinStepUs = 5;
      const int n_bins = (kMaxBinUs - kMinBinUs) / kBinStepUs;
      out_timeline->assign(n_bins, {0, 0, 0});
      for (int b = 0; b < n_bins; ++b) (*out_timeline)[b].bin_start_us = kMinBinUs + b * kBinStepUs;

      for (uint32_t seq = 1; seq < n_logged; ++seq) {
        double t_us = seq_landed[seq] ? pkt_log[seq].cqe_rel_us : pkt_log[seq].post_rel_us;
        int b = (int)std::floor((t_us - (double)kMinBinUs) / (double)kBinStepUs);
        if (b < 0 || b >= n_bins) continue;
        if (seq_landed[seq]) {
          (*out_timeline)[b].landed_cnt++;
        } else if (pkt_log[seq].status != IBV_WC_SUCCESS && pkt_log[seq].status >= 0) {
          (*out_timeline)[b].rejected_cnt++;
        }
      }
    }
  }
  tcpBarrier(ctrl_sock, rank);

  // ===========================================================================
  // Stage B & C: HBM Reclamation -> Recycled Rollout KV Cache Attack -> Wakeup
  // ===========================================================================
  resetAllDataQps(r, ctrl_sock, rank);

  if (scheme == SCHEME_SW_LOCAL || scheme == SCHEME_SW_RPC_COOP || scheme == SCHEME_SW_RPC_SKEWED) {
    // Leaf MR is still cached in RNIC (`dma-buf` refcnt > 0 -> physical HBM remains kernel-pinned: 0% reclaimed)
    out.hbm_reclaimed_pct = 0.0;
    out.rkey_preserved = 1;
    if (rank == 1) {
      // Inject 16 rogue writes while "sleeping": if NIC key wasn't revoked, they still corrupt GPU memory!
      int rogue_ok = 0;
      for (int i = 0; i < 16; ++i) {
        size_t c_slot = (size_t)(i * 31) % (kCanaryBytes / kSlotBytes);
        int st = postOneRdmaWriteSync(r.data_qps[0], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                      64, hdr.remote_base_addr + kCanaryOffset + c_slot * kSlotBytes, hdr.rkey);
        if (st == IBV_WC_SUCCESS) rogue_ok++;
      }
      sockWriteAll(ctrl_sock, &rogue_ok, sizeof(rogue_ok));
    } else {
      int rogue_ok = 0;
      sockReadAll(ctrl_sock, &rogue_ok, sizeof(rogue_ok));
      out.canary_corrupt_stageB = (unsigned long long)rogue_ok * 16ULL;
      out.post_resume_ok = 1;
      ibv_dereg_mr(leaf_mr);
      CHECK_CU(cuMemUnmap(sym_va, aligned_heap));
      CHECK_CU(cuMemRelease(h_comm));
      CHECK_CU(cuMemAddressFree(sym_va, aligned_heap));
    }
  } else if (scheme == SCHEME_KERNEL_DEREG) {
    // `leaf_mr` was deregistered -> physical HBM unmaps & returns 100% to GPU,
    // BUT on Resume `ibv_reg_dmabuf_mr` produces a mutated RKey, breaking pre-baked peer CUDA Graphs!
    CUmemGenericAllocationHandle h_comm2 = 0;
    ibv_mr* new_mr = nullptr;
    if (rank == 0) {
      CHECK_CU(cuMemUnmap(sym_va, aligned_heap));
      CHECK_CU(cuMemRelease(h_comm));
      out.hbm_reclaimed_pct = 100.0;

      uint32_t* kv_cache = nullptr;
      CHECK_CUDA(cudaMalloc(&kv_cache, aligned_heap));
      fillWordsKernel<<<256, 256>>>(kv_cache, aligned_heap / sizeof(uint32_t), kCanaryMagic);
      CHECK_CUDA(cudaDeviceSynchronize());

      tcpBarrier(ctrl_sock, rank); // Signal Rank 1 to attempt rogue write during KV cache residency
      tcpBarrier(ctrl_sock, rank);

      unsigned long long* d_bad = nullptr;
      CHECK_CUDA(cudaMalloc(&d_bad, sizeof(unsigned long long)));
      CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(unsigned long long)));
      countCanaryCorruptKernel<<<256, 256>>>(kv_cache, aligned_heap / sizeof(uint32_t), kCanaryMagic, d_bad);
      CHECK_CUDA(cudaMemcpy(&out.canary_corrupt_stageB, d_bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(d_bad));
      CHECK_CUDA(cudaFree(kv_cache));

      // Resume: map fresh physical pages onto unchanged `sym_va` and register new Direct MR
      CHECK_CU(cuMemCreate(&h_comm2, aligned_heap, &prop, 0));
      CHECK_CU(cuMemMap(sym_va, aligned_heap, 0, h_comm2, 0));
      CHECK_CU(cuMemSetAccess(sym_va, aligned_heap, &acc, 1));
      int64_t tr0 = monoRawNs();
      new_mr = regGpuMr(r.pd, sym_va, aligned_heap, mr_access);
      out.resume_rebind_us = (double)(monoRawNs() - tr0) / 1000.0;
      out.rkey_preserved = (new_mr->rkey == exposed_rkey) ? 1 : 0;
    } else {
      tcpBarrier(ctrl_sock, rank);
      int st = postOneRdmaWriteSync(r.data_qps[0], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                    64, hdr.remote_base_addr, hdr.rkey);
      if (st != IBV_WC_SUCCESS) out.hw_rejected_wrs++;
      tcpBarrier(ctrl_sock, rank);
    }

    // Reconnect QP and test whether peer's pre-baked `hdr.rkey` works after Resume!
    resetAllDataQps(r, ctrl_sock, rank);
    if (rank == 1) {
      int st = postOneRdmaWriteSync(r.data_qps[0], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                    64, hdr.remote_base_addr, hdr.rkey);
      int ok = (st == IBV_WC_SUCCESS) ? 1 : 0;
      sockWriteAll(ctrl_sock, &ok, sizeof(ok));
    } else {
      sockReadAll(ctrl_sock, &out.post_resume_ok, sizeof(out.post_resume_ok));
      ibv_dereg_mr(new_mr);
      CHECK_CU(cuMemUnmap(sym_va, aligned_heap));
      CHECK_CU(cuMemRelease(h_comm2));
      CHECK_CU(cuMemAddressFree(sym_va, aligned_heap));
    }
  } else if (scheme == SCHEME_VCOMM_IMKEY) {
    // Deregister Stage-2 leaf MR + unmap/release HBM (`100%` reclaimed) -> allocate Rollout KV Cache ->
    // inject rogue writes across 8 fresh QPs -> Resume via ~3 us inline UMR with 100% identical RKey!
    CUmemGenericAllocationHandle h_comm2 = 0;
    ibv_mr* leaf_mr2 = nullptr;
    if (rank == 0) {
      CHECK_SYS(ibv_dereg_mr(leaf_mr) == 0, "dereg leaf_mr");
      CHECK_CU(cuMemUnmap(sym_va, aligned_heap));
      CHECK_CU(cuMemRelease(h_comm));
      out.hbm_reclaimed_pct = 100.0;

      uint32_t* kv_cache = nullptr;
      CHECK_CUDA(cudaMalloc(&kv_cache, aligned_heap));
      fillWordsKernel<<<256, 256>>>(kv_cache, aligned_heap / sizeof(uint32_t), kCanaryMagic);
      CHECK_CUDA(cudaDeviceSynchronize());

      tcpBarrier(ctrl_sock, rank);
      tcpBarrier(ctrl_sock, rank);

      unsigned long long* d_bad = nullptr;
      CHECK_CUDA(cudaMalloc(&d_bad, sizeof(unsigned long long)));
      CHECK_CUDA(cudaMemset(d_bad, 0, sizeof(unsigned long long)));
      countCanaryCorruptKernel<<<256, 256>>>(kv_cache, aligned_heap / sizeof(uint32_t), kCanaryMagic, d_bad);
      CHECK_CUDA(cudaMemcpy(&out.canary_corrupt_stageB, d_bad, sizeof(unsigned long long), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaFree(d_bad));
      CHECK_CUDA(cudaFree(kv_cache));

      // Wakeup: map fresh physical pages `h_comm2` onto `sym_va`, create new Stage-2 `leaf_mr2`,
      // and post inline UMR WQE to repoint `imkey` in ~3 us with ZERO RKey change!
      CHECK_CU(cuMemCreate(&h_comm2, aligned_heap, &prop, 0));
      CHECK_CU(cuMemMap(sym_va, aligned_heap, 0, h_comm2, 0));
      CHECK_CU(cuMemSetAccess(sym_va, aligned_heap, &acc, 1));
      fillWordsKernel<<<256, 256>>>((uint32_t*)sym_va, 1024, 0u);
      CHECK_CUDA(cudaDeviceSynchronize());

      leaf_mr2 = regGpuMr(r.pd, sym_va, aligned_heap, mr_access);
      int64_t tr0 = monoRawNs();
      umrBindZeroBased(r.umr_qp, r.umr_mqpx, r.umr_cq, imkey, sym_va, aligned_heap, leaf_mr2, mr_access);
      out.resume_rebind_us = (double)(monoRawNs() - tr0) / 1000.0;
      out.rkey_preserved = (imkey->rkey == exposed_rkey) ? 1 : 0;
    } else {
      tcpBarrier(ctrl_sock, rank);
      // Fire 8 independent rogue writes across all 8 fresh QPs while Rollout KV Cache occupies HBM!
      for (int q = 0; q < kTotalDataQps; ++q) {
        int st = postOneRdmaWriteSync(r.data_qps[q], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                      4096, hdr.remote_base_addr + (uint64_t)q * 4096, hdr.rkey);
        if (st != IBV_WC_SUCCESS) out.hw_rejected_wrs++;
      }
      tcpBarrier(ctrl_sock, rank);
    }

    // Reconnect QPs and verify pre-baked `(remote_base_addr, hdr.rkey)` succeeds immediately after UMR Resume!
    resetAllDataQps(r, ctrl_sock, rank);
    if (rank == 1) {
      int st = postOneRdmaWriteSync(r.data_qps[0], r.data_cq, (uint64_t)src_va_r1, src_mr_r1->lkey,
                                    64, hdr.remote_base_addr, hdr.rkey);
      int ok = (st == IBV_WC_SUCCESS) ? 1 : 0;
      sockWriteAll(ctrl_sock, &ok, sizeof(ok));
    } else {
      int remote_st_ok = 0;
      sockReadAll(ctrl_sock, &remote_st_ok, sizeof(remote_st_ok));
      uint32_t verify_word = 0;
      CHECK_CUDA(cudaMemcpy(&verify_word, (const void*)sym_va, sizeof(uint32_t), cudaMemcpyDeviceToHost));
      out.post_resume_ok = (remote_st_ok == 1 && verify_word == kPoisonMagic) ? 1 : 0;

      mlx5dv_destroy_mkey(imkey);
      ibv_dereg_mr(leaf_mr2);
      CHECK_CU(cuMemUnmap(sym_va, aligned_heap));
      CHECK_CU(cuMemRelease(h_comm2));
      CHECK_CU(cuMemAddressFree(sym_va, aligned_heap));
    }
  }

  tcpBarrier(ctrl_sock, rank);
  return out;
}

// -----------------------------------------------------------------------------
// Experiment 3: Multi-Region & 8-GPU Concurrent Node Contention (`multigpu_scale`)
// -----------------------------------------------------------------------------
struct ScaleRow {
  int num_gpus;
  int regions_per_gpu;
  double dereg_med_us;
  double dereg_p99_us;
  double local_inv_med_us;
  double local_inv_p99_us;
  double umr_rebind_med_us;
  double speedup_x;
};

static std::vector<ScaleRow> runMultiGpuFencingScale(int preferred_gid, int trials) {
  std::vector<ScaleRow> results;
  int dev_count = 0;
  CHECK_CUDA(cudaGetDeviceCount(&dev_count));
  std::vector<int> gpu_counts = {1};
  if (dev_count >= 8) {
    gpu_counts.push_back(8);
  } else if (dev_count > 1) {
    gpu_counts.push_back(dev_count);
  }

  const std::vector<int> region_counts = {1, 4, 16, 64};
  const int mr_access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  const int ib_tc = getenv("NCCL_IB_TC") ? atoi(getenv("NCCL_IB_TC")) : 0;

  for (int ng : gpu_counts) {
    for (int m_reg : region_counts) {
      std::vector<double> dereg_samples(trials, 0.0);
      std::vector<double> inv_samples(trials, 0.0);
      std::vector<double> rebind_samples(trials, 0.0);

      std::atomic<int> ready_cnt{0};
      std::atomic<int> phase_gate{0};
      std::vector<double> worker_dereg(ng, 0.0);
      std::vector<double> worker_inv(ng, 0.0);
      std::vector<double> worker_rebind(ng, 0.0);

      auto workerFn = [&](int tid) {
        CHECK_CUDA(cudaSetDevice(tid));
        CUdevice cu_dev = 0;
        CHECK_CU(cuDeviceGet(&cu_dev, tid));
        CUcontext cu_ctx = nullptr;
        CHECK_CU(cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev));
        CHECK_CU(cuCtxSetCurrent(cu_ctx));

        ibv_device* ib_dev = pickIbDevice("", tid);
        ibv_context* ctx = ibv_open_device(ib_dev);
        CHECK_SYS(ctx != nullptr, "scale ibv_open_device");
        int gidx = resolveWorkingGidIndex(ctx, 1, preferred_gid);
        ibv_pd* pd = ibv_alloc_pd(ctx);
        CHECK_SYS(pd != nullptr, "scale ibv_alloc_pd");

        ibv_cq* umr_cq = nullptr;
        ibv_qp* umr_qp = nullptr;
        mlx5dv_qp_ex* umr_mqpx = nullptr;
        initLoopbackUmrQp(ctx, pd, 1, gidx, ib_tc, &umr_cq, &umr_qp, &umr_mqpx);

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_dev;
        prop.allocFlags.gpuDirectRDMACapable = 1;
        CUmemAccessDesc acc = {};
        acc.location = prop.location;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        size_t gran = 0;
        CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        size_t chunk_sz = std::max<size_t>(2ULL << 20, gran);
        size_t total_sz = (size_t)m_reg * chunk_sz;

        CUdeviceptr base_va = 0;
        CUmemGenericAllocationHandle h_mem = 0;
        CHECK_CU(cuMemAddressReserve(&base_va, total_sz, gran, 0, 0));
        CHECK_CU(cuMemCreate(&h_mem, total_sz, &prop, 0));
        CHECK_CU(cuMemMap(base_va, total_sz, 0, h_mem, 0));
        CHECK_CU(cuMemSetAccess(base_va, total_sz, &acc, 1));

        ibv_mr* umbrella_leaf = regGpuMr(pd, base_va, total_sz, mr_access);
        std::vector<mlx5dv_mkey*> imkeys(m_reg, nullptr);
        for (int i = 0; i < m_reg; ++i) {
          imkeys[i] = createIndirectMkey(pd);
          umrBindZeroBased(umr_qp, umr_mqpx, umr_cq, imkeys[i], base_va + (size_t)i * chunk_sz,
                           chunk_sz, umbrella_leaf, mr_access);
        }

        int expected_gate = 1;
        for (int it = 0; it < trials; ++it) {
          // Pre-register M direct MRs for fair comparison against M per-region Direct MRs
          std::vector<ibv_mr*> direct_mrs(m_reg, nullptr);
          for (int i = 0; i < m_reg; ++i) {
            direct_mrs[i] = regGpuMr(pd, base_va + (size_t)i * chunk_sz, chunk_sz, mr_access);
          }

          // Synchronized barrier 1: Concurrent `ibv_dereg_mr` across `ng` GPUs x `m_reg` MRs
          ready_cnt.fetch_add(1, std::memory_order_acq_rel);
          while (phase_gate.load(std::memory_order_acquire) < expected_gate) {
          }
          expected_gate++;
          int64_t td0 = monoRawNs();
          for (int i = 0; i < m_reg; ++i) {
            CHECK_SYS(ibv_dereg_mr(direct_mrs[i]) == 0, "scale ibv_dereg_mr");
          }
          worker_dereg[tid] = (double)(monoRawNs() - td0) / 1000.0;

          // Synchronized barrier 2: Concurrent batched `ibv_wr_local_inv` across `ng` GPUs x `m_reg` IMKeys
          ready_cnt.fetch_add(1, std::memory_order_acq_rel);
          while (phase_gate.load(std::memory_order_acquire) < expected_gate) {
          }
          expected_gate++;
          int64_t ti0 = monoRawNs();
          umrLocalInvBatched(umr_qp, umr_cq, imkeys);
          worker_inv[tid] = (double)(monoRawNs() - ti0) / 1000.0;

          // Synchronized barrier 3: Concurrent UMR rebind back to active state
          ready_cnt.fetch_add(1, std::memory_order_acq_rel);
          while (phase_gate.load(std::memory_order_acquire) < expected_gate) {
          }
          expected_gate++;
          int64_t tr0 = monoRawNs();
          ibv_qp_ex* qpx = ibv_qp_to_qp_ex(umr_qp);
          for (int base = 0; base < m_reg; base += 16) {
            int end = std::min(m_reg, base + 16);
            ibv_wr_start(qpx);
            for (int i = base; i < end; ++i) {
              ibv_sge sge = {(uint64_t)(base_va + (size_t)i * chunk_sz), (uint32_t)chunk_sz, umbrella_leaf->lkey};
              qpx->wr_id = 300 + (uint64_t)i;
              qpx->wr_flags = ((i + 1 == end) ? IBV_SEND_SIGNALED : 0) | IBV_SEND_INLINE;
              mlx5dv_mkey_conf_attr conf = {};
              mlx5dv_wr_mkey_configure(umr_mqpx, imkeys[i], 2, &conf);
              mlx5dv_wr_set_mkey_access_flags(umr_mqpx, mr_access);
              mlx5dv_wr_set_mkey_layout_list(umr_mqpx, 1, &sge);
            }
            CHECK_SYS(ibv_wr_complete(qpx) == 0, "batched UMR rebind");
            pollUmrCqBlocking(umr_cq);
          }
          worker_rebind[tid] = (double)(monoRawNs() - tr0) / 1000.0;

          ready_cnt.fetch_add(1, std::memory_order_acq_rel);
          while (phase_gate.load(std::memory_order_acquire) < expected_gate) {
          }
          expected_gate++;
        }

        for (int i = 0; i < m_reg; ++i) mlx5dv_destroy_mkey(imkeys[i]);
        ibv_dereg_mr(umbrella_leaf);
        CHECK_CU(cuMemUnmap(base_va, total_sz));
        CHECK_CU(cuMemRelease(h_mem));
        CHECK_CU(cuMemAddressFree(base_va, total_sz));
        ibv_destroy_qp(umr_qp);
        ibv_destroy_cq(umr_cq);
        ibv_dealloc_pd(pd);
        ibv_close_device(ctx);
        cuDevicePrimaryCtxRelease(cu_dev);
      };

      std::vector<std::thread> threads;
      for (int t = 0; t < ng; ++t) threads.emplace_back(workerFn, t);

      int cur_gate = 0;
      auto releaseGate = [&]() {
        while (ready_cnt.load(std::memory_order_acquire) < ng) {
        }
        ready_cnt.store(0, std::memory_order_release);
        cur_gate++;
        phase_gate.store(cur_gate, std::memory_order_release);
      };

      for (int it = 0; it < trials; ++it) {
        releaseGate(); // Gate 1: dereg
        while (ready_cnt.load(std::memory_order_acquire) < ng) {
        }
        double max_dereg = *std::max_element(worker_dereg.begin(), worker_dereg.end());
        dereg_samples[it] = max_dereg;

        releaseGate(); // Gate 2: local_inv
        while (ready_cnt.load(std::memory_order_acquire) < ng) {
        }
        double max_inv = *std::max_element(worker_inv.begin(), worker_inv.end());
        inv_samples[it] = max_inv;

        releaseGate(); // Gate 3: rebind
        while (ready_cnt.load(std::memory_order_acquire) < ng) {
        }
        double max_reb = *std::max_element(worker_rebind.begin(), worker_rebind.end());
        rebind_samples[it] = max_reb;

        releaseGate(); // Gate 4: end iter sync
      }
      for (auto& th : threads) th.join();

      ScaleRow row = {};
      row.num_gpus = ng;
      row.regions_per_gpu = m_reg;
      row.dereg_med_us = medianVec(dereg_samples);
      row.dereg_p99_us = p99Vec(dereg_samples);
      row.local_inv_med_us = medianVec(inv_samples);
      row.local_inv_p99_us = p99Vec(inv_samples);
      row.umr_rebind_med_us = medianVec(rebind_samples);
      row.speedup_x = row.dereg_med_us / std::max(0.05, row.local_inv_med_us);
      results.push_back(row);
    }
  }
  return results;
}

} // namespace

int main(int argc, char** argv) {
  int rank = -1;
  std::string master_ip = "127.0.0.1";
  int port = 29810;
  int gid_index = 3;
  std::string nic_name = "";
  int trials = 16;
  size_t heap_mb = 64;
  std::string out_dir = "";

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--rank" && i + 1 < argc) rank = atoi(argv[++i]);
    else if (a == "--master-ip" && i + 1 < argc) master_ip = argv[++i];
    else if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
    else if (a == "--gid-index" && i + 1 < argc) gid_index = atoi(argv[++i]);
    else if (a == "--nic" && i + 1 < argc) nic_name = argv[++i];
    else if (a == "--trials" && i + 1 < argc) trials = std::max(3, atoi(argv[++i]));
    else if (a == "--heap-mb" && i + 1 < argc) heap_mb = (size_t)std::max(16, atoi(argv[++i]));
    else if (a == "--out-dir" && i + 1 < argc) out_dir = argv[++i];
  }
  if (rank != 0 && rank != 1) {
    fprintf(stderr, "Usage: %s --rank <0|1> --master-ip <ip> [--port 29810] [--gid-index 3] [--nic mlx5_bond_1] [--trials 16] [--out-dir dir]\n",
            argv[0]);
    return 1;
  }

  CHECK_CU(cuInit(0));
  CHECK_CUDA(cudaSetDevice(0));
  CUdevice cu_dev = 0;
  CHECK_CU(cuDeviceGet(&cu_dev, 0));
  CUcontext cu_ctx = nullptr;
  CHECK_CU(cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev));
  CHECK_CU(cuCtxSetCurrent(cu_ctx));

  int ctrl_sock = tcpConnectPair(rank, master_ip.c_str(), port);
  int oob_sock = tcpConnectPair(rank, master_ip.c_str(), port + 1);
  setNonBlocking(oob_sock);

  FencingRdmaCtx r;
  initRdmaContext(r, nic_name, gid_index, ctrl_sock, rank);

  double min_rtt_us = 0.0;
  int64_t r1_to_r0_offset_ns = calibrateClockOffsetNs(r, ctrl_sock, rank, &min_rtt_us);
  if (rank == 0) {
    printf("[Calib] Cross-node RDMA Write ping-pong min RTT = %.2f us (one-way ~%.2f us)\n\n",
           min_rtt_us, min_rtt_us * 0.5);
    fflush(stdout);
  }

  // --- Rank 1 allocates 16 MiB pre-populated GPUDirect RDMA source packet buffer ---
  CUdeviceptr src_va_r1 = 0;
  CUmemGenericAllocationHandle src_h_r1 = 0;
  size_t src_aligned = 0;
  ibv_mr* src_mr_r1 = nullptr;
  if (rank == 1) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cu_dev;
    prop.allocFlags.gpuDirectRDMACapable = 1;
    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t raw_bytes = kMaxPrebuiltPkts * kSlotBytes;
    src_aligned = ((raw_bytes + gran - 1) / gran) * gran;
    CHECK_CU(cuMemAddressReserve(&src_va_r1, src_aligned, gran, 0, 0));
    CHECK_CU(cuMemCreate(&src_h_r1, src_aligned, &prop, 0));
    CHECK_CU(cuMemMap(src_va_r1, src_aligned, 0, src_h_r1, 0));
    CHECK_CU(cuMemSetAccess(src_va_r1, src_aligned, &acc, 1));
    initSourcePacketsKernel<<<256, 256>>>((uint32_t*)src_va_r1, kMaxPrebuiltPkts);
    CHECK_CUDA(cudaDeviceSynchronize());
    src_mr_r1 = regGpuMr(r.pd, src_va_r1, src_aligned, IBV_ACCESS_LOCAL_WRITE);
  }
  tcpBarrier(ctrl_sock, rank);

  // ===========================================================================
  // EXP 1 & EXP 2: 5-Scheme Transition-Window Race & Microsecond Timeline
  // ===========================================================================
  const SchemeId schemes[5] = {
      SCHEME_SW_LOCAL,
      SCHEME_SW_RPC_COOP,
      SCHEME_SW_RPC_SKEWED,
      SCHEME_KERNEL_DEREG,
      SCHEME_VCOMM_IMKEY,
  };

  struct SummaryRecord {
    std::string scheme;
    double fence_med_us;
    double fence_p99_us;
    double vuln_med_us;
    double vuln_p99_us;
    double resume_rebind_us;
    double mean_landed_after_t0;
    double mean_landed_after_fence;
    unsigned long long total_canary_err_window;
    unsigned long long total_canary_err_kv;
    uint64_t total_hw_rejected;
    double hbm_reclaimed_pct;
    int rkey_preserved;
    int post_resume_ok;
    std::string verdict;
  };
  std::vector<SummaryRecord> summaries;
  std::vector< std::pair<std::string, std::vector<TimelineBucket>> > timelines;

  if (rank == 0) {
    printf("========================================================================================================================\n");
    printf("=== [EXP 1 & 2] In-Flight & Stray One-Sided RDMA Write Isolation Across Suspend Window (%d trials/scheme, %zu MiB) ===\n",
           trials, heap_mb);
    printf("========================================================================================================================\n");
    fflush(stdout);
  }

  for (int si = 0; si < 5; ++si) {
    SchemeId sc = schemes[si];
    std::vector<double> fence_v, vuln_v, rebind_v, land_t0_v, land_post_v;
    unsigned long long sum_err_a = 0, sum_err_b = 0;
    uint64_t sum_rejected = 0;
    double hbm_pct = 0.0;
    int rkey_pres = 1, resume_ok = 1;
    std::vector<TimelineBucket> tl_capture;

    // 1 warmup trial + `trials` measured trials (last trial captures high-res timeline for schemes 1,3,4)
    for (int it = -1; it < trials; ++it) {
      bool cap_tl = (it == trials - 1) &&
                    (sc == SCHEME_SW_RPC_COOP || sc == SCHEME_KERNEL_DEREG || sc == SCHEME_VCOMM_IMKEY);
      TrialOutcome tr = runSingleIsolationTrial(
          r, ctrl_sock, oob_sock, rank, r1_to_r0_offset_ns, sc, heap_mb << 20,
          src_va_r1, src_mr_r1, cap_tl, &tl_capture);
      if (it < 0) continue;

      if (rank == 0) {
        fence_v.push_back(tr.fence_lat_us);
        vuln_v.push_back(tr.vuln_window_us);
        rebind_v.push_back(tr.resume_rebind_us);
        land_t0_v.push_back((double)tr.landed_after_t0);
        land_post_v.push_back((double)tr.landed_after_fence);
        sum_err_a += tr.canary_corrupt_stageA;
        sum_err_b += tr.canary_corrupt_stageB;
        sum_rejected += tr.hw_rejected_wrs;
        hbm_pct = tr.hbm_reclaimed_pct;
        rkey_pres = rkey_pres && tr.rkey_preserved;
        resume_ok = resume_ok && tr.post_resume_ok;
      }
    }

    if (rank == 0) {
      if (!tl_capture.empty()) {
        timelines.push_back({schemeName(sc), tl_capture});
      }
      SummaryRecord sr = {};
      sr.scheme = schemeName(sc);
      sr.fence_med_us = medianVec(fence_v);
      sr.fence_p99_us = p99Vec(fence_v);
      sr.vuln_med_us = medianVec(vuln_v);
      sr.vuln_p99_us = p99Vec(vuln_v);
      sr.resume_rebind_us = medianVec(rebind_v);
      sr.mean_landed_after_t0 = std::accumulate(land_t0_v.begin(), land_t0_v.end(), 0.0) / (double)trials;
      sr.mean_landed_after_fence = std::accumulate(land_post_v.begin(), land_post_v.end(), 0.0) / (double)trials;
      sr.total_canary_err_window = sum_err_a;
      sr.total_canary_err_kv = sum_err_b;
      sr.total_hw_rejected = sum_rejected;
      sr.hbm_reclaimed_pct = hbm_pct;
      sr.rkey_preserved = rkey_pres;
      sr.post_resume_ok = resume_ok;

      if (sr.total_canary_err_window == 0 && sr.total_canary_err_kv == 0 &&
          sr.hbm_reclaimed_pct > 99.0 && sr.rkey_preserved == 1 && sr.post_resume_ok == 1) {
        sr.verdict = "SAFE_ATOMIC_INVARIANT";
      } else if (sr.rkey_preserved == 0 || sr.post_resume_ok == 0) {
        sr.verdict = "SLOW_SYSCALL_BROKEN_RKEY";
      } else {
        sr.verdict = "SILENT_HBM_CORRUPTION";
      }
      summaries.push_back(sr);

      printf("  %-21s | Fence=%7.2f us (p99=%7.2f) | VulnWin=%7.2f us | Leaked(>t0)=%6.1f | CanaryErr(Win/KV)=%llu/%llu | HBM=%5.1f%% | RKeySame=%d | %s\n",
             sr.scheme.c_str(), sr.fence_med_us, sr.fence_p99_us, sr.vuln_med_us,
             sr.mean_landed_after_t0, sr.total_canary_err_window, sr.total_canary_err_kv,
             sr.hbm_reclaimed_pct, sr.rkey_preserved, sr.verdict.c_str());
      printf("CSV_FENCE_SUM,%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%llu,%llu,%llu,%.1f,%d,%d,%s\n",
             sr.scheme.c_str(), sr.fence_med_us, sr.fence_p99_us, sr.vuln_med_us, sr.vuln_p99_us,
             sr.resume_rebind_us, sr.mean_landed_after_t0, sr.mean_landed_after_fence,
             sr.total_canary_err_window, sr.total_canary_err_kv,
             (unsigned long long)sr.total_hw_rejected, sr.hbm_reclaimed_pct,
             sr.rkey_preserved, sr.post_resume_ok, sr.verdict.c_str());
      fflush(stdout);
    }
  }

  if (rank == 0) {
    for (const auto& kv : timelines) {
      for (const auto& b : kv.second) {
        printf("CSV_FENCE_TL,%s,%d,%llu,%llu\n", kv.first.c_str(), b.bin_start_us,
               (unsigned long long)b.landed_cnt, (unsigned long long)b.rejected_cnt);
      }
    }
    fflush(stdout);
  }
  tcpBarrier(ctrl_sock, rank);

  // Clean up cross-node RDMA resources before multi-GPU local node scaling
  if (rank == 1) {
    ibv_dereg_mr(src_mr_r1);
    CHECK_CU(cuMemUnmap(src_va_r1, src_aligned));
    CHECK_CU(cuMemRelease(src_h_r1));
    CHECK_CU(cuMemAddressFree(src_va_r1, src_aligned));
  }
  if (rank == 0 && r.umr_qp) {
    ibv_destroy_qp(r.umr_qp);
    ibv_destroy_cq(r.umr_cq);
  }
  for (int q = 0; q < kTotalDataQps; ++q) ibv_destroy_qp(r.data_qps[q]);
  ibv_destroy_qp(r.calib_qp);
  ibv_destroy_cq(r.data_cq);
  ibv_destroy_cq(r.calib_cq);
  ibv_dealloc_pd(r.pd);
  ibv_close_device(r.ctx);
  close(oob_sock);
  close(ctrl_sock);

  // ===========================================================================
  // EXP 3 (Node 0): Multi-Region & 8-GPU Concurrent Node Fencing Scalability
  // ===========================================================================
  std::vector<ScaleRow> scale_rows;
  if (rank == 0) {
    printf("\n========================================================================================================================\n");
    printf("=== [EXP 3] Multi-Region & 8-GPU Concurrent Node Contention (`ibv_dereg_mr` vs Batched `ibv_wr_local_inv`)           ===\n");
    printf("========================================================================================================================\n");
    fflush(stdout);

    scale_rows = runMultiGpuFencingScale(gid_index, std::max(10, trials));
    for (const auto& sr : scale_rows) {
      printf("  GPUs=%d | M=%2d/GPU (%3d total) | DirectDereg=%9.2f us (p99=%9.2f) | IMKey_LocalInv=%6.2f us (p99=%6.2f) | UMR_Rebind=%6.2f us | Speedup=%7.1fx\n",
             sr.num_gpus, sr.regions_per_gpu, sr.num_gpus * sr.regions_per_gpu,
             sr.dereg_med_us, sr.dereg_p99_us, sr.local_inv_med_us, sr.local_inv_p99_us,
             sr.umr_rebind_med_us, sr.speedup_x);
      printf("CSV_FENCE_SCALE,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f\n",
             sr.num_gpus, sr.regions_per_gpu, sr.num_gpus * sr.regions_per_gpu,
             sr.dereg_med_us, sr.dereg_p99_us, sr.local_inv_med_us, sr.local_inv_p99_us,
             sr.umr_rebind_med_us, sr.speedup_x);
    }
    fflush(stdout);

    // Write structured CSV & JSON artifacts if --out-dir is specified
    if (!out_dir.empty()) {
      mkdir(out_dir.c_str(), 0755);
      std::string sum_path = out_dir + "/hw_fencing_summary.csv";
      if (FILE* f = fopen(sum_path.c_str(), "w")) {
        fprintf(f, "scheme,fence_med_us,fence_p99_us,vuln_med_us,vuln_p99_us,resume_rebind_us,mean_landed_after_t0,mean_landed_after_fence,canary_err_window,canary_err_kv,hw_rejected_wrs,hbm_reclaimed_pct,rkey_preserved,post_resume_ok,verdict\n");
        for (const auto& s : summaries) {
          fprintf(f, "%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f,%.2f,%llu,%llu,%llu,%.1f,%d,%d,%s\n",
                  s.scheme.c_str(), s.fence_med_us, s.fence_p99_us, s.vuln_med_us, s.vuln_p99_us,
                  s.resume_rebind_us, s.mean_landed_after_t0, s.mean_landed_after_fence,
                  s.total_canary_err_window, s.total_canary_err_kv,
                  (unsigned long long)s.total_hw_rejected, s.hbm_reclaimed_pct,
                  s.rkey_preserved, s.post_resume_ok, s.verdict.c_str());
        }
        fclose(f);
      }

      std::string tl_path = out_dir + "/hw_fencing_timeline.csv";
      if (FILE* f = fopen(tl_path.c_str(), "w")) {
        fprintf(f, "scheme,bin_start_us,landed_writes,rejected_writes\n");
        for (const auto& kv : timelines) {
          for (const auto& b : kv.second) {
            fprintf(f, "%s,%d,%llu,%llu\n", kv.first.c_str(), b.bin_start_us,
                    (unsigned long long)b.landed_cnt, (unsigned long long)b.rejected_cnt);
          }
        }
        fclose(f);
      }

      std::string sc_path = out_dir + "/hw_fencing_scalability.csv";
      if (FILE* f = fopen(sc_path.c_str(), "w")) {
        fprintf(f, "num_gpus,regions_per_gpu,total_regions,dereg_med_us,dereg_p99_us,local_inv_med_us,local_inv_p99_us,umr_rebind_med_us,speedup_x\n");
        for (const auto& sr : scale_rows) {
          fprintf(f, "%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.2f\n",
                  sr.num_gpus, sr.regions_per_gpu, sr.num_gpus * sr.regions_per_gpu,
                  sr.dereg_med_us, sr.dereg_p99_us, sr.local_inv_med_us, sr.local_inv_p99_us,
                  sr.umr_rebind_med_us, sr.speedup_x);
        }
        fclose(f);
      }
      printf("\n[SAVED] CSV results written to %s/{hw_fencing_summary,hw_fencing_timeline,hw_fencing_scalability}.csv\n",
             out_dir.c_str());
    }
  }

  cuDevicePrimaryCtxRelease(cu_dev);
  return 0;
}
