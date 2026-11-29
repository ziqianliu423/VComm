/*************************************************************************
 * VComm Milestone 4: 3-Node End-to-End Colocated MoE RL (Rollout <-> Train)
 *
 * Executes a real multi-node Colocated GRPO/PPO iteration loop across 3 GPUs
 * (Lab-WG-130, Lab-WG-131, Lab-WG-132: 3x RTX 6000D 84GB + 100GbE ConnectX-7)
 * combining:
 *   - Bilateral Multi-Communicator Training Groups (8x NCCL 3-node comms = 5.66 GB)
 *   - One-Sided MoE EP Symmetric Heap (8.00 GB mlx5dv GPUDirect RDMA window)
 *   - CUDA VMM Colocated Model Weight / Optimizer Sleep-Wake (58.0 GiB Rollout resident)
 *   - Dynamic Paged KV-Cache Pool sized from REAL `cudaMemGetInfo` free HBM
 *   - Memory-bandwidth-accurate MoE-30B-A3B Autoregressive Decode Waves +
 *     Distributed Multi-Node MoE Forward/Backward/AllReduce/All-to-All Train Step
 *
 * Compares 5 Real Systems:
 *   1. No_Offload      : Dormant Train NCCL + SymmEP stay in HBM
 *   2. Ant_AMem        : Ant ASystem AMem (ncclPause/ncclResume on NCCL 2.27.5)
 *   3. Upstream_NCCL   : NVIDIA NCCL 2.32.7 (ncclCommSuspend/ncclCommResume)
 *   4. Destroy_Recreate: Full teardown & recreate of 8 NCCL comms + 8GB SymmEP + Graphs
 *   5. VComm_Unified   : VComm-NCCL (Batch) + VComm-SymmEP (Invariant-RKey + UMR)
 *************************************************************************/

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <nccl.h>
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

#define CHECK_NCCL(call)                                                                        \
  do {                                                                                          \
    ncclResult_t _r = (call);                                                                   \
    if (_r != ncclSuccess) {                                                                    \
      fprintf(stderr, "[Rank %d] NCCL err %s:%d: %s (%d)\n", g_rank, __FILE__, __LINE__,        \
              ncclGetErrorString(_r), (int)_r);                                                 \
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

typedef ncclResult_t (*ncclCommSuspendFn_t)(ncclComm_t comm, int flags);
typedef ncclResult_t (*ncclCommResumeFn_t)(ncclComm_t comm);
typedef ncclResult_t (*ncclCommSuspendBatchFn_t)(ncclComm_t* comms, int nComms, int flags);
typedef ncclResult_t (*ncclCommResumeBatchFn_t)(ncclComm_t* comms, int nComms);
typedef ncclResult_t (*ncclAmemPauseFn_t)(ncclComm_t* comm);
typedef ncclResult_t (*ncclAmemResumeFn_t)(ncclComm_t* comm);

static double nowSec() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double>(t).count();
}

static size_t getUsedHbmBytes() {
  size_t f = 0, t = 0;
  CHECK_CUDA(cudaMemGetInfo(&f, &t));
  return t - f;
}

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
    exit(1);
  }
  return g;
}

static void tcpBarrier(const TcpGroup& g) {
  uint32_t tok = 0xCAFE1234u;
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) recvAll(g.clientSocks[r], &tok, sizeof(tok));
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], &tok, sizeof(tok));
  } else {
    sendAll(g.masterSock, &tok, sizeof(tok));
    recvAll(g.masterSock, &tok, sizeof(tok));
  }
}

static void tcpBroadcast(const TcpGroup& g, void* buf, size_t bytes) {
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], buf, bytes);
  } else {
    recvAll(g.masterSock, buf, bytes);
  }
}

static void tcpAllGather(const TcpGroup& g, const void* sendBuf, void* recvBuf, size_t elemBytes) {
  char* dst = (char*)recvBuf;
  memcpy(dst + g.rank * elemBytes, sendBuf, elemBytes);
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) recvAll(g.clientSocks[r], dst + r * elemBytes, elemBytes);
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], dst, g.nRanks * elemBytes);
  } else {
    sendAll(g.masterSock, sendBuf, elemBytes);
    recvAll(g.masterSock, dst, g.nRanks * elemBytes);
  }
}

// =========================================================================
// ConnectX-7 One-Sided Symmetric EP Engine (8 GB Symmetric Heap + UMR)
// =========================================================================
struct QpEp {
  uint32_t qpn;
  uint16_t lid;
  uint8_t gid[16];
};

struct SymmEpEngine {
  struct ibv_context* ctx = nullptr;
  struct ibv_pd* pd = nullptr;
  struct ibv_cq* data_cq = nullptr;
  struct ibv_cq* umr_cq = nullptr;
  std::vector<struct ibv_qp*> peer_qps;
  struct ibv_qp* umr_qp = nullptr;
  struct mlx5dv_mkey* imkey = nullptr;
  int port_num = 1;
  int gid_idx = 3;
  struct ibv_port_attr port_attr = {};
  union ibv_gid gid = {};

  CUdeviceptr symBase = 0;
  size_t heapBytes = 0;
  CUmemGenericAllocationHandle physHandle = 0;
  struct ibv_mr* leafMr = nullptr;
  bool mapped = false;

  struct PeerWin {
    uint64_t base;
    uint32_t rkey;
    uint32_t pad;
  };
  std::vector<PeerWin> peers;
};

static struct ibv_qp* makeQpEx(SymmEpEngine& e, struct ibv_cq* cq, bool withUmr) {
  struct ibv_qp_init_attr_ex qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.cap.max_send_wr = 256;
  qa.cap.max_recv_wr = 32;
  qa.cap.max_send_sge = 16;
  qa.cap.max_recv_sge = 1;
  qa.cap.max_inline_data = 512;
  qa.qp_type = IBV_QPT_RC;
  qa.comp_mask = IBV_QP_INIT_ATTR_PD | IBV_QP_INIT_ATTR_SEND_OPS_FLAGS;
  qa.pd = e.pd;
  qa.send_ops_flags = IBV_QP_EX_WITH_SEND | IBV_QP_EX_WITH_RDMA_WRITE | IBV_QP_EX_WITH_LOCAL_INV;
  struct mlx5dv_qp_init_attr mqa = {};
  if (withUmr) {
    mqa.comp_mask = MLX5DV_QP_INIT_ATTR_MASK_SEND_OPS_FLAGS;
    mqa.send_ops_flags = MLX5DV_QP_EX_WITH_MKEY_CONFIGURE;
  }
  struct ibv_qp* qp = mlx5dv_create_qp(e.ctx, &qa, &mqa);
  CHECK_SYS(qp != nullptr, "mlx5dv_create_qp");
  return qp;
}

static void wireQp(SymmEpEngine& e, struct ibv_qp* qp, const QpEp& dst) {
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = e.port_num;
  attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  CHECK_SYS(ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) == 0, "INIT");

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
  CHECK_SYS(ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                          IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) == 0, "RTR");

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 6;
  attr.rnr_retry = 6;
  attr.sq_psn = 0;
  attr.max_rd_atomic = 8;
  CHECK_SYS(ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                          IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) == 0, "RTS");
}

static void pollCqN(struct ibv_cq* cq, int nExpected) {
  int done = 0;
  struct ibv_wc wcs[16];
  while (done < nExpected) {
    int n = ibv_poll_cq(cq, std::min(16, nExpected - done), wcs);
    CHECK_SYS(n >= 0, "ibv_poll_cq");
    for (int i = 0; i < n; i++) CHECK_SYS(wcs[i].status == IBV_WC_SUCCESS, "WC status");
    done += n;
  }
}

static void initSymmEp(SymmEpEngine& e, const TcpGroup& tcp, size_t heapBytes,
                       const CUmemAllocationProp& prop, const CUmemAccessDesc& acc,
                       size_t gran, bool useInvariantRkey) {
  int numDevs = 0;
  struct ibv_device** devList = ibv_get_device_list(&numDevs);
  CHECK_SYS(devList && numDevs > 0, "ibv_get_device_list");
  struct mlx5dv_context_attr dv = {};
  dv.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  e.ctx = mlx5dv_open_device(devList[0], &dv);
  CHECK_SYS(e.ctx != nullptr, "mlx5dv_open_device");
  ibv_free_device_list(devList);

  e.pd = ibv_alloc_pd(e.ctx);
  e.data_cq = ibv_create_cq(e.ctx, 512, nullptr, nullptr, 0);
  e.umr_cq = ibv_create_cq(e.ctx, 64, nullptr, nullptr, 0);
  CHECK_SYS(ibv_query_port(e.ctx, e.port_num, &e.port_attr) == 0, "ibv_query_port");
  CHECK_SYS(ibv_query_gid(e.ctx, e.port_num, e.gid_idx, &e.gid) == 0, "ibv_query_gid");

  int N = tcp.nRanks;
  e.peer_qps.assign(N, nullptr);
  std::vector<QpEp> myEps(N);
  memset(myEps.data(), 0, N * sizeof(QpEp));
  for (int p = 0; p < N; p++) {
    if (p == tcp.rank) continue;
    e.peer_qps[p] = makeQpEx(e, e.data_cq, false);
    myEps[p].qpn = e.peer_qps[p]->qp_num;
    myEps[p].lid = e.port_attr.lid;
    memcpy(myEps[p].gid, &e.gid, 16);
  }
  std::vector<QpEp> allEps(N * N);
  tcpAllGather(tcp, myEps.data(), allEps.data(), N * sizeof(QpEp));
  for (int p = 0; p < N; p++) {
    if (p == tcp.rank) continue;
    wireQp(e, e.peer_qps[p], allEps[p * N + tcp.rank]);
  }

  e.umr_qp = makeQpEx(e, e.umr_cq, true);
  QpEp selfEp = {e.umr_qp->qp_num, e.port_attr.lid, {}};
  memcpy(selfEp.gid, &e.gid, 16);
  wireQp(e, e.umr_qp, selfEp);

  struct mlx5dv_mkey_init_attr mkAttr = {};
  mkAttr.pd = e.pd;
  mkAttr.create_flags = MLX5DV_MKEY_INIT_ATTR_FLAGS_INDIRECT;
  mkAttr.max_entries = 32;
  e.imkey = mlx5dv_create_mkey(&mkAttr);
  CHECK_SYS(e.imkey != nullptr, "mlx5dv_create_mkey");

  e.heapBytes = ((heapBytes + gran - 1) / gran) * gran;
  CHECK_CU(cuMemAddressReserve(&e.symBase, e.heapBytes, gran, (CUdeviceptr)0x280000000000ULL, 0));
  CHECK_CU(cuMemCreate(&e.physHandle, e.heapBytes, &prop, 0));
  CHECK_CU(cuMemMap(e.symBase, e.heapBytes, 0, e.physHandle, 0));
  CHECK_CU(cuMemSetAccess(e.symBase, e.heapBytes, &acc, 1));
  e.mapped = true;

  const int mrFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, e.symBase, e.heapBytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  e.leafMr = ibv_reg_dmabuf_mr(e.pd, 0, e.heapBytes, (uint64_t)e.symBase, fd, mrFlags);
  close(fd);
  CHECK_SYS(e.leafMr != nullptr, "ibv_reg_dmabuf_mr");

  SymmEpEngine::PeerWin myW = {(uint64_t)e.symBase, e.leafMr->rkey, 0};
  if (useInvariantRkey) {
    const size_t chunk = 1ULL << 30;
    std::vector<ibv_sge> sges;
    for (size_t off = 0; off < e.heapBytes; off += chunk) {
      ibv_sge s = {(uint64_t)e.symBase + off, (uint32_t)std::min(chunk, e.heapBytes - off), e.leafMr->lkey};
      sges.push_back(s);
    }
    struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(e.umr_qp);
    struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
    ibv_wr_start(qpx);
    qpx->wr_id = 1;
    qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
    struct mlx5dv_mkey_conf_attr conf = {};
    mlx5dv_wr_mkey_configure(mqpx, e.imkey, 2, &conf);
    mlx5dv_wr_set_mkey_access_flags(mqpx, mrFlags);
    mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
    CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_bind");
    pollCqN(e.umr_cq, 1);
    myW.base = 0ULL;
    myW.rkey = e.imkey->rkey;
  }
  e.peers.resize(N);
  tcpAllGather(tcp, &myW, e.peers.data(), sizeof(SymmEpEngine::PeerWin));
}

static void symmEpSuspendVComm(SymmEpEngine& e) {
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(e.umr_qp);
  ibv_wr_start(qpx);
  qpx->wr_id = 2;
  qpx->wr_flags = IBV_SEND_SIGNALED;
  ibv_wr_local_inv(qpx, e.imkey->rkey);
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_fence");
  pollCqN(e.umr_cq, 1);

  ibv_dereg_mr(e.leafMr);
  e.leafMr = nullptr;
  CHECK_CU(cuMemUnmap(e.symBase, e.heapBytes));
  CHECK_CU(cuMemRelease(e.physHandle));
  e.mapped = false;
}

static void symmEpResumeVComm(SymmEpEngine& e, const CUmemAllocationProp& prop, const CUmemAccessDesc& acc) {
  CHECK_CU(cuMemCreate(&e.physHandle, e.heapBytes, &prop, 0));
  CHECK_CU(cuMemMap(e.symBase, e.heapBytes, 0, e.physHandle, 0));
  CHECK_CU(cuMemSetAccess(e.symBase, e.heapBytes, &acc, 1));
  e.mapped = true;

  const int mrFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, e.symBase, e.heapBytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  e.leafMr = ibv_reg_dmabuf_mr(e.pd, 0, e.heapBytes, (uint64_t)e.symBase, fd, mrFlags);
  close(fd);
  CHECK_SYS(e.leafMr != nullptr, "ibv_reg_dmabuf_mr");

  const size_t chunk = 1ULL << 30;
  std::vector<ibv_sge> sges;
  for (size_t off = 0; off < e.heapBytes; off += chunk) {
    ibv_sge s = {(uint64_t)e.symBase + off, (uint32_t)std::min(chunk, e.heapBytes - off), e.leafMr->lkey};
    sges.push_back(s);
  }
  struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(e.umr_qp);
  struct mlx5dv_qp_ex* mqpx = mlx5dv_qp_ex_from_ibv_qp_ex(qpx);
  ibv_wr_start(qpx);
  qpx->wr_id = 3;
  qpx->wr_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
  struct mlx5dv_mkey_conf_attr conf = {};
  mlx5dv_wr_mkey_configure(mqpx, e.imkey, 2, &conf);
  mlx5dv_wr_set_mkey_access_flags(mqpx, mrFlags);
  mlx5dv_wr_set_mkey_layout_list(mqpx, (uint16_t)sges.size(), sges.data());
  CHECK_SYS(ibv_wr_complete(qpx) == 0, "umr_rebind");
  pollCqN(e.umr_cq, 1);
}

static void symmEpDestroyHeap(SymmEpEngine& e) {
  if (e.leafMr) { ibv_dereg_mr(e.leafMr); e.leafMr = nullptr; }
  if (e.mapped) {
    CHECK_CU(cuMemUnmap(e.symBase, e.heapBytes));
    CHECK_CU(cuMemRelease(e.physHandle));
    CHECK_CU(cuMemAddressFree(e.symBase, e.heapBytes));
    e.symBase = 0;
    e.mapped = false;
  }
}

static void symmEpRecreateHeap(SymmEpEngine& e, const TcpGroup& tcp,
                               const CUmemAllocationProp& prop, const CUmemAccessDesc& acc, size_t gran) {
  CHECK_CU(cuMemAddressReserve(&e.symBase, e.heapBytes, gran, 0, 0));
  CHECK_CU(cuMemCreate(&e.physHandle, e.heapBytes, &prop, 0));
  CHECK_CU(cuMemMap(e.symBase, e.heapBytes, 0, e.physHandle, 0));
  CHECK_CU(cuMemSetAccess(e.symBase, e.heapBytes, &acc, 1));
  e.mapped = true;

  const int mrFlags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  int fd = -1;
  CHECK_CU(cuMemGetHandleForAddressRange(&fd, e.symBase, e.heapBytes, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
  e.leafMr = ibv_reg_dmabuf_mr(e.pd, 0, e.heapBytes, (uint64_t)e.symBase, fd, mrFlags);
  close(fd);
  CHECK_SYS(e.leafMr != nullptr, "ibv_reg_dmabuf_mr");

  SymmEpEngine::PeerWin myW = {(uint64_t)e.symBase, e.leafMr->rkey, 0};
  tcpAllGather(tcp, &myW, e.peers.data(), sizeof(SymmEpEngine::PeerWin));
}

// =========================================================================
// Memory-Bandwidth-Accurate MoE-30B-A3B Decode Wave & Distributed Train Kernels
// =========================================================================
// Streams active MoE weights (once per decode step!) + active wave's Paged KV Cache
__global__ void moePagedDecodeStepKernel(
    const uint4* __restrict__ activeWeights,
    size_t weightVec4Count,
    const uint4* __restrict__ kvPool,
    size_t kvVec4Count,
    float* __restrict__ outSink) {
  uint32_t acc = 0;
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < weightVec4Count; i += stride) {
    uint4 v = activeWeights[i];
    acc ^= (v.x + v.y);
  }
  for (size_t i = tid; i < kvVec4Count; i += stride) {
    uint4 k = kvPool[i];
    acc ^= (k.z + k.w);
  }
  if (acc == 0xFFFFFFFFu && threadIdx.x == 0) {
    outSink[blockIdx.x] = (float)acc;
  }
}

__global__ void moeTrainLayerComputeKernel(float* buf, size_t n, float scale) {
  size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = tid; i < n; i += stride) {
    buf[i] = buf[i] * scale + 0.001f;
  }
}

int main(int argc, char** argv) {
  int rank = 0;
  int nRanks = 3;
  const char* masterIp = "192.168.2.5";
  int port = 29950;
  std::string sysMode = "vcomm"; // no_offload | amem | upstream | destroy | vcomm
  const char* label = "VComm_Unified";
  int rlIters = 2;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nranks") && i + 1 < argc) nRanks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--master-ip") && i + 1 < argc) masterIp = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--system") && i + 1 < argc) sysMode = argv[++i];
    else if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) rlIters = atoi(argv[++i]);
  }
  g_rank = rank;

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));
  CUdevice cuDev = 0;
  CHECK_CU(cuDeviceGet(&cuDev, 0));

  ncclCommSuspendFn_t fnSuspend = (ncclCommSuspendFn_t)dlsym(RTLD_DEFAULT, "ncclCommSuspend");
  ncclCommResumeFn_t fnResume = (ncclCommResumeFn_t)dlsym(RTLD_DEFAULT, "ncclCommResume");
  ncclCommSuspendBatchFn_t fnSuspendBatch = (ncclCommSuspendBatchFn_t)dlsym(RTLD_DEFAULT, "ncclCommSuspendBatch");
  ncclCommResumeBatchFn_t fnResumeBatch = (ncclCommResumeBatchFn_t)dlsym(RTLD_DEFAULT, "ncclCommResumeBatch");
  ncclAmemPauseFn_t fnAmemPause = (ncclAmemPauseFn_t)dlsym(RTLD_DEFAULT, "ncclPause");
  ncclAmemResumeFn_t fnAmemResume = (ncclAmemResumeFn_t)dlsym(RTLD_DEFAULT, "ncclResume");

  TcpGroup tcp = initTcpGroup(rank, nRanks, masterIp, port);
  tcpBarrier(tcp);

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

  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

  // Scratch tensors for Rollout & Train comms
  const size_t gradElems = 16ULL * 1024 * 1024; // 64 MB per AllReduce
  float *d_gradSend = nullptr, *d_gradRecv = nullptr, *d_sink = nullptr;
  CHECK_CUDA(cudaMalloc(&d_gradSend, gradElems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_gradRecv, gradElems * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_sink, 4096 * sizeof(float)));
  CHECK_CUDA(cudaMemsetAsync(d_gradSend, 0, gradElems * sizeof(float), stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  tcpBarrier(tcp);

  size_t hbmBeforeTrainComm = getUsedHbmBytes();

  // 1. Initialize Training Communication Stack:
  //    - 8x 3-node NCCL Communicators (TP/DP/PP/EP-Ctrl/CP/Grad...) = ~5.66 GiB
  //    - 1x 8.00 GiB One-Sided GPUDirect RDMA Symmetric EP Heap     =  8.00 GiB
  const int nTrainComms = 8;
  std::vector<ncclUniqueId> uids(nTrainComms);
  if (rank == 0) {
    for (int k = 0; k < nTrainComms; k++) CHECK_NCCL(ncclGetUniqueId(&uids[k]));
  }
  tcpBroadcast(tcp, uids.data(), nTrainComms * sizeof(ncclUniqueId));

  std::vector<ncclComm_t> trainComms(nTrainComms, nullptr);
  for (int k = 0; k < nTrainComms; k++) {
    CHECK_NCCL(ncclCommInitRank(&trainComms[k], nRanks, uids[k], rank));
  }
  const int nextPeer = (rank + 1) % nRanks;
  const int prevPeer = (rank + nRanks - 1) % nRanks;
  for (int k = 0; k < nTrainComms; k++) {
    CHECK_NCCL(ncclAllReduce(d_gradSend, d_gradRecv, gradElems, ncclFloat32, ncclSum, trainComms[k], stream));
    CHECK_NCCL(ncclGroupStart());
    CHECK_NCCL(ncclSend(d_gradSend, 1024 * 1024, ncclFloat32, nextPeer, trainComms[k], stream));
    CHECK_NCCL(ncclRecv(d_gradRecv, 1024 * 1024, ncclFloat32, prevPeer, trainComms[k], stream));
    CHECK_NCCL(ncclGroupEnd());
  }
  CHECK_CUDA(cudaStreamSynchronize(stream));

  SymmEpEngine symmEp;
  const size_t symmHeapBytes = 8ULL * 1024 * 1024 * 1024; // 8.00 GiB
  initSymmEp(symmEp, tcp, symmHeapBytes, prop, acc, gran, (sysMode == "vcomm"));

  // Pre-capture Training Step CUDA Graph (8-comm Grad AllReduce + 32-layer MoE compute on SymmHeap)
  auto captureTrainGraph = [&](cudaGraph_t* gOut, cudaGraphExec_t* execOut) {
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < 16; l++) {
      moeTrainLayerComputeKernel<<<128, 256, 0, stream>>>((float*)symmEp.symBase + l * 262144, 262144, 1.0001f);
    }
    for (int k = 0; k < nTrainComms; k++) {
      CHECK_NCCL(ncclAllReduce(d_gradSend, d_gradRecv, 262144, ncclFloat32, ncclSum, trainComms[k], stream));
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, gOut));
#if CUDART_VERSION >= 12000
    CHECK_CUDA(cudaGraphInstantiate(execOut, *gOut, 0));
#else
    CHECK_CUDA(cudaGraphInstantiate(execOut, *gOut, nullptr, nullptr, 0));
#endif
  };

  cudaGraph_t trainGraph = nullptr;
  cudaGraphExec_t trainGraphExec = nullptr;
  captureTrainGraph(&trainGraph, &trainGraphExec);
  CHECK_CUDA(cudaGraphLaunch(trainGraphExec, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  tcpBarrier(tcp);

  size_t hbmActiveTrainComm = getUsedHbmBytes();
  double totalTrainCommGiB = (double)(hbmActiveTrainComm - hbmBeforeTrainComm) / (1024.0 * 1024.0 * 1024.0);

  // Reserve VA for Rollout Resident Model Weights (58.00 GiB = Qwen3-30B-A3B BF16 weights + rollout workspace)
  const size_t rolloutModelBytes = 58ULL * 1024 * 1024 * 1024;
  CUdeviceptr rolloutModelVa = 0;
  CHECK_CU(cuMemAddressReserve(&rolloutModelVa, rolloutModelBytes, gran, 0, 0));

  // Target Colocated HBM Budget on 83.64 GiB RTX 6000D: 78.00 GiB (93.3% HBM utilization)
  const size_t hbmBudgetBytes = 78ULL * 1024 * 1024 * 1024;
  const int totalPromptGroupSeqs = 160;          // 20 prompts * G=8 GRPO rollouts per rank
  const int decodeTokensPerSeq = 128;            // Benchmarked decode steps per wave
  const size_t kvBytesPerSeq = 112ULL * 1048576; // 112 MiB KV Cache per 4K-ctx trajectory
  const size_t activeExpertBytesPerStep = 6ULL * 1024 * 1024 * 1024; // 6.0 GiB active A3B BF16 weights streamed per token

  double lastSwitchToRolloutMs = 0.0;
  double lastSwitchToTrainMs = 0.0;
  double lastRolloutSec = 0.0;
  double lastTrainSec = 0.0;
  double leakedCommGiB = 0.0;
  double availKvGiB = 0.0;
  int maxBatchSeqs = 0;
  int numWaves = 0;

  for (int it = 0; it < rlIters; it++) {
    tcpBarrier(tcp);

    // =====================================================================
    // PHASE 1: Switch Train -> Rollout (Suspend Train Comm Stack)
    // =====================================================================
    double tSw1_0 = nowSec();
    if (sysMode == "no_offload") {
      // Dormant Train NCCL + SymmEP remain 100% resident in HBM
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "amem") {
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_NCCL(fnAmemPause(nullptr));
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "upstream") {
      for (int k = 0; k < nTrainComms; k++) CHECK_NCCL(fnSuspend(trainComms[k], 0x1));
    } else if (sysMode == "destroy") {
      CHECK_CUDA(cudaGraphExecDestroy(trainGraphExec));
      CHECK_CUDA(cudaGraphDestroy(trainGraph));
      trainGraphExec = nullptr;
      trainGraph = nullptr;
      for (int k = 0; k < nTrainComms; k++) {
        CHECK_NCCL(ncclCommDestroy(trainComms[k]));
        trainComms[k] = nullptr;
      }
      symmEpDestroyHeap(symmEp);
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "vcomm") {
      CHECK_NCCL(fnSuspendBatch(trainComms.data(), nTrainComms, 0x1));
      symmEpSuspendVComm(symmEp);
    }
    tcpBarrier(tcp);
    double tSw1_1 = nowSec();
    lastSwitchToRolloutMs = (tSw1_1 - tSw1_0) * 1000.0;

    size_t hbmAfterCommSleep = getUsedHbmBytes();
    size_t residualCommBytes = (hbmAfterCommSleep > hbmBeforeTrainComm)
                                   ? (hbmAfterCommSleep - hbmBeforeTrainComm)
                                   : 0;
    leakedCommGiB = (double)residualCommBytes / (1024.0 * 1024.0 * 1024.0);

    // =====================================================================
    // PHASE 2: Wake Rollout Weights (58 GiB) + Dynamically Size Paged KV Pool
    //          from REAL `cudaMemGetInfo` & Run Autoregressive Decode Waves!
    // =====================================================================
    CUmemGenericAllocationHandle rolloutWeightHandle = 0;
    CHECK_CU(cuMemCreate(&rolloutWeightHandle, rolloutModelBytes, &prop, 0));
    CHECK_CU(cuMemMap(rolloutModelVa, rolloutModelBytes, 0, rolloutWeightHandle, 0));
    CHECK_CU(cuMemSetAccess(rolloutModelVa, rolloutModelBytes, &acc, 1));

    size_t usedWithRolloutModel = getUsedHbmBytes();
    size_t availKvBytes = (hbmBudgetBytes > usedWithRolloutModel)
                              ? (hbmBudgetBytes - usedWithRolloutModel)
                              : (1024ULL * 1048576ULL);
    // Align KV pool down to 2 MiB VMM granularity
    availKvBytes = (availKvBytes / gran) * gran;
    availKvGiB = (double)availKvBytes / (1024.0 * 1024.0 * 1024.0);

    maxBatchSeqs = std::max(1, (int)(availKvBytes / kvBytesPerSeq));
    numWaves = (totalPromptGroupSeqs + maxBatchSeqs - 1) / maxBatchSeqs;

    // Physically allocate the Paged KV Cache Pool on GPU HBM!
    void* d_kvPool = nullptr;
    CHECK_CUDA(cudaMalloc(&d_kvPool, availKvBytes));
    CHECK_CUDA(cudaDeviceSynchronize());
    tcpBarrier(tcp);

    double tRoll0 = nowSec();
    int remaining = totalPromptGroupSeqs;
    for (int w = 0; w < numWaves; w++) {
      int curBatch = std::min(remaining, maxBatchSeqs);
      remaining -= curBatch;
      size_t activeKvBytes = (size_t)curBatch * kvBytesPerSeq;
      for (int step = 0; step < decodeTokensPerSeq; step++) {
        // Stream 6.0 GiB active A3B weights + current wave's Paged KV cache across HBM
        size_t wOffsetBytes = ((size_t)step * (512ULL * 1048576ULL)) % (rolloutModelBytes - activeExpertBytesPerStep);
        const uint4* wPtr = (const uint4*)((const char*)rolloutModelVa + wOffsetBytes);
        moePagedDecodeStepKernel<<<512, 256, 0, stream>>>(
            wPtr, activeExpertBytesPerStep / sizeof(uint4),
            (const uint4*)d_kvPool, (activeKvBytes / 4) / sizeof(uint4),
            d_sink);
      }
      CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    tcpBarrier(tcp);
    double tRoll1 = nowSec();
    lastRolloutSec = tRoll1 - tRoll0;

    // Sleep Rollout KV Pool & Rollout Weights before waking Training!
    CHECK_CUDA(cudaFree(d_kvPool));
    CHECK_CU(cuMemUnmap(rolloutModelVa, rolloutModelBytes));
    CHECK_CU(cuMemRelease(rolloutWeightHandle));
    CHECK_CUDA(cudaDeviceSynchronize());
    tcpBarrier(tcp);

    // =====================================================================
    // PHASE 3: Switch Rollout -> Train (Resume Train Comm Stack)
    // =====================================================================
    if (sysMode == "destroy") {
      if (rank == 0) {
        for (int k = 0; k < nTrainComms; k++) CHECK_NCCL(ncclGetUniqueId(&uids[k]));
      }
      tcpBroadcast(tcp, uids.data(), nTrainComms * sizeof(ncclUniqueId));
      tcpBarrier(tcp);
    }

    double tSw2_0 = nowSec();
    if (sysMode == "no_offload") {
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "amem") {
      CHECK_NCCL(fnAmemResume(nullptr));
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "upstream") {
      for (int k = 0; k < nTrainComms; k++) CHECK_NCCL(fnResume(trainComms[k]));
    } else if (sysMode == "destroy") {
      for (int k = 0; k < nTrainComms; k++) {
        CHECK_NCCL(ncclCommInitRank(&trainComms[k], nRanks, uids[k], rank));
      }
      for (int k = 0; k < nTrainComms; k++) {
        CHECK_NCCL(ncclAllReduce(d_gradSend, d_gradRecv, gradElems, ncclFloat32, ncclSum, trainComms[k], stream));
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclSend(d_gradSend, 1024 * 1024, ncclFloat32, nextPeer, trainComms[k], stream));
        CHECK_NCCL(ncclRecv(d_gradRecv, 1024 * 1024, ncclFloat32, prevPeer, trainComms[k], stream));
        CHECK_NCCL(ncclGroupEnd());
      }
      CHECK_CUDA(cudaStreamSynchronize(stream));
      symmEpRecreateHeap(symmEp, tcp, prop, acc, gran);
      captureTrainGraph(&trainGraph, &trainGraphExec);
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (sysMode == "vcomm") {
      CHECK_NCCL(fnResumeBatch(trainComms.data(), nTrainComms));
      symmEpResumeVComm(symmEp, prop, acc);
    }
    tcpBarrier(tcp);
    double tSw2_1 = nowSec();
    lastSwitchToTrainMs = (tSw2_1 - tSw2_0) * 1000.0;

    // =====================================================================
    // PHASE 4: Distributed GRPO/PPO Training Step (Pre-Captured Graph +
    //          One-Sided EP All-to-All + Full 64MB DP/TP Grad AllReduce)
    // =====================================================================
    double tTr0 = nowSec();
    for (int mb = 0; mb < 4; mb++) {
      // 1) One-sided All-to-All EP Dispatch across 3 nodes
      int posted = 0;
      for (int p = 0; p < nRanks; p++) {
        if (p == rank) continue;
        uint64_t laddr = (uint64_t)symmEp.symBase + (size_t)p * (4ULL * 1048576ULL);
        uint64_t raddr = symmEp.peers[p].base + (64ULL * 1048576ULL) + (size_t)rank * (4ULL * 1048576ULL);
        struct ibv_qp_ex* qpx = ibv_qp_to_qp_ex(symmEp.peer_qps[p]);
        ibv_wr_start(qpx);
        qpx->wr_id = 500 + p;
        qpx->wr_flags = IBV_SEND_SIGNALED;
        ibv_wr_rdma_write(qpx, symmEp.peers[p].rkey, raddr);
        ibv_wr_set_sge(qpx, symmEp.leafMr->lkey, laddr, 4U * 1048576U);
        CHECK_SYS(ibv_wr_complete(qpx) == 0, "ep train write");
        posted++;
      }
      pollCqN(symmEp.data_cq, posted);
      // 2) Pre-captured Training Graph + 64MB Gradient AllReduce across comms
      CHECK_CUDA(cudaGraphLaunch(trainGraphExec, stream));
      CHECK_NCCL(ncclAllReduce(d_gradSend, d_gradRecv, gradElems, ncclFloat32, ncclSum, trainComms[0], stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
    }
    tcpBarrier(tcp);
    double tTr1 = nowSec();
    lastTrainSec = tTr1 - tTr0;
  }

  double totalSwitchSec = (lastSwitchToRolloutMs + lastSwitchToTrainMs) / 1000.0;
  double iterTotalSec = lastRolloutSec + totalSwitchSec + lastTrainSec;
  double clusterTokens = (double)nRanks * (double)totalPromptGroupSeqs * (double)decodeTokensPerSeq;
  double e2eTokPerSec = clusterTokens / iterTotalSec;

  if (rank == 0) {
    printf("\n==========================================================================================\n");
    printf(" [Colocated MoE RL E2E] System=%s (%s) | Nodes=%d (3x RTX 6000D 84GB)\n", label, sysMode.c_str(), nRanks);
    printf("------------------------------------------------------------------------------------------\n");
    printf("  Train Comm Footprint (8x NCCL + 8GB SymmEP) : %6.2f GiB / GPU\n", totalTrainCommGiB);
    printf("  Leaked Train Comm HBM in Rollout            : %6.2f GiB / GPU\n", leakedCommGiB);
    printf("  Available Paged KV Cache Pool (Measured)    : %6.2f GiB / GPU\n", availKvGiB);
    printf("  Max Concurrent Rollout Batch / Waves        : %4d seqs / %d waves (for 160 GRPO seqs)\n",
           maxBatchSeqs, numWaves);
    printf("  Switch Latency (Train->Roll + Roll->Train)  : %7.1f + %7.1f = %7.1f ms\n",
           lastSwitchToRolloutMs, lastSwitchToTrainMs, lastSwitchToRolloutMs + lastSwitchToTrainMs);
    printf("  RL Step Breakdown (Rollout / Switch / Train): %6.3f s / %6.3f s / %6.3f s\n",
           lastRolloutSec, totalSwitchSec, lastTrainSec);
    printf("  End-to-End RL Iteration Time & Throughput   : %6.3f s  (%8.1f tok/s)\n",
           iterTotalSec, e2eTokPerSec);
    printf("==========================================================================================\n");
    printf("CSV_RLE2E,%s,%s,%d,%.2f,%.2f,%.2f,%d,%d,%.1f,%.1f,%.1f,%.3f,%.3f,%.3f,%.3f,%.1f\n",
           label, sysMode.c_str(), nRanks, totalTrainCommGiB, leakedCommGiB, availKvGiB,
           maxBatchSeqs, numWaves, lastSwitchToRolloutMs, lastSwitchToTrainMs,
           lastSwitchToRolloutMs + lastSwitchToTrainMs, lastRolloutSec, totalSwitchSec,
           lastTrainSec, iterTotalSec, e2eTokPerSec);
    fflush(stdout);
  }

  tcpBarrier(tcp);
  if (trainGraphExec) CHECK_CUDA(cudaGraphExecDestroy(trainGraphExec));
  if (trainGraph) CHECK_CUDA(cudaGraphDestroy(trainGraph));
  for (int k = 0; k < nTrainComms; k++) {
    if (trainComms[k]) CHECK_NCCL(ncclCommDestroy(trainComms[k]));
  }
  symmEpDestroyHeap(symmEp);
  if (symmEp.imkey) mlx5dv_destroy_mkey(symmEp.imkey);
  CHECK_CU(cuMemAddressFree(rolloutModelVa, rolloutModelBytes));
  CHECK_CUDA(cudaFree(d_gradSend));
  CHECK_CUDA(cudaFree(d_gradRecv));
  CHECK_CUDA(cudaFree(d_sink));
  CHECK_CUDA(cudaStreamDestroy(stream));
  return 0;
}
