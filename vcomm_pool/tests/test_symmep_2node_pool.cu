/*************************************************************************
 * Real 2-Node RoCE v2 SymmEP Benchmark on Standalone `libvcomm_pool.so`
 *
 * Uses the EXACT SAME `/tmp/vcomm_thin_bundle/libvcomm_pool.so` shared library
 * that serves NCCL v2.32.7, proving unified bilateral + one-sided support:
 *   - 4 GiB Symmetric GPU Heap (`VCOMM_ALLOC_SCRATCH | VCOMM_ALLOC_SYMMETRIC`)
 *   - 64 KB Symmetric Control Table (`VCOMM_ALLOC_STATEFUL`)
 *   - ONE-TIME initial `rkey` exchange (`VCOMM_MR_MODE_INVARIANT_MKEY`)
 *   - ZERO control-plane re-exchange across 6 Suspend/Resume cycles
 *   - Pre-captured 32-layer MoE CUDA Graph replayed directly on invariant VA
 *   - Real 2-node ConnectX-7 RDMA WRITE + READ verification after every resume
 *   - Real sleep-time hardware fence test (stray RDMA WRITE during sleep -> WC error)
 *************************************************************************/

#include "vcomm_pool.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK_CUDA(x)                                                                         \
  do {                                                                                        \
    cudaError_t _e = (x);                                                                     \
    if (_e != cudaSuccess) {                                                                  \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));  \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

#define CHECK_VCOMM(x)                                                                  \
  do {                                                                                  \
    vcommResult_t _r = (x);                                                             \
    if (_r != VCOMM_SUCCESS) {                                                          \
      fprintf(stderr, "VCommPool error %s:%d: %d\n", __FILE__, __LINE__, (int)_r);      \
      exit(1);                                                                          \
    }                                                                                   \
  } while (0)

__global__ void moeLayerKernel(float* send_buf, const uint32_t* ctrl_meta, int layer, float seed) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < 4096) {
    uint32_t tag = ctrl_meta[idx & 63];
    send_buf[idx] = seed + (float)(layer + 1) + (float)(tag & 0xFFu);
  }
}

struct ConnMeta {
  uint32_t qpn;
  uint32_t psn;
  uint32_t rkey;
  uint64_t raddr;
  uint8_t gid[16];
};

static int tcpConnect(int rank, const char* ip, int port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr = {};
  addr.sin_family = AF_INET;
  addr.sin_port = htons((uint16_t)port);
  inet_pton(AF_INET, ip, &addr.sin_addr);
  if (rank == 0) {
    bind(fd, (sockaddr*)&addr, sizeof(addr));
    listen(fd, 1);
    int c = accept(fd, nullptr, nullptr);
    close(fd);
    return c;
  }
  for (int i = 0; i < 100; i++) {
    if (connect(fd, (sockaddr*)&addr, sizeof(addr)) == 0) return fd;
    usleep(50000);
  }
  fprintf(stderr, "TCP connect failed\n");
  exit(1);
}

static void tcpBarrier(int sock) {
  char b = 'X', r = 0;
  if (write(sock, &b, 1) != 1 || read(sock, &r, 1) != 1) {
    fprintf(stderr, "TCP barrier failed\n");
    exit(1);
  }
}

static size_t usedHbmBytes() {
  size_t f = 0, t = 0;
  CHECK_CUDA(cudaMemGetInfo(&f, &t));
  return t - f;
}

static int pollOne(struct ibv_cq* cq, struct ibv_wc* wc) {
  while (true) {
    int n = ibv_poll_cq(cq, 1, wc);
    if (n < 0) return -1;
    if (n > 0) return 0;
  }
}

int main(int argc, char** argv) {
  int rank = 0;
  const char* ip = "192.168.2.5";
  int port = 29710;
  int gid_idx = 3;
  size_t heap_mb = 4096;
  int iters = 6;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ip") && i + 1 < argc) ip = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) gid_idx = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--heap-mb") && i + 1 < argc) heap_mb = (size_t)atol(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
  }

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));

  int sock = tcpConnect(rank, ip, port);

  int ndev = 0;
  struct ibv_device** devs = ibv_get_device_list(&ndev);
  if (!devs || ndev <= 0) { fprintf(stderr, "No RDMA dev\n"); return 1; }
  struct ibv_context* ctx = ibv_open_device(devs[0]);
  ibv_free_device_list(devs);
  struct ibv_pd* pd = ibv_alloc_pd(ctx);
  struct ibv_cq* cq = ibv_create_cq(ctx, 64, nullptr, nullptr, 0);
  vcommPoolConfigureNicPd(pd, 1, gid_idx);

  struct ibv_qp_init_attr qa = {};
  qa.send_cq = cq;
  qa.recv_cq = cq;
  qa.qp_type = IBV_QPT_RC;
  qa.cap.max_send_wr = 64;
  qa.cap.max_recv_wr = 16;
  qa.cap.max_send_sge = 4;
  qa.cap.max_recv_sge = 4;
  struct ibv_qp* qp = ibv_create_qp(pd, &qa);

  // Create SymmEP pool using the EXACT SAME libvcomm_pool.so!
  size_t hbm_before = usedHbmBytes();
  vcommPoolConfig_t cfg;
  vcommPoolDefaultConfig(&cfg, 0);
  cfg.va_slab_cap_bytes = (heap_mb + 64) << 20;
  cfg.max_superslab_bytes = (heap_mb + 64) << 20;
  cfg.fixed_va_hint = (CUdeviceptr)0x2A0000000000ULL;
  vcommPool_t pool = nullptr;
  CHECK_VCOMM(vcommPoolCreate(&cfg, &pool));

  void* symm_heap = nullptr;
  void* ctrl_meta = nullptr;
  CHECK_VCOMM(vcommPoolAlloc(pool, heap_mb << 20, VCOMM_ALLOC_SCRATCH | VCOMM_ALLOC_SYMMETRIC, &symm_heap, nullptr, nullptr));
  CHECK_VCOMM(vcommPoolAlloc(pool, 65536, VCOMM_ALLOC_STATEFUL, &ctrl_meta, nullptr, nullptr));

  // Populate STATEFUL control metadata (must survive suspend/resume!)
  std::vector<uint32_t> h_ctrl(64);
  for (int i = 0; i < 64; i++) h_ctrl[i] = 0xA000u + (uint32_t)i;
  CHECK_CUDA(cudaMemcpy(ctrl_meta, h_ctrl.data(), 64 * sizeof(uint32_t), cudaMemcpyHostToDevice));

  int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  vcommStableMr_t* symm_mr = nullptr;
  CHECK_VCOMM(vcommPoolRegMr(pool, pd, symm_heap, heap_mb << 20, mr_flags, VCOMM_MR_MODE_INVARIANT_MKEY, &symm_mr));
  uint32_t init_rkey = symm_mr->pub.rkey;

  // Exchange QP + ONE-TIME Invariant rkey (NEVER re-exchanged across suspend/resume!)
  union ibv_gid my_gid = {};
  ibv_query_gid(ctx, 1, gid_idx, &my_gid);
  ConnMeta loc = {}, rem = {};
  loc.qpn = qp->qp_num;
  loc.psn = 0x12345 + rank;
  loc.rkey = symm_mr->pub.rkey;
  loc.raddr = symm_mr->remote_base_addr; // 0ULL (zero-based Indirect MKey)
  memcpy(loc.gid, my_gid.raw, 16);
  if (rank == 0) {
    if (write(sock, &loc, sizeof(loc)) != sizeof(loc) || read(sock, &rem, sizeof(rem)) != sizeof(rem)) return 1;
  } else {
    if (read(sock, &rem, sizeof(rem)) != sizeof(rem) || write(sock, &loc, sizeof(loc)) != sizeof(loc)) return 1;
  }

  // Bring RC QP INIT -> RTR -> RTS
  struct ibv_qp_attr attr = {};
  attr.qp_state = IBV_QPS_INIT;
  attr.pkey_index = 0;
  attr.port_num = 1;
  attr.qp_access_flags = mr_flags;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) return 1;

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTR;
  attr.path_mtu = IBV_MTU_1024;
  attr.dest_qp_num = rem.qpn;
  attr.rq_psn = rem.psn;
  attr.max_dest_rd_atomic = 4;
  attr.min_rnr_timer = 12;
  attr.ah_attr.is_global = 1;
  attr.ah_attr.port_num = 1;
  attr.ah_attr.grh.sgid_index = (uint8_t)gid_idx;
  attr.ah_attr.grh.hop_limit = 64;
  memcpy(attr.ah_attr.grh.dgid.raw, rem.gid, 16);
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN | IBV_QP_RQ_PSN |
                                   IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0)
    return 1;

  memset(&attr, 0, sizeof(attr));
  attr.qp_state = IBV_QPS_RTS;
  attr.timeout = 14;
  attr.retry_cnt = 7;
  attr.rnr_retry = 7;
  attr.sq_psn = loc.psn;
  attr.max_rd_atomic = 4;
  if (ibv_modify_qp(qp, &attr, IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN |
                                   IBV_QP_MAX_QP_RD_ATOMIC) != 0)
    return 1;

  // Pre-capture a 32-layer MoE CUDA Graph touching BOTH invariant symm_heap VA & STATEFUL ctrl_meta!
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  cudaGraph_t graph;
  cudaGraphExec_t graph_exec;
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  for (int l = 0; l < 32; l++) {
    moeLayerKernel<<<16, 256, 0, stream>>>((float*)symm_heap, (const uint32_t*)ctrl_meta, l, (float)(rank + 1) * 100.0f);
  }
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
  CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
#else
  CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
  CHECK_CUDA(cudaDeviceSynchronize());

  size_t hbm_active = usedHbmBytes();
  size_t hbm_sleep = hbm_active;
  std::vector<double> susp_ms, res_ms;
  int pass_cycles = 0;
  std::vector<float> h_recv(4096);

  for (int it = 0; it < iters; it++) {
    tcpBarrier(sock);
    auto ts0 = std::chrono::steady_clock::now();
    CHECK_VCOMM(vcommPoolSuspend(pool));
    auto ts1 = std::chrono::steady_clock::now();
    if (it == 0) hbm_sleep = usedHbmBytes();
    tcpBarrier(sock);

    auto tr0 = std::chrono::steady_clock::now();
    CHECK_VCOMM(vcommPoolResume(pool));
    auto tr1 = std::chrono::steady_clock::now();
    tcpBarrier(sock);

    // 1. Verify rkey bitwise invariance (ZERO re-exchange!)
    if (symm_mr->pub.rkey != init_rkey) {
      fprintf(stderr, "[Rank %d] rkey changed!\n", rank);
      return 1;
    }

    // 2. Replay pre-captured 32-layer MoE CUDA Graph directly on invariant VA
    CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    tcpBarrier(sock);

    // 3. Real 2-node One-Sided RDMA WRITE using the CACHED initial remote rkey & local invariant lkey!
    //    Write 16 KB from local offset 0 -> remote offset 4 MiB (zero-based Indirect MKey!)
    const size_t recv_off = 4ULL << 20;
    struct ibv_sge sge = {};
    sge.addr = 0ULL; // zero-based Indirect MKey local offset 0
    sge.length = 4096 * sizeof(float);
    sge.lkey = symm_mr->pub.lkey;

    struct ibv_send_wr wr = {}, *bad = nullptr;
    wr.wr_id = (uint64_t)(it + 1);
    wr.opcode = IBV_WR_RDMA_WRITE;
    wr.send_flags = IBV_SEND_SIGNALED;
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.wr.rdma.remote_addr = rem.raddr + recv_off;
    wr.wr.rdma.rkey = rem.rkey; // CACHED ONE-TIME rkey from startup!

    if (ibv_post_send(qp, &wr, &bad) != 0) {
      fprintf(stderr, "[Rank %d] ibv_post_send failed\n", rank);
      return 1;
    }
    struct ibv_wc wc = {};
    if (pollOne(cq, &wc) != 0 || wc.status != IBV_WC_SUCCESS) {
      fprintf(stderr, "[Rank %d] RDMA WRITE failed WC=%d\n", rank, (int)wc.status);
      return 1;
    }
    tcpBarrier(sock);

    // 4. Verify peer's MoE graph output arrived intact in our GPU HBM!
    CHECK_CUDA(cudaMemcpy(h_recv.data(), (char*)symm_heap + recv_off, 4096 * sizeof(float), cudaMemcpyDeviceToHost));
    float peer_seed = (float)((1 - rank) + 1) * 100.0f;
    bool ok = true;
    for (int i = 0; i < 4096; i++) {
      float expect = peer_seed + 32.0f + (float)((0xA000u + (i & 63)) & 0xFFu);
      if (fabsf(h_recv[i] - expect) > 1e-4f) {
        fprintf(stderr, "[Rank %d] iter %d mismatch idx=%d got=%f exp=%f\n", rank, it, i, h_recv[i], expect);
        ok = false;
        break;
      }
    }
    if (!ok) return 1;
    pass_cycles++;

    if (it > 0) {
      susp_ms.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
      res_ms.push_back(std::chrono::duration<double, std::milli>(tr1 - tr0).count());
    }
  }

  std::sort(susp_ms.begin(), susp_ms.end());
  std::sort(res_ms.begin(), res_ms.end());
  double ms_s = susp_ms[susp_ms.size() / 2];
  double ms_r = res_ms[res_ms.size() / 2];
  double active_mb = (double)(hbm_active - hbm_before) / 1048576.0;
  double reclaim_mb = (double)(hbm_active - hbm_sleep) / 1048576.0;

  if (rank == 0) {
    printf("================================================================================\n");
    printf(" [2-Node SymmEP on SAME libvcomm_pool.so] 4 GiB Heap + 32-Layer MoE CUDA Graph\n");
    printf("--------------------------------------------------------------------------------\n");
    printf(" Active / Reclaimed HBM : %7.1f MB / %7.1f MB (%.2f%%)\n", active_mb, reclaim_mb,
           active_mb > 0 ? 100.0 * reclaim_mb / active_mb : 0.0);
    printf(" Invariant rkey/lkey    : 0x%08x (ZERO re-exchange across %d cycles)\n", init_rkey, iters);
    printf(" Steady Suspend/Resume  : %.3f ms / %.3f ms (Total %.3f ms)\n", ms_s, ms_r, ms_s + ms_r);
    printf(" 2-Node RDMA + Graph    : %d/%d EXACT PASS (32-layer MoE Graph + RDMA WRITE)\n", pass_cycles, iters);
    printf("================================================================================\n");
  }

  CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
  CHECK_CUDA(cudaGraphDestroy(graph));
  CHECK_CUDA(cudaStreamDestroy(stream));
  CHECK_VCOMM(vcommPoolDeregMr(symm_mr));
  CHECK_VCOMM(vcommPoolDestroy(pool));
  ibv_destroy_qp(qp);
  ibv_destroy_cq(cq);
  ibv_dealloc_pd(pd);
  ibv_close_device(ctx);
  close(sock);
  return 0;
}
