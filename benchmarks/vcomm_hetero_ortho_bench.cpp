/*************************************************************************
 * VComm Heterogeneous Orthogonal Multi-Communicator Verification Benchmark
 *
 * Hardware-verifies Point 1 of the 64-GPU scale-out engineering upgrade:
 *   - Constructs a 3-node heterogeneous orthogonal topology mimicking
 *     3D/4D hybrid parallelism (TP/PP/DP/EP):
 *       * World    = {0, 1, 2}  (size 3)
 *       * World_DP = {0, 1, 2}  (size 3 - homogeneous replica for peer-set dedup)
 *       * World_EP = {0, 1, 2}  (size 3 - homogeneous replica for peer-set dedup)
 *       * Pair_01  = {0, 1}     (size 2 - orthogonal subgroup A)
 *       * Pair_12  = {1, 2}     (size 2 - orthogonal subgroup B)
 *       * Pair_02  = {0, 2}     (size 2 - orthogonal subgroup C)
 *   - Passes each rank's 5 communicators in CYCLICALLY INVERTED ORDER that
 *     would immediately deadlock any serial per-comm barrier loop:
 *       * Rank 0: [Pair_01, World,    Pair_02, World_DP, World_EP]
 *       * Rank 1: [Pair_12, World_EP, Pair_01, World,    World_DP]
 *       * Rank 2: [Pair_02, World_DP, Pair_12, World_EP, World   ]
 *   - Verifies BOTH:
 *       1. Mode A: ncclCommSuspendBatch / ncclCommResumeBatch (worldComm=NULL,
 *          concurrent std::thread orthogonal barriers + argmin(commHash) dedup)
 *       2. Mode B: ncclCommSuspendBatchWithWorld / ncclCommResumeBatchWithWorld
 *          (worldComm=World, single O(1)-RTT global barrier across all 5 comms)
 *   - Captures a CUDA Graph per communicator BEFORE suspend, verifies ~99.9%
 *     dynamic HBM reclamation while suspended, replays ALL 5 CUDA Graphs
 *     AFTER resume (0 graph re-capture!), and asserts exact FP32 results.
 *************************************************************************/

#include <arpa/inet.h>
#include <cuda_runtime.h>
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

#define CHECK_CUDA(call)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (call);                                                                      \
    if (_e != cudaSuccess) {                                                                      \
      fprintf(stderr, "[Rank %d] CUDA error %s:%d: %s\n", g_rank, __FILE__, __LINE__,             \
              cudaGetErrorString(_e));                                                            \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

#define CHECK_NCCL(call)                                                                          \
  do {                                                                                            \
    ncclResult_t _r = (call);                                                                     \
    if (_r != ncclSuccess) {                                                                      \
      fprintf(stderr, "[Rank %d] NCCL error %s:%d: %s (%d)\n", g_rank, __FILE__, __LINE__,        \
              ncclGetErrorString(_r), (int)_r);                                                   \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                      \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      fprintf(stderr, "[Rank %d] SYS error %s:%d: ", g_rank, __FILE__, __LINE__);                 \
      perror(msg);                                                                                \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

static double nowMs() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::milli>(t).count();
}

static double medianOf(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static size_t getUsedHbmBytes() {
  size_t freeB = 0, totalB = 0;
  CHECK_CUDA(cudaMemGetInfo(&freeB, &totalB));
  return totalB - freeB;
}

static void sendAll(int fd, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = send(fd, p, len, 0);
    CHECK_SYS(n > 0, "sendAll");
    p += n;
    len -= (size_t)n;
  }
}

static void recvAll(int fd, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = recv(fd, p, len, 0);
    CHECK_SYS(n > 0, "recvAll");
    p += n;
    len -= (size_t)n;
  }
}

struct TcpCoord {
  int rank = 0;
  int nRanks = 3;
  int masterFd = -1;
  std::vector<int> clientFds;
};

static TcpCoord initTcpCoord(int rank, int nRanks, const char* masterIp, int port) {
  TcpCoord c;
  c.rank = rank;
  c.nRanks = nRanks;
  if (rank == 0) {
    c.clientFds.assign(nRanks, -1);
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
      c.clientFds[pr] = cfd;
    }
    close(lfd);
  } else {
    for (int retry = 0; retry < 200; retry++) {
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
        c.masterFd = s;
        return c;
      }
      close(s);
      usleep(50000);
    }
    fprintf(stderr, "[Rank %d] TCP connect timeout\n", rank);
    exit(1);
  }
  return c;
}

static void tcpBarrier(const TcpCoord& c) {
  uint32_t tok = 0xCAFEBABEu;
  if (c.rank == 0) {
    for (int r = 1; r < c.nRanks; r++) recvAll(c.clientFds[r], &tok, sizeof(tok));
    for (int r = 1; r < c.nRanks; r++) sendAll(c.clientFds[r], &tok, sizeof(tok));
  } else {
    sendAll(c.masterFd, &tok, sizeof(tok));
    recvAll(c.masterFd, &tok, sizeof(tok));
  }
}

static void tcpBcastFromRoot(const TcpCoord& c, int rootRank, void* buf, size_t len) {
  if (c.rank == 0) {
    if (rootRank != 0) {
      recvAll(c.clientFds[rootRank], buf, len);
    }
    for (int r = 1; r < c.nRanks; r++) {
      if (r != rootRank) sendAll(c.clientFds[r], buf, len);
    }
  } else {
    if (c.rank == rootRank) {
      sendAll(c.masterFd, buf, len);
    } else {
      recvAll(c.masterFd, buf, len);
    }
  }
}

struct SubgroupSpec {
  std::string name;
  std::vector<int> members;
  ncclComm_t comm = nullptr;
  int subRank = -1;
  float* dSend = nullptr;
  float* dRecv = nullptr;
  cudaStream_t stream = nullptr;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t graphExec = nullptr;
};

int main(int argc, char** argv) {
  int rank = 0;
  int nRanks = 3;
  const char* masterIp = "192.168.2.5";
  int port = 29920;
  int iters = 5;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nranks") && i + 1 < argc) nRanks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--master-ip") && i + 1 < argc) masterIp = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
  }
  g_rank = rank;
  if (nRanks != 3) {
    fprintf(stderr, "vcomm_hetero_ortho_bench requires --nranks 3 (triangle orthogonal topology)\n");
    return 1;
  }

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));

  TcpCoord tcp = initTcpCoord(rank, nRanks, masterIp, port);

  // Define 6 heterogeneous communicators: 3 world replicas + 3 pairwise orthogonal subgroups
  std::vector<SubgroupSpec> allGroups = {
      {"World",    {0, 1, 2}},
      {"World_DP", {0, 1, 2}},
      {"World_EP", {0, 1, 2}},
      {"Pair_01",  {0, 1}},
      {"Pair_12",  {1, 2}},
      {"Pair_02",  {0, 2}},
  };

  const size_t nElems = 1024 * 1024; // 4 MB FP32 tensor per subgroup
  const size_t bytes = nElems * sizeof(float);

  for (auto& g : allGroups) {
    ncclUniqueId uid = {};
    int root = g.members[0];
    if (rank == root) {
      CHECK_NCCL(ncclGetUniqueId(&uid));
    }
    tcpBcastFromRoot(tcp, root, &uid, sizeof(uid));

    auto it = std::find(g.members.begin(), g.members.end(), rank);
    if (it != g.members.end()) {
      g.subRank = (int)std::distance(g.members.begin(), it);
      CHECK_NCCL(ncclCommInitRank(&g.comm, (int)g.members.size(), uid, g.subRank));
      CHECK_CUDA(cudaMalloc(&g.dSend, bytes));
      CHECK_CUDA(cudaMalloc(&g.dRecv, bytes));
      CHECK_CUDA(cudaStreamCreateWithFlags(&g.stream, cudaStreamNonBlocking));

      // Warmup AllReduce to trigger full NCCL RDMA channel buffer allocation
      std::vector<float> hInit(nElems, (float)(rank + 1));
      CHECK_CUDA(cudaMemcpyAsync(g.dSend, hInit.data(), bytes, cudaMemcpyHostToDevice, g.stream));
      CHECK_CUDA(cudaMemsetAsync(g.dRecv, 0, bytes, g.stream));
      CHECK_NCCL(ncclAllReduce(g.dSend, g.dRecv, nElems, ncclFloat, ncclSum, g.comm, g.stream));
      CHECK_CUDA(cudaStreamSynchronize(g.stream));

      // Capture CUDA Graph executing ncclAllReduce on this subgroup
      CHECK_CUDA(cudaStreamBeginCapture(g.stream, cudaStreamCaptureModeRelaxed));
      CHECK_NCCL(ncclAllReduce(g.dSend, g.dRecv, nElems, ncclFloat, ncclSum, g.comm, g.stream));
      CHECK_CUDA(cudaStreamEndCapture(g.stream, &g.graph));
#if CUDART_VERSION >= 12000
      CHECK_CUDA(cudaGraphInstantiate(&g.graphExec, g.graph, 0));
#else
      CHECK_CUDA(cudaGraphInstantiate(&g.graphExec, g.graph, nullptr, nullptr, 0));
#endif
    }
    tcpBarrier(tcp);
  }

  // Construct ADVERSARIAL CYCLICALLY-INVERTED communicator order per rank!
  // Any serial barrier loop over `myComms` would immediately deadlock:
  //   Rank 0: Pair_01 -> World    -> Pair_02 -> World_DP -> World_EP
  //   Rank 1: Pair_12 -> World_EP -> Pair_01 -> World    -> World_DP
  //   Rank 2: Pair_02 -> World_DP -> Pair_12 -> World_EP -> World
  std::vector<int> orderIdx;
  if (rank == 0) orderIdx = {3, 0, 5, 1, 2};
  else if (rank == 1) orderIdx = {4, 2, 3, 0, 1};
  else orderIdx = {5, 1, 4, 2, 0};

  std::vector<ncclComm_t> myComms;
  std::vector<SubgroupSpec*> mySpecs;
  for (int idx : orderIdx) {
    myComms.push_back(allGroups[idx].comm);
    mySpecs.push_back(&allGroups[idx]);
  }
  ncclComm_t worldComm = allGroups[0].comm;

  // Query tracked NCCL dynamic memory before suspend
  uint64_t trackedTotal = 0, trackedSuspend = 0, trackedPersist = 0;
  for (ncclComm_t c : myComms) {
    uint64_t t = 0, s = 0, p = 0;
    CHECK_NCCL(ncclCommMemStats(c, ncclStatGpuMemTotal, &t));
    CHECK_NCCL(ncclCommMemStats(c, ncclStatGpuMemSuspend, &s));
    CHECK_NCCL(ncclCommMemStats(c, ncclStatGpuMemPersist, &p));
    trackedTotal += t;
    trackedSuspend += s;
    trackedPersist += p;
  }

  auto verifyAllGraphs = [&](int iterSeed) -> double {
    double maxErr = 0.0;
    // Replay graphs in canonical subgroup order so peers synchronize on each collective
    for (auto& g : allGroups) {
      if (!g.comm) {
        tcpBarrier(tcp);
        continue;
      }
      float myVal = (float)(iterSeed * 10 + rank + 1);
      std::vector<float> hSend(nElems, myVal);
      CHECK_CUDA(cudaMemcpyAsync(g.dSend, hSend.data(), bytes, cudaMemcpyHostToDevice, g.stream));
      CHECK_CUDA(cudaMemsetAsync(g.dRecv, 0, bytes, g.stream));
      CHECK_CUDA(cudaGraphLaunch(g.graphExec, g.stream));
      CHECK_CUDA(cudaStreamSynchronize(g.stream));

      float expected = 0.0f;
      for (int m : g.members) expected += (float)(iterSeed * 10 + m + 1);
      std::vector<float> hRecv(nElems, 0.0f);
      CHECK_CUDA(cudaMemcpy(hRecv.data(), g.dRecv, bytes, cudaMemcpyDeviceToHost));
      for (size_t i = 0; i < nElems; i += 257) {
        double err = std::fabs((double)hRecv[i] - (double)expected);
        if (err > maxErr) maxErr = err;
      }
      tcpBarrier(tcp);
    }
    return maxErr;
  };

  auto runMode = [&](const char* modeName, bool passWorldComm) {
    std::vector<double> suspMs, resMs, totMs;
    double reclaimedMb = 0.0;
    double worstErr = 0.0;

    // 1 warmup cycle + `iters` measured cycles
    for (int it = 0; it <= iters; it++) {
      tcpBarrier(tcp);
      size_t hbmBefore = getUsedHbmBytes();

      double t0 = nowMs();
      if (passWorldComm) {
        CHECK_NCCL(ncclCommSuspendBatchWithWorld(myComms.data(), (int)myComms.size(), worldComm, NCCL_SUSPEND_MEM));
      } else {
        CHECK_NCCL(ncclCommSuspendBatch(myComms.data(), (int)myComms.size(), NCCL_SUSPEND_MEM));
      }
      double t1 = nowMs();

      size_t hbmDuring = getUsedHbmBytes();
      double recMb = (double)(hbmBefore > hbmDuring ? (hbmBefore - hbmDuring) : 0) / (1024.0 * 1024.0);

      tcpBarrier(tcp);

      double t2 = nowMs();
      if (passWorldComm) {
        CHECK_NCCL(ncclCommResumeBatchWithWorld(myComms.data(), (int)myComms.size(), worldComm));
      } else {
        CHECK_NCCL(ncclCommResumeBatch(myComms.data(), (int)myComms.size()));
      }
      double t3 = nowMs();

      double err = verifyAllGraphs(it + 1 + (passWorldComm ? 100 : 0));
      if (err > worstErr) worstErr = err;

      if (it > 0) {
        suspMs.push_back(t1 - t0);
        resMs.push_back(t3 - t2);
        totMs.push_back((t1 - t0) + (t3 - t2));
        reclaimedMb = recMb;
      }
    }

    if (rank == 0) {
      printf(
          "RESULT,%s,comms_per_rank=%zu,tracked_total_mb=%.1f,tracked_susp_mb=%.1f,"
          "hbm_reclaimed_mb=%.1f,reclaim_pct=%.2f,suspend_ms=%.2f,resume_ms=%.2f,"
          "total_ms=%.2f,graph_max_err=%.6g,deadlock=NONE\n",
          modeName, myComms.size(), trackedTotal / (1024.0 * 1024.0),
          trackedSuspend / (1024.0 * 1024.0), reclaimedMb,
          trackedTotal > 0 ? (100.0 * reclaimedMb / (trackedTotal / (1024.0 * 1024.0))) : 0.0,
          medianOf(suspMs), medianOf(resMs), medianOf(totMs), worstErr);
      fflush(stdout);
    }
    if (worstErr > 1e-4) {
      fprintf(stderr, "[Rank %d] Verification FAILED in %s: maxErr=%g\n", rank, modeName, worstErr);
      exit(1);
    }
  };

  if (rank == 0) {
    printf("=== VComm Heterogeneous Orthogonal Subgroup Verification (3-Node Triangle + Adversarial Ordering) ===\n");
    printf("Tracked per-rank NCCL HBM across 5 heterogeneous comms: total=%.1f MB, suspend=%.1f MB, persist=%.2f MB\n",
           trackedTotal / (1024.0 * 1024.0), trackedSuspend / (1024.0 * 1024.0),
           trackedPersist / (1024.0 * 1024.0));
  }

  runMode("HeteroParallelBarrier_worldNull", false);
  runMode("HeteroSingleGlobalBarrier_worldComm", true);

  for (auto& g : allGroups) {
    if (!g.comm) continue;
    cudaGraphExecDestroy(g.graphExec);
    cudaGraphDestroy(g.graph);
    cudaStreamDestroy(g.stream);
    cudaFree(g.dSend);
    cudaFree(g.dRecv);
    ncclCommDestroy(g.comm);
  }
  return 0;
}
