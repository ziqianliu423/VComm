/*************************************************************************
 * VComm-NCCL Multi-Node Cross-System Benchmark (2-Node & 3-Node RoCE v2)
 *
 * Unified binary (via dynamic dlsym) evaluating FOUR real systems:
 *  1. Destroy/Recreate   (--mode destroy): Destroy comms & re-init + re-capture CUDA Graphs
 *  2. Ant ASystem AMem   (--mode amem)   : inclusionAI/asystem-amem (NCCL 2.27.5 + libamem_nccl.so)
 *  3. Upstream NCCL 2.32 (--mode suspend): Official NVIDIA ncclCommSuspend / ncclCommResume
 *  4. VComm-NCCL (Ours)  (--mode suspend): Point 3 GDRDMA Zero-Copy + Point 4 Arena/Pack + Batch
 *
 * Supports arbitrary nRanks >= 2 (e.g. N=2 [130,131] and N=3 [130,131,132] Ring/Tree/P2P).
 *************************************************************************/

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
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
#include <numeric>
#include <string>
#include <vector>

#define CHECK_CUDA(cmd)                                                                       \
  do {                                                                                        \
    cudaError_t e = (cmd);                                                                    \
    if (e != cudaSuccess) {                                                                   \
      fprintf(stderr, "[Rank %d] CUDA error %s:%d: %s\n", g_rank, __FILE__, __LINE__,         \
              cudaGetErrorString(e));                                                         \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

#define CHECK_NCCL(cmd)                                                                       \
  do {                                                                                        \
    ncclResult_t r = (cmd);                                                                   \
    if (r != ncclSuccess) {                                                                   \
      fprintf(stderr, "[Rank %d] NCCL error %s:%d: %s (%d)\n", g_rank, __FILE__, __LINE__,    \
              ncclGetErrorString(r), (int)r);                                                 \
      exit(1);                                                                                \
    }                                                                                         \
  } while (0)

static int g_rank = 0;

// Dynamic symbols so the exact same binary runs against NCCL 2.27.5 (AMem) and NCCL 2.32.7 (Upstream / VComm)
typedef ncclResult_t (*ncclCommSuspendFn_t)(ncclComm_t comm, int flags);
typedef ncclResult_t (*ncclCommResumeFn_t)(ncclComm_t comm);
typedef ncclResult_t (*ncclCommMemStatsFn_t)(ncclComm_t comm, int stat, uint64_t* value);
typedef ncclResult_t (*ncclCommSuspendBatchFn_t)(ncclComm_t* comms, int nComms, int flags);
typedef ncclResult_t (*ncclCommResumeBatchFn_t)(ncclComm_t* comms, int nComms);
typedef ncclResult_t (*ncclAmemPauseFn_t)(ncclComm_t* comm);
typedef ncclResult_t (*ncclAmemResumeFn_t)(ncclComm_t* comm);

static constexpr int VCOMM_SUSPEND_MEM = 0x1;
static constexpr int VCOMM_STAT_TOTAL = 0;
static constexpr int VCOMM_STAT_SUSPEND = 1;
static constexpr int VCOMM_STAT_PERSIST = 2;
static constexpr int VCOMM_STAT_OFFLOAD_PAYLOAD = 4;
static constexpr int VCOMM_STAT_HOST_ARENA_POOL = 5;

static void sendAll(int sock, const void* buf, size_t len) {
  const char* p = (const char*)buf;
  while (len > 0) {
    ssize_t n = send(sock, p, len, 0);
    if (n <= 0) {
      perror("sendAll");
      exit(1);
    }
    p += n;
    len -= (size_t)n;
  }
}

static void recvAll(int sock, void* buf, size_t len) {
  char* p = (char*)buf;
  while (len > 0) {
    ssize_t n = recv(sock, p, len, 0);
    if (n <= 0) {
      perror("recvAll");
      exit(1);
    }
    p += n;
    len -= (size_t)n;
  }
}

struct CtrlGroup {
  int rank;
  int nRanks;
  int masterSock;              // used by rank > 0
  std::vector<int> clientSocks; // size nRanks on rank 0 (index r -> socket for rank r)
};

static CtrlGroup establishTcpGroup(int rank, int nRanks, const char* masterIp, int port) {
  CtrlGroup g;
  g.rank = rank;
  g.nRanks = nRanks;
  g.masterSock = -1;
  if (rank == 0) {
    g.clientSocks.assign(nRanks, -1);
    int listenFd = socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    struct sockaddr_in addr = {};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons((uint16_t)port);
    if (bind(listenFd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
      perror("bind");
      exit(1);
    }
    listen(listenFd, std::max(64, nRanks * 2));
    for (int i = 1; i < nRanks; i++) {
      int connFd = accept(listenFd, nullptr, nullptr);
      if (connFd < 0) {
        perror("accept");
        exit(1);
      }
      setsockopt(connFd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
      int32_t peerRank = -1;
      recvAll(connFd, &peerRank, sizeof(peerRank));
      if (peerRank < 1 || peerRank >= nRanks) {
        fprintf(stderr, "Invalid peerRank %d\n", peerRank);
        exit(1);
      }
      g.clientSocks[peerRank] = connFd;
    }
    close(listenFd);
  } else {
    for (int retry = 0; retry < 150; retry++) {
      int sock = socket(AF_INET, SOCK_STREAM, 0);
      struct sockaddr_in addr = {};
      addr.sin_family = AF_INET;
      addr.sin_port = htons((uint16_t)port);
      inet_pton(AF_INET, masterIp, &addr.sin_addr);
      if (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
        int opt = 1;
        setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
        int32_t myRank = rank;
        sendAll(sock, &myRank, sizeof(myRank));
        g.masterSock = sock;
        return g;
      }
      close(sock);
      usleep(100000);
    }
    fprintf(stderr, "[Rank %d] Failed to connect to master %s:%d\n", rank, masterIp, port);
    exit(1);
  }
  return g;
}

static void closeTcpGroup(CtrlGroup& g) {
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) {
      if (g.clientSocks[r] >= 0) close(g.clientSocks[r]);
    }
  } else if (g.masterSock >= 0) {
    close(g.masterSock);
  }
}

static void tcpBarrier(const CtrlGroup& g) {
  uint32_t token = 0x5A5AA5A5u;
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) recvAll(g.clientSocks[r], &token, sizeof(token));
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], &token, sizeof(token));
  } else {
    sendAll(g.masterSock, &token, sizeof(token));
    recvAll(g.masterSock, &token, sizeof(token));
  }
}

static void tcpBroadcast(const CtrlGroup& g, void* buf, size_t bytes) {
  if (g.rank == 0) {
    for (int r = 1; r < g.nRanks; r++) sendAll(g.clientSocks[r], buf, bytes);
  } else {
    recvAll(g.masterSock, buf, bytes);
  }
}

static size_t getUsedGpuMemBytes() {
  size_t freeB = 0, totalB = 0;
  CHECK_CUDA(cudaMemGetInfo(&freeB, &totalB));
  return totalB - freeB;
}

static double nowUs() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::micro>(t).count();
}

__global__ void fillFloatKernel(float* dst, size_t n, float val) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = idx; i < n; i += stride) {
    dst[i] = val;
  }
}

__global__ void maxAbsDiffKernel(const float* buf, size_t n, float expected, float* outMaxErr) {
  __shared__ float sdata[256];
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  float localMax = 0.0f;
  for (size_t i = idx; i < n; i += stride) {
    float err = fabsf(buf[i] - expected);
    if (err > localMax) localMax = err;
  }
  sdata[threadIdx.x] = localMax;
  __syncthreads();
  for (int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      if (sdata[threadIdx.x + s] > sdata[threadIdx.x]) {
        sdata[threadIdx.x] = sdata[threadIdx.x + s];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && sdata[0] > 0.0f) {
    atomicMax((int*)outMaxErr, __float_as_int(sdata[0]));
  }
}

static float checkBufferExact(const float* d_buf, size_t count, float expected, float* d_errScratch,
                              cudaStream_t stream) {
  CHECK_CUDA(cudaMemsetAsync(d_errScratch, 0, sizeof(float), stream));
  int blocks = (int)std::min<size_t>((count + 255) / 256, 256);
  maxAbsDiffKernel<<<blocks, 256, 0, stream>>>(d_buf, count, expected, d_errScratch);
  float h_err = 0.0f;
  CHECK_CUDA(cudaMemcpyAsync(&h_err, d_errScratch, sizeof(float), cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  return h_err;
}

static double medianOf(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

static void captureAllGraphs(
    int nComms,
    const size_t protoCounts[3],
    float* d_send[3],
    float* d_recv[3],
    const std::vector<ncclComm_t>& comms,
    cudaStream_t workStream,
    cudaGraph_t protoGraphs[3],
    cudaGraphExec_t protoGraphExecs[3],
    cudaGraph_t* multiCommGraph,
    cudaGraphExec_t* multiCommGraphExec) {
  for (int p = 0; p < 3; p++) {
    CHECK_CUDA(cudaStreamBeginCapture(workStream, cudaStreamCaptureModeGlobal));
    CHECK_NCCL(ncclAllReduce(d_send[p], d_recv[p], protoCounts[p], ncclFloat32, ncclSum, comms[0], workStream));
    CHECK_CUDA(cudaStreamEndCapture(workStream, &protoGraphs[p]));
#if CUDART_VERSION >= 12000
    CHECK_CUDA(cudaGraphInstantiate(&protoGraphExecs[p], protoGraphs[p], 0));
#else
    CHECK_CUDA(cudaGraphInstantiate(&protoGraphExecs[p], protoGraphs[p], nullptr, nullptr, 0));
#endif
  }
  if (nComms > 1) {
    CHECK_CUDA(cudaStreamBeginCapture(workStream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < nComms; k++) {
      CHECK_NCCL(ncclAllReduce(d_send[1], d_recv[1], protoCounts[1], ncclFloat32, ncclSum, comms[k], workStream));
    }
    CHECK_CUDA(cudaStreamEndCapture(workStream, multiCommGraph));
#if CUDART_VERSION >= 12000
    CHECK_CUDA(cudaGraphInstantiate(multiCommGraphExec, *multiCommGraph, 0));
#else
    CHECK_CUDA(cudaGraphInstantiate(multiCommGraphExec, *multiCommGraph, nullptr, nullptr, 0));
#endif
  }
}

static void destroyAllGraphs(
    cudaGraph_t protoGraphs[3],
    cudaGraphExec_t protoGraphExecs[3],
    cudaGraph_t* multiCommGraph,
    cudaGraphExec_t* multiCommGraphExec) {
  for (int p = 0; p < 3; p++) {
    if (protoGraphExecs[p]) { CHECK_CUDA(cudaGraphExecDestroy(protoGraphExecs[p])); protoGraphExecs[p] = nullptr; }
    if (protoGraphs[p]) { CHECK_CUDA(cudaGraphDestroy(protoGraphs[p])); protoGraphs[p] = nullptr; }
  }
  if (*multiCommGraphExec) { CHECK_CUDA(cudaGraphExecDestroy(*multiCommGraphExec)); *multiCommGraphExec = nullptr; }
  if (*multiCommGraph) { CHECK_CUDA(cudaGraphDestroy(*multiCommGraph)); *multiCommGraph = nullptr; }
}

static void warmupAllComms(
    int rank,
    int nRanks,
    int nComms,
    const size_t protoCounts[3],
    float* d_send[3],
    float* d_recv[3],
    float* d_bwSend,
    float* d_bwRecv,
    const std::vector<ncclComm_t>& comms,
    cudaStream_t workStream) {
  const int nextPeer = (rank + 1) % nRanks;
  const int prevPeer = (rank + nRanks - 1) % nRanks;
  for (int k = 0; k < nComms; k++) {
    for (int p = 0; p < 3; p++) {
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_send[p], protoCounts[p], (float)(rank + 1));
      CHECK_NCCL(ncclAllReduce(d_send[p], d_recv[p], protoCounts[p], ncclFloat32, ncclSum, comms[k], workStream));
    }
    CHECK_NCCL(ncclGroupStart());
    CHECK_NCCL(ncclSend(d_bwSend, 1024 * 1024, ncclFloat32, nextPeer, comms[k], workStream));
    CHECK_NCCL(ncclRecv(d_bwRecv, 1024 * 1024, ncclFloat32, prevPeer, comms[k], workStream));
    CHECK_NCCL(ncclGroupEnd());
  }
  CHECK_CUDA(cudaStreamSynchronize(workStream));
}

int main(int argc, char** argv) {
  int rank = 0;
  int localRank = -1;
  int nRanks = 2;
  const char* masterIp = "192.168.2.5";
  int port = 29610;
  int nComms = 1;
  int iters = 10;
  int useBatchApi = 1;
  std::string mode = "suspend"; // "suspend" | "amem" | "destroy"
  const char* label = "test";

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--rank") && i + 1 < argc) rank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--local-rank") && i + 1 < argc) localRank = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nranks") && i + 1 < argc) nRanks = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--master-ip") && i + 1 < argc) masterIp = argv[++i];
    else if (!strcmp(argv[i], "--port") && i + 1 < argc) port = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ncomms") && i + 1 < argc) nComms = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--batch") && i + 1 < argc) useBatchApi = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--mode") && i + 1 < argc) mode = argv[++i];
    else if (!strcmp(argv[i], "--label") && i + 1 < argc) label = argv[++i];
  }
  if (localRank < 0) {
    const char* lrEnv = getenv("LOCAL_RANK");
    localRank = (lrEnv && *lrEnv) ? atoi(lrEnv) : 0;
  }
  g_rank = rank;

  CHECK_CUDA(cudaSetDevice(localRank));
  CHECK_CUDA(cudaFree(0));

  ncclCommSuspendFn_t fnSuspend = (ncclCommSuspendFn_t)dlsym(RTLD_DEFAULT, "ncclCommSuspend");
  ncclCommResumeFn_t fnResume = (ncclCommResumeFn_t)dlsym(RTLD_DEFAULT, "ncclCommResume");
  ncclCommMemStatsFn_t fnMemStats = (ncclCommMemStatsFn_t)dlsym(RTLD_DEFAULT, "ncclCommMemStats");
  ncclCommSuspendBatchFn_t fnSuspendBatch =
      (ncclCommSuspendBatchFn_t)dlsym(RTLD_DEFAULT, "ncclCommSuspendBatch");
  ncclCommResumeBatchFn_t fnResumeBatch =
      (ncclCommResumeBatchFn_t)dlsym(RTLD_DEFAULT, "ncclCommResumeBatch");
  ncclAmemPauseFn_t fnAmemPause = (ncclAmemPauseFn_t)dlsym(RTLD_DEFAULT, "ncclPause");
  ncclAmemResumeFn_t fnAmemResume = (ncclAmemResumeFn_t)dlsym(RTLD_DEFAULT, "ncclResume");

  bool batchActive = (mode == "suspend") && (useBatchApi != 0) &&
                     (fnSuspendBatch != nullptr) && (fnResumeBatch != nullptr);

  if (mode == "suspend" && (!fnSuspend || !fnResume)) {
    fprintf(stderr, "[Rank %d] Error: ncclCommSuspend/Resume symbols not found!\n", rank);
    return 1;
  }
  if (mode == "amem" && (!fnAmemPause || !fnAmemResume)) {
    fprintf(stderr, "[Rank %d] Error: Ant AMem ncclPause/ncclResume symbols not found!\n", rank);
    return 1;
  }

  int ncclVer = 0;
  CHECK_NCCL(ncclGetVersion(&ncclVer));

  CtrlGroup ctrl = establishTcpGroup(rank, nRanks, masterIp, port);
  tcpBarrier(ctrl);

  const size_t protoCounts[3] = {1024, 32768, 16ULL * 1024 * 1024};
  float* d_send[3] = {nullptr, nullptr, nullptr};
  float* d_recv[3] = {nullptr, nullptr, nullptr};
  for (int p = 0; p < 3; p++) {
    CHECK_CUDA(cudaMalloc(&d_send[p], protoCounts[p] * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_recv[p], protoCounts[p] * sizeof(float)));
  }

  const size_t bwCount = 64ULL * 1024 * 1024; // 256 MB
  float *d_bwSend = nullptr, *d_bwRecv = nullptr, *d_errScratch = nullptr;
  CHECK_CUDA(cudaMalloc(&d_bwSend, bwCount * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_bwRecv, bwCount * sizeof(float)));
  CHECK_CUDA(cudaMalloc(&d_errScratch, sizeof(float)));

  cudaStream_t workStream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&workStream, cudaStreamNonBlocking));
  CHECK_CUDA(cudaDeviceSynchronize());
  tcpBarrier(ctrl);

  size_t hbmBeforeInit = getUsedGpuMemBytes();

  std::vector<ncclUniqueId> uids(nComms);
  if (rank == 0) {
    for (int k = 0; k < nComms; k++) CHECK_NCCL(ncclGetUniqueId(&uids[k]));
  }
  tcpBroadcast(ctrl, uids.data(), nComms * sizeof(ncclUniqueId));

  double tInit0 = nowUs();
  std::vector<ncclComm_t> comms(nComms, nullptr);
  for (int k = 0; k < nComms; k++) {
    CHECK_NCCL(ncclCommInitRank(&comms[k], nRanks, uids[k], rank));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  double initMs = (nowUs() - tInit0) / 1000.0;

  warmupAllComms(rank, nRanks, nComms, protoCounts, d_send, d_recv, d_bwSend, d_bwRecv, comms, workStream);
  CHECK_CUDA(cudaDeviceSynchronize());
  tcpBarrier(ctrl);

  cudaGraph_t protoGraphs[3] = {nullptr, nullptr, nullptr};
  cudaGraphExec_t protoGraphExecs[3] = {nullptr, nullptr, nullptr};
  cudaGraph_t multiCommGraph = nullptr;
  cudaGraphExec_t multiCommGraphExec = nullptr;

  captureAllGraphs(nComms, protoCounts, d_send, d_recv, comms, workStream,
                   protoGraphs, protoGraphExecs, &multiCommGraph, &multiCommGraphExec);
  for (int p = 0; p < 3; p++) {
    CHECK_CUDA(cudaGraphLaunch(protoGraphExecs[p], workStream));
  }
  if (multiCommGraphExec) CHECK_CUDA(cudaGraphLaunch(multiCommGraphExec, workStream));
  CHECK_CUDA(cudaStreamSynchronize(workStream));
  CHECK_CUDA(cudaDeviceSynchronize());
  tcpBarrier(ctrl);

  size_t hbmActive = getUsedGpuMemBytes();
  size_t activeNcclHbmBytes = (hbmActive > hbmBeforeInit) ? (hbmActive - hbmBeforeInit) : 0;

  uint64_t statTotalSum = 0, statSuspendSum = 0, statPersistSum = 0, statPayloadSum = 0, statArenaBytes = 0;
  if (fnMemStats) {
    for (int k = 0; k < nComms; k++) {
      uint64_t v = 0;
      if (fnMemStats(comms[k], VCOMM_STAT_TOTAL, &v) == ncclSuccess) statTotalSum += v;
      if (fnMemStats(comms[k], VCOMM_STAT_SUSPEND, &v) == ncclSuccess) statSuspendSum += v;
      if (fnMemStats(comms[k], VCOMM_STAT_PERSIST, &v) == ncclSuccess) statPersistSum += v;
      if (fnMemStats(comms[k], VCOMM_STAT_OFFLOAD_PAYLOAD, &v) == ncclSuccess) statPayloadSum += v;
    }
  }

  std::vector<double> suspendLatMs;
  std::vector<double> resumeLatMs;
  double coldSuspendMs = 0.0, coldResumeMs = 0.0;
  size_t hbmSleep = hbmActive;
  size_t hbmAfterResume = hbmActive;
  int graphPassCount = 0;
  int totalGraphChecks = 0;
  float worstGraphErr = 0.0f;

  const int nextPeer = (rank + 1) % nRanks;
  const int prevPeer = (rank + nRanks - 1) % nRanks;

  for (int it = 0; it < iters; it++) {
    tcpBarrier(ctrl);
    double ts0 = nowUs();
    if (mode == "suspend") {
      if (batchActive) {
        CHECK_NCCL(fnSuspendBatch(comms.data(), nComms, VCOMM_SUSPEND_MEM));
      } else {
        for (int k = 0; k < nComms; k++) {
          CHECK_NCCL(fnSuspend(comms[k], VCOMM_SUSPEND_MEM));
        }
      }
    } else if (mode == "amem") {
      CHECK_CUDA(cudaDeviceSynchronize());
      CHECK_NCCL(fnAmemPause(nullptr));
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (mode == "destroy") {
      destroyAllGraphs(protoGraphs, protoGraphExecs, &multiCommGraph, &multiCommGraphExec);
      for (int k = 0; k < nComms; k++) {
        CHECK_NCCL(ncclCommDestroy(comms[k]));
        comms[k] = nullptr;
      }
      CHECK_CUDA(cudaDeviceSynchronize());
    }
    double ts1 = nowUs();

    if (it == 0) {
      hbmSleep = getUsedGpuMemBytes();
      if (fnMemStats && comms[0] != nullptr) {
        uint64_t arenaV = 0;
        if (fnMemStats(comms[0], VCOMM_STAT_HOST_ARENA_POOL, &arenaV) == ncclSuccess) {
          statArenaBytes = arenaV;
        }
      }
    }

    tcpBarrier(ctrl);
    if (mode == "destroy") {
      if (rank == 0) {
        for (int k = 0; k < nComms; k++) CHECK_NCCL(ncclGetUniqueId(&uids[k]));
      }
      tcpBroadcast(ctrl, uids.data(), nComms * sizeof(ncclUniqueId));
      tcpBarrier(ctrl);
    }

    double tr0 = nowUs();
    if (mode == "suspend") {
      if (batchActive) {
        CHECK_NCCL(fnResumeBatch(comms.data(), nComms));
      } else {
        for (int k = 0; k < nComms; k++) {
          CHECK_NCCL(fnResume(comms[k]));
        }
      }
    } else if (mode == "amem") {
      CHECK_NCCL(fnAmemResume(nullptr));
      CHECK_CUDA(cudaDeviceSynchronize());
    } else if (mode == "destroy") {
      for (int k = 0; k < nComms; k++) {
        CHECK_NCCL(ncclCommInitRank(&comms[k], nRanks, uids[k], rank));
      }
      warmupAllComms(rank, nRanks, nComms, protoCounts, d_send, d_recv, d_bwSend, d_bwRecv, comms, workStream);
      captureAllGraphs(nComms, protoCounts, d_send, d_recv, comms, workStream,
                       protoGraphs, protoGraphExecs, &multiCommGraph, &multiCommGraphExec);
      CHECK_CUDA(cudaDeviceSynchronize());
    }
    double tr1 = nowUs();

    double sMs = (ts1 - ts0) / 1000.0;
    double rMs = (tr1 - tr0) / 1000.0;
    if (it == 0) {
      coldSuspendMs = sMs;
      coldResumeMs = rMs;
      hbmAfterResume = getUsedGpuMemBytes();
    } else {
      suspendLatMs.push_back(sMs);
      resumeLatMs.push_back(rMs);
    }
    if (iters == 1) {
      suspendLatMs.push_back(sMs);
      resumeLatMs.push_back(rMs);
    }

    float valRank = (float)((it + 1) * 1.5f + rank);
    float expectedSum = 0.0f;
    for (int r = 0; r < nRanks; r++) expectedSum += (float)((it + 1) * 1.5f + r);

    for (int p = 0; p < 3; p++) {
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_send[p], protoCounts[p], valRank);
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_recv[p], protoCounts[p], -999.0f);
      CHECK_CUDA(cudaGraphLaunch(protoGraphExecs[p], workStream));
      float err = checkBufferExact(d_recv[p], protoCounts[p], expectedSum, d_errScratch, workStream);
      totalGraphChecks++;
      if (err == 0.0f) graphPassCount++;
      if (err > worstGraphErr) worstGraphErr = err;
    }

    if (nComms > 1 && multiCommGraphExec != nullptr) {
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_send[1], protoCounts[1], valRank);
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_recv[1], protoCounts[1], -999.0f);
      CHECK_CUDA(cudaGraphLaunch(multiCommGraphExec, workStream));
      float err = checkBufferExact(d_recv[1], protoCounts[1], expectedSum, d_errScratch, workStream);
      totalGraphChecks++;
      if (err == 0.0f) graphPassCount++;
      if (err > worstGraphErr) worstGraphErr = err;
    }

    if (it == iters - 1) {
      float p2pExpected = 42.0f + (float)prevPeer;
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_bwSend, 1024 * 1024, 42.0f + (float)rank);
      fillFloatKernel<<<64, 256, 0, workStream>>>(d_bwRecv, 1024 * 1024, -1.0f);
      for (int k = 0; k < nComms; k++) {
        CHECK_NCCL(ncclGroupStart());
        CHECK_NCCL(ncclSend(d_bwSend, 1024 * 1024, ncclFloat32, nextPeer, comms[k], workStream));
        CHECK_NCCL(ncclRecv(d_bwRecv, 1024 * 1024, ncclFloat32, prevPeer, comms[k], workStream));
        CHECK_NCCL(ncclGroupEnd());
      }
      float p2pErr = checkBufferExact(d_bwRecv, 1024 * 1024, p2pExpected, d_errScratch, workStream);
      totalGraphChecks++;
      if (p2pErr == 0.0f) graphPassCount++;
      if (p2pErr > worstGraphErr) worstGraphErr = p2pErr;
    }
  }

  const int bwIters = 12;
  for (int w = 0; w < 3; w++) {
    CHECK_NCCL(ncclAllReduce(d_bwSend, d_bwRecv, bwCount, ncclFloat32, ncclSum, comms[0], workStream));
  }
  CHECK_CUDA(cudaStreamSynchronize(workStream));
  tcpBarrier(ctrl);

  double tAr0 = nowUs();
  for (int i = 0; i < bwIters; i++) {
    CHECK_NCCL(ncclAllReduce(d_bwSend, d_bwRecv, bwCount, ncclFloat32, ncclSum, comms[0], workStream));
  }
  CHECK_CUDA(cudaStreamSynchronize(workStream));
  double arSec = (nowUs() - tAr0) / 1e6;
  double arAlgBwGBs = ((double)bwCount * sizeof(float) * bwIters) / arSec / 1e9;
  double arBusBwGBs = arAlgBwGBs * (2.0 * (nRanks - 1) / (double)nRanks);

  tcpBarrier(ctrl);
  double tP2p0 = nowUs();
  for (int i = 0; i < bwIters; i++) {
    CHECK_NCCL(ncclGroupStart());
    CHECK_NCCL(ncclSend(d_bwSend, bwCount, ncclFloat32, nextPeer, comms[0], workStream));
    CHECK_NCCL(ncclRecv(d_bwRecv, bwCount, ncclFloat32, prevPeer, comms[0], workStream));
    CHECK_NCCL(ncclGroupEnd());
  }
  CHECK_CUDA(cudaStreamSynchronize(workStream));
  double p2pSec = (nowUs() - tP2p0) / 1e6;
  double p2pBiBwGBs = (2.0 * (double)bwCount * sizeof(float) * bwIters) / p2pSec / 1e9;

  size_t reclaimedBytes = (hbmActive > hbmSleep) ? (hbmActive - hbmSleep) : 0;
  size_t residualBytes = (hbmSleep > hbmBeforeInit) ? (hbmSleep - hbmBeforeInit) : 0;
  double reclaimPct = activeNcclHbmBytes > 0 ? (100.0 * (double)reclaimedBytes / (double)activeNcclHbmBytes) : 0.0;

  double medSuspendMs = medianOf(suspendLatMs);
  double medResumeMs = medianOf(resumeLatMs);

  if (rank == 0) {
    printf("\n================================================================================\n");
    printf(" [VComm Multi-Node Report] Label=%s | Mode=%s | Ranks=%d | NCCL=%d | Comms=%d | Batch=%d\n",
           label, mode.c_str(), nRanks, ncclVer, nComms, batchActive ? 1 : 0);
    printf("--------------------------------------------------------------------------------\n");
    printf(" 1. Comm Init Latency                             : %8.2f ms\n", initMs);
    printf(" 2. Physical GPU HBM (cudaMemGetInfo delta)       :\n");
    printf("    - Active NCCL + RDMA HBM                      : %8.2f MB\n", activeNcclHbmBytes / 1048576.0);
    printf("    - Reclaimed HBM in Sleep                      : %8.2f MB (%6.2f%%)\n",
           reclaimedBytes / 1048576.0, reclaimPct);
    printf("    - Residual Leaked/Pinned HBM in Sleep         : %8.2f MB\n", residualBytes / 1048576.0);
    printf("    - Post-Resume Active HBM                      : %8.2f MB\n",
           ((hbmAfterResume > hbmBeforeInit) ? (hbmAfterResume - hbmBeforeInit) : 0) / 1048576.0);
    printf(" 3. Internal ncclCommMemStats                     :\n");
    printf("    - Tracked Total / Suspend / Persist           : %8.2f / %8.2f / %8.2f MB\n",
           statTotalSum / 1048576.0, statSuspendSum / 1048576.0, statPersistSum / 1048576.0);
    printf("    - Live Offload Payload / Host Arena Pool      : %8.2f KB / %8.2f KB\n",
           statPayloadSum / 1024.0, statArenaBytes / 1024.0);
    printf(" 4. Hot-Switch Latency (%d cycles)                :\n", iters);
    printf("    - Cold (Iter 0)   Suspend / Resume / Total    : %8.3f / %8.3f / %8.3f ms\n",
           coldSuspendMs, coldResumeMs, coldSuspendMs + coldResumeMs);
    printf("    - Steady (Median) Suspend / Resume / Total    : %8.3f / %8.3f / %8.3f ms\n",
           medSuspendMs, medResumeMs, medSuspendMs + medResumeMs);
    printf(" 5. Pre-Captured CUDA Graph (LL/LL128/SIMPLE+P2P) : %d/%d EXACT PASS (max_err=%.2e)\n",
           graphPassCount, totalGraphChecks, worstGraphErr);
    printf(" 6. Post-Resume 100GbE RoCE v2 GDRDMA Throughput  :\n");
    printf("    - 256 MB AllReduce BusBW                      : %8.2f GB/s\n", arBusBwGBs);
    printf("    - 256 MB Ring-Shift P2P BW                    : %8.2f GB/s\n", p2pBiBwGBs);
    printf("================================================================================\n");
    printf("CSV_SUMMARY,%s,%s,%d,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f,%.3f,%d,%d,%.2f,%.2f\n",
           label, mode.c_str(), nRanks, nComms, batchActive ? 1 : 0, initMs,
           activeNcclHbmBytes / 1048576.0, reclaimedBytes / 1048576.0, residualBytes / 1048576.0, reclaimPct,
           medSuspendMs, medResumeMs, medSuspendMs + medResumeMs,
           graphPassCount, totalGraphChecks, arBusBwGBs, p2pBiBwGBs);
    fflush(stdout);
  }

  tcpBarrier(ctrl);
  destroyAllGraphs(protoGraphs, protoGraphExecs, &multiCommGraph, &multiCommGraphExec);
  for (int k = 0; k < nComms; k++) {
    if (comms[k]) CHECK_NCCL(ncclCommDestroy(comms[k]));
  }
  for (int p = 0; p < 3; p++) {
    CHECK_CUDA(cudaFree(d_send[p]));
    CHECK_CUDA(cudaFree(d_recv[p]));
  }
  CHECK_CUDA(cudaFree(d_bwSend));
  CHECK_CUDA(cudaFree(d_bwRecv));
  CHECK_CUDA(cudaFree(d_errScratch));
  CHECK_CUDA(cudaStreamDestroy(workStream));
  closeTcpGroup(ctrl);
  return 0;
}
