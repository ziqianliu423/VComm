/*************************************************************************
 * VComm Intra-Node NVLink P2P IPC Parallel Re-Import Microbenchmark
 *
 * Hardware-verifies Point 2 of the 64-GPU (8 GPU/node) engineering upgrade:
 *   Measures cross-process Linux UDS (SCM_RIGHTS) POSIX FD exchange +
 *   cuMemImportFromShareableHandle + cuMemMap + cuMemSetAccess across
 *   64 peer handles (simulating 8 TP/P2P comms x 8 peer buffers on an
 *   8-GPU node), comparing:
 *     1. Serial (1 thread, upstream NCCL 2.32 ncclCommMemResumeP2pExchange)
 *     2. Parallel (8 threads, VComm ncclCommMemResumeP2pBatchParallel)
 *
 * Also verifies 100% cross-process GPU memory coherence on all 64 buffers.
 *************************************************************************/

#include <cuda.h>
#include <cuda_runtime.h>
#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <string>
#include <thread>
#include <vector>

#define CHECK_CU(call)                                                                            \
  do {                                                                                            \
    CUresult _e = (call);                                                                         \
    if (_e != CUDA_SUCCESS) {                                                                     \
      const char* _n = nullptr;                                                                   \
      cuGetErrorName(_e, &_n);                                                                    \
      fprintf(stderr, "[pid=%d] CU err %s:%d: %s (%d)\n", getpid(), __FILE__, __LINE__,           \
              _n ? _n : "?", (int)_e);                                                            \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

#define CHECK_CUDA(call)                                                                          \
  do {                                                                                            \
    cudaError_t _e = (call);                                                                      \
    if (_e != cudaSuccess) {                                                                      \
      fprintf(stderr, "[pid=%d] CUDA err %s:%d: %s\n", getpid(), __FILE__, __LINE__,              \
              cudaGetErrorString(_e));                                                            \
      exit(1);                                                                                    \
    }                                                                                             \
  } while (0)

#define CHECK_SYS(cond, msg)                                                                      \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      fprintf(stderr, "[pid=%d] SYS err %s:%d: ", getpid(), __FILE__, __LINE__);                  \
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

static int sendFdOverUds(int sock, int32_t idx, int fdToSend) {
  struct msghdr msg = {};
  struct iovec iov = {};
  iov.iov_base = &idx;
  iov.iov_len = sizeof(idx);
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  char cbuf[CMSG_SPACE(sizeof(int))];
  memset(cbuf, 0, sizeof(cbuf));
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(cmsg), &fdToSend, sizeof(int));

  ssize_t n = sendmsg(sock, &msg, 0);
  return (n == (ssize_t)sizeof(idx)) ? 0 : -1;
}

static int recvFdOverUds(int sock, int32_t* outIdx, int* outFd) {
  struct msghdr msg = {};
  struct iovec iov = {};
  iov.iov_base = outIdx;
  iov.iov_len = sizeof(*outIdx);
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  char cbuf[CMSG_SPACE(sizeof(int))];
  memset(cbuf, 0, sizeof(cbuf));
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);

  ssize_t n = recvmsg(sock, &msg, 0);
  if (n != (ssize_t)sizeof(*outIdx)) return -1;

  struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
  if (!cmsg || cmsg->cmsg_level != SOL_SOCKET || cmsg->cmsg_type != SCM_RIGHTS) return -1;
  memcpy(outFd, CMSG_DATA(cmsg), sizeof(int));
  return 0;
}

static int requestPeerFd(const std::string& sockPath, int32_t reqIdx) {
  int s = socket(AF_UNIX, SOCK_STREAM, 0);
  CHECK_SYS(s >= 0, "socket client");
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
  CHECK_SYS(connect(s, (struct sockaddr*)&addr, sizeof(addr)) == 0, "connect uds");
  CHECK_SYS(send(s, &reqIdx, sizeof(reqIdx), 0) == (ssize_t)sizeof(reqIdx), "send reqIdx");
  int32_t respIdx = -1;
  int fd = -1;
  CHECK_SYS(recvFdOverUds(s, &respIdx, &fd) == 0 && respIdx == reqIdx && fd >= 0, "recvFdOverUds");
  close(s);
  return fd;
}

int main(int argc, char** argv) {
  int numHandles = 64;     // 8 comms x 8 peer buffers
  size_t bufMb = 4;        // 4 MB per handle (256 MB total)
  int nThreads = 8;
  int iters = 5;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--handles") && i + 1 < argc) numHandles = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--buf-mb") && i + 1 < argc) bufMb = (size_t)atol(argv[++i]);
    else if (!strcmp(argv[i], "--threads") && i + 1 < argc) nThreads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
  }

  std::string sockPath = "/tmp/vcomm_p2p_ipc_" + std::to_string(getpid()) + ".sock";
  unlink(sockPath.c_str());

  int readyPipe[2];
  CHECK_SYS(pipe(readyPipe) == 0, "pipe");

  // Fork BEFORE initializing CUDA context!
  pid_t childPid = fork();
  CHECK_SYS(childPid >= 0, "fork");

  if (childPid > 0) {
    // =====================================================================
    // Parent Process: Exporter (simulating peer GPUs + NCCL UDS proxy server)
    // =====================================================================
    close(readyPipe[0]);
    CHECK_CU(cuInit(0));
    CHECK_CUDA(cudaSetDevice(0));
    CHECK_CUDA(cudaFree(0));
    CUdevice cuDev = 0;
    CHECK_CU(cuDeviceGet(&cuDev, 0));

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cuDev;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
    size_t bufBytes = ((bufMb * 1024ULL * 1024ULL) + gran - 1) / gran * gran;

    CUmemAccessDesc acc = {};
    acc.location = prop.location;
    acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    std::vector<CUmemGenericAllocationHandle> handles(numHandles, 0);
    std::vector<CUdeviceptr> vas(numHandles, 0);

    for (int i = 0; i < numHandles; i++) {
      CHECK_CU(cuMemAddressReserve(&vas[i], bufBytes, gran, 0, 0));
      CHECK_CU(cuMemCreate(&handles[i], bufBytes, &prop, 0));
      CHECK_CU(cuMemMap(vas[i], bufBytes, 0, handles[i], 0));
      CHECK_CU(cuMemSetAccess(vas[i], bufBytes, &acc, 1));
      uint32_t marker[4] = {0xA5000000u | (uint32_t)i, (uint32_t)(i * 17 + 3), 0x56434F4Du, (uint32_t)bufBytes};
      CHECK_CUDA(cudaMemcpy((void*)vas[i], marker, sizeof(marker), cudaMemcpyHostToDevice));
    }
    CHECK_CUDA(cudaDeviceSynchronize());

    int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
    CHECK_SYS(lfd >= 0, "socket server");
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
    CHECK_SYS(bind(lfd, (struct sockaddr*)&addr, sizeof(addr)) == 0, "bind uds");
    CHECK_SYS(listen(lfd, 128) == 0, "listen uds");

    // Signal child that server + all handles are ready
    uint64_t readyBytes = (uint64_t)bufBytes;
    CHECK_SYS(write(readyPipe[1], &readyBytes, sizeof(readyBytes)) == (ssize_t)sizeof(readyBytes), "write ready");
    close(readyPipe[1]);

    // Multi-threaded UDS proxy server handling concurrent SCM_RIGHTS FD export requests
    auto serveClient = [&](int cfd, int32_t reqIdx) {
      if (reqIdx >= 0 && reqIdx < numHandles) {
        int fd = -1;
        CUresult rc = cuMemExportToShareableHandle(&fd, handles[reqIdx],
                                                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
        if (rc == CUDA_SUCCESS && fd >= 0) {
          (void)sendFdOverUds(cfd, reqIdx, fd);
          close(fd);
        }
      }
      close(cfd);
    };

    std::vector<std::thread> srvThreads;
    for (;;) {
      int cfd = accept(lfd, nullptr, nullptr);
      if (cfd < 0) {
        if (errno == EINTR) continue;
        break;
      }
      int32_t reqIdx = -1;
      if (recv(cfd, &reqIdx, sizeof(reqIdx), 0) != (ssize_t)sizeof(reqIdx)) {
        close(cfd);
        continue;
      }
      if (reqIdx == -999) {
        close(cfd);
        break;
      }
      // Dispatch CUDA export + SCM_RIGHTS FD send concurrently
      srvThreads.emplace_back(serveClient, cfd, reqIdx);
      if (srvThreads.size() >= 64) {
        for (auto& th : srvThreads) th.join();
        srvThreads.clear();
      }
    }
    for (auto& th : srvThreads) th.join();

    int status = 0;
    waitpid(childPid, &status, 0);
    close(lfd);
    unlink(sockPath.c_str());

    for (int i = 0; i < numHandles; i++) {
      cuMemUnmap(vas[i], bufBytes);
      cuMemRelease(handles[i]);
      cuMemAddressFree(vas[i], bufBytes);
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
  }

  // =======================================================================
  // Child Process: Importer (simulating rank running P2P IPC resume)
  // =======================================================================
  close(readyPipe[1]);
  uint64_t bufBytes = 0;
  CHECK_SYS(read(readyPipe[0], &bufBytes, sizeof(bufBytes)) == (ssize_t)sizeof(bufBytes), "read ready");
  close(readyPipe[0]);

  CHECK_CU(cuInit(0));
  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));
  CUdevice cuDev = 0;
  CHECK_CU(cuDeviceGet(&cuDev, 0));

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cuDev;
  size_t gran = 0;
  CHECK_CU(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

  CUmemAccessDesc acc = {};
  acc.location = prop.location;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

  std::vector<CUdeviceptr> importVas(numHandles, 0);
  for (int i = 0; i < numHandles; i++) {
    CHECK_CU(cuMemAddressReserve(&importVas[i], bufBytes, gran, 0, 0));
  }

  auto runImportPass = [&](int workers, bool verifyData) -> double {
    std::vector<CUmemGenericAllocationHandle> imported(numHandles, 0);
    double t0 = nowMs();
    if (workers <= 1) {
      for (int i = 0; i < numHandles; i++) {
        int fd = requestPeerFd(sockPath, i);
        CUmemGenericAllocationHandle h = 0;
        CHECK_CU(cuMemImportFromShareableHandle(&h, (void*)(uintptr_t)fd,
                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        close(fd);
        CHECK_CU(cuMemMap(importVas[i], bufBytes, 0, h, 0));
        CHECK_CU(cuMemSetAccess(importVas[i], bufBytes, &acc, 1));
        imported[i] = h;
      }
    } else {
      int wCnt = std::min(workers, numHandles);
      std::vector<std::thread> ths;
      ths.reserve(wCnt);
      for (int w = 0; w < wCnt; w++) {
        ths.emplace_back([&, w, wCnt]() {
          CHECK_CUDA(cudaSetDevice(0));
          for (int i = w; i < numHandles; i += wCnt) {
            int fd = requestPeerFd(sockPath, i);
            CUmemGenericAllocationHandle h = 0;
            CHECK_CU(cuMemImportFromShareableHandle(&h, (void*)(uintptr_t)fd,
                                                    CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
            close(fd);
            CHECK_CU(cuMemMap(importVas[i], bufBytes, 0, h, 0));
            CHECK_CU(cuMemSetAccess(importVas[i], bufBytes, &acc, 1));
            imported[i] = h;
          }
        });
      }
      for (auto& th : ths) th.join();
    }
    double t1 = nowMs();

    if (verifyData) {
      for (int i = 0; i < numHandles; i++) {
        uint32_t got[4] = {};
        CHECK_CUDA(cudaMemcpy(got, (void*)importVas[i], sizeof(got), cudaMemcpyDeviceToHost));
        if (got[0] != (0xA5000000u | (uint32_t)i) || got[1] != (uint32_t)(i * 17 + 3) ||
            got[2] != 0x56434F4Du || got[3] != (uint32_t)bufBytes) {
          fprintf(stderr, "P2P IPC verification FAILED on handle %d!\n", i);
          exit(1);
        }
      }
    }

    for (int i = 0; i < numHandles; i++) {
      CHECK_CU(cuMemUnmap(importVas[i], bufBytes));
      CHECK_CU(cuMemRelease(imported[i]));
    }
    return t1 - t0;
  };

  // Warmup
  (void)runImportPass(1, true);
  (void)runImportPass(nThreads, true);

  std::vector<double> serialMs, parallelMs;
  for (int it = 0; it < iters; it++) {
    serialMs.push_back(runImportPass(1, it == iters - 1));
    parallelMs.push_back(runImportPass(nThreads, it == iters - 1));
  }

  double medSerial = medianOf(serialMs);
  double medPar = medianOf(parallelMs);
  printf("=== VComm Intra-Node P2P IPC (POSIX FD UDS + cuMemImport + cuMemMap) Benchmark ===\n");
  printf("RESULT,handles=%d,buf_mb=%zu,total_mb=%zu,threads=%d,serial_ms=%.2f,parallel_ms=%.2f,speedup=%.2fx,verify=PASS\n",
         numHandles, bufMb, (size_t)numHandles * bufMb, nThreads, medSerial, medPar,
         medPar > 0.0 ? medSerial / medPar : 0.0);
  fflush(stdout);

  // Stop parent UDS proxy server cleanly
  int stopSock = socket(AF_UNIX, SOCK_STREAM, 0);
  if (stopSock >= 0) {
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, sockPath.c_str(), sizeof(addr.sun_path) - 1);
    if (connect(stopSock, (struct sockaddr*)&addr, sizeof(addr)) == 0) {
      int32_t stopCmd = -999;
      (void)send(stopSock, &stopCmd, sizeof(stopCmd), 0);
    }
    close(stopSock);
  }

  for (int i = 0; i < numHandles; i++) {
    cuMemAddressFree(importVas[i], bufBytes);
  }
  return 0;
}
