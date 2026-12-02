/*************************************************************************
 * VComm Zero-Recompile Runtime Interceptor (libvcomm_pg_hook.so)
 *
 * Preload before libnccl.so.2.32.7 to transparently virtualize & offload:
 *   1. PyTorch ProcessGroupNCCL / Megatron / veRL / slime ncclComm_t groups
 *      (including DeepEP V2 / V2.5 `EPBuffer`, `BucketBuffer`, `ElasticBuffer`
 *      NCCL GIN/GDAKI + LSA + NVLS symmetric windows).
 *   2. Real DeepEP V1 (`deep_ep.Buffer` in slime / SGLang / Megatron-Core):
 *      - Scoped CUDA VMM + SCM_RIGHTS IPC virtualization for `num_nvl_bytes`
 *        (`buffer_ptrs[0..7]` + 160B trailer) and 32 MiB `workspace`.
 *      - Scoped ConnectX-7 VA-based Indirect MKey (`vcommSymmMrReg`) + VMM
 *        offload for NVSHMEM IBGDA symmetric GPU heaps (`num_rdma_bytes`),
 *        preserving NVSHMEM `pSync` prefix while zero-copy reclaiming 100%
 *        of RDMA scratch HBM with invariant VAs, invariant lkey/rkey, and
 *        0 CUDA Graph re-capture.
 *
 * Usage:
 *   LD_PRELOAD="/path/to/libvcomm_pg_hook.so:/path/to/libnccl.so.2.32.7" \
 *     python3 your_rl_trainer.py
 *************************************************************************/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "vcomm_pool.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#ifdef ibv_reg_mr
#undef ibv_reg_mr
#endif
#ifdef ibv_reg_mr_iova
#undef ibv_reg_mr_iova
#endif
extern "C" {
struct ibv_mr* ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access);
struct ibv_mr* ibv_reg_mr_iova(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova, int access);
}
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using FnDlsym = void* (*)(void*, const char*);

static FnDlsym getRealDlsym() {
  static FnDlsym fn = nullptr;
  if (!fn) {
    fn = reinterpret_cast<FnDlsym>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34"));
    if (!fn) fn = reinterpret_cast<FnDlsym>(dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5"));
    if (!fn) fn = reinterpret_cast<FnDlsym>(dlvsym(RTLD_DEFAULT, "dlsym", "GLIBC_2.34"));
    if (!fn) fn = reinterpret_cast<FnDlsym>(dlvsym(RTLD_DEFAULT, "dlsym", "GLIBC_2.2.5"));
  }
  return fn;
}

static inline size_t alignUpSz(size_t v, size_t a) {
  return (v + a - 1) & ~(a - 1);
}

static double nowUs() {
  auto t = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::micro>(t).count();
}

// =========================================================================
// Part 1: ProcessGroupNCCL Communicator Registry
// =========================================================================

struct CommRecord {
  ncclComm_t comm = nullptr;
  int cudaDev = -1;
  int nRanks = 0;
  int rank = -1;
  uint64_t seq = 0;
  bool suspended = false;
  bool excluded = false;
};

static std::mutex g_regMtx;
static std::unordered_map<ncclComm_t, CommRecord> g_comms;
static std::atomic<uint64_t> g_seqCounter{1};
static std::atomic<int> g_excludeNewCommsDepth{0};
static std::atomic<int> g_ncclInitActiveCount{0};
static ncclComm_t g_explicitWorldComm = nullptr;
static thread_local int g_hookDepth = 0;
static thread_local int g_epHookBypass = 0;
static thread_local std::vector<bool> g_tmsDisableStack;

static bool isNonNvshmemCaller(void* retAddr) {
  if (!retAddr) return false;
  Dl_info info = {};
  if (dladdr(retAddr, &info) == 0 || !info.dli_fname) return false;
  const char* fn = info.dli_fname;
  return strstr(fn, "libnccl") != nullptr ||
         strstr(fn, "libvcomm_pool") != nullptr ||
         strstr(fn, "libvcomm_pg_hook") != nullptr ||
         strstr(fn, "libvcomm_symm_ep") != nullptr ||
         strstr(fn, "libc10_cuda") != nullptr ||
         strstr(fn, "libtorch_cuda") != nullptr ||
         strstr(fn, "torch_memory_saver") != nullptr;
}

using FnTmsGetInteresting = bool (*)();
using FnTmsSetInteresting = void (*)(bool);

static void resolveTmsFns(FnTmsGetInteresting* outGet, FnTmsSetInteresting* outSet) {
  static std::atomic<int> s_probed{0};
  static FnTmsGetInteresting s_get = nullptr;
  static FnTmsSetInteresting s_set = nullptr;
  if (s_probed.load(std::memory_order_acquire) == 0) {
    FnDlsym rd = getRealDlsym();
    if (rd) {
      s_get = reinterpret_cast<FnTmsGetInteresting>(rd(RTLD_DEFAULT, "tms_get_interesting_region"));
      s_set = reinterpret_cast<FnTmsSetInteresting>(rd(RTLD_DEFAULT, "tms_set_interesting_region"));
    }
    if (s_get && s_set) {
      s_probed.store(1, std::memory_order_release);
    }
  }
  *outGet = s_get;
  *outSet = s_set;
}

struct TmsDisableGuard {
  bool restore = false;
  FnTmsSetInteresting fnSet = nullptr;
  TmsDisableGuard() {
    FnTmsGetInteresting fnGet = nullptr;
    resolveTmsFns(&fnGet, &fnSet);
    if (fnGet && fnSet && fnGet()) {
      fnSet(false);
      restore = true;
    }
  }
  ~TmsDisableGuard() {
    if (restore && fnSet) fnSet(true);
  }
};

struct HookGuard {
  TmsDisableGuard tms;
  HookGuard() {
    g_hookDepth++;
    g_epHookBypass++;
    g_ncclInitActiveCount.fetch_add(1, std::memory_order_relaxed);
  }
  ~HookGuard() {
    g_ncclInitActiveCount.fetch_sub(1, std::memory_order_relaxed);
    g_epHookBypass--;
    g_hookDepth--;
  }
};

template <typename Fn>
static Fn resolveNcclSym(const char* name) {
  FnDlsym rdlsym = getRealDlsym();
  if (!rdlsym) return nullptr;
  void* sym = rdlsym(RTLD_NEXT, name);
  if (!sym) {
    void* h = dlopen("libnccl.so.2", RTLD_NOLOAD | RTLD_NOW);
    if (!h) h = dlopen("libnccl.so", RTLD_NOLOAD | RTLD_NOW);
    if (h) {
      sym = rdlsym(h, name);
      dlclose(h);
    }
  }
  if (!sym) {
    sym = rdlsym(RTLD_DEFAULT, name);
  }
  return reinterpret_cast<Fn>(sym);
}

template <typename Fn>
static Fn resolveNextSym(const char* name, const char* fallbackSoname = nullptr, const void* selfSym = nullptr) {
  FnDlsym rdlsym = getRealDlsym();
  if (!rdlsym) return nullptr;
  void* sym = rdlsym(RTLD_NEXT, name);
  if (sym && sym == selfSym) sym = nullptr;
  if (!sym && fallbackSoname) {
    void* h = dlopen(fallbackSoname, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) h = dlopen(fallbackSoname, RTLD_LAZY);
    if (h) {
      sym = rdlsym(h, name);
      if (sym && sym == selfSym) sym = nullptr;
    }
  }
  if (!sym) {
    sym = rdlsym(RTLD_DEFAULT, name);
    if (sym && sym == selfSym) sym = nullptr;
  }
  return reinterpret_cast<Fn>(sym);
}

using FnCommInitRank = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int);
using FnCommInitRankConfig = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);
using FnCommInitRankScalable = ncclResult_t (*)(ncclComm_t*, int, int, int, ncclUniqueId*, ncclConfig_t*);
using FnCommInitAll = ncclResult_t (*)(ncclComm_t*, int, const int*);
using FnCommSplit = ncclResult_t (*)(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*);
using FnCommShrink = ncclResult_t (*)(ncclComm_t, int*, int, ncclComm_t*, ncclConfig_t*, int);
using FnCommGrow = ncclResult_t (*)(ncclComm_t, int, const ncclUniqueId*, int, ncclComm_t*, ncclConfig_t*);
using FnCommDestroy = ncclResult_t (*)(ncclComm_t);
using FnCommAbort = ncclResult_t (*)(ncclComm_t);
using FnCommCount = ncclResult_t (*)(const ncclComm_t, int*);
using FnCommUserRank = ncclResult_t (*)(const ncclComm_t, int*);
using FnCommCuDevice = ncclResult_t (*)(const ncclComm_t, int*);
using FnCommGetAsyncError = ncclResult_t (*)(ncclComm_t, ncclResult_t*);
using FnCommMemStats = ncclResult_t (*)(ncclComm_t, ncclCommMemStat_t, uint64_t*);
using FnCommSuspendBatchWithWorld = ncclResult_t (*)(ncclComm_t*, int, ncclComm_t, int);
using FnCommResumeBatchWithWorld = ncclResult_t (*)(ncclComm_t*, int, ncclComm_t);
using FnCommSuspendBatch = ncclResult_t (*)(ncclComm_t*, int, int);
using FnCommResumeBatch = ncclResult_t (*)(ncclComm_t*, int);
using FnCommSuspendSingle = ncclResult_t (*)(ncclComm_t, int);
using FnCommResumeSingle = ncclResult_t (*)(ncclComm_t);

static void waitCommReady(ncclComm_t comm) {
  auto fnAsyncErr = resolveNcclSym<FnCommGetAsyncError>("ncclCommGetAsyncError");
  if (!fnAsyncErr || !comm) return;
  ncclResult_t asyncErr = ncclInProgress;
  for (int i = 0; i < 600000; i++) {
    ncclResult_t r = fnAsyncErr(comm, &asyncErr);
    if (r != ncclSuccess || asyncErr != ncclInProgress) break;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static void recordCommLocked(ncclComm_t comm, int cudaDev, int nRanks, int rank) {
  if (!comm) return;
  auto it = g_comms.find(comm);
  if (it != g_comms.end()) {
    if (cudaDev >= 0) it->second.cudaDev = cudaDev;
    if (nRanks > 0) it->second.nRanks = nRanks;
    if (rank >= 0) it->second.rank = rank;
    return;
  }
  CommRecord rec;
  rec.comm = comm;
  rec.cudaDev = cudaDev;
  rec.nRanks = nRanks;
  rec.rank = rank;
  rec.seq = g_seqCounter.fetch_add(1, std::memory_order_relaxed);
  rec.suspended = false;
  rec.excluded = (g_excludeNewCommsDepth.load(std::memory_order_relaxed) > 0);
  g_comms[comm] = rec;
}

static void registerComm(ncclComm_t comm, int knownDev, int knownNRanks, int knownRank) {
  if (!comm) return;
  int dev = knownDev;
  if (dev < 0) cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lk(g_regMtx);
  recordCommLocked(comm, dev, knownNRanks, knownRank);
}

static void refreshCommMetadata(CommRecord& rec) {
  if (!rec.comm) return;
  waitCommReady(rec.comm);
  auto fnCount = resolveNcclSym<FnCommCount>("ncclCommCount");
  auto fnRank = resolveNcclSym<FnCommUserRank>("ncclCommUserRank");
  auto fnDev = resolveNcclSym<FnCommCuDevice>("ncclCommCuDevice");
  if (fnCount && rec.nRanks <= 0) {
    int c = 0;
    if (fnCount(rec.comm, &c) == ncclSuccess) rec.nRanks = c;
  }
  if (fnRank && rec.rank < 0) {
    int r = -1;
    if (fnRank(rec.comm, &r) == ncclSuccess) rec.rank = r;
  }
  if (fnDev && rec.cudaDev < 0) {
    int d = -1;
    if (fnDev(rec.comm, &d) == ncclSuccess) rec.cudaDev = d;
  }
}

static void unregisterComm(ncclComm_t comm) {
  if (!comm) return;
  std::lock_guard<std::mutex> lk(g_regMtx);
  g_comms.erase(comm);
  if (g_explicitWorldComm == comm) g_explicitWorldComm = nullptr;
}

static ncclComm_t selectWorldCommLocked(int deviceId, const std::vector<ncclComm_t>& batch) {
  if (g_explicitWorldComm != nullptr) {
    auto it = g_comms.find(g_explicitWorldComm);
    if (it != g_comms.end() && (deviceId < 0 || it->second.cudaDev == deviceId)) {
      return g_explicitWorldComm;
    }
  }
  ncclComm_t best = nullptr;
  int bestNRanks = 0;
  uint64_t bestSeq = UINT64_MAX;
  for (const auto& kv : g_comms) {
    const CommRecord& rec = kv.second;
    if (rec.excluded) continue;
    if (deviceId >= 0 && rec.cudaDev != deviceId) continue;
    if (rec.nRanks > bestNRanks || (rec.nRanks == bestNRanks && rec.seq < bestSeq)) {
      bestNRanks = rec.nRanks;
      bestSeq = rec.seq;
      best = rec.comm;
    }
  }
  for (ncclComm_t c : batch) {
    auto it = g_comms.find(c);
    if (it != g_comms.end() && it->second.nRanks > bestNRanks) {
      return nullptr;
    }
  }
  return (bestNRanks > 1) ? best : nullptr;
}

// =========================================================================
// Part 2: DeepEP V1 (NVSHMEM IBGDA + NVLink VMM/IPC) Virtualization Engine
// =========================================================================

static constexpr uint64_t VCOMM_EP_IPC_MAGIC = 0x56434F4D49504331ULL; // "VCOMIPC1"
static constexpr uint64_t VCOMM_EP_TAG_MAGIC = 0x56434F4D54414731ULL; // "VCOMTAG1"

struct VCommEpPeerTag {
  uint64_t magic;
  int32_t owner_pid;
  int32_t reserved;
  uint64_t alloc_uid;
};
static_assert(sizeof(VCommEpPeerTag) == 24, "VCommEpPeerTag size check");

struct VCommEpIpcWire {
  uint64_t magic;
  uint64_t alloc_uid;
  uint64_t aligned_size;
  int32_t owner_pid;
  int32_t buffer_id;
  uint8_t pad[32];
};
static_assert(sizeof(VCommEpIpcWire) == 64, "VCommEpIpcWire must fit inside 64B cudaIpcMemHandle_t");

struct EpExportSlot {
  uint64_t alloc_uid = 0;
  uint64_t init_inode = 0;
  int share_fd = -1; // Closed during pause so kernel releases CUmemGenericAllocationHandle!
  CUdeviceptr local_va = 0;
  size_t aligned_size = 0;
  int buffer_id = 0;
};

struct EpLocalVmmAlloc {
  int buffer_id = 0;
  int cuda_dev = 0;
  CUdeviceptr va = 0;
  size_t requested_size = 0;
  size_t aligned_size = 0;
  CUmemGenericAllocationHandle handle = 0;
  uint64_t export_uid = 0;
  size_t stateful_tail_bytes = 0; // 160B trailer for buffer_ptrs_gpu + barrier_signal_ptrs_gpu
  void* host_tail_backup = nullptr;
  bool unmapped = false;
};

struct CpuDmabufVma {
  uintptr_t cpu_va = 0;
  size_t length = 0;
  off_t pgoff = 0;
};

struct EpNvshmemChunk {
  int buffer_id = 0;
  int cuda_dev = 0;
  CUdeviceptr va_base = 0;
  size_t size = 0;
  uint64_t export_uid = 0; // Non-zero if NVSHMEM exported POSIX_FD for intra-node P2P
  std::vector<uint64_t> dmabuf_inodes;
  std::vector<CpuDmabufVma> cpu_dmabuf_vmas;
  bool cpu_vmas_discovered = false;
  bool initial_fds_neutralized = false;
  bool owner_held_handle_ref = true;
  bool unmapped = false;
  // Stateful prefix [va_base, prefix_bytes) & suffix [suffix_off, suffix_off + suffix_bytes)
  void* host_prefix_buf = nullptr;
  size_t prefix_bytes = 0;
  void* host_suffix_buf = nullptr;
  size_t suffix_offset = 0;
  size_t suffix_bytes = 0;
  // Temporary 24-byte init-time NVLink peer-owner tag backup (restored before first kernel)
  size_t tag_offset = 0;
  uint8_t saved_tag_bytes[24] = {};
  bool tag_active = false;

  void addDmabufInode(uint64_t ino) {
    if (ino == 0) return;
    if (std::find(dmabuf_inodes.begin(), dmabuf_inodes.end(), ino) == dmabuf_inodes.end()) {
      dmabuf_inodes.push_back(ino);
    }
  }
};

struct EpPeerImport {
  int buffer_id = 0;
  int cuda_dev = 0;
  CUdeviceptr peer_va = 0;
  size_t aligned_size = 0;
  size_t map_offset = 0;
  int owner_pid = 0;
  uint64_t alloc_uid = 0;
  uint64_t init_inode = 0;
  bool from_cuda_ipc = false;
  bool unmapped = false;
  bool peer_handle_released = false;
};

struct EpBufferMeta {
  int buffer_id = 0;
  int cuda_dev = 0;
  uintptr_t rdma_scratch_ptr = 0;
  size_t rdma_scratch_bytes = 0;
  bool paused = false;
  double last_pause_us = 0.0;
  double last_resume_us = 0.0;
};

static std::mutex g_epMtx;
static std::atomic<uint64_t> g_epUidGen{1};
static std::unordered_map<int, EpBufferMeta> g_epBuffers;
static std::unordered_map<uint64_t, EpExportSlot> g_epExports; // alloc_uid -> slot
static std::unordered_map<uint64_t, uint64_t> g_handleToExportUid;
static std::unordered_map<uint64_t, CUdeviceptr> g_localHandleToVa;
static std::unordered_map<uint64_t, size_t> g_localHandleToSize;
static std::unordered_map<uint64_t, uint64_t> g_importedHandleToInode;
static std::vector<std::unique_ptr<EpLocalVmmAlloc>> g_epLocalAllocs;
static std::vector<std::unique_ptr<EpNvshmemChunk>> g_epNvshmemChunks;
static std::vector<EpPeerImport> g_epPeerImports;

static std::atomic<int> g_epInitBufId{0};
static std::atomic<int> g_epSuspendCaptureDepth{0};
static thread_local int g_epRemainingCudaMallocs = 0;
static thread_local bool g_epInitTmsSaved = false;

static inline int activeEpInitBufId(void* callerAddr) {
  int cur = g_epInitBufId.load(std::memory_order_relaxed);
  if (cur <= 0) return 0;
  if (g_epHookBypass != 0 || g_hookDepth != 0) return 0;
  if (g_ncclInitActiveCount.load(std::memory_order_relaxed) > 0) return 0;
  if (g_epSuspendCaptureDepth.load(std::memory_order_relaxed) > 0) return 0;
  if (isNonNvshmemCaller(callerAddr)) return 0;
  return cur;
}

struct EpBypassGuard {
  TmsDisableGuard tms;
  EpBypassGuard() { g_epHookBypass++; }
  ~EpBypassGuard() { g_epHookBypass--; }
};

// Lightweight Unix Domain Socket SCM_RIGHTS FD Server (`/tmp/vcomm_ep_fd_<pid>.sock`)
static std::mutex g_fdSrvMtx;
static bool g_fdSrvStarted = false;
static int g_fdSrvListenSock = -1;
static char g_fdSrvPath[108] = {};

static void makeFdSockPath(int pid, char* out, size_t cap) {
  snprintf(out, cap, "/tmp/vcomm_ep_fd_%d.sock", pid);
}

static int sendFdOverUds(int sock, int fdToSend, int32_t status) {
  struct msghdr msg = {};
  struct iovec iov = {};
  iov.iov_base = &status;
  iov.iov_len = sizeof(status);
  msg.msg_iov = &iov;
  msg.msg_iovlen = 1;

  char cmsgbuf[CMSG_SPACE(sizeof(int))];
  memset(cmsgbuf, 0, sizeof(cmsgbuf));
  if (fdToSend >= 0 && status == 0) {
    msg.msg_control = cmsgbuf;
    msg.msg_controllen = sizeof(cmsgbuf);
    struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cmsg), &fdToSend, sizeof(int));
  }
  return (sendmsg(sock, &msg, MSG_NOSIGNAL) >= 0) ? 0 : -1;
}

static int requestFdFromPeerUds(int ownerPid, uint64_t allocUid) {
  char path[108] = {};
  makeFdSockPath(ownerPid, path, sizeof(path));
  for (int retry = 0; retry < 5000; retry++) {
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;
    struct sockaddr_un addr = {};
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
    if (connect(s, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) == 0) {
      if (send(s, &allocUid, sizeof(allocUid), MSG_NOSIGNAL) != (ssize_t)sizeof(allocUid)) {
        close(s);
        return -1;
      }
      int32_t status = -1;
      struct iovec iov = {&status, sizeof(status)};
      char cmsgbuf[CMSG_SPACE(sizeof(int))];
      memset(cmsgbuf, 0, sizeof(cmsgbuf));
      struct msghdr msg = {};
      msg.msg_iov = &iov;
      msg.msg_iovlen = 1;
      msg.msg_control = cmsgbuf;
      msg.msg_controllen = sizeof(cmsgbuf);
      ssize_t n = recvmsg(s, &msg, 0);
      close(s);
      if (n <= 0 || status != 0) return -1;
      struct cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
      if (cmsg && cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
        int recvFd = -1;
        memcpy(&recvFd, CMSG_DATA(cmsg), sizeof(int));
        return recvFd;
      }
      return -1;
    }
    close(s);
    std::this_thread::sleep_for(std::chrono::microseconds(200));
  }
  return -1;
}

static void ensureFdServerStarted() {
  std::lock_guard<std::mutex> lk(g_fdSrvMtx);
  if (g_fdSrvStarted) return;
  makeFdSockPath((int)getpid(), g_fdSrvPath, sizeof(g_fdSrvPath));
  unlink(g_fdSrvPath);
  int lfd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (lfd < 0) return;
  struct sockaddr_un addr = {};
  addr.sun_family = AF_UNIX;
  snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", g_fdSrvPath);
  if (bind(lfd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0 || listen(lfd, 256) != 0) {
    close(lfd);
    return;
  }
  g_fdSrvListenSock = lfd;
  g_fdSrvStarted = true;
  std::thread([lfd]() {
    while (true) {
      int cfd = accept(lfd, nullptr, nullptr);
      if (cfd < 0) break;
      uint64_t reqUid = 0;
      if (recv(cfd, &reqUid, sizeof(reqUid), 0) == (ssize_t)sizeof(reqUid)) {
        int fdDup = -1;
        {
          std::lock_guard<std::mutex> elk(g_epMtx);
          auto it = g_epExports.find(reqUid);
          if (it != g_epExports.end() && it->second.share_fd >= 0) {
            fdDup = dup(it->second.share_fd);
          }
        }
        sendFdOverUds(cfd, fdDup, (fdDup >= 0) ? 0 : -1);
        if (fdDup >= 0) close(fdDup);
      }
      close(cfd);
    }
  }).detach();
}

static CUresult createGdrVmmHandle(int cudaDev, size_t bytes, CUmemGenericAllocationHandle* outH, size_t* outGran) {
  CUdevice cuDev = 0;
  CUresult cr = cuDeviceGet(&cuDev, cudaDev);
  if (cr != CUDA_SUCCESS) return cr;

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cuDev;
  prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
  int gdr = 0;
  if (cuDeviceGetAttribute(&gdr, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cuDev) == CUDA_SUCCESS &&
      gdr) {
    prop.allocFlags.gpuDirectRDMACapable = 1;
  }
  size_t gran = 2ULL << 20;
  (void)cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED);
  if (outGran) *outGran = gran;
  if (!outH) return CUDA_SUCCESS;
  size_t aligned = alignUpSz(bytes, gran);
  return cuMemCreate(outH, aligned, &prop, 0);
}

static inline bool vcommEnvOptEnabled(const char* name, bool defaultVal = true) {
  const char* v = getenv(name);
  if (!v || !*v) return defaultVal;
  return atoi(v) != 0;
}

static void setLocalAndPeerAccess(CUdeviceptr va, size_t bytes, int ownerDev) {
  int nDevs = 1;
  if (cudaGetDeviceCount(&nDevs) != cudaSuccess || nDevs <= 0) nDevs = 1;
  if (nDevs > 64) nDevs = 64;
  const bool batchAccess = vcommEnvOptEnabled("VCOMM_POOL_OPT_UMBRELLA", true);
  CUmemAccessDesc descs[64];
  size_t cnt = 0;
  for (int d = 0; d < nDevs; d++) {
    int can = 0;
    if (d == ownerDev || (cudaDeviceCanAccessPeer(&can, d, ownerDev) == cudaSuccess && can)) {
      descs[cnt] = {};
      descs[cnt].location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      descs[cnt].location.id = d;
      descs[cnt].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
      if (!batchAccess) {
        (void)cuMemSetAccess(va, bytes, &descs[cnt], 1);
      }
      cnt++;
    }
  }
  if (batchAccess && cnt > 0) {
    (void)cuMemSetAccess(va, bytes, descs, cnt);
  }
}

static cudaStream_t getEpAsyncStream(int cudaDev) {
  static std::mutex s_mtx;
  static cudaStream_t s_streams[64] = {};
  int idx = (cudaDev >= 0 && cudaDev < 64) ? cudaDev : 0;
  std::lock_guard<std::mutex> lk(s_mtx);
  if (!s_streams[idx]) {
    cudaSetDevice(cudaDev);
    if (cudaStreamCreateWithFlags(&s_streams[idx], cudaStreamNonBlocking) != cudaSuccess) {
      s_streams[idx] = nullptr;
    }
  }
  return s_streams[idx];
}

// =========================================================================
// Interposed Verbs & CUDA Driver Callbacks (Returned via Scoped dlsym)
// =========================================================================

using FnMlx5dvRegDmabufMr = struct ibv_mr* (*)(struct ibv_pd*, uint64_t, size_t, uint64_t, int, int, int);
using FnIbvRegDmabufMr = struct ibv_mr* (*)(struct ibv_pd*, uint64_t, size_t, uint64_t, int, int);
using FnIbvRegMrIova2 = struct ibv_mr* (*)(struct ibv_pd*, void*, size_t, uint64_t, unsigned int);
using FnIbvRegMrIova = struct ibv_mr* (*)(struct ibv_pd*, void*, size_t, uint64_t, int);
using FnIbvRegMr = struct ibv_mr* (*)(struct ibv_pd*, void*, size_t, int);
using FnIbvDeregMr = int (*)(struct ibv_mr*);
using FnCuMemExport = CUresult (*)(void*, CUmemGenericAllocationHandle, CUmemAllocationHandleType, unsigned long long);
using FnCuMemImport = CUresult (*)(CUmemGenericAllocationHandle*, void*, CUmemAllocationHandleType);
using FnCuMemMap = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
using FnCuMemGetRangeHandle = CUresult (*)(void*, CUdeviceptr, size_t, CUmemRangeHandleType, unsigned long long);
using FnCuGetProcAddrV2 = CUresult (*)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
using FnCuGetProcAddrV1 = CUresult (*)(const char*, void**, int, cuuint64_t);

static size_t getMinNvshmemHeapBytes() {
  const char* s = getenv("VCOMM_NVSHMEM_MIN_HEAP_MB");
  int mb = (s && *s) ? atoi(s) : 64;
  if (mb < 4) mb = 4;
  return (size_t)mb << 20;
}

static bool isDmabufFd(int fd) {
  if (fd < 0) return false;
  struct stat st = {};
  if (fstat(fd, &st) != 0) return false;
  // NEVER match character devices (/dev/nvidiactl, /dev/nvidia*, /dev/infiniband/uverbs*), sockets, pipes, or regular files!
  if (S_ISCHR(st.st_mode) || S_ISSOCK(st.st_mode) || S_ISFIFO(st.st_mode) || S_ISREG(st.st_mode) || S_ISDIR(st.st_mode)) {
    return false;
  }
  char procPath[64] = {};
  char linkBuf[128] = {};
  snprintf(procPath, sizeof(procPath), "/proc/self/fd/%d", fd);
  ssize_t n = readlink(procPath, linkBuf, sizeof(linkBuf) - 1);
  if (n <= 0) return false;
  linkBuf[n] = '\0';
  return strstr(linkBuf, "dmabuf") != nullptr;
}

static void neutralizeStaleKernelVmmFds(int refShareFd, const std::vector<uint64_t>& dmabufInos, int skipListenFd) {
  if (refShareFd < 0 && dmabufInos.empty()) return;
  int devNull = open("/dev/null", O_RDWR | O_CLOEXEC);
  if (devNull < 0) return;
  DIR* dir = opendir("/proc/self/fd");
  if (!dir) {
    close(devNull);
    return;
  }
  int dfd = dirfd(dir);
  pid_t pid = getpid();
  struct dirent* de = nullptr;
  while ((de = readdir(dir)) != nullptr) {
    if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
    int fd = atoi(de->d_name);
    if (fd <= 2 || fd == devNull || fd == dfd || fd == skipListenFd || fd == refShareFd) continue;

    bool shouldNeutralize = false;
#ifdef SYS_kcmp
    // Exact kernel struct file identity check (KCMP_FILE == 0):
    // Matches ONLY dup()'d siblings of refShareFd (never libcuda.so's own /dev/nvidiactl control fd!).
    if (refShareFd >= 0 && syscall(SYS_kcmp, (long)pid, (long)pid, 0L /*KCMP_FILE*/, (long)fd, (long)refShareFd) == 0) {
      shouldNeutralize = true;
    }
#endif
    // Strict dmabuf-only inode match across ALL dmabuf FDs created over this NVSHMEM VMM heap chunk!
    if (!shouldNeutralize && !dmabufInos.empty() && isDmabufFd(fd)) {
      struct stat st = {};
      if (fstat(fd, &st) == 0 &&
          std::find(dmabufInos.begin(), dmabufInos.end(), (uint64_t)st.st_ino) != dmabufInos.end()) {
        shouldNeutralize = true;
      }
    }
    if (shouldNeutralize) {
      (void)dup2(devNull, fd);
    }
  }
  closedir(dir);
  close(devNull);
}

// NVSHMEM `ibrc` (`nvshmemt_gpu_cpu_map`) `mmap(..., MAP_SHARED, dmabuf_fd, 0)`s the symmetric GPU
// heap into host CPU virtual memory (`rw-s ... /dmabuf:` in `/proc/self/maps`). The kernel VMA holds
// `vma->vm_file` (`struct dma_buf*`) even after all `/proc/self/fd` entries are closed. Parking the
// CPU VMA via `MAP_FIXED | MAP_ANONYMOUS` releases the kernel `dma_buf` reference on pause while
// reserving `cpu_va`, and `MAP_FIXED | MAP_SHARED` rebinds `cpu_va` to the new GPU pages on resume.
static void discoverCpuDmabufVmas(EpNvshmemChunk& ch) {
  if (ch.cpu_vmas_discovered || ch.dmabuf_inodes.empty()) return;
  ch.cpu_vmas_discovered = true;
  FILE* fp = fopen("/proc/self/maps", "r");
  if (!fp) return;
  char line[1024];
  while (fgets(line, sizeof(line), fp) != nullptr) {
    if (strstr(line, "/dmabuf:") == nullptr) continue;
    unsigned long lo = 0, hi = 0, pgoff = 0, ino = 0;
    char perms[32] = {};
    if (sscanf(line, "%lx-%lx %31s %lx %*x:%*x %lu", &lo, &hi, perms, &pgoff, &ino) == 5 &&
        hi > lo && ino != 0) {
      if (std::find(ch.dmabuf_inodes.begin(), ch.dmabuf_inodes.end(), (uint64_t)ino) != ch.dmabuf_inodes.end()) {
        CpuDmabufVma vma = {};
        vma.cpu_va = (uintptr_t)lo;
        vma.length = (size_t)(hi - lo);
        vma.pgoff = (off_t)pgoff;
        ch.cpu_dmabuf_vmas.push_back(vma);
      }
    }
  }
  fclose(fp);
}

static void parkCpuDmabufVmas(const EpNvshmemChunk& ch) {
  for (const auto& vma : ch.cpu_dmabuf_vmas) {
    if (vma.cpu_va != 0 && vma.length > 0) {
      (void)mmap(reinterpret_cast<void*>(vma.cpu_va), vma.length, PROT_NONE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    }
  }
}

static void rebindCpuDmabufVmas(const EpNvshmemChunk& ch) {
  if (ch.cpu_dmabuf_vmas.empty()) return;
  int newDmaFd = -1;
  if (cuMemGetHandleForAddressRange(&newDmaFd, ch.va_base, ch.size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0) !=
          CUDA_SUCCESS ||
      newDmaFd < 0) {
    return;
  }
  for (const auto& vma : ch.cpu_dmabuf_vmas) {
    if (vma.cpu_va != 0 && vma.length > 0) {
      (void)mmap(reinterpret_cast<void*>(vma.cpu_va), vma.length, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED, newDmaFd, vma.pgoff);
    }
  }
  close(newDmaFd);
}

static void recordNvshmemHeapChunkIfNeeded(int bufId, CUdeviceptr vmmBase, size_t vmmSize, uint64_t dmabufInode = 0) {
  int dev = 0;
  cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lk(g_epMtx);
  for (auto& ch : g_epNvshmemChunks) {
    if (ch->va_base == vmmBase) {
      ch->addDmabufInode(dmabufInode);
      return;
    }
  }
  auto ch = std::make_unique<EpNvshmemChunk>();
  ch->buffer_id = bufId;
  ch->cuda_dev = dev;
  ch->va_base = vmmBase;
  ch->size = vmmSize;
  ch->addDmabufInode(dmabufInode);
  // Link if this chunk was already exported via cuMemExportToShareableHandle
  for (auto& kv : g_epExports) {
    if (kv.second.local_va == vmmBase) {
      ch->export_uid = kv.first;
      break;
    }
  }
  g_epNvshmemChunks.push_back(std::move(ch));
}

static std::atomic<FnMlx5dvRegDmabufMr> g_realMlx5dvRegDmabufMr{nullptr};
static std::atomic<FnIbvRegDmabufMr> g_realIbvRegDmabufMr{nullptr};
static std::atomic<FnIbvRegMrIova2> g_realIbvRegMrIova2{nullptr};
static std::atomic<FnIbvRegMrIova> g_realIbvRegMrIova{nullptr};
static std::atomic<FnIbvRegMr> g_realIbvRegMr{nullptr};
static std::atomic<FnIbvDeregMr> g_realIbvDeregMr{nullptr};
static std::atomic<FnCuMemExport> g_realCuMemExport{nullptr};
static std::atomic<FnCuMemImport> g_realCuMemImport{nullptr};
static std::atomic<FnCuMemMap> g_realCuMemMap{nullptr};
static std::atomic<FnCuMemGetRangeHandle> g_realCuMemGetRangeHandle{nullptr};
static std::atomic<FnCuGetProcAddrV2> g_realCuGetProcAddrV2{nullptr};
static std::atomic<FnCuGetProcAddrV1> g_realCuGetProcAddrV1{nullptr};

static struct ibv_mr* vcomm_hook_mlx5dv_reg_dmabuf_mr(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova,
                                                      int fd, int access, int mlx5_access) {
  FnMlx5dvRegDmabufMr realFn = g_realMlx5dvRegDmabufMr.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnMlx5dvRegDmabufMr>("mlx5dv_reg_dmabuf_mr", "libmlx5.so.1");
    if (realFn) g_realMlx5dvRegDmabufMr.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && pd != nullptr && iova != 0) {
    EpBypassGuard guard;
    CUdeviceptr vmmBase = 0;
    size_t vmmSize = 0;
    if (cuMemGetAddressRange(&vmmBase, &vmmSize, (CUdeviceptr)iova) == CUDA_SUCCESS &&
        vmmSize >= getMinNvshmemHeapBytes()) {
      struct ibv_mr* vmr = nullptr;
      if (vcommSymmMrReg(pd, (void*)(uintptr_t)iova, length, iova, access, &vmr) == VCOMM_SUCCESS) {
        struct stat st = {};
        uint64_t dIno = (isDmabufFd(fd) && fstat(fd, &st) == 0) ? (uint64_t)st.st_ino : 0;
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize, dIno);
        return vmr;
      }
    }
  }
  return realFn ? realFn(pd, offset, length, iova, fd, access, mlx5_access) : nullptr;
}

static struct ibv_mr* vcomm_hook_ibv_reg_dmabuf_mr(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova,
                                                   int fd, int access) {
  FnIbvRegDmabufMr realFn = g_realIbvRegDmabufMr.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnIbvRegDmabufMr>(
        "ibv_reg_dmabuf_mr", "libibverbs.so.1", reinterpret_cast<const void*>(&ibv_reg_dmabuf_mr));
    if (realFn) g_realIbvRegDmabufMr.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && pd != nullptr && iova != 0) {
    EpBypassGuard guard;
    CUdeviceptr vmmBase = 0;
    size_t vmmSize = 0;
    if (cuMemGetAddressRange(&vmmBase, &vmmSize, (CUdeviceptr)iova) == CUDA_SUCCESS &&
        vmmSize >= getMinNvshmemHeapBytes()) {
      struct ibv_mr* vmr = nullptr;
      if (vcommSymmMrReg(pd, (void*)(uintptr_t)iova, length, iova, access, &vmr) == VCOMM_SUCCESS) {
        struct stat st = {};
        uint64_t dIno = (isDmabufFd(fd) && fstat(fd, &st) == 0) ? (uint64_t)st.st_ino : 0;
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize, dIno);
        return vmr;
      }
    }
  }
  return realFn ? realFn(pd, offset, length, iova, fd, access) : nullptr;
}

static struct ibv_mr* vcomm_hook_ibv_reg_mr_iova2(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova,
                                                  unsigned int access) {
  FnIbvRegMrIova2 realFn = g_realIbvRegMrIova2.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnIbvRegMrIova2>(
        "ibv_reg_mr_iova2", "libibverbs.so.1", reinterpret_cast<const void*>(&ibv_reg_mr_iova2));
    if (realFn) g_realIbvRegMrIova2.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && pd != nullptr && addr != nullptr) {
    EpBypassGuard guard;
    CUdeviceptr vmmBase = 0;
    size_t vmmSize = 0;
    if (cuMemGetAddressRange(&vmmBase, &vmmSize, (CUdeviceptr)addr) == CUDA_SUCCESS &&
        vmmSize >= getMinNvshmemHeapBytes()) {
      struct ibv_mr* vmr = nullptr;
      if (vcommSymmMrReg(pd, addr, length, iova, (int)access, &vmr) == VCOMM_SUCCESS) {
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize);
        return vmr;
      }
    }
  }
  return realFn ? realFn(pd, addr, length, iova, access) : nullptr;
}

static struct ibv_mr* vcomm_hook_ibv_reg_mr_iova(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova,
                                                 int access) {
  FnIbvRegMrIova realFn = g_realIbvRegMrIova.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnIbvRegMrIova>(
        "ibv_reg_mr_iova", "libibverbs.so.1", reinterpret_cast<const void*>(&ibv_reg_mr_iova));
    if (realFn) g_realIbvRegMrIova.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && pd != nullptr && addr != nullptr) {
    EpBypassGuard guard;
    CUdeviceptr vmmBase = 0;
    size_t vmmSize = 0;
    if (cuMemGetAddressRange(&vmmBase, &vmmSize, (CUdeviceptr)addr) == CUDA_SUCCESS &&
        vmmSize >= getMinNvshmemHeapBytes()) {
      struct ibv_mr* vmr = nullptr;
      if (vcommSymmMrReg(pd, addr, length, iova, access, &vmr) == VCOMM_SUCCESS) {
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize);
        return vmr;
      }
    }
  }
  return realFn ? realFn(pd, addr, length, iova, access) : nullptr;
}

static struct ibv_mr* vcomm_hook_ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access) {
  FnIbvRegMr realFn = g_realIbvRegMr.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnIbvRegMr>(
        "ibv_reg_mr", "libibverbs.so.1", reinterpret_cast<const void*>(&ibv_reg_mr));
    if (realFn) g_realIbvRegMr.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && pd != nullptr && addr != nullptr) {
    EpBypassGuard guard;
    CUdeviceptr vmmBase = 0;
    size_t vmmSize = 0;
    if (cuMemGetAddressRange(&vmmBase, &vmmSize, (CUdeviceptr)addr) == CUDA_SUCCESS &&
        vmmSize >= getMinNvshmemHeapBytes()) {
      struct ibv_mr* vmr = nullptr;
      if (vcommSymmMrReg(pd, addr, length, (uint64_t)(uintptr_t)addr, access, &vmr) == VCOMM_SUCCESS) {
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize);
        return vmr;
      }
    }
  }
  return realFn ? realFn(pd, addr, length, access) : nullptr;
}

static int vcomm_hook_ibv_dereg_mr(struct ibv_mr* mr) {
  FnIbvDeregMr realFn = g_realIbvDeregMr.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnIbvDeregMr>(
        "ibv_dereg_mr", "libibverbs.so.1", reinterpret_cast<const void*>(&ibv_dereg_mr));
    if (realFn) g_realIbvDeregMr.store(realFn, std::memory_order_relaxed);
  }
  if (g_epHookBypass == 0 && mr != nullptr && !isNonNvshmemCaller(__builtin_return_address(0))) {
    EpBypassGuard guard;
    if (vcommSymmMrDereg(mr) == VCOMM_SUCCESS) return 0;
  }
  return realFn ? realFn(mr) : -1;
}

static CUresult vcomm_hook_cuMemGetHandleForAddressRange(void* handleOut, CUdeviceptr dptr, size_t size,
                                                         CUmemRangeHandleType handleType, unsigned long long flags) {
  FnCuMemGetRangeHandle realFn = g_realCuMemGetRangeHandle.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuMemGetRangeHandle>("cuMemGetHandleForAddressRange", "libcuda.so.1");
    if (realFn) g_realCuMemGetRangeHandle.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) return CUDA_ERROR_NOT_INITIALIZED;
  CUresult rc = realFn(handleOut, dptr, size, handleType, flags);
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (rc == CUDA_SUCCESS && curBufId > 0 && handleOut != nullptr &&
      handleType == CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD && dptr != 0) {
    EpBypassGuard guard;
    int fd = *reinterpret_cast<int*>(handleOut);
    struct stat st = {};
    if (fd >= 0 && isDmabufFd(fd) && fstat(fd, &st) == 0) {
      CUdeviceptr vmmBase = 0;
      size_t vmmSize = 0;
      if (cuMemGetAddressRange(&vmmBase, &vmmSize, dptr) == CUDA_SUCCESS && vmmSize >= getMinNvshmemHeapBytes()) {
        recordNvshmemHeapChunkIfNeeded(curBufId, vmmBase, vmmSize, (uint64_t)st.st_ino);
      }
    }
  }
  return rc;
}

static CUresult vcomm_hook_cuMemExportToShareableHandle(void* shHandle, CUmemGenericAllocationHandle hdl,
                                                        CUmemAllocationHandleType shType, unsigned long long flags) {
  FnCuMemExport realFn = g_realCuMemExport.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuMemExport>("cuMemExportToShareableHandle", "libcuda.so.1");
    if (realFn) g_realCuMemExport.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) return CUDA_ERROR_NOT_INITIALIZED;
  CUresult rc = realFn(shHandle, hdl, shType, flags);
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (rc == CUDA_SUCCESS && curBufId > 0 &&
      shType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && shHandle != nullptr) {
    int fd = *reinterpret_cast<int*>(shHandle);
    struct stat st = {};
    if (fd >= 0 && fstat(fd, &st) == 0) {
      ensureFdServerStarted();
      uint64_t uid = g_epUidGen.fetch_add(1, std::memory_order_relaxed);
      EpExportSlot slot = {};
      slot.alloc_uid = uid;
      slot.init_inode = isDmabufFd(fd) ? (uint64_t)st.st_ino : 0ULL;
      slot.share_fd = dup(fd);
      slot.buffer_id = curBufId;
      std::lock_guard<std::mutex> lk(g_epMtx);
      auto vit = g_localHandleToVa.find((uint64_t)hdl);
      if (vit != g_localHandleToVa.end()) {
        slot.local_va = vit->second;
        slot.aligned_size = g_localHandleToSize[(uint64_t)hdl];
        for (auto& ch : g_epNvshmemChunks) {
          if (ch->va_base == vit->second) {
            ch->export_uid = uid;
            ch->addDmabufInode(slot.init_inode);
          }
        }
      }
      g_epExports[uid] = slot;
      g_handleToExportUid[(uint64_t)hdl] = uid;
    }
  }
  return rc;
}

static CUresult vcomm_hook_cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* outHdl, void* osHandle,
                                                          CUmemAllocationHandleType shType) {
  FnCuMemImport realFn = g_realCuMemImport.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuMemImport>("cuMemImportFromShareableHandle", "libcuda.so.1");
    if (realFn) g_realCuMemImport.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) return CUDA_ERROR_NOT_INITIALIZED;
  uint64_t ino = 0;
  bool trackedImport = false;
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && shType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    int fd = (int)(uintptr_t)osHandle;
    if (fd >= 0) {
      trackedImport = true;
      struct stat st = {};
      if (isDmabufFd(fd) && fstat(fd, &st) == 0) ino = (uint64_t)st.st_ino;
    }
  }
  CUresult rc = realFn(outHdl, osHandle, shType);
  if (rc == CUDA_SUCCESS && trackedImport && outHdl != nullptr) {
    std::lock_guard<std::mutex> lk(g_epMtx);
    g_importedHandleToInode[(uint64_t)(*outHdl)] = ino;
  }
  return rc;
}

static CUresult vcomm_hook_cuMemMap(CUdeviceptr ptr, size_t size, size_t offset, CUmemGenericAllocationHandle hdl,
                                    unsigned long long flags) {
  FnCuMemMap realFn = g_realCuMemMap.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuMemMap>("cuMemMap", "libcuda.so.1");
    if (realFn) g_realCuMemMap.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) return CUDA_ERROR_NOT_INITIALIZED;
  CUresult rc = realFn(ptr, size, offset, hdl, flags);
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (rc == CUDA_SUCCESS && curBufId > 0 && size >= getMinNvshmemHeapBytes()) {
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_epMtx);
    auto impIt = g_importedHandleToInode.find((uint64_t)hdl);
    if (impIt != g_importedHandleToInode.end()) {
      EpPeerImport pi = {};
      pi.buffer_id = curBufId;
      pi.cuda_dev = dev;
      pi.peer_va = ptr;
      pi.aligned_size = size;
      pi.map_offset = offset;
      pi.init_inode = impIt->second;
      pi.from_cuda_ipc = false;
      g_epPeerImports.push_back(pi);
    } else if (offset == 0) {
      g_localHandleToVa[(uint64_t)hdl] = ptr;
      g_localHandleToSize[(uint64_t)hdl] = size;
      bool exists = false;
      for (const auto& ch : g_epNvshmemChunks) {
        if (ch->va_base == ptr) {
          exists = true;
          break;
        }
      }
      if (!exists) {
        auto ch = std::make_unique<EpNvshmemChunk>();
        ch->buffer_id = curBufId;
        ch->cuda_dev = dev;
        ch->va_base = ptr;
        ch->size = size;
        g_epNvshmemChunks.push_back(std::move(ch));
      }
      auto expIt = g_handleToExportUid.find((uint64_t)hdl);
      if (expIt != g_handleToExportUid.end()) {
        auto sit = g_epExports.find(expIt->second);
        if (sit != g_epExports.end()) {
          sit->second.local_va = ptr;
          sit->second.aligned_size = size;
        }
        for (auto& ch : g_epNvshmemChunks) {
          if (ch->va_base == ptr) {
            ch->export_uid = expIt->second;
            if (sit != g_epExports.end()) ch->addDmabufInode(sit->second.init_inode);
          }
        }
      }
    }
  }
  return rc;
}

static void* mapHookedCudaDriverSym(const char* symbol, void* realPtr) {
  if (!symbol || !realPtr || g_epHookBypass != 0) return realPtr;
  if (strcmp(symbol, "cuMemExportToShareableHandle") == 0) {
    g_realCuMemExport.store(reinterpret_cast<FnCuMemExport>(realPtr), std::memory_order_relaxed);
    return reinterpret_cast<void*>(&vcomm_hook_cuMemExportToShareableHandle);
  }
  if (strcmp(symbol, "cuMemImportFromShareableHandle") == 0) {
    g_realCuMemImport.store(reinterpret_cast<FnCuMemImport>(realPtr), std::memory_order_relaxed);
    return reinterpret_cast<void*>(&vcomm_hook_cuMemImportFromShareableHandle);
  }
  if (strcmp(symbol, "cuMemMap") == 0) {
    g_realCuMemMap.store(reinterpret_cast<FnCuMemMap>(realPtr), std::memory_order_relaxed);
    return reinterpret_cast<void*>(&vcomm_hook_cuMemMap);
  }
  if (strcmp(symbol, "cuMemGetHandleForAddressRange") == 0) {
    g_realCuMemGetRangeHandle.store(reinterpret_cast<FnCuMemGetRangeHandle>(realPtr), std::memory_order_relaxed);
    return reinterpret_cast<void*>(&vcomm_hook_cuMemGetHandleForAddressRange);
  }
  return realPtr;
}

static CUresult vcomm_hook_cuGetProcAddress_v2(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags,
                                               CUdriverProcAddressQueryResult* symbolStatus) {
  FnCuGetProcAddrV2 realFn = g_realCuGetProcAddrV2.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuGetProcAddrV2>("cuGetProcAddress_v2", "libcuda.so.1");
    if (realFn) g_realCuGetProcAddrV2.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) return CUDA_ERROR_NOT_INITIALIZED;
  CUresult rc = realFn(symbol, pfn, cudaVersion, flags, symbolStatus);
  if (rc == CUDA_SUCCESS && pfn != nullptr && *pfn != nullptr) {
    *pfn = mapHookedCudaDriverSym(symbol, *pfn);
  }
  return rc;
}

static CUresult vcomm_hook_cuGetProcAddress_v1(const char* symbol, void** pfn, int cudaVersion, cuuint64_t flags) {
  FnCuGetProcAddrV1 realFn = g_realCuGetProcAddrV1.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCuGetProcAddrV1>("cuGetProcAddress", "libcuda.so.1");
    if (realFn) g_realCuGetProcAddrV1.store(realFn, std::memory_order_relaxed);
  }
  if (!realFn) {
    return vcomm_hook_cuGetProcAddress_v2(symbol, pfn, cudaVersion, flags, nullptr);
  }
  CUresult rc = realFn(symbol, pfn, cudaVersion, flags);
  if (rc == CUDA_SUCCESS && pfn != nullptr && *pfn != nullptr) {
    *pfn = mapHookedCudaDriverSym(symbol, *pfn);
  }
  return rc;
}

} // namespace

extern "C" {

// =========================================================================
// Scoped dlsym + CUDA Runtime / Verbs Preload Symbols
// =========================================================================

using FnCudaMalloc = cudaError_t (*)(void**, size_t);
using FnCudaFree = cudaError_t (*)(void*);
using FnCudaIpcGet = cudaError_t (*)(cudaIpcMemHandle_t*, void*);
using FnCudaIpcOpen = cudaError_t (*)(void**, cudaIpcMemHandle_t, unsigned int);
using FnCudaIpcClose = cudaError_t (*)(void*);

static std::atomic<FnCudaMalloc> g_realCudaMalloc{nullptr};
static std::atomic<FnCudaFree> g_realCudaFree{nullptr};
static std::atomic<FnCudaIpcGet> g_realCudaIpcGet{nullptr};
static std::atomic<FnCudaIpcOpen> g_realCudaIpcOpen{nullptr};
static std::atomic<FnCudaIpcClose> g_realCudaIpcClose{nullptr};

static cudaError_t vcomm_hook_cudaMalloc(void** devPtr, size_t size);
static cudaError_t vcomm_hook_cudaFree(void* devPtr);
static cudaError_t vcomm_hook_cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr);
static cudaError_t vcomm_hook_cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags);
static cudaError_t vcomm_hook_cudaIpcCloseMemHandle(void* devPtr);

void* dlsym(void* handle, const char* symbol) {
  FnDlsym rdlsym = getRealDlsym();
  void* realSym = rdlsym ? rdlsym(handle, symbol) : nullptr;
  const char* volatile symPtr = symbol;
  if (symPtr != nullptr && realSym != nullptr && g_epHookBypass == 0) {
    if (handle == RTLD_NEXT) {
      if (strcmp(symbol, "cudaMalloc") == 0) {
        g_realCudaMalloc.store(reinterpret_cast<FnCudaMalloc>(realSym), std::memory_order_relaxed);
        return reinterpret_cast<void*>(&vcomm_hook_cudaMalloc);
      }
      if (strcmp(symbol, "cudaFree") == 0) {
        g_realCudaFree.store(reinterpret_cast<FnCudaFree>(realSym), std::memory_order_relaxed);
        return reinterpret_cast<void*>(&vcomm_hook_cudaFree);
      }
      if (strcmp(symbol, "cudaIpcGetMemHandle") == 0) {
        g_realCudaIpcGet.store(reinterpret_cast<FnCudaIpcGet>(realSym), std::memory_order_relaxed);
        return reinterpret_cast<void*>(&vcomm_hook_cudaIpcGetMemHandle);
      }
      if (strcmp(symbol, "cudaIpcOpenMemHandle") == 0) {
        g_realCudaIpcOpen.store(reinterpret_cast<FnCudaIpcOpen>(realSym), std::memory_order_relaxed);
        return reinterpret_cast<void*>(&vcomm_hook_cudaIpcOpenMemHandle);
      }
      if (strcmp(symbol, "cudaIpcCloseMemHandle") == 0) {
        g_realCudaIpcClose.store(reinterpret_cast<FnCudaIpcClose>(realSym), std::memory_order_relaxed);
        return reinterpret_cast<void*>(&vcomm_hook_cudaIpcCloseMemHandle);
      }
    }
    if (strcmp(symbol, "mlx5dv_reg_dmabuf_mr") == 0) {
      g_realMlx5dvRegDmabufMr.store(reinterpret_cast<FnMlx5dvRegDmabufMr>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_mlx5dv_reg_dmabuf_mr);
    }
    if (strcmp(symbol, "ibv_reg_dmabuf_mr") == 0) {
      g_realIbvRegDmabufMr.store(reinterpret_cast<FnIbvRegDmabufMr>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_ibv_reg_dmabuf_mr);
    }
    if (strcmp(symbol, "ibv_reg_mr_iova2") == 0) {
      g_realIbvRegMrIova2.store(reinterpret_cast<FnIbvRegMrIova2>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_ibv_reg_mr_iova2);
    }
    if (strcmp(symbol, "ibv_reg_mr_iova") == 0) {
      g_realIbvRegMrIova.store(reinterpret_cast<FnIbvRegMrIova>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_ibv_reg_mr_iova);
    }
    if (strcmp(symbol, "ibv_reg_mr") == 0) {
      g_realIbvRegMr.store(reinterpret_cast<FnIbvRegMr>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_ibv_reg_mr);
    }
    if (strcmp(symbol, "ibv_dereg_mr") == 0) {
      g_realIbvDeregMr.store(reinterpret_cast<FnIbvDeregMr>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_ibv_dereg_mr);
    }
    if (strcmp(symbol, "cuGetProcAddress_v2") == 0) {
      g_realCuGetProcAddrV2.store(reinterpret_cast<FnCuGetProcAddrV2>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuGetProcAddress_v2);
    }
    if (strcmp(symbol, "cuGetProcAddress") == 0) {
      g_realCuGetProcAddrV1.store(reinterpret_cast<FnCuGetProcAddrV1>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuGetProcAddress_v1);
    }
    if (strcmp(symbol, "cuMemExportToShareableHandle") == 0) {
      g_realCuMemExport.store(reinterpret_cast<FnCuMemExport>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuMemExportToShareableHandle);
    }
    if (strcmp(symbol, "cuMemImportFromShareableHandle") == 0) {
      g_realCuMemImport.store(reinterpret_cast<FnCuMemImport>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuMemImportFromShareableHandle);
    }
    if (strcmp(symbol, "cuMemMap") == 0) {
      g_realCuMemMap.store(reinterpret_cast<FnCuMemMap>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuMemMap);
    }
    if (strcmp(symbol, "cuMemGetHandleForAddressRange") == 0) {
      g_realCuMemGetRangeHandle.store(reinterpret_cast<FnCuMemGetRangeHandle>(realSym), std::memory_order_relaxed);
      return reinterpret_cast<void*>(&vcomm_hook_cuMemGetHandleForAddressRange);
    }
  }
  return realSym;
}

static cudaError_t vcomm_hook_cudaMalloc(void** devPtr, size_t size) {
  FnCudaMalloc realFn = g_realCudaMalloc.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCudaMalloc>("cudaMalloc", "libcudart.so", reinterpret_cast<const void*>(static_cast<FnCudaMalloc>(&cudaMalloc)));
    if (realFn) g_realCudaMalloc.store(realFn, std::memory_order_relaxed);
  }
  int curBufId = activeEpInitBufId(__builtin_return_address(0));
  if (curBufId > 0 && g_epRemainingCudaMallocs > 0 && devPtr != nullptr && size > 0) {
    EpBypassGuard guard;
    g_epRemainingCudaMallocs--;
    int dev = 0;
    cudaGetDevice(&dev);
    size_t gran = 2ULL << 20;
    CUmemGenericAllocationHandle h = 0;
    if (createGdrVmmHandle(dev, size, &h, &gran) == CUDA_SUCCESS) {
      size_t aligned = alignUpSz(size, gran);
      CUdeviceptr va = 0;
      if (cuMemAddressReserve(&va, aligned, gran, 0, 0) == CUDA_SUCCESS) {
        if (cuMemMap(va, aligned, 0, h, 0) == CUDA_SUCCESS) {
          setLocalAndPeerAccess(va, aligned, dev);
          auto ent = std::make_unique<EpLocalVmmAlloc>();
          ent->buffer_id = curBufId;
          ent->cuda_dev = dev;
          ent->va = va;
          ent->requested_size = size;
          ent->aligned_size = aligned;
          ent->handle = h;
          *devPtr = reinterpret_cast<void*>(va);
          std::lock_guard<std::mutex> lk(g_epMtx);
          g_epLocalAllocs.push_back(std::move(ent));
          return cudaSuccess;
        }
        cuMemAddressFree(va, aligned);
      }
      cuMemRelease(h);
    }
  }
  return realFn ? realFn(devPtr, size) : cudaErrorInitializationError;
}

cudaError_t cudaMalloc(void** devPtr, size_t size) {
  return vcomm_hook_cudaMalloc(devPtr, size);
}

static cudaError_t vcomm_hook_cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
  FnCudaIpcGet realFn = g_realCudaIpcGet.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCudaIpcGet>("cudaIpcGetMemHandle", "libcudart.so");
    if (realFn) g_realCudaIpcGet.store(realFn, std::memory_order_relaxed);
  }
  if (handle != nullptr && devPtr != nullptr) {
    EpBypassGuard guard;
    std::unique_lock<std::mutex> lk(g_epMtx);
    for (auto& ent : g_epLocalAllocs) {
      if (ent->va == (CUdeviceptr)devPtr) {
        if (ent->export_uid == 0) {
          lk.unlock();
          ensureFdServerStarted();
          lk.lock();
          int shareFd = -1;
          if (cuMemExportToShareableHandle(&shareFd, ent->handle, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) !=
                  CUDA_SUCCESS ||
              shareFd < 0) {
            return cudaErrorNotSupported;
          }
          uint64_t uid = g_epUidGen.fetch_add(1, std::memory_order_relaxed);
          EpExportSlot slot = {};
          slot.alloc_uid = uid;
          slot.share_fd = shareFd;
          slot.local_va = ent->va;
          slot.aligned_size = ent->aligned_size;
          slot.buffer_id = ent->buffer_id;
          g_epExports[uid] = slot;
          ent->export_uid = uid;
          // DeepEP legacy Buffer stores 160B of device pointer tables & barrier signals at the tail of buffer_ptrs[nvl_rank]
          ent->stateful_tail_bytes = std::min<size_t>(ent->requested_size, 256);
        }
        VCommEpIpcWire wire = {};
        wire.magic = VCOMM_EP_IPC_MAGIC;
        wire.alloc_uid = ent->export_uid;
        wire.aligned_size = ent->aligned_size;
        wire.owner_pid = (int32_t)getpid();
        wire.buffer_id = ent->buffer_id;
        memcpy(handle, &wire, sizeof(wire));
        return cudaSuccess;
      }
    }
  }
  return realFn ? realFn(handle, devPtr) : cudaErrorInitializationError;
}

cudaError_t cudaIpcGetMemHandle(cudaIpcMemHandle_t* handle, void* devPtr) {
  return vcomm_hook_cudaIpcGetMemHandle(handle, devPtr);
}

static cudaError_t vcomm_hook_cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
  FnCudaIpcOpen realFn = g_realCudaIpcOpen.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCudaIpcOpen>("cudaIpcOpenMemHandle", "libcudart.so");
    if (realFn) g_realCudaIpcOpen.store(realFn, std::memory_order_relaxed);
  }
  VCommEpIpcWire wire = {};
  memcpy(&wire, &handle, sizeof(wire));
  if (wire.magic == VCOMM_EP_IPC_MAGIC && devPtr != nullptr) {
    EpBypassGuard guard;
    int dev = 0;
    cudaGetDevice(&dev);
    size_t gran = 2ULL << 20;
    (void)createGdrVmmHandle(dev, wire.aligned_size, nullptr, &gran);

    CUmemGenericAllocationHandle impH = 0;
    if (wire.owner_pid == (int32_t)getpid()) {
      std::lock_guard<std::mutex> lk(g_epMtx);
      for (const auto& ent : g_epLocalAllocs) {
        if (ent->export_uid == wire.alloc_uid) {
          if (cuMemRetainAllocationHandle(&impH, (void*)ent->va) != CUDA_SUCCESS) return cudaErrorMapBufferObjectFailed;
          break;
        }
      }
    } else {
      int recvFd = requestFdFromPeerUds(wire.owner_pid, wire.alloc_uid);
      if (recvFd < 0) return cudaErrorInvalidResourceHandle;
      CUresult cr = cuMemImportFromShareableHandle(&impH, (void*)(uintptr_t)recvFd,
                                                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      close(recvFd);
      if (cr != CUDA_SUCCESS) return cudaErrorMapBufferObjectFailed;
    }
    if (impH == 0) return cudaErrorInvalidResourceHandle;

    CUdeviceptr peerVa = 0;
    if (cuMemAddressReserve(&peerVa, wire.aligned_size, gran, 0, 0) != CUDA_SUCCESS) {
      cuMemRelease(impH);
      return cudaErrorMemoryAllocation;
    }
    if (cuMemMap(peerVa, wire.aligned_size, 0, impH, 0) != CUDA_SUCCESS) {
      cuMemAddressFree(peerVa, wire.aligned_size);
      cuMemRelease(impH);
      return cudaErrorMapBufferObjectFailed;
    }
    setLocalAndPeerAccess(peerVa, wire.aligned_size, dev);
    cuMemRelease(impH); // Mapping retains reference until cuMemUnmap

    EpPeerImport pi = {};
    int curBufId = g_epInitBufId.load(std::memory_order_relaxed);
    pi.buffer_id = (curBufId > 0) ? curBufId : wire.buffer_id;
    pi.cuda_dev = dev;
    pi.peer_va = peerVa;
    pi.aligned_size = wire.aligned_size;
    pi.map_offset = 0;
    pi.owner_pid = wire.owner_pid;
    pi.alloc_uid = wire.alloc_uid;
    pi.from_cuda_ipc = true;
    {
      std::lock_guard<std::mutex> lk(g_epMtx);
      g_epPeerImports.push_back(pi);
    }
    *devPtr = reinterpret_cast<void*>(peerVa);
    return cudaSuccess;
  }
  return realFn ? realFn(devPtr, handle, flags) : cudaErrorInitializationError;
}

cudaError_t cudaIpcOpenMemHandle(void** devPtr, cudaIpcMemHandle_t handle, unsigned int flags) {
  return vcomm_hook_cudaIpcOpenMemHandle(devPtr, handle, flags);
}

static cudaError_t vcomm_hook_cudaIpcCloseMemHandle(void* devPtr) {
  FnCudaIpcClose realFn = g_realCudaIpcClose.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCudaIpcClose>("cudaIpcCloseMemHandle", "libcudart.so");
    if (realFn) g_realCudaIpcClose.store(realFn, std::memory_order_relaxed);
  }
  if (devPtr != nullptr) {
    EpBypassGuard guard;
    std::lock_guard<std::mutex> lk(g_epMtx);
    for (auto it = g_epPeerImports.begin(); it != g_epPeerImports.end(); ++it) {
      if (it->from_cuda_ipc && it->peer_va == (CUdeviceptr)devPtr) {
        if (!it->unmapped) cuMemUnmap(it->peer_va, it->aligned_size);
        cuMemAddressFree(it->peer_va, it->aligned_size);
        g_epPeerImports.erase(it);
        return cudaSuccess;
      }
    }
  }
  return realFn ? realFn(devPtr) : cudaErrorInitializationError;
}

cudaError_t cudaIpcCloseMemHandle(void* devPtr) {
  return vcomm_hook_cudaIpcCloseMemHandle(devPtr);
}

static cudaError_t vcomm_hook_cudaFree(void* devPtr) {
  FnCudaFree realFn = g_realCudaFree.load(std::memory_order_relaxed);
  if (!realFn) {
    realFn = resolveNextSym<FnCudaFree>("cudaFree", "libcudart.so");
    if (realFn) g_realCudaFree.store(realFn, std::memory_order_relaxed);
  }
  if (devPtr != nullptr) {
    EpBypassGuard guard;
    std::lock_guard<std::mutex> lk(g_epMtx);
    for (auto it = g_epLocalAllocs.begin(); it != g_epLocalAllocs.end(); ++it) {
      if ((*it)->va == (CUdeviceptr)devPtr) {
        EpLocalVmmAlloc* ent = it->get();
        if (ent->export_uid != 0) {
          auto eit = g_epExports.find(ent->export_uid);
          if (eit != g_epExports.end()) {
            if (eit->second.share_fd >= 0) close(eit->second.share_fd);
            g_epExports.erase(eit);
          }
        }
        if (ent->host_tail_backup) cudaFreeHost(ent->host_tail_backup);
        if (!ent->unmapped) {
          cuMemUnmap(ent->va, ent->aligned_size);
          if (ent->handle != 0) cuMemRelease(ent->handle);
        }
        cuMemAddressFree(ent->va, ent->aligned_size);
        g_epLocalAllocs.erase(it);
        return cudaSuccess;
      }
    }
  }
  return realFn ? realFn(devPtr) : cudaErrorInitializationError;
}

cudaError_t cudaFree(void* devPtr) {
  return vcomm_hook_cudaFree(devPtr);
}

struct ibv_mr* ibv_reg_dmabuf_mr(struct ibv_pd* pd, uint64_t offset, size_t length, uint64_t iova, int fd, int access) {
  return vcomm_hook_ibv_reg_dmabuf_mr(pd, offset, length, iova, fd, access);
}

struct ibv_mr* ibv_reg_mr_iova2(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova, unsigned int access) {
  return vcomm_hook_ibv_reg_mr_iova2(pd, addr, length, iova, access);
}

struct ibv_mr* ibv_reg_mr_iova(struct ibv_pd* pd, void* addr, size_t length, uint64_t iova, int access) {
  return vcomm_hook_ibv_reg_mr_iova(pd, addr, length, iova, access);
}

struct ibv_mr* ibv_reg_mr(struct ibv_pd* pd, void* addr, size_t length, int access) {
  return vcomm_hook_ibv_reg_mr(pd, addr, length, access);
}

int ibv_dereg_mr(struct ibv_mr* mr) {
  return vcomm_hook_ibv_dereg_mr(mr);
}

// =========================================================================
// Interposed NCCL Lifecycle Symbols (LD_PRELOAD)
// =========================================================================

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank) {
  auto realFn = resolveNcclSym<FnCommInitRank>("ncclCommInitRank");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comm, nranks, commId, rank);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && comm && *comm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*comm, dev, nranks, rank);
  }
  return ret;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank,
                                    ncclConfig_t* config) {
  auto realFn = resolveNcclSym<FnCommInitRankConfig>("ncclCommInitRankConfig");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comm, nranks, commId, rank, config);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && comm && *comm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*comm, dev, nranks, rank);
  }
  return ret;
}

ncclResult_t ncclCommInitRankScalable(ncclComm_t* newcomm, int nranks, int myrank, int nId, ncclUniqueId* commIds,
                                      ncclConfig_t* config) {
  auto realFn = resolveNcclSym<FnCommInitRankScalable>("ncclCommInitRankScalable");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(newcomm, nranks, myrank, nId, commIds, config);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && newcomm && *newcomm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*newcomm, dev, nranks, myrank);
  }
  return ret;
}

ncclResult_t ncclCommInitAll(ncclComm_t* comms, int ndev, const int* devlist) {
  auto realFn = resolveNcclSym<FnCommInitAll>("ncclCommInitAll");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comms, ndev, devlist);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && comms) {
    for (int i = 0; i < ndev; i++) {
      if (comms[i]) {
        int dev = devlist ? devlist[i] : i;
        registerComm(comms[i], dev, ndev, i);
      }
    }
  }
  return ret;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* config) {
  auto realFn = resolveNcclSym<FnCommSplit>("ncclCommSplit");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comm, color, key, newcomm, config);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && newcomm && *newcomm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*newcomm, dev, 0, -1);
  }
  return ret;
}

ncclResult_t ncclCommShrink(ncclComm_t comm, int* excludeRanksList, int excludeRanksCount, ncclComm_t* newcomm,
                            ncclConfig_t* config, int shrinkFlags) {
  auto realFn = resolveNcclSym<FnCommShrink>("ncclCommShrink");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comm, excludeRanksList, excludeRanksCount, newcomm, config, shrinkFlags);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && newcomm && *newcomm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*newcomm, dev, 0, -1);
  }
  return ret;
}

ncclResult_t ncclCommGrow(ncclComm_t comm, int nRanks, const ncclUniqueId* uniqueId, int rank, ncclComm_t* newcomm,
                          ncclConfig_t* config) {
  auto realFn = resolveNcclSym<FnCommGrow>("ncclCommGrow");
  if (!realFn) return ncclInternalError;
  bool top = (g_hookDepth == 0);
  HookGuard guard;
  ncclResult_t ret = realFn(comm, nRanks, uniqueId, rank, newcomm, config);
  if (top && (ret == ncclSuccess || ret == ncclInProgress) && newcomm && *newcomm) {
    int dev = -1;
    cudaGetDevice(&dev);
    registerComm(*newcomm, dev, nRanks, rank);
  }
  return ret;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  if (g_hookDepth == 0) unregisterComm(comm);
  auto realFn = resolveNcclSym<FnCommDestroy>("ncclCommDestroy");
  if (!realFn) return ncclInternalError;
  HookGuard guard;
  return realFn(comm);
}

ncclResult_t ncclCommAbort(ncclComm_t comm) {
  if (g_hookDepth == 0) unregisterComm(comm);
  auto realFn = resolveNcclSym<FnCommAbort>("ncclCommAbort");
  if (!realFn) return ncclInternalError;
  HookGuard guard;
  return realFn(comm);
}

// =========================================================================
// Python / C-ABI Control Plane for ProcessGroupNCCL
// =========================================================================

struct VCommTrackedCommInfo {
  uint64_t handle;
  int32_t cudaDev;
  int32_t nRanks;
  int32_t rank;
  int32_t suspended;
  uint64_t memTotal;
  uint64_t memSuspend;
  uint64_t memPersist;
};

int vcomm_pg_register_comm(uint64_t handle, int deviceId, int nRanks, int rank) {
  if (handle == 0) return -1;
  registerComm(reinterpret_cast<ncclComm_t>(handle), deviceId, nRanks, rank);
  return 0;
}

int vcomm_pg_set_world_comm(uint64_t handle) {
  std::lock_guard<std::mutex> lk(g_regMtx);
  g_explicitWorldComm = reinterpret_cast<ncclComm_t>(handle);
  return 0;
}

int vcomm_pg_enter_exclude_scope() {
  return g_excludeNewCommsDepth.fetch_add(1, std::memory_order_relaxed) + 1;
}

int vcomm_pg_exit_exclude_scope() {
  int prev = g_excludeNewCommsDepth.fetch_sub(1, std::memory_order_relaxed);
  if (prev <= 1) g_excludeNewCommsDepth.store(0, std::memory_order_relaxed);
  return std::max(0, prev - 1);
}

int vcomm_pg_set_comm_excluded(uint64_t handle, int excluded) {
  if (handle == 0) return -1;
  std::lock_guard<std::mutex> lk(g_regMtx);
  auto it = g_comms.find(reinterpret_cast<ncclComm_t>(handle));
  if (it == g_comms.end()) return -2;
  it->second.excluded = (excluded != 0);
  return 0;
}

int vcomm_pg_get_comm_count(int deviceId) {
  std::lock_guard<std::mutex> lk(g_regMtx);
  int cnt = 0;
  for (const auto& kv : g_comms) {
    if (deviceId < 0 || kv.second.cudaDev == deviceId) cnt++;
  }
  return cnt;
}

int vcomm_pg_list_comms(int deviceId, VCommTrackedCommInfo* outBuf, int maxCount) {
  auto fnStats = resolveNcclSym<FnCommMemStats>("ncclCommMemStats");
  std::vector<CommRecord> snapshot;
  {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (auto& kv : g_comms) {
      if (deviceId < 0 || kv.second.cudaDev == deviceId) {
        snapshot.push_back(kv.second);
      }
    }
  }
  std::sort(snapshot.begin(), snapshot.end(), [](const CommRecord& a, const CommRecord& b) {
    return a.seq < b.seq;
  });

  int written = 0;
  for (size_t i = 0; i < snapshot.size() && written < maxCount; i++) {
    CommRecord& rec = snapshot[i];
    refreshCommMetadata(rec);
    {
      std::lock_guard<std::mutex> lk(g_regMtx);
      auto it = g_comms.find(rec.comm);
      if (it != g_comms.end()) {
        it->second.cudaDev = rec.cudaDev;
        it->second.nRanks = rec.nRanks;
        it->second.rank = rec.rank;
      }
    }

    VCommTrackedCommInfo info = {};
    info.handle = reinterpret_cast<uint64_t>(rec.comm);
    info.cudaDev = rec.cudaDev;
    info.nRanks = rec.nRanks;
    info.rank = rec.rank;
    info.suspended = rec.suspended ? 1 : 0;

    if (fnStats) {
      uint64_t v = 0;
      if (fnStats(rec.comm, ncclStatGpuMemTotal, &v) == ncclSuccess) info.memTotal = v;
      if (fnStats(rec.comm, ncclStatGpuMemSuspend, &v) == ncclSuccess) info.memSuspend = v;
      if (fnStats(rec.comm, ncclStatGpuMemPersist, &v) == ncclSuccess) info.memPersist = v;
      if (fnStats(rec.comm, ncclStatGpuMemSuspended, &v) == ncclSuccess) info.suspended = (int32_t)v;
    }
    if (outBuf) outBuf[written] = info;
    written++;
  }
  return written;
}

int vcomm_pg_suspend_handles(const uint64_t* handles, int nHandles, uint64_t worldHandle, int flags) {
  if (nHandles <= 0 || !handles) return 0;
  TmsDisableGuard tmsGuard;
  const char* batchEnv = getenv("VCOMM_USE_BATCH_SUSPEND");
  const bool allowBatch = (!batchEnv || !*batchEnv || atoi(batchEnv) != 0);
  auto fnWithWorld = allowBatch ? resolveNcclSym<FnCommSuspendBatchWithWorld>("ncclCommSuspendBatchWithWorld") : nullptr;
  auto fnBatch = allowBatch ? resolveNcclSym<FnCommSuspendBatch>("ncclCommSuspendBatch") : nullptr;
  auto fnSingle = resolveNcclSym<FnCommSuspendSingle>("ncclCommSuspend");
  if (!fnWithWorld && !fnBatch && !fnSingle) return (int)ncclInternalError;

  std::vector<ncclComm_t> batch;
  batch.reserve((size_t)nHandles);
  for (int i = 0; i < nHandles; i++) {
    ncclComm_t c = reinterpret_cast<ncclComm_t>(handles[i]);
    if (c) {
      waitCommReady(c);
      batch.push_back(c);
    }
  }
  if (batch.empty()) return 0;

  ncclComm_t worldComm = reinterpret_cast<ncclComm_t>(worldHandle);
  if (worldComm) waitCommReady(worldComm);

  ncclResult_t ret = ncclSuccess;
  if (fnWithWorld) {
    ret = fnWithWorld(batch.data(), (int)batch.size(), worldComm, flags);
  } else if (fnBatch) {
    ret = fnBatch(batch.data(), (int)batch.size(), flags);
  } else {
    for (ncclComm_t c : batch) {
      ret = fnSingle(c, flags);
      if (ret != ncclSuccess) break;
    }
  }

  if (ret == ncclSuccess) {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (ncclComm_t c : batch) {
      auto it = g_comms.find(c);
      if (it != g_comms.end()) it->second.suspended = true;
    }
  }
  return (int)ret;
}

int vcomm_pg_resume_handles(const uint64_t* handles, int nHandles, uint64_t worldHandle) {
  if (nHandles <= 0 || !handles) return 0;
  TmsDisableGuard tmsGuard;
  const char* batchEnv = getenv("VCOMM_USE_BATCH_SUSPEND");
  const bool allowBatch = (!batchEnv || !*batchEnv || atoi(batchEnv) != 0);
  auto fnWithWorld = allowBatch ? resolveNcclSym<FnCommResumeBatchWithWorld>("ncclCommResumeBatchWithWorld") : nullptr;
  auto fnBatch = allowBatch ? resolveNcclSym<FnCommResumeBatch>("ncclCommResumeBatch") : nullptr;
  auto fnSingle = resolveNcclSym<FnCommResumeSingle>("ncclCommResume");
  if (!fnWithWorld && !fnBatch && !fnSingle) return (int)ncclInternalError;

  std::vector<ncclComm_t> batch;
  batch.reserve((size_t)nHandles);
  for (int i = 0; i < nHandles; i++) {
    ncclComm_t c = reinterpret_cast<ncclComm_t>(handles[i]);
    if (c) {
      waitCommReady(c);
      batch.push_back(c);
    }
  }
  if (batch.empty()) return 0;

  ncclComm_t worldComm = reinterpret_cast<ncclComm_t>(worldHandle);
  if (worldComm) waitCommReady(worldComm);

  ncclResult_t ret = ncclSuccess;
  if (fnWithWorld) {
    ret = fnWithWorld(batch.data(), (int)batch.size(), worldComm);
  } else if (fnBatch) {
    ret = fnBatch(batch.data(), (int)batch.size());
  } else {
    for (ncclComm_t c : batch) {
      ret = fnSingle(c);
      if (ret != ncclSuccess) break;
    }
  }

  if (ret == ncclSuccess) {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (ncclComm_t c : batch) {
      auto it = g_comms.find(c);
      if (it != g_comms.end()) it->second.suspended = false;
    }
  }
  return (int)ret;
}

int vcomm_pg_suspend_all(int deviceId, int useWorldBarrier, int flags) {
  auto fnStats = resolveNcclSym<FnCommMemStats>("ncclCommMemStats");
  std::vector<CommRecord> snapshot;
  {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (const auto& kv : g_comms) {
      if (kv.second.excluded) continue;
      if (deviceId < 0 || kv.second.cudaDev == deviceId) {
        snapshot.push_back(kv.second);
      }
    }
  }
  std::sort(snapshot.begin(), snapshot.end(), [](const CommRecord& a, const CommRecord& b) {
    return a.seq < b.seq;
  });

  std::vector<uint64_t> activeHandles;
  std::vector<ncclComm_t> activeComms;
  for (auto& rec : snapshot) {
    refreshCommMetadata(rec);
    bool isSusp = rec.suspended;
    if (fnStats) {
      uint64_t v = 0;
      if (fnStats(rec.comm, ncclStatGpuMemSuspended, &v) == ncclSuccess) isSusp = (v != 0);
    }
    if (!isSusp) {
      activeHandles.push_back(reinterpret_cast<uint64_t>(rec.comm));
      activeComms.push_back(rec.comm);
    }
  }
  if (activeHandles.empty()) return 0;

  uint64_t worldHandle = 0;
  if (useWorldBarrier) {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (const auto& rec : snapshot) {
      auto it = g_comms.find(rec.comm);
      if (it != g_comms.end()) {
        it->second.cudaDev = rec.cudaDev;
        it->second.nRanks = rec.nRanks;
        it->second.rank = rec.rank;
      }
    }
    ncclComm_t wc = selectWorldCommLocked(deviceId, activeComms);
    worldHandle = reinterpret_cast<uint64_t>(wc);
  }

  return vcomm_pg_suspend_handles(activeHandles.data(), (int)activeHandles.size(), worldHandle, flags);
}

int vcomm_pg_resume_all(int deviceId, int useWorldBarrier) {
  auto fnStats = resolveNcclSym<FnCommMemStats>("ncclCommMemStats");
  std::vector<CommRecord> snapshot;
  {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (const auto& kv : g_comms) {
      if (kv.second.excluded) continue;
      if (deviceId < 0 || kv.second.cudaDev == deviceId) {
        snapshot.push_back(kv.second);
      }
    }
  }
  std::sort(snapshot.begin(), snapshot.end(), [](const CommRecord& a, const CommRecord& b) {
    return a.seq < b.seq;
  });

  std::vector<uint64_t> suspHandles;
  std::vector<ncclComm_t> suspComms;
  for (auto& rec : snapshot) {
    refreshCommMetadata(rec);
    bool isSusp = rec.suspended;
    if (fnStats) {
      uint64_t v = 0;
      if (fnStats(rec.comm, ncclStatGpuMemSuspended, &v) == ncclSuccess) isSusp = (v != 0);
    }
    if (isSusp) {
      suspHandles.push_back(reinterpret_cast<uint64_t>(rec.comm));
      suspComms.push_back(rec.comm);
    }
  }
  if (suspHandles.empty()) return 0;

  uint64_t worldHandle = 0;
  if (useWorldBarrier) {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (const auto& rec : snapshot) {
      auto it = g_comms.find(rec.comm);
      if (it != g_comms.end()) {
        it->second.cudaDev = rec.cudaDev;
        it->second.nRanks = rec.nRanks;
        it->second.rank = rec.rank;
      }
    }
    ncclComm_t wc = selectWorldCommLocked(deviceId, suspComms);
    worldHandle = reinterpret_cast<uint64_t>(wc);
  }

  return vcomm_pg_resume_handles(suspHandles.data(), (int)suspHandles.size(), worldHandle);
}

int vcomm_pg_get_stats(int deviceId, uint64_t* outTotalBytes, uint64_t* outSuspendBytes, uint64_t* outPersistBytes,
                       uint64_t* outOffloadPayload, uint64_t* outArenaBytes, int* outActiveComms,
                       int* outSuspendedComms) {
  auto fnStats = resolveNcclSym<FnCommMemStats>("ncclCommMemStats");
  uint64_t tot = 0, susp = 0, pers = 0, pay = 0, arena = 0;
  int nAct = 0, nSusp = 0;

  std::vector<CommRecord> snapshot;
  {
    std::lock_guard<std::mutex> lk(g_regMtx);
    for (const auto& kv : g_comms) {
      if (deviceId < 0 || kv.second.cudaDev == deviceId) snapshot.push_back(kv.second);
    }
  }

  for (const auto& rec : snapshot) {
    uint64_t v = 0;
    if (fnStats) {
      if (fnStats(rec.comm, ncclStatGpuMemTotal, &v) == ncclSuccess) tot += v;
      if (fnStats(rec.comm, ncclStatGpuMemSuspend, &v) == ncclSuccess) susp += v;
      if (fnStats(rec.comm, ncclStatGpuMemPersist, &v) == ncclSuccess) pers += v;
      if (fnStats(rec.comm, ncclStatOffloadPayload, &v) == ncclSuccess) pay += v;
      if (fnStats(rec.comm, ncclStatHostArenaPoolBytes, &v) == ncclSuccess && v > arena) arena = v;
      if (fnStats(rec.comm, ncclStatGpuMemSuspended, &v) == ncclSuccess) {
        if (v) nSusp++;
        else nAct++;
      }
    } else {
      if (rec.suspended) nSusp++;
      else nAct++;
    }
  }

  if (outTotalBytes) *outTotalBytes = tot;
  if (outSuspendBytes) *outSuspendBytes = susp;
  if (outPersistBytes) *outPersistBytes = pers;
  if (outOffloadPayload) *outOffloadPayload = pay;
  if (outArenaBytes) *outArenaBytes = arena;
  if (outActiveComms) *outActiveComms = nAct;
  if (outSuspendedComms) *outSuspendedComms = nSusp;
  return 0;
}

// =========================================================================
// Python / C-ABI Control Plane for Real DeepEP V1 (NVSHMEM + NVLink IPC)
// =========================================================================

struct VCommEpInodeEntry {
  int32_t owner_pid;
  int32_t reserved;
  uint64_t alloc_uid;
  uint64_t init_inode;
};

int vcomm_tms_enter_disable() {
  FnTmsGetInteresting fnGet = nullptr;
  FnTmsSetInteresting fnSet = nullptr;
  resolveTmsFns(&fnGet, &fnSet);
  bool saved = false;
  if (fnGet && fnSet && fnGet()) {
    fnSet(false);
    saved = true;
  }
  g_tmsDisableStack.push_back(saved);
  return (int)g_tmsDisableStack.size();
}

int vcomm_tms_exit_disable() {
  if (g_tmsDisableStack.empty()) return 0;
  bool saved = g_tmsDisableStack.back();
  g_tmsDisableStack.pop_back();
  if (saved) {
    FnTmsGetInteresting fnGet = nullptr;
    FnTmsSetInteresting fnSet = nullptr;
    resolveTmsFns(&fnGet, &fnSet);
    if (fnSet) fnSet(true);
  }
  return (int)g_tmsDisableStack.size();
}

int vcomm_deepep_suspend_init_capture() {
  return g_epSuspendCaptureDepth.fetch_add(1, std::memory_order_relaxed) + 1;
}

int vcomm_deepep_resume_init_capture() {
  int prev = g_epSuspendCaptureDepth.fetch_sub(1, std::memory_order_relaxed);
  if (prev <= 1) g_epSuspendCaptureDepth.store(0, std::memory_order_relaxed);
  return std::max(0, prev - 1);
}

int vcomm_deepep_enter_init(int bufferId, int expectedCudaMallocs) {
  if (bufferId <= 0) return -1;
  FnTmsGetInteresting fnGet = nullptr;
  FnTmsSetInteresting fnSet = nullptr;
  resolveTmsFns(&fnGet, &fnSet);
  if (fnGet && fnSet && fnGet()) {
    fnSet(false);
    g_epInitTmsSaved = true;
  } else {
    g_epInitTmsSaved = false;
  }
  int dev = 0;
  cudaGetDevice(&dev);
  {
    std::lock_guard<std::mutex> lk(g_epMtx);
    EpBufferMeta& meta = g_epBuffers[bufferId];
    meta.buffer_id = bufferId;
    meta.cuda_dev = dev;
  }
  g_epSuspendCaptureDepth.store(0, std::memory_order_relaxed);
  g_epInitBufId.store(bufferId, std::memory_order_release);
  g_epRemainingCudaMallocs = expectedCudaMallocs;
  return 0;
}

int vcomm_deepep_exit_init() {
  g_epInitBufId.store(0, std::memory_order_release);
  g_epSuspendCaptureDepth.store(0, std::memory_order_relaxed);
  g_epRemainingCudaMallocs = 0;
  if (g_epInitTmsSaved) {
    FnTmsGetInteresting fnGet = nullptr;
    FnTmsSetInteresting fnSet = nullptr;
    resolveTmsFns(&fnGet, &fnSet);
    if (fnSet) fnSet(true);
    g_epInitTmsSaved = false;
  }
  return 0;
}

int vcomm_deepep_bind_rdma_scratch(int bufferId, uint64_t rdmaPtr, uint64_t rdmaBytes) {
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto it = g_epBuffers.find(bufferId);
  if (it == g_epBuffers.end()) return -1;
  it->second.rdma_scratch_ptr = (uintptr_t)rdmaPtr;
  it->second.rdma_scratch_bytes = (size_t)rdmaBytes;
  return 0;
}

int vcomm_deepep_get_export_inodes(int bufferId, VCommEpInodeEntry* outEntries, int maxEntries) {
  std::lock_guard<std::mutex> lk(g_epMtx);
  int cnt = 0;
  int myPid = (int)getpid();
  for (const auto& kv : g_epExports) {
    if (kv.second.buffer_id == bufferId && kv.second.init_inode != 0) {
      if (outEntries && cnt < maxEntries) {
        outEntries[cnt].owner_pid = myPid;
        outEntries[cnt].reserved = 0;
        outEntries[cnt].alloc_uid = kv.second.alloc_uid;
        outEntries[cnt].init_inode = kv.second.init_inode;
      }
      cnt++;
    }
  }
  return cnt;
}

int vcomm_deepep_resolve_import_inodes(int bufferId, const VCommEpInodeEntry* allEntries, int nEntries) {
  if (!allEntries || nEntries <= 0) return 0;
  std::lock_guard<std::mutex> lk(g_epMtx);
  int matched = 0;
  for (auto& pi : g_epPeerImports) {
    if (pi.buffer_id != bufferId || pi.from_cuda_ipc || pi.alloc_uid != 0 || pi.init_inode == 0) continue;
    for (int i = 0; i < nEntries; i++) {
      if (allEntries[i].init_inode != 0 && allEntries[i].init_inode == pi.init_inode) {
        pi.owner_pid = allEntries[i].owner_pid;
        pi.alloc_uid = allEntries[i].alloc_uid;
        matched++;
        break;
      }
    }
  }
  return matched;
}

// Driver-agnostic exact peer resolution for NVSHMEM intra-node POSIX_FD imports:
// Stamps a temporary 24B (magic, owner_pid, alloc_uid) tag into each exported local chunk's
// scratch region, reads peer_va across NVLink to identify exact (owner_pid, alloc_uid) without
// relying on /dev/nvidiactl st_ino, then restores the original 24 bytes bit-for-bit.
int vcomm_deepep_tag_local_chunks(int bufferId) {
  EpBypassGuard guard;
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return 0;
  cudaSetDevice(bit->second.cuda_dev);
  uintptr_t scratchLo = bit->second.rdma_scratch_ptr;
  int tagged = 0;
  for (auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id != bufferId || ch->export_uid == 0 || ch->unmapped || ch->size < 64) continue;
    size_t off = ch->size - 64;
    if (scratchLo >= (uintptr_t)ch->va_base &&
        scratchLo + sizeof(VCommEpPeerTag) <= (uintptr_t)ch->va_base + ch->size) {
      off = (size_t)(scratchLo - (uintptr_t)ch->va_base);
    }
    void* addr = reinterpret_cast<char*>(ch->va_base) + off;
    if (cudaMemcpy(ch->saved_tag_bytes, addr, sizeof(VCommEpPeerTag), cudaMemcpyDeviceToHost) != cudaSuccess) {
      (void)cudaGetLastError();
      continue;
    }
    VCommEpPeerTag tag = {};
    tag.magic = VCOMM_EP_TAG_MAGIC;
    tag.owner_pid = (int32_t)getpid();
    tag.reserved = 0;
    tag.alloc_uid = ch->export_uid;
    if (cudaMemcpy(addr, &tag, sizeof(VCommEpPeerTag), cudaMemcpyHostToDevice) == cudaSuccess) {
      ch->tag_offset = off;
      ch->tag_active = true;
      tagged++;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (tagged > 0) cudaDeviceSynchronize();
  return tagged;
}

int vcomm_deepep_resolve_peers_by_tag(int bufferId) {
  EpBypassGuard guard;
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return 0;
  cudaSetDevice(bit->second.cuda_dev);

  std::vector<size_t> candidateOffs;
  for (const auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id == bufferId && ch->tag_active) {
      if (std::find(candidateOffs.begin(), candidateOffs.end(), ch->tag_offset) == candidateOffs.end()) {
        candidateOffs.push_back(ch->tag_offset);
      }
    }
  }
  if (candidateOffs.empty()) return 0;

  int matched = 0;
  for (auto& pi : g_epPeerImports) {
    if (pi.buffer_id != bufferId || pi.from_cuda_ipc || pi.unmapped) continue;
    for (size_t off : candidateOffs) {
      if (off < pi.map_offset) continue;
      size_t rel = off - pi.map_offset;
      if (rel + sizeof(VCommEpPeerTag) > pi.aligned_size) continue;
      VCommEpPeerTag tag = {};
      void* addr = reinterpret_cast<char*>(pi.peer_va) + rel;
      cudaError_t cerr = cudaMemcpy(&tag, addr, sizeof(VCommEpPeerTag), cudaMemcpyDeviceToHost);
      if (cerr != cudaSuccess) {
        (void)cudaGetLastError();
        continue;
      }
      if (tag.magic == VCOMM_EP_TAG_MAGIC && tag.alloc_uid != 0 && tag.owner_pid > 0) {
        pi.owner_pid = tag.owner_pid;
        pi.alloc_uid = tag.alloc_uid;
        matched++;
        break;
      }
    }
  }
  return matched;
}

int vcomm_deepep_untag_local_chunks(int bufferId) {
  EpBypassGuard guard;
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return 0;
  cudaSetDevice(bit->second.cuda_dev);
  int restored = 0;
  for (auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id != bufferId || !ch->tag_active) continue;
    void* addr = reinterpret_cast<char*>(ch->va_base) + ch->tag_offset;
    (void)cudaMemcpy(addr, ch->saved_tag_bytes, sizeof(VCommEpPeerTag), cudaMemcpyHostToDevice);
    ch->tag_active = false;
    restored++;
  }
  if (restored > 0) cudaDeviceSynchronize();
  return restored;
}

// Phase 1 of Pause (before intra-group barrier): unmap all peer-imported VMM ranges
int vcomm_deepep_pause_unmap_peers(int bufferId) {
  EpBypassGuard guard;
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return -1;
  if (bit->second.paused) return 0;
  cudaSetDevice(bit->second.cuda_dev);
  cudaDeviceSynchronize();

  for (auto& pi : g_epPeerImports) {
    if (pi.buffer_id == bufferId && !pi.unmapped) {
      if (!pi.from_cuda_ipc && !pi.peer_handle_released) {
        CUmemGenericAllocationHandle pH = 0;
        if (cuMemRetainAllocationHandle(&pH, reinterpret_cast<void*>(pi.peer_va)) == CUDA_SUCCESS) {
          cuMemRelease(pH);
          cuMemUnmap(pi.peer_va, pi.aligned_size);
          (void)cuMemRelease(pH);
          pi.peer_handle_released = true;
          pi.unmapped = true;
          continue;
        }
      }
      cuMemUnmap(pi.peer_va, pi.aligned_size);
      pi.unmapped = true;
    }
  }
  return 0;
}

// Phase 2 of Pause (after intra-group barrier): backup tiny headers/prefixes, fence MKeys, release 100% HBM
int vcomm_deepep_pause_release_local(int bufferId, uint64_t* outReclaimedBytes, double* outElapsedUs) {
  EpBypassGuard guard;
  double t0 = nowUs();
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return -1;
  if (bit->second.paused) return 0;
  cudaSetDevice(bit->second.cuda_dev);
  cudaDeviceSynchronize();

  uint64_t reclaimed = 0;

  // 1. Local NVLink IPC & workspace VMM allocations
  for (auto& ent : g_epLocalAllocs) {
    if (ent->buffer_id != bufferId || ent->unmapped) continue;
    if (ent->stateful_tail_bytes > 0) {
      if (!ent->host_tail_backup) {
        cudaHostAlloc(&ent->host_tail_backup, ent->stateful_tail_bytes, cudaHostAllocDefault);
      }
      if (ent->host_tail_backup) {
        size_t off = ent->requested_size - ent->stateful_tail_bytes;
        cudaMemcpy(ent->host_tail_backup, reinterpret_cast<const char*>(ent->va) + off, ent->stateful_tail_bytes,
                   cudaMemcpyDeviceToHost);
      }
    }
    if (ent->export_uid != 0) {
      auto eit = g_epExports.find(ent->export_uid);
      if (eit != g_epExports.end() && eit->second.share_fd >= 0) {
        close(eit->second.share_fd);
        eit->second.share_fd = -1;
      }
    }
    cuMemUnmap(ent->va, ent->aligned_size);
    if (ent->handle != 0) {
      cuMemRelease(ent->handle);
      ent->handle = 0;
    }
    ent->unmapped = true;
    reclaimed += ent->aligned_size;
  }

  // 2. NVSHMEM symmetric VMM heap chunks + ConnectX-7 VA-based Indirect MKeys
  uintptr_t scratchLo = bit->second.rdma_scratch_ptr;
  uintptr_t scratchHi = scratchLo + bit->second.rdma_scratch_bytes;
  for (auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id != bufferId || ch->unmapped) continue;
    uintptr_t cLo = (uintptr_t)ch->va_base;
    uintptr_t cHi = cLo + ch->size;

    // Backup NVSHMEM internal pSync / team header prefix [cLo, min(cHi, scratchLo))
    size_t pref = 0;
    if (scratchLo > cLo) {
      pref = std::min<size_t>(ch->size, (size_t)(scratchLo - cLo));
    } else if (scratchLo == 0) {
      pref = std::min<size_t>(ch->size, 16ULL << 20); // Conservative fallback if scratch range unbound
    }
    ch->prefix_bytes = pref;
    if (pref > 0) {
      if (!ch->host_prefix_buf) cudaHostAlloc(&ch->host_prefix_buf, pref, cudaHostAllocDefault);
      if (ch->host_prefix_buf) {
        cudaMemcpy(ch->host_prefix_buf, reinterpret_cast<const void*>(cLo), pref, cudaMemcpyDeviceToHost);
      }
    }

    // Backup optional shrink mask/sync tail right after scratchHi (up to 1 MiB)
    ch->suffix_bytes = 0;
    if (scratchHi >= cLo && scratchHi < cHi) {
      size_t suff = std::min<size_t>(cHi - scratchHi, 1ULL << 20);
      ch->suffix_offset = scratchHi - cLo;
      ch->suffix_bytes = suff;
      if (!ch->host_suffix_buf) cudaHostAlloc(&ch->host_suffix_buf, suff, cudaHostAllocDefault);
      if (ch->host_suffix_buf) {
        cudaMemcpy(ch->host_suffix_buf, reinterpret_cast<const void*>(scratchHi), suff, cudaMemcpyDeviceToHost);
      }
    }

    // Fence ConnectX-7 Indirect MKey (~1.5 us Local_Inv) & unpin leaf dma-buf MR
    if (vcommSymmMrSuspendRange(reinterpret_cast<void*>(ch->va_base), ch->size) != VCOMM_SUCCESS) {
      return -2;
    }

    if (!ch->cpu_vmas_discovered) {
      discoverCpuDmabufVmas(*ch);
    }
    parkCpuDmabufVmas(*ch);

    int refShareFd = -1;
    auto eit = (ch->export_uid != 0) ? g_epExports.find(ch->export_uid) : g_epExports.end();
    if (eit != g_epExports.end() && eit->second.share_fd >= 0) {
      refShareFd = eit->second.share_fd;
    }
    if (!ch->initial_fds_neutralized) {
      neutralizeStaleKernelVmmFds(refShareFd, ch->dmabuf_inodes, g_fdSrvListenSock);
      ch->initial_fds_neutralized = true;
    }
    if (eit != g_epExports.end() && eit->second.share_fd >= 0) {
      close(eit->second.share_fd);
      eit->second.share_fd = -1;
    }

    CUmemGenericAllocationHandle origH = 0;
    if (cuMemRetainAllocationHandle(&origH, reinterpret_cast<void*>(ch->va_base)) == CUDA_SUCCESS) {
      cuMemRelease(origH);
      cuMemUnmap(ch->va_base, ch->size);
      int extraRels = 0;
      for (int k = 0; k < 8; k++) {
        if (cuMemRelease(origH) == CUDA_SUCCESS) {
          extraRels++;
        } else {
          break;
        }
      }
      ch->owner_held_handle_ref = (extraRels > 0);
    } else {
      cuMemUnmap(ch->va_base, ch->size);
    }
    ch->unmapped = true;
    reclaimed += ch->size;
  }

  bit->second.paused = true;
  double dt = nowUs() - t0;
  bit->second.last_pause_us = dt;
  if (outReclaimedBytes) *outReclaimedBytes = reclaimed;
  if (outElapsedUs) *outElapsedUs = dt;
  return 0;
}

// Phase 1 of Resume (before intra-group barrier): remap local VAs, export fresh FDs, UMR-rebind Indirect MKeys
int vcomm_deepep_resume_local(int bufferId, uint64_t* outRestoredBytes, double* outElapsedUs) {
  EpBypassGuard guard;
  double t0 = nowUs();
  std::lock_guard<std::mutex> lk(g_epMtx);
  auto bit = g_epBuffers.find(bufferId);
  if (bit == g_epBuffers.end()) return -1;
  if (!bit->second.paused) return 0;
  int cudaDev = bit->second.cuda_dev;
  cudaSetDevice(cudaDev);
  // Dedicated non-blocking stream: avoids implicit sync with PyTorch's default/weight-onload streams
  // and lets 4.8+ GiB GPU zeroing + header H2D restore overlap with CPU dmabuf MR + UMR rebind below.
  // Gated by VCOMM_POOL_OPT_UMBRELLA (default=1) for faithful Layer-2 ablation.
  const bool useAsyncOverlap = vcommEnvOptEnabled("VCOMM_POOL_OPT_UMBRELLA", true);
  cudaStream_t rStream = useAsyncOverlap ? getEpAsyncStream(cudaDev) : nullptr;
  bool needStreamSync = false;

  uint64_t restored = 0;
  std::vector<EpNvshmemChunk*> resumedChunks;

  // 1. Remap local NVLink IPC & workspace VMM allocations at exact original VAs
  for (auto& ent : g_epLocalAllocs) {
    if (ent->buffer_id != bufferId || !ent->unmapped) continue;
    CUmemGenericAllocationHandle newH = 0;
    if (createGdrVmmHandle(ent->cuda_dev, ent->aligned_size, &newH, nullptr) != CUDA_SUCCESS) return -2;
    if (cuMemMap(ent->va, ent->aligned_size, 0, newH, 0) != CUDA_SUCCESS) {
      cuMemRelease(newH);
      return -3;
    }
    setLocalAndPeerAccess(ent->va, ent->aligned_size, ent->cuda_dev);
    if (rStream) {
      cudaMemsetAsync(reinterpret_cast<void*>(ent->va), 0, ent->aligned_size, rStream);
      if (ent->stateful_tail_bytes > 0 && ent->host_tail_backup != nullptr) {
        size_t off = ent->requested_size - ent->stateful_tail_bytes;
        cudaMemcpyAsync(reinterpret_cast<char*>(ent->va) + off, ent->host_tail_backup, ent->stateful_tail_bytes,
                        cudaMemcpyHostToDevice, rStream);
      }
      needStreamSync = true;
    } else {
      cudaMemset(reinterpret_cast<void*>(ent->va), 0, ent->aligned_size);
      if (ent->stateful_tail_bytes > 0 && ent->host_tail_backup != nullptr) {
        size_t off = ent->requested_size - ent->stateful_tail_bytes;
        cudaMemcpy(reinterpret_cast<char*>(ent->va) + off, ent->host_tail_backup, ent->stateful_tail_bytes,
                   cudaMemcpyHostToDevice);
      }
    }
    ent->handle = newH;
    if (ent->export_uid != 0) {
      int newFd = -1;
      if (cuMemExportToShareableHandle(&newFd, newH, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS ||
          newFd < 0) {
        return -4;
      }
      g_epExports[ent->export_uid].share_fd = newFd;
    }
    ent->unmapped = false;
    restored += ent->aligned_size;
  }

  // 2. Remap NVSHMEM symmetric VMM heap chunks & enqueue async GPU scrub/restore
  for (auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id != bufferId || !ch->unmapped) continue;
    CUmemGenericAllocationHandle newH = 0;
    if (createGdrVmmHandle(ch->cuda_dev, ch->size, &newH, nullptr) != CUDA_SUCCESS) return -5;
    if (cuMemMap(ch->va_base, ch->size, 0, newH, 0) != CUDA_SUCCESS) {
      cuMemRelease(newH);
      return -6;
    }
    setLocalAndPeerAccess(ch->va_base, ch->size, ch->cuda_dev);
    if (rStream) {
      cudaMemsetAsync(reinterpret_cast<void*>(ch->va_base), 0, ch->size, rStream);
      if (ch->prefix_bytes > 0 && ch->host_prefix_buf != nullptr) {
        cudaMemcpyAsync(reinterpret_cast<void*>(ch->va_base), ch->host_prefix_buf, ch->prefix_bytes,
                        cudaMemcpyHostToDevice, rStream);
      }
      if (ch->suffix_bytes > 0 && ch->host_suffix_buf != nullptr) {
        cudaMemcpyAsync(reinterpret_cast<char*>(ch->va_base) + ch->suffix_offset, ch->host_suffix_buf,
                        ch->suffix_bytes, cudaMemcpyHostToDevice, rStream);
      }
      needStreamSync = true;
    } else {
      cudaMemset(reinterpret_cast<void*>(ch->va_base), 0, ch->size);
      if (ch->prefix_bytes > 0 && ch->host_prefix_buf != nullptr) {
        cudaMemcpy(reinterpret_cast<void*>(ch->va_base), ch->host_prefix_buf, ch->prefix_bytes, cudaMemcpyHostToDevice);
      }
      if (ch->suffix_bytes > 0 && ch->host_suffix_buf != nullptr) {
        cudaMemcpy(reinterpret_cast<char*>(ch->va_base) + ch->suffix_offset, ch->host_suffix_buf, ch->suffix_bytes,
                   cudaMemcpyHostToDevice);
      }
    }
    rebindCpuDmabufVmas(*ch);

    if (ch->export_uid != 0) {
      int newFd = -1;
      if (cuMemExportToShareableHandle(&newFd, newH, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS &&
          newFd >= 0) {
        g_epExports[ch->export_uid].share_fd = newFd;
      }
    }
    if (!ch->owner_held_handle_ref) {
      cuMemRelease(newH);
    }

    ch->unmapped = false;
    restored += ch->size;
    resumedChunks.push_back(ch.get());
  }

  // 3. Re-pin dmabuf leaf MRs & UMR-rebind Indirect MKeys on CPU/NIC CONCURRENTLY with GPU rStream scrub!
  // When async overlap is disabled (VCOMM_POOL_OPT_UMBRELLA=0), drain GPU scrub/H2D first.
  if (!rStream) {
    cudaDeviceSynchronize();
  }
  for (EpNvshmemChunk* ch : resumedChunks) {
    if (vcommSymmMrResumeRange(reinterpret_cast<void*>(ch->va_base), ch->size) != VCOMM_SUCCESS) {
      return -7;
    }
  }

  if (needStreamSync && rStream) {
    cudaStreamSynchronize(rStream);
  }
  double dt = nowUs() - t0;
  bit->second.last_resume_us = dt;
  if (outRestoredBytes) *outRestoredBytes = restored;
  if (outElapsedUs) *outElapsedUs = dt;
  return 0;
}

// Phase 2 of Resume (after intra-group barrier): re-import intra-node peer FDs at exact original peer VAs
int vcomm_deepep_resume_peers(int bufferId) {
  EpBypassGuard guard;
  std::vector<EpPeerImport> todo;
  int cudaDev = 0;
  {
    std::lock_guard<std::mutex> lk(g_epMtx);
    auto bit = g_epBuffers.find(bufferId);
    if (bit == g_epBuffers.end()) return -1;
    cudaDev = bit->second.cuda_dev;
    for (const auto& pi : g_epPeerImports) {
      if (pi.buffer_id == bufferId && pi.unmapped && pi.alloc_uid != 0) {
        todo.push_back(pi);
      }
    }
  }
  if (todo.empty()) {
    std::lock_guard<std::mutex> lk(g_epMtx);
    auto bit = g_epBuffers.find(bufferId);
    if (bit != g_epBuffers.end()) bit->second.paused = false;
    return 0;
  }

  // 1. Prefetch POSIX FDs from all intra-node peer PIDs in parallel (avoids 7x serial UDS round-trips
  //    and prevents 8 ranks from hammering the same peer's accept thread in lockstep).
  const int myPid = (int)getpid();
  std::vector<int> recvFds(todo.size(), -1);
  std::unordered_map<int, std::vector<size_t>> byPeerPid;
  for (size_t i = 0; i < todo.size(); i++) {
    if (todo[i].owner_pid != myPid) {
      byPeerPid[todo[i].owner_pid].push_back(i);
    }
  }
  const bool parallelUds = vcommEnvOptEnabled("VCOMM_POOL_OPT_BATCH", true);
  if (parallelUds && byPeerPid.size() > 1) {
    std::vector<std::pair<int, std::vector<size_t>>> groups(byPeerPid.begin(), byPeerPid.end());
    std::sort(groups.begin(), groups.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    size_t rot = (size_t)(myPid > 0 ? myPid : 0) % groups.size();
    std::rotate(groups.begin(), groups.begin() + rot, groups.end());

    std::atomic<int> fdErr{0};
    std::vector<std::thread> ths;
    ths.reserve(groups.size());
    for (size_t g = 0; g < groups.size(); g++) {
      ths.emplace_back([&, g]() {
        EpBypassGuard thGuard;
        for (size_t idx : groups[g].second) {
          int fd = requestFdFromPeerUds(todo[idx].owner_pid, todo[idx].alloc_uid);
          if (fd < 0) {
            fdErr.store(1, std::memory_order_relaxed);
            break;
          }
          recvFds[idx] = fd;
        }
      });
    }
    for (auto& t : ths) t.join();
    if (fdErr.load(std::memory_order_relaxed) != 0) {
      for (int fd : recvFds) {
        if (fd >= 0) close(fd);
      }
      return -3;
    }
  } else {
    for (auto& kv : byPeerPid) {
      for (size_t idx : kv.second) {
        int fd = requestFdFromPeerUds(todo[idx].owner_pid, todo[idx].alloc_uid);
        if (fd < 0) {
          for (int ofd : recvFds) {
            if (ofd >= 0) close(ofd);
          }
          return -3;
        }
        recvFds[idx] = fd;
      }
    }
  }

  auto closeRemainingFds = [&]() {
    for (int& fd : recvFds) {
      if (fd >= 0) {
        close(fd);
        fd = -1;
      }
    }
  };

  // 2. Import & map VAs serially on this GPU (avoids per-GPU NVIDIA RM lock self-contention)
  cudaSetDevice(cudaDev);
  for (size_t i = 0; i < todo.size(); i++) {
    const auto& pi = todo[i];
    CUmemGenericAllocationHandle impH = 0;
    if (pi.owner_pid == myPid) {
      std::lock_guard<std::mutex> lk(g_epMtx);
      auto eit = g_epExports.find(pi.alloc_uid);
      if (eit == g_epExports.end() ||
          cuMemRetainAllocationHandle(&impH, reinterpret_cast<void*>(eit->second.local_va)) != CUDA_SUCCESS) {
        closeRemainingFds();
        return -2;
      }
    } else {
      int recvFd = recvFds[i];
      recvFds[i] = -1;
      CUresult cr = cuMemImportFromShareableHandle(&impH, (void*)(uintptr_t)recvFd,
                                                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
      close(recvFd);
      if (cr != CUDA_SUCCESS) {
        closeRemainingFds();
        return -4;
      }
    }
    if (cuMemMap(pi.peer_va, pi.aligned_size, pi.map_offset, impH, 0) != CUDA_SUCCESS) {
      cuMemRelease(impH);
      closeRemainingFds();
      return -5;
    }
    setLocalAndPeerAccess(pi.peer_va, pi.aligned_size, pi.cuda_dev);
    cuMemRelease(impH);
  }

  {
    std::lock_guard<std::mutex> lk(g_epMtx);
    for (auto& pi : g_epPeerImports) {
      if (pi.buffer_id == bufferId) pi.unmapped = false;
    }
    auto bit = g_epBuffers.find(bufferId);
    if (bit != g_epBuffers.end()) bit->second.paused = false;
  }
  return 0;
}

int vcomm_deepep_get_buffer_stats(int bufferId, uint64_t* outLocalBytes, uint64_t* outNvshmemBytes,
                                  uint64_t* outPeerBytes, int* outIsPaused) {
  std::lock_guard<std::mutex> lk(g_epMtx);
  uint64_t locB = 0, nvB = 0, peerB = 0;
  for (const auto& ent : g_epLocalAllocs) {
    if (ent->buffer_id == bufferId) locB += ent->aligned_size;
  }
  for (const auto& ch : g_epNvshmemChunks) {
    if (ch->buffer_id == bufferId) nvB += ch->size;
  }
  for (const auto& pi : g_epPeerImports) {
    if (pi.buffer_id == bufferId) peerB += pi.aligned_size;
  }
  int paused = 0;
  auto bit = g_epBuffers.find(bufferId);
  if (bit != g_epBuffers.end() && bit->second.paused) paused = 1;
  if (outLocalBytes) *outLocalBytes = locB;
  if (outNvshmemBytes) *outNvshmemBytes = nvB;
  if (outPeerBytes) *outPeerBytes = peerB;
  if (outIsPaused) *outIsPaused = paused;
  return 0;
}

} // extern "C"
