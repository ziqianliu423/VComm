/*************************************************************************
 * VComm ProcessGroupNCCL Zero-Recompile Interceptor (libvcomm_pg_hook.so)
 *
 * Preload before libnccl.so.2.32.7 to transparently track all ncclComm_t
 * communicators created by PyTorch ProcessGroupNCCL / Megatron-LM / veRL
 * / slime and expose batched Suspend/Resume (with optional worldComm
 * single-RTT barrier) directly to Python without recompiling PyTorch.
 *
 * Usage:
 *   LD_PRELOAD="/path/to/libvcomm_pg_hook.so:/path/to/libnccl.so.2.32.7" \
 *     python3 your_rl_trainer.py
 *************************************************************************/

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

struct CommRecord {
  ncclComm_t comm = nullptr;
  int cudaDev = -1;
  int nRanks = 0;
  int rank = -1;
  uint64_t seq = 0;
  bool suspended = false;
};

static std::mutex g_regMtx;
static std::unordered_map<ncclComm_t, CommRecord> g_comms;
static std::atomic<uint64_t> g_seqCounter{1};
static ncclComm_t g_explicitWorldComm = nullptr;
static thread_local int g_hookDepth = 0;

struct HookGuard {
  HookGuard() { g_hookDepth++; }
  ~HookGuard() { g_hookDepth--; }
};

template <typename Fn>
static Fn resolveNcclSym(const char* name) {
  void* sym = dlsym(RTLD_NEXT, name);
  if (!sym) {
    sym = dlsym(RTLD_DEFAULT, name);
  }
  if (!sym) {
    // Try already-loaded libnccl.so.2 if hook was loaded via ctypes instead of LD_PRELOAD
    void* h = dlopen("libnccl.so.2", RTLD_NOLOAD | RTLD_NOW);
    if (!h) h = dlopen("libnccl.so", RTLD_NOLOAD | RTLD_NOW);
    if (h) {
      sym = dlsym(h, name);
      dlclose(h);
    }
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
  g_comms[comm] = rec;
}

static void registerComm(ncclComm_t comm, int knownDev, int knownNRanks, int knownRank) {
  if (!comm) return;
  int dev = knownDev;
  int nr = knownNRanks;
  int rk = knownRank;
  if (dev < 0) {
    cudaGetDevice(&dev);
  }
  std::lock_guard<std::mutex> lk(g_regMtx);
  recordCommLocked(comm, dev, nr, rk);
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

// Pick superset worldComm on `deviceId`: explicit worldComm if valid on device,
// else the oldest communicator with maximum nRanks (strictly > 1).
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
    if (deviceId >= 0 && rec.cudaDev != deviceId) continue;
    if (rec.nRanks > bestNRanks || (rec.nRanks == bestNRanks && rec.seq < bestSeq)) {
      bestNRanks = rec.nRanks;
      bestSeq = rec.seq;
      best = rec.comm;
    }
  }
  // Only use worldComm if it covers at least as many ranks as every comm in `batch`
  for (ncclComm_t c : batch) {
    auto it = g_comms.find(c);
    if (it != g_comms.end() && it->second.nRanks > bestNRanks) {
      return nullptr;
    }
  }
  return (bestNRanks > 1) ? best : nullptr;
}

} // namespace

extern "C" {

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
// Python / C-ABI Control Plane for ProcessGroupNCCL / veRL / slime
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
  auto fnWithWorld = resolveNcclSym<FnCommSuspendBatchWithWorld>("ncclCommSuspendBatchWithWorld");
  auto fnBatch = resolveNcclSym<FnCommSuspendBatch>("ncclCommSuspendBatch");
  if (!fnWithWorld && !fnBatch) return (int)ncclInternalError;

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
  } else {
    ret = fnBatch(batch.data(), (int)batch.size(), flags);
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
  auto fnWithWorld = resolveNcclSym<FnCommResumeBatchWithWorld>("ncclCommResumeBatchWithWorld");
  auto fnBatch = resolveNcclSym<FnCommResumeBatch>("ncclCommResumeBatch");
  if (!fnWithWorld && !fnBatch) return (int)ncclInternalError;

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
  } else {
    ret = fnBatch(batch.data(), (int)batch.size());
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

} // extern "C"
