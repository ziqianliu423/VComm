/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "alloc.h"
#include "checks.h"
#include "argcheck.h"
#include "cudawrap.h"
#include "debug.h"
#include "bootstrap.h"
#include "proxy.h"
#include "transport.h"
#include "nvtx.h"
#include "param.h"
#include "group.h"
#include "enqueue.h"
#include "compiler.h"
#include "mem_pack.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <string.h>
#include <stdlib.h>
#include <mutex>
#include <thread>
#include <vector>
#include <algorithm>

// Internal parameter to disable memory manager for testing
NCCL_PARAM(MemManagerDisable, "DISABLE_MEM_MANAGER", 0);
// Enable VComm coalesced GPU pack/unpack & persistent host staging arena (default=1)
NCCL_PARAM(VCommArenaEnable, "VCOMM_ARENA_ENABLE", 1);
// Enable VComm NET/IB GPUDirect RDMA zero-copy MR suspend/resume (default=1)
NCCL_PARAM(VCommNetOffloadEnable, "VCOMM_NET_OFFLOAD_ENABLE", 1);
// Enable VComm contiguous VA SuperSlab + Umbrella DMA-BUF MR + Parallel VMM (default=1)
NCCL_PARAM(VCommSuperSlabEnable, "VCOMM_SUPERSLAB_ENABLE", 1);

namespace {

static constexpr size_t VCOMM_MAX_CUDA_DEVS = 16;
static constexpr size_t VCOMM_ARENA_MIN_SLAB = 256 * 1024;           // 256 KB minimum host arena block
static constexpr size_t VCOMM_ARENA_ALIGN = 65536;                   // 64 KB block alignment
static constexpr size_t VCOMM_PACK_SLICE_BYTES = 16 * 1024;          // 16 KB per GPU CTA work slice
static constexpr size_t VCOMM_PACK_KERNEL_THRESHOLD = 256 * 1024;    // <= 256 KB uses coalesced kernel
static constexpr size_t VCOMM_COMM_VA_SLAB_CAP = 2ULL << 30;         // 2 GiB contiguous VA slab per comm (0 HBM!)
static constexpr size_t VCOMM_MAX_SUPERSLAB_BYTES = 2ULL << 30;      // <= 2 GiB per physical SuperSlab

struct VCommArenaSlot {
  void* hostPtr;
  void* devPtr;
  size_t capacity;
  bool inUse;
};

struct VCommDeviceStagingPool {
  std::mutex mtx;
  bool streamInitialized = false;
  cudaStream_t packStream = nullptr;
  struct ncclMemPackSlice* slicesHost = nullptr;
  struct ncclMemPackSlice* slicesDev = nullptr;
  int slicesCap = 0;
  size_t totalPooledBytes = 0;
  std::vector<VCommArenaSlot> slots;

  ncclResult_t ensureResourcesLocked(int cudaDev, int minSlices) {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    ncclResult_t ret = ncclSuccess;

    if (!streamInitialized) {
      CUDACHECKGOTO(cudaSetDevice(cudaDev), ret, finish);
      CUDACHECKGOTO(cudaStreamCreateWithFlags(&packStream, cudaStreamNonBlocking), ret, finish);
      streamInitialized = true;
    }

    if (minSlices > slicesCap) {
      int newCap = slicesCap == 0 ? 4096 : slicesCap;
      while (newCap < minSlices) newCap *= 2;
      CUDACHECKGOTO(cudaSetDevice(cudaDev), ret, finish);
      if (slicesHost != nullptr) {
        CUDACHECKGOTO(cudaFreeHost(slicesHost), ret, finish);
        slicesHost = nullptr;
        slicesDev = nullptr;
      }
      CUDACHECKGOTO(cudaHostAlloc((void**)&slicesHost, newCap * sizeof(struct ncclMemPackSlice),
                                  cudaHostAllocMapped | cudaHostAllocPortable),
                    ret, finish);
      CUDACHECKGOTO(cudaHostGetDevicePointer((void**)&slicesDev, slicesHost, 0), ret, finish);
      slicesCap = newCap;
    }

  finish:
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    return ret;
  }

  ncclResult_t acquireSlot(int cudaDev, size_t neededBytes, int* outSlotIdx, void** outHostPtr, void** outDevPtr) {
    if (neededBytes == 0) {
      *outSlotIdx = -1;
      *outHostPtr = nullptr;
      *outDevPtr = nullptr;
      return ncclSuccess;
    }
    size_t allocCap = std::max(neededBytes, VCOMM_ARENA_MIN_SLAB);
    ALIGN_SIZE(allocCap, VCOMM_ARENA_ALIGN);

    std::lock_guard<std::mutex> lk(mtx);
    int bestIdx = -1;
    for (size_t i = 0; i < slots.size(); i++) {
      if (!slots[i].inUse && slots[i].capacity >= allocCap) {
        if (bestIdx == -1 || slots[i].capacity < slots[bestIdx].capacity) {
          bestIdx = (int)i;
        }
      }
    }
    if (bestIdx >= 0) {
      slots[bestIdx].inUse = true;
      *outSlotIdx = bestIdx;
      *outHostPtr = slots[bestIdx].hostPtr;
      *outDevPtr = slots[bestIdx].devPtr;
      return ncclSuccess;
    }

    int reuseIdx = -1;
    for (size_t i = 0; i < slots.size(); i++) {
      if (!slots[i].inUse) {
        reuseIdx = (int)i;
        break;
      }
    }

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    ncclResult_t ret = ncclSuccess;
    void* newHost = nullptr;
    void* newDev = nullptr;

    CUDACHECKGOTO(cudaSetDevice(cudaDev), ret, finish);
    if (reuseIdx >= 0 && slots[reuseIdx].hostPtr != nullptr) {
      totalPooledBytes -= slots[reuseIdx].capacity;
      CUDACHECKGOTO(cudaFreeHost(slots[reuseIdx].hostPtr), ret, finish);
      slots[reuseIdx].hostPtr = nullptr;
      slots[reuseIdx].devPtr = nullptr;
      slots[reuseIdx].capacity = 0;
    }

    CUDACHECKGOTO(cudaHostAlloc(&newHost, allocCap, cudaHostAllocMapped | cudaHostAllocPortable), ret, finish);
    CUDACHECKGOTO(cudaHostGetDevicePointer(&newDev, newHost, 0), ret, finish);
    totalPooledBytes += allocCap;

    if (reuseIdx >= 0) {
      slots[reuseIdx].hostPtr = newHost;
      slots[reuseIdx].devPtr = newDev;
      slots[reuseIdx].capacity = allocCap;
      slots[reuseIdx].inUse = true;
      *outSlotIdx = reuseIdx;
    } else {
      VCommArenaSlot s;
      s.hostPtr = newHost;
      s.devPtr = newDev;
      s.capacity = allocCap;
      s.inUse = true;
      slots.push_back(s);
      *outSlotIdx = (int)slots.size() - 1;
    }
    *outHostPtr = newHost;
    *outDevPtr = newDev;

  finish:
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    return ret;
  }

  void releaseSlot(int slotIdx) {
    if (slotIdx < 0) return;
    std::lock_guard<std::mutex> lk(mtx);
    if ((size_t)slotIdx < slots.size()) {
      slots[slotIdx].inUse = false;
    }
  }

  size_t getPooledBytes() {
    std::lock_guard<std::mutex> lk(mtx);
    return totalPooledBytes;
  }
};

static VCommDeviceStagingPool gVCommStagingPools[VCOMM_MAX_CUDA_DEVS];

static inline VCommDeviceStagingPool& getStagingPool(int cudaDev) {
  int idx = (cudaDev >= 0 && (size_t)cudaDev < VCOMM_MAX_CUDA_DEVS) ? cudaDev : 0;
  return gVCommStagingPools[idx];
}

struct PendingProxyMrRpc {
  struct ncclComm* comm;
  struct ncclConnector* connector;
  void* opId;
};

static ncclResult_t ncclVCommDrainProxyProgress(struct ncclComm** comms, int nComms) {
  for (int k = 0; k < nComms; k++) {
    struct ncclComm* comm = comms[k];
    if (comm && comm->proxyState) {
      while (COMPILER_ATOMIC_LOAD(&comm->proxyState->progressState.active, std::memory_order_acquire) != nullptr) {
        std::this_thread::yield();
      }
    }
  }
  return ncclSuccess;
}

static void ncclVCommDropTempUmbrellaMrs(struct ncclComm* comm) {
  if (comm == nullptr || comm->memManager == nullptr || comm->proxyState == nullptr ||
      comm->proxyState->ncclNet == nullptr) {
    return;
  }
  ncclMemManager* mgr = comm->memManager;
  for (int i = 0; i < mgr->numTempUmbrellaMrs; i++) {
    if (mgr->tempUmbrellaMrs[i].mhandle != nullptr) {
      (void)comm->proxyState->ncclNet->deregMr(mgr->tempUmbrellaMrs[i].netComm, mgr->tempUmbrellaMrs[i].mhandle);
      mgr->tempUmbrellaMrs[i].mhandle = nullptr;
    }
  }
  mgr->numTempUmbrellaMrs = 0;
}

// Fast zero-socket in-process MR suspend/resume (with fallback to async proxy RPC for cross-process proxies)
static ncclResult_t ncclVCommProxyMrBatchRpc(struct ncclComm** comms, int nComms, int msgType) {
  if (!ncclParamVCommNetOffloadEnable() || !ncclCuMemEnable()) return ncclSuccess;

  const bool fastDirect = (ncclParamVCommArenaEnable() != 0);
  std::vector<PendingProxyMrRpc> pending;
  std::vector<struct ncclProxyConnection*> seenConns;
  seenConns.reserve((size_t)nComms * 64);

  for (int k = 0; k < nComms; k++) {
    struct ncclComm* comm = comms[k];
    if (comm == nullptr || comm->proxyState == nullptr) continue;
    if (msgType == ncclProxyMsgResumeMr && comm->memManager != nullptr) {
      comm->memManager->numTempUmbrellaMrs = 0;
    }

    for (int c = 0; c < MAXCHANNELS; c++) {
      struct ncclChannel* ch = &comm->channels[c];
      if (ch->peers == nullptr) continue;
      for (int r = 0; r <= comm->nRanks; r++) {
        struct ncclChannelPeer* peer = ch->peers[r];
        if (peer == nullptr) continue;
        for (int dir = 0; dir < 2; dir++) {
          struct ncclConnector* conns = (dir == 0) ? peer->send : peer->recv;
          struct ncclTransportComm* targetTcomm = (dir == 0) ? &netTransport.send : &netTransport.recv;
          for (int ci = 0; ci < NCCL_MAX_CONNS; ci++) {
            struct ncclConnector* conn = &conns[ci];
            if (!conn->connected || conn->transportComm != targetTcomm || !conn->proxyConn.initialized ||
                conn->proxyConn.connection == nullptr) {
              continue;
            }
            struct ncclProxyConnection* pconn = conn->proxyConn.connection;
            if (std::find(seenConns.begin(), seenConns.end(), pconn) != seenConns.end()) {
              continue;
            }
            seenConns.push_back(pconn);

            // Fast path: direct in-process call (eliminates 500+ loopback TCP socket RPCs!)
            if (fastDirect && conn->proxyConn.sameProcess && pconn->tcomm != nullptr) {
              int done = 0;
              ncclResult_t dRes = ncclSuccess;
              if (msgType == ncclProxyMsgSuspendMr && pconn->tcomm->proxySuspendMr != nullptr) {
                dRes = pconn->tcomm->proxySuspendMr(pconn, comm->proxyState, &done);
              } else if (msgType == ncclProxyMsgResumeMr && pconn->tcomm->proxyResumeMr != nullptr) {
                dRes = pconn->tcomm->proxyResumeMr(pconn, comm->proxyState, &done);
                if (dRes == ncclSuccess && pconn->netDeviceHandle) {
                  for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
                    conn->conn.mhandles[p] = pconn->mhandles[p];
                  }
                }
              }
              if (dRes != ncclSuccess) {
                ncclVCommDropTempUmbrellaMrs(comm);
                return dRes;
              }
              continue;
            }

            // Fallback path: async socket RPC
            PendingProxyMrRpc item;
            item.comm = comm;
            item.connector = conn;
            item.opId = (void*)((uintptr_t)conn ^ ((uintptr_t)msgType << 48));
            ncclResult_t ret = ncclProxyCallAsync(comm, &conn->proxyConn, msgType, nullptr, 0, 0, item.opId);
            if (ret != ncclSuccess) {
              for (size_t j = 0; j < pending.size(); j++) {
                ncclResult_t dummy;
                do {
                  dummy = ncclPollProxyResponse(pending[j].comm, &pending[j].connector->proxyConn, nullptr,
                                                pending[j].opId);
                } while (dummy == ncclInProgress);
              }
              ncclVCommDropTempUmbrellaMrs(comm);
              return ret;
            }
            pending.push_back(item);
          }
        }
      }
    }

    if (msgType == ncclProxyMsgResumeMr && pending.empty()) {
      // All connections of `comm` were handled synchronously in-process; drop extra +1 Umbrella MR ref now!
      ncclVCommDropTempUmbrellaMrs(comm);
    }
  }

  if (!pending.empty()) {
    std::vector<bool> doneFlags(pending.size(), false);
    size_t completed = 0;
    ncclResult_t firstErr = ncclSuccess;
    while (completed < pending.size()) {
      bool progressed = false;
      for (size_t i = 0; i < pending.size(); i++) {
        if (doneFlags[i]) continue;
        ncclResult_t res =
          ncclPollProxyResponse(pending[i].comm, &pending[i].connector->proxyConn, nullptr, pending[i].opId);
        if (res != ncclInProgress) {
          doneFlags[i] = true;
          completed++;
          progressed = true;
          if (res != ncclSuccess && firstErr == ncclSuccess) {
            firstErr = res;
          } else if (res == ncclSuccess && msgType == ncclProxyMsgResumeMr) {
            struct ncclConnector* conn = pending[i].connector;
            if (conn->proxyConn.sameProcess && conn->proxyConn.connection &&
                conn->proxyConn.connection->netDeviceHandle) {
              for (int p = 0; p < NCCL_NUM_PROTOCOLS; p++) {
                conn->conn.mhandles[p] = conn->proxyConn.connection->mhandles[p];
              }
            }
          }
        }
      }
      if (!progressed && completed < pending.size()) {
        std::this_thread::yield();
      }
    }
    if (msgType == ncclProxyMsgResumeMr) {
      for (int k = 0; k < nComms; k++) ncclVCommDropTempUmbrellaMrs(comms[k]);
    }
    return firstErr;
  }

  return ncclSuccess;
}

static bool commNeedsIntraNodeP2pExchange(struct ncclComm* comm) {
  if (comm == nullptr || comm->memManager == nullptr) return false;
  for (ncclDynMemEntry* e = comm->memManager->entries; e != nullptr; e = e->next) {
    if (e->isImportedFromPeer) return true;
    if (e->desc.local.numExportedPeers > 0) return true;
  }
  return false;
}

// Strict physical peer-set equivalence check across two communicators.
// Avoids false positives on orthogonal subgroups with equal size (e.g. TP=4 vs DP=4 on 64 GPUs).
static bool commPeerSetEquals(struct ncclComm* a, struct ncclComm* b) {
  if (a == b) return true;
  if (a == nullptr || b == nullptr) return false;
  if (a->nRanks != b->nRanks || a->rank != b->rank) return false;
  if (!a->peerInfoValid || !b->peerInfoValid || a->peerInfo == nullptr || b->peerInfo == nullptr) {
    return false;
  }
  for (int r = 0; r < a->nRanks; r++) {
    if (a->peerInfo[r].hostHash != b->peerInfo[r].hostHash ||
        a->peerInfo[r].pidHash != b->peerInfo[r].pidHash ||
        a->peerInfo[r].cudaDev != b->peerInfo[r].cudaDev) {
      return false;
    }
  }
  return true;
}

// Deadlock-free O(1)-RTT batch barrier across arbitrary homogeneous OR heterogeneous orthogonal subgroups.
// 1. If `worldComm != nullptr`, collapses all subgroups into 1 global world barrier.
// 2. Otherwise deduplicates identical peer sets deterministically via min(commHash), then executes
//    all distinct orthogonal subgroup barriers concurrently across threads (zero deadlock even if
//    ranks pass `comms[]` in different orders!).
static ncclResult_t ncclVCommBatchBarrier(struct ncclComm** comms, int nComms, struct ncclComm* worldComm, int tag) {
  if (nComms <= 0) return ncclSuccess;

  if (worldComm != nullptr && worldComm->bootstrap != nullptr) {
    return bootstrapBarrier(worldComm->bootstrap, worldComm->rank, worldComm->nRanks, tag);
  }

  // Group communicators by exact physical peer-set equivalence and pick canonical min(commHash) per class
  std::vector<struct ncclComm*> canonComms;
  canonComms.reserve((size_t)nComms);
  for (int k = 0; k < nComms; k++) {
    struct ncclComm* c = comms[k];
    if (c == nullptr || c->bootstrap == nullptr) continue;
    int matched = -1;
    for (size_t i = 0; i < canonComms.size(); i++) {
      if (commPeerSetEquals(canonComms[i], c)) {
        matched = (int)i;
        break;
      }
    }
    if (matched >= 0) {
      if (c->commHash < canonComms[matched]->commHash) {
        canonComms[matched] = c;
      }
    } else {
      canonComms.push_back(c);
    }
  }

  if (canonComms.empty()) return ncclSuccess;
  if (canonComms.size() == 1) {
    return bootstrapBarrier(canonComms[0]->bootstrap, canonComms[0]->rank, canonComms[0]->nRanks, tag);
  }

  // Execute all distinct orthogonal subgroup barriers concurrently -> deadlock-free + 1 RTT!
  std::vector<ncclResult_t> results(canonComms.size(), ncclSuccess);
  std::vector<std::thread> threads;
  threads.reserve(canonComms.size());
  for (size_t i = 0; i < canonComms.size(); i++) {
    threads.emplace_back([&, i]() {
      struct ncclComm* c = canonComms[i];
      results[i] = bootstrapBarrier(c->bootstrap, c->rank, c->nRanks, tag);
    });
  }
  for (auto& th : threads) th.join();
  for (size_t i = 0; i < results.size(); i++) {
    if (results[i] != ncclSuccess) return results[i];
  }
  return ncclSuccess;
}

} // namespace

// =========================================================================
// VComm SuperSlab & Umbrella MR Helpers
// =========================================================================
ncclResult_t ncclVCommReserveCommSlabVa(struct ncclMemManager* manager, size_t size, size_t granularity,
                                        void** outPtr) {
  *outPtr = nullptr;
  if (manager == nullptr || size == 0) return ncclSuccess;
  if (!ncclParamVCommArenaEnable() || !ncclParamVCommSuperSlabEnable()) return ncclSuccess;
  if (size > VCOMM_COMM_VA_SLAB_CAP) return ncclSuccess;

  std::lock_guard<std::mutex> lock(manager->lock);
  if (manager->vaSlabBase == 0) {
    size_t slabAlign = std::max<size_t>(granularity, 2ULL * 1024 * 1024);
    CUdeviceptr base = 0;
    CUresult rc = CUPFN(cuMemAddressReserve(&base, VCOMM_COMM_VA_SLAB_CAP, slabAlign, 0, 0));
    if (rc != CUDA_SUCCESS || base == 0) {
      return ncclSuccess; // Graceful fallback to standalone cuMemAddressReserve
    }
    manager->vaSlabBase = base;
    manager->vaSlabCap = VCOMM_COMM_VA_SLAB_CAP;
    manager->vaSlabOffset = 0;
  }

  size_t off = manager->vaSlabOffset;
  ALIGN_SIZE(off, granularity);
  if (off + size > manager->vaSlabCap) {
    return ncclSuccess; // Slab full -> fallback to standalone cuMemAddressReserve
  }
  *outPtr = (void*)((char*)manager->vaSlabBase + off);
  manager->vaSlabOffset = off + size;
  return ncclSuccess;
}

bool ncclVCommQuerySuperSlab(struct ncclMemManager* manager, const void* ptr, size_t size, void** outSlabBase,
                             size_t* outSlabBytes) {
  if (manager == nullptr || ptr == nullptr || size == 0 || manager->numSuperSlabs <= 0) return false;
  uintptr_t addr = (uintptr_t)ptr;
  uintptr_t end = addr + size;
  for (int i = 0; i < manager->numSuperSlabs; i++) {
    uintptr_t sBase = (uintptr_t)manager->superSlabs[i].vaBase;
    uintptr_t sEnd = sBase + manager->superSlabs[i].bytes;
    if (addr >= sBase && end <= sEnd) {
      *outSlabBase = (void*)sBase;
      *outSlabBytes = manager->superSlabs[i].bytes;
      return true;
    }
  }
  return false;
}

bool ncclVCommHasUmbrellaMr(struct ncclMemManager* manager, int netDev, const void* slabBase) {
  if (manager == nullptr) return false;
  for (int i = 0; i < manager->numTempUmbrellaMrs; i++) {
    if (manager->tempUmbrellaMrs[i].netDev == netDev && manager->tempUmbrellaMrs[i].slabBase == slabBase) {
      return true;
    }
  }
  return false;
}

void ncclVCommRecordUmbrellaMr(struct ncclMemManager* manager, int netDev, void* slabBase, void* netComm,
                               void* mhandle) {
  if (manager == nullptr || mhandle == nullptr) return;
  if (manager->numTempUmbrellaMrs < NCCL_VCOMM_MAX_UMBRELLA_MRS) {
    int idx = manager->numTempUmbrellaMrs++;
    manager->tempUmbrellaMrs[idx].netDev = netDev;
    manager->tempUmbrellaMrs[idx].slabBase = slabBase;
    manager->tempUmbrellaMrs[idx].netComm = netComm;
    manager->tempUmbrellaMrs[idx].mhandle = mhandle;
  }
}

// Initialize memory manager
ncclResult_t ncclMemManagerInit(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;

  ncclMemManager* mgr;
  NCCLCHECK(ncclCalloc(&mgr, 1));
  new (&mgr->lock) std::mutex();

  mgr->entries = nullptr;
  mgr->numEntries = 0;
  mgr->released = 0;
  mgr->refCount = 1;
  mgr->totalPersist = 0;
  mgr->totalPersistImported = 0;
  mgr->totalScratch = 0;
  mgr->totalScratchImported = 0;
  mgr->totalOffload = 0;
  mgr->totalOffloadImported = 0;
  mgr->totalOffloadPayload = 0;
  mgr->cpuBackupUsage = 0;
  mgr->activeArenaSlot = -1;
  mgr->vaSlabBase = 0;
  mgr->vaSlabCap = 0;
  mgr->vaSlabOffset = 0;
  mgr->numSuperSlabs = 0;
  mgr->numTempUmbrellaMrs = 0;
  mgr->commCudaDev = comm->cudaDev;

  COMPILER_ATOMIC_STORE(&mgr->initialized, 1, std::memory_order_release);

  comm->memManager = mgr;

  INFO(NCCL_ALLOC, "MemManager: Initialized for device %d", comm->cudaDev);
  return ncclSuccess;
}

// Destroy memory manager and free all resources
ncclResult_t ncclMemManagerDestroy(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclSuccess;

  ncclMemManager* mgr = comm->memManager;

  if (!COMPILER_ATOMIC_LOAD(&mgr->initialized, std::memory_order_acquire)) {
    comm->memManager = nullptr;
    return ncclSuccess;
  }

  int refCount = ncclAtomicRefCountDecrement(&mgr->refCount);
  if (refCount > 0) {
    INFO(NCCL_ALLOC, "MemManager: Decremented refCount to %d", refCount);
    comm->memManager = nullptr;
    return ncclSuccess;
  }

  INFO(NCCL_ALLOC, "MemManager: Destroying (refCount=0)");
  COMPILER_ATOMIC_STORE(&mgr->initialized, 0, std::memory_order_release);

  ncclVCommDropTempUmbrellaMrs(comm);

  if (mgr->activeArenaSlot >= 0) {
    getStagingPool(mgr->commCudaDev).releaseSlot(mgr->activeArenaSlot);
    mgr->activeArenaSlot = -1;
  }

  // Unmap and release any active coalesced SuperSlabs owned by this manager
  for (int i = 0; i < mgr->numSuperSlabs; i++) {
    if (mgr->superSlabs[i].bytes > 0) {
      CUCHECKIGNORE(cuMemUnmap(mgr->superSlabs[i].vaBase, mgr->superSlabs[i].bytes));
    }
    if (mgr->superSlabs[i].handle != 0) {
      CUCHECKIGNORE(cuMemRelease(mgr->superSlabs[i].handle));
    }
    mgr->superSlabs[i] = {};
  }
  mgr->numSuperSlabs = 0;

  ncclDynMemEntry* entry = mgr->entries;
  while (entry != nullptr) {
    ncclDynMemEntry* next = entry->next;

    if (entry->cpuBackup != nullptr && !entry->cpuBackupFromArena) {
      ncclCudaHostFree(entry->cpuBackup);
    }

    if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
        entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
      free(entry->desc.local.exportedPeerRanks);
    }

    free(entry);
    entry = next;
  }

  mgr->entries = nullptr;
  mgr->numEntries = 0;

  if (mgr->vaSlabBase != 0 && mgr->vaSlabCap > 0) {
    CUCHECKIGNORE(cuMemAddressFree(mgr->vaSlabBase, mgr->vaSlabCap));
    mgr->vaSlabBase = 0;
    mgr->vaSlabCap = 0;
    mgr->vaSlabOffset = 0;
  }

  mgr->lock.~mutex();
  free(mgr);
  comm->memManager = nullptr;

  INFO(NCCL_ALLOC, "MemManager: Destroyed");
  return ncclSuccess;
}

// Internal helper to create and track memory entry
static ncclResult_t ncclMemTrackInternal(struct ncclMemManager* manager, void* ptr, size_t size, size_t payloadSize,
                                         CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                         ncclMemType_t memType, bool isImportedFromPeer, int ownerRank, int ownerDev,
                                         void* ownerPtr) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot track allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  if (memType == ncclMemPersist) {
    if (isImportedFromPeer) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalPersistImported, size, std::memory_order_relaxed);
      TRACE(NCCL_ALLOC, "MemManager: Track Persistent Import ptr=%p size=%zu from rank=%d", ptr, size, ownerRank);
    } else {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalPersist, size, std::memory_order_relaxed);
      TRACE(NCCL_ALLOC, "MemManager: Track Persistent ptr=%p size=%zu dev=%d", ptr, size, manager->commCudaDev);
    }
    return ncclSuccess;
  }

  size_t effectivePayload = (payloadSize == 0 || payloadSize > size) ? size : payloadSize;
  ALIGN_SIZE(effectivePayload, 16);
  if (effectivePayload > size) effectivePayload = size;

  ncclDynMemEntry* entry = (ncclDynMemEntry*)malloc(sizeof(ncclDynMemEntry));
  if (entry == nullptr) {
    WARN("MemManager: Failed to allocate memory entry");
    return ncclSystemError;
  }

  memset(entry, 0, sizeof(ncclDynMemEntry));
  entry->ptr = ptr;
  entry->size = size;
  entry->payloadSize = effectivePayload;
  entry->handle = handle;
  entry->handleType = handleType;
  entry->memType = memType;
  entry->state = ncclDynMemStateActive;
  entry->cudaDev = manager->commCudaDev;
  entry->cpuBackup = nullptr;
  entry->cpuBackupFromArena = false;
  entry->coveredBySuperSlab = false;
  entry->isImportedFromPeer = isImportedFromPeer;

  if (isImportedFromPeer) {
    entry->desc.imported.ownerRank = ownerRank;
    entry->desc.imported.ownerDev = ownerDev;
    entry->desc.imported.ownerPtr = ownerPtr;
    entry->fromCommSlab = false;
  } else {
    if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      entry->desc.local.shareableHandle.fd = -1;
    }
    entry->desc.local.shareableHandleValid = false;
    entry->desc.local.numExportedPeers = 0;
    entry->desc.local.exportedPeersCapacity = 0;
    entry->desc.local.exportedPeerRanks = nullptr;
  }

  {
    std::lock_guard<std::mutex> lock(manager->lock);
    if (!isImportedFromPeer && manager->vaSlabBase != 0 &&
        (uintptr_t)ptr >= (uintptr_t)manager->vaSlabBase &&
        (uintptr_t)ptr + size <= (uintptr_t)manager->vaSlabBase + manager->vaSlabCap) {
      entry->fromCommSlab = true;
    }
    entry->next = manager->entries;
    manager->entries = entry;
    manager->numEntries++;
  }

  if (isImportedFromPeer) {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratchImported, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffloadImported, size, std::memory_order_relaxed);
    }
  } else {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratch, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffload, size, std::memory_order_relaxed);
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffloadPayload, effectivePayload, std::memory_order_relaxed);
    }
  }

  return ncclSuccess;
}

ncclResult_t ncclMemTrack(struct ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType, size_t payloadSize) {
  return ncclMemTrackInternal(manager, ptr, size, payloadSize, handle, handleType, memType, false, -1, -1, nullptr);
}

ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        ncclMemType_t memType, int ownerRank, int ownerDev, void* ownerPtr) {
  return ncclMemTrackInternal(manager, ptr, size, size, handle, handleType, memType, true, ownerRank, ownerDev,
                              ownerPtr);
}

ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info) {
  if (info != nullptr) {
    info->memType = ncclMemPersist;
    info->dynMemState = ncclDynMemStateActive;
    info->dynMemSize = 0;
    info->dynMemHandle = 0;
    info->fromCommSlab = false;
    info->coveredBySuperSlab = false;
  }

  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;

  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot untrack allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  bool found = false;
  size_t entrySize = 0;
  size_t entryPayload = 0;
  int numEntries COMPILER_ATTRIBUTE_UNUSED = 0;
  bool isImportedFromPeer = false;
  ncclMemType_t memType = ncclMemScratch;

  {
    std::lock_guard<std::mutex> lock(manager->lock);

    ncclDynMemEntry* prev = nullptr;
    ncclDynMemEntry* entry = manager->entries;

    while (entry != nullptr) {
      if (entry->ptr == ptr) {
        if (prev == nullptr) {
          manager->entries = entry->next;
        } else {
          prev->next = entry->next;
        }
        manager->numEntries--;

        if (entry->fromCommSlab && manager->numSuperSlabs == 0 &&
            (uintptr_t)ptr + entry->size == (uintptr_t)manager->vaSlabBase + manager->vaSlabOffset) {
          manager->vaSlabOffset -= entry->size;
        }

        if (entry->cpuBackup != nullptr) {
          if (manager->cpuBackupUsage >= entry->payloadSize) {
            manager->cpuBackupUsage -= entry->payloadSize;
          } else {
            manager->cpuBackupUsage = 0;
          }
          if (!entry->cpuBackupFromArena) {
            ncclCudaHostFree(entry->cpuBackup);
          }
        }

        if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
            entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
            entry->desc.local.shareableHandle.fd >= 0) {
          close(entry->desc.local.shareableHandle.fd);
          entry->desc.local.shareableHandle.fd = -1;
          entry->desc.local.shareableHandleValid = false;
        }

        if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
          free(entry->desc.local.exportedPeerRanks);
        }

        found = true;
        entrySize = entry->size;
        entryPayload = entry->payloadSize;
        numEntries = manager->numEntries;
        isImportedFromPeer = entry->isImportedFromPeer;
        memType = entry->memType;
        if (info != nullptr) {
          info->memType = entry->memType;
          info->dynMemState = entry->state;
          info->dynMemSize = entry->size;
          info->dynMemHandle = entry->handle;
          info->fromCommSlab = entry->fromCommSlab;
          info->coveredBySuperSlab = entry->coveredBySuperSlab;
        }

        free(entry);
        break;
      }
      prev = entry;
      entry = entry->next;
    }
  }

  if (found) {
    if (isImportedFromPeer) {
      if (memType == ncclMemScratch) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalScratchImported, entrySize, std::memory_order_relaxed);
      } else if (memType == ncclMemOffload) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalOffloadImported, entrySize, std::memory_order_relaxed);
      }
    } else {
      if (memType == ncclMemScratch) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalScratch, entrySize, std::memory_order_relaxed);
      } else if (memType == ncclMemOffload) {
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalOffload, entrySize, std::memory_order_relaxed);
        (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalOffloadPayload, entryPayload, std::memory_order_relaxed);
      }
    }
  }

  return ncclSuccess;
}

ncclResult_t ncclMemUntrackPersist(struct ncclMemManager* manager, void* ptr, size_t size) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    return ncclInternalError;
  }
  if (size > 0) {
    (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalPersist, size, std::memory_order_relaxed);
  }
  return ncclSuccess;
}

ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    return ncclInternalError;
  }
  std::lock_guard<std::mutex> lock(manager->lock);

  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr && entry->ptr != ptr) {
    entry = entry->next;
  }
  if (entry == nullptr || entry->isImportedFromPeer) return ncclInternalError;

  for (int i = 0; i < entry->desc.local.numExportedPeers; i++) {
    if (entry->desc.local.exportedPeerRanks[i] == peerRank) return ncclInternalError;
  }

  if (entry->desc.local.numExportedPeers >= entry->desc.local.exportedPeersCapacity) {
    int newCapacity = entry->desc.local.exportedPeersCapacity == 0 ? NCCL_MEM_EXPORT_PEERS_INIT :
                                                                     entry->desc.local.exportedPeersCapacity * 2;
    ncclResult_t ret =
      ncclRealloc(&entry->desc.local.exportedPeerRanks, entry->desc.local.exportedPeersCapacity, newCapacity);
    if (ret != ncclSuccess) return ret;
    entry->desc.local.exportedPeersCapacity = newCapacity;
  }

  entry->desc.local.exportedPeerRanks[entry->desc.local.numExportedPeers++] = peerRank;
  return ncclSuccess;
}

// Helper: Unmap & release physical memory of a single communicator (thread-safe across distinct comms!)
static void unmapAndReleaseSingleComm(struct ncclComm* comm, int cudaDev) {
  (void)cudaSetDevice(cudaDev);
  ncclMemManager* manager = comm->memManager;

  // 1. Fast O(1) SuperSlab unmap & release if previously coalesced!
  for (int s = 0; s < manager->numSuperSlabs; s++) {
    if (manager->superSlabs[s].bytes > 0) {
      CUCHECKIGNORE(cuMemUnmap(manager->superSlabs[s].vaBase, manager->superSlabs[s].bytes));
    }
    if (manager->superSlabs[s].handle != 0) {
      CUCHECKIGNORE(cuMemRelease(manager->superSlabs[s].handle));
    }
    manager->superSlabs[s] = {};
  }
  manager->numSuperSlabs = 0;

  // 2. Unmap any remaining standalone handles & mark all entries released
  for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
    if (entry->isImportedFromPeer || entry->state == ncclDynMemStateReleased) continue;

    if (entry->desc.local.shareableHandleValid && entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    if (!entry->coveredBySuperSlab && entry->handle != 0) {
      CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));
      CUCHECKIGNORE(cuMemRelease(entry->handle));
    }
    entry->handle = 0;
    entry->coveredBySuperSlab = false;
    entry->state = ncclDynMemStateReleased;
  }

  manager->released = 1;
}

/*
 * Batched internal implementation of Suspend across 1..K communicators on the same device.
 */
static ncclResult_t ncclCommMemSuspendBatchOnDev(struct ncclComm** comms, int nComms,
                                                 struct ncclComm* worldComm = nullptr) {
  if (nComms <= 0) return ncclSuccess;
  int cudaDev = comms[0]->cudaDev;
  ncclResult_t ret = ncclSuccess;
  const bool useFastBatch = (ncclParamVCommArenaEnable() != 0);

  CUDACHECK(cudaSetDevice(cudaDev));
  CUDACHECK(cudaDeviceSynchronize());
  NCCLCHECK(ncclVCommDrainProxyProgress(comms, nComms));

  // Coalesce N homogeneous or heterogeneous orthogonal subgroup barriers into 1 O(1)-RTT barrier
  if (useFastBatch) {
    NCCLCHECKGOTO(ncclVCommBatchBarrier(comms, nComms, worldComm, 0xBEEF), ret, fail);
  } else {
    for (int k = 0; k < nComms; k++) {
      if (comms[k]->bootstrap != nullptr) {
        NCCLCHECKGOTO(bootstrapBarrier(comms[k]->bootstrap, comms[k]->rank, comms[k]->nRanks, 0xBEEF), ret, fail);
      }
    }
  }

  // Point 3: Zero-socket direct in-process RDMA MR deregistration across all NET channels
  NCCLCHECKGOTO(ncclVCommProxyMrBatchRpc(comms, nComms, ncclProxyMsgSuspendMr), ret, fail);

  // Step 1: Unmap peer-imported buffers (if any)
  for (int k = 0; k < nComms; k++) {
    ncclMemManager* manager = comms[k]->memManager;
    for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
      if (entry->isImportedFromPeer && entry->state == ncclDynMemStateActive) {
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));
        if (entry->handle != 0) {
          CUCHECKIGNORE(cuMemRelease(entry->handle));
          entry->handle = 0;
        }
        entry->state = ncclDynMemStateReleased;
      }
    }
  }

  // Step 2: Offload local ncclMemOffload metadata (Point 4 Arena + Single Coalesced Pack Kernel)
  if (useFastBatch) {
    VCommDeviceStagingPool& pool = getStagingPool(cudaDev);
    std::vector<struct ncclMemPackSlice> hostSlices;
    hostSlices.reserve((size_t)nComms * 64);
    bool needStreamSync = false;

    {
      std::lock_guard<std::mutex> lk(pool.mtx);
      NCCLCHECKGOTO(pool.ensureResourcesLocked(cudaDev, 256), ret, fail);
    }

    for (int k = 0; k < nComms; k++) {
      ncclMemManager* manager = comms[k]->memManager;
      size_t commPayloadBytes = 0;
      for (ncclDynMemEntry* e = manager->entries; e != nullptr; e = e->next) {
        if (!e->isImportedFromPeer && e->state == ncclDynMemStateActive && e->memType == ncclMemOffload) {
          size_t alignedPayload = e->payloadSize;
          ALIGN_SIZE(alignedPayload, 16);
          commPayloadBytes += alignedPayload;
        }
      }

      int slotIdx = -1;
      void* arenaHost = nullptr;
      void* arenaDev = nullptr;
      if (commPayloadBytes > 0) {
        NCCLCHECKGOTO(pool.acquireSlot(cudaDev, commPayloadBytes, &slotIdx, &arenaHost, &arenaDev), ret, fail);
      }
      manager->activeArenaSlot = slotIdx;

      size_t cursor = 0;
      for (ncclDynMemEntry* e = manager->entries; e != nullptr; e = e->next) {
        if (e->isImportedFromPeer || e->state != ncclDynMemStateActive || e->memType != ncclMemOffload) continue;
        size_t bytes = e->payloadSize;
        size_t alignedBytes = bytes;
        ALIGN_SIZE(alignedBytes, 16);

        e->cpuBackup = (char*)arenaHost + cursor;
        e->cpuBackupFromArena = true;
        manager->cpuBackupUsage += bytes;

        if (bytes <= VCOMM_PACK_KERNEL_THRESHOLD) {
          size_t off = 0;
          while (off < bytes) {
            uint32_t chunk = (uint32_t)std::min<size_t>(bytes - off, VCOMM_PACK_SLICE_BYTES);
            struct ncclMemPackSlice sl = {(char*)e->ptr + off, (char*)arenaDev + cursor + off, chunk, 0};
            hostSlices.push_back(sl);
            off += chunk;
          }
        } else {
          cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
          CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
          cudaError_t err =
            cudaMemcpyAsync((char*)arenaHost + cursor, e->ptr, bytes, cudaMemcpyDeviceToHost, pool.packStream);
          CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
          if (err != cudaSuccess) {
            ret = ncclUnhandledCudaError;
            goto fail;
          }
          needStreamSync = true;
        }
        cursor += alignedBytes;
      }
    }

    if (!hostSlices.empty()) {
      std::lock_guard<std::mutex> lk(pool.mtx);
      NCCLCHECKGOTO(pool.ensureResourcesLocked(cudaDev, (int)hostSlices.size()), ret, fail);
      memcpy(pool.slicesHost, hostSlices.data(), hostSlices.size() * sizeof(struct ncclMemPackSlice));
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      ret = ncclLaunchMemPack(pool.slicesDev, (int)hostSlices.size(), pool.packStream);
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      if (ret != ncclSuccess) goto fail;
      needStreamSync = true;
    }

    if (needStreamSync) {
      cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      cudaError_t syncErr = cudaStreamSynchronize(pool.packStream);
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
      if (syncErr != cudaSuccess) {
        ret = ncclUnhandledCudaError;
        goto fail;
      }
    }
  } else {
    // Legacy upstream fallback (NCCL_VCOMM_ARENA_ENABLE=0)
    for (int k = 0; k < nComms; k++) {
      ncclMemManager* manager = comms[k]->memManager;
      for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
        if (entry->isImportedFromPeer || entry->state == ncclDynMemStateReleased) continue;
        if (entry->memType == ncclMemOffload) {
          NCCLCHECKGOTO(ncclCudaHostCalloc((char**)&entry->cpuBackup, entry->size), ret, fail);
          entry->cpuBackupFromArena = false;
          cudaError_t err = cudaMemcpy(entry->cpuBackup, entry->ptr, entry->size, cudaMemcpyDeviceToHost);
          if (err != cudaSuccess) {
            ncclCudaHostFree(entry->cpuBackup);
            entry->cpuBackup = nullptr;
            ret = ncclUnhandledCudaError;
            goto fail;
          }
          manager->cpuBackupUsage += entry->size;
        }
      }
    }
  }

  // Step 3: Parallel VMM Unmap & Physical HBM Release across CPU worker threads
  if (useFastBatch && nComms > 1) {
    int nWorkers = std::min(nComms, 8);
    std::vector<std::thread> workers;
    workers.reserve(nWorkers);
    for (int w = 0; w < nWorkers; w++) {
      workers.emplace_back([&, w, nWorkers]() {
        for (int k = w; k < nComms; k += nWorkers) {
          unmapAndReleaseSingleComm(comms[k], cudaDev);
        }
      });
    }
    for (auto& th : workers) th.join();
  } else {
    for (int k = 0; k < nComms; k++) {
      unmapAndReleaseSingleComm(comms[k], cudaDev);
    }
  }

  return ncclSuccess;

fail:
  return ret;
}

/*
 * Complete P2P handle exchange and peer re-import for a single communicator during Resume.
 */
static ncclResult_t ncclCommMemResumeP2pExchange(struct ncclComm* comm) {
  ncclMemManager* manager = comm->memManager;
  ncclResult_t ret = ncclSuccess;

  int localBroadcastCount = 0;
  int* allCounts = nullptr;
  int totalInfoCount = 0;
  ncclDynMemP2pHandleInfo* localInfos = nullptr;
  ncclDynMemP2pHandleInfo* allInfos = nullptr;

  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr) {
    if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 && entry->state == ncclDynMemStateActive) {
      localBroadcastCount++;
    }
    entry = entry->next;
  }

  if (comm->bootstrap != nullptr && comm->nRanks > 1) {
    allCounts = (int*)malloc(comm->nRanks * sizeof(int));
    if (allCounts == nullptr) return ncclSystemError;
    memset(allCounts, 0, comm->nRanks * sizeof(int));
    allCounts[comm->rank] = localBroadcastCount;

    ret = bootstrapAllGather(comm->bootstrap, allCounts, sizeof(int));
    if (ret != ncclSuccess) {
      free(allCounts);
      return ret;
    }

    int* offsets = (int*)malloc(comm->nRanks * sizeof(int));
    if (offsets == nullptr) {
      free(allCounts);
      return ncclSystemError;
    }

    totalInfoCount = 0;
    for (int r = 0; r < comm->nRanks; r++) {
      offsets[r] = totalInfoCount;
      totalInfoCount += allCounts[r];
    }

    if (totalInfoCount > 0) {
      int localAllocCount = localBroadcastCount > 0 ? localBroadcastCount : 1;
      localInfos = (ncclDynMemP2pHandleInfo*)malloc(localAllocCount * sizeof(ncclDynMemP2pHandleInfo));
      if (localInfos == nullptr) {
        free(allCounts);
        free(offsets);
        return ncclSystemError;
      }

      int idx = 0;
      entry = manager->entries;
      while (entry != nullptr && idx < localBroadcastCount) {
        if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 &&
            entry->state == ncclDynMemStateActive) {
          localInfos[idx].ptr = entry->ptr;
          localInfos[idx].ownerRank = comm->rank;
          localInfos[idx].ownerDev = entry->cudaDev;
          localInfos[idx].size = entry->size;
          localInfos[idx].handleType = entry->handleType;

          if (entry->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
            if (entry->desc.local.shareableHandleValid) {
              memcpy(&localInfos[idx].fabricHandle, &entry->desc.local.shareableHandle.fabricHandle,
                     sizeof(CUmemFabricHandle));
            }
          } else {
            memcpy(&localInfos[idx].handleData, &entry->handle, sizeof(CUmemGenericAllocationHandle));
          }
          idx++;
        }
        entry = entry->next;
      }

      allInfos = (ncclDynMemP2pHandleInfo*)malloc(totalInfoCount * sizeof(ncclDynMemP2pHandleInfo));
      if (allInfos == nullptr) {
        free(allCounts);
        free(offsets);
        free(localInfos);
        return ncclSystemError;
      }

      if (localBroadcastCount > 0) {
        memcpy(allInfos + offsets[comm->rank], localInfos, localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
      }

      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && localBroadcastCount > 0) {
          ret = bootstrapSend(comm->bootstrap, r, 0xFEED, localInfos,
                              localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) {
            free(offsets);
            free(allCounts);
            free(localInfos);
            free(allInfos);
            return ret;
          }
        }
      }

      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && allCounts[r] > 0) {
          ret = bootstrapRecv(comm->bootstrap, r, 0xFEED, allInfos + offsets[r],
                              allCounts[r] * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) {
            free(offsets);
            free(allCounts);
            free(localInfos);
            free(allInfos);
            return ret;
          }
        }
      }
    }

    free(offsets);
  }

  entry = manager->entries;
  while (entry != nullptr) {
    if (entry->isImportedFromPeer && entry->state == ncclDynMemStateReleased) {
      ncclDynMemP2pHandleInfo* matchedInfo = nullptr;
      if (allInfos != nullptr) {
        for (int i = 0; i < totalInfoCount; i++) {
          if (allInfos[i].ownerRank == entry->desc.imported.ownerRank &&
              allInfos[i].ptr == entry->desc.imported.ownerPtr && allInfos[i].size == entry->size) {
            matchedInfo = &allInfos[i];
            break;
          }
        }
      }
      if (matchedInfo == nullptr) {
        entry = entry->next;
        continue;
      }

      CUmemGenericAllocationHandle newHandle;
      CUresult curet;
      if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        if (comm->peerInfo && comm->peerInfoValid &&
            comm->peerInfo[entry->desc.imported.ownerRank].hostHash != comm->peerInfo[comm->rank].hostHash) {
          entry = entry->next;
          continue;
        }
        ncclIpcFd fd = NCCL_INVALID_IPC_FD;
        ret = ncclProxyClientGetFdBlocking(comm, entry->desc.imported.ownerRank, &matchedInfo->handleData, &fd);
        if (ret != ncclSuccess || fd < 0) {
          entry = entry->next;
          continue;
        }
        curet = CUPFN(cuMemImportFromShareableHandle(&newHandle, (void*)(uintptr_t)fd,
                                                     CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        ncclIpcFdClose(fd);
      } else if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
        curet =
          CUPFN(cuMemImportFromShareableHandle(&newHandle, &matchedInfo->fabricHandle, CU_MEM_HANDLE_TYPE_FABRIC));
      } else {
        entry = entry->next;
        continue;
      }

      if (curet != CUDA_SUCCESS) {
        entry = entry->next;
        continue;
      }

      ncclResult_t mapResult = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, comm->cudaDev);
      if (mapResult != ncclSuccess) {
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        entry = entry->next;
        continue;
      }

      entry->handle = newHandle;
      entry->state = ncclDynMemStateActive;
    }
    entry = entry->next;
  }

  free(allCounts);
  free(localInfos);
  free(allInfos);
  return ncclSuccess;
}

// Helper: Coalesce contiguous VA entries into O(1) physical SuperSlabs & map them for a single comm
static ncclResult_t mapAndCreateSingleComm(struct ncclComm* comm, int cudaDev, CUdevice cuDev, int gdrVmmFlag,
                                           bool useSuperSlab) {
  CUDACHECK(cudaSetDevice(cudaDev));
  ncclMemManager* manager = comm->memManager;
  manager->numSuperSlabs = 0;

  // 1. Coalesce contiguous slab entries (zero exported peers, non-FABRIC) into <= 2 GiB SuperSlabs!
  if (useSuperSlab) {
    std::vector<ncclDynMemEntry*> slabCandidates;
    for (ncclDynMemEntry* e = manager->entries; e != nullptr; e = e->next) {
      if (!e->isImportedFromPeer && e->state == ncclDynMemStateReleased && e->fromCommSlab &&
          e->desc.local.numExportedPeers == 0 && e->handleType != CU_MEM_HANDLE_TYPE_FABRIC) {
        slabCandidates.push_back(e);
      }
    }
    std::sort(slabCandidates.begin(), slabCandidates.end(),
              [](const ncclDynMemEntry* a, const ncclDynMemEntry* b) { return (uintptr_t)a->ptr < (uintptr_t)b->ptr; });

    size_t i = 0;
    while (i < slabCandidates.size() && manager->numSuperSlabs < NCCL_VCOMM_MAX_SUPER_SLABS) {
      uintptr_t runStart = (uintptr_t)slabCandidates[i]->ptr;
      size_t runBytes = slabCandidates[i]->size;
      CUmemAllocationHandleType hType = slabCandidates[i]->handleType;
      size_t j = i + 1;
      while (j < slabCandidates.size() &&
             (uintptr_t)slabCandidates[j]->ptr == runStart + runBytes &&
             slabCandidates[j]->handleType == hType &&
             runBytes + slabCandidates[j]->size <= VCOMM_MAX_SUPERSLAB_BYTES) {
        runBytes += slabCandidates[j]->size;
        j++;
      }

      if (j - i >= 2) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cuDev;
        prop.requestedHandleTypes = hType;
        if (gdrVmmFlag) prop.allocFlags.gpuDirectRDMACapable = 1;

        CUmemGenericAllocationHandle slabHandle = 0;
        CUCHECK(cuMemCreate(&slabHandle, runBytes, &prop, 0));
        ncclResult_t mRes = ncclCuMemMapAndSetAccess((void*)runStart, runBytes, slabHandle, cudaDev);
        if (mRes != ncclSuccess) {
          CUCHECKIGNORE(cuMemRelease(slabHandle));
          return mRes;
        }

        int sIdx = manager->numSuperSlabs++;
        manager->superSlabs[sIdx].vaBase = (CUdeviceptr)runStart;
        manager->superSlabs[sIdx].bytes = runBytes;
        manager->superSlabs[sIdx].handle = slabHandle;

        for (size_t u = i; u < j; u++) {
          slabCandidates[u]->handle = 0;
          slabCandidates[u]->coveredBySuperSlab = true;
          slabCandidates[u]->desc.local.shareableHandleValid = false;
          slabCandidates[u]->state = ncclDynMemStateActive;
        }
      }
      i = j;
    }
  }

  // 2. Map any remaining standalone entries (e.g. intra-node P2P exported or non-slab entries)
  for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
    if (entry->isImportedFromPeer || entry->state != ncclDynMemStateReleased) continue;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = cuDev;
    prop.requestedHandleTypes = entry->handleType;
    if (gdrVmmFlag) prop.allocFlags.gpuDirectRDMACapable = 1;

    CUmemGenericAllocationHandle newHandle = 0;
    CUCHECK(cuMemCreate(&newHandle, entry->size, &prop, 0));

    ncclResult_t mapResult = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, entry->cudaDev);
    if (mapResult != ncclSuccess) {
      CUCHECKIGNORE(cuMemRelease(newHandle));
      entry->handle = 0;
      return mapResult;
    }

    for (int p = 0; p < entry->desc.local.numExportedPeers; p++) {
      int peerRank = entry->desc.local.exportedPeerRanks[p];
      if (peerRank >= 0 && peerRank < comm->nRanks) {
        if (comm->peerInfo[peerRank].pidHash == comm->peerInfo[comm->rank].pidHash &&
            comm->peerInfo[peerRank].hostHash == comm->peerInfo[comm->rank].hostHash) {
          int peerDev = comm->peerInfo[peerRank].cudaDev;
          CUmemAccessDesc peerAccessDesc = {};
          peerAccessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          peerAccessDesc.location.id = peerDev;
          peerAccessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          CUCHECKIGNORE(cuMemSetAccess((CUdeviceptr)entry->ptr, entry->size, &peerAccessDesc, 1));
        }
      }
    }

    entry->handle = newHandle;
    entry->coveredBySuperSlab = false;
    entry->desc.local.shareableHandleValid = false;
    if (entry->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
      CUresult exportRet = CUPFN(cuMemExportToShareableHandle(&entry->desc.local.shareableHandle.fabricHandle,
                                                              newHandle, CU_MEM_HANDLE_TYPE_FABRIC, 0));
      if (exportRet != CUDA_SUCCESS) {
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        return ncclUnhandledCudaError;
      }
      entry->desc.local.shareableHandleValid = true;
    }
    entry->state = ncclDynMemStateActive;
  }

  return ncclSuccess;
}

// Metadata + work item for multi-comm parallel intra-node P2P IPC (POSIX FD & FABRIC) re-import
struct VCommP2pImportTask {
  struct ncclComm* comm;
  ncclDynMemEntry* entry;
  ncclDynMemP2pHandleInfo info;
};

// Exchange P2P handle metadata for a single communicator and append matched import tasks
static ncclResult_t ncclVCommCollectP2pImportTasks(struct ncclComm* comm, std::vector<VCommP2pImportTask>* outTasks) {
  ncclMemManager* manager = comm->memManager;
  ncclResult_t ret = ncclSuccess;

  int localBroadcastCount = 0;
  for (ncclDynMemEntry* e = manager->entries; e != nullptr; e = e->next) {
    if (!e->isImportedFromPeer && e->desc.local.numExportedPeers > 0 && e->state == ncclDynMemStateActive) {
      localBroadcastCount++;
    }
  }

  std::vector<ncclDynMemP2pHandleInfo> allInfos;
  if (comm->bootstrap != nullptr && comm->nRanks > 1) {
    std::vector<int> allCounts(comm->nRanks, 0);
    allCounts[comm->rank] = localBroadcastCount;
    ret = bootstrapAllGather(comm->bootstrap, allCounts.data(), sizeof(int));
    if (ret != ncclSuccess) return ret;

    std::vector<int> offsets(comm->nRanks, 0);
    int totalInfoCount = 0;
    for (int r = 0; r < comm->nRanks; r++) {
      offsets[r] = totalInfoCount;
      totalInfoCount += allCounts[r];
    }

    if (totalInfoCount > 0) {
      std::vector<ncclDynMemP2pHandleInfo> localInfos((size_t)std::max(localBroadcastCount, 1));
      int idx = 0;
      for (ncclDynMemEntry* e = manager->entries; e != nullptr && idx < localBroadcastCount; e = e->next) {
        if (!e->isImportedFromPeer && e->desc.local.numExportedPeers > 0 && e->state == ncclDynMemStateActive) {
          localInfos[idx].ptr = e->ptr;
          localInfos[idx].ownerRank = comm->rank;
          localInfos[idx].ownerDev = e->cudaDev;
          localInfos[idx].size = e->size;
          localInfos[idx].handleType = e->handleType;
          if (e->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
            if (e->desc.local.shareableHandleValid) {
              memcpy(&localInfos[idx].fabricHandle, &e->desc.local.shareableHandle.fabricHandle,
                     sizeof(CUmemFabricHandle));
            }
          } else {
            memcpy(&localInfos[idx].handleData, &e->handle, sizeof(CUmemGenericAllocationHandle));
          }
          idx++;
        }
      }

      allInfos.resize((size_t)totalInfoCount);
      if (localBroadcastCount > 0) {
        memcpy(allInfos.data() + offsets[comm->rank], localInfos.data(),
               (size_t)localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
      }

      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && localBroadcastCount > 0) {
          ret = bootstrapSend(comm->bootstrap, r, 0xFEED, localInfos.data(),
                              (size_t)localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) return ret;
        }
      }
      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && allCounts[r] > 0) {
          ret = bootstrapRecv(comm->bootstrap, r, 0xFEED, allInfos.data() + offsets[r],
                              (size_t)allCounts[r] * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) return ret;
        }
      }
    }
  }

  for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
    if (!entry->isImportedFromPeer || entry->state != ncclDynMemStateReleased) continue;
    for (size_t i = 0; i < allInfos.size(); i++) {
      if (allInfos[i].ownerRank == entry->desc.imported.ownerRank &&
          allInfos[i].ptr == entry->desc.imported.ownerPtr && allInfos[i].size == entry->size) {
        if (allInfos[i].handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && comm->peerInfo &&
            comm->peerInfoValid &&
            comm->peerInfo[entry->desc.imported.ownerRank].hostHash != comm->peerInfo[comm->rank].hostHash) {
          break;
        }
        VCommP2pImportTask t;
        t.comm = comm;
        t.entry = entry;
        t.info = allInfos[i];
        outTasks->push_back(t);
        break;
      }
    }
  }
  return ncclSuccess;
}

// Multi-comm & multi-entry parallel intra-node NVLink P2P IPC (POSIX FD & FABRIC) re-import engine
static ncclResult_t ncclCommMemResumeP2pBatchParallel(struct ncclComm** p2pComms, int nP2pComms, int cudaDev) {
  if (nP2pComms <= 0) return ncclSuccess;

  // Phase 1: Exchange handle metadata concurrently across all P2P-bearing communicators
  std::vector<std::vector<VCommP2pImportTask>> perCommTasks((size_t)nP2pComms);
  std::vector<ncclResult_t> metaErrs((size_t)nP2pComms, ncclSuccess);
  if (nP2pComms == 1) {
    metaErrs[0] = ncclVCommCollectP2pImportTasks(p2pComms[0], &perCommTasks[0]);
  } else {
    int nMetaWorkers = std::min(nP2pComms, 8);
    std::vector<std::thread> workers;
    workers.reserve(nMetaWorkers);
    for (int w = 0; w < nMetaWorkers; w++) {
      workers.emplace_back([&, w, nMetaWorkers]() {
        for (int i = w; i < nP2pComms; i += nMetaWorkers) {
          metaErrs[i] = ncclVCommCollectP2pImportTasks(p2pComms[i], &perCommTasks[i]);
        }
      });
    }
    for (auto& th : workers) th.join();
  }
  for (int i = 0; i < nP2pComms; i++) {
    if (metaErrs[i] != ncclSuccess) return metaErrs[i];
  }

  // Flatten all matched import tasks across all intra-node P2P communicators
  std::vector<VCommP2pImportTask> allTasks;
  for (int i = 0; i < nP2pComms; i++) {
    allTasks.insert(allTasks.end(), perCommTasks[i].begin(), perCommTasks[i].end());
  }
  if (allTasks.empty()) return ncclSuccess;

  // Phase 2: Pre-initialize any lazy UDS gproxyConn entries serially so concurrent
  // ncclProxyClientGetFdBlocking() calls (which each open a private stack ncclIpcSocket) are 100% lock-free!
  for (size_t i = 0; i < allTasks.size(); i++) {
    const VCommP2pImportTask& t = allTasks[i];
    if (t.info.handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      int ownerRank = t.entry->desc.imported.ownerRank;
      if (t.comm->gproxyConn && !t.comm->gproxyConn[ownerRank].initialized) {
        NCCLCHECK(ncclProxyConnect(t.comm, TRANSPORT_P2P, 1, ownerRank, &t.comm->gproxyConn[ownerRank]));
      }
    }
  }

  // Phase 3: Parallel UDS POSIX FD fetch / FABRIC import + cuMemImportFromShareableHandle + cuMemMap
  auto runImportTask = [&](const VCommP2pImportTask& t) {
    ncclDynMemEntry* entry = t.entry;
    CUmemGenericAllocationHandle newHandle = 0;
    CUresult curet = CUDA_ERROR_NOT_SUPPORTED;
    if (t.info.handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      ncclIpcFd fd = NCCL_INVALID_IPC_FD;
      uint64_t handleDataCopy = t.info.handleData;
      ncclResult_t fRes =
        ncclProxyClientGetFdBlocking(t.comm, entry->desc.imported.ownerRank, &handleDataCopy, &fd);
      if (fRes != ncclSuccess || fd < 0) return;
      curet = CUPFN(cuMemImportFromShareableHandle(&newHandle, (void*)(uintptr_t)fd,
                                                   CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
      ncclIpcFdClose(fd);
    } else if (t.info.handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
      CUmemFabricHandle fhCopy = t.info.fabricHandle;
      curet = CUPFN(cuMemImportFromShareableHandle(&newHandle, &fhCopy, CU_MEM_HANDLE_TYPE_FABRIC));
    } else {
      return;
    }

    if (curet != CUDA_SUCCESS) return;
    ncclResult_t mapRes = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, cudaDev);
    if (mapRes != ncclSuccess) {
      CUCHECKIGNORE(cuMemRelease(newHandle));
      entry->handle = 0;
      return;
    }
    entry->handle = newHandle;
    entry->state = ncclDynMemStateActive;
  };

  int nImportWorkers = std::min<int>((int)allTasks.size(), 8);
  if (nImportWorkers <= 1) {
    (void)cudaSetDevice(cudaDev);
    for (size_t i = 0; i < allTasks.size(); i++) runImportTask(allTasks[i]);
  } else {
    std::vector<std::thread> workers;
    workers.reserve(nImportWorkers);
    for (int w = 0; w < nImportWorkers; w++) {
      workers.emplace_back([&, w, nImportWorkers]() {
        (void)cudaSetDevice(cudaDev);
        for (size_t i = (size_t)w; i < allTasks.size(); i += (size_t)nImportWorkers) {
          runImportTask(allTasks[i]);
        }
      });
    }
    for (auto& th : workers) th.join();
  }
  return ncclSuccess;
}

/*
 * Batched internal implementation of Resume across 1..K communicators on the same device.
 */
static ncclResult_t ncclCommMemResumeBatchOnDev(struct ncclComm** comms, int nComms,
                                                struct ncclComm* worldComm = nullptr) {
  if (nComms <= 0) return ncclSuccess;
  int cudaDev = comms[0]->cudaDev;
  ncclResult_t ret = ncclSuccess;
  CUdevice cuDev = 0;
  int gdrVmmFlag = 0;
  VCommDeviceStagingPool& pool = getStagingPool(cudaDev);
  const bool useArena = (ncclParamVCommArenaEnable() != 0);
  const bool useSuperSlab = useArena && (ncclParamVCommSuperSlabEnable() != 0);

  CUDACHECK(cudaSetDevice(cudaDev));
  CUCHECKGOTO(cuDeviceGet(&cuDev, cudaDev), ret, fail);
  CUCHECKGOTO(cuDeviceGetAttribute(&gdrVmmFlag, CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED, cuDev),
              ret, fail);

  {
    std::lock_guard<std::mutex> lk(pool.mtx);
    NCCLCHECKGOTO(pool.ensureResourcesLocked(cudaDev, 256), ret, fail);
  }

  // Step 1: Parallel O(1) SuperSlab VMM Allocation & Mapping across CPU worker threads
  if (useArena && nComms > 1) {
    int nWorkers = std::min(nComms, 8);
    std::vector<ncclResult_t> workerErrs(nWorkers, ncclSuccess);
    std::vector<std::thread> workers;
    workers.reserve(nWorkers);
    for (int w = 0; w < nWorkers; w++) {
      workers.emplace_back([&, w, nWorkers]() {
        for (int k = w; k < nComms; k += nWorkers) {
          ncclResult_t r = mapAndCreateSingleComm(comms[k], cudaDev, cuDev, gdrVmmFlag, useSuperSlab);
          if (r != ncclSuccess && workerErrs[w] == ncclSuccess) workerErrs[w] = r;
        }
      });
    }
    for (auto& th : workers) th.join();
    for (int w = 0; w < nWorkers; w++) {
      if (workerErrs[w] != ncclSuccess) {
        ret = workerErrs[w];
        goto fail;
      }
    }
  } else {
    for (int k = 0; k < nComms; k++) {
      NCCLCHECKGOTO(mapAndCreateSingleComm(comms[k], cudaDev, cuDev, gdrVmmFlag, useSuperSlab), ret, fail);
    }
  }

  // Step 2: Enqueue Async GPU HBM Flag Scrub FIRST, then Async Offload Unpack SECOND on `pool.packStream`
  //         (Overlaps on the GPU while CPU registers Umbrella DMA-BUF MRs in Step 3!)
  {
    std::vector<struct ncclMemPackSlice> hostSlices;
    hostSlices.reserve((size_t)nComms * 64);
    bool needStreamSync = false;

    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));

    // 2a. Zero SuperSlabs + standalone Scratch buffers FIRST on packStream
    for (int k = 0; k < nComms; k++) {
      ncclMemManager* manager = comms[k]->memManager;
      for (int s = 0; s < manager->numSuperSlabs; s++) {
        if (manager->superSlabs[s].bytes > 0) {
          if (cudaMemsetAsync((void*)manager->superSlabs[s].vaBase, 0, manager->superSlabs[s].bytes, pool.packStream) !=
              cudaSuccess) {
            CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            ret = ncclUnhandledCudaError;
            goto fail;
          }
          needStreamSync = true;
        }
      }
      for (ncclDynMemEntry* e = manager->entries; e != nullptr; e = e->next) {
        if (!e->isImportedFromPeer && !e->coveredBySuperSlab && e->memType == ncclMemScratch &&
            e->state == ncclDynMemStateActive) {
          if (cudaMemsetAsync(e->ptr, 0, e->size, pool.packStream) != cudaSuccess) {
            CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            ret = ncclUnhandledCudaError;
            goto fail;
          }
          needStreamSync = true;
        }
      }
    }

    // 2b. Enqueue Offload state restoration SECOND on the same packStream (strictly ordered after memset!)
    for (int k = 0; k < nComms; k++) {
      ncclMemManager* manager = comms[k]->memManager;
      void* arenaHost = nullptr;
      void* arenaDev = nullptr;
      if (useArena && manager->activeArenaSlot >= 0) {
        std::lock_guard<std::mutex> lk(pool.mtx);
        if ((size_t)manager->activeArenaSlot < pool.slots.size()) {
          arenaHost = pool.slots[manager->activeArenaSlot].hostPtr;
          arenaDev = pool.slots[manager->activeArenaSlot].devPtr;
        }
      }

      for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
        if (entry->isImportedFromPeer || entry->memType != ncclMemOffload || entry->cpuBackup == nullptr) continue;

        if (entry->cpuBackupFromArena && arenaHost != nullptr && arenaDev != nullptr) {
          size_t arenaOffset = (size_t)((char*)entry->cpuBackup - (char*)arenaHost);
          size_t bytes = entry->payloadSize;
          if (bytes <= VCOMM_PACK_KERNEL_THRESHOLD) {
            size_t off = 0;
            while (off < bytes) {
              uint32_t chunk = (uint32_t)std::min<size_t>(bytes - off, VCOMM_PACK_SLICE_BYTES);
              struct ncclMemPackSlice sl = {(char*)entry->ptr + off, (char*)arenaDev + arenaOffset + off, chunk, 0};
              hostSlices.push_back(sl);
              off += chunk;
            }
          } else {
            if (cudaMemcpyAsync(entry->ptr, entry->cpuBackup, bytes, cudaMemcpyHostToDevice, pool.packStream) !=
                cudaSuccess) {
              CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
              ret = ncclUnhandledCudaError;
              goto fail;
            }
            needStreamSync = true;
          }
        } else {
          CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
          if (cudaStreamSynchronize(pool.packStream) != cudaSuccess ||
              cudaMemcpy(entry->ptr, entry->cpuBackup, entry->size, cudaMemcpyHostToDevice) != cudaSuccess) {
            ret = ncclUnhandledCudaError;
            goto fail;
          }
          ncclCudaHostFree(entry->cpuBackup);
          entry->cpuBackup = nullptr;
          manager->cpuBackupUsage = 0;
          mode = cudaStreamCaptureModeRelaxed;
          CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
        }
      }
    }

    if (!hostSlices.empty()) {
      std::lock_guard<std::mutex> lk(pool.mtx);
      NCCLCHECKGOTO(pool.ensureResourcesLocked(cudaDev, (int)hostSlices.size()), ret, restore_mode_fail);
      memcpy(pool.slicesHost, hostSlices.data(), hostSlices.size() * sizeof(struct ncclMemPackSlice));
      ret = ncclLaunchMemUnpack(pool.slicesDev, (int)hostSlices.size(), pool.packStream);
      if (ret != ncclSuccess) goto restore_mode_fail;
      needStreamSync = true;
    }
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));

    // Step 3: CPU Umbrella DMA-BUF MR Registration (runs CONCURRENTLY while GPU executes Step 2!)
    NCCLCHECKGOTO(ncclVCommProxyMrBatchRpc(comms, nComms, ncclProxyMsgResumeMr), ret, fail);

    // Step 4: Wait for GPU memset + unpack stream & recycle Arena slots
    if (needStreamSync) {
      cudaStreamCaptureMode syncMode = cudaStreamCaptureModeRelaxed;
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&syncMode));
      cudaError_t syncErr = cudaStreamSynchronize(pool.packStream);
      CUDACHECK(cudaThreadExchangeStreamCaptureMode(&syncMode));
      if (syncErr != cudaSuccess) {
        ret = ncclUnhandledCudaError;
        goto fail;
      }
    }

    for (int k = 0; k < nComms; k++) {
      ncclMemManager* manager = comms[k]->memManager;
      for (ncclDynMemEntry* entry = manager->entries; entry != nullptr; entry = entry->next) {
        if (!entry->isImportedFromPeer && entry->cpuBackupFromArena) {
          entry->cpuBackup = nullptr;
          entry->cpuBackupFromArena = false;
        }
      }
      manager->cpuBackupUsage = 0;
      if (manager->activeArenaSlot >= 0) {
        pool.releaseSlot(manager->activeArenaSlot);
        manager->activeArenaSlot = -1;
      }
    }
    goto step5_sync;

  restore_mode_fail:
    CUDACHECK(cudaThreadExchangeStreamCaptureMode(&mode));
    goto fail;
  }

step5_sync:
  // Step 5: Deadlock-free O(1)-RTT Batch Barrier + Parallel Multi-Comm Intra-Node P2P IPC Re-Import
  {
    std::vector<struct ncclComm*> p2pComms;
    p2pComms.reserve((size_t)nComms);
    for (int k = 0; k < nComms; k++) {
      if (commNeedsIntraNodeP2pExchange(comms[k])) {
        p2pComms.push_back(comms[k]);
      }
    }

    if (useArena) {
      if (!p2pComms.empty()) {
        // 1 coalesced pre-P2P barrier scoped strictly to P2P-bearing comms ensures all P2P peers
        // finished Step 1 local VMM allocation without risking tag mismatch on non-P2P ranks.
        NCCLCHECKGOTO(ncclVCommBatchBarrier(p2pComms.data(), (int)p2pComms.size(), nullptr, 0xBEEF), ret, fail);
        // Parallel multi-comm metadata exchange + parallel POSIX FD / FABRIC handle import & cuMemMap
        NCCLCHECKGOTO(ncclCommMemResumeP2pBatchParallel(p2pComms.data(), (int)p2pComms.size(), cudaDev), ret, fail);
      }
      for (int k = 0; k < nComms; k++) comms[k]->memManager->released = 0;
      // 1 coalesced post-resume barrier (worldComm single barrier OR concurrent heterogeneous barriers)
      NCCLCHECKGOTO(ncclVCommBatchBarrier(comms, nComms, worldComm, 0xCAFE), ret, fail);
    } else {
      for (int k = 0; k < nComms; k++) {
        struct ncclComm* comm = comms[k];
        if (comm->bootstrap != nullptr) {
          NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);
        }
        if (commNeedsIntraNodeP2pExchange(comm)) {
          NCCLCHECKGOTO(ncclCommMemResumeP2pExchange(comm), ret, fail);
        }
        comm->memManager->released = 0;
        if (comm->bootstrap != nullptr) {
          NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xCAFE), ret, fail);
        }
      }
    }
  }

  return ncclSuccess;

fail:
  return ret;
}

ncclResult_t ncclCommMemSuspend(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclInvalidUsage;
  if (comm == nullptr || comm->memManager == nullptr || comm->memManager->released) return ncclInvalidUsage;
  return ncclCommMemSuspendBatchOnDev(&comm, 1, nullptr);
}

ncclResult_t ncclCommMemResume(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclInvalidUsage;
  if (comm == nullptr || comm->memManager == nullptr || !comm->memManager->released) return ncclInvalidUsage;
  return ncclCommMemResumeBatchOnDev(&comm, 1, nullptr);
}

/*
 * Public Communicator Suspend/Resume APIs
 */

struct ncclMemManagerSuspendAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

static void ncclMemManagerSuspendAsyncJobFree(void* _job) {
  delete (struct ncclMemManagerSuspendAsyncJob*)_job;
}

static ncclResult_t ncclCommMemSuspendJob(struct ncclAsyncJob* job_) {
  struct ncclMemManagerSuspendAsyncJob* job = (struct ncclMemManagerSuspendAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;
  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCommMemSuspend(job->comm), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

struct ncclMemManagerResumeAsyncJob {
  struct ncclAsyncJob base;
  struct ncclComm* comm;
};

static void ncclMemManagerResumeAsyncJobFree(void* _job) {
  delete (struct ncclMemManagerResumeAsyncJob*)_job;
}

static ncclResult_t ncclCommMemResumeJob(struct ncclAsyncJob* job_) {
  struct ncclMemManagerResumeAsyncJob* job = (struct ncclMemManagerResumeAsyncJob*)job_;
  ncclResult_t ret = ncclSuccess;
  CUDACHECKGOTO(cudaSetDevice(job->comm->cudaDev), ret, fail);
  NCCLCHECKGOTO(ncclCommMemResume(job->comm), ret, fail);
exit:
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommSuspend, ncclComm_t comm, int flags);
ncclResult_t ncclCommSuspend(ncclComm_t comm, int flags) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommSuspend", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  struct ncclMemManagerSuspendAsyncJob* suspendJob = nullptr;
  struct ncclMemManagerTask* task = nullptr;
  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  if (flags & NCCL_SUSPEND_MEM) {
    if (ncclParamMemManagerDisable()) {
      ret = ncclInvalidUsage;
      goto fail;
    }
    if (comm->memManager && comm->memManager->refCount > 1) {
      ret = ncclInvalidUsage;
      goto fail;
    }
    if (ncclParamEnqueueRearchEnable()) {
      NEW_NOTHROW_GOTO(suspendJob, ncclMemManagerSuspendAsyncJob, ret, fail);
      suspendJob->comm = comm;
      NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)suspendJob, ncclCommMemSuspendJob,
                                        ncclMemManagerSuspendAsyncJobFree, comm),
                    ret, fail);
    } else {
      NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
      task->comm = comm;
      ncclIntruQueueEnqueue(&comm->suspendTaskQueue, task);
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
    }
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (comm && !comm->config.blocking) NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
fail:
  ncclMemManagerSuspendAsyncJobFree(suspendJob);
  free(task);
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommResume, ncclComm_t comm);
ncclResult_t ncclCommResume(ncclComm_t comm) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommResume", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));

  ncclResult_t ret = ncclSuccess;
  int saveDev;
  CUDACHECK(cudaGetDevice(&saveDev));
  NCCLCHECK(ncclGroupStartInternal());
  CUDACHECKGOTO(cudaSetDevice(comm->cudaDev), ret, fail);

  if (ncclParamMemManagerDisable()) {
    ret = ncclInvalidUsage;
    goto fail;
  }
  if (comm->memManager && comm->memManager->refCount > 1) {
    ret = ncclInvalidUsage;
    goto fail;
  }
  if (ncclParamEnqueueRearchEnable()) {
    struct ncclMemManagerResumeAsyncJob* resumeJob;
    NEW_NOTHROW_GOTO(resumeJob, ncclMemManagerResumeAsyncJob, ret, fail);
    resumeJob->comm = comm;
    NCCLCHECKGOTO(ncclMgmtTaskEnqueue((struct ncclAsyncJob*)resumeJob, ncclCommMemResumeJob,
                                      ncclMemManagerResumeAsyncJobFree, comm),
                  ret, fail);
  } else {
    struct ncclMemManagerTask* task;
    NCCLCHECKGOTO(ncclCalloc(&task, 1), ret, fail);
    task->comm = comm;
    ncclIntruQueueEnqueue(&comm->resumeTaskQueue, task);
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister);
  }

exit:
  ncclGroupErrCheck(ret);
  NCCLCHECK(ncclGroupEndInternal());
  if (comm && !comm->config.blocking) NCCLCHECK(ncclCommGetAsyncError(comm, &ret));
  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
fail:
  goto exit;
}

NCCL_API(ncclResult_t, ncclCommSuspendBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags);
ncclResult_t ncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags) {
  NCCL_NVTX3_FUNC_RANGE;
  if (nComms <= 0) return ncclSuccess;
  if (comms == nullptr) return ncclInvalidArgument;
  if (!(flags & NCCL_SUSPEND_MEM)) return ncclSuccess;
  if (ncclParamMemManagerDisable()) return ncclInvalidUsage;

  if (worldComm != nullptr) {
    NCCLCHECK(CommCheck(worldComm, "ncclCommSuspendBatchWithWorld", "worldComm"));
    NCCLCHECK(ncclCommEnsureReady(worldComm));
  }
  std::vector<struct ncclComm*> uniqComms;
  uniqComms.reserve((size_t)nComms);
  for (int k = 0; k < nComms; k++) {
    NCCLCHECK(CommCheck(comms[k], "ncclCommSuspendBatchWithWorld", "comms[k]"));
    NCCLCHECK(ncclCommEnsureReady(comms[k]));
    if (comms[k]->memManager == nullptr || comms[k]->memManager->released || comms[k]->memManager->refCount > 1) {
      return ncclInvalidUsage;
    }
    if (std::find(uniqComms.begin(), uniqComms.end(), (struct ncclComm*)comms[k]) == uniqComms.end()) {
      uniqComms.push_back((struct ncclComm*)comms[k]);
    }
  }

  int saveDev = 0;
  CUDACHECK(cudaGetDevice(&saveDev));
  ncclResult_t ret = ncclSuccess;

  bool sameDev = true;
  for (size_t k = 1; k < uniqComms.size(); k++) {
    if (uniqComms[k]->cudaDev != uniqComms[0]->cudaDev) {
      sameDev = false;
      break;
    }
  }

  if (sameDev) {
    ret = ncclCommMemSuspendBatchOnDev(uniqComms.data(), (int)uniqComms.size(), (struct ncclComm*)worldComm);
  } else {
    for (size_t k = 0; k < uniqComms.size(); k++) {
      ret = ncclCommMemSuspend(uniqComms[k]);
      if (ret != ncclSuccess) break;
    }
  }

  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
}

NCCL_API(ncclResult_t, ncclCommResumeBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm);
ncclResult_t ncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm) {
  NCCL_NVTX3_FUNC_RANGE;
  if (nComms <= 0) return ncclSuccess;
  if (comms == nullptr) return ncclInvalidArgument;
  if (ncclParamMemManagerDisable()) return ncclInvalidUsage;

  if (worldComm != nullptr) {
    NCCLCHECK(CommCheck(worldComm, "ncclCommResumeBatchWithWorld", "worldComm"));
    NCCLCHECK(ncclCommEnsureReady(worldComm));
  }
  std::vector<struct ncclComm*> uniqComms;
  uniqComms.reserve((size_t)nComms);
  for (int k = 0; k < nComms; k++) {
    NCCLCHECK(CommCheck(comms[k], "ncclCommResumeBatchWithWorld", "comms[k]"));
    NCCLCHECK(ncclCommEnsureReady(comms[k]));
    if (comms[k]->memManager == nullptr || !comms[k]->memManager->released || comms[k]->memManager->refCount > 1) {
      return ncclInvalidUsage;
    }
    if (std::find(uniqComms.begin(), uniqComms.end(), (struct ncclComm*)comms[k]) == uniqComms.end()) {
      uniqComms.push_back((struct ncclComm*)comms[k]);
    }
  }

  int saveDev = 0;
  CUDACHECK(cudaGetDevice(&saveDev));
  ncclResult_t ret = ncclSuccess;

  bool sameDev = true;
  for (size_t k = 1; k < uniqComms.size(); k++) {
    if (uniqComms[k]->cudaDev != uniqComms[0]->cudaDev) {
      sameDev = false;
      break;
    }
  }

  if (sameDev) {
    ret = ncclCommMemResumeBatchOnDev(uniqComms.data(), (int)uniqComms.size(), (struct ncclComm*)worldComm);
  } else {
    for (size_t k = 0; k < uniqComms.size(); k++) {
      ret = ncclCommMemResume(uniqComms[k]);
      if (ret != ncclSuccess) break;
    }
  }

  CUDACHECK(cudaSetDevice(saveDev));
  return ret;
}

NCCL_API(ncclResult_t, ncclCommSuspendBatch, ncclComm_t* comms, int nComms, int flags);
ncclResult_t ncclCommSuspendBatch(ncclComm_t* comms, int nComms, int flags) {
  return ncclCommSuspendBatchWithWorld(comms, nComms, nullptr, flags);
}

NCCL_API(ncclResult_t, ncclCommResumeBatch, ncclComm_t* comms, int nComms);
ncclResult_t ncclCommResumeBatch(ncclComm_t* comms, int nComms) {
  return ncclCommResumeBatchWithWorld(comms, nComms, nullptr);
}

NCCL_API(ncclResult_t, ncclCommMemStats, ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value);
ncclResult_t ncclCommMemStats(ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommMemStats", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  if (value == nullptr) return ncclInvalidArgument;

  if (ncclParamMemManagerDisable()) {
    return ncclInvalidUsage;
  }

  if (comm->memManager == nullptr) {
    *value = 0;
    return ncclSuccess;
  }

  ncclMemManager* manager = comm->memManager;
  switch (stat) {
  case ncclStatGpuMemTotal:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemPersist:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemSuspend:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatGpuMemSuspended:
    *value = manager->released ? 1 : 0;
    return ncclSuccess;
  case ncclStatOffloadPayload:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalOffloadPayload, std::memory_order_relaxed);
    return ncclSuccess;
  case ncclStatHostArenaPoolBytes:
    *value = getStagingPool(manager->commCudaDev).getPooledBytes();
    return ncclSuccess;
  default:
    return ncclInvalidArgument;
  }
}
