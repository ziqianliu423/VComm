/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#include "comm.h"
#include "dev_runtime.h"
#include "dev_runtime_internal.h"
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
#include <cuda.h>
#include <cuda_runtime.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <chrono>
#include <mutex>
#include <algorithm>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef VCOMM_POOL_NO_VERBS_INCLUDE
#define VCOMM_POOL_NO_VERBS_INCLUDE
#endif
#include "vcomm_pool.h"

static void ncclVCommCleanupNvlsState(struct ncclComm* comm);

// Internal parameter to disable memory manager for testing
NCCL_PARAM(MemManagerDisable, "DISABLE_MEM_MANAGER", 0);

// Initialize memory manager
ncclResult_t ncclMemManagerInit(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (comm == nullptr) return ncclInvalidArgument;

  ncclMemManager* mgr;
  NCCLCHECK(ncclCalloc(&mgr, 1));
  // Explicitly construct std::mutex using placement new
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
  mgr->cpuBackupUsage = 0;
  mgr->commCudaDev = comm->cudaDev;
  vcommPoolConfig_t vcfg;
  vcommPoolDefaultConfig(&vcfg, comm->cudaDev);
  if (vcommPoolCreate(&vcfg, &mgr->vcommPool) != VCOMM_SUCCESS) mgr->vcommPool = nullptr;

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

  // Decrement reference count
  int refCount = ncclAtomicRefCountDecrement(&mgr->refCount);

  if (refCount > 0) {
    // Other comms still using this manager
    INFO(NCCL_ALLOC, "MemManager: Decremented refCount to %d", refCount);
    comm->memManager = nullptr;  // Clear this comm's pointer
    return ncclSuccess;
  }

  // refCount == 0, at this point proxy threads should be joined
  INFO(NCCL_ALLOC, "MemManager: Destroying (refCount=0)");
  COMPILER_ATOMIC_STORE(&mgr->initialized, 0, std::memory_order_release);

  ncclDynMemEntry* entry = mgr->entries;
  while (entry != nullptr) {
    ncclDynMemEntry* next = entry->next;

    // Free CPU backup if exists
    if (entry->cpuBackup != nullptr) {
      ncclCudaHostFree(entry->cpuBackup);
    }

    // Close shareable FD if valid (defensive cleanup for POSIX FD handle type)
    if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
        entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    // Only local entries have exportedPeerRanks (imported entries use desc.imported union member)
    if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
      free(entry->desc.local.exportedPeerRanks);
    }

    // Free the entry itself
    free(entry);
    entry = next;
  }

  mgr->entries = nullptr;
  mgr->numEntries = 0;
  ncclVCommCleanupNvlsState(comm);
  if (mgr->vcommPool != nullptr) { vcommPoolDestroy(mgr->vcommPool); mgr->vcommPool = nullptr; }

  // Explicitly call destructor for std::mutex
  mgr->lock.~mutex();
  // Free the manager struct
  free(mgr);
  comm->memManager = nullptr;

  INFO(NCCL_ALLOC, "MemManager: Destroyed");
  return ncclSuccess;
}

// Internal helper to create and track memory entry
static ncclResult_t ncclMemTrackInternal(struct ncclMemManager* manager, void* ptr, size_t size,
                                         CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                         ncclMemType_t memType, bool isImportedFromPeer, int ownerRank, int ownerDev,
                                         void* ownerPtr) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot track allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  // Persistent memory: atomic update only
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

  // Scratch/Offload: create linked list entry
  ncclDynMemEntry* entry = (ncclDynMemEntry*)malloc(sizeof(ncclDynMemEntry));
  if (entry == nullptr) {
    WARN("MemManager: Failed to allocate memory entry");
    return ncclSystemError;
  }

  // Initialize common fields
  memset(entry, 0, sizeof(ncclDynMemEntry));
  entry->ptr = ptr;
  entry->size = size;
  entry->handle = handle;
  entry->handleType = handleType;
  entry->memType = memType;
  entry->state = ncclDynMemStateActive;
  entry->cudaDev = manager->commCudaDev;
  entry->cpuBackup = nullptr;
  entry->isImportedFromPeer = isImportedFromPeer;

  // Initialize ownership-specific fields
  if (isImportedFromPeer) {
    entry->desc.imported.ownerRank = ownerRank;
    entry->desc.imported.ownerDev = ownerDev;
    entry->desc.imported.ownerPtr = ownerPtr;
  } else {
    if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      entry->desc.local.shareableHandle.fd = -1;  // avoid using 0 which is stdin
    }
    entry->desc.local.shareableHandleValid = false;
    entry->desc.local.numExportedPeers = 0;
    entry->desc.local.exportedPeersCapacity = 0;
    entry->desc.local.exportedPeerRanks = nullptr;
  }

  { // lock the mutex to add the entry to the linked list
    std::lock_guard<std::mutex> lock(manager->lock);
    // Add to linked list (prepend)
    entry->next = manager->entries;
    manager->entries = entry;
    manager->numEntries++;
  } // lock_guard automatically releases mutex

  // Update statistics
  if (isImportedFromPeer) {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratchImported, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffloadImported, size, std::memory_order_relaxed);
    }
    TRACE(NCCL_ALLOC, "MemManager: Track imported ptr=%p size=%zu type=%d from rank=%d entries=%d", ptr, size, memType,
          ownerRank, manager->numEntries);
  } else {
    if (memType == ncclMemScratch) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalScratch, size, std::memory_order_relaxed);
    } else if (memType == ncclMemOffload) {
      (void)COMPILER_ATOMIC_ADD_FETCH(&manager->totalOffload, size, std::memory_order_relaxed);
    }
    TRACE(NCCL_ALLOC, "MemManager: Track ptr=%p size=%zu type=%d dev=%d entries=%d", ptr, size, memType,
          manager->commCudaDev, manager->numEntries);
  }

  return ncclSuccess;
}

// Track a new allocation
ncclResult_t ncclMemTrack(struct ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType) {
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, memType, false, -1, -1, nullptr);
}

// Track imported allocation from peer
ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        ncclMemType_t memType, int ownerRank, int ownerDev, void* ownerPtr) {
  return ncclMemTrackInternal(manager, ptr, size, handle, handleType, memType, true, ownerRank, ownerDev, ownerPtr);
}

// Untrack a dynamic (scratch/offload) allocation
ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info) {
  if (info != nullptr) {
    info->memType = ncclMemPersist;
    info->dynMemState = ncclDynMemStateActive;
    info->dynMemSize = 0;
  }

  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;

  // Atomic check to avoid locking destroyed mutex
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot untrack allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  // Variables to save values before releasing lock
  bool found = false;
  size_t entrySize = 0;
  int numEntries COMPILER_ATTRIBUTE_UNUSED = 0;  // May be unused if TRACE compiled out
  bool isImportedFromPeer = false;
  ncclMemType_t memType = ncclMemScratch;

  {
    std::lock_guard<std::mutex> lock(manager->lock);

    ncclDynMemEntry* prev = nullptr;
    ncclDynMemEntry* entry = manager->entries;

    while (entry != nullptr) {
      if (entry->ptr == ptr) {
        // Remove from linked list
        if (prev == nullptr) {
          manager->entries = entry->next;
        } else {
          prev->next = entry->next;
        }
        manager->numEntries--;

        // Free CPU backup if exists
        if (entry->cpuBackup != nullptr) {
          manager->cpuBackupUsage -= entry->size;
          ncclCudaHostFree(entry->cpuBackup);
        }

        // Close shareable FD if valid (defensive cleanup for POSIX FD handle type)
        if (!entry->isImportedFromPeer && entry->desc.local.shareableHandleValid &&
            entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
            entry->desc.local.shareableHandle.fd >= 0) {
          close(entry->desc.local.shareableHandle.fd);
          entry->desc.local.shareableHandle.fd = -1;
          entry->desc.local.shareableHandleValid = false;
        }

        // Only local entries have exportedPeerRanks (imported entries use desc.imported union member)
        if (!entry->isImportedFromPeer && entry->desc.local.exportedPeerRanks != nullptr) {
          free(entry->desc.local.exportedPeerRanks);
        }

        // Save values before unlock for logging (may be unused if TRACE is compiled out)
        found = true;
        entrySize = entry->size;
        numEntries = manager->numEntries;
        isImportedFromPeer = entry->isImportedFromPeer;
        memType = entry->memType;
        if (info != nullptr) {
          info->memType = entry->memType;
          info->dynMemState = entry->state;
          info->dynMemSize = entry->size;
        }

        free(entry);
        break;
      }
      prev = entry;
      entry = entry->next;
    }
  } // lock_guard automatically releases mutex

  // Update statistics for the dynamic entry we just removed (if any)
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
      }
    }

    TRACE(NCCL_ALLOC, "MemManager: Untrack ptr=%p size=%zu entries=%d", ptr, entrySize, numEntries);
  }

  return ncclSuccess;
}

// Decrement the persistent-memory counter. No linked-list traversal.
ncclResult_t ncclMemUntrackPersist(struct ncclMemManager* manager, void* ptr, size_t size) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;

  // Atomic check to avoid touching a destroyed manager
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot untrack persistent allocation ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }

  if (size > 0) {
    (void)COMPILER_ATOMIC_SUB_FETCH(&manager->totalPersist, size, std::memory_order_relaxed);
    TRACE(NCCL_ALLOC, "MemManager: Untrack Persistent ptr=%p size=%zu", ptr, size);
  }

  return ncclSuccess;
}

// Track that a buffer is being shared with a peer (for suspend/resume coordination)
// NOTE: Only for dynamic memory (scratch/offload) that's in the linked list.
// Persistent memory doesn't need export tracking since it's never suspended.
// Call this after allocating dynamic memory and the peer imports it.
ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank) {
  if (ncclParamMemManagerDisable()) return ncclSuccess;
  if (manager == nullptr || ptr == nullptr) return ncclInternalError;
  if (manager->vcommPool != nullptr && vcommPoolMarkIpcExported(manager->vcommPool, ptr) == VCOMM_SUCCESS) return ncclSuccess;
  if (!COMPILER_ATOMIC_LOAD(&manager->initialized, std::memory_order_acquire)) {
    WARN("MemManager: Cannot mark export for ptr=%p, manager not initialized", ptr);
    return ncclInternalError;
  }
  std::lock_guard<std::mutex> lock(manager->lock);

  // Find entry in linked list (only contains scratch/offload, not persistent)
  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr && entry->ptr != ptr) {
    entry = entry->next;
  }

  if (entry == nullptr) {
    WARN("MemManager: Cannot mark export for ptr=%p - not found in tracked entries. "
         "Only dynamic memory (scratch/offload) needs export tracking for suspend/resume.",
         ptr);
    return ncclInternalError;
  }

  // Verify this is a local entry, not an imported one
  if (entry->isImportedFromPeer) {
    WARN("MemManager: Cannot mark export for ptr=%p - this is an imported buffer, not a local one", ptr);
    return ncclInternalError;
  }

  // Check if peer already exists
  for (int i = 0; i < entry->desc.local.numExportedPeers; i++) {
    if (entry->desc.local.exportedPeerRanks[i] == peerRank) {
      WARN("MemManager: Buffer ptr=%p already exported to peer rank %d", ptr, peerRank);
      return ncclInternalError;
    }
  }

  if (entry->desc.local.numExportedPeers >= entry->desc.local.exportedPeersCapacity) {
    int newCapacity = entry->desc.local.exportedPeersCapacity == 0 ? NCCL_MEM_EXPORT_PEERS_INIT :
                                                                     entry->desc.local.exportedPeersCapacity * 2;
    ncclResult_t ret =
      ncclRealloc(&entry->desc.local.exportedPeerRanks, entry->desc.local.exportedPeersCapacity, newCapacity);
    if (ret != ncclSuccess) {
      WARN("MemManager: Failed to grow exportedPeerRanks array for ptr=%p", ptr);
      return ret;
    }
    entry->desc.local.exportedPeersCapacity = newCapacity;
  }

  // Add peer to export list
  entry->desc.local.exportedPeerRanks[entry->desc.local.numExportedPeers++] = peerRank;

  TRACE(NCCL_ALLOC, "MemManager: ExportToPeer ptr=%p peerRank=%d numExportedPeers=%d", ptr, peerRank,
        entry->desc.local.numExportedPeers);
  return ncclSuccess;
}

/*
 * Internal: Suspend all dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Unmap all peer-imported buffers
 * 2. Second pass: Offload local buffers to CPU and suspend physical memory
 */
ncclResult_t ncclCommMemSuspend(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Suspend failed, memory manager is disabled");
    return ncclInvalidUsage;
  }
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclInvalidUsage;
  ncclMemManager* manager = comm->memManager;

  if (manager->released) {
    WARN("MemManager: Already suspended");
    return ncclInvalidUsage;
  }
  if (manager->vcommPool != nullptr && manager->numEntries == 0) {
    return ncclCommSuspendBatchWithWorld(&comm, 1, nullptr, NCCL_SUSPEND_MEM);
  }

  ncclResult_t ret = ncclSuccess;
  size_t releasedScratch = 0;
  size_t releasedOffload = 0;
  size_t releasedPeerImport = 0;
  int releasedCount = 0;
  int peerImportCount = 0;
  ncclDynMemEntry* entry = nullptr;

  CUDACHECK(cudaDeviceSynchronize());
  if (comm->proxyState) {
    while (COMPILER_ATOMIC_LOAD(&comm->proxyState->progressState.active, std::memory_order_acquire) != nullptr) std::this_thread::yield();
  }
  NCCLCHECKGOTO(bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF), ret, fail);

  // Step 1: Unmap all peer-imported buffers first
  entry = manager->entries;
  while (entry != nullptr) {
    if (entry->isImportedFromPeer && entry->state == ncclDynMemStateActive) {
      TRACE(NCCL_ALLOC, "MemManager: Unmapping peer-imported buffer ptr=%p from rank %d", entry->ptr,
            entry->desc.imported.ownerRank);

      // Unmap our local mapping of the peer's memory
      CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));

      // Release our reference to the peer's handle if we have one
      // For same-process imports, handle may be 0 if the reference was already released after mapping
      if (entry->handle != 0) {
        CUCHECKIGNORE(cuMemRelease(entry->handle));
        entry->handle = 0;  // Clear invalid handle
      }

      entry->state = ncclDynMemStateReleased;
      releasedPeerImport += entry->size;
      peerImportCount++;
    }
    entry = entry->next;
  }

  // Step 2: Offload and release local memory
  entry = manager->entries;
  while (entry != nullptr) {
    // Skip buffer imported from peer
    if (entry->isImportedFromPeer) {
      entry = entry->next;
      continue;
    }

    // Skip already released
    if (entry->state == ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    // For OFFLOAD type: copy to CPU backup first
    if (entry->memType == ncclMemOffload) {
      NCCLCHECKGOTO(ncclCudaHostCalloc((char**)&entry->cpuBackup, entry->size), ret, fail);
      if (entry->cpuBackup == nullptr) {
        WARN("MemManager: Failed to allocate CPU backup for offload");
        ret = ncclSystemError;
        goto fail;
      }

      // Copy GPU to CPU
      cudaError_t err = cudaMemcpy(entry->cpuBackup, entry->ptr, entry->size, cudaMemcpyDeviceToHost);
      if (err != cudaSuccess) {
        ncclCudaHostFree(entry->cpuBackup);
        entry->cpuBackup = nullptr;
        WARN("MemManager: Failed to copy to CPU backup: %s", cudaGetErrorString(err));
        ret = ncclUnhandledCudaError;
        goto fail;
      }

      manager->cpuBackupUsage += entry->size;
      releasedOffload += entry->size;
    } else {
      releasedScratch += entry->size;
    }

    // Close the shareable FD if valid (for POSIX handles)
    if (entry->desc.local.shareableHandleValid && entry->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
        entry->desc.local.shareableHandle.fd >= 0) {
      close(entry->desc.local.shareableHandle.fd);
      entry->desc.local.shareableHandle.fd = -1;
      entry->desc.local.shareableHandleValid = false;
    }

    // Unmap physical memory but keep virtual address reservation
    CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));

    // Release physical memory handle
    CUCHECKIGNORE(cuMemRelease(entry->handle));
    entry->handle = 0;  // Clear invalid handle

    entry->state = ncclDynMemStateReleased;
    releasedCount++;

    entry = entry->next;
  }

  if (manager->vcommPool != nullptr && vcommPoolSuspend(manager->vcommPool) != VCOMM_SUCCESS) {
    ret = ncclInternalError; goto fail;
  }
  manager->released = 1;

  INFO(NCCL_ALLOC,
       "MemManager: rank %d suspended %d local + %d peer entries (scratch=%zu, offload=%zu, peerImport=%zu, "
       "cpuBackup=%zu)",
       comm->rank, releasedCount, peerImportCount, releasedScratch, releasedOffload, releasedPeerImport,
       manager->cpuBackupUsage);

  return ncclSuccess;

fail:
  return ret;
}

/*
 * Internal: Resume previously suspended dynamic memory with P2P coordination
 *
 * Order of operations:
 * 1. First pass: Resume local memory (re-allocate, re-map, restore offloaded data)
 * 2. Exchange: AllGather new handle info for P2P buffers
 * 3. Second pass: Re-import peer buffers using new handles
 */
ncclResult_t ncclCommMemResume(struct ncclComm* comm) {
  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: Resume failed, memory manager is disabled");
    return ncclInvalidUsage;
  }
  if (comm == nullptr) return ncclInvalidArgument;
  if (comm->memManager == nullptr) return ncclInvalidUsage;
  ncclMemManager* manager = comm->memManager;

  if (!manager->released) {
    WARN("MemManager: Not in suspended state");
    return ncclInvalidUsage;
  }
  if (manager->vcommPool != nullptr && manager->numEntries == 0) {
    return ncclCommResumeBatchWithWorld(&comm, 1, nullptr);
  }

  ncclResult_t ret = ncclSuccess;
  int restoredLocalCount = 0;
  if (manager->vcommPool != nullptr && vcommPoolResume(manager->vcommPool) != VCOMM_SUCCESS) {
    return ncclInternalError;
  }
  int restoredPeerCount = 0;
  size_t restoredLocalBytes = 0;
  size_t restoredPeerBytes = 0;

  int localBroadcastCount = 0;
  int* allCounts = nullptr;
  int totalInfoCount = 0;
  ncclDynMemP2pHandleInfo* localInfos = nullptr;
  ncclDynMemP2pHandleInfo* allInfos = nullptr;

  // Step 1: Restore all local memory
  ncclDynMemEntry* entry = manager->entries;
  while (entry != nullptr) {
    // Skip peer-imported entries
    if (entry->isImportedFromPeer) {
      entry = entry->next;
      continue;
    }

    // Skip entries that weren't released
    if (entry->state != ncclDynMemStateReleased) {
      entry = entry->next;
      continue;
    }

    // Re-create physical allocation
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = entry->cudaDev;
    prop.requestedHandleTypes = entry->handleType;

    CUmemGenericAllocationHandle newHandle;
    CUCHECKGOTO(cuMemCreate(&newHandle, entry->size, &prop, 0), ret, fail);

    // Re-map to the same virtual address and set access permissions for local device
    ret = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, entry->cudaDev);
    if (ret != ncclSuccess) {
      CUCHECKIGNORE(cuMemRelease(newHandle));
      entry->handle = 0;  // Clear to avoid dangling handle
      goto fail;
    }

    // Restore peer access for all previously exported peers
    for (int i = 0; i < entry->desc.local.numExportedPeers; i++) {
      int peerRank = entry->desc.local.exportedPeerRanks[i];
      if (peerRank >= 0 && peerRank < comm->nRanks) {
        // Only set access for peers on the same node and same process
        if (comm->peerInfo[peerRank].pidHash == comm->peerInfo[comm->rank].pidHash &&
            comm->peerInfo[peerRank].hostHash == comm->peerInfo[comm->rank].hostHash) {
          int peerDev = comm->peerInfo[peerRank].cudaDev;
          CUmemAccessDesc peerAccessDesc = {};
          peerAccessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
          peerAccessDesc.location.id = peerDev;
          peerAccessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
          CUCHECKIGNORE(cuMemSetAccess((CUdeviceptr)entry->ptr, entry->size, &peerAccessDesc, 1));
          TRACE(NCCL_ALLOC, "MemManager: Restored peer access for ptr=%p to rank %d dev %d", entry->ptr, peerRank,
                peerDev);
        }
      }
    }

    // Update handle
    entry->handle = newHandle;

    // For OFFLOAD type: restore data from CPU backup
    if (entry->memType == ncclMemOffload && entry->cpuBackup != NULL) {
      cudaError_t err = cudaMemcpy(entry->ptr, entry->cpuBackup, entry->size, cudaMemcpyHostToDevice);
      if (err != cudaSuccess) {
        WARN("MemManager: Failed to restore from CPU backup: %s (backup preserved)", cudaGetErrorString(err));
        ret = ncclUnhandledCudaError;
        goto fail;
      }
      // Free CPU backup on successful restore
      ncclCudaHostFree(entry->cpuBackup);
      entry->cpuBackup = nullptr;
      manager->cpuBackupUsage -= entry->size;
    }

    entry->desc.local.shareableHandleValid = false;
    if (entry->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
      CUresult exportRet = CUPFN(cuMemExportToShareableHandle(&entry->desc.local.shareableHandle.fabricHandle,
                                                              newHandle, CU_MEM_HANDLE_TYPE_FABRIC, 0));
      if (exportRet != CUDA_SUCCESS) {
        WARN("MemManager: cuMemExportToShareableHandle (FABRIC) failed for ptr=%p", entry->ptr);
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)entry->ptr, entry->size));
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        ret = ncclUnhandledCudaError;
        goto fail;
      }
      entry->desc.local.shareableHandleValid = true;
    }

    entry->state = ncclDynMemStateActive;
    restoredLocalCount++;
    restoredLocalBytes += entry->size;

    TRACE(NCCL_ALLOC, "MemManager: Resumed local buffer ptr=%p size=%zu numExportedPeers=%d", entry->ptr, entry->size,
          entry->desc.local.numExportedPeers);

    entry = entry->next;
  }

  // Step 2: Barrier to ensure all ranks have resumed their local memory
  if (comm->bootstrap != nullptr) {
    INFO(NCCL_ALLOC, "MemManager: rank %d resumed %d local entries, waiting at barrier", comm->rank,
         restoredLocalCount);
    ret = bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xBEEF);
    if (ret != ncclSuccess) {
      WARN("MemManager: Barrier failed during resume");
      return ret;
    }
  }

  /*
   * Step 3: Exchange new handle info for P2P coordination
   *
   * Each rank broadcasts info about its local buffers that have peers.
   * We use a simple approach: each rank sends to all peers that imported its buffers.
   */

  // Count local buffers that have peers (need to broadcast new handle info)
  localBroadcastCount = 0;
  entry = manager->entries;
  while (entry != nullptr) {
    if (!entry->isImportedFromPeer && entry->desc.local.numExportedPeers > 0 && entry->state == ncclDynMemStateActive) {
      localBroadcastCount++;
    }
    entry = entry->next;
  }

  // Gather counts from all ranks using AllGather
  if (comm->bootstrap != nullptr && comm->nRanks > 1) {
    // Allocate buffer for all counts
    allCounts = (int*)malloc(comm->nRanks * sizeof(int));
    if (allCounts == nullptr) {
      WARN("MemManager: Failed to allocate allCounts");
      return ncclSystemError;
    }
    memset(allCounts, 0, comm->nRanks * sizeof(int));
    allCounts[comm->rank] = localBroadcastCount;

    // AllGather counts: each rank contributes sizeof(int) at its position
    ret = bootstrapAllGather(comm->bootstrap, allCounts, sizeof(int));
    if (ret != ncclSuccess) {
      free(allCounts);
      WARN("MemManager: AllGather counts failed");
      return ret;
    }

    // Calculate total and offsets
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
      // Prepare local info to send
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
            // For FABRIC: copy the exported fabric handle (can be shared directly)
            if (entry->desc.local.shareableHandleValid) {
              memcpy(&localInfos[idx].fabricHandle, &entry->desc.local.shareableHandle.fabricHandle,
                     sizeof(CUmemFabricHandle));
            } else {
              ATTN("MemManager: FABRIC handle not valid for entry ptr=%p", entry->ptr);
            }
          } else {
            // For POSIX FD: store the cuMem handle (for FD conversion via proxy)
            memcpy(&localInfos[idx].handleData, &entry->handle, sizeof(CUmemGenericAllocationHandle));
          }

          idx++;
        }
        entry = entry->next;
      }

      // Allocate buffer for all infos
      allInfos = (ncclDynMemP2pHandleInfo*)malloc(totalInfoCount * sizeof(ncclDynMemP2pHandleInfo));
      if (allInfos == nullptr) {
        free(allCounts);
        free(offsets);
        free(localInfos);
        return ncclSystemError;
      }

      // Copy local data to correct position
      if (localBroadcastCount > 0) {
        memcpy(allInfos + offsets[comm->rank], localInfos, localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
      }

      // Exchange using Send/Recv (send first, then receive to avoid deadlock)
      for (int r = 0; r < comm->nRanks; r++) {
        if (r != comm->rank && localBroadcastCount > 0) {
          ret = bootstrapSend(comm->bootstrap, r, 0xFEED, localInfos,
                              localBroadcastCount * sizeof(ncclDynMemP2pHandleInfo));
          if (ret != ncclSuccess) {
            WARN("MemManager: Send to rank %d failed - handle exchange incomplete", r);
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
            WARN("MemManager: Recv from rank %d failed - handle exchange incomplete", r);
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

  /*
   * Step 4: Re-import peer buffers using exchanged handle info
   */

  entry = manager->entries;
  while (entry != nullptr) {
    if (entry->isImportedFromPeer && entry->state == ncclDynMemStateReleased) {
      // Find matching info from AllGather results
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
        ATTN("MemManager: Could not find matching handle info for ptr=%p from rank %d", entry->ptr,
             entry->desc.imported.ownerRank);
        entry = entry->next;
        continue;
      }

      TRACE(NCCL_ALLOC, "MemManager: Re-importing peer buffer ptr=%p from rank %d (owner ptr=%p)", entry->ptr,
            entry->desc.imported.ownerRank, matchedInfo->ptr);

      CUmemGenericAllocationHandle newHandle;
      CUresult curet;

      if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        // POSIX FD handles only work within the same node - check hostHash
        if (comm->peerInfo && comm->peerInfoValid &&
            comm->peerInfo[entry->desc.imported.ownerRank].hostHash != comm->peerInfo[comm->rank].hostHash) {
          ATTN("MemManager: Cannot re-import peer buffer from rank %d (different node) using POSIX FD - skipping",
               entry->desc.imported.ownerRank);
          entry = entry->next;
          continue;
        }

        // For POSIX FD: We need to get the FD from the owner
        // Use proxy to convert cuMem handle to FD
        ncclIpcFd fd = NCCL_INVALID_IPC_FD;

        // The handleData contains the cuMem handle - request FD conversion
        ret = ncclProxyClientGetFdBlocking(comm, entry->desc.imported.ownerRank, &matchedInfo->handleData, &fd);
        if (ret != ncclSuccess || fd < 0) {
          ATTN("MemManager: Failed to get FD from rank %d for ptr=%p", entry->desc.imported.ownerRank, entry->ptr);
          entry = entry->next;
          continue;
        }

        curet = CUPFN(cuMemImportFromShareableHandle(&newHandle, (void*)(uintptr_t)fd,
                                                     CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
        ncclIpcFdClose(fd);
      } else if (matchedInfo->handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
        // For FABRIC: Import directly using the fabric handle
        curet =
          CUPFN(cuMemImportFromShareableHandle(&newHandle, &matchedInfo->fabricHandle, CU_MEM_HANDLE_TYPE_FABRIC));
      } else {
        ATTN("MemManager: Unknown handle type %d for peer import", matchedInfo->handleType);
        entry = entry->next;
        continue;
      }

      if (curet != CUDA_SUCCESS) {
        ATTN("MemManager: cuMemImportFromShareableHandle failed for ptr=%p (curet=%d)", entry->ptr, curet);
        entry = entry->next;
        continue;
      }

      // Re-map to the same virtual address and set access permissions
      ncclResult_t mapResult = ncclCuMemMapAndSetAccess(entry->ptr, entry->size, newHandle, comm->cudaDev);
      if (mapResult != ncclSuccess) {
        CUCHECKIGNORE(cuMemRelease(newHandle));
        entry->handle = 0;
        ATTN("MemManager: ncclCuMemMapAndSetAccess failed for re-imported ptr=%p", entry->ptr);
        entry = entry->next;
        continue;
      }

      entry->handle = newHandle;
      entry->state = ncclDynMemStateActive;
      restoredPeerCount++;
      restoredPeerBytes += entry->size;

      TRACE(NCCL_ALLOC, "MemManager: Successfully re-imported peer buffer ptr=%p from rank %d", entry->ptr,
            entry->desc.imported.ownerRank);
    }
    entry = entry->next;
  }

  manager->released = 0;

  // Final barrier to ensure all ranks have completed peer import setup
  if (comm->bootstrap != nullptr) {
    INFO(NCCL_ALLOC, "MemManager: rank %d resumed %d local + %d peer entries (%zu + %zu bytes)", comm->rank,
         restoredLocalCount, restoredPeerCount, restoredLocalBytes, restoredPeerBytes);
    ret = bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xCAFE);
    if (ret != ncclSuccess) {
      // Cleanup
      free(allCounts);
      free(localInfos);
      free(allInfos);
      WARN("MemManager: Final barrier failed during resume");
      return ret;
    }
  }

  // Cleanup
  free(allCounts);
  free(localInfos);
  free(allInfos);

  return ncclSuccess;

fail:
  free(allCounts);
  free(localInfos);
  free(allInfos);
  if (ret == ncclSuccess && manager->vcommPool != nullptr) {
    ret = bootstrapBarrier(comm->bootstrap, comm->rank, comm->nRanks, 0xCAFE);
  }
  return ret;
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
      WARN("MemManager: Suspend not supported, memory manager is disabled");
      ret = ncclInvalidUsage;
      goto fail;
    }
    // Check if manager is shared
    if (comm->memManager && comm->memManager->refCount > 1) {
      WARN("Memory suspend not supported with split_share communicators (refCount=%d)", comm->memManager->refCount);
      ret = ncclInvalidUsage;
      goto fail;
    }
    INFO(NCCL_INIT, "ncclCommSuspend: rank %d suspending memory", comm->rank);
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
      ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister); // Reuse to avoid creating a new task type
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
    WARN("MemManager: Resume not supported, memory manager is disabled");
    ret = ncclInvalidUsage;
    goto fail;
  }
  // Check if manager is shared
  if (comm->memManager && comm->memManager->refCount > 1) {
    WARN("Memory resume not supported with split_share communicators (refCount=%d)", comm->memManager->refCount);
    ret = ncclInvalidUsage;
    goto fail;
  }
  INFO(NCCL_INIT, "ncclCommResume: rank %d resuming all resources", comm->rank);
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
    ncclGroupCommJoin(comm, ncclGroupTaskTypeSymRegister); // Reuse to avoid creating a new task type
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

NCCL_API(ncclResult_t, ncclCommMemStats, ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value);
ncclResult_t ncclCommMemStats(ncclComm_t comm, ncclCommMemStat_t stat, uint64_t* value) {
  NCCL_NVTX3_FUNC_RANGE;

  NCCLCHECK(CommCheck(comm, "ncclCommMemStats", "comm"));
  NCCLCHECK(ncclCommEnsureReady(comm));
  if (value == nullptr) return ncclInvalidArgument;

  if (ncclParamMemManagerDisable()) {
    WARN("MemManager: MemStats not supported, memory manager is disabled");
    return ncclInvalidUsage;
  }

  if (comm->memManager == nullptr) {
    uint64_t symTotal = 0, symSusp = 0;
    ncclDevrWindowMemStats(comm, &symTotal, &symSusp);
    if (stat == ncclStatGpuMemTotal) {
      *value = symTotal;
    } else if (stat == ncclStatGpuMemSuspend) {
      *value = symSusp;
    } else if (stat == ncclStatGpuMemSuspended) {
      *value = (comm->devrState.memHead != nullptr && comm->devrState.memHead->vcommSuspended) ? 1 : 0;
    } else {
      *value = 0;
    }
    return ncclSuccess;
  }

  ncclMemManager* manager = comm->memManager;
  vcommPoolStats_t vs = {};
  if (manager->vcommPool) vcommPoolGetStats(manager->vcommPool, &vs);
  size_t nvlsSuspendableBytes = 0;
#if CUDART_VERSION >= 12010
  if (comm->nvlsSupport && comm->nvlsResources && comm->nvlsResources->inited) {
    nvlsSuspendableBytes += comm->nvlsResources->dataUc.size;
    const char* resEnv = getenv("VCOMM_POOL_STATEFUL_RESIDENT_MB");
    int resMb = (resEnv && *resEnv) ? atoi(resEnv) : 0;
    if (resMb == 0) nvlsSuspendableBytes += comm->nvlsResources->creditUc.size;
  }
#endif
  size_t rawPersist = COMPILER_ATOMIC_LOAD(&manager->totalPersist, std::memory_order_relaxed);
  size_t effPersist = (rawPersist > nvlsSuspendableBytes) ? (rawPersist - nvlsSuspendableBytes) : 0;
  uint64_t symTotalBytes = 0, symSuspBytes = 0;
  ncclDevrWindowMemStats(comm, &symTotalBytes, &symSuspBytes);
  switch (stat) {
  case ncclStatGpuMemTotal:
    *value = rawPersist +
             COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed) + vs.total_aligned_bytes +
             vs.total_ctrl_compacted_bytes + symTotalBytes;
    return ncclSuccess;
  case ncclStatGpuMemPersist:
    *value = effPersist + vs.total_ctrl_compacted_bytes;
    return ncclSuccess;
  case ncclStatGpuMemSuspend:
    *value = COMPILER_ATOMIC_LOAD(&manager->totalScratch, std::memory_order_relaxed) +
             COMPILER_ATOMIC_LOAD(&manager->totalOffload, std::memory_order_relaxed) + vs.total_aligned_bytes +
             nvlsSuspendableBytes + symSuspBytes;
    return ncclSuccess;
  case ncclStatGpuMemSuspended:
    *value = manager->released ? 1 : 0;
    return ncclSuccess;
  case ncclStatOffloadPayload:
    *value = vs.total_live_payload + vs.total_ctrl_compacted_payload;
    return ncclSuccess;
  case ncclStatHostArenaPoolBytes:
    *value = vs.host_arena_bytes;
    return ncclSuccess;
  default:
    return ncclInvalidArgument;
  }
}

namespace {

struct VCommNvlsSavedState {
  int suspRefs = 0;
  size_t dataSavedSize = 0;
  size_t creditSavedSize = 0;
  size_t creditPayloadBytes = 0;
  void* creditHostBuf = nullptr;
};

static std::mutex g_vcommNvlsMtx;
static std::unordered_map<struct ncclNvlsSharedRes*, VCommNvlsSavedState> g_vcommNvlsMap;

struct VCommRankEndpoint {
  uint64_t hostHash;
  uint64_t pidHash;
  int cudaDev;
  bool operator<(const VCommRankEndpoint& o) const {
    if (hostHash != o.hostHash) return hostHash < o.hostHash;
    if (pidHash != o.pidHash) return pidHash < o.pidHash;
    return cudaDev < o.cudaDev;
  }
  bool operator==(const VCommRankEndpoint& o) const {
    return hostHash == o.hostHash && pidHash == o.pidHash && cudaDev == o.cudaDev;
  }
};

static inline uint64_t rawHostHash(ncclComm_t c, int r) {
  return c->peerInfo[r].hostHash - c->commHash;
}

static inline uint64_t rawPidHash(ncclComm_t c, int r) {
  return c->peerInfo[r].pidHash - c->commHash;
}

static std::vector<VCommRankEndpoint> buildWorldEndpointSig(ncclComm_t c) {
  std::vector<VCommRankEndpoint> v;
  if (!c || !c->peerInfo) return v;
  v.reserve((size_t)c->nRanks);
  for (int r = 0; r < c->nRanks; r++) {
    v.push_back({rawHostHash(c, r), rawPidHash(c, r), c->peerInfo[r].cudaDev});
  }
  std::sort(v.begin(), v.end());
  return v;
}

static std::vector<VCommRankEndpoint> buildLocalEndpointSig(ncclComm_t c) {
  std::vector<VCommRankEndpoint> v;
  if (!c || !c->peerInfo || !c->localRankToRank) return v;
  v.reserve((size_t)c->localRanks);
  for (int lr = 0; lr < c->localRanks; lr++) {
    int r = c->localRankToRank[lr];
    v.push_back({rawHostHash(c, r), rawPidHash(c, r), c->peerInfo[r].cudaDev});
  }
  std::sort(v.begin(), v.end());
  return v;
}

struct VCommWirePoolEntry {
  uint64_t ownerPidHash;
  int32_t ownerCudaDev;
  int32_t handleType;
  uint64_t ownerSlabBase;
  int32_t numChunks;
  int32_t extraOffset;
  vcommIpcExportChunk_t chunk0;
};

static constexpr int VCOMM_WIRE_INLINE_POOLS = 16;

struct VCommNodePacket {
  int32_t numPools;
  int32_t numExtraChunks;
  VCommWirePoolEntry inlinePools[VCOMM_WIRE_INLINE_POOLS];
};

struct VCommSlabKey {
  uint64_t pidHash;
  int cudaDev;
  uint64_t slabBase;
  bool operator==(const VCommSlabKey& o) const {
    return pidHash == o.pidHash && cudaDev == o.cudaDev && slabBase == o.slabBase;
  }
};

struct VCommSlabKeyHash {
  size_t operator()(const VCommSlabKey& k) const {
    size_t h1 = std::hash<uint64_t>{}(k.pidHash);
    size_t h2 = std::hash<int>{}(k.cudaDev);
    size_t h3 = std::hash<uint64_t>{}(k.slabBase);
    return h1 ^ (h2 * 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2)) ^ (h3 << 1);
  }
};

struct VCommResolvedSlab {
  int handleType = 0;
  std::vector<vcommIpcExportChunk_t> chunks;
};

} // namespace

static void ncclVCommCleanupNvlsState(struct ncclComm* comm) {
#if CUDART_VERSION >= 12010
  if (!comm || !comm->nvlsResources) return;
  std::lock_guard<std::mutex> lk(g_vcommNvlsMtx);
  auto it = g_vcommNvlsMap.find(comm->nvlsResources);
  if (it != g_vcommNvlsMap.end() && comm->nvlsResources->refCount <= 1) {
    if (it->second.creditHostBuf) cudaFreeHost(it->second.creditHostBuf);
    g_vcommNvlsMap.erase(it);
  }
#else
  (void)comm;
#endif
}

static ncclResult_t ncclVCommThinBatchBarrier(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int tag) {
  if (worldComm != nullptr) {
    return bootstrapBarrier(worldComm->bootstrap, worldComm->rank, worldComm->nRanks, tag);
  }
  // Deduplicate communicators covering the exact same set of cluster endpoints (works on 4x8=32 GPUs too!)
  std::vector<ncclComm_t> reps;
  std::vector<std::vector<VCommRankEndpoint>> repSigs;
  for (int k = 0; k < nComms; k++) {
    if (!comms[k] || !comms[k]->bootstrap) continue;
    auto sig = buildWorldEndpointSig(comms[k]);
    bool dup = false;
    for (size_t j = 0; j < repSigs.size(); j++) {
      if (!sig.empty() && sig == repSigs[j]) {
        if (comms[k]->commHash < reps[j]->commHash) reps[j] = comms[k];
        dup = true;
        break;
      }
    }
    if (!dup) {
      reps.push_back(comms[k]);
      repSigs.push_back(std::move(sig));
    }
  }
  if (reps.size() <= 1) {
    return reps.empty() ? ncclSuccess : bootstrapBarrier(reps[0]->bootstrap, reps[0]->rank, reps[0]->nRanks, tag);
  }
  std::vector<ncclResult_t> errs(reps.size(), ncclSuccess);
  std::vector<std::thread> ths;
  for (size_t i = 0; i < reps.size(); i++) {
    ths.emplace_back([&, i]() { errs[i] = bootstrapBarrier(reps[i]->bootstrap, reps[i]->rank, reps[i]->nRanks, tag); });
  }
  for (auto& t : ths) t.join();
  for (ncclResult_t e : errs) if (e != ncclSuccess) return e;
  return ncclSuccess;
}

static ncclResult_t ncclVCommSuspendNvlsBatch(ncclComm_t* comms, int nComms, bool* outAnyNvls) {
#if CUDART_VERSION >= 12010
  const char* resEnv = getenv("VCOMM_POOL_STATEFUL_RESIDENT_MB");
  int resMb = (resEnv && *resEnv) ? atoi(resEnv) : 0;
  for (int k = 0; k < nComms; k++) {
    ncclComm_t c = comms[k];
    if (!c || !c->nvlsSupport || !c->nvlsResources || !c->nvlsResources->inited) continue;
    struct ncclNvlsSharedRes* res = c->nvlsResources;
    std::lock_guard<std::mutex> lk(g_vcommNvlsMtx);
    VCommNvlsSavedState& st = g_vcommNvlsMap[res];
    if (++st.suspRefs < res->refCount) continue;

    if (res->dataUc.ptr != nullptr && res->dataUc.handle != 0 && res->dataUc.size > 0) {
      if (ncclMcPartitionUnbind(&res->dataPartition, 0, res->dataUc.size) == ncclSuccess) {
        CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)res->dataUc.ptr, res->dataUc.size));
        CUCHECKIGNORE(cuMemRelease(res->dataUc.handle));
        res->dataUc.handle = 0;
        st.dataSavedSize = res->dataUc.size;
        *outAnyNvls = true;
      }
    }
    if (resMb == 0 && res->creditUc.ptr != nullptr && res->creditUc.handle != 0 && res->creditUc.size > 0) {
      size_t credLive = std::min<size_t>(res->creditUc.size, (size_t)res->nChannels * 2 * 64 * (size_t)res->nHeads);
      if (credLive > 0) {
        if (!st.creditHostBuf) {
          cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
          cudaThreadExchangeStreamCaptureMode(&mode);
          if (cudaHostAlloc(&st.creditHostBuf, credLive, cudaHostAllocDefault) != cudaSuccess) st.creditHostBuf = nullptr;
          cudaThreadExchangeStreamCaptureMode(&mode);
        }
        if (st.creditHostBuf &&
            cudaMemcpy(st.creditHostBuf, res->creditUc.ptr, credLive, cudaMemcpyDeviceToHost) == cudaSuccess &&
            ncclMcPartitionUnbind(&res->creditPartition, 0, res->creditUc.size) == ncclSuccess) {
          CUCHECKIGNORE(cuMemUnmap((CUdeviceptr)res->creditUc.ptr, res->creditUc.size));
          CUCHECKIGNORE(cuMemRelease(res->creditUc.handle));
          res->creditUc.handle = 0;
          st.creditSavedSize = res->creditUc.size;
          st.creditPayloadBytes = credLive;
          *outAnyNvls = true;
        }
      }
    }
  }
#else
  (void)comms;
  (void)nComms;
  (void)outAnyNvls;
#endif
  return ncclSuccess;
}

static ncclResult_t ncclVCommResumeNvlsBatch(ncclComm_t* comms, int nComms) {
#if CUDART_VERSION >= 12010
  std::vector<struct ncclNvlsSharedRes*> toBind;
  {
    std::lock_guard<std::mutex> lk(g_vcommNvlsMtx);
    for (int k = 0; k < nComms; k++) {
      ncclComm_t c = comms[k];
      if (!c || !c->nvlsSupport || !c->nvlsResources || !c->nvlsResources->inited) continue;
      struct ncclNvlsSharedRes* res = c->nvlsResources;
      auto it = g_vcommNvlsMap.find(res);
      if (it == g_vcommNvlsMap.end() || it->second.suspRefs <= 0) continue;
      if (--it->second.suspRefs > 0) continue;

      CUmemAllocationProp ucprop = {};
      ucprop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
      ucprop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
      ucprop.location.id = c->cudaDev;
      ucprop.requestedHandleTypes = ncclCuMemHandleType;

      if (res->creditUc.ptr != nullptr && res->creditUc.handle == 0 && res->creditUc.size > 0) {
        CUmemGenericAllocationHandle newCred = 0;
        CUCHECK(cuMemCreate(&newCred, res->creditUc.size, &ucprop, 0));
        CUCHECK(cuMemMap((CUdeviceptr)res->creditUc.ptr, res->creditUc.size, 0, newCred, 0));
        CUCHECK(cuMemSetAccess((CUdeviceptr)res->creditUc.ptr, res->creditUc.size, &res->accessDesc, 1));
        CUDACHECK(cudaMemset(res->creditUc.ptr, 0, res->creditUc.size));
        if (it->second.creditHostBuf && it->second.creditPayloadBytes > 0) {
          CUDACHECK(cudaMemcpy(res->creditUc.ptr, it->second.creditHostBuf, it->second.creditPayloadBytes,
                               cudaMemcpyHostToDevice));
        }
        res->creditUc.handle = newCred;
      }
      if (res->dataUc.ptr != nullptr && res->dataUc.handle == 0 && res->dataUc.size > 0) {
        CUmemGenericAllocationHandle newData = 0;
        CUCHECK(cuMemCreate(&newData, res->dataUc.size, &ucprop, 0));
        CUCHECK(cuMemMap((CUdeviceptr)res->dataUc.ptr, res->dataUc.size, 0, newData, 0));
        CUCHECK(cuMemSetAccess((CUdeviceptr)res->dataUc.ptr, res->dataUc.size, &res->accessDesc, 1));
        CUDACHECK(cudaMemset(res->dataUc.ptr, 0, res->dataUc.size));
        res->dataUc.handle = newData;
      }
      if (it->second.creditSavedSize > 0 || it->second.dataSavedSize > 0) {
        toBind.push_back(res);
      }
    }
  }

  if (!toBind.empty()) {
    // Suspend's 0xBEF0 post-unmap barrier guarantees all peers unbound before Resume begins,
    // and Resume's 0xCAFE barrier guarantees all peers finish binding before kernels launch.
    std::lock_guard<std::mutex> lk(g_vcommNvlsMtx);
    for (struct ncclNvlsSharedRes* res : toBind) {
      auto it = g_vcommNvlsMap.find(res);
      if (it == g_vcommNvlsMap.end()) continue;
      if (it->second.creditSavedSize > 0 && res->creditUc.handle != 0) {
        NCCLCHECK(ncclMcPartitionBindMem(&res->creditPartition, 0, res->creditUc.handle, 0, res->creditUc.size));
        it->second.creditSavedSize = 0;
      }
      if (it->second.dataSavedSize > 0 && res->dataUc.handle != 0) {
        NCCLCHECK(ncclMcPartitionBindMem(&res->dataPartition, 0, res->dataUc.handle, 0, res->dataUc.size));
        it->second.dataSavedSize = 0;
      }
    }
  }
#else
  (void)comms;
  (void)nComms;
#endif
  return ncclSuccess;
}

static ncclResult_t ncclVCommGatherDomainSlabs(
    ncclComm_t carrier, const std::vector<ncclComm_t>& domainComms,
    std::unordered_map<VCommSlabKey, VCommResolvedSlab, VCommSlabKeyHash>* outMap) {
  const int nLocal = carrier->localRanks;
  const int myLocal = carrier->localRank;
  const uint64_t myPidHash = rawPidHash(carrier, carrier->rank);
  const int myCudaDev = carrier->cudaDev;

  std::vector<VCommWirePoolEntry> myEntries;
  std::vector<vcommIpcExportChunk_t> myExtra;
  for (ncclComm_t c : domainComms) {
    if (!c || !c->memManager || !c->memManager->vcommPool) continue;
    vcommIpcExportHeader_t ehdr = {};
    vcommPoolGetIpcExportHeader(c->memManager->vcommPool, &ehdr);
    if (ehdr.num_chunks <= 0 || ehdr.owner_slab_base == 0) continue;

    std::vector<vcommIpcExportChunk_t> chunks((size_t)ehdr.num_chunks);
    vcommPoolGetIpcExportChunks(c->memManager->vcommPool, chunks.data(), ehdr.num_chunks);

    VCommWirePoolEntry e = {};
    e.ownerPidHash = myPidHash;
    e.ownerCudaDev = myCudaDev;
    e.handleType = ehdr.handle_type;
    e.ownerSlabBase = ehdr.owner_slab_base;
    e.numChunks = ehdr.num_chunks;
    e.chunk0 = chunks[0];
    if (ehdr.num_chunks > 1) {
      e.extraOffset = (int32_t)myExtra.size();
      for (int i = 1; i < ehdr.num_chunks; i++) myExtra.push_back(chunks[(size_t)i]);
    }
    myEntries.push_back(e);
  }

  std::vector<VCommNodePacket> allPkts((size_t)nLocal);
  memset(allPkts.data(), 0, allPkts.size() * sizeof(VCommNodePacket));
  VCommNodePacket& myPkt = allPkts[(size_t)myLocal];
  myPkt.numPools = (int32_t)myEntries.size();
  myPkt.numExtraChunks = (int32_t)myExtra.size();
  int inlineCnt = std::min<int>((int)myEntries.size(), VCOMM_WIRE_INLINE_POOLS);
  for (int i = 0; i < inlineCnt; i++) myPkt.inlinePools[i] = myEntries[(size_t)i];

  NCCLCHECK(bootstrapIntraNodeAllGather(carrier->bootstrap, carrier->localRankToRank, myLocal, nLocal, allPkts.data(),
                                        (int)sizeof(VCommNodePacket)));

  int maxOverflowPools = 0;
  int maxExtraChunks = 0;
  for (int lr = 0; lr < nLocal; lr++) {
    int ov = std::max<int>(0, allPkts[(size_t)lr].numPools - VCOMM_WIRE_INLINE_POOLS);
    if (ov > maxOverflowPools) maxOverflowPools = ov;
    if (allPkts[(size_t)lr].numExtraChunks > maxExtraChunks) maxExtraChunks = allPkts[(size_t)lr].numExtraChunks;
  }

  size_t ovStrideBytes =
      (size_t)maxOverflowPools * sizeof(VCommWirePoolEntry) + (size_t)maxExtraChunks * sizeof(vcommIpcExportChunk_t);
  std::vector<uint8_t> allOverflow;
  if (ovStrideBytes > 0) {
    allOverflow.assign((size_t)nLocal * ovStrideBytes, 0);
    uint8_t* dst = allOverflow.data() + (size_t)myLocal * ovStrideBytes;
    int myOv = std::max<int>(0, (int)myEntries.size() - VCOMM_WIRE_INLINE_POOLS);
    if (myOv > 0) {
      memcpy(dst, myEntries.data() + VCOMM_WIRE_INLINE_POOLS, (size_t)myOv * sizeof(VCommWirePoolEntry));
    }
    if (!myExtra.empty()) {
      memcpy(dst + (size_t)maxOverflowPools * sizeof(VCommWirePoolEntry), myExtra.data(),
             myExtra.size() * sizeof(vcommIpcExportChunk_t));
    }
    NCCLCHECK(bootstrapIntraNodeAllGather(carrier->bootstrap, carrier->localRankToRank, myLocal, nLocal,
                                          allOverflow.data(), (int)ovStrideBytes));
  }

  for (int lr = 0; lr < nLocal; lr++) {
    const VCommNodePacket& pkt = allPkts[(size_t)lr];
    const uint8_t* ovBase = (ovStrideBytes > 0) ? (allOverflow.data() + (size_t)lr * ovStrideBytes) : nullptr;
    const VCommWirePoolEntry* ovPools = reinterpret_cast<const VCommWirePoolEntry*>(ovBase);
    const vcommIpcExportChunk_t* ovChunks = reinterpret_cast<const vcommIpcExportChunk_t*>(
        ovBase ? (ovBase + (size_t)maxOverflowPools * sizeof(VCommWirePoolEntry)) : nullptr);

    for (int p = 0; p < pkt.numPools; p++) {
      const VCommWirePoolEntry& we =
          (p < VCOMM_WIRE_INLINE_POOLS) ? pkt.inlinePools[p] : ovPools[p - VCOMM_WIRE_INLINE_POOLS];
      if (we.numChunks <= 0 || we.ownerSlabBase == 0) continue;
      VCommResolvedSlab rs;
      rs.handleType = we.handleType;
      rs.chunks.reserve((size_t)we.numChunks);
      rs.chunks.push_back(we.chunk0);
      for (int c = 1; c < we.numChunks && ovChunks != nullptr; c++) {
        rs.chunks.push_back(ovChunks[we.extraOffset + (c - 1)]);
      }
      (*outMap)[{we.ownerPidHash, we.ownerCudaDev, we.ownerSlabBase}] = std::move(rs);
    }
  }
  return ncclSuccess;
}

struct VCommResumeProfSample {
  double r1PoolMs = 0.0;
  double r1NvlsMs = 0.0;
  double rDevrMs = 0.0;
  double r23Ms = 0.0;
  double r4aMs = 0.0;
  int r4aCnt = 0;
  double r4aAvgMs = 0.0;
  double r4aMaxMs = 0.0;
  double r4bMs = 0.0;
  int r4bCnt = 0;
  double r4bAvgMs = 0.0;
  double r4bMaxMs = 0.0;
  double r5Ms = 0.0;
  double rTotMs = 0.0;
};

static inline bool vcommResumeProfEnabled() {
  static int enabled = -1;
  if (enabled < 0) {
    const char* env = getenv("VCOMM_RESUME_PROF");
    enabled = (env && *env && atoi(env) != 0) ? 1 : 0;
  }
  return enabled != 0;
}

static inline double vcommElapsedMs(
    const std::chrono::steady_clock::time_point& t0,
    const std::chrono::steady_clock::time_point& t1) {
  return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

static ncclResult_t ncclVCommResumeIpcBatch(ncclComm_t* comms, int nComms, ncclComm_t worldComm,
                                            VCommResumeProfSample* prof = nullptr) {
  std::vector<ncclComm_t> localComms;
  for (int k = 0; k < nComms; k++) {
    if (comms[k] && comms[k]->localRanks > 1 && comms[k]->memManager && comms[k]->memManager->vcommPool) {
      localComms.push_back(comms[k]);
    }
  }
  if (localComms.empty()) return ncclSuccess;

  auto tR23Start = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

  std::unordered_map<VCommSlabKey, VCommResolvedSlab, VCommSlabKeyHash> slabMap;
  if (worldComm != nullptr && worldComm->localRanks > 1) {
    NCCLCHECK(ncclVCommGatherDomainSlabs(worldComm, localComms, &slabMap));
  } else {
    struct DomainGroup {
      std::vector<VCommRankEndpoint> sig;
      ncclComm_t carrier = nullptr;
      std::vector<ncclComm_t> comms;
    };
    std::vector<DomainGroup> groups;
    for (ncclComm_t c : localComms) {
      auto sig = buildLocalEndpointSig(c);
      bool found = false;
      for (auto& g : groups) {
        if (g.sig == sig) {
          if (c->commHash < g.carrier->commHash) g.carrier = c;
          g.comms.push_back(c);
          found = true;
          break;
        }
      }
      if (!found) {
        groups.push_back({std::move(sig), c, {c}});
      }
    }
    if (groups.size() == 1) {
      NCCLCHECK(ncclVCommGatherDomainSlabs(groups[0].carrier, groups[0].comms, &slabMap));
    } else {
      std::vector<std::unordered_map<VCommSlabKey, VCommResolvedSlab, VCommSlabKeyHash>> subMaps(groups.size());
      std::vector<ncclResult_t> errs(groups.size(), ncclSuccess);
      std::vector<std::thread> ths;
      for (size_t i = 0; i < groups.size(); i++) {
        ths.emplace_back([&, i]() {
          errs[i] = ncclVCommGatherDomainSlabs(groups[i].carrier, groups[i].comms, &subMaps[i]);
        });
      }
      for (auto& t : ths) t.join();
      for (ncclResult_t e : errs) if (e != ncclSuccess) return e;
      for (auto& m : subMaps) {
        for (auto& kv : m) slabMap[kv.first] = std::move(kv.second);
      }
    }
  }

  struct PendingRemap {
    ncclComm_t comm;
    vcommPool_t pool;
    int peerRank;
    uint64_t ownerPidHash;
    bool samePid;
    int handleType;
    uint64_t ownerSlabBase;
    vcommIpcExportChunk_t chunk;
    ncclIpcFd fd;
  };
  std::vector<PendingRemap> remaps;
  for (ncclComm_t c : localComms) {
    vcommPool_t pool = c->memManager->vcommPool;
    int nReqs = 0;
    vcommPoolGetPeerIpcImportCount(pool, &nReqs);
    if (nReqs <= 0) continue;
    std::vector<vcommPeerIpcImportReq_t> reqs((size_t)nReqs);
    vcommPoolGetPeerIpcImportReqs(pool, reqs.data(), nReqs);

    uint64_t myHost = rawHostHash(c, c->rank);
    uint64_t myPid = rawPidHash(c, c->rank);
    for (const auto& req : reqs) {
      if (req.peer_rank < 0 || req.peer_rank >= c->nRanks) continue;
      uint64_t pHost = rawHostHash(c, req.peer_rank);
      uint64_t pPid = rawPidHash(c, req.peer_rank);
      int pDev = c->peerInfo[req.peer_rank].cudaDev;
      bool samePid = (pHost == myHost && pPid == myPid);
      auto it = slabMap.find({pPid, pDev, req.owner_slab_base});
      if (it == slabMap.end()) return ncclInternalError;
      for (const auto& ch : it->second.chunks) {
        if (!vcommPoolDoesPeerSlabUseChunk(pool, req.peer_rank, req.owner_slab_base, ch.offset_bytes, ch.size_bytes)) {
          continue;
        }
        remaps.push_back(
            {c, pool, req.peer_rank, pPid, samePid, it->second.handleType, req.owner_slab_base, ch, NCCL_INVALID_IPC_FD});
      }
    }
  }
  if (prof) prof->r23Ms = vcommElapsedMs(tR23Start, std::chrono::steady_clock::now());
  if (remaps.empty()) return ncclSuccess;

  // Ensure proxy UDS connectors are initialized on main thread, then fetch POSIX FDs concurrently per peer PID!
  auto tR4aStart = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  std::vector<double> r4aOpMs;
  if (prof) r4aOpMs.assign(remaps.size(), -1.0);

  std::unordered_map<uint64_t, std::vector<size_t>> udsByPeerPid;
  for (size_t i = 0; i < remaps.size(); i++) {
    PendingRemap& r = remaps[i];
    if (!r.samePid && r.handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      if (r.comm->gproxyConn[r.peerRank].initialized == false) {
        NCCLCHECK(ncclProxyConnect(r.comm, TRANSPORT_P2P, 1, r.peerRank, &r.comm->gproxyConn[r.peerRank]));
      }
      udsByPeerPid[r.ownerPidHash].push_back(i);
    }
  }

  const char* batchEnv = getenv("VCOMM_POOL_OPT_BATCH");
  const bool parallelUds = (!batchEnv || !*batchEnv || atoi(batchEnv) != 0);
  std::vector<std::pair<uint64_t, std::vector<size_t>>> orderedPeers;
  orderedPeers.reserve(udsByPeerPid.size());
  for (auto& kv : udsByPeerPid) {
    orderedPeers.emplace_back(kv.first, std::move(kv.second));
  }
  std::sort(orderedPeers.begin(), orderedPeers.end(),
            [](const auto& a, const auto& b) { return a.first < b.first; });
  if (orderedPeers.size() > 1 && nComms > 0 && comms[0] != nullptr) {
    size_t rot = (size_t)std::max(0, comms[0]->localRank) % orderedPeers.size();
    std::rotate(orderedPeers.begin(), orderedPeers.begin() + rot, orderedPeers.end());
  }

  if (parallelUds && orderedPeers.size() > 1) {
    std::vector<ncclResult_t> errs(orderedPeers.size(), ncclSuccess);
    std::vector<std::thread> ths;
    for (size_t p = 0; p < orderedPeers.size(); p++) {
      ths.emplace_back([&, p]() {
        for (size_t idx : orderedPeers[p].second) {
          PendingRemap& r = remaps[idx];
          uint64_t rawH = r.chunk.raw_handle;
          auto tOp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
          ncclResult_t rc = ncclProxyClientGetFdBlocking(r.comm, r.peerRank, &rawH, &r.fd);
          if (prof) r4aOpMs[idx] = vcommElapsedMs(tOp0, std::chrono::steady_clock::now());
          if (rc != ncclSuccess && errs[p] == ncclSuccess) errs[p] = rc;
        }
      });
    }
    for (auto& t : ths) t.join();
    for (ncclResult_t e : errs) if (e != ncclSuccess) return e;
  } else {
    for (const auto& kv : orderedPeers) {
      for (size_t idx : kv.second) {
        PendingRemap& r = remaps[idx];
        uint64_t rawH = r.chunk.raw_handle;
        auto tOp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
        NCCLCHECK(ncclProxyClientGetFdBlocking(r.comm, r.peerRank, &rawH, &r.fd));
        if (prof) r4aOpMs[idx] = vcommElapsedMs(tOp0, std::chrono::steady_clock::now());
      }
    }
  }
  if (prof) {
    prof->r4aMs = vcommElapsedMs(tR4aStart, std::chrono::steady_clock::now());
    double sumOp = 0.0, maxOp = 0.0;
    int cntOp = 0;
    for (double d : r4aOpMs) {
      if (d >= 0.0) {
        sumOp += d;
        if (d > maxOp) maxOp = d;
        cntOp++;
      }
    }
    prof->r4aCnt = cntOp;
    prof->r4aAvgMs = (cntOp > 0) ? (sumOp / cntOp) : 0.0;
    prof->r4aMaxMs = maxOp;
  }

  // Import handles & map at mirror peer_va_base (serialized on local GPU to avoid RM-lock contention!)
  auto tR4bStart = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  double r4bSumOp = 0.0, r4bMaxOp = 0.0;
  int r4bCnt = 0;
  for (PendingRemap& r : remaps) {
    auto tOp0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
    CUmemGenericAllocationHandle impH = 0;
    if (r.samePid) {
      const void* ownerChunkPtr = (const void*)(uintptr_t)(r.ownerSlabBase + r.chunk.offset_bytes);
      if (vcommPoolLookupSamePidIpcChunk(ownerChunkPtr, nullptr, nullptr, nullptr, nullptr, &impH) != VCOMM_SUCCESS) {
        return ncclInternalError;
      }
    } else if (r.handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
      CUresult cr = CUPFN(cuMemImportFromShareableHandle(&impH, (void*)(uintptr_t)r.fd,
                                                         CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR));
      ncclIpcFdClose(r.fd);
      r.fd = NCCL_INVALID_IPC_FD;
      if (cr != CUDA_SUCCESS) return ncclUnhandledCudaError;
    } else if (r.handleType == CU_MEM_HANDLE_TYPE_FABRIC) {
      CUresult cr = CUPFN(cuMemImportFromShareableHandle(&impH, r.chunk.fabric_data, CU_MEM_HANDLE_TYPE_FABRIC));
      if (cr != CUDA_SUCCESS) return ncclUnhandledCudaError;
    } else {
      return ncclInternalError;
    }

    if (vcommPoolRemapPeerIpcChunk(r.pool, r.peerRank, r.ownerSlabBase, r.chunk.offset_bytes, r.chunk.size_bytes,
                                   impH) != VCOMM_SUCCESS) {
      CUCHECKIGNORE(cuMemRelease(impH));
      return ncclInternalError;
    }
    if (prof) {
      double opMs = vcommElapsedMs(tOp0, std::chrono::steady_clock::now());
      r4bSumOp += opMs;
      if (opMs > r4bMaxOp) r4bMaxOp = opMs;
      r4bCnt++;
    }
  }
  if (prof) {
    prof->r4bMs = vcommElapsedMs(tR4bStart, std::chrono::steady_clock::now());
    prof->r4bCnt = r4bCnt;
    prof->r4bAvgMs = (r4bCnt > 0) ? (r4bSumOp / r4bCnt) : 0.0;
    prof->r4bMaxMs = r4bMaxOp;
  }
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommSuspendBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags);
ncclResult_t ncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, int flags) {
  if (nComms <= 0 || comms == nullptr) return ncclSuccess;
  if (!(flags & NCCL_SUSPEND_MEM)) return ncclSuccess;
  std::vector<vcommPool_t> pools;
  std::vector<ncclComm_t> postComms;
  pools.reserve(nComms);
  postComms.reserve(nComms);
  int saveDev = 0;
  CUDACHECK(cudaGetDevice(&saveDev));
  CUDACHECK(cudaSetDevice(comms[0]->cudaDev));
  CUDACHECK(cudaDeviceSynchronize());
  for (int k = 0; k < nComms; k++) {
    if (!comms[k]) continue;
    if (comms[k]->nRanks > comms[k]->nNodes || comms[k]->MNNVL != 0 || comms[k]->devrState.memHead != nullptr) {
      postComms.push_back(comms[k]);
    }
    if (comms[k]->proxyState) {
      while (COMPILER_ATOMIC_LOAD(&comms[k]->proxyState->progressState.active, std::memory_order_acquire) != nullptr)
        std::this_thread::yield();
    }
    if (comms[k]->memManager && comms[k]->memManager->vcommPool) {
      pools.push_back(comms[k]->memManager->vcommPool);
    }
  }
  NCCLCHECK(ncclVCommThinBatchBarrier(comms, nComms, worldComm, 0xBEEF));
  bool anyNvls = false;
  NCCLCHECK(ncclVCommSuspendNvlsBatch(comms, nComms, &anyNvls));
  NCCLCHECK(ncclDevrSuspendWindowsBatch(comms, nComms));
  if (!pools.empty() && vcommPoolSuspendBatch(pools.data(), (int)pools.size()) != VCOMM_SUCCESS) {
    cudaSetDevice(saveDev);
    return ncclInternalError;
  }
  if (!postComms.empty()) {
    bool worldInPost = false;
    if (worldComm != nullptr) {
      for (ncclComm_t pc : postComms) {
        if (pc == worldComm) {
          worldInPost = true;
          break;
        }
      }
    }
    ncclComm_t postWorld = worldInPost ? worldComm : nullptr;
    NCCLCHECK(ncclVCommThinBatchBarrier(postComms.data(), (int)postComms.size(), postWorld, 0xBEF0));
  }
  for (int k = 0; k < nComms; k++) if (comms[k] && comms[k]->memManager) comms[k]->memManager->released = 1;
  CUDACHECK(cudaSetDevice(saveDev));
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommResumeBatchWithWorld, ncclComm_t* comms, int nComms, ncclComm_t worldComm);
ncclResult_t ncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm) {
  if (nComms <= 0 || comms == nullptr) return ncclSuccess;
  const bool doProf = vcommResumeProfEnabled();
  VCommResumeProfSample prof;
  auto tTot0 = doProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();

  std::vector<vcommPool_t> pools;
  pools.reserve(nComms);
  int saveDev = 0;
  CUDACHECK(cudaGetDevice(&saveDev));
  CUDACHECK(cudaSetDevice(comms[0]->cudaDev));
  for (int k = 0; k < nComms; k++) {
    if (comms[k] && comms[k]->memManager && comms[k]->memManager->vcommPool) {
      pools.push_back(comms[k]->memManager->vcommPool);
    }
  }

  auto tPool0 = doProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  if (!pools.empty() && vcommPoolResumeBatch(pools.data(), (int)pools.size()) != VCOMM_SUCCESS) {
    cudaSetDevice(saveDev);
    return ncclInternalError;
  }
  if (doProf) prof.r1PoolMs = vcommElapsedMs(tPool0, std::chrono::steady_clock::now());

  auto tNvls0 = doProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  NCCLCHECK(ncclVCommResumeNvlsBatch(comms, nComms));
  if (doProf) prof.r1NvlsMs = vcommElapsedMs(tNvls0, std::chrono::steady_clock::now());

  NCCLCHECK(ncclVCommResumeIpcBatch(comms, nComms, worldComm, doProf ? &prof : nullptr));

  auto tDevr0 = doProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  NCCLCHECK(ncclDevrResumeWindowsBatch(comms, nComms));
  if (doProf) prof.rDevrMs = vcommElapsedMs(tDevr0, std::chrono::steady_clock::now());

  for (int k = 0; k < nComms; k++) if (comms[k] && comms[k]->memManager) comms[k]->memManager->released = 0;

  auto tBar0 = doProf ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point();
  NCCLCHECK(ncclVCommThinBatchBarrier(comms, nComms, worldComm, 0xCAFE));
  if (doProf) {
    auto tTot1 = std::chrono::steady_clock::now();
    prof.r5Ms = vcommElapsedMs(tBar0, tTot1);
    prof.rTotMs = vcommElapsedMs(tTot0, tTot1);
    double poolVmmMs = 0.0, poolMrMs = 0.0, poolGpuSyncMs = 0.0, ctrlPayloadKb = 0.0;
    int ipcExpChunks = 0, ipcImpSlabs = 0, numSuperSlabs = 0, numLeafMrs = 0;
    for (vcommPool_t p : pools) {
      vcommPoolStats_t st = {};
      if (vcommPoolGetStats(p, &st) == VCOMM_SUCCESS) {
        poolVmmMs += st.last_res_vmm_map_us / 1000.0;
        poolMrMs += st.last_res_mr_rebind_us / 1000.0;
        poolGpuSyncMs += st.last_res_gpu_sync_us / 1000.0;
        ctrlPayloadKb +=
            (double)(st.total_ctrl_compacted_payload + st.total_live_payload + st.ipc_exported_header_payload) / 1024.0;
        ipcExpChunks += st.num_ipc_exported_chunks;
        ipcImpSlabs += st.num_ipc_imported_slabs;
        numSuperSlabs += st.num_superslabs;
        numLeafMrs += st.num_backing_leaf_mrs;
      }
    }
    ncclComm_t c0 = worldComm ? worldComm : comms[0];
    const int rk = c0 ? c0->rank : -1;
    const int nr = c0 ? c0->nRanks : -1;
    const int lr = c0 ? c0->localRanks : -1;
    const double r1Ms = prof.r1PoolMs + prof.r1NvlsMs + prof.rDevrMs;
    fprintf(stderr,
            "[VCOMM_RESUME_PROF] rank=%d nRanks=%d localRanks=%d nComms=%d "
            "R1_ms=%.3f R1_pool_ms=%.3f R1_nvls_ms=%.3f R_devr_ms=%.3f "
            "R2_3_ms=%.3f R4a_ms=%.3f R4a_cnt=%d R4a_avg_ms=%.3f R4a_max_ms=%.3f "
            "R4b_ms=%.3f R4b_cnt=%d R4b_avg_ms=%.3f R4b_max_ms=%.3f "
            "R5_ms=%.3f R_TOT_ms=%.3f "
            "pool_vmm_ms=%.3f pool_mr_ms=%.3f pool_sync_ms=%.3f "
            "ipc_exp_chunks=%d ipc_imp_slabs=%d superslabs=%d leaf_mrs=%d ctrl_payload_kb=%.2f\n",
            rk, nr, lr, nComms,
            r1Ms, prof.r1PoolMs, prof.r1NvlsMs, prof.rDevrMs,
            prof.r23Ms, prof.r4aMs, prof.r4aCnt, prof.r4aAvgMs, prof.r4aMaxMs,
            prof.r4bMs, prof.r4bCnt, prof.r4bAvgMs, prof.r4bMaxMs,
            prof.r5Ms, prof.rTotMs,
            poolVmmMs, poolMrMs, poolGpuSyncMs,
            ipcExpChunks, ipcImpSlabs, numSuperSlabs, numLeafMrs, ctrlPayloadKb);
    fflush(stderr);
  }
  CUDACHECK(cudaSetDevice(saveDev));
  return ncclSuccess;
}

NCCL_API(ncclResult_t, ncclCommSuspendBatch, ncclComm_t* comms, int nComms, int flags);
ncclResult_t ncclCommSuspendBatch(ncclComm_t* comms, int nComms, int flags) {
  return ncclCommSuspendBatchWithWorld(comms, nComms, nullptr, flags);
}

NCCL_API(ncclResult_t, ncclCommResumeBatch, ncclComm_t* comms, int nComms);
ncclResult_t ncclCommResumeBatch(ncclComm_t* comms, int nComms) {
  return ncclCommResumeBatchWithWorld(comms, nComms, nullptr);
}
