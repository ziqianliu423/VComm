/*************************************************************************
 * SPDX-FileCopyrightText: Copyright (c) 2015-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * See LICENSE.txt for more license information
 *************************************************************************/

#ifndef NCCL_MEM_MANAGER_H_
#define NCCL_MEM_MANAGER_H_

#include "nccl.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdbool.h>
#include <mutex>

#ifdef __cplusplus
extern "C" {
#endif

#if CUDART_VERSION < 12030
// MNNVL: FABRIC handle support lifted from CUDA 12.3
#define CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED ((CUdevice_attribute)128)
#define CU_MEM_HANDLE_TYPE_FABRIC ((CUmemAllocationHandleType)0x8ULL)
#ifndef CU_IPC_HANDLE_SIZE
#define CU_IPC_HANDLE_SIZE 64
#endif
typedef struct CUmemFabricHandle_st {
  unsigned char data[CU_IPC_HANDLE_SIZE];
} CUmemFabricHandle_v1;
typedef CUmemFabricHandle_v1 CUmemFabricHandle;
#endif

struct ncclComm;

// Initial capacity for exported peers array
#define NCCL_MEM_EXPORT_PEERS_INIT 8

// Memory Type for NCCL allocations
typedef enum {
  ncclMemPersist = 0,  // Persistent memory - track stats only, never release/offload
  ncclMemScratch = 1,  // Free without saving
  ncclMemOffload = 2   // Copy to CPU before free, restore on resume
} ncclMemType_t;

// Memory entry state
typedef enum {
  ncclDynMemStateActive = 0,  // Memory is allocated and usable
  ncclDynMemStateReleased = 1   // Memory has been released
} ncclDynMemState_t;

// Local owned memory descriptor
typedef struct ncclDynMemLocalDesc {
  // Shareable handle for P2P exports
  // TODO: Remove the 'fd' field - POSIX FD handles are converted on-demand via proxy
  // (ncclProxyClientGetFdBlocking), so we no longer export them upfront. Only FABRIC
  // handles need upfront export since they can be shared directly via messaging.
  union {
    int fd;            // For POSIX_FILE_DESCRIPTOR (unused)
    CUmemFabricHandle fabricHandle;  // For FABRIC
  } shareableHandle;
  bool shareableHandleValid;
  // Peer tracking for P2P exports
  int numExportedPeers;
  int exportedPeersCapacity;
  int* exportedPeerRanks;
} ncclDynMemLocalDesc;

// Imported from peer memory descriptor
typedef struct ncclDynMemImportDesc {
  int ownerRank;     // Rank that owns the original buffer
  int ownerDev;      // CUDA device of the owner
  void* ownerPtr;      // Owner's virtual address
} ncclDynMemImportDesc;

// Individual tracked memory entry (only track scratch and offload allocations)
typedef struct ncclDynMemEntry {
  void* ptr;           // GPU virtual address
  size_t size;          // VMM physical allocation size (granularity-aligned)
  size_t payloadSize;   // Actual live payload bytes requested before VMM alignment
  CUmemGenericAllocationHandle handle;        // Physical memory handle
  CUmemAllocationHandleType handleType;
  ncclMemType_t memType;
  ncclDynMemState_t state;
  int cudaDev;

  // CPU backup for rare non-compacted OFFLOAD entries (e.g. shareable P2P or >256 KB fallback)
  void* cpuBackup;     // Host memory for offloaded data

  // VComm SuperSlab tracking: contiguous virtual slab & coalesced physical VMM handle
  bool fromCommSlab;
  bool coveredBySuperSlab;

  // Ownership type and type-specific data
  bool isImportedFromPeer;  // true if this is a peer-imported buffer
  union {
    ncclDynMemLocalDesc local;
    ncclDynMemImportDesc imported;
  } desc;

  // Linked list pointer
  struct ncclDynMemEntry* next;
} ncclDynMemEntry;

// P2P Handle Exchange Structure
typedef struct ncclDynMemP2pHandleInfo {
  void* ptr;
  int ownerRank;
  int ownerDev;
  size_t size;
  int handleType;
  union {
    uint64_t handleData;
    CUmemFabricHandle fabricHandle;
  };
} ncclDynMemP2pHandleInfo;

// Coalesced physical VMM SuperSlab covering a contiguous VA run of a communicator
typedef struct ncclVCommSuperSlab {
  CUdeviceptr vaBase;
  size_t bytes;
  CUmemGenericAllocationHandle handle;
} ncclVCommSuperSlab;

// Temporary Umbrella DMA-BUF MR held during Resume to populate mrCache in O(1)
typedef struct ncclVCommTempUmbrellaMr {
  int netDev;
  void* slabBase;
  void* netComm;
  void* mhandle;
} ncclVCommTempUmbrellaMr;

#define NCCL_VCOMM_MAX_SUPER_SLABS 16
#define NCCL_VCOMM_MAX_UMBRELLA_MRS 32

// Memory manager attached to ncclComm
typedef struct ncclMemManager {
  ncclDynMemEntry* entries;  // Linked list of tracked allocations, only track scratch and offload allocations
  int numEntries;
  std::mutex lock;
  int released;
  int initialized;
  int refCount;

  size_t totalPersist;
  size_t totalPersistImported;
  size_t totalScratch;
  size_t totalScratchImported;
  size_t totalOffload;
  size_t totalOffloadImported;
  size_t totalOffloadPayload;
  size_t cpuBackupUsage;

  // Contiguous communicator virtual address slab (zero physical HBM when unmapped)
  CUdeviceptr vaSlabBase;
  size_t vaSlabCap;
  size_t vaSlabOffset;

  // Active coalesced physical VMM SuperSlabs after Resume
  ncclVCommSuperSlab superSlabs[NCCL_VCOMM_MAX_SUPER_SLABS];
  int numSuperSlabs;

  // Temporary Umbrella DMA-BUF MRs registered during Resume
  ncclVCommTempUmbrellaMr tempUmbrellaMrs[NCCL_VCOMM_MAX_UMBRELLA_MRS];
  int numTempUmbrellaMrs;

  int commCudaDev;
} ncclMemManager;

struct ncclMemManagerTask {
  struct ncclMemManagerTask* next;
  struct ncclComm* comm;
};

// Initialize memory manager
ncclResult_t ncclMemManagerInit(struct ncclComm* comm);

// Destroy memory manager and free all resources
ncclResult_t ncclMemManagerDestroy(struct ncclComm* comm);

// Track a new allocation
ncclResult_t ncclMemTrack(struct ncclMemManager* manager, void* ptr, size_t size, CUmemGenericAllocationHandle handle,
                          CUmemAllocationHandleType handleType, ncclMemType_t memType, size_t payloadSize = 0);

// Track imported allocation from peer
ncclResult_t ncclMemTrackImportFromPeer(struct ncclMemManager* manager, void* ptr, size_t size,
                                        CUmemGenericAllocationHandle handle, CUmemAllocationHandleType handleType,
                                        ncclMemType_t memType, int ownerRank, int ownerDev, void* ownerPtr);

// Result of untracking a dynamic allocation.
struct ncclMemUntrackInfo {
  ncclMemType_t memType;          // ncclMemPersist if no dynamic entry existed
  ncclDynMemState_t dynMemState;  // only meaningful when memType != ncclMemPersist
  size_t dynMemSize;              // only meaningful when memType != ncclMemPersist
  CUmemGenericAllocationHandle dynMemHandle;
  bool fromCommSlab;
  bool coveredBySuperSlab;
};

// VComm Control-Plane Compaction (packs small local ncclMemOffload structs into shared 2 MiB persistent slabs)
ncclResult_t ncclVCommTryAllocCtrlPool(struct ncclMemManager* manager, size_t requestedSize, int cudaDev,
                                       void** outPtr);
bool ncclVCommTryFreeCtrlPool(void* ptr, struct ncclMemManager* manager);

// VComm SuperSlab VA reservation & Umbrella DMA-BUF MR helpers
ncclResult_t ncclVCommReserveCommSlabVa(struct ncclMemManager* manager, size_t size, size_t granularity, void** outPtr);
bool ncclVCommQuerySuperSlab(struct ncclMemManager* manager, const void* ptr, size_t size, void** outSlabBase,
                             size_t* outSlabBytes);
bool ncclVCommHasUmbrellaMr(struct ncclMemManager* manager, int netDev, const void* slabBase);
void ncclVCommRecordUmbrellaMr(struct ncclMemManager* manager, int netDev, void* slabBase, void* netComm,
                               void* mhandle);

// Untrack a dynamic (scratch/offload) allocation: removes its linked-list entry if present,
// updates the dynamic counters, and reports what was found in info. Persistent memory has no
// entry, so it reports memType == ncclMemPersist and leaves the persistent counter untouched.
ncclResult_t ncclMemUntrackDynamic(struct ncclMemManager* manager, void* ptr, struct ncclMemUntrackInfo* info);

// Decrement the persistent-memory counter. No linked-list traversal.
ncclResult_t ncclMemUntrackPersist(struct ncclMemManager* manager, void* ptr, size_t size);

// Add peer info for buffers in the linked list entries (only for dynamic memory: scratch/offload)
ncclResult_t ncclDynMemMarkExportToPeer(struct ncclMemManager* manager, void* ptr, int peerRank);

ncclResult_t ncclCommMemSuspend(struct ncclComm* comm);
ncclResult_t ncclCommMemResume(struct ncclComm* comm);

#ifdef __cplusplus
}
#endif

#endif /* NCCL_MEM_MANAGER_H_ */
