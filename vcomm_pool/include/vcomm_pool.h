/*************************************************************************
 * VCommPool: Unified, Communication-Library-Agnostic GPU-NIC Virtualized
 * Communication Memory Pool (libvcomm_pool)
 *
 * Unifies bilateral (NCCL, UCX, Gloo) and one-sided (DeepEP, NVSHMEM,
 * SymmEP) RDMA communication stacks under ONE standalone memory pool
 * with strict hardware-backed guarantees:
 *   G1. Invariant GPU Virtual Addresses (dptr / cross-node symBase)
 *   G2. Valid / Invariant RDMA lkey & rkey + 1.48 us Hardware Sleep Fence
 *   G3. ~100% Zero-Residual Physical HBM Reclamation (releases dma-buf pin)
 *   G4. Cleanly isolated Layer-1 Mechanism vs Layer-2 Speedup Optimizations
 *
 * SPDX-License-Identifier: Apache-2.0
 *************************************************************************/

#ifndef VCOMM_POOL_H_
#define VCOMM_POOL_H_

#include <cuda.h>
#include <cuda_runtime.h>
#ifndef VCOMM_POOL_NO_VERBS_INCLUDE
#include <infiniband/verbs.h>
#endif
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  VCOMM_SUCCESS = 0,
  VCOMM_NOT_MANAGED = 1,   // Address / MR does not belong to any VCommPool
  VCOMM_ERR_INVALID = -1,
  VCOMM_ERR_NOMEM = -2,
  VCOMM_ERR_CUDA = -3,
  VCOMM_ERR_RDMA = -4,
  VCOMM_ERR_STATE = -5,
  VCOMM_ERR_UNSUPPORTED = -6
} vcommResult_t;

// Allocation semantic hints passed by thin communication library adapters
typedef enum {
  VCOMM_ALLOC_SCRATCH        = 0x01, // Ephemeral transport buffer: 0 B D2H/H2D copy, zero-scrub on resume
  VCOMM_ALLOC_STATEFUL       = 0x02, // Small control metadata: back up live requestedSize bytes only
  VCOMM_ALLOC_SYMMETRIC      = 0x04, // Cross-node symmetric VA slab (pinned externally or fixed hint VA)
  VCOMM_ALLOC_IPC_EXPORTABLE = 0x08  // Buffer may be exported via intra-node CUDA IPC / POSIX FD / FABRIC
} vcommAllocFlags_t;

// NIC MR virtualization contract
typedef enum {
  VCOMM_MR_MODE_AUTO           = 0, // Use INVARIANT_MKEY if SYMMETRIC or requested, else UMBRELLA_VALID
  VCOMM_MR_MODE_UMBRELLA_VALID = 1, // Stable struct ibv_mr* whose lkey/rkey are atomically refreshed on resume
  VCOMM_MR_MODE_INVARIANT_MKEY = 2  // ConnectX-6/7/8 Indirect MKey + UMR + Local_Inv fence: rkey NEVER changes!
} vcommMrMode_t;

// Explicit orthogonal feature toggles to cleanly isolate Layer-1 Mechanism vs Layer-2 Speedup
typedef struct vcommPoolConfig {
  int cuda_dev;
  size_t va_slab_cap_bytes;      // Contiguous SCRATCH VA reservation per pool (default 2 GiB, 0 HBM when unmapped)
  size_t max_superslab_bytes;    // Max coalesced physical SuperSlab size (default 2 GiB)
  CUdeviceptr fixed_va_hint;     // Optional fixed VA hint (e.g., 0x200000000000 for symmetric heaps)
  int fixed_va_exact;            // If 1, require exact fixed_va_hint match

  // Layer-1 Offloading Mechanism (Capacity & Correctness)
  int enable_offload;            // Default 1: VMM unmap + dma-buf unpin + MR rebind

  // Layer-2 Suspend/Resume Speedup & Active-Memory Optimizations (independently toggleable for ablation!)
  int enable_opt_ctrl_compaction; // Opt 1: Whole-pool packed STATEFUL chunk slab (any object size, pool-level offload)
  int enable_opt_superslab_vmm;   // Opt 2: Contiguous VA -> O(1) physical SuperSlab coalescing (SCRATCH + STATEFUL)
  int enable_opt_umbrella_mr;     // Opt 3: Single Umbrella leaf dma-buf MR per SuperSlab + GPU/CPU stream overlap
  int enable_opt_parallel_batch;  // Opt 4: Multi-thread parallel batch execution across pools

  // Whole-STATEFUL-pool sizing & offload policy (Opt 1)
  size_t stateful_va_cap_bytes;            // Contiguous STATEFUL VA reservation per pool (default 512 MiB, 0 HBM unmapped)
  size_t stateful_resident_threshold_bytes;// If total mapped STATEFUL slab <= threshold, skip backup & keep resident (0 B PCIe).
                                           // If > threshold, offload entire STATEFUL slab by live high-water mark and coalesce
                                           // adjacent chunks into 1 SuperSlab on resume! Default 0 (0 B sleep residual).
} vcommPoolConfig_t;

// Detailed per-cycle telemetry for isolating Mechanism vs Speedup costs
typedef struct vcommPoolStats {
  size_t total_aligned_bytes;    // Total suspendable VMM granularity-aligned bytes managed
  size_t total_scratch_bytes;    // Zero-copy scratch bytes
  size_t total_stateful_bytes;   // Total VMM-mapped stateful bytes (packed slab + any standalone stateful allocs)
  size_t total_live_payload;     // Actual requestedSize bytes of standalone (non-packed) stateful allocs
  size_t host_arena_bytes;       // Pinned host backup bytes held by this pool (0 B when skipped/resident)
  int num_allocs;                // Number of active standalone VMM sub-allocations
  int num_superslabs;            // Number of coalesced physical SuperSlabs (SCRATCH + STATEFUL)
  int num_registered_mrs;        // Number of upper-layer MR handles issued
  int num_backing_leaf_mrs;      // Actual kernel ibv_reg_dmabuf_mr objects pinned on NIC
  int num_indirect_mkeys;        // Number of ConnectX Indirect MKeys (Invariant-RKey)
  int is_suspended;

  // Last Suspend breakdown (microseconds)
  double last_susp_pack_us;
  double last_susp_fence_dereg_us;
  double last_susp_vmm_unmap_us;
  double last_susp_total_us;

  // Last Resume breakdown (microseconds)
  double last_res_vmm_map_us;
  double last_res_gpu_enqueue_us;
  double last_res_mr_rebind_us;
  double last_res_gpu_sync_us;
  double last_res_total_us;

  // Opt 1: Whole-pool packed STATEFUL slab telemetry
  size_t total_ctrl_compacted_bytes;   // Resident (non-offloaded) packed STATEFUL bytes in this pool (0 if offloaded)
  size_t total_ctrl_compacted_payload; // Exact requestedSize live payload bytes inside packed STATEFUL slab
  size_t ctrl_pool_slab_bytes;         // Total physically mapped bytes in this pool's packed STATEFUL slab
  int num_ctrl_compacted_allocs;       // Number of live packed STATEFUL allocations in this pool
} vcommPoolStats_t;

// Opaque pool handle
typedef struct vcommPool* vcommPool_t;

// Stable RDMA MR wrapper returned by vcommPoolRegMr / vcommPoolTryRegMr.
// NOTE: `pub` is ALWAYS the first member so `(struct ibv_mr*)mr` can be passed
// directly to libraries like NCCL net_ib that read `mr->lkey` / `mr->rkey`!
#if !defined(VCOMM_POOL_NO_VERBS_INCLUDE) || defined(INFINIBAND_VERBS_H) || defined(IBV_CORE_H)
typedef struct vcommStableMr {
  struct ibv_mr pub;             // Public ibv_mr: lkey & rkey guaranteed valid after resume!
  uint64_t remote_base_addr;     // Effective remote RDMA base (0ULL for zero-based Indirect MKey, else VA)
  uint32_t invariant_rkey;       // Non-zero when backed by ConnectX Indirect MKey
  int is_invariant_mkey;         // 1 if rkey is strictly bitwise-invariant across cycles
  vcommPool_t owner_pool;        // Owning VCommPool
  void* internal_slot;           // Internal slot pointer inside owner_pool
} vcommStableMr_t;
#else
struct ibv_pd;
struct ibv_mr;
typedef struct vcommStableMr vcommStableMr_t;
#endif

// Initialize default config (also reads VCOMM_POOL_OPT_* env overrides if set)
void vcommPoolDefaultConfig(vcommPoolConfig_t* cfg, int cuda_dev);

// Create / destroy a communication memory pool (e.g., 1 per communicator or 1 per symmetric heap)
vcommResult_t vcommPoolCreate(const vcommPoolConfig_t* cfg, vcommPool_t* out_pool);
vcommResult_t vcommPoolDestroy(vcommPool_t pool);

// Optional: Configure ConnectX-6/7/8 RDMA port metadata on a PD for Indirect MKey + UMR + Local_Inv fencing.
// If not explicitly called, VCommPool auto-detects port 1 / GID index from env `NCCL_IB_GID_INDEX` (default 3).
vcommResult_t vcommPoolConfigureNicPd(struct ibv_pd* pd, int port_num, int gid_index);

// Allocate / free communication memory inside the pool (preserves VA invariance across suspend/resume)
vcommResult_t vcommPoolAlloc(vcommPool_t pool, size_t requested_bytes, uint32_t alloc_flags,
                             void** out_ptr, size_t* out_aligned_bytes,
                             CUmemGenericAllocationHandle* out_handle);
vcommResult_t vcommPoolFree(vcommPool_t pool, void* ptr);
vcommResult_t vcommPoolTryFree(void* ptr);

// Mark an allocation as exported to intra-node peers (excluded from single-handle SuperSlab coalescing)
vcommResult_t vcommPoolMarkIpcExported(vcommPool_t pool, void* ptr);

// Register / deregister RDMA MR on a pool-managed buffer (explicit pool)
vcommResult_t vcommPoolRegMr(vcommPool_t pool, struct ibv_pd* pd, void* ptr, size_t size,
                             int access_flags, vcommMrMode_t mr_mode, vcommStableMr_t** out_mr);
vcommResult_t vcommPoolDeregMr(vcommStableMr_t* mr);

// Auto-lookup RDMA MR hook for thin library adapters (e.g., NCCL net_ib/reg.cc):
// Returns VCOMM_SUCCESS + stable `struct ibv_mr*` if `ptr` belongs to ANY VCommPool;
// returns VCOMM_NOT_MANAGED if `ptr` is not managed by VCommPool (caller falls back to ibv_reg_mr).
vcommResult_t vcommPoolTryRegMr(struct ibv_pd* pd, void* ptr, size_t size, int access_flags,
                                vcommMrMode_t mr_mode, struct ibv_mr** out_ibv_mr);
vcommResult_t vcommPoolTryDeregMr(struct ibv_mr* ibv_mr);

// Unified pool-level suspend & resume (single pool or multi-pool batch)
vcommResult_t vcommPoolSuspend(vcommPool_t pool);
vcommResult_t vcommPoolResume(vcommPool_t pool);
vcommResult_t vcommPoolSuspendBatch(vcommPool_t* pools, int n_pools);
vcommResult_t vcommPoolResumeBatch(vcommPool_t* pools, int n_pools);

// Query pool statistics & last-cycle latency breakdown
vcommResult_t vcommPoolGetStats(vcommPool_t pool, vcommPoolStats_t* out_stats);

#ifdef __cplusplus
}
#endif

#endif // VCOMM_POOL_H_
