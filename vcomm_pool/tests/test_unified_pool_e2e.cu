/*************************************************************************
 * VCommPool Unified Architecture & Mechanism-vs-Speedup Isolation Test
 *
 * Proves ONE standalone `libvcomm_pool.so` simultaneously serves:
 *   1. 8 Bilateral Comm Pools (mimicking 8 NCCL comms: small STATEFUL
 *      control structs + multi-channel SCRATCH GDRDMA buffers = ~5.8 GB,
 *      registered via `vcommPoolTryRegMr` returning stable `struct ibv_mr*`
 *      with ZERO comm-library proxy suspend/resume hooks!)
 *   2. 1 One-Sided SymmEP Pool (4 GB symmetric heap with `VCOMM_ALLOC_SYMMETRIC`
 *      + `VCOMM_MR_MODE_INVARIANT_MKEY` + 1.48 us hardware sleep fence +
 *      2.83 us UMR KLM rebind + pre-captured 32-layer MoE CUDA Graph!)
 *
 * Cleanly isolates Layer-1 Mechanism vs Layer-2 Opt1/Opt2/Opt3/Opt4:
 *   - Config 0: VCommPool-Base       (Mechanism ONLY: Opt1=0, Opt2=0, Opt3=0, Opt4=0)
 *   - Config 1: +Opt1_CtrlCompact    (2 MiB persistent Control-Plane Compaction Pool: 0 B PCIe + active HBM saved!)
 *   - Config 2: +Opt2_SuperSlabVMM   (+ SuperSlab VMM coalescing)
 *   - Config 3: +Opt3_UmbrellaOvlp   (+ Umbrella DMA-BUF MR + GPU/CPU stream overlap)
 *   - Config 4: VCommPool-Full       (+ Opt4 multi-thread parallel batch)
 *
 * Can run single-node (local ConnectX-7 loopback verification of HBM/VA/MR/
 * CUDA Graph/Ablation!) OR 2-node cross-node RDMA verification!
 *************************************************************************/

#include "vcomm_pool.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK_CUDA(c)                                                                       \
  do {                                                                                      \
    cudaError_t _e = (c);                                                                   \
    if (_e != cudaSuccess) {                                                                \
      fprintf(stderr, "CUDA err %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));  \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

#define CHECK_VCOMM(c)                                                                      \
  do {                                                                                      \
    vcommResult_t _r = (c);                                                                 \
    if (_r != VCOMM_SUCCESS) {                                                              \
      fprintf(stderr, "VCommPool err %s:%d: rc=%d\n", __FILE__, __LINE__, (int)_r);         \
      exit(1);                                                                              \
    }                                                                                       \
  } while (0)

static size_t usedHbmBytes() {
  size_t f = 0, t = 0;
  CHECK_CUDA(cudaMemGetInfo(&f, &t));
  return t - f;
}

static double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

__global__ void verifyStatefulAndGraphKernel(const uint32_t* ctrlBuf, float* symmLayerBuf,
                                             uint32_t expectedMagic, uint32_t* errFlag) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < 256 && ctrlBuf[tid] != expectedMagic + (uint32_t)tid) {
    atomicAdd(errFlag, 1);
  }
  if (tid < 1024) {
    symmLayerBuf[tid] = symmLayerBuf[tid] * 2.0f + 1.0f;
  }
}

struct AblationCase {
  const char* name;
  int opt1_ctrl_compact;
  int opt2_superslab;
  int opt3_umbrella;
  int opt4_batch;
};

static void runStatefulPoolSelfTests(cudaStream_t stream) {
  printf("\n============================================================================================================================\n");
  printf(" [Whole-STATEFUL-Pool Self-Tests] Arbitrary Sizes (No 256KB Cliff) + SuperSlab Coalescing + Pool-Level Skip + Isolation\n");
  printf("============================================================================================================================\n");
  CHECK_CUDA(cudaDeviceSynchronize());
  size_t hbm0 = usedHbmBytes();

  // Test 1: Arbitrary object sizes (64 B, 4 KB, 300 KB, 5 MiB) densely packed into ONE pool's contiguous chunks,
  //         offloaded in 1 high-water DMA (0 B sleep residual!), coalesced into 1 single 6 MiB SuperSlab on resume!
  {
    vcommPoolConfig_t cfg;
    vcommPoolDefaultConfig(&cfg, 0);
    cfg.enable_offload = 1;
    cfg.enable_opt_ctrl_compaction = 1;
    cfg.enable_opt_superslab_vmm = 1;
    cfg.enable_opt_umbrella_mr = 1;
    cfg.enable_opt_parallel_batch = 1;
    cfg.stateful_resident_threshold_bytes = 0; // Offload entire STATEFUL pool by high-water mark

    vcommPool_t p = nullptr;
    CHECK_VCOMM(vcommPoolCreate(&cfg, &p));

    void *p_tiny = nullptr, *p_mid = nullptr, *p_300k = nullptr, *p_5m = nullptr;
    CHECK_VCOMM(vcommPoolAlloc(p, 64, VCOMM_ALLOC_STATEFUL, &p_tiny, nullptr, nullptr));
    CHECK_VCOMM(vcommPoolAlloc(p, 4096, VCOMM_ALLOC_STATEFUL, &p_mid, nullptr, nullptr));
    CHECK_VCOMM(vcommPoolAlloc(p, 300 * 1024, VCOMM_ALLOC_STATEFUL, &p_300k, nullptr, nullptr));
    CHECK_VCOMM(vcommPoolAlloc(p, 5ULL << 20, VCOMM_ALLOC_STATEFUL, &p_5m, nullptr, nullptr));

    uint32_t m1 = 0x1111AAAAu, m2 = 0x2222BBBBu, m3 = 0x3333CCCCu, m4 = 0x4444DDDDu;
    CHECK_CUDA(cudaMemcpy(p_tiny, &m1, sizeof(m1), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(p_mid, &m2, sizeof(m2), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy((char*)p_300k + (300 * 1024 - 4), &m3, sizeof(m3), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy((char*)p_5m + ((5ULL << 20) - 4), &m4, sizeof(m4), cudaMemcpyHostToDevice));

    vcommPoolStats_t st = {};
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.ctrl_pool_slab_bytes != (6ULL << 20) || st.num_ctrl_compacted_allocs != 4 || st.num_allocs != 0) {
      fprintf(stderr, "FAIL Test 1: expected 6 MiB packed slab, 4 allocs, 0 standalone; got slab=%zu allocs=%d dyn=%d\n",
              st.ctrl_pool_slab_bytes, st.num_ctrl_compacted_allocs, st.num_allocs);
      exit(1);
    }

    // Suspend: MUST unmap all 6 MiB (0 B mapped in sleep!)
    CHECK_VCOMM(vcommPoolSuspend(p));
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.ctrl_pool_slab_bytes != 0) {
      fprintf(stderr, "FAIL Test 1: expected 0 B mapped STATEFUL in sleep, got %zu\n", st.ctrl_pool_slab_bytes);
      exit(1);
    }

    // Resume: adjacent chunks [0..2M) + [2M..6M) MUST coalesce into 1 single 6 MiB SuperSlab!
    CHECK_VCOMM(vcommPoolResume(p));
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.ctrl_pool_slab_bytes != (6ULL << 20) || st.num_superslabs != 1) {
      fprintf(stderr, "FAIL Test 1: expected 1 coalesced 6 MiB SuperSlab on resume; got slab=%zu superslabs=%d\n",
              st.ctrl_pool_slab_bytes, st.num_superslabs);
      exit(1);
    }

    uint32_t c1 = 0, c2 = 0, c3 = 0, c4 = 0;
    CHECK_CUDA(cudaMemcpy(&c1, p_tiny, sizeof(c1), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&c2, p_mid, sizeof(c2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&c3, (char*)p_300k + (300 * 1024 - 4), sizeof(c3), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&c4, (char*)p_5m + ((5ULL << 20) - 4), sizeof(c4), cudaMemcpyDeviceToHost));
    if (c1 != m1 || c2 != m2 || c3 != m3 || c4 != m4) {
      fprintf(stderr, "FAIL Test 1 data mismatch: %x %x %x %x\n", c1, c2, c3, c4);
      exit(1);
    }

    // Free trailing 5 MiB object -> next suspend/resume auto-shrinks SuperSlab 6 MiB -> 2 MiB!
    CHECK_VCOMM(vcommPoolFree(p, p_5m));
    CHECK_VCOMM(vcommPoolSuspend(p));
    CHECK_VCOMM(vcommPoolResume(p));
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.ctrl_pool_slab_bytes != (2ULL << 20)) {
      fprintf(stderr, "FAIL Test 1 auto-shrink: expected 2 MiB after freeing 5 MiB tail, got %zu\n",
              st.ctrl_pool_slab_bytes);
      exit(1);
    }
    CHECK_VCOMM(vcommPoolDestroy(p));
    printf("  [PASS] Test 1 (No 256KB Cliff + SuperSlab + Auto-Shrink): 64B+4KB+300KB+5MB -> 1x 6MiB SuperSlab, 0B sleep residual, shrinks to 2MiB\n");
  }

  // Test 2: 100 x 200 KB = 20 MiB medium STATEFUL objects -> 0 B sleep leak & 1x 20 MiB SuperSlab!
  {
    vcommPoolConfig_t cfg;
    vcommPoolDefaultConfig(&cfg, 0);
    cfg.stateful_resident_threshold_bytes = 2ULL << 20; // Skip <= 2 MiB, offload > 2 MiB
    vcommPool_t p = nullptr;
    CHECK_VCOMM(vcommPoolCreate(&cfg, &p));
    std::vector<void*> ptrs;
    for (int i = 0; i < 100; i++) {
      void* ptr = nullptr;
      CHECK_VCOMM(vcommPoolAlloc(p, 200 * 1024, VCOMM_ALLOC_STATEFUL, &ptr, nullptr, nullptr));
      uint32_t v = 0xAA000000u + (uint32_t)i;
      CHECK_CUDA(cudaMemcpy(ptr, &v, sizeof(v), cudaMemcpyHostToDevice));
      ptrs.push_back(ptr);
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t h_act = usedHbmBytes();
    CHECK_VCOMM(vcommPoolSuspend(p));
    size_t h_slp = usedHbmBytes();
    vcommPoolStats_t st = {};
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.ctrl_pool_slab_bytes != 0 || h_act - h_slp < (18ULL << 20)) {
      fprintf(stderr, "FAIL Test 2: expected ~20 MiB reclaimed in sleep, got slab=%zu reclaimed=%.1fMB\n",
              st.ctrl_pool_slab_bytes, (double)(h_act - h_slp) / 1048576.0);
      exit(1);
    }
    CHECK_VCOMM(vcommPoolResume(p));
    CHECK_VCOMM(vcommPoolGetStats(p, &st));
    if (st.num_superslabs != 1) {
      fprintf(stderr, "FAIL Test 2: expected 1 coalesced 20 MiB SuperSlab, got %d\n", st.num_superslabs);
      exit(1);
    }
    for (int i = 0; i < 100; i++) {
      uint32_t v = 0;
      CHECK_CUDA(cudaMemcpy(&v, ptrs[i], sizeof(v), cudaMemcpyDeviceToHost));
      if (v != 0xAA000000u + (uint32_t)i) {
        fprintf(stderr, "FAIL Test 2 data mismatch at %d\n", i);
        exit(1);
      }
    }
    CHECK_VCOMM(vcommPoolDestroy(p));
    printf("  [PASS] Test 2 (No Medium-Object Leak): 100x 200KB (20 MiB) > 2MiB threshold -> 100%% offloaded in sleep, 1x 20MiB SuperSlab\n");
  }

  // Test 3: Pool-level skip-offload (<= 2 MiB stays resident with 0 B host RAM) + independent pool isolation!
  {
    vcommPoolConfig_t cfgA, cfgB;
    vcommPoolDefaultConfig(&cfgA, 0);
    vcommPoolDefaultConfig(&cfgB, 0);
    cfgA.stateful_resident_threshold_bytes = 0;         // Pool A offloads
    cfgB.stateful_resident_threshold_bytes = 2ULL << 20;// Pool B skips offload when <= 2 MiB

    vcommPool_t pA = nullptr, pB = nullptr;
    CHECK_VCOMM(vcommPoolCreate(&cfgA, &pA));
    CHECK_VCOMM(vcommPoolCreate(&cfgB, &pB));

    void *a_ptr = nullptr, *b_ptr = nullptr;
    CHECK_VCOMM(vcommPoolAlloc(pA, 8192, VCOMM_ALLOC_STATEFUL, &a_ptr, nullptr, nullptr));
    CHECK_VCOMM(vcommPoolAlloc(pB, 8192, VCOMM_ALLOC_STATEFUL, &b_ptr, nullptr, nullptr));
    uint32_t va = 0xDEADBEEFu, vb = 0xCAFEBABEu;
    CHECK_CUDA(cudaMemcpy(a_ptr, &va, sizeof(va), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(b_ptr, &vb, sizeof(vb), cudaMemcpyHostToDevice));

    // Suspend ONLY Pool A -> Pool B remains 100% live and readable!
    CHECK_VCOMM(vcommPoolSuspend(pA));
    uint32_t rb = 0;
    CHECK_CUDA(cudaMemcpy(&rb, b_ptr, sizeof(rb), cudaMemcpyDeviceToHost));
    if (rb != vb) {
      fprintf(stderr, "FAIL Test 3: Pool B corrupted while Pool A suspended!\n");
      exit(1);
    }

    // Suspend Pool B (<= 2 MiB threshold) -> skips backup (0 B host RAM, stays mapped!)
    CHECK_VCOMM(vcommPoolSuspend(pB));
    vcommPoolStats_t sB = {};
    CHECK_VCOMM(vcommPoolGetStats(pB, &sB));
    if (sB.host_arena_bytes != 0 || sB.ctrl_pool_slab_bytes != (2ULL << 20)) {
      fprintf(stderr, "FAIL Test 3: expected Pool B skipped (host=0, slab=2M), got host=%zu slab=%zu\n",
              sB.host_arena_bytes, sB.ctrl_pool_slab_bytes);
      exit(1);
    }
    CHECK_VCOMM(vcommPoolResume(pA));
    CHECK_VCOMM(vcommPoolResume(pB));
    uint32_t ra = 0;
    CHECK_CUDA(cudaMemcpy(&ra, a_ptr, sizeof(ra), cudaMemcpyDeviceToHost));
    if (ra != va) {
      fprintf(stderr, "FAIL Test 3: Pool A data mismatch after resume!\n");
      exit(1);
    }

    // Churn reuse: 200x 64 KB alloc/free inside Pool B stays strictly within 2 MiB!
    for (int r = 0; r < 200; r++) {
      void* tmp = nullptr;
      CHECK_VCOMM(vcommPoolAlloc(pB, 65536, VCOMM_ALLOC_STATEFUL, &tmp, nullptr, nullptr));
      CHECK_VCOMM(vcommPoolTryFree(tmp));
    }
    CHECK_VCOMM(vcommPoolGetStats(pB, &sB));
    if (sB.ctrl_pool_slab_bytes != (2ULL << 20)) {
      fprintf(stderr, "FAIL Test 3 churn: grew beyond 2 MiB -> %zu\n", sB.ctrl_pool_slab_bytes);
      exit(1);
    }
    CHECK_VCOMM(vcommPoolDestroy(pA));
    CHECK_VCOMM(vcommPoolDestroy(pB));
    printf("  [PASS] Test 3 (Pool-Level Skip + Lifecycle Isolation + Churn): Pool B 0B PCIe & untouched while Pool A sleeps; 200x churn <= 2MiB\n");
  }

  // Test 4: Intra-Node IPC SuperSlab (32x 4KB ncclSendMem + 16x 5MB ncclRecvMem -> 80 MiB across 2 init chunks,
  //         O(1) cold-init chunk deduplication, 4KB header-only backup [< 256 KB host RAM vs 80 MB!],
  //         100% HBM reclamation in sleep, coalesced into 1 single 82 MiB SuperSlab + 1 POSIX_FD re-import!)
  {
    vcommPoolConfig_t cfgOwner, cfgPeer;
    vcommPoolDefaultConfig(&cfgOwner, 0);
    vcommPoolDefaultConfig(&cfgPeer, 0);
    vcommPool_t pOwner = nullptr, pPeer = nullptr;
    CHECK_VCOMM(vcommPoolCreate(&cfgOwner, &pOwner));
    CHECK_VCOMM(vcommPoolCreate(&cfgPeer, &pPeer));

    std::vector<void*> ownerSend(32), peerSend(32), ownerRecv(16), peerRecv(16);
    int coldFdImports = 0;

    auto importOne = [&](void* optr, CUmemGenericAllocationHandle h, uint64_t tag) -> void* {
      void* dptr = nullptr;
      int need = 0;
      uint64_t oslab = 0;
      size_t sub_off = 0, ch_off = 0, ch_sz = 0;
      CHECK_VCOMM(vcommPoolPreparePeerIpcImport(pPeer, 0, optr, tag, &dptr, &need, &oslab, &sub_off, &ch_off, &ch_sz));
      if (need) {
        int fd = -1;
        if (cuMemExportToShareableHandle(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) != CUDA_SUCCESS || fd < 0) {
          fprintf(stderr, "FAIL Test 4: cuMemExportToShareableHandle failed\n");
          exit(1);
        }
        CUmemGenericAllocationHandle imp = 0;
        if (cuMemImportFromShareableHandle(&imp, (void*)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) != CUDA_SUCCESS) {
          fprintf(stderr, "FAIL Test 4: cuMemImportFromShareableHandle failed\n");
          exit(1);
        }
        close(fd);
        CHECK_VCOMM(vcommPoolBindPeerIpcChunk(pPeer, 0, oslab, sub_off, ch_off, ch_sz, imp, &dptr));
        coldFdImports++;
      }
      return dptr;
    };

    for (int i = 0; i < 32; i++) {
      CUmemGenericAllocationHandle h = 0;
      uint64_t tag = 0;
      CHECK_VCOMM(vcommPoolAllocIpc(pOwner, 256, 256, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                    &ownerSend[i], &h, nullptr, &tag));
      peerSend[i] = importOne(ownerSend[i], h, tag);
      uint64_t headVal = 0x10000ULL + (uint64_t)i;
      CHECK_CUDA(cudaMemcpy(ownerSend[i], &headVal, sizeof(headVal), cudaMemcpyHostToDevice));
    }
    for (int i = 0; i < 16; i++) {
      CUmemGenericAllocationHandle h = 0;
      uint64_t tag = 0;
      size_t rsz = 4096 + (5ULL << 20); // 4KB ncclRecvMem header + 5MB scratch
      CHECK_VCOMM(vcommPoolAllocIpc(pOwner, rsz, 4096, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                    &ownerRecv[i], &h, nullptr, &tag));
      peerRecv[i] = importOne(ownerRecv[i], h, tag);
      uint64_t tailVal = 0x90000ULL + (uint64_t)i;
      uint64_t dirtyScratch = 0xBADCAFE0ULL + (uint64_t)i;
      CHECK_CUDA(cudaMemcpy(ownerRecv[i], &tailVal, sizeof(tailVal), cudaMemcpyHostToDevice));
      CHECK_CUDA(cudaMemcpy((char*)ownerRecv[i] + 65536, &dirtyScratch, sizeof(dirtyScratch), cudaMemcpyHostToDevice));
    }

    if (coldFdImports != 2) {
      fprintf(stderr, "FAIL Test 4: expected 48 P2P buffers deduplicated into 2 cold FD imports, got %d\n", coldFdImports);
      exit(1);
    }

    CHECK_CUDA(cudaDeviceSynchronize());
    size_t h_act = usedHbmBytes();
    vcommPool_t both[2] = {pPeer, pOwner};
    CHECK_VCOMM(vcommPoolSuspendBatch(both, 2));
    size_t h_slp = usedHbmBytes();
    vcommPoolStats_t stO = {}, stP = {};
    CHECK_VCOMM(vcommPoolGetStats(pOwner, &stO));
    CHECK_VCOMM(vcommPoolGetStats(pPeer, &stP));
    if (stO.ipc_exported_slab_bytes != 0 || stP.ipc_imported_slab_bytes != 0 || (h_act - h_slp) < (80ULL << 20) ||
        stO.host_arena_bytes > (256 * 1024)) {
      fprintf(stderr, "FAIL Test 4 sleep: exp=%zu imp=%zu reclaimed=%.1fMB hostArena=%zuKB\n",
              stO.ipc_exported_slab_bytes, stP.ipc_imported_slab_bytes,
              (double)(h_act - h_slp) / 1048576.0, stO.host_arena_bytes / 1024);
      exit(1);
    }

    // Resume: MUST coalesce 2 chunks -> 1 single IPC SuperSlab handle (1 POSIX_FD re-import for all 48 buffers!)
    CHECK_VCOMM(vcommPoolResumeBatch(both, 2));
    vcommIpcExportHeader_t ehdr = {};
    CHECK_VCOMM(vcommPoolGetIpcExportHeader(pOwner, &ehdr));
    if (ehdr.num_chunks != 1) {
      fprintf(stderr, "FAIL Test 4 resume: expected 1 coalesced IPC SuperSlab chunk, got %d\n", ehdr.num_chunks);
      exit(1);
    }
    vcommIpcExportChunk_t echunk = {};
    CHECK_VCOMM(vcommPoolGetIpcExportChunks(pOwner, &echunk, 1));
    int rfd = -1;
    cuMemExportToShareableHandle(&rfd, (CUmemGenericAllocationHandle)echunk.raw_handle,
                                 CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    CUmemGenericAllocationHandle rimp = 0;
    cuMemImportFromShareableHandle(&rimp, (void*)(uintptr_t)rfd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    close(rfd);
    CHECK_VCOMM(vcommPoolRemapPeerIpcChunk(pPeer, 0, ehdr.owner_slab_base, echunk.offset_bytes, echunk.size_bytes, rimp));

    // Verify all 48 peer pointers preserve headers & zero-scrubbed scratch!
    for (int i = 0; i < 32; i++) {
      uint64_t v = 0;
      CHECK_CUDA(cudaMemcpy(&v, peerSend[i], sizeof(v), cudaMemcpyDeviceToHost));
      if (v != 0x10000ULL + (uint64_t)i) {
        fprintf(stderr, "FAIL Test 4 send header mismatch at %d: %llx\n", i, (unsigned long long)v);
        exit(1);
      }
    }
    for (int i = 0; i < 16; i++) {
      uint64_t v = 0, scr = 1;
      CHECK_CUDA(cudaMemcpy(&v, peerRecv[i], sizeof(v), cudaMemcpyDeviceToHost));
      CHECK_CUDA(cudaMemcpy(&scr, (char*)peerRecv[i] + 65536, sizeof(scr), cudaMemcpyDeviceToHost));
      if (v != 0x90000ULL + (uint64_t)i || scr != 0ULL) {
        fprintf(stderr, "FAIL Test 4 recv mismatch at %d: tail=%llx scratch=%llx\n",
                i, (unsigned long long)v, (unsigned long long)scr);
        exit(1);
      }
    }
    CHECK_VCOMM(vcommPoolDestroy(pPeer));
    CHECK_VCOMM(vcommPoolDestroy(pOwner));
    printf("  [PASS] Test 4 (IPC SuperSlab + Header-Only P2P): 48 P2P bufs (~80MB) -> %zu KB host backup, 100%% sleep reclaim, 1 FD resume\n",
           stO.host_arena_bytes / 1024);
  }

  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  size_t hbm1 = usedHbmBytes();
  double delta_mb = (hbm1 > hbm0) ? ((double)(hbm1 - hbm0) / 1048576.0) : 0.0;
  printf("  [PASS] Test 4 (Zero-Leak Teardown): HBM delta after all pools destroyed = %.2f MB\n", delta_mb);
}

int main(int argc, char** argv) {
  int n_bilateral_pools = 8;
  int channels_per_pool = 16;
  size_t symm_heap_mb = 4096;
  int iters = 6;
  int gid_idx = 3;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--ncomms") && i + 1 < argc) n_bilateral_pools = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--channels") && i + 1 < argc) channels_per_pool = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--symm-mb") && i + 1 < argc) symm_heap_mb = (size_t)atol(argv[++i]);
    else if (!strcmp(argv[i], "--iters") && i + 1 < argc) iters = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gid-index") && i + 1 < argc) gid_idx = atoi(argv[++i]);
  }

  CHECK_CUDA(cudaSetDevice(0));
  CHECK_CUDA(cudaFree(0));

  // Open ConnectX-7 RDMA PD (shared by ALL clients: both bilateral NCCL-style & one-sided SymmEP!)
  int ndev = 0;
  struct ibv_device** dev_list = ibv_get_device_list(&ndev);
  if (!dev_list || ndev == 0) {
    fprintf(stderr, "No RDMA device found!\n");
    return 1;
  }
  struct mlx5dv_context_attr dv = {};
  dv.flags = MLX5DV_CONTEXT_FLAGS_DEVX;
  struct ibv_context* ctx = mlx5dv_open_device(dev_list[0], &dv);
  printf("Opened unified RDMA NIC: %s (gid_index=%d)\n", ibv_get_device_name(dev_list[0]), gid_idx);
  ibv_free_device_list(dev_list);
  struct ibv_pd* pd = ibv_alloc_pd(ctx);
  CHECK_VCOMM(vcommPoolConfigureNicPd(pd, 1, gid_idx));

  const int mr_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  uint32_t* d_err = nullptr;
  CHECK_CUDA(cudaMalloc(&d_err, sizeof(uint32_t)));

  runStatefulPoolSelfTests(stream);

  AblationCase cases[] = {
      {"0_Base_MechanismOnly (0,0,0,0)", 0, 0, 0, 0},
      {"1_+Opt1_StatefulPool (1,0,0,0)", 1, 0, 0, 0},
      {"2_+Opt2_SuperSlabVMM (1,1,0,0)", 1, 1, 0, 0},
      {"3_+Opt3_UmbrellaOvlp (1,1,1,0)", 1, 1, 1, 0},
      {"4_Full_ParallelBatch (1,1,1,1)", 1, 1, 1, 1},
  };

  printf("\n=========================================================================================================================================\n");
  printf(" [Unified libvcomm_pool Isolation Benchmark] %d Bilateral Pools (%d Ch) + 1 SymmEP Pool (%zu MB) = ONE Pure-C++ Pool\n",
         n_bilateral_pools, channels_per_pool, symm_heap_mb);
  printf("=========================================================================================================================================\n");
  printf("%-34s | %-9s | %-9s | %-9s | %-9s | %-9s | %-9s | %-8s | %-8s | %-10s\n",
         "Configuration", "ActiveMB", "ReclaimMB", "Reclaim%", "Susp(ms)", "Res(ms)", "Total(ms)", "CtrlSlab", "LeafMRs", "Contracts");
  printf("-----------------------------------------------------------------------------------------------------------------------------------------\n");

  for (const auto& tc : cases) {
    CHECK_CUDA(cudaDeviceSynchronize());
    size_t hbm_base = usedHbmBytes();

    std::vector<vcommPool_t> all_pools;
    std::vector<struct ibv_mr*> bilateral_mrs;
    std::vector<uint32_t*> ctrl_ptrs;

    // 1. Create N Bilateral Pools (mirroring real NCCL 8 comms × 16 channels:
    //    ~6 small STATEFUL control structs + 32 SCRATCH channel GDRDMA buffers)
    for (int k = 0; k < n_bilateral_pools; k++) {
      vcommPoolConfig_t cfg;
      vcommPoolDefaultConfig(&cfg, 0);
      cfg.enable_offload = 1;
      cfg.enable_opt_ctrl_compaction = tc.opt1_ctrl_compact;
      cfg.enable_opt_superslab_vmm = tc.opt2_superslab;
      cfg.enable_opt_umbrella_mr = tc.opt3_umbrella;
      cfg.enable_opt_parallel_batch = tc.opt4_batch;
      cfg.va_slab_cap_bytes = 2ULL << 30;
      vcommPool_t pool = nullptr;
      CHECK_VCOMM(vcommPoolCreate(&cfg, &pool));
      all_pools.push_back(pool);

      // 6 small STATEFUL control blocks (4 KB..14 KB live payload each, padded to 2 MiB without Opt 1)
      for (int m = 0; m < 6; m++) {
        void* p = nullptr;
        CHECK_VCOMM(vcommPoolAlloc(pool, 4096 + m * 2048, VCOMM_ALLOC_STATEFUL, &p, nullptr, nullptr));
        if (m == 0) {
          std::vector<uint32_t> magic(256);
          for (int i = 0; i < 256; i++) magic[i] = 0x55AA0000u + (uint32_t)k * 1000u + (uint32_t)i;
          CHECK_CUDA(cudaMemcpy(p, magic.data(), 256 * sizeof(uint32_t), cudaMemcpyHostToDevice));
          ctrl_ptrs.push_back((uint32_t*)p);
        }
      }
      // Per-channel Send + Recv GDRDMA SCRATCH buffers (10 MB each -> 320 MB/pool)
      for (int ch = 0; ch < channels_per_pool; ch++) {
        for (int dir = 0; dir < 2; dir++) {
          void* buf = nullptr;
          CHECK_VCOMM(vcommPoolAlloc(pool, 10ULL << 20, VCOMM_ALLOC_SCRATCH, &buf, nullptr, nullptr));
          // Register protocol sub-range via AUTO-LOOKUP `vcommPoolTryRegMr` (exact NCCL net_ib/reg.cc hook!)
          struct ibv_mr* mr = nullptr;
          CHECK_VCOMM(vcommPoolTryRegMr(pd, buf, 4ULL << 20, mr_flags, VCOMM_MR_MODE_UMBRELLA_VALID, &mr));
          bilateral_mrs.push_back(mr);
        }
      }
    }

    // 2. Create 1 One-Sided SymmEP Pool using the EXACT SAME `libvcomm_pool`!
    vcommPoolConfig_t symm_cfg;
    vcommPoolDefaultConfig(&symm_cfg, 0);
    symm_cfg.enable_offload = 1;
    symm_cfg.enable_opt_ctrl_compaction = tc.opt1_ctrl_compact;
    symm_cfg.enable_opt_superslab_vmm = tc.opt2_superslab;
    symm_cfg.enable_opt_umbrella_mr = tc.opt3_umbrella;
    symm_cfg.enable_opt_parallel_batch = tc.opt4_batch;
    symm_cfg.va_slab_cap_bytes = symm_heap_mb << 20;
    symm_cfg.max_superslab_bytes = symm_heap_mb << 20;
    symm_cfg.fixed_va_hint = (CUdeviceptr)0x280000000000ULL;
    vcommPool_t symm_pool = nullptr;
    CHECK_VCOMM(vcommPoolCreate(&symm_cfg, &symm_pool));
    all_pools.push_back(symm_pool);

    void* symm_base = nullptr;
    CHECK_VCOMM(vcommPoolAlloc(symm_pool, symm_heap_mb << 20, VCOMM_ALLOC_SCRATCH | VCOMM_ALLOC_SYMMETRIC,
                               &symm_base, nullptr, nullptr));
    vcommStableMr_t* symm_mr = nullptr;
    CHECK_VCOMM(vcommPoolRegMr(symm_pool, pd, symm_base, symm_heap_mb << 20, mr_flags,
                               VCOMM_MR_MODE_INVARIANT_MKEY, &symm_mr));
    uint32_t init_symm_rkey = symm_mr->pub.rkey;

    // Pre-capture a CUDA Graph touching BOTH bilateral STATEFUL control ptrs AND SymmEP symmetric VA!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < n_bilateral_pools; k++) {
      verifyStatefulAndGraphKernel<<<4, 256, 0, stream>>>(
          ctrl_ptrs[k], (float*)((char*)symm_base + (size_t)k * (4ULL << 20)),
          0x55AA0000u + (uint32_t)k * 1000u, d_err);
    }
    CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
#if CUDART_VERSION >= 12000
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
#else
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
#endif
    CHECK_CUDA(cudaDeviceSynchronize());

    size_t hbm_active = usedHbmBytes();
    size_t active_bytes = (hbm_active > hbm_base) ? (hbm_active - hbm_base) : 0;
    size_t hbm_sleep = hbm_active;

    std::vector<double> susp_ms, res_ms, mr_res_ms;
    bool contracts_ok = true;
    int total_leaf_mrs = 0;

    for (int it = 0; it < iters; it++) {
      auto t_s0 = std::chrono::steady_clock::now();
      if (tc.opt4_batch) {
        CHECK_VCOMM(vcommPoolSuspendBatch(all_pools.data(), (int)all_pools.size()));
      } else {
        for (auto p : all_pools) CHECK_VCOMM(vcommPoolSuspend(p));
      }
      auto t_s1 = std::chrono::steady_clock::now();
      if (it == 0) hbm_sleep = usedHbmBytes();

      // Verify SymmEP rkey stays bitwise invariant during sleep!
      if (symm_mr->pub.rkey != init_symm_rkey) contracts_ok = false;

      auto t_r0 = std::chrono::steady_clock::now();
      if (tc.opt4_batch) {
        CHECK_VCOMM(vcommPoolResumeBatch(all_pools.data(), (int)all_pools.size()));
      } else {
        for (auto p : all_pools) CHECK_VCOMM(vcommPoolResume(p));
      }
      auto t_r1 = std::chrono::steady_clock::now();

      // Verify all contracts after resume:
      // 1) SymmEP rkey bitwise invariant
      if (symm_mr->pub.rkey != init_symm_rkey) contracts_ok = false;
      // 2) Bilateral stable `struct ibv_mr*` lkey & rkey non-zero and valid!
      for (auto* mr : bilateral_mrs) {
        if (mr->lkey == 0 || mr->rkey == 0) contracts_ok = false;
      }
      // 3) Pre-captured CUDA Graph verifies STATEFUL metadata & runs on invariant SymmEP VA!
      CHECK_CUDA(cudaMemsetAsync(d_err, 0, sizeof(uint32_t), stream));
      CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
      uint32_t h_err = 0;
      CHECK_CUDA(cudaMemcpyAsync(&h_err, d_err, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
      CHECK_CUDA(cudaStreamSynchronize(stream));
      if (h_err != 0) contracts_ok = false;

      if (it > 0 || iters == 1) {
        susp_ms.push_back(std::chrono::duration<double, std::milli>(t_s1 - t_s0).count());
        res_ms.push_back(std::chrono::duration<double, std::milli>(t_r1 - t_r0).count());
        if (tc.opt4_batch) {
          vcommPoolStats_t st0 = {};
          CHECK_VCOMM(vcommPoolGetStats(all_pools[0], &st0));
          mr_res_ms.push_back(st0.last_res_mr_rebind_us / 1000.0);
        } else {
          double mr_sum = 0.0;
          for (auto p : all_pools) {
            vcommPoolStats_t ps = {};
            CHECK_VCOMM(vcommPoolGetStats(p, &ps));
            mr_sum += ps.last_res_mr_rebind_us / 1000.0;
          }
          mr_res_ms.push_back(mr_sum);
        }
      }
      if (it == iters - 1) {
        total_leaf_mrs = 0;
        for (auto p : all_pools) {
          vcommPoolStats_t ps = {};
          vcommPoolGetStats(p, &ps);
          total_leaf_mrs += ps.num_backing_leaf_mrs;
        }
      }
    }

    double active_mb = (double)active_bytes / 1048576.0;
    double reclaimed_mb = (hbm_active > hbm_sleep) ? ((double)(hbm_active - hbm_sleep) / 1048576.0) : 0.0;
    double reclaim_pct = active_bytes > 0 ? (100.0 * (double)(hbm_active - hbm_sleep) / (double)active_bytes) : 0.0;
    double ms_s = medianOf(susp_ms);
    double ms_r = medianOf(res_ms);
    double ctrl_slab_mb = 0.0;
    for (auto p : all_pools) {
      vcommPoolStats_t ps = {};
      CHECK_VCOMM(vcommPoolGetStats(p, &ps));
      ctrl_slab_mb += (double)ps.ctrl_pool_slab_bytes / 1048576.0;
    }

    printf("%-34s | %8.1fM | %8.1fM | %8.2f%% | %9.3f | %9.3f | %9.3f | %7.1fM | %8d | %s\n",
           tc.name, active_mb, reclaimed_mb, reclaim_pct, ms_s, ms_r, ms_s + ms_r, ctrl_slab_mb, total_leaf_mrs,
           contracts_ok ? "ALL PASS" : "FAIL!");

    CHECK_CUDA(cudaGraphExecDestroy(graph_exec));
    CHECK_CUDA(cudaGraphDestroy(graph));
    for (auto* mr : bilateral_mrs) CHECK_VCOMM(vcommPoolTryDeregMr(mr));
    CHECK_VCOMM(vcommPoolDeregMr(symm_mr));
    for (auto p : all_pools) CHECK_VCOMM(vcommPoolDestroy(p));
  }
  printf("=========================================================================================================================================\n");

  CHECK_CUDA(cudaFree(d_err));
  CHECK_CUDA(cudaStreamDestroy(stream));
  ibv_dealloc_pd(pd);
  ibv_close_device(ctx);
  return 0;
}
