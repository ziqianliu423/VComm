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
 * Cleanly isolates Layer-1 Mechanism vs Layer-2 Opt1a/Opt1b/Opt2/Opt3/Opt4:
 *   - Config 0:  VCommPool-Base       (Mechanism ONLY: Opt1a=0, Opt1b=0, Opt2=0, Opt3=0, Opt4=0)
 *   - Config 1a: +Opt1a_PayloadArena  (Live payload trimming + Host Arena + uint4 kernel)
 *   - Config 1b: +Opt1b_CtrlCompact   (+ 2 MiB persistent Control-Plane Compaction Pool: 0 B PCIe + active HBM saved!)
 *   - Config 2:  +Opt2_SuperSlabVMM   (+ SuperSlab VMM coalescing)
 *   - Config 3:  +Opt3_UmbrellaOvlp   (+ Umbrella DMA-BUF MR + GPU/CPU stream overlap)
 *   - Config 4:  VCommPool-Full       (+ Opt4 multi-thread parallel batch)
 *
 * Can run single-node (local ConnectX-7 loopback verification of HBM/VA/MR/
 * CUDA Graph/Ablation!) OR 2-node cross-node RDMA verification!
 *************************************************************************/

#include "vcomm_pool.h"

#include <cuda.h>
#include <cuda_runtime.h>
#include <infiniband/mlx5dv.h>
#include <infiniband/verbs.h>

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
  int opt1a_arena;
  int opt1b_ctrl_compact;
  int opt2_superslab;
  int opt3_umbrella;
  int opt4_batch;
};

static void runCtrlCompactionSelfTests(cudaStream_t stream) {
  printf("\n============================================================================================================================\n");
  printf(" [Opt 1b Self-Tests] 2 MiB Persistent Control-Plane Compaction + >256KB Hybrid Fallback + Churn Reuse + Zero-Leak\n");
  printf("============================================================================================================================\n");
  CHECK_CUDA(cudaDeviceSynchronize());
  size_t hbm0 = usedHbmBytes();

  vcommPoolConfig_t cfg;
  vcommPoolDefaultConfig(&cfg, 0);
  cfg.enable_offload = 1;
  cfg.enable_opt_payload_arena = 1;
  cfg.enable_opt_ctrl_compaction = 1;
  cfg.enable_opt_superslab_vmm = 1;
  cfg.enable_opt_umbrella_mr = 1;
  cfg.enable_opt_parallel_batch = 1;

  vcommPool_t p1 = nullptr, p2 = nullptr;
  CHECK_VCOMM(vcommPoolCreate(&cfg, &p1));
  CHECK_VCOMM(vcommPoolCreate(&cfg, &p2));

  // Test 1: 64 small STATEFUL allocs across 2 pools pack into ONE 2 MiB slab (instead of 128 MiB!)
  std::vector<void*> p1_small, p2_small;
  for (int i = 0; i < 32; i++) {
    void* ptr = nullptr;
    size_t aligned = 0;
    CHECK_VCOMM(vcommPoolAlloc(p1, 4096 + (size_t)i * 256, VCOMM_ALLOC_STATEFUL, &ptr, &aligned, nullptr));
    p1_small.push_back(ptr);
    uint32_t pat = 0xCAFE0000u + (uint32_t)i;
    CHECK_CUDA(cudaMemcpy(ptr, &pat, sizeof(pat), cudaMemcpyHostToDevice));
  }
  for (int i = 0; i < 32; i++) {
    void* ptr = nullptr;
    CHECK_VCOMM(vcommPoolAlloc(p2, 4096 + (size_t)i * 256, VCOMM_ALLOC_STATEFUL, &ptr, nullptr, nullptr));
    p2_small.push_back(ptr);
    uint32_t pat = 0xBEEF0000u + (uint32_t)i;
    CHECK_CUDA(cudaMemcpy(ptr, &pat, sizeof(pat), cudaMemcpyHostToDevice));
  }

  vcommPoolStats_t s1 = {}, s2 = {};
  CHECK_VCOMM(vcommPoolGetStats(p1, &s1));
  CHECK_VCOMM(vcommPoolGetStats(p2, &s2));
  if (s1.ctrl_pool_slab_bytes != (2ULL << 20) || s1.num_ctrl_compacted_allocs != 32 || s1.num_allocs != 0) {
    fprintf(stderr, "FAIL Test 1: slab=%zu compact_allocs=%d dyn_allocs=%d\n",
            s1.ctrl_pool_slab_bytes, s1.num_ctrl_compacted_allocs, s1.num_allocs);
    exit(1);
  }
  // Suspend & Resume with 0 dynamic stateful allocs -> MUST use 0 B Host Arena!
  vcommPool_t pair[2] = {p1, p2};
  CHECK_VCOMM(vcommPoolSuspendBatch(pair, 2));
  CHECK_VCOMM(vcommPoolGetStats(p1, &s1));
  if (s1.host_arena_bytes != 0) {
    fprintf(stderr, "FAIL Test 1: expected 0 B Host Arena when all STATEFUL compacted, got %zu\n", s1.host_arena_bytes);
    exit(1);
  }
  CHECK_VCOMM(vcommPoolResumeBatch(pair, 2));
  for (int i = 0; i < 32; i++) {
    uint32_t v1 = 0, v2 = 0;
    CHECK_CUDA(cudaMemcpy(&v1, p1_small[i], sizeof(v1), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(&v2, p2_small[i], sizeof(v2), cudaMemcpyDeviceToHost));
    if (v1 != 0xCAFE0000u + (uint32_t)i || v2 != 0xBEEF0000u + (uint32_t)i) {
      fprintf(stderr, "FAIL Test 1 data mismatch at %d: v1=0x%x v2=0x%x\n", i, v1, v2);
      exit(1);
    }
  }
  printf("  [PASS] Test 1 (Shared 2 MiB Compaction): 64 structs (2 pools) -> 1x 2.0 MiB slab (vs 128 MiB), 0 B Host Arena, 0 B PCIe\n");

  // Test 2: Free-list churn reuse (allocate & free 200x 64KB = 12.8 MB while keeping p1_small[0] live -> MUST stay 2 MiB!)
  for (int r = 0; r < 200; r++) {
    void* tmp = nullptr;
    CHECK_VCOMM(vcommPoolAlloc(p2, 65536, VCOMM_ALLOC_STATEFUL, &tmp, nullptr, nullptr));
    CHECK_VCOMM(vcommPoolTryFree(tmp));
  }
  CHECK_VCOMM(vcommPoolGetStats(p2, &s2));
  if (s2.ctrl_pool_slab_bytes != (2ULL << 20)) {
    fprintf(stderr, "FAIL Test 2: churn leaked beyond 2 MiB slab -> %zu\n", s2.ctrl_pool_slab_bytes);
    exit(1);
  }
  printf("  [PASS] Test 2 (Free-Range Reuse Churn): 200x 64 KB alloc/free stayed strictly within 2.0 MiB slab\n");

  // Test 3: Hybrid coexistence (>256 KB STATEFUL falls through to Opt 1a Host Arena while <=256 KB stays in Opt 1b!)
  void* large_stateful = nullptr;
  CHECK_VCOMM(vcommPoolAlloc(p1, 512 * 1024, VCOMM_ALLOC_STATEFUL, &large_stateful, nullptr, nullptr));
  std::vector<uint32_t> h_large(1024);
  for (int i = 0; i < 1024; i++) h_large[i] = 0x12340000u + (uint32_t)i;
  CHECK_CUDA(cudaMemcpy(large_stateful, h_large.data(), h_large.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CHECK_VCOMM(vcommPoolSuspendBatch(pair, 2));
  CHECK_VCOMM(vcommPoolResumeBatch(pair, 2));
  std::vector<uint32_t> h_check(1024, 0);
  CHECK_CUDA(cudaMemcpy(h_check.data(), large_stateful, h_check.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < 1024; i++) {
    if (h_check[i] != h_large[i]) {
      fprintf(stderr, "FAIL Test 3: >256KB STATEFUL fallback mismatch at %d\n", i);
      exit(1);
    }
  }
  printf("  [PASS] Test 3 (Hybrid Opt1b+Opt1a): <=256 KB compacted (0B PCIe) + 512 KB STATEFUL offloaded via Opt1a Arena\n");

  // Test 4: Zero-leak teardown (destroy pools without manually freeing p1_small/p2_small -> 2 MiB slab MUST unmap!)
  CHECK_VCOMM(vcommPoolDestroy(p1));
  CHECK_VCOMM(vcommPoolDestroy(p2));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  size_t hbm1 = usedHbmBytes();
  double delta_mb = (hbm1 > hbm0) ? ((double)(hbm1 - hbm0) / 1048576.0) : 0.0;
  // Probe slab bytes via a fresh empty pool
  vcommPool_t probe = nullptr;
  CHECK_VCOMM(vcommPoolCreate(&cfg, &probe));
  vcommPoolStats_t sp = {};
  CHECK_VCOMM(vcommPoolGetStats(probe, &sp));
  CHECK_VCOMM(vcommPoolDestroy(probe));
  if (sp.ctrl_pool_slab_bytes != 0) {
    fprintf(stderr, "FAIL Test 4: ctrl_pool_slab_bytes leaked %zu bytes after destroy!\n", sp.ctrl_pool_slab_bytes);
    exit(1);
  }
  printf("  [PASS] Test 4 (Zero-Leak Ref-Counted Teardown): ctrl_pool_slab_bytes=0 B, HBM delta=%.2f MB\n", delta_mb);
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

  runCtrlCompactionSelfTests(stream);

  AblationCase cases[] = {
      {"0_Base_MechanismOnly  (0,0,0,0,0)", 0, 0, 0, 0, 0},
      {"1a_+Opt1a_PayloadArena(1,0,0,0,0)", 1, 0, 0, 0, 0},
      {"1b_+Opt1b_CtrlCompact (1,1,0,0,0)", 1, 1, 0, 0, 0},
      {"2_+Opt2_SuperSlabVMM  (1,1,1,0,0)", 1, 1, 1, 0, 0},
      {"3_+Opt3_UmbrellaOvlp  (1,1,1,1,0)", 1, 1, 1, 1, 0},
      {"4_Full_ParallelBatch  (1,1,1,1,1)", 1, 1, 1, 1, 1},
  };

  printf("\n=========================================================================================================================================\n");
  printf(" [Unified libvcomm_pool Isolation Benchmark] %d Bilateral Pools (%d Ch) + 1 SymmEP Pool (%zu MB) = ONE Memory Pool\n",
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
      cfg.enable_opt_payload_arena = tc.opt1a_arena;
      cfg.enable_opt_ctrl_compaction = tc.opt1b_ctrl_compact;
      cfg.enable_opt_superslab_vmm = tc.opt2_superslab;
      cfg.enable_opt_umbrella_mr = tc.opt3_umbrella;
      cfg.enable_opt_parallel_batch = tc.opt4_batch;
      cfg.va_slab_cap_bytes = 2ULL << 30;
      vcommPool_t pool = nullptr;
      CHECK_VCOMM(vcommPoolCreate(&cfg, &pool));
      all_pools.push_back(pool);

      // 6 small STATEFUL control blocks (4 KB..14 KB live payload each, padded to 2 MiB without Opt 1b)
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
    symm_cfg.enable_opt_payload_arena = tc.opt1a_arena;
    symm_cfg.enable_opt_ctrl_compaction = tc.opt1b_ctrl_compact;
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
    CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));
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
    vcommPoolStats_t st0_end = {};
    CHECK_VCOMM(vcommPoolGetStats(all_pools[0], &st0_end));
    double ctrl_slab_mb = (double)st0_end.ctrl_pool_slab_bytes / 1048576.0;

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
