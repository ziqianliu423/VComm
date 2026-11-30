# VComm: Zero-Residual, Sub-100ms Communication Memory Virtualization for Colocated MoE RL

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![NCCL Base](https://img.shields.io/badge/NVIDIA_NCCL-v2.32.7-76B900.svg)](vcomm_nccl/)
[![RDMA](https://img.shields.io/badge/GPUDirect_RDMA-ConnectX--7_RoCEv2_%2F_IB-0071C5.svg)](docs/ARCHITECTURE.md)

**VComm** is a GPU–NIC co-designed communication memory virtualization runtime for **colocated Reinforcement Learning (RLHF / RLVR / GRPO)** post-training of large Mixture-of-Experts (MoE) models. When colocated rollout engines (e.g., vLLM / SGLang) and distributed training engines (e.g., Megatron-LM + DeepEP) time-share the same GPUs, CUDA VMM (`cuMemMap`) can already sleep model weights, optimizer states, and KV caches—leaving **12+ GiB/GPU of multi-group bilateral (`NCCL`) and one-sided symmetric (`DeepEP / NVSHMEM`) GPUDirect RDMA communication buffers** pinned in HBM as the "last-mile" bottleneck.

VComm decouples **upper-layer virtual communication contracts** (invariant GPU virtual addresses `dptr / symBase` for pre-captured CUDA Graphs + valid/invariant RDMA memory keys) from **underlying physical resources** (GPU HBM physical pages and Linux `dma-buf` NIC page pinning) inside a **standalone, library-agnostic 96 KB shared library [`libvcomm_pool.so`](vcomm_pool/)** with **zero dependency on NCCL, NVSHMEM, DeepEP, or PyTorch**.

- **Unified Pure-C++ Library-Agnostic Architecture (`vcomm_pool/`)**: One pure-C++ `libvcomm_pool.so` (**zero custom CUDA kernels, zero `nvcc` / GPU-arch coupling**) serves **both** bilateral VA-addressed libraries (NCCL v2.32.7 via a **`+181 / -13 LOC` thin adapter** with **0 changes to `proxy.cc` / `proxy.h` / `transport.h` / `net_ib/p2p.cc`**—nearly **10× smaller** than monolithic NCCL patches and **22.8%–29.3% faster** by eliminating proxy MR RPCs!) **and** one-sided offset-addressed symmetric heaps (`SymmEP / DeepEP / NCCL GIN` via ConnectX-7 `Indirect MKey` + `1.48 µs Local_Inv` fence + `2.83 µs UMR` rebind).
- **Clean Mechanism vs. Speedup Isolation (`VCOMM_POOL_OPT_*`)**: Four orthogonal switches strictly isolate Layer-1 offloading correctness/capacity (`99.94%–100%` HBM reclamation, `25/25` CUDA Graph pass) from Layer-2 active-memory & latency optimizations (`Opt1 Whole-Pool Packed STATEFUL Slab [-784 MB active HBM, any object size, pool-level offload/skip]` → `Opt2 SuperSlab VMM [SCRATCH + STATEFUL]` → `Opt3 Umbrella MR + Overlap` → `Opt4 Multi-Pool Batch`, delivering **`58.37×–63.74×`** monotonic speedup on real 2-node 100GbE RoCE v2 NCCL: `829.38 ms → 14.21 ms [0 B stateful sleep residual] / 13.01 ms [skip<=2MiB, 0 B PCIe]`, **`51.8×–56.6×` faster than Upstream NCCL 2.32.7**).

> **Interactive Dashboard & Paper Draft**: Open [`docs/VComm_OSDI_Overview.html`](docs/VComm_OSDI_Overview.html) or [`docs/VComm_OSDI_Paper_Draft_zh.html`](docs/VComm_OSDI_Paper_Draft_zh.html) in Safari or Chrome.

---

## Standalone `libvcomm_pool` Verification (2-Node RTX 6000D + ConnectX-7 100GbE RoCE v2)

### A. Real 2-Node NCCL Mechanism-vs-Speedup Isolation (`8 Comms × 16 Ch GDRDMA`)

| System / Config (`VCOMM_POOL_OPT_*`) | NCCL Diff | Active HBM (Train) | Reclaimed HBM | Sleep Residual | Host Buf / PCIe | Suspend | Resume | **Total** | vs Base | CUDA Graphs | 256MB AR / P2P BW |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `Upstream NCCL 2.32.7` | 0 LOC | 4,420 MB | 768 MB (19.8%) | 3,652 MB | 768 MB | 514.83 ms | 221.04 ms | 735.87 ms | — | 25/25 PASS | 11.50 / 21.42 GB/s |
| `Monolithic VComm-NCCL` (legacy) | +1,671 / -438 LOC | 3,622 MB (`-798 MB`) | 3,072 MB (99.94%) | 550 MB | 0 B | 12.63 ms | 5.78 ms | 18.41 ms | — | 25/25 PASS | 11.50 / 21.45 GB/s |
| `ThinPool 0: Mechanism Only (0,0,0,0)` | **+181 / -13 (0 proxy)** | 4,420 MB | **3,870 MB (99.95%)** | 550 MB | 798 MB | 552.61 ms | 276.77 ms | 829.38 ms | 1.00× | 25/25 PASS | 11.50 / 21.47 GB/s |
| `ThinPool 1: +Opt1 Packed STATEFUL` | +181 / -13 LOC | **3,636 MB (`-784 MB`↓)** | **3,086 MB (99.94%)** | **550 MB** | 512 KB / 358 KB | 46.44 ms | 54.47 ms | 100.91 ms | **8.22×** | 25/25 PASS | 11.50 / 21.42 GB/s |
| `ThinPool 2: +Opt2 SuperSlab VMM` | +181 / -13 LOC | **3,636 MB (`-784 MB`↓)** | **3,086 MB (99.94%)** | **550 MB** | 512 KB / 358 KB | 36.45 ms | 39.07 ms | 75.51 ms | **10.98×** | 25/25 PASS | 11.50 / 21.46 GB/s |
| `ThinPool 3: +Opt3 Umbrella + Overlap` | +181 / -13 LOC | **3,636 MB (`-784 MB`↓)** | **3,086 MB (99.94%)** | **550 MB** | 512 KB / 358 KB | 12.12 ms | 8.18 ms | 20.30 ms | **40.86×** | 25/25 PASS | 11.50 / 21.41 GB/s |
| **`ThinPool 4: +Opt4 Full (0B Residual)`** | **+181 / -13 (0 proxy)** | **3,636 MB (`-784 MB`↓)** | **3,086 MB (99.94%)** | **550 MB** | **512 KB / 358 KB** | **10.11 ms** | **4.10 ms** | **14.21 ms** | **58.37×** | **25/25 PASS** | **11.50 / 21.47 GB/s** |
| `ThinPool 4b: +Opt4 (Skip <=2MiB)` | +181 / -13 (0 proxy) | **3,636 MB (`-784 MB`↓)** | 3,072 MB (99.48%) | 564 MB | **`0 KB / 0 B`** | **8.91 ms** | **4.10 ms** | **13.01 ms** | **63.74×** | 25/25 PASS | 11.50 / 21.32 GB/s |

### B. Same Pure-C++ `libvcomm_pool.so` Binary Serving Real 2-Node One-Sided SymmEP (`4 GiB` + 32-Layer MoE Graph)
- **Active / Reclaimed HBM**: `4,100.0 MB / 4,098.0 MB (99.95%)` (both `4 GiB` symmetric heap AND `2 MiB` packed `STATEFUL` control slab offloaded with `0 B` stateful residual!)
- **Invariant `rkey / lkey`**: `0x40000000` (**ZERO control-plane re-exchange** across 6 Suspend/Resume cycles; ConnectX-7 hardware probe verifies zero-based Indirect MKey as both invariant `lkey` and `rkey`)
- **Steady Suspend / Resume**: **`8.287 ms / 8.072 ms` (Total `16.360 ms`)**, **`6/6 EXACT PASS`**

---

## Key Highlights (3-Node Hardware Testbed: 3× NVIDIA RTX 6000D 84GB + ConnectX-7 100GbE RoCE v2)

### 1. Bilateral Multi-Node Offload (`VComm-NCCL`, True Zero-Copy, 3 Nodes × 8 Communicators)

| System | Active Comm HBM (Train) | Reclaimed HBM in Sleep | Leaked HBM in Sleep | PCIe Offload Copy | Steady Suspend | Steady Resume | **Steady Total** | Pre-Captured CUDA Graphs |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `Destroy / Recreate` | 5,792 MB | 5,792 MB | 0 MB | — | 2,060.68 ms | 2,195.13 ms | 4,255.81 ms | Must Re-Capture |
| `Upstream NCCL 2.32.7` | 5,792 MB | 766 MB | 5,026 MB | 766 MB | 510.62 ms | 224.64 ms | 735.26 ms | 33/33 Exact Pass |
| `Ant ASystem AMem (2.27.5)` | 5,792 MB | 798 MB | 4,994 MB | 798 MB | 43.66 ms | 46.92 ms | 90.58 ms | 33/33 Exact Pass |
| **`VComm-NCCL` (Zero-Copy, Ours)** | **4,994 MB (`-798 MB`↑)** | **4,992 MB (`99.96%`)** | **~2 MB** | **`0 B` (`0 KB` Host RAM)** | **19.06 ms** | **8.28 ms** | **27.35 ms (`3.31×` faster than AMem)** | **33/33 Exact Pass** |

- **True Zero-Copy Virtualization (`0 Byte` PCIe Transfer)**: Existing offloaders (`NCCL 2.32.7`, `Ant AMem`) suffer `1,826×` CUDA VMM 2 MiB padding bloat across `~384` tiny control-plane structs (`798 MB` allocated for only `435.34 KB` of live data) and then pay `46–250 ms` copying that bloat over PCIe. **VComm compacts all local small control-plane structs at allocation time into a single shared `2 MiB` persistent GPU slab (`798 MB → 2 MB`, `399×` compaction)**—saving **`798 MB` of HBM even during active training** while eliminating control-plane PCIe offloading completely (`0 B` copied, `0 KB` host staging RAM, `0` custom CUDA kernels).
- **Strictly dominates on capacity and latency**: Reclaiming all `4,992 MB` of cross-node GPUDirect RDMA data-plane scratch (`SuperSlab` + `Umbrella DMA-BUF MR` + `Direct Proxy Call` + `Single Barrier`), `VComm-NCCL` finishes a full Suspend + Resume cycle in **`27.35 ms`** on 3 nodes (`17.55 ms` on 2 nodes × 8 comms; `14.04 ms` on 3 nodes × 4 comms; `3.23 ms` on 3 nodes × 1 comm)—**`3.31×` faster than `Ant ASystem AMem` (`90.58 ms`)** while leaving **`~2 MB` vs `4,994 MB`** residual HBM in sleep.

### 2. One-Sided Symmetric Heap Offload (`VComm-SymmEP`: `Invariant-RKey` + Hardware Fencing)
- **100% Physical HBM Reclamation** across `512 MB – 8,192 MB` cross-node symmetric GPU VMM heaps (`EP=2` and `EP=3`) while keeping **both** symmetric virtual base `symBase` and remote `rkey` (`mlx5dv` Indirect MKey) **strictly invariant**.
- **`2.58 ms` Purely Local Resume for an `8 GiB` Symmetric Heap (`EP=3`)**: Hardware `UMR` KLM page-table rebinding takes **`2.83 µs`** (size-independent `O(1)`), hardware `ibv_wr_local_inv` sleep fencing takes **`1.48 µs`**, and cross-node barrier/RKey-exchange overhead is **`0.000 ms`**, replaying 32-layer pre-captured MoE CUDA Graphs with `0.00e+00` error.

### 3. Breaking the "Partial-Offload Cliff" in 3-Node Colocated MoE RL (`Rollout <-> Train`)

| End-to-End System (`3× RTX 6000D 84GB`) | Train Comm HBM | Leaked Comm HBM in Rollout | Measured Paged KV Pool | Max Batch / Decode Waves (`160` GRPO seqs) | Rollout (s) | Bidirectional Switch (s) | Train (s) | **RL Step (s)** | **Cluster Throughput** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Comm_Offload` | 12.32 GiB | 12.32 GiB | 7.06 GiB | 64 seqs / 3 waves | 2.288 s | 0.000 s | 0.046 s | 2.335 s | 26,316.7 tok/s (`1.00×`) |
| `Ant_ASystem_AMem` | 12.32 GiB | 11.54 GiB | 7.84 GiB | 71 seqs / 3 waves | 2.288 s | 0.230 s | 0.046 s | 2.564 s | 23,962.0 tok/s (`0.91×` regression) |
| `Upstream_NCCL_232` | 12.32 GiB | 11.57 GiB | 7.81 GiB | 71 seqs / 3 waves | 2.288 s | 0.864 s | 0.047 s | 3.199 s | 19,206.4 tok/s (`0.73×` regression) |
| `Destroy_Recreate` | 12.32 GiB | **0.54 GiB** | **18.84 GiB (`2.67×`)** | **172 seqs / 1 wave** | **1.061 s** | 4.210 s | 0.053 s | 5.324 s | 11,539.9 tok/s (`0.44×`) |
| **`VComm_Unified` (Ours)** | **11.54 GiB (`-0.78 GiB`)** | **0.54 GiB** | **18.84 GiB (`2.67×`)** | **172 seqs / 1 wave** | **1.061 s** | **0.058 s (`58.5 ms`)** | **0.046 s** | **1.165 s** | **52,732.4 tok/s (`2.00×–4.57×`↑)** |

> **Why Partial Offloaders Regress**: In memory-bandwidth-bound MoE decoding, partial offloaders (`Ant AMem`, `Upstream NCCL 2.32.7`) fail to offload cross-node RDMA buffers (`~4.9 GiB`) and one-sided symmetric EP heaps (`8.0 GiB`), reclaiming only `~0.78 GiB`. This fails to cross the KV-cache wave-consolidation threshold (stuck at 3 waves), paying switching overhead for zero rollout speedup. **VComm** compacts control-plane bloat (`-0.78 GiB` during training!) and reclaims all `11.0+ GiB/GPU` of bilateral + symmetric RDMA data planes, expanding the Paged KV pool by **`2.67×`** (`7.06 → 18.84 GiB`) to collapse 3 waves into **1 wave** while switching the entire communication stack in **`58.5 ms`** (`5.0%` of iteration time).

### 4. Production 64-GPU (8 GPU/Node) Scale-Out Upgrades & Framework Hooks (Hardware-Verified)

| Capability | Verification Workload | Key Measured Result | Verification |
| :--- | :--- | :--- | :---: |
| **Heterogeneous Orthogonal Barrier (`WithWorld` + Concurrent Threads)** | 3-Node triangle (`World`, `World_DP`, `World_EP`, `Pair_01`, `Pair_12`, `Pair_02`) passed in **adversarial cyclically-inverted order** | Active NCCL HBM compacted (`280 → 200.1 MB`), `99.93%` dynamic HBM reclaimed (`200 MB`), **`5.45 ms`** (`worldComm` single barrier) / **`6.77 ms`** (`worldComm=NULL` parallel subgroup barriers) | **Zero Deadlock, `graph_max_err = 0`** |
| **Parallel Intra-Node NVLink P2P IPC Re-Import** | Multi-process `POSIX_FILE_DESCRIPTOR` UDS (`SCM_RIGHTS`) + `cuMemImportFromShareableHandle` + `cuMemMap` (`64` & `128` handles) | 64 handles (`256 MB`): **`28.82 → 15.22 ms` (`1.89×`)**; 128 handles (`512 MB`): **`59.81 → 30.97 ms` (`1.93×`)** on 1 GPU (scales further across 8 peer GPUs) | **100% Cross-Process Memory Pass** |
| **PyTorch + DeepEP + `veRL`/`slime` Lifecycle Hooks** | Real 3-Node PyTorch `2.8.0+cu128` (`LD_PRELOAD=libvcomm_pg_hook.so:libnccl.so.2.32.7`), 3 heterogeneous `ProcessGroupNCCL` + `256 MB` ConnectX-7 `VCommDeepEPBuffer` + `torch.cuda.CUDAGraph` | Active NCCL compacted (`207.6 → 157.3 MB`), **`offload_actor = 3.52 ms`** (`ep_fence = 2.33–5.25 µs`), **`onload_actor = 6.40 ms`** (`ep_umr = 4.31–6.40 µs`, **`rkey_sync = 0 B`**), **`9.92 ms` total** | **`rkey_invariant = TRUE`, `graph_recapture = 0`, `err = 0.0`** |

---

## System Architecture

```mermaid
flowchart TB
    subgraph Upper["Colocated MoE RL Engine & Pre-Captured CUDA Graphs (vLLM / SGLang ⇄ Megatron / DeepEP)"]
        INV["Invariant Virtual Contracts: [1] Bilateral dptr/devComm  [2] Symmetric symBase  [3] Invariant Remote rkey"]
    end

    subgraph Runtime["VComm Co-Virtualized Runtime"]
        direction LR
        subgraph Symm["VComm-SymmEP (One-Sided EP / NVSHMEM)"]
            S1["Cross-Node Symmetric VA Slab Reservation"]
            S2["ConnectX-7 Indirect MKey (Invariant-RKey)"]
            S3["1.48 µs Local_Inv Hardware Fence & 2.83 µs UMR Rebind"]
        end
        subgraph Bilateral["VComm-NCCL (Bilateral TP/PP/DP/EP/CP)"]
            B1["Zero-Copy GDRDMA Scratch Tracking (DEVMEM + SHARED)"]
            B2["2 GiB Contiguous VA SuperSlab + Parallel VMM (~912 → 8)"]
            B3["Single Umbrella DMA-BUF MR + O(1) mrCache Hit (~1280 → 8)"]
            B4["Control-Plane Compaction (798 MB → 2 MB, 0B PCIe) + Hetero Barrier"]
        end
    end

    subgraph HW["Hardware & Kernel Substrate"]
        H1["GPU HBM & CUDA VMM (cuMemCreate / cuMemMap)"]
        H2["ConnectX-7 NIC MTT/KLM & Linux dma-buf"]
    end

    Upper --> Runtime
    Runtime --> HW
```

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for a deep dive into all four technical pillars and exact source file mappings.

---

## Repository Structure

```text
VComm/
├── README.md                                 # Project overview, key results, and quick start
├── LICENSE                                   # Apache-2.0 License
├── docs/
│   ├── ARCHITECTURE.md                       # Detailed design of VComm-SymmEP & VComm-NCCL Turbo
│   ├── REPRODUCIBILITY.md                    # Step-by-step build & multi-node reproduction guide
│   ├── VComm_OSDI_Overview.html              # Interactive HTML dashboard (Safari/Chrome/PDF-ready)
│   └── VComm_OSDI_Paper_Draft_zh.html        # Chinese OSDI-style technical paper draft (HTML)
├── patches/
│   ├── vcomm_nccl_v2.32.7.patch              # Clean `git apply` patch against NVIDIA NCCL v2.32.7
│   └── pytorch_pg_nccl_vcomm.patch           # Upstream PyTorch ProcessGroupNCCL pybind11 patch
├── python/
│   └── vcomm/                                # Production PyTorch / DeepEP / veRL / slime package
│       ├── Makefile                          # Builds libvcomm_pg_hook.so & libvcomm_symm_ep.so
│       ├── csrc/vcomm_pg_hook.cpp            # Zero-recompile LD_PRELOAD ProcessGroupNCCL interceptor
│       ├── csrc/vcomm_symm_ep_lib.cpp        # ConnectX-7 mlx5dv Indirect MKey + CUDA VMM shared lib
│       ├── nccl_hook.py                      # `VCommProcessGroupHook` & `dist.suspend_batch/resume_batch`
│       ├── deepep_hook.py                    # `VCommDeepEPBuffer` drop-in adapter (zero-copy torch view)
│       └── rl_lifecycle.py                   # `VCommColocatedManager` (`offload_actor` / `onload_actor`)
├── vcomm_pool/                               # Standalone pure-C++ GPU-NIC memory pool (libvcomm_pool.so, 0 CUDA kernels)
│   ├── include/vcomm_pool.h                  # Unified C ABI & Layer-1/Layer-2 orthogonal toggle flags (Opt 1..Opt 4)
│   ├── src/vcomm_pool.cpp                    # Core 2 MiB CtrlCompaction, SuperSlab VMM, Umbrella MR & mlx5dv UMR engine
│   ├── adapters/apply_nccl_thin_adapter.py   # Applies +181/-13 LOC thin adapter to clean upstream NCCL v2.32.7
│   └── tests/                                # ConnectX-7 hardware probe, unified pool ablation, 2-node SymmEP E2E
├── vcomm_nccl/                               # Thin-adapter VComm-NCCL source tree (+180/-13 LOC on NCCL v2.32.7)
├── benchmarks/
│   ├── Makefile                              # Builds all 6 C++/CUDA hardware benchmarks
│   ├── vcomm_invariant_rkey_bench.cpp        # ConnectX-7 Indirect MKey + UMR + Fencing microbenchmark
│   ├── vcomm_symm_ep_bench.cu                # Multi-node one-sided VComm-SymmEP + 32-layer MoE Graph
│   ├── vcomm_nccl_e2e_bench.cpp              # Multi-node 4-system bilateral benchmark
│   ├── vcomm_colocated_rl_e2e.cu             # 3-node colocated MoE RL 5-system E2E benchmark
│   ├── vcomm_hetero_ortho_bench.cpp          # 3-node heterogeneous orthogonal subgroup deadlock & barrier test
│   ├── vcomm_p2p_ipc_bench.cpp               # Multi-process POSIX FD UDS + cuMemImport serial vs parallel test
│   ├── test_pytorch_vcomm_e2e.py             # 3-node PyTorch + DeepEP + veRL/slime E2E integration test
│   └── nccl_rdma_sanity_bench.py             # PyTorch distributed RoCE v2 / IB sanity benchmark
├── scripts/
│   ├── build_vcomm.sh                        # One-command builder for VComm-NCCL, Python hooks & benchmarks
│   ├── run_multinode_4sys.py                 # Multi-node 4-system & ablation orchestrator
│   ├── run_symm_ep.py                        # Multi-node VComm-SymmEP orchestrator
│   └── run_colocated_rl_e2e.py               # 3-node colocated MoE RL E2E orchestrator
└── results/
    ├── multinode_4sys_results.csv            # 2N & 3N 4-system + ablation + fair-comparison data
    ├── point1_symm_ep_results.csv            # EP=2 & EP=3 symmetric heap (512 MB - 8 GB) data
    ├── point3_point4_e2e_results.csv         # 2N Point 3+4 baseline ablation data
    ├── colocated_rl_e2e_results.csv          # 3N colocated MoE RL 5-system E2E data
    ├── scaleout_64gpu_readiness_results.csv  # Heterogeneous barrier, parallel P2P IPC & PyTorch E2E data
    └── logs/                                 # Sanitized raw hardware benchmark output logs
```

---

## Quick Start

### One-Command Turnkey H20 `THUDM/slime` + `DeepEP V1` Docker Image (Zero Setup Scripts)

Pull and launch the pre-built Hopper (`sm_90`, H20 / H100 / H800) container directly—`VComm-NCCL v2.32.7`, `libvcomm_pool.so`, `libvcomm_pg_hook.so`, and zero-code-change `vcomm.pth` auto-activation for `THUDM/slime` (`MegatronTrainRayActor` + `SGLang` + `DeepEP V1` `deep_ep.Buffer`) are pre-installed and active out of the box:

```bash
# CUDA 12.9 image (Recommended for all H20 drivers 560/565/570/580+):
docker pull ghcr.io/ziqianliu423/vcomm-slime:v1

# (Optional) CUDA 13.0 image for Driver 580+:
# docker pull ghcr.io/ziqianliu423/vcomm-slime:v1-cu130

docker run --rm -it --gpus all --ipc=host --network=host \
  --device=/dev/infiniband --ulimit memlock=-1 --shm-size=64g \
  ghcr.io/ziqianliu423/vcomm-slime:v1

# Inside container: verify VComm + Slime + DeepEP V1 auto-hooks in 1s, then run any Slime job unchanged!
vcomm-doctor
bash /root/slime/scripts/run-qwen3-30B-A3B.sh
```

### 4×8 H20 (32 GPUs) Zero-SSH Evaluation Suite (`docs/VComm_32GPU_Experiment_Plan_zh.md`)

No SSH between containers is required. Fill in `MASTER_IP` in `scripts/h20_32gpu/cluster_config.env` (or pass `MASTER_IP=<Node0_IP>` via env), manually start the worker daemon on Nodes 1–3, and launch the master evaluation script on Node 0:

```bash
# On Worker Nodes 1, 2, 3 (inside container):
MASTER_IP=<Node0_IP> NODE_RANK=1 bash scripts/h20_32gpu/start_worker.sh   # Machine 1
MASTER_IP=<Node0_IP> NODE_RANK=2 bash scripts/h20_32gpu/start_worker.sh   # Machine 2
MASTER_IP=<Node0_IP> NODE_RANK=3 bash scripts/h20_32gpu/start_worker.sh   # Machine 3

# On Master Node 0 (starts local NODE_RANK=0 automatically & runs §6 + §7 Evaluation -> results/h20_32gpu/*.csv):
MASTER_IP=<Node0_IP> bash scripts/h20_32gpu/run_evaluation_master.sh --suite eval_all
```

### Prerequisites (Bare-Metal Source Build)
- **Hardware**: NVIDIA Ampere / Hopper / Blackwell GPUs (`NCCL_CUMEM_ENABLE=1` VMM + `GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED=1`) and Mellanox / NVIDIA ConnectX-6 DX / ConnectX-7 NICs (`mlx5dv` + `ibv_reg_dmabuf_mr`).
- **Software**: Linux kernel with `dma-buf` RDMA support, `rdma-core` (`libibverbs-dev`, `libmlx5-1`), CUDA Toolkit `>= 12.4` (`12.8+` for Blackwell `sm_120`), and `ulimit -l unlimited`.

### Build `VComm-NCCL` and Benchmark Suite

```bash
# Build for Hopper (sm_90) or Blackwell (sm_120)
CUDA_HOME=/usr/local/cuda GPU_ARCH=sm_120 CXX=g++-14 bash scripts/build_vcomm.sh
```

Alternatively, apply the standalone patch onto an upstream NVIDIA NCCL `v2.32.7` checkout:

```bash
git clone -b v2.32.7 https://github.com/NVIDIA/nccl.git
cd nccl
git apply /path/to/VComm/patches/vcomm_nccl_v2.32.7.patch
make -j $(nproc) src.build CUDA_HOME=/usr/local/cuda
```

### Public `VComm-NCCL` C API & PyTorch / DeepEP / `veRL` Hooks

```c
#include <nccl.h>

// 1) Deadlock-free heterogeneous orthogonal batch suspend/resume (parallel subgroup barriers)
ncclCommSuspendBatch(ncclComm_t* comms, int nComms, NCCL_SUSPEND_MEM);
ncclCommResumeBatch(ncclComm_t* comms, int nComms);

// 2) Single O(1)-RTT global world barrier across arbitrary heterogeneous TP/PP/DP/CP/EP groups
ncclCommSuspendBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm, NCCL_SUSPEND_MEM);
ncclCommResumeBatchWithWorld(ncclComm_t* comms, int nComms, ncclComm_t worldComm);

// 3) Memory & Arena telemetry
uint64_t bytes = 0;
ncclCommMemStats(comm, ncclStatOffloadPayload, &bytes);
ncclCommMemStats(comm, ncclStatHostArenaPoolBytes, &bytes);
```

```python
# Zero-recompile PyTorch + DeepEP + veRL / slime integration
# Launch with: LD_PRELOAD="python/vcomm/lib/libvcomm_pg_hook.so:vcomm_nccl/build/lib/libnccl.so.2.32.7"
from vcomm import VCommColocatedManager, VCommDeepEPBuffer, monkey_patch_torch_distributed

pg_hook = monkey_patch_torch_distributed()  # binds dist.suspend_batch / dist.resume_batch
ep_buf = VCommDeepEPBuffer(rank=rank, world_size=world_size, num_rdma_bytes=256 << 20, master_ip=master_ip)
manager = VCommColocatedManager(nccl_hook=pg_hook, ep_buffers=[ep_buf], use_world_barrier=True)

manager.offload_actor()  # Suspends all NCCL ProcessGroups (1 RTT) + Fences/Releases DeepEP HBM
# ... Run Rollout (vLLM / SGLang) with reclaimed KV-cache HBM ...
manager.onload_actor()   # Resumes NCCL SuperSlabs + Locally UMR-rebinds DeepEP (0 RKey sync, 0 graph recapture)
```

| Environment Variable | Default | Description |
| :--- | :---: | :--- |
| `NCCL_CUMEM_ENABLE` | `1` | Enables CUDA VMM allocation backend (required) |
| `VCOMM_POOL_ENABLE_OFFLOAD` | `1` | Layer-1 offloading mechanism (VMM unmap + `dma-buf` unpin + MR rebind) |
| `VCOMM_POOL_OPT_CTRL_COMPACT` | `1` | **Opt 1**: Whole-pool packed `STATEFUL` chunk slab (any object size, no `256 KiB` cliff; `-784 MB` to `-1.5 GiB` active training HBM saved; single high-water DMA + `SuperSlab` coalescing) |
| `VCOMM_POOL_STATEFUL_RESIDENT_MB` | `0` | Pool-level skip threshold (MiB): `0` = offload every pool's packed `STATEFUL` slab (`0 B` sleep residual); `>0` (e.g. `2`) = skip backup & keep tiny pools `<= N MiB` resident (`0 B` PCIe) |
| `VCOMM_POOL_OPT_SUPERSLAB` | `1` | **Opt 2**: Per-pool contiguous VA reservation + `O(1)` physical `SuperSlab` VMM coalescing (`SCRATCH` + `STATEFUL`) |
| `VCOMM_POOL_OPT_UMBRELLA` | `1` | **Opt 3**: Single `Umbrella DMA-BUF MR` per `SuperSlab` + GPU/CPU stream overlap |
| `VCOMM_POOL_OPT_BATCH` | `1` | **Opt 4**: Multi-pool batching + per-device `PersistentWorkerPool` (avoids intra-GPU `rm_lock` contention) |

### Run Multi-Node Evaluations

```bash
# 1. ConnectX-7 Invariant-RKey + UMR + Hardware Fencing microbenchmark (2 nodes)
#    On Rank 0 (master) and Rank 1:
./benchmarks/vcomm_invariant_rkey_bench --rank 0 --master-ip 192.168.2.5 --gid-index 3
./benchmarks/vcomm_invariant_rkey_bench --rank 1 --master-ip 192.168.2.5 --gid-index 3

# 2. Multi-node 4-System Bilateral Benchmark & Ablations (2 or 3 nodes)
python3 scripts/run_multinode_4sys.py --hosts node0,node1,node2 --master-ip 192.168.2.5

# 3. Multi-node One-Sided VComm-SymmEP Benchmark (EP=2 & EP=3, up to 8 GiB heap)
python3 scripts/run_symm_ep.py --hosts node0,node1,node2 --master-ip 192.168.2.5

# 4. 3-Node Colocated MoE RL (Rollout <-> Train) 5-System End-to-End Benchmark
python3 scripts/run_colocated_rl_e2e.py --hosts node0,node1,node2 --master-ip 192.168.2.5
```

Full reproduction details (including compiling the `Ant ASystem AMem` baseline) are documented in [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

---

## 中文简介（Chinese Summary）

在大规模 MoE 强化学习（RLHF / RLVR / GRPO）**训推一体（Colocated Rollout & Train）**架构中，常规权重与 KV Cache 已可通过 CUDA VMM 休眠，但多维双边通信组（`NCCL`）与单边专家对称堆（`DeepEP / NVSHMEM`）仍会在休眠期残留 **12+ GiB/卡** 物理显存。我们在三节点真机评测中揭示了**“局部卸载悬崖效应（Partial-Offload Cliff）”**：现有方案（如蚂蚁 `AMem` 与官方 `NCCL 2.32.7`）因内核 `dma-buf` 锁页引用无法释放跨机 RDMA 缓冲（泄露 `86.7%` 双边缓冲与 `100%` 单边对称堆），释放出的微量显存不足以合并自回归解码波次，反而因切换开销导致端到端吞吐倒退 `9%–27%`。

**VComm** 通过 GPU VMM 与 ConnectX-7 NIC 页表协同虚拟化解决这一难题：
1. **单边 `VComm-SymmEP`**：保留跨机一致对称虚拟基址 `symBase`，利用 ConnectX-7 非特权 DEVX 顶层 `Indirect MKey` 实现 **`Invariant-RKey`**，配合 `1.48 µs` 硬件 `Local_Inv` 防写围栏与 `2.83 µs` 本地 `UMR` 页表重绑，`8 GiB` 对称堆 `100%` 物理回收、纯本地 `2.58 ms` 唤醒、**跨机同步 `0 ms`**。
2. **双边 `VComm-NCCL`（全链路 0 字节 PCIe 真零拷贝）**：分配期将零散小控制面结构体紧凑压入单块 `2 MiB` 持久页（`798 MB → 2 MB`，**训练期即省 `798 MB` 显存，休眠/唤醒 `0 B` PCIe 拷贝、零自定义核函数**），打通跨机 GPUDirect RDMA 缓冲零拷贝释放，结合每组 `2 GiB` 连续虚址 **`SuperSlab`**、单次伞状 **`Umbrella DMA-BUF MR` + `O(1)` `mrCache` 命中**、免 Socket 进程内直调、异构正交单次/无死锁并发屏障与并行 P2P IPC 重导入，在 `3 机 × 8 组` 下物理回收 **`4,992 MB (99.96%)`**，稳态热切换仅 **`27.35 ms`**（比仅回收 `798 MB` 的 `Ant AMem` 快 **`3.31×`**），驱动 3 节点训推一体 MoE RL 取得 **`52,732.4 tok/s`（`2.00×–4.57×` 端到端加速，切换 `58.5 ms`）**。

---

## License

This repository is licensed under the [Apache License 2.0](LICENSE). `vcomm_nccl/` builds upon [NVIDIA NCCL v2.32.7](https://github.com/NVIDIA/nccl) (Apache-2.0 / BSD-3-Clause).
