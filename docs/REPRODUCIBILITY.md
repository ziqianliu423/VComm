# VComm Artifact Reproducibility Guide

This guide walks through reproducing all single-sided, bilateral, ablation, and 3-node colocated MoE RL end-to-end experiments reported in [`README.md`](../README.md) and [`results/`](../results/).

---

## 1. Environment Preparation

### 1.1 Hardware & System Settings
On every GPU node in the cluster:

1. **Verify Unlimited Locked Memory (`MEMLOCK`)** (mandatory for multi-gigabyte `ibv_reg_dmabuf_mr` & `mlx5dv` UMR):
   ```bash
   ulimit -l
   # Must print: unlimited
   # If not, configure /etc/security/limits.d/99-rdma.conf:
   # * soft memlock unlimited
   # * hard memlock unlimited
   ```
2. **Verify CUDA VMM + GPUDirect RDMA Support**:
   - NVIDIA driver supporting CUDA `>= 12.4` (`12.8+` for Blackwell `sm_120`).
   - ConnectX-6 DX / ConnectX-7 NIC configured for RoCE v2 (`GID_INDEX=3`) or InfiniBand (`GID_INDEX=0`).
   - Check RoCE GID index and active netdev with `ibv_devinfo -v` or `show_gids`.

---

## 2. Building VComm & Baselines

### 2.1 Build `VComm-NCCL` + All 4 Benchmarks
```bash
# Example on RTX 6000D (Blackwell sm_120) with CUDA 12.8 and g++-14:
CUDA_HOME=/usr/local/cuda-12.8 GPU_ARCH=sm_120 CXX=g++-14 bash scripts/build_vcomm.sh
```
For NVIDIA Hopper (`H100 / H800 / H200`), set `GPU_ARCH=sm_90`.

### 2.2 Stage Runtime Bundle Across Nodes
Create a uniform runtime directory (default `/tmp/nccl_rdma_test/e2e_bundle`) on all nodes:
```bash
BUNDLE=/tmp/nccl_rdma_test/e2e_bundle
mkdir -p $BUNDLE/{vcomm,baseline,amem,cuda}

# 1. VComm-NCCL library
cp -a vcomm_nccl/build/lib/libnccl.so* $BUNDLE/vcomm/

# 2. Upstream NVIDIA NCCL v2.32.7 baseline library (built from unmodified v2.32.7)
# cp -a /path/to/clean_nccl_v2.32.7/build/lib/libnccl.so* $BUNDLE/baseline/

# 3. CUDA runtime shared libraries (if not on global LD_LIBRARY_PATH)
cp -a /usr/local/cuda/lib64/libcudart.so* $BUNDLE/cuda/

# 4. Benchmark binaries
cp benchmarks/vcomm_invariant_rkey_bench \
   benchmarks/vcomm_symm_ep_bench \
   benchmarks/vcomm_nccl_e2e_bench \
   benchmarks/vcomm_colocated_rl_e2e \
   $BUNDLE/
```

### 2.3 (Optional) Building the `Ant ASystem AMem` Baseline
To include `Ant ASystem AMem` (`inclusionAI/asystem-amem`) in head-to-head comparisons:
1. Clone `https://github.com/inclusionAI/asystem-amem.git` and `https://github.com/NVIDIA/nccl.git` at tag `v2.27.5-1`.
2. Apply AMem's `third_party/nccl-2.27.5-1.patch` to `nccl`. (If running as non-root, change `/var/run/gmm_lock` in `gmm_common.h` to `/tmp/gmm_lock`; if compiling with GCC 14, replace `-std=c++11`/`-std=c++14` with `-std=c++17` in `makefiles/common.mk`.)
3. Copy `libnccl.so.2.27.5` and `libamem_nccl.so.1` into `$BUNDLE/amem/`.
4. If you do not build AMem, pass `--skip-amem` to the orchestrator scripts.

---

## 3. Running the Experiments

Assume 3 GPU nodes `node0,node1,node2` with passwordless SSH and Rank-0 RoCE v2 IP `192.168.2.5` on interface `ens15f0np0` (`GID_INDEX=3`):

### Experiment 1: ConnectX-7 `Invariant-RKey` + `UMR` + Hardware Fencing Microbenchmark
```bash
# On node0:
/tmp/nccl_rdma_test/e2e_bundle/vcomm_invariant_rkey_bench --rank 0 --master-ip 192.168.2.5 --gid-index 3
# On node1:
/tmp/nccl_rdma_test/e2e_bundle/vcomm_invariant_rkey_bench --rank 1 --master-ip 192.168.2.5 --gid-index 3
```
Verifies:
- `ibv_rereg_mr` returning `EINVAL` on GPU `dma-buf` MRs;
- `1.48 µs` `ibv_wr_local_inv` hardware sleep fence blocking stray remote RDMA writes (`IBV_WC_REM_ACCESS_ERR`);
- `2.27–3.53 µs` size-independent local `UMR` KLM rebinding from `64 MiB` to `8 GiB` with `0` bit errors.

### Experiment 2: Multi-Node One-Sided `VComm-SymmEP` (`EP=2` & `EP=3`, `512 MB – 8 GiB`)
```bash
python3 scripts/run_symm_ep.py \
  --hosts node0,node1,node2 \
  --master-ip 192.168.2.5 \
  --ib-gid-index 3
```
Outputs [`results/point1_symm_ep_results.csv`](../results/point1_symm_ep_results.csv), verifying `100%` symmetric heap HBM reclamation, `1.79–2.58 ms` local resume on `8 GiB` heaps, `0.000 ms` cross-node sync, and `6/6` exact replay (`max_err = 0.00e+00`) of 32-layer pre-captured MoE SwiGLU CUDA Graphs.

### Experiment 3: 2-Node & 3-Node Bilateral 4-System Comparison + Step-by-Step Ablation
```bash
python3 scripts/run_multinode_4sys.py \
  --hosts node0,node1,node2 \
  --master-ip 192.168.2.5 \
  --socket-ifname ens15f0np0 \
  --ib-gid-index 3
```
Outputs [`results/multinode_4sys_results.csv`](../results/multinode_4sys_results.csv), covering:
- `2N × 8 Comms` (`3,872 MB`), `3N × 1 Comm` (`724 MB`), `3N × 4 Comms` (`2,896 MB`), `3N × 8 Comms` (`5,792 MB`);
- Fair local-only comparison (`3N_8c_VComm_LocalOnly`, `798 MB` in `7.43 ms` vs `Ant AMem` `90.58 ms`);
- Step-by-step ablation (`1,027.20 ms` → `360.41 ms` → `30.49 ms`).

### Experiment 4: 3-Node Colocated MoE RL (`Rollout <-> Train`) 5-System End-to-End Benchmark
```bash
python3 scripts/run_colocated_rl_e2e.py \
  --hosts node0,node1,node2 \
  --master-ip 192.168.2.5 \
  --socket-ifname ens15f0np0 \
  --ib-gid-index 3
```
Outputs [`results/colocated_rl_e2e_results.csv`](../results/colocated_rl_e2e_results.csv), measuring live `cudaMemGetInfo` Paged KV Cache expansion (`7.06 → 18.84 GiB`), wave consolidation (`3 → 1` wave), bidirectional switching (`61.0 ms`), and end-to-end cluster throughput (`52,583.7 tok/s`).

### Experiment 5: 64-GPU Scale-Out Verification (Heterogeneous Barriers, Parallel P2P IPC & PyTorch + DeepEP + veRL E2E)

1. **Heterogeneous Orthogonal Subgroup Adversarial Deadlock & `WithWorld` Barrier Test (3 Nodes)**:
   ```bash
   # Launch rank 0, 1, 2 on node0, node1, node2 with NCCL_NET_GDR_LEVEL=SYS NCCL_CUMEM_ENABLE=1:
   ./benchmarks/vcomm_hetero_ortho_bench --rank <R> --nranks 3 --master-ip 192.168.2.5 --port 29922 --iters 5
   ```
   Passes 5 heterogeneous communicators (`World`, `World_DP`, `World_EP`, `Pair_01`, `Pair_12`, `Pair_02`) in cyclically-inverted order per rank, verifying zero deadlock (`6.77 ms` parallel barriers / `5.45 ms` `worldComm` barrier), compacted active HBM (`280 → 200.1 MB`), `99.93%` dynamic HBM reclamation, and `graph_max_err = 0`.

2. **Intra-Node Parallel P2P IPC (`POSIX_FILE_DESCRIPTOR` UDS + `cuMemImport`) Microbenchmark**:
   ```bash
   ./benchmarks/vcomm_p2p_ipc_bench --handles 64 --buf-mb 4 --threads 8 --iters 5
   ./benchmarks/vcomm_p2p_ipc_bench --handles 128 --buf-mb 4 --threads 8 --iters 5
   ```
   Verifies `1.89×–1.93×` multi-threaded speedup (`28.82 → 15.22 ms` / `59.81 → 30.97 ms`) with 100% cross-process GPU memory coherence.

3. **Real 3-Node PyTorch + `VCommDeepEPBuffer` + `VCommColocatedManager` (`veRL` / `slime`) E2E Test**:
   ```bash
   # Launch rank 0, 1, 2 across node0, node1, node2:
   LD_PRELOAD="python/vcomm/lib/libvcomm_pg_hook.so:vcomm_nccl/build/lib/libnccl.so.2.32.7" \
   PYTHONPATH="python:$PYTHONPATH" \
   NCCL_CUMEM_ENABLE=1 NCCL_NET_GDR_LEVEL=SYS NCCL_IB_GID_INDEX=3 \
   python3 benchmarks/test_pytorch_vcomm_e2e.py \
     --rank <R> --world-size 3 --master-addr 192.168.2.5 --ep-mb 256 --kv-mb 2048 --iters 3
   ```
   Verifies transparent tracking of heterogeneous `ProcessGroupNCCL` communicators, `3.52 ms` `offload_actor()` + `6.40 ms` `onload_actor()` (`9.92 ms` total), `0 B` PCIe control-plane offload, invariant ConnectX-7 `rkey` (`0 B` RKey AllGather), zero `torch.cuda.CUDAGraph` re-capture, and `max_err = 0.0`. Results are archived in [`results/scaleout_64gpu_readiness_results.csv`](../results/scaleout_64gpu_readiness_results.csv).
