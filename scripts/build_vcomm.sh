#!/usr/bin/env bash
# One-command builder for VComm-NCCL (libnccl.so.2.32.7) and all 4 evaluation benchmarks.
# Example:
#   CUDA_HOME=/usr/local/cuda GPU_ARCH=sm_120 CXX=g++-14 bash scripts/build_vcomm.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
CXX="${CXX:-g++}"
GPU_ARCH="${GPU_ARCH:-sm_90}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)}"

COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}}"

echo "=== [1/4] Building Standalone libvcomm_pool.so (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}) ==="
make -C "${ROOT_DIR}/vcomm_pool" all \
  CUDA_HOME="${CUDA_HOME}" \
  GPU_ARCH="${GPU_ARCH}" \
  CXX="${CXX}"

echo "=== [2/4] Building Thin-Adapter VComm-NCCL (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}, JOBS=${JOBS}) ==="
make -C "${ROOT_DIR}/vcomm_nccl" -j "${JOBS}" src.build \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CUDA_HOME="${CUDA_HOME}" \
  CXX="${CXX}" \
  NVCC_GENCODE="${NVCC_GENCODE}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/vcomm_nccl/build/lib/libvcomm_pool.so"

echo "=== [3/4] Building VComm Python Runtime Hooks (libvcomm_pg_hook.so + libvcomm_symm_ep.so) ==="
make -C "${ROOT_DIR}/python/vcomm" -j 2 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CXX="${CXX}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/python/vcomm/lib/libvcomm_pool.so"

echo "=== [4/4] Building VComm Benchmark Suite ==="
make -C "${ROOT_DIR}/benchmarks" -j 4 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  CXX="${CXX}" \
  GPU_ARCH="${GPU_ARCH}"

echo "=== Build Complete ==="
ls -lh "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" \
       "${ROOT_DIR}/vcomm_nccl/build/lib/libnccl.so.2.32.7" \
       "${ROOT_DIR}/python/vcomm/lib/libvcomm_pg_hook.so" \
       "${ROOT_DIR}/python/vcomm/lib/libvcomm_symm_ep.so" \
       "${ROOT_DIR}/benchmarks/vcomm_invariant_rkey_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_symm_ep_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_nccl_e2e_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_colocated_rl_e2e" \
       "${ROOT_DIR}/benchmarks/vcomm_hetero_ortho_bench" \
       "${ROOT_DIR}/benchmarks/vcomm_p2p_ipc_bench"
