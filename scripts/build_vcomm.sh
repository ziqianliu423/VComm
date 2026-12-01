#!/usr/bin/env bash
# One-command builder for VComm-NCCL (libnccl.so.2.32.7) and all 4 evaluation benchmarks.
# Example:
#   CUDA_HOME=/usr/local/cuda GPU_ARCH=sm_120 CXX=g++-14 bash scripts/build_vcomm.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12* /usr/local/cuda* /tmp/nccl_rdma_test/cuda128; do
    if [ -x "${cand}/bin/nvcc" ]; then
      CUDA_HOME="${cand}"
      break
    fi
  done
  if [ ! -x "${CUDA_HOME}/bin/nvcc" ] && command -v nvcc >/dev/null 2>&1; then
    CUDA_HOME="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  fi
fi

CXX="${CXX:-g++}"
if ! command -v "${CXX}" >/dev/null 2>&1; then
  for cxx_cand in g++ g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
    if command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]; then
      CXX="${cxx_cand}"
      break
    fi
  done
fi

EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS:-}"
EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:-}"
EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS:-}"
EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}"

# Negotiate nvcc <-> host g++ compatibility automatically
PROBE_OBJ="/tmp/.vcomm_nvcc_probe_$$.o"
if ! "${CUDA_HOME}/bin/nvcc" -ccbin "${CXX}" ${EXTRA_NVCCFLAGS} -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
  if "${CUDA_HOME}/bin/nvcc" -ccbin "${CXX}" ${EXTRA_NVCCFLAGS} -allow-unsupported-compiler -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
    EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:+$EXTRA_NVCCFLAGS }-allow-unsupported-compiler"
    echo ">>> [build_vcomm] Enabled -allow-unsupported-compiler for CXX=${CXX}"
  else
    for cxx_cand in g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
      if (command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]) && \
         "${CUDA_HOME}/bin/nvcc" -ccbin "${cxx_cand}" ${EXTRA_NVCCFLAGS} -allow-unsupported-compiler -x cu -c /dev/null -o "${PROBE_OBJ}" >/dev/null 2>&1; then
        CXX="${cxx_cand}"
        EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS:+$EXTRA_NVCCFLAGS }-allow-unsupported-compiler"
        echo ">>> [build_vcomm] Switched CUDA host compiler to CXX=${CXX}"
        break
      fi
    done
  fi
fi
rm -f "${PROBE_OBJ}"

GPU_ARCH="${GPU_ARCH:-sm_90}"
JOBS="${JOBS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 16)}"

COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="${NVCC_GENCODE:--gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}}"

echo "=== [1/4] Building Standalone libvcomm_pool.so (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}, CXX=${CXX}) ==="
make -C "${ROOT_DIR}/vcomm_pool" all \
  CUDA_HOME="${CUDA_HOME}" \
  GPU_ARCH="${GPU_ARCH}" \
  CXX="${CXX}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"

echo "=== [2/4] Building Thin-Adapter VComm-NCCL (CUDA_HOME=${CUDA_HOME}, ARCH=${GPU_ARCH}, JOBS=${JOBS}) ==="
make -C "${ROOT_DIR}/vcomm_nccl" -j "${JOBS}" src.build \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CUDA_HOME="${CUDA_HOME}" \
  CXX="${CXX}" \
  NVCC_GENCODE="${NVCC_GENCODE}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/vcomm_nccl/build/lib/libvcomm_pool.so"

echo "=== [3/4] Building VComm Python Runtime Hooks (libvcomm_pg_hook.so + libvcomm_symm_ep.so) ==="
make -C "${ROOT_DIR}/python/vcomm" -j 2 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  VCOMM_POOL_DIR="${ROOT_DIR}/vcomm_pool" \
  CXX="${CXX}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"
cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${ROOT_DIR}/python/vcomm/lib/libvcomm_pool.so"

echo "=== [4/4] Building VComm Benchmark Suite ==="
make -C "${ROOT_DIR}/benchmarks" -j 4 all \
  CUDA_HOME="${CUDA_HOME}" \
  NCCL_HOME="${ROOT_DIR}/vcomm_nccl/build" \
  CXX="${CXX}" \
  GPU_ARCH="${GPU_ARCH}" \
  EXTRA_CXXFLAGS="${EXTRA_CXXFLAGS}" \
  EXTRA_NVCCFLAGS="${EXTRA_NVCCFLAGS}" \
  EXTRA_INC_FLAGS="${EXTRA_INC_FLAGS}" \
  EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"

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
