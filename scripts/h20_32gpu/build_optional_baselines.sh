#!/usr/bin/env bash
# ==============================================================================
# 可选外部对比基线单机编译脚本（由主节点协调器自动在 4 台机器并行触发，零 SSH）
# 构建产物写入 ${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}:
#   1. upstream_nccl/libnccl.so.2.32.7 (官方未修改 NVIDIA NCCL v2.32.7，支持原生 ncclCommSuspend)
#   2. amem/{libnccl.so.2.27.5, libamem_nccl.so.1} (蚂蚁开源 inclusionAI/asystem-amem)
#   3. stock_nccl/libnccl.so.2 (镜像内备份的原始 PyTorch NCCL，无卸载能力，供 No-Offload 对比)
# ==============================================================================

set -euo pipefail

BUNDLE_DIR="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
GPU_ARCH="${GPU_ARCH:-sm_90}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"
COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}"

mkdir -p "${BUNDLE_DIR}/stock_nccl" "${BUNDLE_DIR}/upstream_nccl" "${BUNDLE_DIR}/amem"

# 1. Collect backed-up stock NCCL from container if available
ORIG_NCCL="$(find /opt /usr -name 'libnccl.so.2.orig_stock' 2>/dev/null | head -n 1 || true)"
if [ -n "${ORIG_NCCL}" ] && [ ! -f "${BUNDLE_DIR}/stock_nccl/libnccl.so.2" ]; then
  cp -f "${ORIG_NCCL}" "${BUNDLE_DIR}/stock_nccl/libnccl.so.2"
  ln -sf libnccl.so.2 "${BUNDLE_DIR}/stock_nccl/libnccl.so"
  echo "[Baseline] Staged stock PyTorch NCCL -> ${BUNDLE_DIR}/stock_nccl/libnccl.so.2"
fi

# 2. Build clean Upstream NVIDIA NCCL v2.32.7 (B3)
if [ ! -f "${BUNDLE_DIR}/upstream_nccl/libnccl.so.2.32.7" ]; then
  echo "[Baseline] Building clean Upstream NVIDIA NCCL v2.32.7 (${GPU_ARCH}) ..."
  TMP_UP="/tmp/build_upstream_nccl_232"
  rm -rf "${TMP_UP}"
  git clone --depth 1 --branch v2.32.7-1 https://github.com/NVIDIA/nccl.git "${TMP_UP}" || \
    git clone --depth 1 https://github.com/NVIDIA/nccl.git "${TMP_UP}"
  make -C "${TMP_UP}" -j "${JOBS}" src.build CUDA_HOME="${CUDA_HOME}" NVCC_GENCODE="${NVCC_GENCODE}"
  cp -f "${TMP_UP}/build/lib/libnccl.so"* "${BUNDLE_DIR}/upstream_nccl/"
  rm -rf "${TMP_UP}"
fi

# 3. Build Ant ASystem AMem (B4: NCCL v2.27.5-1 + libamem_nccl.so.1)
if [ ! -f "${BUNDLE_DIR}/amem/libamem_nccl.so.1" ]; then
  echo "[Baseline] Building Ant ASystem AMem (NCCL v2.27.5-1 + libamem_nccl.so.1) ..."
  TMP_AMEM="/tmp/build_ant_amem"
  rm -rf "${TMP_AMEM}"
  mkdir -p "${TMP_AMEM}"
  if git clone --depth 1 https://github.com/inclusionAI/asystem-amem.git "${TMP_AMEM}/asystem-amem" && \
     git clone --depth 1 --branch v2.27.5-1 https://github.com/NVIDIA/nccl.git "${TMP_AMEM}/nccl"; then
    PATCH_FILE="$(find "${TMP_AMEM}/asystem-amem" -name '*nccl*2.27*.patch' | head -n 1 || true)"
    if [ -n "${PATCH_FILE}" ]; then
      git -C "${TMP_AMEM}/nccl" apply "${PATCH_FILE}" || true
    fi
    sed -i 's|/var/run/gmm_lock|/tmp/gmm_lock|g' $(grep -rl '/var/run/gmm_lock' "${TMP_AMEM}" 2>/dev/null || true) 2>/dev/null || true
    if [ -f "${TMP_AMEM}/nccl/makefiles/common.mk" ]; then
      sed -i 's/-std=c++11/-std=c++17/g; s/-std=c++14/-std=c++17/g' "${TMP_AMEM}/nccl/makefiles/common.mk" || true
    fi
    make -C "${TMP_AMEM}/nccl" -j "${JOBS}" src.build CUDA_HOME="${CUDA_HOME}" NVCC_GENCODE="${NVCC_GENCODE}"
    cp -f "${TMP_AMEM}/nccl/build/lib/libnccl.so"* "${BUNDLE_DIR}/amem/"
    # Build AMem plugin library
    AMEM_DIR="$(dirname "$(find "${TMP_AMEM}/asystem-amem" -name 'Makefile' -o -name 'CMakeLists.txt' | head -n 1)")"
    if [ -f "${AMEM_DIR}/Makefile" ]; then
      make -C "${AMEM_DIR}" -j "${JOBS}" CUDA_HOME="${CUDA_HOME}" NCCL_HOME="${TMP_AMEM}/nccl/build" || true
    elif [ -f "${AMEM_DIR}/CMakeLists.txt" ]; then
      cmake -S "${AMEM_DIR}" -B "${AMEM_DIR}/build" -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" -DNCCL_ROOT="${TMP_AMEM}/nccl/build" && \
      cmake --build "${AMEM_DIR}/build" -j "${JOBS}" || true
    fi
    find "${TMP_AMEM}/asystem-amem" -name 'libamem*.so*' -exec cp -f {} "${BUNDLE_DIR}/amem/" \;
    if [ -f "${BUNDLE_DIR}/amem/libamem_nccl.so" ] && [ ! -f "${BUNDLE_DIR}/amem/libamem_nccl.so.1" ]; then
      ln -sf libamem_nccl.so "${BUNDLE_DIR}/amem/libamem_nccl.so.1"
    fi
  else
    echo "[WARN] Network unavailable to clone Ant AMem; skipping optional AMem build."
  fi
  rm -rf "${TMP_AMEM}"
fi

ls -lh "${BUNDLE_DIR}/upstream_nccl/" "${BUNDLE_DIR}/amem/" 2>/dev/null || true
