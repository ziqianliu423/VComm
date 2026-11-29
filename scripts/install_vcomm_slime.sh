#!/usr/bin/env bash
# One-command installer for VComm inside `slimerl/slime` (or `lmsysorg/sglang` / `verl`) containers.
# Works both during `docker build` (without GPUs, via CUDA lib64/stubs) and inside a running H20 pod.
#
# Usage:
#   GPU_ARCH=sm_90 bash scripts/install_vcomm_slime.sh

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
GPU_ARCH="${GPU_ARCH:-sm_90}"
CXX="${CXX:-g++}"
PREFIX_DIR="${PREFIX_DIR:-/opt/vcomm}"
REPLACE_SYSTEM_NCCL="${REPLACE_SYSTEM_NCCL:-1}"
CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"

echo "=== [VComm-Slime Installer] CUDA_HOME=${CUDA_HOME} | GPU_ARCH=${GPU_ARCH} | PREFIX=${PREFIX_DIR} ==="

# 1. Ensure rdma-core / mlx5dv headers are present
if [ ! -f /usr/include/infiniband/mlx5dv.h ] || [ ! -f /usr/include/infiniband/verbs.h ]; then
  echo ">>> Installing missing libibverbs-dev / rdma-core headers ..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update && apt-get install -y --no-install-recommends libibverbs-dev rdma-core ibverbs-providers && rm -rf /var/lib/apt/lists/*
fi

# 2. Build libvcomm_pool.so, VComm-NCCL (libnccl.so.2.32.7), Python hooks, and benchmarks
CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" CXX="${CXX}" JOBS="${JOBS}" \
  bash "${ROOT_DIR}/scripts/build_vcomm.sh"

# 3. Stage clean self-contained runtime into ${PREFIX_DIR}
mkdir -p "${PREFIX_DIR}/lib" "${PREFIX_DIR}/include" "${PREFIX_DIR}/bin" "${PREFIX_DIR}/python"

cp -f "${ROOT_DIR}/vcomm_pool/build/libvcomm_pool.so" "${PREFIX_DIR}/lib/"
cp -f "${ROOT_DIR}/vcomm_nccl/build/lib/libnccl.so.2.32.7" "${PREFIX_DIR}/lib/"
ln -sf libnccl.so.2.32.7 "${PREFIX_DIR}/lib/libnccl.so.2"
ln -sf libnccl.so.2 "${PREFIX_DIR}/lib/libnccl.so"

cp -f "${ROOT_DIR}/python/vcomm/lib/libvcomm_pg_hook.so" "${PREFIX_DIR}/lib/"
cp -f "${ROOT_DIR}/python/vcomm/lib/libvcomm_symm_ep.so" "${PREFIX_DIR}/lib/"

cp -f "${ROOT_DIR}/vcomm_pool/include/vcomm_pool.h" "${PREFIX_DIR}/include/"
cp -f "${ROOT_DIR}/vcomm_nccl/build/include/nccl.h" "${PREFIX_DIR}/include/"

cp -rf "${ROOT_DIR}/python/vcomm" "${PREFIX_DIR}/python/"
mkdir -p "${PREFIX_DIR}/python/vcomm/lib"
cp -f "${PREFIX_DIR}/lib/libvcomm_pool.so" "${PREFIX_DIR}/python/vcomm/lib/"
cp -f "${PREFIX_DIR}/lib/libvcomm_pg_hook.so" "${PREFIX_DIR}/python/vcomm/lib/"
cp -f "${PREFIX_DIR}/lib/libvcomm_symm_ep.so" "${PREFIX_DIR}/python/vcomm/lib/"
cp -rf "${ROOT_DIR}/vcomm_nccl/build/include/nccl_device"* "${PREFIX_DIR}/include/" 2>/dev/null || true

for b in vcomm_invariant_rkey_bench vcomm_symm_ep_bench vcomm_nccl_e2e_bench \
         vcomm_colocated_rl_e2e vcomm_hetero_ortho_bench vcomm_p2p_ipc_bench \
         "${ROOT_DIR}/vcomm_pool/build/test_unified_pool_e2e"; do
  if [ -f "${b}" ]; then
    cp -f "${b}" "${PREFIX_DIR}/bin/"
  elif [ -f "${ROOT_DIR}/benchmarks/${b}" ]; then
    cp -f "${ROOT_DIR}/benchmarks/${b}" "${PREFIX_DIR}/bin/"
  fi
done

# 4. Register `vcomm` package in all Python environments (default python3 + /opt/sglang if separate)
for py in python3 /opt/sglang/bin/python3; do
  if command -v "${py}" >/dev/null 2>&1; then
    SITE_DIR="$("${py}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])' 2>/dev/null || true)"
    if [ -n "${SITE_DIR}" ] && [ -d "${SITE_DIR}" ]; then
      echo "${PREFIX_DIR}/python" > "${SITE_DIR}/vcomm.pth"
      echo "  [OK] Registered vcomm.pth in ${SITE_DIR}"
    fi
  fi
done

# 5. Replace stock PyTorch / SGLang bundled nvidia/nccl/lib/libnccl.so.2 so DT_RPATH & Ray workers
#    always load VCommFast libnccl.so.2.32.7 + libvcomm_pool.so automatically!
if [ "${REPLACE_SYSTEM_NCCL}" = "1" ]; then
  NCCL_DIRS=()
  while IFS= read -r d; do
    [ -n "${d}" ] && [ -d "${d}" ] && NCCL_DIRS+=("${d}")
  done < <(
    {
      for py in python3 /opt/sglang/bin/python3; do
        if command -v "${py}" >/dev/null 2>&1; then
          "${py}" -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true
        fi
      done
      find /opt /usr/local /usr/lib /root -path "*/nvidia/nccl/lib/libnccl.so.2" -exec dirname {} \; 2>/dev/null || true
      for sysd in /usr/lib/x86_64-linux-gnu /usr/local/lib; do
        [ -e "${sysd}/libnccl.so.2" ] && echo "${sysd}" || true
      done
    } | sort -u
  )

  for nd in "${NCCL_DIRS[@]}"; do
    if [ "${nd}" = "${PREFIX_DIR}/lib" ]; then
      continue
    fi
    if [ -f "${nd}/libnccl.so.2" ] && [ ! -L "${nd}/libnccl.so.2" ] && [ ! -f "${nd}/libnccl.so.2.orig_stock" ]; then
      mv "${nd}/libnccl.so.2" "${nd}/libnccl.so.2.orig_stock"
    fi
    cp -f "${PREFIX_DIR}/lib/libvcomm_pool.so" "${nd}/libvcomm_pool.so"
    ln -sf "${PREFIX_DIR}/lib/libnccl.so.2.32.7" "${nd}/libnccl.so.2"
    ln -sf libnccl.so.2 "${nd}/libnccl.so"
    echo "  [OK] Redirected ${nd}/libnccl.so.2 -> ${PREFIX_DIR}/lib/libnccl.so.2.32.7 (+ libvcomm_pool.so)"
  done
  ldconfig 2>/dev/null || true
fi

# 6. Optional cleanup of ~1.5 GB intermediate .o files (used during `docker build` to keep image layer < 150 MB)
if [ "${CLEAN_BUILD_OBJS}" = "1" ]; then
  rm -rf "${ROOT_DIR}/vcomm_nccl/build/obj"
fi

echo "=== [VComm-Slime Installer] Installation Complete ==="
ls -lh "${PREFIX_DIR}/lib/"
