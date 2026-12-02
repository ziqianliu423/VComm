#!/usr/bin/env bash
# ==============================================================================
# 可选外部对比基线单机编译脚本（由主节点协调器自动在 4 台机器并行触发，零 SSH）
# 构建产物写入 ${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}:
#   1. upstream_nccl/libnccl.so.2.32.7 (官方未修改 NVIDIA NCCL v2.32.7，支持原生 ncclCommSuspend)
#   2. amem/{libnccl.so.2.27.5, libamem_nccl.so.1, libamem_torch_compat.so}
#      (蚂蚁开源 inclusionAI/asystem-amem + PyTorch 2.8~2.11 符号兼容垫片)
#   3. stock_nccl/libnccl.so.2 (镜像内备份的原始 PyTorch NCCL，无卸载能力，供 No-Offload 对比)
#
# 可选参数：
#   --amem-only      仅编译 Ant AMem (+ PyTorch 兼容垫片)，跳过 Upstream NCCL 2.32.7
#   --upstream-only  仅编译 Upstream NCCL 2.32.7
# ==============================================================================

set -euo pipefail

BUILD_AMEM=1
BUILD_UPSTREAM=1
for arg in "$@"; do
  case "${arg}" in
    --amem-only)     BUILD_AMEM=1; BUILD_UPSTREAM=0 ;;
    --upstream-only) BUILD_AMEM=0; BUILD_UPSTREAM=1 ;;
  esac
done

BUNDLE_DIR="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
    if [ -x "${cand}/bin/nvcc" ]; then
      CUDA_HOME="${cand}"
      break
    fi
  done
fi
GPU_ARCH="${GPU_ARCH:-sm_90}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"
JOBS=$(( JOBS > 48 ? 48 : JOBS ))
COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}"

if curl -fsSL --connect-timeout 2 --max-time 4 \
     "https://mirrors.tencent.com/github.com/ziqianliu423/VComm.git/info/refs?service=git-upload-pack" >/dev/null 2>&1; then
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/" || true
else
  git config --global --unset-all url."https://mirrors.tencent.com/github.com/".insteadOf 2>/dev/null || true
fi

if [ -d "${CUDA_HOME}/lib64/stubs" ]; then
  export LIBRARY_PATH="${CUDA_HOME}/lib64/stubs:${CUDA_HOME}/lib64${LIBRARY_PATH:+:${LIBRARY_PATH}}"
fi

mkdir -p "${BUNDLE_DIR}/stock_nccl" "${BUNDLE_DIR}/upstream_nccl" "${BUNDLE_DIR}/amem"

# 1. Collect backed-up stock NCCL from container if available
ORIG_NCCL="$(find /opt /usr -name 'libnccl.so.2.orig_stock' 2>/dev/null | head -n 1 || true)"
if [ -n "${ORIG_NCCL}" ] && [ ! -f "${BUNDLE_DIR}/stock_nccl/libnccl.so.2" ]; then
  cp -f "${ORIG_NCCL}" "${BUNDLE_DIR}/stock_nccl/libnccl.so.2"
  ln -sf libnccl.so.2 "${BUNDLE_DIR}/stock_nccl/libnccl.so"
  echo "[Baseline] Staged stock PyTorch NCCL -> ${BUNDLE_DIR}/stock_nccl/libnccl.so.2"
fi

# 2. Build clean Upstream NVIDIA NCCL v2.32.7 (B3)
if [ "${BUILD_UPSTREAM}" = "1" ] && [ ! -f "${BUNDLE_DIR}/upstream_nccl/libnccl.so.2.32.7" ]; then
  echo "[Baseline] Building clean Upstream NVIDIA NCCL v2.32.7 (${GPU_ARCH}) ..."
  TMP_UP="/tmp/build_upstream_nccl_232"
  rm -rf "${TMP_UP}"
  SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
  if [ -d "${REPO_ROOT}/vcomm_nccl" ] && [ -f "${REPO_ROOT}/patches/vcomm_nccl_v2.32.7.patch" ]; then
    cp -a "${REPO_ROOT}/vcomm_nccl" "${TMP_UP}"
    rm -rf "${TMP_UP}/.git" "${TMP_UP}/build"
    if ! (cd "${TMP_UP}" && git apply -R "${REPO_ROOT}/patches/vcomm_nccl_v2.32.7.patch"); then
      echo "[Baseline] Reverse patch failed (vcomm_nccl diverged) -> cloning clean NVIDIA/nccl v2.32.7-1 ..."
      rm -rf "${TMP_UP}"
      git clone --depth 1 --branch v2.32.7-1 https://github.com/NVIDIA/nccl.git "${TMP_UP}" || \
        git clone --depth 1 https://github.com/NVIDIA/nccl.git "${TMP_UP}"
    fi
  else
    git clone --depth 1 --branch v2.32.7-1 https://github.com/NVIDIA/nccl.git "${TMP_UP}" || \
      git clone --depth 1 https://github.com/NVIDIA/nccl.git "${TMP_UP}"
  fi
  make -C "${TMP_UP}" -j "${JOBS}" src.build CUDA_HOME="${CUDA_HOME}" NVCC_GENCODE="${NVCC_GENCODE}"
  cp -af "${TMP_UP}/build/lib/libnccl.so"* "${BUNDLE_DIR}/upstream_nccl/"
  rm -rf "${TMP_UP}"
fi

# 3. Build Ant ASystem AMem (B4: NCCL v2.27.5-1 + libamem_nccl.so.1)
if [ "${BUILD_AMEM}" = "1" ] && { [ ! -f "${BUNDLE_DIR}/amem/libamem_nccl.so.1" ] || [ ! -f "${BUNDLE_DIR}/amem/libnccl.so.2" ]; }; then
  echo "[Baseline] Building Ant ASystem AMem (NCCL v2.27.5-1 + libamem_nccl.so.1, ${GPU_ARCH}) ..."
  TMP_AMEM="/tmp/build_ant_amem"
  rm -rf "${TMP_AMEM}"
  mkdir -p "${TMP_AMEM}"
  if git clone --depth 1 https://github.com/inclusionAI/asystem-amem.git "${TMP_AMEM}/asystem-amem" && \
     git clone --depth 1 --branch v2.27.5-1 https://github.com/NVIDIA/nccl.git "${TMP_AMEM}/nccl"; then
    PATCH_FILE="$(find "${TMP_AMEM}/asystem-amem" -name '*2.27*.patch' | head -n 1 || true)"
    [ -n "${PATCH_FILE}" ] || PATCH_FILE="$(find "${TMP_AMEM}/asystem-amem" -name '*.patch' | head -n 1 || true)"
    if [ -n "${PATCH_FILE}" ]; then
      echo "[Baseline] Applying AMem patch: ${PATCH_FILE}"
      git -C "${TMP_AMEM}/nccl" apply "${PATCH_FILE}" || true
    fi
    LOCK_FILES="$(grep -rl '/var/run/gmm_lock' "${TMP_AMEM}" 2>/dev/null || true)"
    if [ -n "${LOCK_FILES}" ]; then
      sed -i 's|/var/run/gmm_lock|/tmp/gmm_lock|g' ${LOCK_FILES} || true
    fi
    if [ -f "${TMP_AMEM}/nccl/makefiles/common.mk" ]; then
      sed -i 's/-std=c++11/-std=c++17/g; s/-std=c++14/-std=c++17/g' "${TMP_AMEM}/nccl/makefiles/common.mk" || true
    fi
    make -C "${TMP_AMEM}/nccl" -j "${JOBS}" src.build CUDA_HOME="${CUDA_HOME}" NVCC_GENCODE="${NVCC_GENCODE}"
    cp -af "${TMP_AMEM}/nccl/build/lib/libnccl.so"* "${BUNDLE_DIR}/amem/"

    # Build AMem plugin library (supports CMakeLists.txt or Makefile)
    CMAKE_FILE="$(find "${TMP_AMEM}/asystem-amem" -maxdepth 3 -name 'CMakeLists.txt' | head -n 1 || true)"
    MAKE_FILE="$(find "${TMP_AMEM}/asystem-amem" -maxdepth 3 -name 'Makefile' | head -n 1 || true)"
    if [ -n "${CMAKE_FILE}" ] && command -v cmake >/dev/null 2>&1; then
      AMEM_DIR="$(dirname "${CMAKE_FILE}")"
      cmake -S "${AMEM_DIR}" -B "${AMEM_DIR}/build" \
        -DCUDA_TOOLKIT_ROOT_DIR="${CUDA_HOME}" \
        -DCUDAToolkit_ROOT="${CUDA_HOME}" \
        -DNCCL_ROOT="${TMP_AMEM}/nccl/build" \
        -DNCCL_INCLUDE_DIR="${TMP_AMEM}/nccl/build/include" \
        -DNCCL_LIBRARIES="${TMP_AMEM}/nccl/build/lib/libnccl.so" && \
      cmake --build "${AMEM_DIR}/build" -j "${JOBS}" || true
    fi
    if ! find "${TMP_AMEM}/asystem-amem" -name 'libamem*.so*' | grep -q . && [ -n "${MAKE_FILE}" ]; then
      AMEM_DIR="$(dirname "${MAKE_FILE}")"
      make -C "${AMEM_DIR}" -j "${JOBS}" CUDA_HOME="${CUDA_HOME}" NCCL_HOME="${TMP_AMEM}/nccl/build" || true
    fi
    find "${TMP_AMEM}/asystem-amem" -name 'libamem*.so*' -exec cp -af {} "${BUNDLE_DIR}/amem/" \;
    if [ -f "${BUNDLE_DIR}/amem/libamem_nccl.so" ] && [ ! -f "${BUNDLE_DIR}/amem/libamem_nccl.so.1" ]; then
      ln -sf libamem_nccl.so "${BUNDLE_DIR}/amem/libamem_nccl.so.1"
    fi
    if [ -f "${BUNDLE_DIR}/amem/libamem_nccl.so.1" ] && [ ! -f "${BUNDLE_DIR}/amem/libamem_nccl.so" ]; then
      ln -sf libamem_nccl.so.1 "${BUNDLE_DIR}/amem/libamem_nccl.so"
    fi
    if [ ! -e "${BUNDLE_DIR}/amem/libnccl.so.2" ]; then
      NCCL_SO_REAL="$(ls "${BUNDLE_DIR}/amem/libnccl.so.2."* 2>/dev/null | head -n 1 || true)"
      if [ -n "${NCCL_SO_REAL}" ]; then
        ln -sf "$(basename "${NCCL_SO_REAL}")" "${BUNDLE_DIR}/amem/libnccl.so.2"
        ln -sf libnccl.so.2 "${BUNDLE_DIR}/amem/libnccl.so"
      fi
    fi
  else
    echo "[WARN] Network unavailable to clone Ant AMem; skipping optional AMem build."
  fi
  rm -rf "${TMP_AMEM}"
fi

# 4. Generate PyTorch 2.8~2.11 <-> NCCL 2.27.5 symbol compatibility shim (`libamem_torch_compat.so`)
#    PyTorch 2.10/2.11 (`libtorch_cuda.so`) references newer NCCL 2.28+ symbols (e.g., ncclCommWindowRegister,
#    ncclCommShrink) that do not exist in AMem's NCCL 2.27.5. Exporting safe stubs under version tag NCCL_2.2
#    allows `import torch` and `torch.distributed` collectives to run cleanly against AMem's NCCL 2.27.5.
if [ "${BUILD_AMEM}" = "1" ] && [ -f "${BUNDLE_DIR}/amem/libnccl.so.2" ]; then
  VCOMM_AUTOLOAD=0 python3 - "${BUNDLE_DIR}/amem" <<'PY' || true
import os
import re
import subprocess
import sys
from pathlib import Path

amem_dir = Path(sys.argv[1])
nccl_so = amem_dir / "libnccl.so.2"
compat_so = amem_dir / "libamem_torch_compat.so"

def nm_syms(path: str, defined: bool) -> set[str]:
    flag = "--defined-only" if defined else "-u"
    out = subprocess.check_output(["nm", "-D", flag, path], text=True, stderr=subprocess.DEVNULL)
    syms: set[str] = set()
    for ln in out.splitlines():
        toks = ln.strip().split()
        if not toks:
            continue
        raw = toks[-1].split("@")[0]
        if raw.startswith(("nccl", "pnccl")):
            syms.add(raw)
    return syms

defined_nccl = nm_syms(str(nccl_so), defined=True)
if os.path.isfile(amem_dir / "libamem_nccl.so.1"):
    defined_nccl |= nm_syms(str(amem_dir / "libamem_nccl.so.1"), defined=True)

needed: set[str] = set()
try:
    import torch
    t_lib_dir = Path(torch.__file__).resolve().parent / "lib"
    for cand in t_lib_dir.glob("libtorch*.so*"):
        if cand.is_file():
            needed |= nm_syms(str(cand), defined=False)
except Exception:
    pass

missing = sorted(s for s in needed if s not in defined_nccl and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", s))
c_src = amem_dir / "_amem_torch_compat.c"
v_scr = amem_dir / "_amem_torch_compat.lds"

lines = ["/* Auto-generated NCCL 2.28+ symbol stubs for AMem NCCL 2.27.5 on PyTorch 2.10/2.11 */"]
if not missing:
    lines.append("int __vcomm_amem_compat_noop(void) { return 0; }")
else:
    for sym in missing:
        lines.append(f"int {sym}(void) {{ return 3; /* ncclInternalError */ }}")

c_src.write_text("\n".join(lines) + "\n")
v_scr.write_text("NCCL_2.2 {\n  global:\n    *;\n};\n")
subprocess.check_call([
    "gcc", "-O2", "-fPIC", "-shared",
    str(c_src),
    f"-Wl,--version-script,{v_scr}",
    "-o", str(compat_so),
])
c_src.unlink(missing_ok=True)
v_scr.unlink(missing_ok=True)
print(f"[Baseline] Built {compat_so} (stubbed {len(missing)} NCCL>2.27.5 symbols: {missing})")
PY
fi

ls -lh "${BUNDLE_DIR}/upstream_nccl/" "${BUNDLE_DIR}/amem/" 2>/dev/null || true
