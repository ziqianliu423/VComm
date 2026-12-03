#!/usr/bin/env bash
# ==============================================================================
# Hardened Python + C++/CUDA Runtime Dependency Installer & Verifier
# for THUDM/slime + DeepEP (V1 & V2) + torch_memory_saver + Ray + VComm on H20
#
# Knobs:
#   VCOMM_DEPS_PYTHON=python3        interpreter used by Ray workers
#   DEEPEP_DIR=/path/to/DeepEP       existing DeepEP source checkout (auto-found)
#   DEEPEP_GIT_REF=<tag|branch|sha>  force a specific DeepEP ref
#   DEEPEP_DUAL_REF=a56d6156febc...  dual V1+V2 (`Buffer`+`ElasticBuffer`) commit for CUDA 12
#   DEEPEP_COMPAT_REF=v1.2.1         pure V1 (`Buffer`) fallback ref
#   VCOMM_SKIP_DEEPEP_INSTALL=1      only verify, never clone/build DeepEP
#   VCOMM_DEPS_LOG=/path/to/log      build log (default: $OUT_DIR/logs)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PARENT_DIR="$(dirname "${REPO_ROOT}")"
PY_BIN="${VCOMM_DEPS_PYTHON:-$(command -v python3)}"
EP_ROOT="${EP_NCCL_ROOT_DIR:-${VCOMM_HOME:-${PREFIX_DIR:-/opt/vcomm}}}"
DEEPEP_DUAL_REF="${DEEPEP_DUAL_REF:-a56d6156febcd9976e55adc85b5155bfac9f28f8}"
DEEPEP_COMPAT_REF="${DEEPEP_COMPAT_REF:-v1.2.1}"

export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1
export GIT_TERMINAL_PROMPT=0

OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
LOG_DIR="${VCOMM_DEPS_LOG_DIR:-${OUT_DIR}/logs}"
mkdir -p "${LOG_DIR}"
BUILD_LOG="${VCOMM_DEPS_LOG:-${LOG_DIR}/ensure_runtime_deps_deepep.log}"
TMS_BUILD_LOG="${LOG_DIR}/ensure_runtime_deps_tms.log"

SUDO=""
if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  SUDO="sudo"
fi

fail() {
  echo "[DEPS-FAIL] $*" >&2
  exit 1
}

# ------------------------------------------------------------------------------
# 0. Accurate Mirror Probing (Public PyPI Mirror != Tencent Intranet GitHub!)
# ------------------------------------------------------------------------------
PIP_INDEX=()
if curl -fsSL --connect-timeout 2 --max-time 4 https://mirrors.tencent.com/pypi/simple/wandb/ >/dev/null 2>&1; then
  PIP_INDEX=(-i https://mirrors.tencent.com/pypi/simple)
elif ! curl -fsSI --connect-timeout 2 --max-time 4 https://pypi.org/simple/ >/dev/null 2>&1 && \
     curl -fsSI --connect-timeout 2 --max-time 4 https://pypi.tuna.tsinghua.edu.cn/simple/ >/dev/null 2>&1; then
  PIP_INDEX=(-i https://pypi.tuna.tsinghua.edu.cn/simple)
fi

USE_TX_GH=0
if curl -fsSL --connect-timeout 2 --max-time 4 \
     "https://mirrors.tencent.com/github.com/ziqianliu423/VComm.git/info/refs?service=git-upload-pack" >/dev/null 2>&1; then
  USE_TX_GH=1
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/" 2>/dev/null || true
else
  git config --global --unset-all url."https://mirrors.tencent.com/github.com/".insteadOf 2>/dev/null || true
fi

robust_git_clone() {
  local slug="$1"
  local dest="$2"
  shift 2 || true
  local urls=()
  if [ "${USE_TX_GH}" = "1" ]; then
    urls+=("https://mirrors.tencent.com/github.com/${slug}.git")
  fi
  urls+=(
    "https://github.com/${slug}.git"
    "https://ghfast.top/https://github.com/${slug}.git"
    "https://gh-proxy.com/https://github.com/${slug}.git"
    "https://mirror.ghproxy.com/https://github.com/${slug}.git"
  )
  local u
  mkdir -p "$(dirname "${dest}")"
  for u in "${urls[@]}"; do
    rm -rf "${dest}"
    echo "  [git] Cloning ${slug} via ${u} ..."
    if git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=15 clone "$@" "${u}" "${dest}"; then
      return 0
    fi
  done
  return 1
}

# ------------------------------------------------------------------------------
# 1. Verify Python, Bootstrap `pip`, and Lock Container `torch` Version
# ------------------------------------------------------------------------------
if [ ! -x "${PY_BIN}" ]; then
  fail "Python interpreter not executable: ${PY_BIN}"
fi

if ! "${PY_BIN}" -m pip --version >/dev/null 2>&1; then
  echo ">>> [DEPS] Bootstrapping pip for ${PY_BIN} ..."
  "${PY_BIN}" -m ensurepip --upgrade >/dev/null 2>&1 || {
    if command -v apt-get >/dev/null 2>&1; then
      export DEBIAN_FRONTEND=noninteractive
      ${SUDO} apt-get update -o Acquire::AllowInsecureRepositories=true || true
      ${SUDO} apt-get install -y --no-install-recommends python3-pip || true
    fi
  }
fi
"${PY_BIN}" -m pip --version >/dev/null 2>&1 || fail "pip is unavailable for ${PY_BIN}"

TORCH_INFO="$("${PY_BIN}" -c '
import importlib.metadata as m, torch
ver = m.version("torch")
cu = (torch.version.cuda or "12.0").split(".")[0]
print(f"{ver}|{cu}")
' 2>/dev/null || true)"

if [ -z "${TORCH_INFO}" ]; then
  fail "PyTorch (import torch) is not installed in ${PY_BIN}! Please run inside a CUDA PyTorch container/venv."
fi
TORCH_EXACT_VER="${TORCH_INFO%%|*}"
CUDA_MAJOR="${TORCH_INFO#*|}"

TORCH_PIN_FILE="/tmp/.vcomm_torch_pin_$$.txt"
printf 'torch==%s\n' "${TORCH_EXACT_VER}" > "${TORCH_PIN_FILE}"
# Also freeze the image's NumPy: NGC/vendor torch images (e.g. 2.7.0a0+nv25.4) ship
# NumPy 1.26.x and their compiled extensions break on NumPy 2. Letting pip "upgrade"
# NumPy as a side effect of datasets/pyarrow repairs is never safe here.
NUMPY_CUR_VER="$("${PY_BIN}" -c 'import numpy; print(numpy.__version__)' 2>/dev/null || true)"
if [ -n "${NUMPY_CUR_VER}" ] && [ "${VCOMM_ALLOW_NUMPY_UPGRADE:-0}" != "1" ]; then
  printf 'numpy==%s\n' "${NUMPY_CUR_VER}" >> "${TORCH_PIN_FILE}"
  # pyarrow >= 26 hard-requires NumPy 2 at import time (not in its pip metadata,
  # so the resolver cannot see it). Cap it whenever we are on NumPy 1.x.
  if [ "${NUMPY_CUR_VER%%.*}" -lt 2 ] 2>/dev/null; then
    printf 'pyarrow<26\n' >> "${TORCH_PIN_FILE}"
  fi
fi
trap 'rm -f "${TORCH_PIN_FILE}"' EXIT

pip_install_safe() {
  if [ "${#PIP_INDEX[@]}" -gt 0 ]; then
    if "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c "${TORCH_PIN_FILE}" "${PIP_INDEX[@]}" "$@"; then
      return 0
    fi
  fi
  if "${PY_BIN}" -m pip install -q --upgrade-strategy only-if-needed -c "${TORCH_PIN_FILE}" "$@"; then
    return 0
  fi
  if [ "${#PIP_INDEX[@]}" -gt 0 ]; then
    if "${PY_BIN}" -m pip install -q --no-deps -c "${TORCH_PIN_FILE}" "${PIP_INDEX[@]}" "$@"; then
      return 0
    fi
  fi
  "${PY_BIN}" -m pip install -q --no-deps -c "${TORCH_PIN_FILE}" "$@"
}

ensure_pyarrow_numpy_compat() {
  # Self-heal "pyarrow requires NumPy 2.0 or newer, found 1.26.4" (and the same
  # error surfacing through `import datasets`) without touching NumPy/torch.
  if "${PY_BIN}" -c 'import pyarrow, datasets' >/dev/null 2>&1; then
    return 0
  fi
  local np_major cap
  np_major="$("${PY_BIN}" -c 'import numpy; print(numpy.__version__.split(".")[0])' 2>/dev/null || echo 2)"
  if [ "${np_major}" -ge 2 ] 2>/dev/null; then
    return 0
  fi
  for cap in "<26" "<22" "<20" "<18"; do
    echo ">>> [DEPS] NumPy ${NUMPY_CUR_VER:-1.x} is pinned by the torch image -> installing pyarrow${cap} (NumPy-1.x compatible) ..."
    "${PY_BIN}" -m pip install -q --no-deps ${PIP_INDEX[@]+"${PIP_INDEX[@]}"} "pyarrow${cap}" \
      || "${PY_BIN}" -m pip install -q --no-deps "pyarrow${cap}" \
      || continue
    if "${PY_BIN}" -c 'import pyarrow, datasets' >/dev/null 2>&1; then
      echo ">>> [DEPS] pyarrow $("${PY_BIN}" -c 'import pyarrow; print(pyarrow.__version__)') + datasets OK on NumPy ${NUMPY_CUR_VER:-1.x}"
      return 0
    fi
  done
  echo "  [WARN] could not find a pyarrow compatible with NumPy ${NUMPY_CUR_VER:-1.x}" >&2
}

detect_cuda_home() {
  local cand="${CUDA_HOME:-/usr/local/cuda}"
  if [ -x "${cand}/bin/nvcc" ]; then
    echo "${cand}"
    return 0
  fi
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12* /usr/local/cuda* /tmp/nccl_rdma_test/cuda128; do
    if [ -x "${cand}/bin/nvcc" ]; then
      echo "${cand}"
      return 0
    fi
  done
  if command -v nvcc >/dev/null 2>&1; then
    cd "$(dirname "$(command -v nvcc)")/.." && pwd
    return 0
  fi
  echo "/usr/local/cuda"
}

detect_gpu_arch_dot() {
  # Explicit VComm override wins; NEVER blindly inherit NGC container's multi-arch
  # `TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 9.0 10.0 12.0+PTX"` because DeepEP's Hopper
  # PTX kernels (`intranode.cu`/`internode.cu`/`internode_ll.cu`) fail under nvcc
  # when compiled for sm_75 / sm_86 / sm_120!
  if [ -n "${VCOMM_CUDA_ARCH_LIST:-}" ]; then
    echo "${VCOMM_CUDA_ARCH_LIST}"
    return 0
  fi
  local cc=""
  if command -v timeout >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
    cc="$(timeout 4 nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  fi
  if [[ "${cc}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "${cc}"
    return 0
  fi
  cc="$("${PY_BIN}" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None' 2>/dev/null || true)"
  if [[ "${cc}" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "${cc}"
    return 0
  fi
  if [[ "${GPU_ARCH:-}" =~ ^sm_([0-9]{2,3})a?$ ]]; then
    local sm_num="${BASH_REMATCH[1]}"
    echo "${sm_num%?}.${sm_num: -1}"
    return 0
  fi
  if [[ "${TORCH_CUDA_ARCH_LIST:-}" =~ ^[0-9]+\.[0-9]+a?$ ]]; then
    echo "${TORCH_CUDA_ARCH_LIST%a}"
    return 0
  fi
  echo "9.0"
}

ensure_cpp_ext_headers() {
  local has_py_h=0
  if "${PY_BIN}" -c 'import os, sys, sysconfig; inc=sysconfig.get_paths().get("include",""); sys.exit(0 if os.path.isfile(os.path.join(inc,"Python.h")) else 1)' 2>/dev/null; then
    has_py_h=1
  fi
  local py_mm
  py_mm="$("${PY_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
  local pkgs=()
  if [ "${has_py_h}" = "0" ]; then
    if command -v apt-get >/dev/null 2>&1; then
      pkgs+=("python3-dev" "python${py_mm}-dev")
    else
      pkgs+=("python3-devel")
    fi
  fi
  if [ ! -f /usr/include/elfutils/libdwfl.h ]; then
    if command -v apt-get >/dev/null 2>&1; then
      pkgs+=("libdw-dev" "libelf-dev" "zlib1g-dev")
    else
      pkgs+=("elfutils-devel" "elfutils-libelf-devel" "zlib-devel")
    fi
  fi
  if [ ! -f /usr/include/infiniband/verbs.h ] || [ ! -f /usr/include/infiniband/mlx5dv.h ]; then
    if command -v apt-get >/dev/null 2>&1; then
      pkgs+=("libibverbs-dev" "rdma-core" "ibverbs-providers")
    else
      pkgs+=("rdma-core-devel" "libibverbs-devel")
    fi
  fi
  command -v ninja >/dev/null 2>&1 || { command -v apt-get >/dev/null 2>&1 && pkgs+=("ninja-build"); } || true

  if [ "${#pkgs[@]}" -gt 0 ] && { [ "$(id -u)" = "0" ] || [ -n "${SUDO}" ]; }; then
    echo ">>> [DEPS] Installing C++ extension system headers (${pkgs[*]}) ..."
    if command -v apt-get >/dev/null 2>&1; then
      if [ "${#PIP_INDEX[@]}" -gt 0 ]; then
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
          [[ -f "$f" && -w "$f" ]] && sed -i 's|https\?://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https\?://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g' "$f" || true
        done
      fi
      export DEBIAN_FRONTEND=noninteractive
      ${SUDO} apt-get update -o Acquire::AllowInsecureRepositories=true -o Acquire::AllowDowngradeToInsecureRepositories=true || true
      ${SUDO} apt-get install -y --no-install-recommends "${pkgs[@]}" 2>/dev/null || {
        for p in "${pkgs[@]}"; do
          ${SUDO} apt-get install -y --no-install-recommends "${p}" 2>/dev/null || true
        done
      }
      ${SUDO} rm -rf /var/lib/apt/lists/* 2>/dev/null || true
    elif command -v dnf >/dev/null 2>&1; then
      ${SUDO} dnf install -y "${pkgs[@]}" || true
    elif command -v yum >/dev/null 2>&1; then
      ${SUDO} yum install -y "${pkgs[@]}" || true
    fi
    ${SUDO} ldconfig 2>/dev/null || true
  fi
}

# ------------------------------------------------------------------------------
# 2. Check & Install All THUDM/slime + Ray + WandB + VComm Python Packages
# ------------------------------------------------------------------------------
MISSING_SPECS=()
while IFS= read -r spec; do
  [ -n "${spec}" ] && MISSING_SPECS+=("${spec}")
done < <(
  "${PY_BIN}" - <<'PY'
import importlib.util

DEPS = [
    ("setuptools", "setuptools"),
    ("wheel", "wheel"),
    ("packaging", "packaging"),
    ("ninja", "ninja"),
    ("pybind11", "pybind11"),
    ("numpy", "numpy"),
    ("psutil", "psutil"),
    ("yaml", "pyyaml"),
    ("requests", "requests"),
    ("tqdm", "tqdm"),
    ("filelock", "filelock"),
    ("wandb", "wandb"),
    ("ray", "ray[default]"),
    ("aiohttp", "aiohttp"),
    ("httpx", "httpx[http2]"),
    ("h2", "httpx[http2]"),
    ("safetensors", "safetensors"),
    ("huggingface_hub", "huggingface_hub"),
    ("tokenizers", "tokenizers"),
    ("regex", "regex"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("datasets", "datasets"),
    ("omegaconf", "omegaconf"),
    ("pyarrow", "pyarrow"),
    ("PIL", "pillow"),
    ("sympy", "sympy"),
    ("pylatexenc", "pylatexenc"),
    ("pybase64", "pybase64"),
    ("blake3", "blake3"),
    ("xxhash", "xxhash"),
    ("zstandard", "zstandard"),
    ("typer", "typer"),
    ("pynvml", "nvidia-ml-py"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
    ("blobfile", "blobfile"),
    ("openai", "openai"),
    ("anthropic", "anthropic"),
    ("qwen_vl_utils", "qwen_vl_utils"),
]

seen = set()
for mod_name, pip_spec in DEPS:
    if importlib.util.find_spec(mod_name) is None and pip_spec not in seen:
        seen.add(pip_spec)
        print(pip_spec)
PY
)

if [ "${#MISSING_SPECS[@]}" -gt 0 ]; then
  echo ">>> [DEPS] Installing ${#MISSING_SPECS[@]} missing Python packages (torch pinned to ${TORCH_EXACT_VER}): ${MISSING_SPECS[*]}"
  if ! pip_install_safe "${MISSING_SPECS[@]}"; then
    echo ">>> [DEPS] Batch install encountered a conflict; installing packages individually ..."
    for spec in "${MISSING_SPECS[@]}"; do
      pip_install_safe "${spec}" || echo "  [WARN] Optional package install skipped: ${spec}"
    done
  fi
fi

# Auto-heal broken/mismatched sub-dependencies (e.g., transformers <-> tokenizers version checks)
REPAIR_SPECS=()
while IFS= read -r rspec; do
  [ -n "${rspec}" ] && REPAIR_SPECS+=("${rspec}")
done < <(
  "${PY_BIN}" - <<'PY'
import importlib

REQUIRED_MAP = [
    ("setuptools", ["setuptools"]),
    ("wheel", ["wheel"]),
    ("packaging", ["packaging"]),
    ("ninja", ["ninja"]),
    ("pybind11", ["pybind11"]),
    ("numpy", ["numpy"]),
    ("psutil", ["psutil"]),
    ("yaml", ["pyyaml"]),
    ("requests", ["requests"]),
    ("tqdm", ["tqdm"]),
    ("filelock", ["filelock"]),
    ("wandb", ["wandb"]),
    ("ray", ["ray[default]"]),
    ("aiohttp", ["aiohttp"]),
    ("httpx", ["httpx[http2]"]),
    ("h2", ["httpx[http2]"]),
    ("safetensors", ["safetensors"]),
    ("transformers", ["transformers", "tokenizers", "huggingface_hub"]),
    ("accelerate", ["accelerate"]),
    ("datasets", ["datasets"]),
    ("omegaconf", ["omegaconf"]),
    ("pyarrow", ["pyarrow"]),
    ("sympy", ["sympy"]),
    ("pylatexenc", ["pylatexenc"]),
    ("pybase64", ["pybase64"]),
]
seen = set()
for mod_name, specs in REQUIRED_MAP:
    try:
        importlib.import_module(mod_name)
    except Exception:
        for s in specs:
            if s not in seen:
                seen.add(s)
                print(s)
PY
)

if [ "${#REPAIR_SPECS[@]}" -gt 0 ]; then
  echo ">>> [DEPS] Auto-repairing broken/mismatched Python modules (torch pinned to ${TORCH_EXACT_VER}): ${REPAIR_SPECS[*]}"
  pip_install_safe --upgrade "${REPAIR_SPECS[@]}" || {
    for rspec in "${REPAIR_SPECS[@]}"; do
      pip_install_safe --upgrade "${rspec}" || true
    done
  }
fi
ensure_pyarrow_numpy_compat

"${PY_BIN}" - <<'PY' || fail "Core Python dependencies for THUDM/slime + VComm are still missing!"
import importlib

REQUIRED = [
    "setuptools", "wheel", "packaging", "ninja", "pybind11",
    "numpy", "psutil", "yaml", "requests", "tqdm", "filelock",
    "wandb", "ray", "aiohttp", "httpx", "h2",
    "safetensors", "transformers", "accelerate", "datasets",
    "omegaconf", "pyarrow", "sympy", "pylatexenc", "pybase64",
]
missing = []
for m in REQUIRED:
    try:
        importlib.import_module(m)
    except Exception as exc:
        missing.append(f"{m} ({exc})")
if missing:
    raise SystemExit("[DEPS-FAIL] Missing required modules: " + ", ".join(missing))
PY

PY_BIN_DIR="$(dirname "${PY_BIN}")"
if ! command -v ray >/dev/null 2>&1 && [ -x "${PY_BIN_DIR}/ray" ] && [ -d /usr/local/bin ] && [ -w /usr/local/bin ]; then
  ln -sf "${PY_BIN_DIR}/ray" /usr/local/bin/ray || true
fi

export WANDB_MODE="${WANDB_MODE:-disabled}"

# ------------------------------------------------------------------------------
# 3. `torch_memory_saver` Installation, `.so` Verification & CUDA 12/13 Guard
# ------------------------------------------------------------------------------
tms_verify_and_fix() {
  "${PY_BIN}" - "${CUDA_MAJOR}" <<'PY' >/dev/null 2>&1
import ctypes
import site
import sys
import sysconfig
from pathlib import Path

cuda_major = sys.argv[1]
import torch  # noqa: F401
import torch_memory_saver

cand_dirs = []
if getattr(torch_memory_saver, "__file__", None):
    p = Path(torch_memory_saver.__file__).resolve().parent
    cand_dirs.extend([p, p.parent])
purelib = sysconfig.get_paths().get("purelib", "")
platlib = sysconfig.get_paths().get("platlib", "")
for d in [purelib, platlib, *(site.getsitepackages() if hasattr(site, "getsitepackages") else [])]:
    if d and Path(d).is_dir() and Path(d) not in cand_dirs:
        cand_dirs.append(Path(d))

# Disable `_cu13.abi3.so` on CUDA 12 if `_cu12.abi3.so` exists alongside it,
# because upstream THUDM/slime checks `_cu13.abi3.so` first!
if cuda_major == "12":
    for d in cand_dirs:
        for cu13_so in d.glob("torch_memory_saver_hook_mode_preload_cu13*.so"):
            cu12_name = cu13_so.name.replace("_cu13", "_cu12")
            if (d / cu12_name).is_file():
                try:
                    cu13_so.rename(d / (cu13_so.name + ".disabled_on_cu12"))
                except OSError:
                    pass

so_path = None
try:
    from torch_memory_saver.utils import get_binary_path_from_package
    so_path = Path(get_binary_path_from_package("torch_memory_saver_hook_mode_preload"))
except Exception:
    try:
        from torch_memory_saver.hook_mode_preload import get_binary_path
        so_path = Path(get_binary_path())
    except Exception:
        for d in cand_dirs:
            matches = sorted(d.glob(f"torch_memory_saver*cu{cuda_major}*.so")) or sorted(
                p for p in d.glob("torch_memory_saver*preload*.so") if "disabled" not in p.name
            )
            if matches:
                so_path = matches[0]
                break

assert so_path is not None and so_path.is_file(), f"No torch_memory_saver preload .so found in {cand_dirs}"
ctypes.CDLL(str(so_path))
PY
}

if ! tms_verify_and_fix; then
  echo ">>> [DEPS] torch_memory_saver missing or preload .so invalid -> installing wheel ..."
  pip_install_safe --only-binary=:all: torch_memory_saver 2>/dev/null || \
    pip_install_safe torch_memory_saver 2>/dev/null || true

  if ! tms_verify_and_fix; then
    echo ">>> [DEPS] Building torch_memory_saver from source (TMS_CUDA_MAJOR=${CUDA_MAJOR}) -> ${TMS_BUILD_LOG}"
    ensure_cpp_ext_headers
    CUDA_HOME_CUR="$(detect_cuda_home)"
    DET_ARCH_DOT="$(detect_gpu_arch_dot)"
    TMS_SRC="/tmp/vcomm_tms_src_$$"
    if robust_git_clone "zhuzilin/torch_memory_saver" "${TMS_SRC}" --depth 1; then
      (
        cd "${TMS_SRC}"
        export CUDA_HOME="${CUDA_HOME_CUR}"
        export PIP_NO_BUILD_ISOLATION=1
        export TMS_CUDA_MAJOR="${CUDA_MAJOR}"
        export TORCH_CUDA_ARCH_LIST="${DET_ARCH_DOT}"
        export CPATH="${CUDA_HOME_CUR}/include:${CUDA_HOME_CUR}/include/cccl${CPATH:+:${CPATH}}"
        "${PY_BIN}" -m pip install --no-build-isolation --no-deps .
      ) > "${TMS_BUILD_LOG}" 2>&1 || {
        tail -n 30 "${TMS_BUILD_LOG}" >&2 || true
      }
      rm -rf "${TMS_SRC}"
    fi
  fi
fi
tms_verify_and_fix || fail "torch_memory_saver preload .so could not be installed/loaded for CUDA ${CUDA_MAJOR}"

# ------------------------------------------------------------------------------
# 4. `deep_ep` (Real DeepEP V1 Buffer / V2 ElasticBuffer, NOT PyPI stub!)
#    IMPORTANT: Always preload VComm libnccl 2.32.7 & `import torch` BEFORE
#    `import deep_ep` so `libc10.so` and `ncclTeamWorld` resolve cleanly!
# ------------------------------------------------------------------------------
REQUIRE_V2="${VCOMM_REQUIRE_DEEPEP_V2:-0}"

ensure_vcomm_nccl_dev_headers() {
  # Guarantee `${EP_ROOT}/include` contains `nccl.h`, `nccl_device.h`, and
  # `nccl_device/gin/gdaki/doca_gpunetio/doca_gpunetio_device.h` (+ `libnccl.so` symlinks)
  # in < 0.2s without triggering a full `vcomm_nccl` NVCC rebuild.
  if [ -f "${EP_ROOT}/lib/libnccl.so.2.32.7" ]; then
    [ -e "${EP_ROOT}/lib/libnccl.so.2" ] || ln -sf libnccl.so.2.32.7 "${EP_ROOT}/lib/libnccl.so.2" 2>/dev/null || true
    [ -e "${EP_ROOT}/lib/libnccl.so" ] || ln -sf libnccl.so.2 "${EP_ROOT}/lib/libnccl.so" 2>/dev/null || true
  fi
  if [ -f "${EP_ROOT}/include/nccl.h" ] && \
     [ -f "${EP_ROOT}/include/nccl_device.h" ] && \
     [ -f "${EP_ROOT}/include/nccl_device/core.h" ] && \
     [ -f "${EP_ROOT}/include/nccl_device/gin/gdaki/doca_gpunetio/doca_gpunetio_device.h" ]; then
    return 0
  fi
  mkdir -p "${EP_ROOT}/include" 2>/dev/null || true
  if [ -d "${REPO_ROOT}/vcomm_nccl/build/include/nccl_device" ] && [ -f "${REPO_ROOT}/vcomm_nccl/build/include/nccl_device.h" ]; then
    cp -af "${REPO_ROOT}/vcomm_nccl/build/include/"* "${EP_ROOT}/include/" 2>/dev/null || true
  fi
  if [ ! -f "${EP_ROOT}/include/nccl_device/gin/gdaki/doca_gpunetio/doca_gpunetio_device.h" ] && \
     [ -d "${REPO_ROOT}/vcomm_nccl/src/include/nccl_device" ]; then
    local nsrc="${REPO_ROOT}/vcomm_nccl/src"
    if [ ! -f "${EP_ROOT}/include/nccl.h" ] && [ -f "${nsrc}/nccl.h.in" ] && [ -f "${REPO_ROOT}/vcomm_nccl/makefiles/version.mk" ]; then
      local maj min pat ver
      maj="$(awk -F':=' '/^NCCL_MAJOR/ {gsub(/[[:space:]]/,"",$2); print $2}' "${REPO_ROOT}/vcomm_nccl/makefiles/version.mk")"
      min="$(awk -F':=' '/^NCCL_MINOR/ {gsub(/[[:space:]]/,"",$2); print $2}' "${REPO_ROOT}/vcomm_nccl/makefiles/version.mk")"
      pat="$(awk -F':=' '/^NCCL_PATCH/ {gsub(/[[:space:]]/,"",$2); print $2}' "${REPO_ROOT}/vcomm_nccl/makefiles/version.mk")"
      ver="$(printf '%d%02d%02d' "${maj:-2}" "${min:-32}" "${pat:-7}")"
      sed -e "s/\${nccl:Major}/${maj:-2}/g" \
          -e "s/\${nccl:Minor}/${min:-32}/g" \
          -e "s/\${nccl:Patch}/${pat:-7}/g" \
          -e "s/\${nccl:Suffix}//g" \
          -e "s/\${nccl:Version}/${ver}/g" \
          "${nsrc}/nccl.h.in" > "${EP_ROOT}/include/nccl.h"
    fi
    cp -f "${nsrc}/include/nccl_device.h" "${EP_ROOT}/include/" 2>/dev/null || true
    cp -af "${nsrc}/include/nccl_device" "${EP_ROOT}/include/" 2>/dev/null || true
    if [ -d "${nsrc}/transport/net_ib/gdaki/doca-gpunetio/include" ]; then
      mkdir -p "${EP_ROOT}/include/nccl_device/gin/gdaki/doca_gpunetio"
      cp -af "${nsrc}/transport/net_ib/gdaki/doca-gpunetio/include/"* "${EP_ROOT}/include/nccl_device/gin/gdaki/doca_gpunetio/" 2>/dev/null || true
    fi
    if [ -d "${nsrc}/transport/net_efa_gda/efa-dp-direct/include" ]; then
      mkdir -p "${EP_ROOT}/include/nccl_device/transport/net_efa_gda/efa-dp-direct/include"
      cp -af "${nsrc}/transport/net_efa_gda/efa-dp-direct/include/"* "${EP_ROOT}/include/nccl_device/transport/net_efa_gda/efa-dp-direct/include/" 2>/dev/null || true
    fi
  fi
  [ -f "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" ] && \
    cp -f "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" "${EP_ROOT}/include/" 2>/dev/null || true
}

ensure_vcomm_nccl_dev_headers

DEEPEP_VERIFY_PY='
import ctypes, os
from pathlib import Path
ep_root = Path(os.environ.get("EP_NCCL_ROOT_DIR", os.environ.get("VCOMM_HOME", "/opt/vcomm")))
req_v2 = os.environ.get("VCOMM_REQUIRE_DEEPEP_V2", "0") == "1"
for so in (ep_root / "lib" / "libvcomm_pool.so", ep_root / "lib" / "libnccl.so.2.32.7"):
    if so.is_file():
        try:
            ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
import torch, wandb, ray, torch_memory_saver, deep_ep
bufs = [n for n in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer") if hasattr(deep_ep, n)]
assert bufs, "deep_ep exposes no buffer class: " + str(deep_ep.__file__)
if req_v2:
    assert ("ElasticBuffer" in bufs or "EPBuffer" in bufs), (
        "VCOMM_REQUIRE_DEEPEP_V2=1, but deep_ep (" + str(deep_ep.__file__) + ") only exports " + str(bufs)
    )
print(
    "[DEPS-OK] torch=" + str(torch.__version__)
    + " | ray=" + str(ray.__version__)
    + " | wandb=" + str(wandb.__version__)
    + " | tms=ok | deep_ep=" + str(deep_ep.__file__)
    + " | buffers=" + ",".join(bufs)
)
'

deepep_ok() {
  VCOMM_REQUIRE_DEEPEP_V2="${REQUIRE_V2}" EP_NCCL_ROOT_DIR="${EP_ROOT}" "${PY_BIN}" -c "${DEEPEP_VERIFY_PY}" >/dev/null 2>&1
}

nvshmem_dir_ok() {
  local d="$1"
  [[ -d "${d}/include" ]] && { [[ -f "${d}/lib/libnvshmem_device.a" ]] || [[ -f "${d}/lib64/libnvshmem_device.a" ]]; }
}

detect_nvshmem_dir() {
  local p d
  p="$("${PY_BIN}" -c '
import importlib.metadata as m, importlib.util as u, pathlib
try:
    s = u.find_spec("nvidia.nvshmem")
    if s and s.submodule_search_locations:
        print(list(s.submodule_search_locations)[0])
        raise SystemExit(0)
except Exception:
    pass
for dist in m.distributions():
    nm = (dist.metadata["Name"] or "").lower()
    if "nvidia-nvshmem" in nm or "nvidia_nvshmem" in nm:
        for f in (dist.files or []):
            if "libnvshmem_device.a" in str(f) or "libnvshmem_host.so" in str(f):
                loc = pathlib.Path(str(f.locate())).resolve()
                print(loc.parent.parent)
                raise SystemExit(0)
' 2>/dev/null || true)"
  if [[ -n "${p}" ]] && nvshmem_dir_ok "${p}"; then echo "${p}"; return 0; fi
  for d in "${NVSHMEM_DIR:-}" "${EP_NVSHMEM_ROOT_DIR:-}" \
           /sgl-workspace/nvshmem/install /sgl-workspace/nvshmem \
           /root/workspace/nvshmem /workspace/nvshmem \
           /usr/local/nvshmem /opt/nvidia/nvshmem "${HOME}/vcomm_workspace/nvshmem_install"; do
    if [[ -n "${d}" ]] && nvshmem_dir_ok "${d}"; then echo "${d}"; return 0; fi
  done
  return 1
}

deepep_v2_jit_env_compatible() {
  # DeepEP V2.5/V2.6 (`deep_jit` on `main`) needs CUDA >= 13 (`cudaMemcpyBatchAsync` 8-arg)
  # and `torch/csrc/stable/accelerator.h`.
  local cuda_cur nvcc_major torch_inc
  cuda_cur="$(detect_cuda_home)"
  nvcc_major="$("${cuda_cur}/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\)\..*/\1/p' | head -n 1)"
  torch_inc="$("${PY_BIN}" -c 'from torch.utils.cpp_extension import include_paths; print(include_paths()[0])' 2>/dev/null || true)"
  [[ -n "${nvcc_major}" && "${nvcc_major}" -ge 13 ]] || return 1
  [[ -n "${torch_inc}" && -f "${torch_inc}/torch/csrc/stable/accelerator.h" ]] || return 1
  return 0
}

find_deepep_src() {
  local d
  for d in \
      "${DEEPEP_DIR:-}" \
      "${PARENT_DIR:-}/DeepEP" \
      /root/workspace/DeepEP /sgl-workspace/DeepEP /workspace/DeepEP "${HOME}/DeepEP" \
      "${HOME}/vcomm_workspace/src/DeepEP" "${HOME}/vcomm_m1_workspace/src/DeepEP" \
      /opt/DeepEP /data/DeepEP; do
    if [[ -n "${d}" && -f "${d}/setup.py" && ( -d "${d}/deep_ep" || -d "${d}/csrc" ) ]]; then
      echo "${d}"
      return 0
    fi
  done
  return 1
}

clone_deepep_ref() {
  local dest="$1"
  local ref="${2:-}"
  if [[ -n "${ref}" && "${ref}" != "main" && "${ref}" != "HEAD" ]]; then
    if [[ "${ref}" =~ ^[0-9a-f]{7,40}$ ]]; then
      robust_git_clone "deepseek-ai/DeepEP" "${dest}" --depth 250 || return 1
      if ! git -C "${dest}" checkout "${ref}" >/dev/null 2>&1; then
        if git -C "${dest}" fetch --depth 1 origin "${ref}" >/dev/null 2>&1; then
          git -C "${dest}" checkout FETCH_HEAD >/dev/null 2>&1 || return 1
        elif git -C "${dest}" fetch --unshallow origin >/dev/null 2>&1 && git -C "${dest}" checkout "${ref}" >/dev/null 2>&1; then
          :
        else
          robust_git_clone "deepseek-ai/DeepEP" "${dest}" || return 1
          git -C "${dest}" checkout "${ref}" >/dev/null 2>&1 || return 1
        fi
      fi
    else
      robust_git_clone "deepseek-ai/DeepEP" "${dest}" --depth 1 --branch "${ref}" --recursive || return 1
    fi
  else
    robust_git_clone "deepseek-ai/DeepEP" "${dest}" --depth 1 --recursive || return 1
  fi
  git -C "${dest}" submodule sync --recursive 2>/dev/null || true
  git -C "${dest}" submodule update --init --recursive 2>/dev/null || true
  return 0
}

purge_shadowing_deepep() {
  local keep_src="${1:-}"
  "${PY_BIN}" -m pip uninstall -y deep-ep deep_ep >/dev/null 2>&1 || true
  "${PY_BIN}" - "${keep_src}" <<'PY' >/dev/null 2>&1 || true
import shutil, site, sys, sysconfig
from pathlib import Path

keep = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and sys.argv[1] else None
dirs = []
for d in [sysconfig.get_paths().get("purelib", ""), sysconfig.get_paths().get("platlib", "")]:
    if d and Path(d).is_dir() and Path(d) not in dirs:
        dirs.append(Path(d))
if hasattr(site, "getsitepackages"):
    for d in site.getsitepackages():
        if d and Path(d).is_dir() and Path(d) not in dirs:
            dirs.append(Path(d))

for sd in dirs:
    for pat in ("deep_ep_cpp*.so", "*deep_ep*.pth", "__editable___deep_ep*"):
        for p in sd.glob(pat):
            try:
                p.unlink()
            except OSError:
                pass
    for sub in ("deep_ep",):
        dp = sd / sub
        if dp.is_symlink():
            dp.unlink(missing_ok=True)
        elif dp.is_dir() and (keep is None or dp.resolve() != (keep / "deep_ep").resolve()):
            shutil.rmtree(dp, ignore_errors=True)
    for dist_info in list(sd.glob("deep_ep-*.dist-info")) + list(sd.glob("deep_ep*.egg-info")):
        shutil.rmtree(dist_info, ignore_errors=True)
    ei = sd / "easy-install.pth"
    if ei.is_file():
        lines = ei.read_text(encoding="utf-8", errors="ignore").splitlines()
        cleaned = []
        for ln in lines:
            s = ln.strip()
            if "deepep" in s.lower() and (keep is None or str(keep) not in s):
                continue
            cleaned.append(ln)
        if len(cleaned) != len(lines):
            ei.write_text("\n".join(cleaned) + ("\n" if cleaned else ""), encoding="utf-8")
PY
}

build_deepep_tree() {
  local src_dir="$1"
  ensure_cpp_ext_headers
  ensure_vcomm_nccl_dev_headers

  # Populate `third-party/fmt` or `third-party/deep_jit` submodules (pinned to exact commit SHA!)
  if grep -q 'third-party/fmt' "${src_dir}/setup.py" 2>/dev/null && \
     [ ! -f "${src_dir}/third-party/fmt/include/fmt/core.h" ]; then
    echo ">>> [DEPS] Populating DeepEP third-party/fmt header dependency ..."
    git -C "${src_dir}" submodule update --init --recursive 2>/dev/null || true
    if [ ! -f "${src_dir}/third-party/fmt/include/fmt/core.h" ]; then
      local fmt_sha=""
      fmt_sha="$(git -C "${src_dir}" ls-tree HEAD third-party/fmt 2>/dev/null | awk '{print $3}' || true)"
      mkdir -p "${src_dir}/third-party"
      if [ -n "${fmt_sha}" ] && robust_git_clone "fmtlib/fmt" "${src_dir}/third-party/fmt"; then
        git -C "${src_dir}/third-party/fmt" checkout "${fmt_sha}" >/dev/null 2>&1 || true
      else
        robust_git_clone "fmtlib/fmt" "${src_dir}/third-party/fmt" --depth 1 --branch 10.2.1 || \
          robust_git_clone "fmtlib/fmt" "${src_dir}/third-party/fmt" --depth 1 || return 1
      fi
    fi
  fi
  if grep -q 'third-party/deep_jit' "${src_dir}/setup.py" 2>/dev/null && \
     [ ! -d "${src_dir}/third-party/deep_jit/include" ]; then
    echo ">>> [DEPS] Populating DeepEP third-party/deep_jit header dependency ..."
    git -C "${src_dir}" submodule update --init --recursive 2>/dev/null || true
    if [ ! -d "${src_dir}/third-party/deep_jit/include" ]; then
      local dj_sha=""
      dj_sha="$(git -C "${src_dir}" ls-tree HEAD third-party/deep_jit 2>/dev/null | awk '{print $3}' || true)"
      mkdir -p "${src_dir}/third-party"
      if [ -n "${dj_sha}" ]; then
        robust_git_clone "deepseek-ai/DeepJIT" "${src_dir}/third-party/deep_jit" || return 1
        git -C "${src_dir}/third-party/deep_jit" checkout "${dj_sha}" >/dev/null 2>&1 || true
      else
        robust_git_clone "deepseek-ai/DeepJIT" "${src_dir}/third-party/deep_jit" --depth 1 || return 1
      fi
    fi
  fi

  # Resolve NCCL root (prefer tree with nccl_device.h + nccl_device/core.h when V2 GIN is present)
  local ep_nccl_cur="${EP_ROOT}"
  if grep -rqE 'nccl_device\.h|EP_NCCL_ROOT_DIR|deep_jit' "${src_dir}/csrc" "${src_dir}/setup.py" "${src_dir}/deep_ep" 2>/dev/null; then
    has_nccl_dev() { [[ -f "$1/include/nccl_device.h" && -f "$1/include/nccl_device/core.h" && -e "$1/lib/libnccl.so" ]]; }
    if ! has_nccl_dev "${ep_nccl_cur}"; then
      for cand in "${REPO_ROOT}/vcomm_nccl/build" /opt/vcomm "${EP_ROOT}"; do
        if has_nccl_dev "${cand}"; then ep_nccl_cur="${cand}"; break; fi
      done
    fi
  fi

  # Ensure NVSHMEM whenever `nvshmem` is referenced in setup.py or csrc
  local nvshmem_root=""
  local needs_nvshmem=0
  if grep -rqE 'nvshmem|find_nvshmem|NVSHMEM_DIR' "${src_dir}/setup.py" "${src_dir}/csrc" 2>/dev/null; then
    needs_nvshmem=1
    if ! nvshmem_root="$(detect_nvshmem_dir)"; then
      local nvshmem_pkg="nvidia-nvshmem-cu12>=3.2.5"
      [ "${CUDA_MAJOR}" = "13" ] && nvshmem_pkg="nvidia-nvshmem-cu13"
      echo ">>> [DEPS] DeepEP requires NVSHMEM (headers + libnvshmem_device.a) -> installing ${nvshmem_pkg} ..."
      pip_install_safe "nvidia-nvshmem-cu12==3.3.9" 2>/dev/null \
        || pip_install_safe "${nvshmem_pkg}" \
        || true
      nvshmem_root="$(detect_nvshmem_dir)" || nvshmem_root=""
    fi
    if [[ -n "${nvshmem_root}" ]]; then
      for libd in "${nvshmem_root}/lib" "${nvshmem_root}/lib64"; do
        [[ -d "${libd}" ]] || continue
        if [[ ! -e "${libd}/libnvshmem_host.so" ]]; then
          local real_host
          real_host="$(ls "${libd}"/libnvshmem_host.so.* 2>/dev/null | sort -V | tail -n 1 || true)"
          [[ -n "${real_host}" ]] && ln -sf "$(basename "${real_host}")" "${libd}/libnvshmem_host.so" 2>/dev/null || true
        fi
      done
    else
      echo "[DEPS-WARN] NVSHMEM (include/ + lib/libnvshmem_device.a) not found for ${src_dir}" >&2
      return 1
    fi
  fi

  local cuda_home_cur det_arch_dot
  cuda_home_cur="$(detect_cuda_home)"
  det_arch_dot="$(detect_gpu_arch_dot)"
  if [ ! -e /usr/local/cuda ] && [ -d /usr/local ] && [ -w /usr/local ]; then
    ln -s "${cuda_home_cur}" /usr/local/cuda 2>/dev/null || true
  fi

  # Negotiate host CXX / CC / CUDAHOSTCXX (`torch.utils.cpp_extension` passes `-ccbin $CC`)
  local cxx_cur="${CXX:-g++}"
  if ! command -v "${cxx_cur}" >/dev/null 2>&1 && [ ! -x "${cxx_cur}" ]; then
    for cxx_cand in g++ g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
      if command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]; then
        cxx_cur="${cxx_cand}"
        break
      fi
    done
  fi
  local cxx_resolved cc_cur nvcc_prepend_cur probe_obj
  cxx_resolved="$(command -v "${cxx_cur}" 2>/dev/null || echo "${cxx_cur}")"
  cc_cur="${cxx_resolved/g++/gcc}"
  if ! command -v "${cc_cur}" >/dev/null 2>&1 && [ ! -x "${cc_cur}" ]; then
    cc_cur="$(command -v gcc 2>/dev/null || echo "${cxx_resolved}")"
  fi
  nvcc_prepend_cur="${NVCC_PREPEND_FLAGS:-}"
  probe_obj="/tmp/.vcomm_deepep_nvcc_$$.o"
  if ! "${cuda_home_cur}/bin/nvcc" -ccbin "${cc_cur}" ${nvcc_prepend_cur} -x cu -c /dev/null -o "${probe_obj}" >/dev/null 2>&1; then
    if "${cuda_home_cur}/bin/nvcc" -ccbin "${cxx_resolved}" ${nvcc_prepend_cur} -x cu -c /dev/null -o "${probe_obj}" >/dev/null 2>&1; then
      cc_cur="${cxx_resolved}"
      nvcc_prepend_cur="${nvcc_prepend_cur:+$nvcc_prepend_cur }-ccbin ${cxx_resolved}"
    elif "${cuda_home_cur}/bin/nvcc" -ccbin "${cc_cur}" ${nvcc_prepend_cur} -allow-unsupported-compiler -x cu -c /dev/null -o "${probe_obj}" >/dev/null 2>&1; then
      nvcc_prepend_cur="${nvcc_prepend_cur:+$nvcc_prepend_cur }-allow-unsupported-compiler"
    else
      for cxx_cand in g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++ "${cxx_resolved}"; do
        if (command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]) && \
           "${cuda_home_cur}/bin/nvcc" -ccbin "${cxx_cand}" -allow-unsupported-compiler -x cu -c /dev/null -o "${probe_obj}" >/dev/null 2>&1; then
          cxx_resolved="$(command -v "${cxx_cand}" 2>/dev/null || echo "${cxx_cand}")"
          cc_cur="${cxx_resolved}"
          nvcc_prepend_cur="${nvcc_prepend_cur:+$nvcc_prepend_cur }-allow-unsupported-compiler -ccbin ${cxx_resolved}"
          break
        fi
      done
    fi
  fi
  rm -f "${probe_obj}"

  purge_shadowing_deepep "${src_dir}"

  echo ">>> [DEPS] Compiling DeepEP from ${src_dir} (ARCH=${det_arch_dot}, CXX=${cxx_resolved}, NVSHMEM=${nvshmem_root:-none}, NCCL=${ep_nccl_cur}) -> log: ${BUILD_LOG}"
  (
    cd "${src_dir}"
    rm -rf build ./*.egg-info deep_ep_cpp*.so deep_ep/deep_ep_cpp*.so deep_ep/_C*.so 2>/dev/null || true
    export CUDA_HOME="${cuda_home_cur}"
    export PATH="${cuda_home_cur}/bin:${PATH}"
    export PIP_NO_BUILD_ISOLATION=1
    export CXX="${cxx_resolved}"
    export CC="${cc_cur}"
    export CUDAHOSTCXX="${cxx_resolved}"
    [ -n "${nvcc_prepend_cur}" ] && export NVCC_PREPEND_FLAGS="${nvcc_prepend_cur}"
    export TORCH_CUDA_ARCH_LIST="${det_arch_dot}"
    if [ "${det_arch_dot}" != "9.0" ]; then
      export DISABLE_AGGRESSIVE_PTX_INSTRS=1
    fi
    export EP_NCCL_ROOT_DIR="${ep_nccl_cur}"
    export NCCL_HOME="${ep_nccl_cur}"
    export NCCL_DIR="${ep_nccl_cur}"
    export EP_SUPPRESS_NCCL_CHECK=1
    export MAX_JOBS="${MAX_JOBS:-8}"
    export CPATH="${cuda_home_cur}/include:${cuda_home_cur}/include/cccl:${ep_nccl_cur}/include${CPATH:+:${CPATH}}"
    export LIBRARY_PATH="${ep_nccl_cur}/lib:${cuda_home_cur}/lib64:${cuda_home_cur}/lib64/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    export LDFLAGS="-L${ep_nccl_cur}/lib -Wl,-rpath,${ep_nccl_cur}/lib ${LDFLAGS:-}"
    export LD_LIBRARY_PATH="${ep_nccl_cur}/lib:${cuda_home_cur}/lib64:${LD_LIBRARY_PATH:-}"
    if [[ -n "${nvshmem_root}" ]]; then
      export NVSHMEM_DIR="${nvshmem_root}"
      export EP_NVSHMEM_ROOT_DIR="${nvshmem_root}"
      export LIBRARY_PATH="${nvshmem_root}/lib:${nvshmem_root}/lib64:${LIBRARY_PATH}"
      export LD_LIBRARY_PATH="${nvshmem_root}/lib:${nvshmem_root}/lib64:${LD_LIBRARY_PATH}"
    fi
    "${PY_BIN}" -m pip install --no-build-isolation --no-deps --no-cache-dir . \
      || "${PY_BIN}" -m pip install --no-build-isolation --no-deps -e .
  ) > "${BUILD_LOG}" 2>&1 || {
    echo "[DEPS-WARN] DeepEP build failed for ${src_dir}; compiler error summary:" >&2
    grep -E 'error[[:space:]]*:|error [A-Z]+[0-9]+|fatal([[:space:]]+error)?[[:space:]]*:|No such file or directory|undefined reference|nvcc fatal|ptxas .*error|Killed' \
      "${BUILD_LOG}" | grep -Ev 'Error compiling objects|subprocess-exited-with-error' | head -n 30 >&2 || tail -n 35 "${BUILD_LOG}" >&2 || true
    return 1
  }

  # Verify NVSHMEM was actually linked when building a V1-capable tree
  if [[ "${needs_nvshmem}" -eq 1 ]]; then
    local built_so
    built_so="$("${PY_BIN}" -c '
import ctypes, os
from pathlib import Path
ep_root = Path(os.environ.get("EP_NCCL_ROOT_DIR", "/opt/vcomm"))
for so in (ep_root / "lib" / "libvcomm_pool.so", ep_root / "lib" / "libnccl.so.2.32.7"):
    if so.is_file():
        try: ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
        except OSError: pass
import torch, deep_ep
d = Path(deep_ep.__file__).resolve().parent
cands = list(d.glob("_C*.so")) + list(d.glob("deep_ep_cpp*.so")) + list(d.parent.glob("deep_ep_cpp*.so"))
print(cands[0] if cands else "")
' 2>/dev/null || true)"
    if [[ -n "${built_so}" ]] && ! ldd "${built_so}" 2>/dev/null | grep -q nvshmem; then
      echo "[DEPS-WARN] ${built_so} was built WITHOUT NVSHMEM (internode disabled)!" >&2
      return 1
    fi
  fi
  return 0
}

src_has_deepep_v2() {
  local d="$1"
  grep -rqE 'ElasticBuffer|EPBuffer' "${d}/deep_ep" "${d}/csrc" 2>/dev/null
}

if ! deepep_ok; then
  if [[ "${VCOMM_SKIP_DEEPEP_INSTALL:-0}" = "1" ]]; then
    fail "deep_ep missing or lacks V2 ElasticBuffer/EPBuffer (VCOMM_SKIP_DEEPEP_INSTALL=1)."
  fi

  DEFAULT_DEEPEP_BASE="/root/workspace"
  if [ ! -w "/root" ] 2>/dev/null; then
    DEFAULT_DEEPEP_BASE="${OUT_DIR}/src"
  fi

  BUILT_DEEPEP=0

  # Case A: Explicit DEEPEP_GIT_REF requested by user
  if [[ -n "${DEEPEP_GIT_REF:-}" ]]; then
    DEEPEP_SRC="${DEEPEP_DIR:-${DEFAULT_DEEPEP_BASE}/DeepEP-${DEEPEP_GIT_REF//\//_}}"
    [[ -f "${DEEPEP_SRC}/setup.py" ]] || clone_deepep_ref "${DEEPEP_SRC}" "${DEEPEP_GIT_REF}" \
      || fail "Failed to clone DeepEP ref=${DEEPEP_GIT_REF}"
    build_deepep_tree "${DEEPEP_SRC}" || fail "DeepEP build failed for explicit DEEPEP_GIT_REF=${DEEPEP_GIT_REF}"
    BUILT_DEEPEP=1
  else
    # Case B: Existing local DeepEP checkout (skip if V1-only when REQUIRE_V2=1, or if V2.5/V2.6 deep_jit on CUDA 12)
    if DEEPEP_SRC="$(find_deepep_src)"; then
      if [[ "${REQUIRE_V2}" = "1" ]] && ! src_has_deepep_v2 "${DEEPEP_SRC}"; then
        echo ">>> [DEPS] Existing ${DEEPEP_SRC} is V1-only (no ElasticBuffer/EPBuffer); upgrading to dual V1+V2 DeepEP ..."
      elif grep -q "deep_jit" "${DEEPEP_SRC}/setup.py" 2>/dev/null && ! deepep_v2_jit_env_compatible; then
        echo ">>> [DEPS] Existing ${DEEPEP_SRC} uses DeepEP V2.5+ deep_jit (requires CUDA>=13 + torch stable ABI); switching to CUDA 12 compatible dual V1+V2 DeepEP ..."
      elif build_deepep_tree "${DEEPEP_SRC}" && deepep_ok; then
        BUILT_DEEPEP=1
      fi
    fi

    # Case C: Clone & build best compatible DeepEP tier automatically:
    #   Tier 1 (CUDA>=13 + stable ABI): `main` (`EPBuffer` V2.5+)
    #   Tier 2 (CUDA 12.x + VComm NCCL 2.32.7): `DEEPEP_DUAL_REF` (`Buffer` V1 + `ElasticBuffer` V2)
    #   Tier 3 (universal V1 fallback, ONLY when REQUIRE_V2 != 1): `DEEPEP_COMPAT_REF` (`v1.2.1` NVSHMEM `Buffer`)
    if [[ "${BUILT_DEEPEP}" -eq 0 ]] && deepep_v2_jit_env_compatible; then
      MAIN_SRC="${DEFAULT_DEEPEP_BASE}/DeepEP-main"
      echo ">>> [DEPS] Cloning & building DeepEP main (CUDA>=13 V2) -> ${MAIN_SRC}"
      if clone_deepep_ref "${MAIN_SRC}" "main" && build_deepep_tree "${MAIN_SRC}" && deepep_ok; then
        BUILT_DEEPEP=1
      fi
    fi

    if [[ "${BUILT_DEEPEP}" -eq 0 ]]; then
      DUAL_SRC="${DEFAULT_DEEPEP_BASE}/DeepEP-dual-${DEEPEP_DUAL_REF:0:7}"
      echo ">>> [DEPS] Cloning & building dual-backend DeepEP (${DEEPEP_DUAL_REF:0:7}: V1 Buffer + V2 ElasticBuffer) -> ${DUAL_SRC}"
      if [[ -f "${DUAL_SRC}/setup.py" ]] && ! src_has_deepep_v2 "${DUAL_SRC}"; then
        rm -rf "${DUAL_SRC}"
      fi
      if ( [[ -f "${DUAL_SRC}/setup.py" ]] || clone_deepep_ref "${DUAL_SRC}" "${DEEPEP_DUAL_REF}" ) && \
         build_deepep_tree "${DUAL_SRC}" && deepep_ok; then
        BUILT_DEEPEP=1
      fi
    fi

    if [[ "${BUILT_DEEPEP}" -eq 0 ]]; then
      if [[ "${REQUIRE_V2}" = "1" ]]; then
        fail "DeepEP V2 build (${DEEPEP_DUAL_REF:0:7}) failed! Refusing V1-only fallback because VCOMM_REQUIRE_DEEPEP_V2=1 (see ${BUILD_LOG})."
      fi
      COMPAT_SRC="${DEFAULT_DEEPEP_BASE}/DeepEP-${DEEPEP_COMPAT_REF}"
      echo ">>> [DEPS] Falling back to DeepEP ${DEEPEP_COMPAT_REF} (V1 NVSHMEM Buffer) -> ${COMPAT_SRC}"
      ( [[ -f "${COMPAT_SRC}/setup.py" ]] || clone_deepep_ref "${COMPAT_SRC}" "${DEEPEP_COMPAT_REF}" ) \
        && build_deepep_tree "${COMPAT_SRC}" \
        || fail "All DeepEP build tiers failed (see ${BUILD_LOG})."
    fi
  fi
fi

# ------------------------------------------------------------------------------
# 5. Re-verify `nvidia/nccl/lib/libnccl.so.2` Symlink & Hard Final Preflight
# ------------------------------------------------------------------------------
if [ "${REPLACE_SYSTEM_NCCL:-1}" = "1" ] && [ -f "${EP_ROOT}/lib/libnccl.so.2.32.7" ]; then
  NCCL_WHEEL_LIB="$("${PY_BIN}" -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
  if [ -n "${NCCL_WHEEL_LIB}" ] && [ -d "${NCCL_WHEEL_LIB}" ] && [ -w "${NCCL_WHEEL_LIB}" ] && [ "${NCCL_WHEEL_LIB}" != "${EP_ROOT}/lib" ]; then
    if [ -f "${NCCL_WHEEL_LIB}/libnccl.so.2" ] && [ ! -L "${NCCL_WHEEL_LIB}/libnccl.so.2" ] && [ ! -f "${NCCL_WHEEL_LIB}/libnccl.so.2.orig_stock" ]; then
      mv "${NCCL_WHEEL_LIB}/libnccl.so.2" "${NCCL_WHEEL_LIB}/libnccl.so.2.orig_stock"
    fi
    cp -f "${EP_ROOT}/lib/libvcomm_pool.so" "${NCCL_WHEEL_LIB}/libvcomm_pool.so" 2>/dev/null || true
    ln -sf "${EP_ROOT}/lib/libnccl.so.2.32.7" "${NCCL_WHEEL_LIB}/libnccl.so.2"
    ln -sf libnccl.so.2 "${NCCL_WHEEL_LIB}/libnccl.so"
  fi
fi

TORCH_AFTER_VER="$("${PY_BIN}" -c 'import importlib.metadata as m; print(m.version("torch"))')"
if [ "${TORCH_AFTER_VER}" != "${TORCH_EXACT_VER}" ]; then
  fail "Container torch version changed unexpectedly (${TORCH_EXACT_VER} -> ${TORCH_AFTER_VER})!"
fi

if ! VCOMM_REQUIRE_DEEPEP_V2="${REQUIRE_V2}" EP_NCCL_ROOT_DIR="${EP_ROOT}" "${PY_BIN}" -c "${DEEPEP_VERIFY_PY}"; then
  echo "[DEPS-FAIL] deep_ep / runtime deps still not usable on $(hostname) with ${PY_BIN}." >&2
  echo "            Check ${BUILD_LOG}" >&2
  exit 1
fi

echo ">>> [DEPS-OK] $(hostname): all Python + C++/CUDA dependencies (torch=${TORCH_EXACT_VER}, ray, wandb, tms, deep_ep, slime deps) verified!"
