#!/usr/bin/env bash
# ==============================================================================
# Ensure the Python dependencies required by THUDM/slime + DeepEP + VComm eval
# are ACTUALLY importable on THIS node (PEP 668-safe, idempotent, fail-fast).
#
# Why this exists:
#   - `slime/observability/logging_utils.py` does an unconditional `import wandb`,
#     so every Ray actor dies at creation time when wandb is absent. No setup
#     script used to install it.
#   - `eval_slime_deepep_rl_2node.py:1285` does `import deep_ep` inside actor
#     init, and asserts `deep_ep.Buffer/ElasticBuffer._vcomm_patched`. The old
#     setup scripts only *assumed* the container image shipped DeepEP and printed
#     "[INFO] deep_ep: not installed" while still claiming "100% ready!".
#
# Usage (called automatically by setup / master / worker entry points):
#   bash scripts/h20_32gpu/ensure_runtime_deps.sh
#
# Knobs:
#   VCOMM_DEPS_PYTHON=python3        interpreter used by Ray workers
#   DEEPEP_DIR=/path/to/DeepEP       existing DeepEP source checkout (auto-found)
#   DEEPEP_GIT_REF=<tag|branch>      force a specific DeepEP ref (cloned to ../DeepEP-<ref>)
#   DEEPEP_COMPAT_REF=v1.2.1         V1 fallback used when DeepEP main (V2) can't
#                                    build here (needs CUDA>=13 + torch stable ABI)
#   VCOMM_SKIP_DEEPEP_INSTALL=1      only verify, never clone/build DeepEP
#   VCOMM_DEPS_LOG=/path/to/log      build log (default: $OUT_DIR/logs)
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PARENT_DIR="$(dirname "${REPO_ROOT}")"
PY_BIN="${VCOMM_DEPS_PYTHON:-python3}"

# Ubuntu 24.04 / Debian 12 system Python is PEP 668 "externally managed".
# The launcher scripts already export this; keep it here so a bare invocation works.
export PIP_BREAK_SYSTEM_PACKAGES=1
export PIP_DISABLE_PIP_VERSION_CHECK=1

OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
LOG_DIR="${VCOMM_DEPS_LOG_DIR:-${OUT_DIR}/logs}"
mkdir -p "${LOG_DIR}"
BUILD_LOG="${VCOMM_DEPS_LOG:-${LOG_DIR}/ensure_runtime_deps_deepep.log}"

PIP_INDEX=()
if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then
  PIP_INDEX=(-i https://mirrors.tencent.com/pypi/simple)
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/" 2>/dev/null || true
fi

fail() {
  echo "[DEPS-FAIL] $*" >&2
  exit 1
}

py_import_ok() {
  "${PY_BIN}" -c "import ${1}" >/dev/null 2>&1
}

# ------------------------------------------------------------------------------
# 1. wandb: required by slime/observability/logging_utils.py (module-level import)
# ------------------------------------------------------------------------------
if ! py_import_ok wandb; then
  echo ">>> [DEPS] wandb missing -> installing (PIP_BREAK_SYSTEM_PACKAGES=1) ..."
  "${PY_BIN}" -m pip install -q ${PIP_INDEX[@]+"${PIP_INDEX[@]}"} wandb \
    || "${PY_BIN}" -m pip install -q wandb \
    || fail "wandb install failed. Try: PIP_BREAK_SYSTEM_PACKAGES=1 ${PY_BIN} -m pip install wandb"
fi
py_import_ok wandb || fail "wandb is still not importable by ${PY_BIN}"

# Do not block Ray actors on a wandb login / API key prompt during benchmarks.
export WANDB_MODE="${WANDB_MODE:-disabled}"

# ------------------------------------------------------------------------------
# 2. deep_ep: real DeepEP (V1 Buffer / V2 ElasticBuffer), NOT the PyPI stub.
#    eval_slime_deepep_rl_2node.py asserts `_vcomm_patched` on the buffer class.
# ------------------------------------------------------------------------------
DEEPEP_VERIFY_PY='
import deep_ep, wandb
bufs = [n for n in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer") if hasattr(deep_ep, n)]
assert bufs, "deep_ep exposes no buffer class: " + str(deep_ep.__file__)
print("[DEPS-OK] wandb=" + str(getattr(wandb, "__version__", "?")) + " | deep_ep=" + str(deep_ep.__file__) + " | buffers=" + ",".join(bufs))
'

deepep_ok() {
  "${PY_BIN}" -c "${DEEPEP_VERIFY_PY}" >/dev/null 2>&1
}

nvshmem_dir_ok() {
  # DeepEP V1 needs headers + the static device lib; otherwise its setup.py
  # silently builds with -DDISABLE_NVSHMEM (no internode / low-latency kernels),
  # which breaks multi-node EP.
  local d="$1"
  [[ -d "${d}/include" ]] && { [[ -f "${d}/lib/libnvshmem_device.a" ]] || [[ -f "${d}/lib64/libnvshmem_device.a" ]]; }
}

detect_nvshmem_dir() {
  local p d
  # pip wheel `nvidia-nvshmem-cu12` is a namespace package (no __file__); use find_spec
  # exactly like DeepEP's setup.py does.
  p="$("${PY_BIN}" -c 'import importlib.util as u; s=u.find_spec("nvidia.nvshmem"); print(list(s.submodule_search_locations)[0])' 2>/dev/null || true)"
  if [[ -n "${p}" ]] && nvshmem_dir_ok "${p}"; then echo "${p}"; return 0; fi
  for d in /sgl-workspace/nvshmem/install /sgl-workspace/nvshmem \
           /root/workspace/nvshmem /workspace/nvshmem \
           /usr/local/nvshmem /opt/nvidia/nvshmem "${HOME}/vcomm_workspace/nvshmem_install"; do
    if nvshmem_dir_ok "${d}"; then echo "${d}"; return 0; fi
  done
  return 1
}

# DeepEP main (V2: NCCL GIN + deep_jit) uses the CUDA 13 runtime API
# (8-arg cudaMemcpyBatchAsync) and torch's stable ABI headers
# (torch/csrc/stable/accelerator.h). On CUDA 12.x / older torch images it
# cannot compile, so fall back to the last V1 release (NVSHMEM `Buffer`), which
# eval_slime_deepep_rl_2node.py supports via `--deepep-backend auto -> v1_hybrid`.
DEEPEP_COMPAT_REF="${DEEPEP_COMPAT_REF:-v1.2.1}"

deepep_v2_env_compatible() {
  local nvcc_bin="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" nvcc_major torch_inc
  nvcc_major="$("${nvcc_bin}" --version 2>/dev/null | sed -n 's/.*release \([0-9]\+\)\..*/\1/p' | head -n 1)"
  torch_inc="$("${PY_BIN}" -c 'from torch.utils.cpp_extension import include_paths; print(include_paths()[0])' 2>/dev/null || true)"
  echo ">>> [DEPS] build env: nvcc major=${nvcc_major:-?} | torch include=${torch_inc:-?}" >&2
  [[ -n "${nvcc_major}" && "${nvcc_major}" -ge 13 ]] || return 1
  [[ -n "${torch_inc}" && -f "${torch_inc}/torch/csrc/stable/accelerator.h" ]] || return 1
  return 0
}

clone_deepep() {
  # clone_deepep <dest> [ref]
  local dest="$1" ref="${2:-}" br=()
  [[ -n "${ref}" && "${ref}" != "main" ]] && br=(--branch "${ref}")
  mkdir -p "$(dirname "${dest}")"
  rm -rf "${dest}"
  git clone --depth 1 --recursive ${br[@]+"${br[@]}"} \
    "https://mirrors.tencent.com/github.com/deepseek-ai/DeepEP.git" "${dest}" \
    || git clone --depth 1 --recursive ${br[@]+"${br[@]}"} \
      "https://github.com/deepseek-ai/DeepEP.git" "${dest}" \
    || fail "DeepEP clone (${ref:-main}) failed. Set DEEPEP_DIR to a local checkout, or run: bash scripts/setup_all.sh"
}

find_deepep_src() {
  local d
  for d in \
      "${DEEPEP_DIR:-}" \
      "${PARENT_DIR:-}/DeepEP" \
      /root/workspace/DeepEP /workspace/DeepEP "${HOME}/DeepEP" \
      "${HOME}/vcomm_workspace/src/DeepEP" "${HOME}/vcomm_m1_workspace/src/DeepEP" \
      /opt/DeepEP /data/DeepEP; do
    if [[ -n "${d}" && -f "${d}/setup.py" && ( -d "${d}/deep_ep" || -d "${d}/csrc" ) ]]; then
      echo "${d}"
      return 0
    fi
  done
  return 1
}

deepep_gen_of() {
  # V1 (NVSHMEM) vs V2 (NCCL GIN) detection, same heuristic as setup_all.sh:1302.
  if grep -rqE 'nccl_device\.h|EP_NCCL_ROOT_DIR|deep_jit' \
       "$1/csrc" "$1/setup.py" "$1/deep_ep" 2>/dev/null; then
    echo "v2_nccl_gin"
  else
    echo "v1_nvshmem"
  fi
}

if ! deepep_ok; then
  DEEPEP_SRC=""
  if [[ -n "${DEEPEP_GIT_REF:-}" ]]; then
    # Explicit ref requested: build exactly that, in its own directory.
    DEEPEP_SRC="${DEEPEP_DIR:-${PARENT_DIR}/DeepEP-${DEEPEP_GIT_REF//\//_}}"
    if [[ ! -f "${DEEPEP_SRC}/setup.py" ]]; then
      echo ">>> [DEPS] cloning DeepEP ${DEEPEP_GIT_REF} -> ${DEEPEP_SRC}"
      clone_deepep "${DEEPEP_SRC}" "${DEEPEP_GIT_REF}"
    fi
  elif DEEPEP_SRC="$(find_deepep_src)"; then
    echo ">>> [DEPS] deep_ep missing -> found DeepEP source: ${DEEPEP_SRC}"
  elif [[ "${VCOMM_SKIP_DEEPEP_INSTALL:-0}" = "1" ]]; then
    fail "deep_ep missing (VCOMM_SKIP_DEEPEP_INSTALL=1). Run: bash scripts/setup_all.sh"
  else
    DEEPEP_SRC="${DEEPEP_DIR:-/root/workspace/DeepEP}"
    echo ">>> [DEPS] deep_ep missing and no source found -> cloning DeepEP to ${DEEPEP_SRC}"
    clone_deepep "${DEEPEP_SRC}" ""
  fi

  DEEPEP_GEN="$(deepep_gen_of "${DEEPEP_SRC}")"

  # Auto-fallback: DeepEP main (V2) is not buildable on CUDA 12.x / older torch.
  if [[ "${DEEPEP_GEN}" = "v2_nccl_gin" && -z "${DEEPEP_GIT_REF:-}" ]] && ! deepep_v2_env_compatible; then
    COMPAT_SRC="${PARENT_DIR}/DeepEP-${DEEPEP_COMPAT_REF}"
    echo ">>> [DEPS] ${DEEPEP_SRC} is DeepEP V2 (needs CUDA>=13 + torch stable-ABI headers), not buildable here."
    echo ">>> [DEPS] falling back to DeepEP ${DEEPEP_COMPAT_REF} (V1 NVSHMEM Buffer) -> ${COMPAT_SRC}"
    if [[ ! -f "${COMPAT_SRC}/setup.py" ]] || [[ "$(deepep_gen_of "${COMPAT_SRC}")" != "v1_nvshmem" ]]; then
      clone_deepep "${COMPAT_SRC}" "${DEEPEP_COMPAT_REF}"
    fi
    DEEPEP_SRC="${COMPAT_SRC}"
    DEEPEP_GEN="$(deepep_gen_of "${DEEPEP_SRC}")"
    [[ "${DEEPEP_GEN}" = "v1_nvshmem" ]] || fail "DeepEP ${DEEPEP_COMPAT_REF} at ${DEEPEP_SRC} is not a V1 tree"
  fi
  echo ">>> [DEPS] DeepEP source=${DEEPEP_SRC} gen=${DEEPEP_GEN}"

  # DeepEP V2 needs git submodules (third-party/deep_jit ...). An existing
  # checkout cloned without --recursive fails deep inside ninja with a missing
  # header, so always sync/init them (same logic as setup_all.sh:1277).
  if [[ -f "${DEEPEP_SRC}/.gitmodules" ]]; then
    NEED_SUBMOD=0
    if git -C "${DEEPEP_SRC}" submodule status --recursive 2>/dev/null | grep -E '^[[:space:]]*-' >/dev/null; then
      NEED_SUBMOD=1
    fi
    if grep -q "deep_jit" "${DEEPEP_SRC}/.gitmodules" && \
       [[ ! -f "${DEEPEP_SRC}/third-party/deep_jit/include/deep_jit/backend/cuda/driver.hpp" ]]; then
      NEED_SUBMOD=1
    fi
    if [[ "${NEED_SUBMOD}" -eq 1 ]]; then
      echo ">>> [DEPS] initializing DeepEP git submodules (third-party/deep_jit ...)"
      git -C "${DEEPEP_SRC}" submodule sync --recursive || true
      git -C "${DEEPEP_SRC}" submodule update --init --recursive \
        || fail "DeepEP submodule init failed in ${DEEPEP_SRC} (check network / mirrors.tencent.com)"
    fi
  fi

  # V2 compiles against NCCL device headers (nccl_device.h + nccl_device/core.h).
  # Prefer the VComm-NCCL build tree; /opt/vcomm/include only has a copied subset.
  EP_ROOT="${EP_NCCL_ROOT_DIR:-}"
  if [[ "${DEEPEP_GEN}" = "v2_nccl_gin" ]]; then
    has_nccl_dev() { [[ -f "$1/include/nccl_device.h" && -f "$1/include/nccl_device/core.h" && -e "$1/lib/libnccl.so" ]]; }
    if [[ -z "${EP_ROOT}" ]] || ! has_nccl_dev "${EP_ROOT}"; then
      EP_ROOT=""
      for cand in "${REPO_ROOT}/vcomm_nccl/build" /opt/vcomm; do
        if has_nccl_dev "${cand}"; then EP_ROOT="${cand}"; break; fi
      done
    fi
    [[ -n "${EP_ROOT}" ]] || fail "DeepEP V2 needs NCCL>=2.30 device headers (include/nccl_device.h + include/nccl_device/core.h + lib/libnccl.so). Not found in ${REPO_ROOT}/vcomm_nccl/build or /opt/vcomm. Run: bash scripts/h20_32gpu/setup_tencent_h20_node.sh"
    echo ">>> [DEPS] DeepEP V2 EP_NCCL_ROOT_DIR=${EP_ROOT}"
  fi
  EP_ROOT="${EP_ROOT:-/opt/vcomm}"

  NVSHMEM_ROOT=""
  if [[ "${DEEPEP_GEN}" = "v1_nvshmem" ]]; then
    if ! NVSHMEM_ROOT="$(detect_nvshmem_dir)"; then
      echo ">>> [DEPS] DeepEP V1 needs NVSHMEM (headers + libnvshmem_device.a) -> installing nvidia-nvshmem-cu12 (--no-deps) ..."
      "${PY_BIN}" -m pip install -q --no-deps ${PIP_INDEX[@]+"${PIP_INDEX[@]}"} "nvidia-nvshmem-cu12==3.3.9" \
        || "${PY_BIN}" -m pip install -q --no-deps ${PIP_INDEX[@]+"${PIP_INDEX[@]}"} "nvidia-nvshmem-cu12>=3.3.9" \
        || "${PY_BIN}" -m pip install -q --no-deps "nvidia-nvshmem-cu12>=3.3.9" \
        || true
      NVSHMEM_ROOT="$(detect_nvshmem_dir)" || NVSHMEM_ROOT=""
    fi
    # Without NVSHMEM DeepEP V1 silently disables internode kernels -> multi-node EP breaks.
    [[ -n "${NVSHMEM_ROOT}" ]] || fail "NVSHMEM (include/ + lib/libnvshmem_device.a) not found; DeepEP V1 would build intranode-only. Try: ${PY_BIN} -m pip install --no-deps nvidia-nvshmem-cu12==3.3.9"
    echo ">>> [DEPS] NVSHMEM_DIR=${NVSHMEM_ROOT}"
    if [[ -n "${NVSHMEM_ROOT}" ]]; then
      # DeepEP links -lnvshmem_host; some wheels only ship the versioned .so.
      for libd in "${NVSHMEM_ROOT}/lib" "${NVSHMEM_ROOT}/lib64"; do
        [[ -d "${libd}" ]] || continue
        if [[ ! -e "${libd}/libnvshmem_host.so" ]]; then
          real_host="$(ls "${libd}"/libnvshmem_host.so.* 2>/dev/null | sort -V | tail -n 1 || true)"
          [[ -n "${real_host}" ]] && ln -sf "$(basename "${real_host}")" "${libd}/libnvshmem_host.so" || true
        fi
      done
    fi
  fi

  # --no-build-isolation needs these lightweight build tools (never touch torch).
  for mod in setuptools wheel packaging; do
    if ! "${PY_BIN}" -c "import ${mod}" >/dev/null 2>&1; then
      "${PY_BIN}" -m pip install -q --no-deps ${PIP_INDEX[@]+"${PIP_INDEX[@]}"} "${mod}" >/dev/null 2>&1 || true
    fi
  done

  # DeepEP V2's third-party/deep_jit (utils/exception.hpp) includes
  # <elfutils/libdwfl.h> and links libdw for symbolized backtraces. Slim CUDA
  # images don't ship it -> "fatal error: elfutils/libdwfl.h: No such file".
  if [[ -d "${DEEPEP_SRC}/third-party/deep_jit" ]] || grep -rqs 'libdwfl' "${DEEPEP_SRC}/third-party" 2>/dev/null; then
    elfutils_ok() {
      [[ -f /usr/include/elfutils/libdwfl.h ]] && \
        { ldconfig -p 2>/dev/null | grep 'libdw\.so' >/dev/null || ls /usr/lib*/libdw.so /usr/lib/x86_64-linux-gnu/libdw.so >/dev/null 2>&1; }
    }
    if ! elfutils_ok; then
      echo ">>> [DEPS] DeepEP deep_jit needs elfutils dev headers (elfutils/libdwfl.h + libdw.so) -> installing ..."
      if command -v apt-get >/dev/null 2>&1; then
        if [[ ${#PIP_INDEX[@]} -gt 0 ]]; then
          for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
            [[ -f "$f" ]] && sed -i 's|https\?://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https\?://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g' "$f" || true
          done
        fi
        export DEBIAN_FRONTEND=noninteractive
        apt-get update -qq >/dev/null 2>&1 || apt-get update || true
        apt-get install -y -qq --no-install-recommends libdw-dev libelf-dev zlib1g-dev \
          || fail "apt-get install libdw-dev libelf-dev failed (needed by DeepEP deep_jit)"
        rm -rf /var/lib/apt/lists/* 2>/dev/null || true
      elif command -v dnf >/dev/null 2>&1; then
        dnf install -y elfutils-devel elfutils-libelf-devel zlib-devel \
          || fail "dnf install elfutils-devel failed (needed by DeepEP deep_jit)"
      elif command -v yum >/dev/null 2>&1; then
        yum install -y elfutils-devel elfutils-libelf-devel zlib-devel \
          || fail "yum install elfutils-devel failed (needed by DeepEP deep_jit)"
      else
        fail "no apt-get/dnf/yum to install elfutils dev headers (elfutils/libdwfl.h)"
      fi
      ldconfig 2>/dev/null || true
      [[ -f /usr/include/elfutils/libdwfl.h ]] \
        || fail "elfutils/libdwfl.h still missing after install (expected /usr/include/elfutils/libdwfl.h)"
    fi
    echo ">>> [DEPS] elfutils dev headers OK (/usr/include/elfutils/libdwfl.h)"
  fi

  CUDA_HOME_CUR="${CUDA_HOME:-/usr/local/cuda}"
  echo ">>> [DEPS] compiling DeepEP (${DEEPEP_GEN}, editable, --no-deps) -> log: ${BUILD_LOG}"
  (
    cd "${DEEPEP_SRC}"
    # Drop half-built ninja objects from a previous failed attempt.
    rm -rf build ./*.egg-info deep_ep_cpp*.so deep_ep/deep_ep_cpp*.so deep_ep/_C*.so 2>/dev/null || true
    export CUDA_HOME="${CUDA_HOME_CUR}"
    export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
    export EP_NCCL_ROOT_DIR="${EP_ROOT}"
    export NCCL_HOME="${EP_ROOT}"
    export NCCL_DIR="${EP_ROOT}"
    export EP_SUPPRESS_NCCL_CHECK=1
    export MAX_JOBS="${MAX_JOBS:-4}"
    export LD_LIBRARY_PATH="${EP_ROOT}/lib:${CUDA_HOME_CUR}/lib64:${LD_LIBRARY_PATH:-}"
    if [[ -n "${NVSHMEM_ROOT}" ]]; then
      export NVSHMEM_DIR="${NVSHMEM_ROOT}"
      export LD_LIBRARY_PATH="${NVSHMEM_ROOT}/lib:${NVSHMEM_ROOT}/lib64:${LD_LIBRARY_PATH}"
    fi
    "${PY_BIN}" -m pip install --no-build-isolation --no-deps -v -e .
  ) > "${BUILD_LOG}" 2>&1 || {
    # The tail of the log is only the Python/ninja traceback; surface the
    # actual nvcc/g++ diagnostics so the root cause is visible immediately.
    echo "[DEPS-FAIL] DeepEP build failed. First compiler errors in ${BUILD_LOG}:" >&2
    grep -nE 'error:|error [A-Z]+[0-9]+|fatal error|No such file or directory|undefined reference|FAILED:|nvcc fatal|Killed' \
      "${BUILD_LOG}" | grep -v 'Error compiling objects' | head -n 30 >&2 || true
    echo "[DEPS-FAIL] (full log: ${BUILD_LOG}; DeepEP=${DEEPEP_SRC} gen=${DEEPEP_GEN} EP_NCCL_ROOT_DIR=${EP_ROOT} MAX_JOBS=${MAX_JOBS:-4})" >&2
    fail "DeepEP build from ${DEEPEP_SRC} failed. Fallback: bash scripts/setup_all.sh --deepep-dir ${DEEPEP_SRC}"
  }

  # V1 must be linked against NVSHMEM, else internode/low-latency kernels are compiled out.
  if [[ "${DEEPEP_GEN}" = "v1_nvshmem" ]]; then
    DEEPEP_SO="$(ls "${DEEPEP_SRC}"/deep_ep_cpp*.so "${DEEPEP_SRC}"/build/lib*/deep_ep_cpp*.so 2>/dev/null | head -n 1 || true)"
    if [[ -n "${DEEPEP_SO}" ]] && ! ldd "${DEEPEP_SO}" 2>/dev/null | grep nvshmem >/dev/null; then
      fail "${DEEPEP_SO} was built WITHOUT NVSHMEM (internode disabled). Check NVSHMEM_DIR=${NVSHMEM_ROOT} and ${BUILD_LOG}"
    fi
    echo ">>> [DEPS] DeepEP V1 built with NVSHMEM: ${DEEPEP_SO:-<editable>}"
  fi
fi

# ------------------------------------------------------------------------------
# 3. Hard preflight: never let setup / Ray start with a half-ready Python env.
# ------------------------------------------------------------------------------
if ! "${PY_BIN}" -c "${DEEPEP_VERIFY_PY}"; then
  echo "[DEPS-FAIL] deep_ep still not usable on $(hostname) with ${PY_BIN}." >&2
  echo "            Check ${BUILD_LOG} and: bash scripts/setup_all.sh" >&2
  exit 1
fi

echo ">>> [DEPS-OK] $(hostname): wandb + deep_ep ready for slime/VComm eval"
