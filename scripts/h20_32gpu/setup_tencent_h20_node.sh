#!/usr/bin/env bash
# ==============================================================================
# One-Click In-Container VComm Environment Setup for Tencent H20 (TENCENT64)
#
# Built and tested for:
#   mirrors.tencent.com/xianyanxie/vllm-v023-mooncake-deepep:cu129-torch211-20261012
# (Also compatible with PyTorch / SGLang / Slime CUDA 12.x / 13.x GPU nodes)
#
# Usage (run inside container on EACH H20 node):
#   bash scripts/h20_32gpu/setup_tencent_h20_node.sh [--with-baselines] [--node-rank=0]
#
# Options:
#   --with-baselines   Also compile Upstream NCCL 2.32.7 & Ant AMem into /opt/vcomm_baselines
#   --with-slime       Also clone THUDM/slime if not present (default: enabled)
#   --no-slime         Skip THUDM/slime clone
#   --node-rank=N      Tag shell prompt as [Node-N IP] so multi-node terminals never mix up
#   --prefix=DIR       Install prefix (default: ${PREFIX_DIR:-/opt/vcomm})
# ==============================================================================

set -euo pipefail

WITH_BASELINES=0
WITH_SLIME=1
NODE_TAG=""
PREFIX_DIR="${PREFIX_DIR:-/opt/vcomm}"
REPLACE_SYSTEM_NCCL="${REPLACE_SYSTEM_NCCL:-1}"
# KEEP THE OBJECT FILES BY DEFAULT. `vcomm_nccl/build/obj` holds the per-arch NVCC output and takes
# 40-90 min to regenerate on 544 host+device translation units; `git pull` + a wrapper-script edit
# must never throw that away. Opt in to reclaiming the space with `--clean-objs` / CLEAN_BUILD_OBJS=1.
CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}"
SKIP_BASHRC="${SKIP_BASHRC:-0}"
CHECK_ONLY=0

for arg in "$@"; do
  case "${arg}" in
    --with-baselines) WITH_BASELINES=1 ;;
    --with-slime)     WITH_SLIME=1 ;;
    --no-slime)       WITH_SLIME=0 ;;
    --clean-objs)     CLEAN_BUILD_OBJS=1 ;;
    --keep-objs)      CLEAN_BUILD_OBJS=0 ;;
    --check|--dry-run) CHECK_ONLY=1 ;;
    --node-rank=*)    NODE_TAG="${arg#*=}" ;;
    --prefix=*)       PREFIX_DIR="${arg#*=}" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"

SUDO=""
if [ "$(id -u)" != "0" ] && command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
  SUDO="sudo"
fi

# Separate public Tencent APT/PyPI mirror from intranet-only Tencent GitHub mirror!
USE_TX_MIRROR=0
if curl -fsSL --connect-timeout 2 --max-time 4 https://mirrors.tencent.com/pypi/simple/wandb/ >/dev/null 2>&1; then
  USE_TX_MIRROR=1
fi

USE_TX_GH=0
if curl -fsSL --connect-timeout 2 --max-time 4 \
     "https://mirrors.tencent.com/github.com/ziqianliu423/VComm.git/info/refs?service=git-upload-pack" >/dev/null 2>&1; then
  USE_TX_GH=1
fi

# ------------------------------------------------------------------------------------------------
# `--check` / `--dry-run`: report the build decision and exit BEFORE touching GPU, apt, pip, git, or .o.
# Side-effect free by construction: nothing above this point has written outside /tmp.
# ------------------------------------------------------------------------------------------------
if [ "${CHECK_ONLY}" = "1" ]; then
  echo "=== [CHECK] VComm setup pre-flight (read-only) ==="
  echo "  repo            : ${REPO_ROOT}"
  echo "  prefix          : ${PREFIX_DIR}"
  echo "  CUDA            : ${CUDA_HOME:-/usr/local/cuda}"
  echo "  GPU arch        : ${GPU_ARCH:-auto(probe)}"
  echo "  CLEAN_BUILD_OBJS: ${CLEAN_BUILD_OBJS} (0 = 保留 .o 缓存)"
  for art in lib/libnccl.so.2.32.7 lib/libvcomm_pool.so lib/libvcomm_pg_hook.so; do
    if [ -f "${PREFIX_DIR}/${art}" ]; then echo "  artifact        : present  ${art}"; else echo "  artifact        : MISSING  ${art}"; fi
  done
  echo "  obj cache       : $(du -sh "${REPO_ROOT}/vcomm_nccl/build/obj" 2>/dev/null | awk '{print $1}') (${REPO_ROOT}/vcomm_nccl/build/obj)"
  echo -n "  compile?        : "
  if [ "${VCOMM_FAST_BUILD:-1}" = "1" ] && [ "${FORCE_REBUILD:-0}" != "1" ] && \
     [ -f "${PREFIX_DIR}/lib/libnccl.so.2.32.7" ] && [ -f "${PREFIX_DIR}/lib/libvcomm_pool.so" ] && \
     [ -f "${PREFIX_DIR}/lib/libvcomm_pg_hook.so" ] && \
     CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" GPU_ARCH="${GPU_ARCH:-sm_90}" PREFIX_DIR="${PREFIX_DIR}" \
     VCOMM_CHECK_UPTODATE=1 bash "${REPO_ROOT}/scripts/build_vcomm.sh" >/dev/null 2>&1; then
    echo "NO  (content stamps match: all C++/CUDA components up to date)"
  else
    echo "YES (artifacts missing or C++ content changed)"
  fi
  echo "=== [CHECK] done: nothing was deleted, compiled, installed or probed ==="
  exit 0
fi

echo "=== [1/6] Checking Mirrors & System Build Dependencies (TencentMirror=${USE_TX_MIRROR}, TencentGH=${USE_TX_GH}) ==="
if [ "${USE_TX_GH}" = "1" ]; then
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
  for u in "${urls[@]}"; do
    rm -rf "${dest}"
    echo "  [git] Cloning ${slug} via ${u} ..."
    if GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1000 -c http.lowSpeedTime=15 clone "$@" "${u}" "${dest}"; then
      return 0
    fi
  done
  return 1
}

mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs" "${PREFIX_DIR}/lib"

PY_BIN="$(command -v python3)"
PY_BIN_DIR="$(dirname "${PY_BIN}")"
PY_VER_MM="$("${PY_BIN}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

CXX_BIN="${CXX:-g++}"
if ! command -v "${CXX_BIN}" >/dev/null 2>&1; then
  for cxx_cand in g++ g++-13 g++-12 g++-11 g++-14 /tmp/gcc14_common/g++; do
    if command -v "${cxx_cand}" >/dev/null 2>&1 || [ -x "${cxx_cand}" ]; then
      CXX_BIN="${cxx_cand}"
      break
    fi
  done
fi

EXTRA_LDFLAGS="${EXTRA_LDFLAGS:-}"

ensure_rdma_link_libs() {
  local probe_so="/tmp/.vcomm_ldtest_$$.so"
  for lib in libibverbs libmlx5; do
    if "${CXX_BIN}" -shared -x c /dev/null -o "${probe_so}" ${EXTRA_LDFLAGS} -l"${lib#lib}" >/dev/null 2>&1; then
      rm -f "${probe_so}"
      continue
    fi
    rm -f "${probe_so}"
    local found=""
    found="$(ldconfig -p 2>/dev/null | awk -v l="${lib}.so" '$1 ~ ("^" l "\\.") {print $NF; exit}' || true)"
    if [ -z "${found}" ] || [ ! -e "${found}" ]; then
      found="$(find /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/local/lib /opt -maxdepth 4 -name "${lib}.so.*" 2>/dev/null | head -n 1 || true)"
    fi
    if [ -n "${found}" ] && [ -e "${found}" ]; then
      local dir
      dir="$(dirname "${found}")"
      ln -sf "$(basename "${found}")" "${dir}/${lib}.so" 2>/dev/null || ln -sf "${found}" "${dir}/${lib}.so" 2>/dev/null || true
      if [ -d /usr/lib64 ] && [ -w /usr/lib64 ] && [ ! -e "/usr/lib64/${lib}.so" ]; then
        ln -sf "${found}" "/usr/lib64/${lib}.so" 2>/dev/null || true
      elif [ -d /usr/lib/x86_64-linux-gnu ] && [ -w /usr/lib/x86_64-linux-gnu ] && [ ! -e "/usr/lib/x86_64-linux-gnu/${lib}.so" ]; then
        ln -sf "${found}" "/usr/lib/x86_64-linux-gnu/${lib}.so" 2>/dev/null || true
      else
        ln -sf "${found}" "${PREFIX_DIR}/lib/${lib}.so" 2>/dev/null || true
        case " ${EXTRA_LDFLAGS} " in
          *" -L${PREFIX_DIR}/lib "*) ;;
          *) EXTRA_LDFLAGS="${EXTRA_LDFLAGS:+$EXTRA_LDFLAGS }-L${PREFIX_DIR}/lib" ;;
        esac
      fi
      echo "  [OK] Created linker symlink ${lib}.so -> ${found}"
    fi
  done
  ${SUDO} ldconfig 2>/dev/null || true
}

ensure_rdma_link_libs

NEED_PKGS=()
command -v git >/dev/null 2>&1     || NEED_PKGS+=("git" "ca-certificates")
command -v curl >/dev/null 2>&1    || NEED_PKGS+=("curl" "ca-certificates")
command -v make >/dev/null 2>&1    || NEED_PKGS+=("make")
command -v which >/dev/null 2>&1   || { command -v apt-get >/dev/null 2>&1 && NEED_PKGS+=("debianutils") || NEED_PKGS+=("which"); }
command -v ninja >/dev/null 2>&1   || NEED_PKGS+=("ninja-build")
command -v cmake >/dev/null 2>&1   || NEED_PKGS+=("cmake")
command -v pkg-config >/dev/null 2>&1 || NEED_PKGS+=("pkg-config")
command -v patchelf >/dev/null 2>&1   || NEED_PKGS+=("patchelf")
command -v ps >/dev/null 2>&1      || NEED_PKGS+=("procps")
command -v fuser >/dev/null 2>&1   || NEED_PKGS+=("psmisc")
command -v ip >/dev/null 2>&1      || NEED_PKGS+=("iproute2")

if ! command -v "${CXX_BIN}" >/dev/null 2>&1 && [ ! -x "${CXX_BIN}" ]; then
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("g++" "build-essential")
  else
    NEED_PKGS+=("gcc-c++")
  fi
fi

# Python.h is required when building DeepEP or torch_memory_saver C++ extensions
if ! "${PY_BIN}" -c 'import os, sys, sysconfig; inc=sysconfig.get_paths().get("include",""); sys.exit(0 if os.path.isfile(os.path.join(inc,"Python.h")) else 1)' 2>/dev/null; then
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("python3-dev" "python${PY_VER_MM}-dev")
  else
    NEED_PKGS+=("python3-devel")
  fi
fi

if [ ! -f /usr/include/elfutils/libdwfl.h ]; then
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("libdw-dev" "libelf-dev")
  else
    NEED_PKGS+=("elfutils-devel" "elfutils-libelf-devel")
  fi
fi

PROBE_RDMA_SO="/tmp/.vcomm_ldtest_$$.so"
if [ ! -f /usr/include/infiniband/mlx5dv.h ] || [ ! -f /usr/include/infiniband/verbs.h ] || \
   ! "${CXX_BIN}" -shared -x c /dev/null -o "${PROBE_RDMA_SO}" ${EXTRA_LDFLAGS} -libverbs -lmlx5 >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("libibverbs-dev" "rdma-core" "ibverbs-providers")
  else
    NEED_PKGS+=("rdma-core-devel" "libibverbs-devel")
  fi
fi
rm -f "${PROBE_RDMA_SO}"

if [ "${#NEED_PKGS[@]}" -gt 0 ]; then
  if [ "$(id -u)" = "0" ] || [ -n "${SUDO}" ]; then
    echo "  Installing missing system packages: ${NEED_PKGS[*]} ..."
    if command -v apt-get >/dev/null 2>&1; then
      if [ "${USE_TX_MIRROR}" = "1" ]; then
        for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
          if [ -f "$f" ] && [ -w "$f" ]; then
            sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g' "$f" || true
          fi
        done
      fi
      export DEBIAN_FRONTEND=noninteractive
      ${SUDO} apt-get update -o Acquire::AllowInsecureRepositories=true -o Acquire::AllowDowngradeToInsecureRepositories=true || true
      ${SUDO} apt-get install -y --no-install-recommends "${NEED_PKGS[@]}" 2>/dev/null || {
        for pkg in "${NEED_PKGS[@]}"; do
          ${SUDO} apt-get install -y --no-install-recommends "${pkg}" 2>/dev/null || true
        done
      }
      ${SUDO} rm -rf /var/lib/apt/lists/* 2>/dev/null || true
    elif command -v dnf >/dev/null 2>&1; then
      ${SUDO} dnf install -y "${NEED_PKGS[@]}" || {
        for pkg in "${NEED_PKGS[@]}"; do ${SUDO} dnf install -y "${pkg}" || true; done
      }
    elif command -v yum >/dev/null 2>&1; then
      ${SUDO} yum install -y "${NEED_PKGS[@]}" || {
        for pkg in "${NEED_PKGS[@]}"; do ${SUDO} yum install -y "${pkg}" || true; done
      }
    fi
    ensure_rdma_link_libs
  else
    echo "  [INFO] Non-root user without passwordless sudo; using pre-installed system toolchain (missing optional tools: ${NEED_PKGS[*]})"
  fi
fi

# Hard-verify mandatory C++/RDMA compilation prerequisites
for req_hdr in /usr/include/infiniband/verbs.h /usr/include/infiniband/mlx5dv.h; do
  if [ ! -f "${req_hdr}" ]; then
    echo "[SETUP-FAIL] Missing required RDMA header: ${req_hdr} (install libibverbs-dev / rdma-core-devel)" >&2
    exit 1
  fi
done

echo "=== [2/6] Checking CUDA, GPUs, Architecture, InfiniBand/RoCE Devices & memlock ==="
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
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  echo "[SETUP-FAIL] nvcc not found under CUDA_HOME=${CUDA_HOME}!" >&2
  exit 1
fi
if [ ! -e /usr/local/cuda ] && [ -d /usr/local ] && [ -w /usr/local ]; then
  ln -s "${CUDA_HOME}" /usr/local/cuda 2>/dev/null || true
fi
export CUDA_HOME

# Auto-detect GPU SM architecture safely (timeout-guarded so NVML hangs never stall setup)
if [ -z "${GPU_ARCH:-}" ]; then
  DET_CC=""
  if command -v timeout >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
    DET_CC="$(timeout 4 nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '.[:space:]' || true)"
  fi
  if [[ "${DET_CC}" =~ ^[0-9]+$ ]]; then
    GPU_ARCH="sm_${DET_CC}"
  else
    GPU_ARCH="sm_90"
  fi
fi
export GPU_ARCH

echo "  CUDA_HOME=${CUDA_HOME} ($("${CUDA_HOME}/bin/nvcc" --version | awk '/release/ {print $5}' | tr -d ,)) | GPU_ARCH=${GPU_ARCH} | CXX=${CXX_BIN}"
echo "  Python=${PY_BIN} ($("${PY_BIN}" --version 2>&1))"

if command -v timeout >/dev/null 2>&1 && command -v nvidia-smi >/dev/null 2>&1; then
  timeout 4 nvidia-smi -L 2>/dev/null | head -n 8 || ls -1 /dev/nvidia[0-9]* 2>/dev/null | head -n 8 || true
fi
if ls /dev/infiniband/uverbs* >/dev/null 2>&1; then
  echo "  RDMA uverbs devices: $(ls /dev/infiniband/uverbs* 2>/dev/null | wc -w | tr -d ' ') active"
else
  echo "  [WARN] No /dev/infiniband/uverbs* exposed in container (ensure --device=/dev/infiniband for multi-node RDMA)"
fi
ulimit -l unlimited 2>/dev/null || true
echo "  memlock ulimit: $(ulimit -l)"

echo "=== [3/6] Checking Optional Framework Hooks (vLLM / DeepEP / THUDM-slime) ==="
SLIME_RPG="$(find "${SLIME_DIR:-/nonexistent}" /sgl-workspace /root /opt /workspace /tmp -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
if [ -z "${SLIME_RPG}" ] && [ "${WITH_SLIME}" = "1" ]; then
  SLIME_TARGET="${SLIME_DIR:-/root/slime}"
  if [ ! -w "$(dirname "${SLIME_TARGET}")" ] 2>/dev/null; then
    SLIME_TARGET="${OUT_DIR}/slime"
  fi
  rm -rf "${SLIME_TARGET}"
  robust_git_clone "THUDM/slime" "${SLIME_TARGET}" --depth 1
  SLIME_RPG="${SLIME_TARGET}/slime/utils/reloadable_process_group.py"
fi
if [ -n "${SLIME_RPG}" ] && [ -f "${SLIME_RPG}" ]; then
  SLIME_ROOT="$(cd "$(dirname "${SLIME_RPG}")/../.." && pwd)"
  if [ ! -e /root/slime ] && [ -d /root ] && [ -w /root ]; then
    ln -s "${SLIME_ROOT}" /root/slime 2>/dev/null || true
  fi
  PY_DIST="$("${PY_BIN}" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  if [ -d "${PY_DIST}" ] && [ -w "${PY_DIST}" ]; then
    echo "${SLIME_ROOT}" > "${PY_DIST}/00_slime.pth"
  fi
  export SLIME_DIR="${SLIME_ROOT}"
  echo "  [OK] Registered THUDM/slime at ${SLIME_ROOT}"
else
  echo "  [OK] Running in vLLM + Mooncake + DeepEP mode (no Slime checkout)"
fi

echo "=== [4/6] Building & Installing VComm (${GPU_ARCH}) -> ${PREFIX_DIR} ==="
cd "${REPO_ROOT}"

# Fast path: if every C++/CUDA component already matches its content stamp and the
# installed artifacts are present, the whole compile step is a no-op. Without this,
# a `git pull` that only touched Python/shell files still paid a full rebuild.
VCOMM_SETUP_REBUILT=0
if [ "${VCOMM_FAST_BUILD:-1}" = "1" ] && [ "${FORCE_REBUILD:-0}" != "1" ] && \
   [ -f "${PREFIX_DIR}/lib/libnccl.so.2.32.7" ] && [ -f "${PREFIX_DIR}/lib/libvcomm_pool.so" ] && \
   [ -f "${PREFIX_DIR}/lib/libvcomm_pg_hook.so" ] && \
   CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" PREFIX_DIR="${PREFIX_DIR}" \
   VCOMM_CHECK_UPTODATE=1 bash "${REPO_ROOT}/scripts/build_vcomm.sh" >/dev/null 2>&1; then
  echo ">>> [4/6] All VComm C++/CUDA components up to date -> skipping compile, restaging only"
  VCOMM_SETUP_REBUILT=1
fi

if [ "${VCOMM_SETUP_REBUILT}" != "1" ]; then
# Do NOT wipe vcomm_pool/build or vcomm_nccl/build/obj here: make already rebuilds exactly what changed,
# and `vcomm_nccl/build/obj` is 40-90 min of NVCC output. Only the stale link-time artifacts are replaced.
rm -f python/vcomm/lib/libvcomm_pool.so vcomm_nccl/build/lib/libvcomm_pool.so "${PREFIX_DIR}/lib/libvcomm_pool.so"
make -C vcomm_pool all CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" CXX="${CXX_BIN}" EXTRA_LDFLAGS="${EXTRA_LDFLAGS}"
mkdir -p vcomm_nccl/build/lib
cp -f vcomm_pool/build/libvcomm_pool.so vcomm_nccl/build/lib/libvcomm_pool.so

CUDA_HOME="${CUDA_HOME}" \
GPU_ARCH="${GPU_ARCH}" \
CXX="${CXX_BIN}" \
EXTRA_LDFLAGS="${EXTRA_LDFLAGS}" \
PREFIX_DIR="${PREFIX_DIR}" \
REPLACE_SYSTEM_NCCL="${REPLACE_SYSTEM_NCCL}" \
CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS}" \
JOBS="$(nproc 2>/dev/null || echo 32)" \
  bash "${REPO_ROOT}/scripts/install_vcomm_slime.sh"
fi

PROFILE_FILE="/etc/profile.d/vcomm.sh"
if [ "${PREFIX_DIR}" != "/opt/vcomm" ] || [ ! -d /etc/profile.d ] || [ ! -w /etc/profile.d ]; then
  PROFILE_FILE="${PREFIX_DIR}/env.sh"
fi

echo "=== [5/6] Writing ${PROFILE_FILE} (vLLM + Slime + DeepEP + RoCEv2/IB Auto-Config) ==="
MY_IP="$(ip -4 -o addr show bond1 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || true)"
if [ -z "${MY_IP}" ]; then
  MY_IP="$(ip -4 -o addr show scope global 2>/dev/null | awk '$2 !~ /^(docker|lo|virbr|veth|br-)/ {print $4}' | cut -d/ -f1 | head -n 1 || hostname -I 2>/dev/null | awk '{print $1}' || echo 127.0.0.1)"
fi
SOCK_IF="bond1"
if ! ip link show bond1 >/dev/null 2>&1; then
  SOCK_IF="$(ip -4 -o addr show 2>/dev/null | awk -v ip="${MY_IP}" '$4 ~ ip {print $2; exit}' || true)"
  SOCK_IF="${SOCK_IF:-eth0}"
fi

# Auto-detect InfiniBand NDR/HDR vs RoCEv2 data-plane HCAs & GID index
DET_IB_GID="3"
ACTIVE_HCAS=""
NVSHMEM_HCAS=""
BOND_HCAS="$(for d in /sys/class/infiniband/mlx5_bond_*; do
  [ -d "$d" ] || continue
  b="$(basename "$d")"
  [ "$b" = "mlx5_bond_0" ] && continue
  if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
    echo "$b"
  fi
done | sort -V | paste -sd, -)"

if [ -n "${BOND_HCAS}" ]; then
  ACTIVE_HCAS="${BOND_HCAS}"
  DET_IB_GID="3"
else
  IB_PORTS="$(for d in /sys/class/infiniband/*; do
    [ -d "$d/ports/1" ] || continue
    grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
    if grep -qi "InfiniBand" "$d/ports/1/link_layer" 2>/dev/null; then
      basename "$d"
    fi
  done | sort -V | paste -sd, -)"
  if [ -n "${IB_PORTS}" ]; then
    ACTIVE_HCAS="${IB_PORTS}"
    DET_IB_GID="0"
  else
    ROCE_PORTS="$(for d in /sys/class/infiniband/*; do
      [ -d "$d/ports/1" ] || continue
      b="$(basename "$d")"
      [ "$b" = "mlx5_bond_0" ] && continue
      grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
      if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
        echo "$b"
      fi
    done | sort -V | paste -sd, -)"
    ACTIVE_HCAS="${ROCE_PORTS}"
    DET_IB_GID="3"
  fi
fi
IB_HCA_SPEC="${ACTIVE_HCAS:+=}${ACTIVE_HCAS}"
if [ -n "${ACTIVE_HCAS}" ]; then
  NVSHMEM_HCAS="$(echo "${ACTIVE_HCAS}" | tr ',' '\n' | awk '{printf "%s%s:1", (NR>1?",":""), $1}')"
fi

cat > "${PROFILE_FILE}" <<EOF
export CUDA_HOME=${CUDA_HOME}
export VCOMM_HOME=${PREFIX_DIR}
export VCOMM_LIB_DIR=${PREFIX_DIR}/lib
export VCOMM_PG_HOOK_LIB=${PREFIX_DIR}/lib/libvcomm_pg_hook.so
export VCOMM_NCCL_LIB=${PREFIX_DIR}/lib/libnccl.so.2.32.7
export VCOMM_SYMM_EP_LIB=${PREFIX_DIR}/lib/libvcomm_symm_ep.so
export VLLM_NCCL_SO_PATH=${PREFIX_DIR}/lib/libnccl.so.2.32.7
export VCOMM_ENABLE_OFFLOAD=1
export VCOMM_AUTOLOAD=1
export VCOMM_DSTATE_SAFE_PSUTIL=1
export RAY_memory_monitor_refresh_ms=0
export RAY_USAGE_STATS_ENABLED=0
export VCOMM_POOL_ENABLE_OFFLOAD=1
export VCOMM_POOL_OPT_CTRL_COMPACT=1
export VCOMM_POOL_STATEFUL_RESIDENT_MB=0
export VCOMM_POOL_OPT_SUPERSLAB=1
export VCOMM_POOL_OPT_UMBRELLA=1
export VCOMM_POOL_OPT_BATCH=1
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export SLIME_ENABLE_EXPANDABLE_SEGMENTS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export EP_NCCL_ROOT_DIR=${PREFIX_DIR}
export EP_SUPPRESS_NCCL_CHECK=1
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_NVLS_ENABLE=0
export NCCL_SOCKET_IFNAME=${SOCK_IF}
export GLOO_SOCKET_IFNAME=${SOCK_IF}
export NCCL_IB_GID_INDEX=${DET_IB_GID}
export NCCL_IB_TC=160
export NCCL_IB_QPS_PER_CONNECTION=4
export NVSHMEM_IB_GID_INDEX=${DET_IB_GID}
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IB_TRAFFIC_CLASS=160
export NVSHMEM_ENABLE_NIC_PE_MAPPING=0
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE="\${WANDB_MODE:-disabled}"
export VCOMM_OUT_DIR=${OUT_DIR}
export LD_LIBRARY_PATH=${PREFIX_DIR}/lib:${CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}
export PATH=${PREFIX_DIR}/bin:${PY_BIN_DIR}:${CUDA_HOME}/bin:\${PATH}
EOF

if [ -n "${IB_HCA_SPEC}" ]; then
  echo "export NCCL_IB_HCA=\"${IB_HCA_SPEC}\"" >> "${PROFILE_FILE}"
fi
if [ -n "${NVSHMEM_HCAS}" ]; then
  echo "export NVSHMEM_HCA_LIST=\"${NVSHMEM_HCAS}\"" >> "${PROFILE_FILE}"
fi
if [ -n "${SLIME_DIR:-}" ]; then
  echo "export SLIME_DIR=\"${SLIME_DIR}\"" >> "${PROFILE_FILE}"
fi
if [ -n "${NODE_TAG}" ]; then
  echo "export PS1=\"[Node-${NODE_TAG} ${MY_IP}] \\w# \"" >> "${PROFILE_FILE}"
else
  echo "export PS1=\"[H20 ${MY_IP}] \\w# \"" >> "${PROFILE_FILE}"
fi

if [ "${PROFILE_FILE}" != "${PREFIX_DIR}/env.sh" ]; then
  cp -f "${PROFILE_FILE}" "${PREFIX_DIR}/env.sh"
fi

if [ "${SKIP_BASHRC}" != "1" ]; then
  grep -q "${PROFILE_FILE}" ~/.bashrc 2>/dev/null || echo "source ${PROFILE_FILE}" >> ~/.bashrc
fi
# shellcheck source=/dev/null
source "${PROFILE_FILE}"

# HARD dependency preflight: installs & verifies all Slime + Ray + WandB + TMS + DeepEP deps!
VCOMM_DEPS_PYTHON="${PY_BIN}" \
CXX="${CXX_BIN}" \
PREFIX_DIR="${PREFIX_DIR}" \
EP_NCCL_ROOT_DIR="${PREFIX_DIR}" \
REPLACE_SYSTEM_NCCL="${REPLACE_SYSTEM_NCCL}" \
  bash "${SCRIPT_DIR}/ensure_runtime_deps.sh"

if [ "${WITH_BASELINES}" = "1" ]; then
  echo "=== [Optional] Building Upstream NCCL 2.32.7 + Ant AMem -> /opt/vcomm_baselines ==="
  CUDA_HOME="${CUDA_HOME}" GPU_ARCH="${GPU_ARCH}" CXX="${CXX_BIN}" \
    bash "${REPO_ROOT}/scripts/h20_32gpu/build_optional_baselines.sh"
fi

echo "=== [6/6] Running Final Verification (vcomm-doctor + PyTorch/Ray/Slime/TMS/DeepEP Check) ==="
"${PY_BIN}" "${PREFIX_DIR}/bin/vcomm-doctor"
"${PY_BIN}" -c '
import torch, ray, wandb, torch_memory_saver, transformers, safetensors, deep_ep
print("Torch:", torch.__version__, "| CUDA_avail:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for pkg in ("vllm", "sglang", "mooncake", "slime"):
    try:
        m = __import__(pkg)
        print(f"  [OK] {pkg}:", getattr(m, "__version__", getattr(m, "__file__", "loaded")))
    except Exception as e:
        print(f"  [OPTIONAL] {pkg}: {e}")
bufs = [n for n in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer") if hasattr(deep_ep, n)]
assert bufs, "deep_ep exposes no buffer class: " + str(deep_ep.__file__)
print(
    f"  [OK] ray={ray.__version__} | wandb={wandb.__version__} | "
    f"transformers={transformers.__version__} | deep_ep={deep_ep.__file__} | buffers={bufs}"
)
'
echo "=== [DONE] Node ${MY_IP} (${SOCK_IF}, ARCH=${GPU_ARCH}, HCAs=${IB_HCA_SPEC:-auto}, PREFIX=${PREFIX_DIR}) is 100% ready! ==="
