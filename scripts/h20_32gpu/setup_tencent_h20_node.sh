#!/usr/bin/env bash
# ==============================================================================
# One-Click In-Container VComm Environment Setup for Tencent H20 (TENCENT64)
#
# Built and tested for:
#   mirrors.tencent.com/xianyanxie/vllm-v023-mooncake-deepep:cu129-torch211-20261012
# (Also compatible with PyTorch / SGLang / Slime CUDA 12.9 H20 containers)
#
# Usage (run inside container on EACH H20 node):
#   bash scripts/h20_32gpu/setup_tencent_h20_node.sh [--with-baselines] [--node-rank=0]
#
# Options:
#   --with-baselines   Also compile Upstream NCCL 2.32.7 & Ant AMem into /opt/vcomm_baselines
#   --with-slime       Also clone THUDM/slime into /root/slime if not present
#   --node-rank=N      Tag shell prompt as [Node-N IP] so multi-node terminals never mix up
# ==============================================================================

set -euo pipefail

WITH_BASELINES=0
WITH_SLIME=1
NODE_TAG=""
for arg in "$@"; do
  case "${arg}" in
    --with-baselines) WITH_BASELINES=1 ;;
    --with-slime)     WITH_SLIME=1 ;;
    --no-slime)       WITH_SLIME=0 ;;
    --node-rank=*)    NODE_TAG="${arg#*=}" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"

USE_TX_MIRROR=0
if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then
  USE_TX_MIRROR=1
fi

echo "=== [1/6] Checking Mirrors & Build Dependencies (TencentMirror=${USE_TX_MIRROR}) ==="
if [ "${USE_TX_MIRROR}" = "1" ]; then
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/"
fi
mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

ensure_rdma_link_libs() {
  for lib in libibverbs libmlx5; do
    if g++ -shared -x c /dev/null -o /tmp/.vcomm_ldtest.so -l"${lib#lib}" >/dev/null 2>&1; then
      rm -f /tmp/.vcomm_ldtest.so
      continue
    fi
    rm -f /tmp/.vcomm_ldtest.so
    local found=""
    found="$(ldconfig -p 2>/dev/null | awk -v l="${lib}.so" '$1 ~ ("^" l "\\.") {print $NF; exit}' || true)"
    if [ -z "${found}" ] || [ ! -e "${found}" ]; then
      found="$(find /usr/lib64 /lib64 /usr/lib/x86_64-linux-gnu /lib/x86_64-linux-gnu /usr/local/lib /opt -maxdepth 4 -name "${lib}.so.*" 2>/dev/null | head -n 1 || true)"
    fi
    if [ -n "${found}" ] && [ -e "${found}" ]; then
      local dir
      dir="$(dirname "${found}")"
      ln -sf "$(basename "${found}")" "${dir}/${lib}.so" 2>/dev/null || ln -sf "${found}" "${dir}/${lib}.so" 2>/dev/null || true
      if [ -d /usr/lib64 ] && [ ! -e "/usr/lib64/${lib}.so" ]; then
        ln -sf "${found}" "/usr/lib64/${lib}.so" 2>/dev/null || true
      elif [ -d /usr/lib/x86_64-linux-gnu ] && [ ! -e "/usr/lib/x86_64-linux-gnu/${lib}.so" ]; then
        ln -sf "${found}" "/usr/lib/x86_64-linux-gnu/${lib}.so" 2>/dev/null || true
      fi
      echo "  [OK] Created linker symlink ${lib}.so -> ${found}"
    fi
  done
  ldconfig 2>/dev/null || true
}

ensure_rdma_link_libs

NEED_PKGS=()
command -v git >/dev/null 2>&1   || NEED_PKGS+=("git" "ca-certificates")
command -v make >/dev/null 2>&1  || NEED_PKGS+=("make")
if ! command -v g++ >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("g++")
  else
    NEED_PKGS+=("gcc-c++")
  fi
fi
if [ "${WITH_BASELINES}" = "1" ] && ! command -v cmake >/dev/null 2>&1; then
  NEED_PKGS+=("cmake")
fi
if [ ! -f /usr/include/infiniband/mlx5dv.h ] || [ ! -f /usr/include/infiniband/verbs.h ] || \
   ! g++ -shared -x c /dev/null -o /tmp/.vcomm_ldtest.so -libverbs -lmlx5 >/dev/null 2>&1; then
  rm -f /tmp/.vcomm_ldtest.so
  if command -v apt-get >/dev/null 2>&1; then
    NEED_PKGS+=("libibverbs-dev" "rdma-core" "ibverbs-providers")
  else
    NEED_PKGS+=("rdma-core-devel" "libibverbs-devel")
  fi
fi
rm -f /tmp/.vcomm_ldtest.so

if [ "${#NEED_PKGS[@]}" -gt 0 ]; then
  echo "  Installing missing system packages: ${NEED_PKGS[*]} ..."
  if command -v apt-get >/dev/null 2>&1; then
    if [ "${USE_TX_MIRROR}" = "1" ]; then
      for f in /etc/apt/sources.list /etc/apt/sources.list.d/ubuntu.sources; do
        if [ -f "$f" ]; then
          sed -i 's|http://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https://archive.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|http://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g; s|https://security.ubuntu.com/ubuntu|http://mirrors.tencent.com/ubuntu|g' "$f" || true
        fi
      done
    fi
    export DEBIAN_FRONTEND=noninteractive
    apt-get update && apt-get install -y --no-install-recommends "${NEED_PKGS[@]}" && rm -rf /var/lib/apt/lists/*
  elif command -v dnf >/dev/null 2>&1; then
    dnf install -y "${NEED_PKGS[@]}" || true
  elif command -v yum >/dev/null 2>&1; then
    yum install -y "${NEED_PKGS[@]}" || true
  fi
  ensure_rdma_link_libs
fi

echo "=== [2/6] Checking CUDA, 8x H20 GPUs, InfiniBand/RoCE Devices & memlock ==="
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -x "${CUDA_HOME}/bin/nvcc" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
    if [ -x "${cand}/bin/nvcc" ]; then
      CUDA_HOME="${cand}"
      break
    fi
  done
fi
export CUDA_HOME
echo "  CUDA_HOME=${CUDA_HOME} ($("${CUDA_HOME}/bin/nvcc" --version | awk '/release/ {print $5}' | tr -d ,))"

PY_BIN="$(command -v python3)"
PY_BIN_DIR="$(dirname "${PY_BIN}")"
echo "  Python=${PY_BIN} ($(python3 --version 2>&1))"

nvidia-smi -L | head -n 8
ls /dev/infiniband/uverbs* >/dev/null
ulimit -l unlimited 2>/dev/null || true
echo "  memlock ulimit: $(ulimit -l)"

echo "=== [3/6] Checking Optional Framework Hooks (vLLM / DeepEP / Slime) ==="
SLIME_RPG="$(find /sgl-workspace /root /opt /workspace -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
if [ -z "${SLIME_RPG}" ] && [ "${WITH_SLIME}" = "1" ]; then
  rm -rf /root/slime
  git clone --depth 1 https://github.com/THUDM/slime.git /root/slime
  SLIME_RPG="/root/slime/slime/utils/reloadable_process_group.py"
fi
if [ -n "${SLIME_RPG}" ]; then
  SLIME_ROOT="$(cd "$(dirname "${SLIME_RPG}")/../.." && pwd)"
  [ -e /root/slime ] || ln -s "${SLIME_ROOT}" /root/slime
  PY_DIST="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  echo "${SLIME_ROOT}" > "${PY_DIST}/00_slime.pth"
  echo "  [OK] Registered existing Slime at ${SLIME_ROOT}"
else
  echo "  [OK] Running in vLLM + Mooncake + DeepEP mode (no Slime image dependency)"
fi

echo "=== [4/6] Building & Installing VComm (Hopper sm_90) -> /opt/vcomm ==="
cd "${REPO_ROOT}"
rm -rf vcomm_pool/build python/vcomm/lib vcomm_nccl/build/lib/libvcomm_pool.so /opt/vcomm/lib/libvcomm_pool.so
make -C vcomm_pool all CUDA_HOME="${CUDA_HOME}" GPU_ARCH=sm_90
mkdir -p vcomm_nccl/build/lib
cp -f vcomm_pool/build/libvcomm_pool.so vcomm_nccl/build/lib/libvcomm_pool.so

CUDA_HOME="${CUDA_HOME}" \
GPU_ARCH=sm_90 \
PREFIX_DIR=/opt/vcomm \
REPLACE_SYSTEM_NCCL=1 \
CLEAN_BUILD_OBJS=1 \
JOBS="$(nproc 2>/dev/null || echo 32)" \
  bash "${REPO_ROOT}/scripts/install_vcomm_slime.sh"

echo "=== [5/6] Writing /etc/profile.d/vcomm.sh (vLLM + DeepEP + H20 8-Rail RoCEv2) ==="
MY_IP="$(ip -4 -o addr show bond1 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || hostname -I | awk '{print $1}')"
SOCK_IF="bond1"
if ! ip link show bond1 >/dev/null 2>&1; then
  SOCK_IF="$(ip -4 -o addr show | awk -v ip="${MY_IP}" '$4 ~ ip {print $2; exit}')"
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

cat > /etc/profile.d/vcomm.sh <<EOF
export CUDA_HOME=${CUDA_HOME}
export VCOMM_HOME=/opt/vcomm
export VCOMM_LIB_DIR=/opt/vcomm/lib
export VCOMM_PG_HOOK_LIB=/opt/vcomm/lib/libvcomm_pg_hook.so
export VCOMM_NCCL_LIB=/opt/vcomm/lib/libnccl.so.2.32.7
export VCOMM_SYMM_EP_LIB=/opt/vcomm/lib/libvcomm_symm_ep.so
export VLLM_NCCL_SO_PATH=/opt/vcomm/lib/libnccl.so.2.32.7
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
export EP_NCCL_ROOT_DIR=/opt/vcomm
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
export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}
export PYTHONDONTWRITEBYTECODE=1
# slime/observability/logging_utils.py imports wandb unconditionally; keep Ray
# actors from blocking on a wandb login during benchmarks (user can override).
export WANDB_MODE="\${WANDB_MODE:-disabled}"
export VCOMM_OUT_DIR=${OUT_DIR}
export LD_LIBRARY_PATH=/opt/vcomm/lib:${CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}
export PATH=/opt/vcomm/bin:${PY_BIN_DIR}:${CUDA_HOME}/bin:\${PATH}
EOF

if [ -n "${IB_HCA_SPEC}" ]; then
  echo "export NCCL_IB_HCA=\"${IB_HCA_SPEC}\"" >> /etc/profile.d/vcomm.sh
fi
if [ -n "${NVSHMEM_HCAS}" ]; then
  echo "export NVSHMEM_HCA_LIST=\"${NVSHMEM_HCAS}\"" >> /etc/profile.d/vcomm.sh
fi
if [ -n "${NODE_TAG}" ]; then
  echo "export PS1=\"[Node-${NODE_TAG} ${MY_IP}] \\w# \"" >> /etc/profile.d/vcomm.sh
else
  echo "export PS1=\"[H20 ${MY_IP}] \\w# \"" >> /etc/profile.d/vcomm.sh
fi

grep -q "/etc/profile.d/vcomm.sh" ~/.bashrc 2>/dev/null || echo "source /etc/profile.d/vcomm.sh" >> ~/.bashrc
# shellcheck source=/dev/null
source /etc/profile.d/vcomm.sh

# HARD dependency preflight (was a soft "[INFO] deep_ep: not installed" before).
# Installs wandb and builds/imports real DeepEP on THIS node; fails the setup
# instead of falsely printing "100% ready!" when a Ray worker would die later.
bash "${SCRIPT_DIR}/ensure_runtime_deps.sh"

if [ "${WITH_BASELINES}" = "1" ]; then
  echo "=== [Optional] Building Upstream NCCL 2.32.7 + Ant AMem -> /opt/vcomm_baselines ==="
  CUDA_HOME="${CUDA_HOME}" GPU_ARCH=sm_90 bash "${REPO_ROOT}/scripts/h20_32gpu/build_optional_baselines.sh"
fi

echo "=== [6/6] Running Final Verification (vcomm-doctor + PyTorch/vLLM/DeepEP 8x H20 Check) ==="
vcomm-doctor
python3 -c '
import torch
print("Torch:", torch.__version__, "| CUDA_avail:", torch.cuda.is_available(), "| GPUs:", torch.cuda.device_count())
for pkg in ("vllm", "mooncake"):
    try:
        m = __import__(pkg)
        print(f"  [OK] {pkg}:", getattr(m, "__version__", getattr(m, "__file__", "loaded")))
    except Exception as e:
        print(f"  [OPTIONAL] {pkg}: {e}")
# HARD requirements: slime imports wandb unconditionally; eval imports deep_ep.
import wandb, deep_ep
bufs = [n for n in ("Buffer", "ElasticBuffer", "EPBuffer", "BucketBuffer") if hasattr(deep_ep, n)]
assert bufs, "deep_ep exposes no buffer class: " + str(deep_ep.__file__)
print("  [OK] wandb:", wandb.__version__, "| deep_ep:", deep_ep.__file__, "| buffers:", bufs)
'
echo "=== [DONE] Container on ${MY_IP} (${SOCK_IF}, HCAs=${IB_HCA_SPEC:-auto}) is 100% ready! ==="
