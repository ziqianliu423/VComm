#!/usr/bin/env bash
# ==============================================================================
# One-Click In-Container Environment Setup for Tencent 4x8 H20 (TENCENT64) Nodes
#
# Run inside `slimerl/slime:latest-cu129` container on EACH of the 4 H20 nodes:
#   bash scripts/h20_32gpu/setup_tencent_h20_node.sh [--with-baselines]
#
# What it configures (zero files left dirty inside the VComm git repo):
#   1. Configures Tencent internal GitHub mirror (`https://mirrors.tencent.com/github.com/`)
#   2. Ensures `/root/slime` is present and registered via `00_slime.pth`
#   3. Cleanly builds & installs VComm (`libvcomm_pool.so`, `VComm-NCCL 2.32.7`,
#      `libvcomm_pg_hook.so`, `libvcomm_symm_ep.so`) into `/opt/vcomm`
#   4. Writes `/etc/profile.d/vcomm.sh` with H20 8-Rail RoCEv2 (`mlx5_bond_1..8`,
#      `GID=3`, `TC=160`, `NCCL_NET_PLUGIN=none`) and external `VCOMM_OUT_DIR`
#   5. Optionally builds `Upstream NCCL 2.32.7` + `Ant AMem` into `/opt/vcomm_baselines`
#   6. Verifies `vcomm-doctor`, 8x H20 CUDA visibility, RDMA NICs, and `ulimit -l`
# ==============================================================================

set -euo pipefail

WITH_BASELINES=0
NODE_TAG=""
for arg in "$@"; do
  case "${arg}" in
    --with-baselines) WITH_BASELINES=1 ;;
    --node-rank=*)    NODE_TAG="${arg#*=}" ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"

echo "=== [1/6] Configuring Tencent GitHub Mirror & External Output Directory ==="
git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/"
mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

echo "=== [2/6] Checking GPU, InfiniBand/RoCE Devices & Locked Memory Limit ==="
nvidia-smi -L | head -n 8
ls /dev/infiniband/uverbs* >/dev/null
ulimit -l unlimited 2>/dev/null || true
echo "  memlock ulimit: $(ulimit -l)"

echo "=== [3/6] Ensuring THUDM/slime is Installed & Registered in Python ==="
SLIME_RPG="$(find /sgl-workspace /root /opt /workspace -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
if [ -n "${SLIME_RPG}" ]; then
  SLIME_ROOT="$(cd "$(dirname "${SLIME_RPG}")/../.." && pwd)"
  [ -e /root/slime ] || ln -s "${SLIME_ROOT}" /root/slime
else
  rm -rf /root/slime
  git clone --depth 1 https://github.com/THUDM/slime.git /root/slime
  SLIME_ROOT="/root/slime"
fi
PY_DIST="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "${SLIME_ROOT}" > "${PY_DIST}/00_slime.pth"
echo "  [OK] Registered ${SLIME_ROOT} -> ${PY_DIST}/00_slime.pth"

echo "=== [4/6] Building & Installing VComm-Slime (Hopper sm_90) -> /opt/vcomm ==="
cd "${REPO_ROOT}"
rm -rf vcomm_pool/build python/vcomm/lib vcomm_nccl/build/lib/libvcomm_pool.so /opt/vcomm/lib/libvcomm_pool.so
make -C vcomm_pool all GPU_ARCH=sm_90
mkdir -p vcomm_nccl/build/lib
cp -f vcomm_pool/build/libvcomm_pool.so vcomm_nccl/build/lib/libvcomm_pool.so

GPU_ARCH=sm_90 \
PREFIX_DIR=/opt/vcomm \
REPLACE_SYSTEM_NCCL=1 \
CLEAN_BUILD_OBJS=1 \
JOBS="$(nproc 2>/dev/null || echo 32)" \
  bash "${REPO_ROOT}/scripts/install_vcomm_slime.sh"

echo "=== [5/6] Writing /etc/profile.d/vcomm.sh (H20 8-Rail RoCEv2 + VComm Env) ==="
MY_IP="$(ip -4 -o addr show bond1 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || hostname -I | awk '{print $1}')"
SOCK_IF="bond1"
if ! ip link show bond1 >/dev/null 2>&1; then
  SOCK_IF="$(ip -4 -o addr show | awk -v ip="${MY_IP}" '$4 ~ ip {print $2; exit}')"
fi

# Auto-detect bonded RoCEv2 data-plane HCAs (exclude mlx5_bond_0 management bond)
BOND_HCAS="$(for d in /sys/class/infiniband/mlx5_bond_*; do
  [ -d "$d" ] || continue
  b="$(basename "$d")"
  [ "$b" = "mlx5_bond_0" ] && continue
  if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
    echo "$b"
  fi
done | sort -V | paste -sd, -)"
IB_HCA_SPEC="${BOND_HCAS:+=}${BOND_HCAS}"

cat > /etc/profile.d/vcomm.sh <<EOF
export VCOMM_HOME=/opt/vcomm
export VCOMM_LIB_DIR=/opt/vcomm/lib
export VCOMM_PG_HOOK_LIB=/opt/vcomm/lib/libvcomm_pg_hook.so
export VCOMM_NCCL_LIB=/opt/vcomm/lib/libnccl.so.2.32.7
export VCOMM_SYMM_EP_LIB=/opt/vcomm/lib/libvcomm_symm_ep.so
export VCOMM_ENABLE_OFFLOAD=1
export VCOMM_AUTOLOAD=1
export VCOMM_POOL_ENABLE_OFFLOAD=1
export VCOMM_POOL_OPT_CTRL_COMPACT=1
export VCOMM_POOL_STATEFUL_RESIDENT_MB=0
export VCOMM_POOL_OPT_SUPERSLAB=1
export VCOMM_POOL_OPT_UMBRELLA=1
export VCOMM_POOL_OPT_BATCH=1
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_SOCKET_IFNAME=${SOCK_IF}
export GLOO_SOCKET_IFNAME=${SOCK_IF}
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=160
export NCCL_IB_QPS_PER_CONNECTION=4
export PYTHONDONTWRITEBYTECODE=1
export VCOMM_OUT_DIR=${OUT_DIR}
export LD_LIBRARY_PATH=/opt/vcomm/lib:\${LD_LIBRARY_PATH:-}
export PATH=/opt/vcomm/bin:\${PATH}
EOF

if [ -n "${IB_HCA_SPEC}" ]; then
  echo "export NCCL_IB_HCA=\"${IB_HCA_SPEC}\"" >> /etc/profile.d/vcomm.sh
fi
if [ -n "${NODE_TAG}" ]; then
  echo "export PS1=\"[Node-${NODE_TAG} ${MY_IP}] \\w# \"" >> /etc/profile.d/vcomm.sh
else
  echo "export PS1=\"[H20 ${MY_IP}] \\w# \"" >> /etc/profile.d/vcomm.sh
fi

grep -q "/etc/profile.d/vcomm.sh" ~/.bashrc 2>/dev/null || echo "source /etc/profile.d/vcomm.sh" >> ~/.bashrc
# shellcheck source=/dev/null
source /etc/profile.d/vcomm.sh

if [ "${WITH_BASELINES}" = "1" ]; then
  echo "=== [Optional] Building Upstream NCCL 2.32.7 + Ant AMem -> /opt/vcomm_baselines ==="
  GPU_ARCH=sm_90 bash "${REPO_ROOT}/scripts/h20_32gpu/build_optional_baselines.sh"
fi

echo "=== [6/6] Running Final Verification (vcomm-doctor + PyTorch 8x H20 Check) ==="
vcomm-doctor
python3 -c "import torch; print('Torch:', torch.__version__, 'CUDA_avail:', torch.cuda.is_available(), 'GPUs:', torch.cuda.device_count())"
echo "=== [DONE] Node ${MY_IP} (${SOCK_IF}, HCAs=${IB_HCA_SPEC:-auto}) is 100% ready! ==="
