#!/usr/bin/env bash
# ==============================================================================
# One-Command H20 VComm Resume 5-Stage Microsecond Breakdown Launcher
#
# Collects the exact real VComm K=1 (and optional K=1,2,4,8) Resume breakdown
# data to replace the placeholder VComm bars in `fig_resume_breakdown_k1.pdf`:
#   - Stage 1  (R1)  : Local SuperSlab VMM + Compact Ctrl + Umbrella MR + NVLS
#   - Stage 2+3(R2_3): Intra-Node DomainSlab AllGather
#   - Stage 4a (R4a) : Parallel Per-Peer-PID UDS GetFd RPCs
#   - Stage 4b (R4b) : Peer SuperSlab cuMemImport + Map (exact count, avg, max)
#   - Stage 5  (R5)  : Final Global Barrier (0xCAFE) Straggler Wait
#
# Usage on Master Node 0:
#   # 2x8 H20 (16 GPUs, default — auto-runs both Upstream NCCL 2.32.7 & VComm apples-to-apples!):
#   bash scripts/h20_32gpu/run_vcomm_resume_breakdown.sh
#
#   # 4x8 H20 (32 GPUs):
#   bash scripts/h20_32gpu/run_vcomm_resume_breakdown.sh 4
#
#   # Also collect VComm K=1,2,4,8 scaling on 2x8 (16 GPUs):
#   bash scripts/h20_32gpu/run_vcomm_resume_breakdown.sh 2 --k-list 1,2,4,8
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Support convenient positional shorthand: `bash run_vcomm_resume_breakdown.sh 4`
NUM_NODES_ARG=""
EXTRA_ARGS=()
if [ $# -ge 1 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
  NUM_NODES_ARG="$1"
  shift
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --num-nodes)
      NUM_NODES_ARG="${2:?--num-nodes requires an integer}"
      shift 2
      ;;
    --num-nodes=*)
      NUM_NODES_ARG="${1#*=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

export NUM_NODES="${NUM_NODES_ARG:-${NUM_NODES:-2}}"

detect_local_ip() {
  local ip=""
  for ifc in bond1 bond0 eth0 eth1 eno1; do
    ip="$(ip -4 -o addr show dev "${ifc}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || true)"
    if [ -n "${ip}" ] && [[ "${ip}" != 127.* ]] && [[ "${ip}" != 172.17.* ]]; then
      echo "${ip}"
      return 0
    fi
  done
  ip="$(ip -4 -o addr show scope global 2>/dev/null | awk '$2 !~ /^(docker|lo|virbr|veth|br-)/ {print $4}' | cut -d/ -f1 | head -n 1 || true)"
  echo "${ip:-127.0.0.1}"
}

detect_sock_if() {
  local target_ip="$1"
  local ifc=""
  ifc="$(ip -4 -o addr show 2>/dev/null | awk -v ip="${target_ip}" '$4 ~ ip {print $2; exit}' || true)"
  echo "${ifc:-bond1}"
}

detect_roce_hcas() {
  local bonds=""
  bonds="$(for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      echo "$b"
    fi
  done | sort -V | paste -sd, -)"
  if [ -n "${bonds}" ]; then
    echo "=${bonds}"
  else
    echo ""
  fi
}

export MASTER_IP="${MASTER_IP:-$(detect_local_ip)}"
SOCK_IF="$(detect_sock_if "${MASTER_IP}")"
ROCE_HCAS="$(detect_roce_hcas)"
export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${VCOMM_OUT_DIR}/results" "${VCOMM_OUT_DIR}/logs" "${VCOMM_OUT_DIR}/figures"

# Load /etc/profile.d/vcomm.sh if present
if [ -f /etc/profile.d/vcomm.sh ]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/vcomm.sh
fi
export PYTHONDONTWRITEBYTECODE=1
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${SOCK_IF}}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${SOCK_IF}}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export NCCL_IB_TC="${NCCL_IB_TC:-160}"
export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
if [ -n "${ROCE_HCAS}" ] && [ -z "${NCCL_IB_HCA:-}" ]; then
  export NCCL_IB_HCA="${ROCE_HCAS}"
fi
ulimit -l unlimited 2>/dev/null || true

pkill -f '[z]ero_ssh_coordinator.py' 2>/dev/null || true
sleep 1

echo "========================================================================"
echo ">>> VComm Resume 5-Stage Breakdown Test (NUM_NODES=${NUM_NODES}, MASTER_IP=${MASTER_IP})"
if [ "${NUM_NODES}" -gt 1 ]; then
  echo ">>> 若从节点尚未运行 worker，请在其余 $((NUM_NODES - 1)) 台节点分别执行："
  for ((r = 1; r < NUM_NODES; r++)); do
    echo "【从节点 ${r}】:"
    echo "  git config --global url.\"https://mirrors.tencent.com/github.com/\".insteadOf \"https://github.com/\" && mkdir -p /root/workspace && cd /root/workspace && ([ -d VComm ] || git clone https://github.com/ziqianliu423/VComm.git) && cd VComm && git fetch origin main && git reset --hard origin/main && bash scripts/h20_32gpu/auto_cluster.sh worker ${MASTER_IP} ${r}"
  done
  echo ">>> (如果从节点已经连着 start_worker.sh，本脚本会自动 Zero-SSH 拉取最新代码并重编)"
fi
echo "========================================================================"

# Step 1: Sync latest git code to workers (if NUM_NODES > 1)
if [ "${NUM_NODES}" -gt 1 ]; then
  echo "=== [1/2] Syncing latest git main to Worker Nodes 1..$((NUM_NODES - 1)) via Zero-SSH ==="
  python3 - <<'PY'
import os, sys
sys.path.insert(0, "scripts/h20_32gpu")
from zero_ssh_coordinator import ClusterController

n_nodes = int(os.environ.get("NUM_NODES", "4"))
ctrl = ClusterController(
    master_ip=os.environ["MASTER_IP"],
    ctrl_port=int(os.environ.get("MASTER_CTRL_PORT", "29600")),
    num_nodes=n_nodes,
)
ctrl.start_and_wait_for_workers(start_local_rank0=True)
sync_cmd = (
    "pkill -9 -f '[v]comm_nccl_e2e_bench' 2>/dev/null || true; "
    "git config --global url.'https://mirrors.tencent.com/github.com/'.insteadOf 'https://github.com/'; "
    "git fetch origin main && git reset --hard origin/main"
)
res = ctrl.run_single_per_node(range(1, n_nodes), ["bash", "-lc", sync_cmd], cwd=os.getcwd(), label="git_sync_workers")
for nr, r in sorted(res.items()):
    print(f"  [Node {nr} git sync] rc={r['rc']} {r['stderr'].strip()}")
    if r["rc"] != 0:
        ctrl.shutdown_all()
        sys.exit(r["rc"])
ctrl.shutdown_all()
PY
  sleep 2
fi

# Step 2: Run VComm Resume 5-Stage Breakdown (auto-builds VCOMM_RESUME_PROF if needed)
echo "=== [2/2] Running VComm Resume 5-Stage Microsecond Breakdown ==="
exec python3 "${SCRIPT_DIR}/run_vcomm_resume_breakdown.py" \
  --master-ip "${MASTER_IP}" \
  --num-nodes "${NUM_NODES}" \
  --out-dir "${VCOMM_OUT_DIR}" \
  "${EXTRA_ARGS[@]}"
