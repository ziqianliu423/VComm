#!/usr/bin/env bash
# One-command 4-Group Comparison (Ant_AMem vs VComm across P2P / NCCL RDMA / SymmEP / Full MoE Stack).
# Automatically syncs latest git pull to Worker Nodes 1..3 via Zero-SSH, then runs all 4 groups!

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

DEFAULT_MASTER_IP="$(ip -4 -o addr show bond1 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n 1 || true)"
export MASTER_IP="${MASTER_IP:-${DEFAULT_MASTER_IP:-28.58.243.48}}"
export PYTHONDONTWRITEBYTECODE=1
export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${VCOMM_OUT_DIR}/results" "${VCOMM_OUT_DIR}/logs"

# Migrate any previously generated files out of VComm repo so git tree stays 100% clean
if [ -d "${REPO_ROOT}/results/h20_32gpu" ]; then
  cp -rf "${REPO_ROOT}/results/h20_32gpu/"* "${VCOMM_OUT_DIR}/results/" 2>/dev/null || true
  rm -rf "${REPO_ROOT}/results/h20_32gpu"
fi
if [ -d "${REPO_ROOT}/logs/h20_32gpu" ]; then
  cp -rf "${REPO_ROOT}/logs/h20_32gpu/"* "${VCOMM_OUT_DIR}/logs/" 2>/dev/null || true
  rm -rf "${REPO_ROOT}/logs"
fi
rm -f "${REPO_ROOT}/benchmarks/h20_32gpu/eval_sec6_checks" 2>/dev/null || true

# Sync latest repo files onto /opt/vcomm locally on Node 0
cp -f python/vcomm/nccl_hook.py /opt/vcomm/python/vcomm/nccl_hook.py 2>/dev/null || true
cp -f scripts/h20_32gpu/*.py scripts/h20_32gpu/*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
cp -f benchmarks/h20_32gpu/*.py benchmarks/h20_32gpu/*.cu /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true

echo "=== [1/2] Auto-syncing latest git pull to Worker Nodes 1..3 (Zero-SSH) ==="
python3 - <<'PY'
import os, sys
sys.path.insert(0, "scripts/h20_32gpu")
from zero_ssh_coordinator import ClusterController

ctrl = ClusterController(
    master_ip=os.environ.get("MASTER_IP", "28.58.243.48"),
    ctrl_port=int(os.environ.get("MASTER_CTRL_PORT", "29600")),
    num_nodes=int(os.environ.get("NUM_NODES", "4")),
)
ctrl.start_and_wait_for_workers(start_local_rank0=True)
sync_cmd = (
    "pkill -9 -f '[e]val_subeval|[e]val_amem' 2>/dev/null || true; "
    "rm -rf /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true; "
    "rm -rf results/h20_32gpu logs benchmarks/h20_32gpu/eval_sec6_checks 2>/dev/null || true; "
    "git fetch origin main && git reset --hard origin/main && "
    "cp -f python/vcomm/nccl_hook.py /opt/vcomm/python/vcomm/nccl_hook.py && "
    "cp -f scripts/h20_32gpu/*.py scripts/h20_32gpu/*.sh /opt/vcomm/scripts/h20_32gpu/ && "
    "cp -f benchmarks/h20_32gpu/*.py benchmarks/h20_32gpu/*.cu /opt/vcomm/benchmarks/h20_32gpu/"
)
n_nodes = int(os.environ.get("NUM_NODES", "4"))
if n_nodes > 1:
    res = ctrl.run_single_per_node(range(1, n_nodes), ["bash", "-lc", sync_cmd], cwd=os.getcwd(), label="git_pull_workers")
    for nr, r in sorted(res.items()):
        print(f"  [Node {nr} git pull] rc={r['rc']} {r['stderr']}")
ctrl.shutdown_all()
PY

sleep 2
echo "=== [2/2] Running 4-Group Ant_AMem vs VComm Evaluation ==="
exec python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" "$@"
