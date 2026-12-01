#!/usr/bin/env bash
# ==============================================================================
# Zero-Lookup 2-Node (16-GPU) Real THUDM/slime + Real DeepEP + VComm RL Launcher
# (`auto_slime_rl.sh`)
#
# Tests the REAL THUDM/slime Ray RL framework with ZERO pretrained model weights,
# exercising EVERY VComm subsystem simultaneously:
#   - Real THUDM/slime (`RayTrainGroup` + `TrainRayActor` + `reloadable_process_group`)
#   - NCCL Intra-Node NVLink P2P (`TP=4`) + Cross-Node 8-Rail RoCEv2 RDMA (`PP=2`, `DP`, `WORLD`)
#   - Real DeepEP (`ElasticBuffer` V2 or `Buffer` V1 NVLink IPC + RDMA) Forward & Backward
#   - Excluded Cross-Role Weight-Sync Broadcast (`exclude_new_comms_scope`) while Train asleep
#   - Pre-captured DeepEP + NCCL CUDA Graph zero-recapture replay (`GraphErr == 0.0`)
#   - Real Colocated RL (GRPO) Train <-> Rollout KV-Cache HBM reclamation
#
# Usage:
#   - On Master machine (Node 0):
#       bash scripts/h20_32gpu/auto_slime_rl.sh master 2 [auto|elastic|v1_hybrid|v1_ll]
#     Auto-installs VComm + THUDM/slime, starts Ray Head, prints the exact 1-line
#     command (with IP pre-filled!) to paste on Worker node(s), waits for all GPUs,
#     and runs the full Slime + DeepEP + VComm RL E2E verification!
#
#   - On Worker machine(s), paste the 1-line command printed by Master:
#       bash scripts/h20_32gpu/auto_slime_rl.sh worker <MASTER_IP>
# ==============================================================================

set -euo pipefail

ROLE="${1:-master}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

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

detect_roce_bond_list() {
  for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      echo "$b"
    fi
  done | sort -V
}

MY_IP="$(detect_local_ip)"
SOCK_IF="$(detect_sock_if "${MY_IP}")"
BOND_LIST="$(detect_roce_bond_list || true)"
ROCE_HCAS=""
NVSHMEM_HCAS=""
if [ -n "${BOND_LIST}" ]; then
  ROCE_HCAS="=$(echo "${BOND_LIST}" | paste -sd, -)"
  NVSHMEM_HCAS="$(echo "${BOND_LIST}" | awk '{printf "%s%s:1", (NR>1?",":""), $1}')"
fi

GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
[ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
RAY_PORT="${RAY_HEAD_PORT:-6389}"
OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

if [ "${ROLE}" = "master" ]; then
  NUM_NODES="${2:-2}"
  DEEPEP_BACKEND="${3:-v1_hybrid}"   # v1_hybrid | v1_ll | auto | elastic
  STEPS="${4:-3}"
  NODE_TAG="0"
elif [ "${ROLE}" = "worker" ]; then
  MASTER_IP="${2:?Usage: auto_slime_rl.sh worker <MASTER_IP>}"
  NODE_TAG="${3:-1}"
else
  echo "[ERROR] Unknown role '${ROLE}'. Use 'master' or 'worker'." >&2
  exit 1
fi

if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/"
fi

# 0. Automatically release any leftover GPU compute & Ray/Torch processes before starting
echo "=== [0/4] 自动清理残留 GPU / Ray / Torch 进程 (Node-${NODE_TAG}: ${MY_IP}) ==="
ray stop --force >/dev/null 2>&1 || true
for kp in $(pgrep -f "RealSlimeDeepEP2NodeActor|eval_slime_deepep|bench_nccl_deepep_vcomm\.py|test_real_deepep|torchrun|gcs_server|raylet|plasma_store" 2>/dev/null || true); do
  [ "${kp}" = "$$" ] && continue
  [ "${kp}" = "${PPID:-0}" ] && continue
  kill -9 "${kp}" 2>/dev/null || true
done
GPU_PIDS="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u || true)"
if [ -n "${GPU_PIDS}" ]; then
  echo "  [CLEAN] 发现残留 GPU 进程，强制释放: $(echo "${GPU_PIDS}" | tr '\n' ' ')"
  for gp in ${GPU_PIDS}; do
    [ "${gp}" = "$$" ] && continue
    [ "${gp}" = "${PPID:-0}" ] && continue
    kill -9 "${gp}" 2>/dev/null || true
  done
  sleep 2
fi

# 1. Ensure VComm is installed & synced with ALL latest C++ / Python fixes
if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || [ ! -f /etc/profile.d/vcomm.sh ] || \
   [ "${REPO_ROOT}/vcomm_nccl/src/dev_runtime.cc" -nt /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
  echo "=== [1/4] VComm 未安装或 VComm-NCCL 有更新，自动完整编译安装 (Node-${NODE_TAG}: ${MY_IP}) ==="
  bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime --node-rank="${NODE_TAG}"
else
  echo "=== [1/4] VComm 已就绪 (Node-${NODE_TAG}: ${MY_IP})，同步最新 Python/Pool/Hook/评测脚本到 /opt/vcomm ==="
  CUDA_HOME_CUR="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${CUDA_HOME_CUR}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then CUDA_HOME_CUR="${cand}"; break; fi
    done
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ "${REPO_ROOT}/vcomm_pool/src/vcomm_pool.cpp" -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     ! strings /opt/vcomm/lib/libvcomm_pool.so 2>/dev/null | grep -q "UMR CQE error"; then
    echo "  [REBUILD] 检测到 vcomm_pool.cpp 有更新，快速增量编译 libvcomm_pool.so ..."
    make -C "${REPO_ROOT}/vcomm_pool" build/libvcomm_pool.so CUDA_HOME="${CUDA_HOME_CUR}"
    mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/lib/libvcomm_pool.so
    cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
    PY_NCCL_DIR="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
    if [ -n "${PY_NCCL_DIR}" ] && [ -d "${PY_NCCL_DIR}" ]; then
      cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${PY_NCCL_DIR}/libvcomm_pool.so"
    fi
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     [ "${REPO_ROOT}/python/vcomm/csrc/vcomm_pg_hook.cpp" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_tms_enter_disable; then
    echo "  [REBUILD] 检测到 vcomm_pg_hook.cpp 有更新，快速增量编译 libvcomm_pg_hook.so + libvcomm_symm_ep.so ..."
    mkdir -p "${REPO_ROOT}/python/vcomm/lib" /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${CUDA_HOME_CUR}" || true
    make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${CUDA_HOME_CUR}" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/lib/libvcomm_symm_ep.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so
  fi
  cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
  cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${REPO_ROOT}/scripts/h20_32gpu/"*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
  cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py "${REPO_ROOT}/benchmarks/h20_32gpu/"*.cu /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true
fi

# 2. Ensure THUDM/slime + Ray (+ optional torch_memory_saver) are ready on this node
echo "=== [2/4] 检查并配置 THUDM/slime + Ray + DeepEP 运行环境 ==="
SLIME_RPG="$(find /root /sgl-workspace /opt /workspace -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
if [ -z "${SLIME_RPG}" ]; then
  echo "  Cloning THUDM/slime -> /root/slime (via Tencent GitHub mirror) ..."
  rm -rf /root/slime
  git clone --depth 1 https://github.com/THUDM/slime.git /root/slime
  SLIME_RPG="/root/slime/slime/utils/reloadable_process_group.py"
fi
SLIME_ROOT="$(cd "$(dirname "${SLIME_RPG}")/../.." && pwd)"
[ -e /root/slime ] || ln -s "${SLIME_ROOT}" /root/slime

PY_SITE="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
echo "${SLIME_ROOT}" > "${PY_SITE}/00_slime.pth"
echo "  [OK] THUDM/slime registered: ${SLIME_ROOT} -> ${PY_SITE}/00_slime.pth"

# Inject VComm early hook into slime/__init__.py (idempotent, ensures Ray workers auto-hook)
if [ -f "${SLIME_ROOT}/slime/__init__.py" ] && ! grep -q "vcomm.slime_integration" "${SLIME_ROOT}/slime/__init__.py"; then
  python3 - "${SLIME_ROOT}/slime/__init__.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
hook = (
    "try:\n"
    "    import os as _vos\n"
    "    if _vos.environ.get('VCOMM_AUTOLOAD', '1') != '0':\n"
    "        import vcomm.slime_integration as _vsi\n"
    "        _vsi.auto_activate()\n"
    "except Exception:\n"
    "    pass\n\n"
)
p.write_text(hook + src)
PY
  echo "  [OK] Injected VComm early hook into ${SLIME_ROOT}/slime/__init__.py"
fi

# Verify Ray (never touch PyTorch!)
if ! python3 -c "import ray" >/dev/null 2>&1; then
  echo "  Installing ray via Tencent PyPI mirror (without modifying torch) ..."
  python3 -m pip install -q -i https://mirrors.tencent.com/pypi/simple "ray[default]" || true
fi

# Optional: try installing lightweight torch_memory_saver if absent (gracefully falls back to CPU offloader if unavailable)
if ! python3 -c "import torch_memory_saver" >/dev/null 2>&1; then
  echo "  [INFO] torch_memory_saver 未预装，尝试轻量安装（若无匹配 wheel 将自动回退 Pinned-CPU Offloader）..."
  python3 -m pip install -q --no-deps -i https://mirrors.tencent.com/pypi/simple torch_memory_saver 2>/dev/null || true
fi

# 3. Load & export full VComm + H20 8-Rail RoCEv2 + NVSHMEM + DeepEP V2 env vars BEFORE sanity check & Ray
echo "=== [3/4] 加载 VComm + H20 RoCEv2 + DeepEP 环境变量并自检 ==="
# shellcheck source=/dev/null
source /etc/profile.d/vcomm.sh
export PYTHONDONTWRITEBYTECODE=1
export VCOMM_OUT_DIR="${OUT_DIR}"
export VCOMM_ENABLE_OFFLOAD=1
export VCOMM_AUTOLOAD=1
export VCOMM_POOL_ENABLE_OFFLOAD=1
export VCOMM_POOL_OPT_CTRL_COMPACT=1
export VCOMM_POOL_STATEFUL_RESIDENT_MB=0
export VCOMM_POOL_OPT_SUPERSLAB=1
export VCOMM_POOL_OPT_UMBRELLA=1
export VCOMM_POOL_OPT_BATCH=1
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export EP_NCCL_ROOT_DIR=/opt/vcomm
export EP_SUPPRESS_NCCL_CHECK=1
export WANDB_MODE="${WANDB_MODE:-disabled}"
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_SOCKET_IFNAME="${SOCK_IF}"
export GLOO_SOCKET_IFNAME="${SOCK_IF}"
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=160
export NCCL_IB_QPS_PER_CONNECTION=4
export NVSHMEM_IB_GID_INDEX=3
export NVSHMEM_IB_ENABLE_IBGDA=1
export NVSHMEM_IB_TRAFFIC_CLASS=160
export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="${SOCK_IF}"
if [ -n "${ROCE_HCAS}" ]; then
  export NCCL_IB_HCA="${ROCE_HCAS}"
fi
if [ -n "${NVSHMEM_HCAS}" ]; then
  export NVSHMEM_HCA_LIST="${NVSHMEM_HCAS}"
fi
ulimit -l unlimited 2>/dev/null || true

# HARD dependency preflight: install wandb + build/verify real DeepEP on THIS
# node before Ray workers are created (previously only a soft sanity import).
bash "${SCRIPT_DIR}/ensure_runtime_deps.sh"

# Quick sanity check of Slime + DeepEP + Ray imports (with full VComm env loaded)
python3 - <<'PY'
import ray, deep_ep
from slime.ray.actor_group import RayTrainGroup
from slime.ray.train_actor import TrainRayActor
import slime.utils.reloadable_process_group as rpg
tms_ok = False
try:
    import torch_memory_saver  # noqa: F401
    tms_ok = True
except Exception:
    pass
ep_cls = [x for x in ("Buffer", "ElasticBuffer") if hasattr(deep_ep, x)]
print(f"  [OK] Ray={ray.__version__} | DeepEP={ep_cls} | Slime=ready (vcomm_patched={getattr(rpg, '_vcomm_patched', False)}) | TMS={tms_ok}")
PY

# Clean up stale Ray daemons so workers inherit fresh VComm/RoCEv2 env vars
ray stop --force >/dev/null 2>&1 || true
sleep 1

# ==============================================================================
# WORKER MODE
# ==============================================================================
if [ "${ROLE}" = "worker" ]; then
  echo "=== [4/4] 从节点 (${MY_IP}, ${GPUS_PER_NODE} GPUs) 加入 Ray 集群 ${MASTER_IP}:${RAY_PORT} ==="
  ray start --address="${MASTER_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
    --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats
  echo "========================================================================"
  echo ">>> [OK] 从节点 ${MY_IP} (${GPUS_PER_NODE} GPUs) 已成功加入 Ray 集群 ${MASTER_IP}:${RAY_PORT}！"
  echo ">>> 主节点会自动拉起 THUDM/slime + DeepEP + VComm RL 测试，本机不用再敲任何命令！"
  echo "========================================================================"
  exit 0
fi

# ==============================================================================
# MASTER MODE
# ==============================================================================
export MASTER_IP="${MY_IP}"
EXPECTED_GPUS=$(( NUM_NODES * GPUS_PER_NODE ))

echo "=== [4/4] 启动主节点 Ray Head (${MASTER_IP}:${RAY_PORT}, ${GPUS_PER_NODE} GPUs) ==="
ray start --head --node-ip-address="${MASTER_IP}" --port="${RAY_PORT}" \
  --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats

echo ""
echo "========================================================================"
echo ">>> 主节点 Ray Head 已就绪！本机主节点 IP: ${MASTER_IP} (共 ${NUM_NODES} 台机器 = ${EXPECTED_GPUS} 卡)"
echo ">>> 请去另外 $((NUM_NODES - 1)) 台从节点的容器里，整行复制粘贴下面这条命令："
echo "------------------------------------------------------------------------"
echo "([ -d /root/workspace/VComm ] && cd /root/workspace/VComm || (mkdir -p /root/workspace && cd /root/workspace && git clone https://github.com/ziqianliu423/VComm.git && cd VComm)) && git fetch origin main && git reset --hard origin/main && RAY_HEAD_PORT=${RAY_PORT} bash scripts/h20_32gpu/auto_slime_rl.sh worker ${MASTER_IP}"
echo "========================================================================"
echo ">>> 等待所有 ${EXPECTED_GPUS} 张 H20 GPU 加入 Ray 集群..."

python3 - "${EXPECTED_GPUS}" <<'PY'
import sys, time, ray
target = int(sys.argv[1])
ray.init(address="auto", ignore_reinit_error=True)
last_cur = -1
while True:
    cur = int(ray.cluster_resources().get("GPU", 0))
    if cur != last_cur:
        print(f"  [Ray Cluster] GPUs online: {cur}/{target}", flush=True)
        last_cur = cur
    if cur >= target:
        break
    time.sleep(2.0)
print(f"  [OK] 全部 {cur}/{target} 张 H20 GPU 已在线，开始执行 THUDM/slime + DeepEP + VComm RL 测试！", flush=True)
PY

CSV_OUT="${OUT_DIR}/results/slime_deepep_rl_${NUM_NODES}n${EXPECTED_GPUS}g.csv"
python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_slime_deepep_rl_2node.py" \
  --ray-address="auto" \
  --master-ip="${MASTER_IP}" \
  --num-nodes="${NUM_NODES}" \
  --gpus-per-node="${GPUS_PER_NODE}" \
  --deepep-backend="${DEEPEP_BACKEND}" \
  --profile="${RL_PROFILE:-auto}" \
  --nvl-mb="${NVL_MB:-0}" \
  --rdma-mb="${RDMA_MB:-0}" \
  --steps="${STEPS}" \
  --rollout-gpu-util="${ROLLOUT_GPU_UTIL:-0.90}" \
  --rollout-runtime-mb="${ROLLOUT_RUNTIME_MB:-0}" \
  --rollout-ctx-len="${ROLLOUT_CTX_LEN:-16384}" \
  --trajectories-per-gpu="${TRAJECTORIES_PER_GPU:-16}" \
  --out-csv="${CSV_OUT}"

echo ""
echo "========================================================================"
echo ">>> THUDM/slime + DeepEP + VComm 2 机 RL 测试完成！CSV 汇总 (${CSV_OUT})："
echo "========================================================================"
cat "${CSV_OUT}" 2>/dev/null || true
