#!/usr/bin/env bash
# ==============================================================================
# Zero-Lookup Fully Automated Multi-Node Launcher (`auto_cluster.sh`)
#
# Eliminates ALL manual IP lookups, env exports, and setup checks:
#   - On Master machine (Node 0), run:
#       bash scripts/h20_32gpu/auto_cluster.sh master 2
#     It auto-installs VComm if needed, auto-detects its own IP, prints the exact
#     1-line command (with IP pre-filled!) to paste on Worker node(s), waits for
#     connection, and automatically runs `sec6` + `4-group comparison`!
#
#   - On Worker machine(s), just paste the 1-line command printed by Master:
#       bash scripts/h20_32gpu/auto_cluster.sh worker <MASTER_IP> <NODE_RANK>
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

MY_IP="$(detect_local_ip)"
SOCK_IF="$(detect_sock_if "${MY_IP}")"
ROCE_HCAS="$(detect_roce_hcas)"
OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

if [ "${ROLE}" = "master" ]; then
  NUM_NODES="${2:-2}"
  SUITE_MODE="${3:-fast}"   # fast = sec6 + 4groups; full = sec6 + 4groups + subeval2 + subeval3 + subeval4
  NODE_TAG="0"
elif [ "${ROLE}" = "worker" ]; then
  MASTER_IP="${2:?Usage: auto_cluster.sh worker <MASTER_IP> [NODE_RANK]}"
  NODE_RANK="${3:-1}"
  NODE_TAG="${NODE_RANK}"
else
  echo "[ERROR] Unknown role '${ROLE}'. Use 'master' or 'worker'." >&2
  exit 1
fi

# 1. Auto-install VComm & optional baselines if missing on this container
if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || [ ! -f /etc/profile.d/vcomm.sh ]; then
  echo "=== [Auto-Setup] VComm 未安装，自动执行完整环境配置 (Node-${NODE_TAG}: ${MY_IP}) ==="
  bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-baselines --node-rank="${NODE_TAG}"
elif [ ! -f /opt/vcomm_baselines/amem/libamem_nccl.so.1 ] || [ ! -f /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 ]; then
  echo "=== [Auto-Setup] VComm 已安装，自动补齐 Upstream NCCL & Ant AMem 基线 ==="
  git config --global url."https://mirrors.tencent.com/github.com/".insteadOf "https://github.com/"
  GPU_ARCH=sm_90 bash "${SCRIPT_DIR}/build_optional_baselines.sh"
else
  echo "=== [Auto-Setup] VComm 与对比基线均已就绪 (Node-${NODE_TAG}: ${MY_IP})，跳过编译 ==="
fi

# Sync latest repo scripts into /opt/vcomm
cp -f "${REPO_ROOT}/python/vcomm/nccl_hook.py" /opt/vcomm/python/vcomm/nccl_hook.py 2>/dev/null || true
cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${REPO_ROOT}/scripts/h20_32gpu/"*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py "${REPO_ROOT}/benchmarks/h20_32gpu/"*.cu /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true

# 2. Load & enforce runtime + RoCEv2 environment variables
# shellcheck source=/dev/null
source /etc/profile.d/vcomm.sh
export PYTHONDONTWRITEBYTECODE=1
export VCOMM_OUT_DIR="${OUT_DIR}"
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_SOCKET_IFNAME="${SOCK_IF}"
export GLOO_SOCKET_IFNAME="${SOCK_IF}"
export NCCL_IB_GID_INDEX=3
export NCCL_IB_TC=160
export NCCL_IB_QPS_PER_CONNECTION=4
if [ -n "${ROCE_HCAS}" ]; then
  export NCCL_IB_HCA="${ROCE_HCAS}"
fi
ulimit -l unlimited 2>/dev/null || true

# Stop any stale coordinator daemon on this machine
pkill -f '[z]ero_ssh_coordinator.py' 2>/dev/null || true
sleep 1

# ==============================================================================
# WORKER MODE
# ==============================================================================
if [ "${ROLE}" = "worker" ]; then
  nohup env MASTER_IP="${MASTER_IP}" NODE_RANK="${NODE_RANK}" \
    bash "${SCRIPT_DIR}/start_worker.sh" > /tmp/vcomm_worker.log 2>&1 &
  sleep 2
  echo "========================================================================"
  echo ">>> [OK] 从节点 Worker (NODE_RANK=${NODE_RANK}, 本机 ${MY_IP}) 已在后台启动！"
  echo ">>> 正在连接主节点 ${MASTER_IP}:29600，这台机器不用再敲任何命令了！"
  echo "========================================================================"
  tail -n 10 /tmp/vcomm_worker.log
  exit 0
fi

# ==============================================================================
# MASTER MODE
# ==============================================================================
export MASTER_IP="${MY_IP}"
export NUM_NODES="${NUM_NODES}"

echo ""
echo "========================================================================"
echo ">>> 主节点已就绪！自动识别本机主节点 IP: ${MASTER_IP} (共 ${NUM_NODES} 台机器)"
echo ">>> 请去另外 $((NUM_NODES - 1)) 台从节点的容器里，直接整行复制粘贴下面对应的命令："
echo "------------------------------------------------------------------------"
for ((r = 1; r < NUM_NODES; r++)); do
  echo "【从节点 ${r} 粘贴这一行】："
  echo "git config --global url.\"https://mirrors.tencent.com/github.com/\".insteadOf \"https://github.com/\" && mkdir -p /root/workspace && cd /root/workspace && ([ -d VComm ] || git clone https://github.com/ziqianliu423/VComm.git) && cd VComm && git fetch origin main && git reset --hard origin/main && bash scripts/h20_32gpu/auto_cluster.sh worker ${MASTER_IP} ${r}"
  echo ""
done
echo "========================================================================"
echo ">>> 主节点正在监听 ${MASTER_IP}:29600，从节点一连入就会自动开跑实验..."
echo ""

echo "=== [实验 1/2] 运行跨机 ConnectX-7 硬件正确性检验 (sec6) ==="
NUM_NODES="${NUM_NODES}" MASTER_IP="${MASTER_IP}" \
  bash "${SCRIPT_DIR}/run_evaluation_master.sh" --suite sec6

sleep 2
echo ""
echo "=== [实验 2/2] 运行 ${NUM_NODES} 机 $((NUM_NODES * 8)) 卡四组通信配置对比 (Ant_AMem vs Upstream_NCCL_232 vs VComm) ==="
python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" \
  --master-ip "${MASTER_IP}" \
  --num-nodes "${NUM_NODES}" \
  --include-upstream

if [ "${SUITE_MODE}" = "full" ]; then
  for st in subeval2 subeval3 subeval4; do
    sleep 2
    echo ""
    echo "=== [附加实验] 运行 ${st} (${NUM_NODES} 机 $((NUM_NODES * 8)) 卡) ==="
    NUM_NODES="${NUM_NODES}" MASTER_IP="${MASTER_IP}" \
      bash "${SCRIPT_DIR}/run_evaluation_master.sh" --suite "${st}"
  done
fi

echo ""
echo "========================================================================"
echo ">>> 全部实验自动运行完毕！结果文件汇总（位于 ${OUT_DIR}/results/）："
echo "========================================================================"
echo "--- [1] §6 硬件正确性检验 (${OUT_DIR}/results/sec6_correctness_checks.csv) ---"
cat "${OUT_DIR}/results/sec6_correctness_checks.csv" 2>/dev/null || true
echo ""
echo "--- [2] 四组通信配置对比 (${OUT_DIR}/results/amem_vs_vcomm_${NUM_NODES}n$((NUM_NODES * 8))g.csv) ---"
cat "${OUT_DIR}/results/amem_vs_vcomm_${NUM_NODES}n$((NUM_NODES * 8))g.csv" 2>/dev/null || true
