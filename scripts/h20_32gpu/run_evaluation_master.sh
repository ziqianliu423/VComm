#!/usr/bin/env bash
# ==============================================================================
# 主节点评测启动入口（仅在主节点 Node 0 上运行，零 SSH！）
#
# 前置条件：
#   1. 在 scripts/h20_32gpu/cluster_config.env 中填好 MASTER_IP（或通过环境变量传入 MASTER_IP=x.x.x.x）
#   2. 在另外 3 台 H20 机器（Node 1, 2, 3）上分别手动执行：
#        机器 1: NODE_RANK=1 bash scripts/h20_32gpu/start_worker.sh
#        机器 2: NODE_RANK=2 bash scripts/h20_32gpu/start_worker.sh
#        机器 3: NODE_RANK=3 bash scripts/h20_32gpu/start_worker.sh
#   3. 在主节点（Node 0）执行本脚本（会自动启动本机 NODE_RANK=0 并等待 1,2,3 连入后跑完全套评测）：
#        bash scripts/h20_32gpu/run_evaluation_master.sh --suite eval_all
#
# 常用分项运行参数：
#   --suite sec6                 # 仅跑 §6 硬件正确性检验 (C1/C2/C3，约 5 分钟)
#   --suite subeval1,subeval2    # 跑 Table 1 跨栈切换效率 + Fig. 5 Opt 1..4 消融
#   --suite subeval3             # 跑 Fig. 6 数据面带宽延迟 + Table 2 500 轮零泄漏审计
#   --suite subeval4             # 跑 Fig. 7 三维可扩展性 (K / 单机 8 卡密度 / 千卡外推)
#   --suite e2e                  # 跑 Fig. 3 & Fig. 4 真实 32 卡多模型端到端 RL 与 GRPO 收敛
#   --build-baselines            # 自动在 4 机编译 Upstream NCCL 2.32.7 与 Ant AMem 外部对比基线
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

SAVED_MASTER_IP="${MASTER_IP:-}"
SAVED_NUM_NODES="${NUM_NODES:-}"
SAVED_GPUS_PER_NODE="${GPUS_PER_NODE:-}"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/cluster_config.env"
[ -n "${SAVED_MASTER_IP}" ] && export MASTER_IP="${SAVED_MASTER_IP}"
[ -n "${SAVED_NUM_NODES}" ] && export NUM_NODES="${SAVED_NUM_NODES}"
[ -n "${SAVED_GPUS_PER_NODE}" ] && export GPUS_PER_NODE="${SAVED_GPUS_PER_NODE}"

if [ -z "${MASTER_IP:-}" ]; then
  echo "[ERROR] MASTER_IP 为空！请先编辑 scripts/h20_32gpu/cluster_config.env 填入主节点 IP，或在命令行传入 MASTER_IP=x.x.x.x" >&2
  exit 1
fi

ulimit -l unlimited 2>/dev/null || true
cd "${REPO_ROOT}"

exec python3 "${SCRIPT_DIR}/run_h20_evaluation.py" \
  --master-ip "${MASTER_IP}" \
  --ctrl-port "${MASTER_CTRL_PORT:-29600}" \
  --dist-port "${MASTER_DIST_PORT:-29500}" \
  --num-nodes "${NUM_NODES:-4}" \
  --gpus-per-node "${GPUS_PER_NODE:-8}" \
  "$@"
