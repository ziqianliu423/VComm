#!/usr/bin/env bash
# ==============================================================================
# 从节点手动启动脚本（在 Node 1、Node 2、Node 3 三台机器的容器内分别手动运行，零 SSH）
#
# 用法：
#   机器 1: MASTER_IP=<主节点IP> NODE_RANK=1 bash scripts/h20_32gpu/start_worker.sh
#   机器 2: MASTER_IP=<主节点IP> NODE_RANK=2 bash scripts/h20_32gpu/start_worker.sh
#   机器 3: MASTER_IP=<主节点IP> NODE_RANK=3 bash scripts/h20_32gpu/start_worker.sh
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

# 加载集群配置（命令行的 MASTER_IP / NODE_RANK 优先级高于配置文件）
SAVED_MASTER_IP="${MASTER_IP:-}"
SAVED_NODE_RANK="${NODE_RANK:-}"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/cluster_config.env"
[ -n "${SAVED_MASTER_IP}" ] && export MASTER_IP="${SAVED_MASTER_IP}"
[ -n "${SAVED_NODE_RANK}" ] && export NODE_RANK="${SAVED_NODE_RANK}"

if [ -z "${MASTER_IP:-}" ]; then
  echo "[ERROR] MASTER_IP 为空！请先编辑 scripts/h20_32gpu/cluster_config.env 填入主节点 IP，或在命令行传入 MASTER_IP=x.x.x.x" >&2
  exit 1
fi

if [ -z "${NODE_RANK:-}" ] || [ "${NODE_RANK}" -lt 1 ]; then
  echo "[ERROR] 请通过 NODE_RANK=1 / 2 / 3 指定当前从节点编号！（主节点 NODE_RANK=0 由 run_evaluation_master.sh 自动拉起）" >&2
  exit 1
fi

ulimit -l unlimited 2>/dev/null || true
cd "${REPO_ROOT}"

exec python3 "${SCRIPT_DIR}/zero_ssh_coordinator.py" worker \
  --master-ip "${MASTER_IP}" \
  --ctrl-port "${MASTER_CTRL_PORT:-29600}" \
  --node-rank "${NODE_RANK}"
