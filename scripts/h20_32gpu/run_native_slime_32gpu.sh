#!/usr/bin/env bash
# ==============================================================================
# 原生 THUDM/slime 4x8 H20 (32 GPUs) 手动无 SSH 分布式训练启动脚本
#
# 若需直接调用容器内置 `/root/slime/train.py` 跑完整 Megatron-Core + SGLang 32 卡训练：
#   1. 在 3 台从节点（Node 1, 2, 3）手动加入 Ray 集群：
#        MASTER_IP=<主节点IP> bash scripts/h20_32gpu/run_native_slime_32gpu.sh worker
#   2. 在主节点（Node 0）启动 Ray Head + 32 卡 Slime GRPO 训练：
#        MASTER_IP=<主节点IP> MODEL_DIR=/models/Qwen3-30B-A3B DATASET_PATH=/datasets/dapo-math-17k.jsonl \
#          bash scripts/h20_32gpu/run_native_slime_32gpu.sh master
# ==============================================================================

set -euo pipefail

ROLE="${1:-master}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SAVED_MASTER_IP="${MASTER_IP:-}"
# shellcheck source=/dev/null
source "${SCRIPT_DIR}/cluster_config.env"
[ -n "${SAVED_MASTER_IP}" ] && export MASTER_IP="${SAVED_MASTER_IP}"

if [ -z "${MASTER_IP:-}" ]; then
  echo "[ERROR] MASTER_IP 为空！请先在 scripts/h20_32gpu/cluster_config.env 填写 MASTER_IP 或传入 MASTER_IP=x.x.x.x" >&2
  exit 1
fi

ulimit -l unlimited 2>/dev/null || true
RAY_PORT="${RAY_HEAD_PORT:-6379}"

if [ "${ROLE}" = "worker" ]; then
  echo "=== [Slime 32-GPU Worker] Joining Ray Head at ${MASTER_IP}:${RAY_PORT} (8 GPUs, blocking) ==="
  ray stop --force 2>/dev/null || true
  exec ray start --address="${MASTER_IP}:${RAY_PORT}" --num-gpus="${GPUS_PER_NODE:-8}" --disable-usage-stats --block
fi

echo "=== [Slime 32-GPU Master] Starting Ray Head at ${MASTER_IP}:${RAY_PORT} ==="
ray stop --force 2>/dev/null || true
ray start --head --node-ip-address="${MASTER_IP}" --port="${RAY_PORT}" --num-gpus="${GPUS_PER_NODE:-8}" --disable-usage-stats

EXPECTED_GPUS=$(( ${NUM_NODES:-4} * ${GPUS_PER_NODE:-8} ))
echo "=== Waiting for all ${EXPECTED_GPUS} H20 GPUs across ${NUM_NODES:-4} nodes to join Ray ... ==="
python3 - "${EXPECTED_GPUS}" <<'PY'
import sys, time, ray
target = int(sys.argv[1])
ray.init(address="auto")
while True:
    cur = int(ray.cluster_resources().get("GPU", 0))
    print(f"  [Ray Cluster] GPUs ready: {cur}/{target}", flush=True)
    if cur >= target:
        break
    time.sleep(3.0)
PY

MODEL_DIR="${MODEL_DIR:-${MODEL_W2_PATH:-${MODEL_ROOT:-/models}/Qwen3-30B-A3B}}"
DATASET_PATH="${DATASET_PATH:-${DATASET_MATH_PATH:-${DATA_ROOT:-/datasets}/dapo-math-17k.jsonl}}"
SLIME_DIR="${SLIME_DIR:-/root/slime}"

cd "${SLIME_DIR}"
python3 "${SLIME_DIR}/train.py" \
  --actor-num-nodes "${NUM_NODES:-4}" \
  --actor-num-gpus-per-node "${GPUS_PER_NODE:-8}" \
  --colocate \
  --offload \
  --hf-checkpoint "${MODEL_DIR}" \
  --prompt-data "${DATASET_PATH}" \
  --tensor-model-parallel-size "${TP_SIZE:-4}" \
  --pipeline-model-parallel-size "${PP_SIZE:-1}" \
  --expert-model-parallel-size "${EP_SIZE:-8}" \
  --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE:-8}" \
  --sglang-ep-size "${SGLANG_EP_SIZE:-8}"
