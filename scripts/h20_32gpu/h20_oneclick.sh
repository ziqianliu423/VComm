#!/usr/bin/env bash
# ==============================================================================
# VComm 2x8 H20 (16-GPU) One-Click Setup & High-Gain Slime RL Launcher
# (`scripts/h20_32gpu/h20_oneclick.sh`)
#
# Quick Start on 2x8 H20:
#   Step 1 — One-click setup on BOTH Node 0 and Node 1 (compiles VComm-Pool,
#            VComm-NCCL 2.32.7, DeepEP/PG hooks, THUDM/slime, TMS, RoCE/IB env):
#     bash scripts/h20_32gpu/h20_oneclick.sh setup
#
#   Step 2 — Start Master on Node 0 (prints exact 1-line Worker command for Node 1):
#     bash scripts/h20_32gpu/h20_oneclick.sh master all
#
#   Step 3 — Paste the printed Worker command on Node 1:
#     bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>
#
# Modes for `master <mode>`:
#   - rl     : Real THUDM/slime + Exact Qwen3-30B-A3B + DeepEP + VComm + TMS
#              (High-Gain Asymmetric TP=1 16K Long-CoT Multi-Wave GRPO)
#   - e2e    : Side-by-side 2x8 H20 E2E Comparison (`No-Offload` vs
#              `Full_Teardown` vs `VCommPool_Full`) with Speedup Table
#   - all    : Run `rl` + `e2e` sequentially (Recommended!)
#   - train  : Launch real `/root/slime/train.py` with optimal High-Gain 2x8 H20
#              Asymmetric Long-CoT Qwen3-30B-A3B GRPO parameters
#              (requires MODEL_DIR=/path/to/Qwen3-30B-A3B DATASET_PATH=/path/to/data.jsonl)
# ==============================================================================

set -euo pipefail

CMD="${1:-help}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

detect_local_ip() {
  local ip=""
  for ifc in bond1 bond0 eth0 eth1 eno1 ens15f0np0; do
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
  echo "${ifc:-eth0}"
}

detect_rdma_fabric() {
  # Outputs: "<GID_INDEX>|<NCCL_IB_HCA>|<NVSHMEM_HCA_LIST>"
  local gid="3"
  local active_hcas=""
  local nvshmem_hcas=""

  local bonds
  bonds="$(for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    local b
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      echo "$b"
    fi
  done | sort -V | paste -sd, -)"

  if [ -n "${bonds}" ]; then
    active_hcas="${bonds}"
    gid="3"
  else
    local ib_ports
    ib_ports="$(for d in /sys/class/infiniband/*; do
      [ -d "$d/ports/1" ] || continue
      grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
      if grep -qi "InfiniBand" "$d/ports/1/link_layer" 2>/dev/null; then
        basename "$d"
      fi
    done | sort -V | paste -sd, -)"
    if [ -n "${ib_ports}" ]; then
      active_hcas="${ib_ports}"
      gid="0"
    else
      local roce_ports
      roce_ports="$(for d in /sys/class/infiniband/*; do
        [ -d "$d/ports/1" ] || continue
        local b
        b="$(basename "$d")"
        [ "$b" = "mlx5_bond_0" ] && continue
        grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
        if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
          echo "$b"
        fi
      done | sort -V | paste -sd, -)"
      active_hcas="${roce_ports}"
      gid="3"
    fi
  fi

  local nccl_spec="${active_hcas:+=}${active_hcas}"
  if [ -n "${active_hcas}" ]; then
    nvshmem_hcas="$(echo "${active_hcas}" | tr ',' '\n' | awk '{printf "%s%s:1", (NR>1?",":""), $1}')"
  fi
  echo "${gid}|${nccl_spec}|${nvshmem_hcas}"
}

clean_stale_processes() {
  if [ "${CLEAN_STALE:-0}" != "1" ]; then
    return 0
  fi
  echo ">>> [CLEAN] 清理当前节点残留 Ray / Torch / GPU 进程 (CLEAN_STALE=1) ..."
  timeout -k 2 5 ray stop --force </dev/null >/dev/null 2>&1 || true
  for kp in $(timeout -k 2 5 pgrep -f "RealSlimeDeepEP2NodeActor|H20ColocatedEvalActor|eval_slime_deepep|eval_e2e_slime|bench_nccl_deepep_vcomm\.py|torchrun|gcs_server|raylet" 2>/dev/null || true); do
    [ "${kp}" = "$$" ] && continue
    [ "${kp}" = "${PPID:-0}" ] && continue
    kill -9 "${kp}" 2>/dev/null || true
  done
  local gpu_pids
  gpu_pids="$(timeout -k 2 5 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u || true)"
  if [ -n "${gpu_pids}" ]; then
    for gp in ${gpu_pids}; do
      [ "${gp}" = "$$" ] && continue
      [ "${gp}" = "${PPID:-0}" ] && continue
      kill -9 "${gp}" 2>/dev/null || true
    done
    sleep 2
  fi
}

ensure_node_built_and_loaded() {
  local node_tag="${1:-0}"
  if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || \
     [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     [ ! -f /etc/profile.d/vcomm.sh ] || \
     [ "${REPO_ROOT}/vcomm_nccl/src/dev_runtime.cc" -nt /opt/vcomm/lib/libnccl.so.2.32.7 ] || \
     [ "${REPO_ROOT}/vcomm_pool/src/vcomm_pool.cpp" -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ "${REPO_ROOT}/python/vcomm/csrc/vcomm_pg_hook.cpp" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_tms_enter_disable; then
    echo ">>> [BUILD] 检测到首次安装或 C++ 源码已更新，执行完整一键编译安装 ..."
    bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime --node-rank="${node_tag}"
  else
    cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/"*.py /opt/vcomm/benchmarks/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.sh "${REPO_ROOT}/scripts/h20_32gpu/"*.py /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
  fi

  # Ensure Ray & optional torch_memory_saver are available
  if ! python3 -c "import ray" >/dev/null 2>&1; then
    if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then
      python3 -m pip install -q -i https://mirrors.tencent.com/pypi/simple "ray[default]" || true
    else
      python3 -m pip install -q "ray[default]" || true
    fi
  fi
  if ! python3 -c "import torch_memory_saver" >/dev/null 2>&1; then
    if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then
      python3 -m pip install -q --no-deps -i https://mirrors.tencent.com/pypi/simple torch_memory_saver 2>/dev/null || true
    else
      python3 -m pip install -q --no-deps torch_memory_saver 2>/dev/null || true
    fi
  fi

  # Ensure THUDM/slime is registered & early-hooked
  local slime_rpg
  slime_rpg="$(find /root /sgl-workspace /opt /workspace -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
  if [ -n "${slime_rpg}" ]; then
    local slime_root py_site
    slime_root="$(cd "$(dirname "${slime_rpg}")/../.." && pwd)"
    py_site="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    echo "${slime_root}" > "${py_site}/00_slime.pth"
    if [ -f "${slime_root}/slime/__init__.py" ] && ! grep -q "vcomm.slime_integration" "${slime_root}/slime/__init__.py"; then
      python3 - "${slime_root}/slime/__init__.py" <<'PY'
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
    fi
  fi

  # shellcheck source=/dev/null
  source /etc/profile.d/vcomm.sh
  ulimit -l unlimited 2>/dev/null || true
}

export_cluster_env() {
  local my_ip="$1"
  local sock_if="$2"
  local rdma_info
  rdma_info="$(detect_rdma_fabric)"
  local det_gid="${rdma_info%%|*}"
  local rest="${rdma_info#*|}"
  local nccl_hcas="${rest%%|*}"
  local nvshmem_hcas="${rest#*|}"

  export VCOMM_ENABLE_OFFLOAD=1
  export VCOMM_AUTOLOAD=1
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
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${sock_if}}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${sock_if}}"
  export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-${det_gid}}"
  export NCCL_IB_TC=160
  export NCCL_IB_QPS_PER_CONNECTION=4
  export NVSHMEM_IB_GID_INDEX="${NVSHMEM_IB_GID_INDEX:-${det_gid}}"
  export NVSHMEM_IB_ENABLE_IBGDA=1
  export NVSHMEM_IB_TRAFFIC_CLASS=160
  export NVSHMEM_ENABLE_NIC_PE_MAPPING=1
  export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${sock_if}}"
  if [ -z "${NCCL_IB_HCA:-}" ] && [ -n "${nccl_hcas}" ]; then
    export NCCL_IB_HCA="${nccl_hcas}"
  fi
  if [ -z "${NVSHMEM_HCA_LIST:-}" ] && [ -n "${nvshmem_hcas}" ]; then
    export NVSHMEM_HCA_LIST="${nvshmem_hcas}"
  fi
}

case "${CMD}" in
  setup)
    shift || true
    clean_stale_processes
    bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime "$@"
    ensure_node_built_and_loaded "0"
    echo ""
    echo "========================================================================"
    echo ">>> [SETUP OK] 本节点 VComm + NCCL + DeepEP + Slime 环境已一键安装完成！"
    echo ">>> 请确保 2 台 H20 机器都执行完 setup 后："
    echo ">>>   1) 在主节点 (Node 0) 运行: bash scripts/h20_32gpu/h20_oneclick.sh master all"
    echo ">>>   2) 在从节点 (Node 1) 粘贴主节点输出的 worker 命令即可！"
    echo "========================================================================"
    ;;

  worker)
    MASTER_IP="${2:?用法: bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>}"
    RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="$(detect_local_ip)"
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
    [ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8

    clean_stale_processes
    ensure_node_built_and_loaded "1"
    export_cluster_env "${MY_IP}" "${SOCK_IF}"

    echo ">>> [WORKER] 节点 ${MY_IP} (${GPUS_PER_NODE} GPUs, IF=${NCCL_SOCKET_IFNAME}, HCA=${NCCL_IB_HCA:-auto}) 正在加入 Ray 主节点 ${MASTER_IP}:${RAY_PORT} ..."
    ray start --address="${MASTER_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
      --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats
    echo "========================================================================"
    echo ">>> [WORKER OK] 从节点 ${MY_IP} 已成功加入 Ray 集群！所有任务将由主节点自动调度。"
    echo "========================================================================"
    ;;

  master)
    MODE="${2:-all}"          # rl | e2e | all | train
    NUM_NODES="${NUM_NODES:-2}"
    DEEPEP_BACKEND="${DEEPEP_BACKEND:-auto}"   # auto | v1_hybrid | elastic | v1_ll
    RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="${MASTER_IP:-$(detect_local_ip)}"
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
    [ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
    EXPECTED_GPUS=$(( NUM_NODES * GPUS_PER_NODE ))
    OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
    mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

    clean_stale_processes
    ensure_node_built_and_loaded "0"
    export_cluster_env "${MY_IP}" "${SOCK_IF}"
    export MASTER_IP="${MY_IP}"

    echo ">>> [MASTER] 启动 Ray Head (${MASTER_IP}:${RAY_PORT}, 本机 ${GPUS_PER_NODE} GPUs, 目标总卡数 ${EXPECTED_GPUS}) ..."
    ray start --head --node-ip-address="${MASTER_IP}" --port="${RAY_PORT}" \
      --num-gpus="${GPUS_PER_NODE}" --disable-usage-stats

    if [ "${NUM_NODES}" -gt 1 ]; then
      echo ""
      echo "========================================================================"
      echo ">>> Ray Head 已启动！请在另外 $((NUM_NODES - 1)) 台 H20 从节点执行下面这一行命令："
      echo "------------------------------------------------------------------------"
      echo "cd ${REPO_ROOT} && RAY_HEAD_PORT=${RAY_PORT} bash scripts/h20_32gpu/h20_oneclick.sh worker ${MASTER_IP}"
      echo "========================================================================"
    fi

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
print(f"  [OK] 全部 {cur}/{target} 张 H20 GPU 已在线！", flush=True)
PY

    if [ "${NUM_NODES}" -ge 4 ]; then
      MODEL_ARCH="${MODEL_ARCH:-qwen3_5_122b_a10b}"
      MODEL_NAME="${MODEL_NAME:-Qwen3.5-122B-A10B}"
      ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-4}"
      ROLLOUT_CTX_LEN="${ROLLOUT_CTX_LEN:-32768}"
      TRAJECTORIES_PER_GPU="${TRAJECTORIES_PER_GPU:-32}"
      MAX_RESP_LEN="${MAX_RESP_LEN:-32768}"
      NUM_PROMPTS="${NUM_PROMPTS:-128}"
    else
      MODEL_ARCH="${MODEL_ARCH:-qwen3_30b_a3b}"
      MODEL_NAME="${MODEL_NAME:-Qwen3-30B-A3B}"
      ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
      ROLLOUT_CTX_LEN="${ROLLOUT_CTX_LEN:-16384}"
      TRAJECTORIES_PER_GPU="${TRAJECTORIES_PER_GPU:-16}"
      MAX_RESP_LEN="${MAX_RESP_LEN:-16384}"
      NUM_PROMPTS="${NUM_PROMPTS:-32}"
    fi

    if [ "${MODE}" = "rl" ] || [ "${MODE}" = "all" ]; then
      echo ""
      echo "========================================================================"
      echo ">>> [1] 运行真实 THUDM/slime + ${MODEL_NAME} (${MODEL_ARCH}) + DeepEP + VComm (High-Gain Long-CoT GRPO)"
      echo "========================================================================"
      CSV_RL="${OUT_DIR}/results/h20_slime_${MODEL_ARCH}_${NUM_NODES}x${GPUS_PER_NODE}.csv"
      python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_slime_deepep_rl_2node.py" \
        --ray-address="auto" \
        --master-ip="${MASTER_IP}" \
        --num-nodes="${NUM_NODES}" \
        --gpus-per-node="${GPUS_PER_NODE}" \
        --deepep-backend="${DEEPEP_BACKEND}" \
        --model-arch="${MODEL_ARCH}" \
        --rollout-tp="${ROLLOUT_TP_SIZE}" \
        --profile="${RL_PROFILE:-h20_high_gain}" \
        --nvl-mb="${NVL_MB:-2040}" \
        --rdma-mb="${RDMA_MB:-2040}" \
        --rollout-gpu-util="${ROLLOUT_GPU_UTIL:-0.90}" \
        --rollout-runtime-mb="${ROLLOUT_RUNTIME_MB:-15872}" \
        --rollout-ctx-len="${ROLLOUT_CTX_LEN}" \
        --trajectories-per-gpu="${TRAJECTORIES_PER_GPU}" \
        --steps="${STEPS:-3}" \
        --out-csv="${CSV_RL}"
    fi

    if [ "${MODE}" = "e2e" ] || [ "${MODE}" = "all" ]; then
      echo ""
      echo "========================================================================"
      echo ">>> [2] 运行双向共置 RL 端到端对比 (${MODEL_NAME}: No-Offload vs AMem vs Full_Teardown vs VCommPool_Full)"
      echo "========================================================================"
      E2E_LOG="${OUT_DIR}/results/h20_e2e_compare_${MODEL_ARCH}_${NUM_NODES}x${GPUS_PER_NODE}.jsonl"
      rm -f "${E2E_LOG}"
      PORT_BASE=29610
      E2E_SCHEMES="${E2E_SCHEMES:-No-Offload AMem Full_Teardown VCommPool_Full}"
      for SCHEME in ${E2E_SCHEMES}; do
        PORT_BASE=$(( PORT_BASE + 10 ))
        echo "  -> Running scheme: ${SCHEME} ..."
        OUT_LINE="$(python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py" \
          --ray-address="auto" \
          --master-addr="${MASTER_IP}" \
          --master-port="${PORT_BASE}" \
          --num-nodes="${NUM_NODES}" \
          --gpus-per-node="${GPUS_PER_NODE}" \
          --model-name="${MODEL_NAME}" \
          --scheme="${SCHEME}" \
          --steps="${E2E_STEPS:-4}" \
          --num-prompts="${NUM_PROMPTS}" \
          --group-size="${GROUP_SIZE:-8}" \
          --max-resp-len="${MAX_RESP_LEN}" | tee /dev/stderr | grep '^JSON_E2E_SUMMARY,' | tail -n 1)"
        echo "${OUT_LINE#JSON_E2E_SUMMARY,}" >> "${E2E_LOG}"
      done

      python3 - "${E2E_LOG}" "${NUM_NODES}x${GPUS_PER_NODE}" <<'PY'
import json, sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
cluster_lbl = sys.argv[2]
base_no = next((r for r in rows if r["scheme"] == "No-Offload"), rows[0])

print("\n" + "=" * 142)
print(f"=== [{cluster_lbl} H20 E2E RL SUMMARY] Model={rows[0]['model']} | Rollout Larger-Batch + Train Less-Recompute + CUDA Graph Re-Capture ===")
print(
    f"{'Scheme':<16} | {'E2E tok/s':>10} | {'vs NoOff':>8} | {'Avail KV':>9} | {'MaxBS':>5} | {'Waves':>5} | "
    f"{'Recompute':<28} | {'Roll(s)':>7} | {'Train(s)':>8} | {'Switch(s)':>9} | {'GraphRecap(s)':>13}"
)
print("-" * 142)
for r in rows:
    m = r["mem_ref"]
    sp_no = r["e2e_tok_per_s"] / max(1e-6, base_no["e2e_tok_per_s"])
    print(
        f"{r['scheme']:<16} | {r['e2e_tok_per_s']:>10.1f} | {sp_no:>7.2f}x | "
        f"{m['avail_kv_gib']:>6.2f} GB | {int(m['rollout_max_bs']):>5d} | {int(m['rollout_waves']):>5d} | "
        f"{str(m['train_recompute_policy']):<28} | {r['t_rollout_s']:>7.2f} | {r['t_train_s']:>8.2f} | "
        f"{r['t_comm_switch_s']:>8.3f}s | {r['t_graph_recapture_s']:>12.3f}s"
    )
print("=" * 142 + "\n")
PY
    fi

    if [ "${MODE}" = "train" ]; then
      MODEL_DIR="${MODEL_DIR:?请指定 MODEL_DIR=/path/to/Qwen3-30B-A3B}"
      DATASET_PATH="${DATASET_PATH:?请指定 DATASET_PATH=/path/to/dapo-math-17k.jsonl}"
      SLIME_DIR="${SLIME_DIR:-/root/slime}"
      echo ""
      echo "========================================================================"
      echo ">>> [TRAIN] 启动真实 THUDM/slime 2x8 H20 高收益非对称 Long-CoT GRPO 训练"
      echo ">>>   Model=${MODEL_DIR} | Dataset=${DATASET_PATH}"
      echo "========================================================================"
      cd "${SLIME_DIR}"
      python3 "${SLIME_DIR}/train.py" \
        --actor-num-nodes "${NUM_NODES}" \
        --actor-num-gpus-per-node "${GPUS_PER_NODE}" \
        --colocate \
        --offload \
        --hf-checkpoint "${MODEL_DIR}" \
        --prompt-data "${DATASET_PATH}" \
        --tensor-model-parallel-size "${TP_SIZE:-2}" \
        --pipeline-model-parallel-size "${PP_SIZE:-1}" \
        --expert-model-parallel-size "${EP_SIZE:-${EXPECTED_GPUS}}" \
        --context-parallel-size "${CP_SIZE:-2}" \
        --recompute-granularity "${RECOMPUTE_GRANULARITY:-selective}" \
        --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE:-1}" \
        --sglang-mem-fraction-static "${SGLANG_MEM_FRAC:-0.90}" \
        --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-32}" \
        --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}" \
        --rollout-max-response-len "${MAX_RESP_LEN:-16384}"
    fi
    ;;

  *)
    cat <<'EOF'
用法 (2x8 / 4x8 H20 一键安装与高收益 Slime RL 启动器):
  1. 所有机器分别执行一键安装与环境自检:
       bash scripts/h20_32gpu/h20_oneclick.sh setup

  2. 在主节点 (Node 0) 启动 (支持 rl | e2e | all | train):
       - 2x8 H20 (默认 Qwen3-30B-A3B):
           bash scripts/h20_32gpu/h20_oneclick.sh master all
       - 4x8 H20 (自动启用精确 Qwen3.5-122B-A10B, TP=2+EP=32+DP=16 <-> Rollout TP=4):
           NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master all

  3. 在其余从节点执行主节点打印的加入命令:
       bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>

  4. (可选) 双机 Native vs VComm 通信+DeepEP 吞吐等价性基准:
       Node 0: bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 0 <MASTER_IP>
       Node 1: bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 1 <MASTER_IP>
EOF
    ;;
esac
