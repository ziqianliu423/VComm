#!/usr/bin/env bash
# ==============================================================================
# 4x8 H20 (32 GPUs) Multi-Memory-Type Reclamation Comparison: Ant_AMem vs VComm
#
# Reclaims 4 distinct GPU communication memory categories on 4x8=32 H20 GPUs:
#   1. P2P         (`G1_P2P`)         : Pure Intra-Node NVLink P2P Memory
#   2. RDMA Buffer (`G2_RDMA_Buffer`) : Pure Cross-Node RoCEv2 GPUDirect RDMA Buffer
#   3. DeepEP      (`G3_DeepEP`)      : Real `deep_ep.Buffer` (NVLink IPC + NVSHMEM RDMA)
#   4. All Mix     (`G4_All_Mix`)     : Full-Stack Mixed P2P + RDMA Buffer + DeepEP
#
# Measures: Active HBM, Reclaimed HBM (per-GPU MB & 32-GPU Cluster GiB),
#           Suspend time (ms), Resume time (ms), Total switch time (ms).
#
# Usage Mode 1 — Zero-SSH Master (1 command on Node 0 when Nodes 1..3 run `start_worker.sh`):
#   bash scripts/h20_32gpu/run_4groups.sh
#   # Optional flags: --num-nodes 4 --include-upstream --nvl-mb 1024 --rdma-mb 2048
#
# Usage Mode 2 — Direct `torchrun` (run in 4 terminals, NO background worker needed!):
#   # Node 0 (Master):
#   bash scripts/h20_32gpu/run_4groups.sh --torchrun 4 0 <MASTER_IP>
#   # Node 1 / 2 / 3 (Workers):
#   bash scripts/h20_32gpu/run_4groups.sh --torchrun 4 1 <MASTER_IP>
#   bash scripts/h20_32gpu/run_4groups.sh --torchrun 4 2 <MASTER_IP>
#   bash scripts/h20_32gpu/run_4groups.sh --torchrun 4 3 <MASTER_IP>
# ==============================================================================

set -euo pipefail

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

detect_rdma_fabric() {
  # Prints: "<GID_INDEX>|<NCCL_IB_HCA>|<NVSHMEM_HCA_LIST>"
  local gid="3"
  local active_hcas=""
  local nvshmem_hcas=""
  local bonds
  bonds="$(for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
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

ensure_local_vcomm_and_amem() {
  local need_upstream="${1:-0}"
  local bundle="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"
  local cuda_home_cur="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${cuda_home_cur}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then cuda_home_cur="${cand}"; break; fi
    done
  fi

  # 1. Ensure VComm core & hooks are up-to-date
  if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
    if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
       [ "${REPO_ROOT}/vcomm_pool/src/vcomm_pool.cpp" -nt /opt/vcomm/lib/libvcomm_pool.so ]; then
      echo ">>> [REBUILD] Updating libvcomm_pool.so ..."
      make -C "${REPO_ROOT}/vcomm_pool" build/libvcomm_pool.so CUDA_HOME="${cuda_home_cur}"
      mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
      cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/lib/libvcomm_pool.so
      cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
    fi
    if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
       [ "${REPO_ROOT}/python/vcomm/csrc/vcomm_pg_hook.cpp" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
       ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_deepep_tag_local_chunks; then
      echo ">>> [REBUILD] Updating libvcomm_pg_hook.so ..."
      mkdir -p "${REPO_ROOT}/python/vcomm/lib" /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
      g++ -O3 -std=c++17 -fPIC -shared -Wall -Wno-unused-function \
        "${REPO_ROOT}/python/vcomm/csrc/vcomm_pg_hook.cpp" \
        -I"${REPO_ROOT}/vcomm_pool/include" -I/opt/vcomm/include -I"${cuda_home_cur}/include" \
        -L/opt/vcomm/lib -L"${cuda_home_cur}/lib64" -L"${cuda_home_cur}/lib64/stubs" \
        -Wl,-rpath,'$ORIGIN' -Wl,-rpath,/opt/vcomm/lib \
        -lvcomm_pool -lcuda -lcudart -libverbs -ldl -lpthread \
        -o "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so"
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
    fi
    cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${REPO_ROOT}/scripts/h20_32gpu/"*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true
  fi

  # 2. Ensure Ant_AMem (+ PyTorch 2.10/2.11 symbol shim) is built locally
  if [ ! -f "${bundle}/amem/libamem_nccl.so.1" ] || \
     [ ! -f "${bundle}/amem/libnccl.so.2" ] || \
     [ ! -f "${bundle}/amem/libamem_torch_compat.so" ] || \
     { [ "${need_upstream}" = "1" ] && [ ! -f "${bundle}/upstream_nccl/libnccl.so.2.32.7" ]; }; then
    echo ">>> [BUILD] Ensuring Ant_AMem baseline is compiled into ${bundle}/amem ..."
    local bflag="--amem-only"
    [ "${need_upstream}" = "1" ] && bflag=""
    CUDA_HOME="${cuda_home_cur}" GPU_ARCH=sm_90 BASELINE_BUNDLE_DIR="${bundle}" \
      bash "${SCRIPT_DIR}/build_optional_baselines.sh" ${bflag}
  fi
}

if [ -f /etc/profile.d/vcomm.sh ]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/vcomm.sh
fi
ulimit -l unlimited 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true

MY_IP="$(detect_local_ip)"
SOCK_IF="$(detect_sock_if "${MY_IP}")"
FABRIC_INFO="$(detect_rdma_fabric)"
DET_GID="${FABRIC_INFO%%|*}"
FABRIC_REST="${FABRIC_INFO#*|}"
ROCE_HCAS="${FABRIC_REST%%|*}"
NVSHMEM_HCAS="${FABRIC_REST#*|}"

export PYTHONDONTWRITEBYTECODE=1
export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${VCOMM_OUT_DIR}/results" "${VCOMM_OUT_DIR}/logs/amem_vs_vcomm"

# ==============================================================================
# MODE 2: Direct `torchrun` (`--torchrun NUM_NODES NODE_RANK MASTER_ADDR [extra...]`)
# ==============================================================================
if [ "${1:-}" = "--torchrun" ]; then
  shift
  NUM_NODES="${1:-4}"
  NODE_RANK="${2:-0}"
  MASTER_ADDR="${3:-${MY_IP}}"
  shift $(( $# >= 3 ? 3 : $# )) || true

  INCLUDE_UPSTREAM="${INCLUDE_UPSTREAM:-0}"
  GROUPS_FILTER="${GROUPS:-all}"
  for arg in "$@"; do
    case "${arg}" in
      --include-upstream) INCLUDE_UPSTREAM=1 ;;
      --groups=*)         GROUPS_FILTER="${arg#*=}" ;;
    esac
  done

  GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
  [ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
  WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

  NCCL_CHANNELS="${NCCL_CHANNELS:-8}"
  DEEPEP_NVL_MB="${DEEPEP_NVL_MB:-1024}"
  DEEPEP_RDMA_MB="${DEEPEP_RDMA_MB:-2040}"
  RDMA_GROUPS="${RDMA_GROUPS:-6}"
  ITERS="${ITERS:-5}"
  AMEM_TIMEOUT="${AMEM_TIMEOUT:-90}"
  AMEM_FREE_TAG="${AMEM_NCCL_OFFLOAD_FREE_TAG:-7}"
  DEEPEP_BACKEND="${DEEPEP_BACKEND:-auto}"
  BASE_PORT="${BASE_PORT:-29540}"
  BUNDLE="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"

  ensure_local_vcomm_and_amem "${INCLUDE_UPSTREAM}"

  RUN_JSON_DIR="${VCOMM_OUT_DIR}/logs/amem_vs_vcomm/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
  mkdir -p "${RUN_JSON_DIR}"

  CLEAN_LD="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE '(/opt/vcomm|vcomm_nccl|vcomm_pool)' | paste -sd: - || true)"
  SYS_PRELOAD="$(echo "${LD_PRELOAD:-}" | tr ',:' '\n' | grep -vE '(^$|libvcomm|libnccl|libamem|torch_memory_saver)' | paste -sd: - || true)"
  CUDA_LIB="${CUDA_HOME:-/usr/local/cuda}/lib64"

  COMMON_NET_ENV=(
    "OMP_NUM_THREADS=1"
    "PYTHONUNBUFFERED=1"
    "PYTHONDONTWRITEBYTECODE=1"
    "EP_SUPPRESS_NCCL_CHECK=1"
    "NCCL_CUMEM_ENABLE=1"
    "NCCL_NET_GDR_LEVEL=SYS"
    "NCCL_NET_PLUGIN=none"
    "NCCL_PROFILER_PLUGIN=none"
    "NCCL_TUNER_PLUGIN=none"
    "NCCL_ENV_PLUGIN=none"
    "NCCL_MNNVL_ENABLE=0"
    "NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-1}"
    "NCCL_BUFFSIZE=4194304"
    "NCCL_MIN_NCHANNELS=${NCCL_CHANNELS}"
    "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}"
    "NCCL_SOCKET_IFNAME=${SOCK_IF}"
    "GLOO_SOCKET_IFNAME=${SOCK_IF}"
    "NCCL_IB_GID_INDEX=${DET_GID}"
    "NCCL_IB_TC=${NCCL_IB_TC:-160}"
    "NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION:-4}"
    "NVSHMEM_IB_GID_INDEX=${DET_GID}"
    "NVSHMEM_IB_ENABLE_IBGDA=1"
    "NVSHMEM_IB_TRAFFIC_CLASS=${NVSHMEM_IB_TRAFFIC_CLASS:-160}"
    "NVSHMEM_ENABLE_NIC_PE_MAPPING=1"
    "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}"
    "PYTORCH_CUDA_ALLOC_CONF="
    "SLIME_ENABLE_EXPANDABLE_SEGMENTS=0"
  )
  if [ -n "${ROCE_HCAS}" ]; then
    COMMON_NET_ENV+=("NCCL_IB_HCA=${ROCE_HCAS}")
  fi
  if [ -n "${NVSHMEM_HCAS}" ]; then
    COMMON_NET_ENV+=("NVSHMEM_HCA_LIST=${NVSHMEM_HCAS}" "NVSHMEM_IB_HCA=${NVSHMEM_HCAS}")
  fi

  TAG="${NUM_NODES}N${WORLD_SIZE}G"
  ALL_GROUPS=(
    "p2p:G1_P2P:G1_${TAG}_P2P"
    "rdma:G2_RDMA_Buffer:G2_${TAG}_RDMA_Buffer"
    "deepep:G3_DeepEP:G3_${TAG}_DeepEP"
    "mix:G4_All_Mix:G4_${TAG}_All_Mix"
  )
  SYSTEMS=("Ant_AMem" "VComm")
  if [ "${INCLUDE_UPSTREAM}" = "1" ]; then
    SYSTEMS=("Ant_AMem" "Upstream_NCCL_232" "VComm")
  fi

  echo "================================================================================"
  echo "  4-Memory-Type Reclamation Benchmark (torchrun): Ant_AMem vs VComm"
  echo "  Cluster : ${NUM_NODES}x${GPUS_PER_NODE} = ${WORLD_SIZE} H20 GPUs | NodeRank=${NODE_RANK} | Master=${MASTER_ADDR}"
  echo "  Config  : NCCL=${NCCL_CHANNELS}ch | DeepEP NVL=${DEEPEP_NVL_MB}MB + RDMA=${DEEPEP_RDMA_MB}MB | Iters=${ITERS}"
  echo "================================================================================"

  PORT="${BASE_PORT}"
  RUN_SEQ=0
  for gspec in "${ALL_GROUPS[@]}"; do
    IFS=':' read -r SHORT_K GID DISP_ID <<< "${gspec}"
    if [ "${GROUPS_FILTER}" != "all" ] && [[ ",${GROUPS_FILTER,,}," != *",${SHORT_K},"* ]] && [[ ",${GROUPS_FILTER,,}," != *",${GID,,},"* ]]; then
      continue
    fi
    for SYS_NAME in "${SYSTEMS[@]}"; do
      RUN_SEQ=$(( RUN_SEQ + 1 ))
      PORT=$(( PORT + 1 ))
      pkill -9 -f '[e]val_amem_vs_vcomm\.py' 2>/dev/null || true
      rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* 2>/dev/null || true

      JSON_OUT="${RUN_JSON_DIR}/${DISP_ID}_${SYS_NAME}.json"
      ST_OUT="${RUN_JSON_DIR}/${DISP_ID}_${SYS_NAME}.status"
      rm -f "${JSON_OUT}" "${ST_OUT}"

      SYS_ENV=("${COMMON_NET_ENV[@]}")
      TLIM=900
      if [ "${SYS_NAME}" = "Ant_AMem" ]; then
        TLIM="${AMEM_TIMEOUT}"
        AMEM_PRE="${SYS_PRELOAD:+${SYS_PRELOAD}:}${BUNDLE}/amem/libamem_nccl.so.1:${BUNDLE}/amem/libnccl.so.2"
        if [ -f "${BUNDLE}/amem/libamem_torch_compat.so" ]; then
          AMEM_PRE="${AMEM_PRE}:${BUNDLE}/amem/libamem_torch_compat.so"
        fi
        SYS_ENV+=(
          "LD_PRELOAD=${AMEM_PRE}"
          "LD_LIBRARY_PATH=${BUNDLE}/amem:${CUDA_LIB}${CLEAN_LD:+:${CLEAN_LD}}"
          "AMEM_ENABLE=1"
          "AMEM_GROUPID=$(( 300 + RUN_SEQ * 10 + NODE_RANK ))"
          "AMEM_LIB=${BUNDLE}/amem/libamem_nccl.so.1"
          "AMEM_NCCL_OFFLOAD_FREE_TAG=${AMEM_FREE_TAG}"
          "VLLM_NCCL_SO_PATH="
          "VCOMM_AUTOLOAD=0"
          "VCOMM_ENABLE_OFFLOAD=0"
          "VCOMM_POOL_ENABLE_OFFLOAD=0"
        )
      elif [ "${SYS_NAME}" = "Upstream_NCCL_232" ]; then
        SYS_ENV+=(
          "LD_PRELOAD=${SYS_PRELOAD:+${SYS_PRELOAD}:}/opt/vcomm/lib/libvcomm_pg_hook.so:${BUNDLE}/upstream_nccl/libnccl.so.2.32.7"
          "LD_LIBRARY_PATH=${BUNDLE}/upstream_nccl:${CUDA_LIB}${CLEAN_LD:+:${CLEAN_LD}}"
          "VLLM_NCCL_SO_PATH=${BUNDLE}/upstream_nccl/libnccl.so.2.32.7"
          "VCOMM_AUTOLOAD=0"
          "VCOMM_ENABLE_OFFLOAD=0"
          "VCOMM_POOL_ENABLE_OFFLOAD=0"
        )
      else
        SYS_ENV+=(
          "LD_PRELOAD=${SYS_PRELOAD:+${SYS_PRELOAD}:}/opt/vcomm/lib/libvcomm_pg_hook.so:/opt/vcomm/lib/libnccl.so.2.32.7"
          "LD_LIBRARY_PATH=/opt/vcomm/lib:${CUDA_LIB}${CLEAN_LD:+:${CLEAN_LD}}"
          "VLLM_NCCL_SO_PATH=/opt/vcomm/lib/libnccl.so.2.32.7"
          "VCOMM_AUTOLOAD=1"
          "VCOMM_ENABLE_OFFLOAD=1"
          "VCOMM_POOL_ENABLE_OFFLOAD=1"
          "VCOMM_POOL_OPT_CTRL_COMPACT=1"
          "VCOMM_POOL_OPT_SUPERSLAB=1"
          "VCOMM_POOL_OPT_UMBRELLA=1"
          "VCOMM_POOL_OPT_BATCH=1"
          "VCOMM_POOL_STATEFUL_RESIDENT_MB=0"
        )
      fi

      echo ""
      echo ">>> [${DISP_ID} | ${SYS_NAME}] port=${PORT} timeout=${TLIM}s ..."
      set +e
      timeout -k 5 "${TLIM}" env "${SYS_ENV[@]}" torchrun \
        --nnodes="${NUM_NODES}" \
        --nproc_per_node="${GPUS_PER_NODE}" \
        --node_rank="${NODE_RANK}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${PORT}" \
        "${REPO_ROOT}/benchmarks/h20_32gpu/eval_amem_vs_vcomm.py" \
        --group-id "${GID}" \
        --display-id "${DISP_ID}" \
        --system "${SYS_NAME}" \
        --iters "${ITERS}" \
        --nvl-mb "${DEEPEP_NVL_MB}" \
        --rdma-mb "${DEEPEP_RDMA_MB}" \
        --rdma-groups "${RDMA_GROUPS}" \
        --deepep-backend "${DEEPEP_BACKEND}" \
        --out-json "${JSON_OUT}" 2>&1 | tee "${RUN_JSON_DIR}/${DISP_ID}_${SYS_NAME}_node${NODE_RANK}.log"
      RC="${PIPESTATUS[0]}"
      set -e

      if [ "${RC}" = "124" ] || [ "${RC}" = "137" ]; then
        echo "DEADLOCK_TIMEOUT" > "${ST_OUT}"
        echo "  [WARN] ${DISP_ID} | ${SYS_NAME} timed out after ${TLIM}s -> DEADLOCK_TIMEOUT"
      elif [ "${RC}" != "0" ] && [ ! -f "${JSON_OUT}" ]; then
        echo "ERROR" > "${ST_OUT}"
        echo "  [WARN] ${DISP_ID} | ${SYS_NAME} exited with rc=${RC}"
      fi

      pkill -9 -f '[e]val_amem_vs_vcomm\.py' 2>/dev/null || true
      rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* 2>/dev/null || true
      sleep 3
    done
  done

  if [ "${NODE_RANK}" = "0" ]; then
    SYS_CSV="$(IFS=,; echo "${SYSTEMS[*]}")"
    VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" \
      --num-nodes "${NUM_NODES}" \
      --gpus-per-node "${GPUS_PER_NODE}" \
      --systems "${SYS_CSV}" \
      --groups "${GROUPS_FILTER}" \
      --out-dir "${VCOMM_OUT_DIR}" \
      --summarize-json-dir "${RUN_JSON_DIR}"
  fi
  exit 0
fi

# ==============================================================================
# MODE 1: Zero-SSH Single-Command Master Orchestrator (default, NUM_NODES=4)
# ==============================================================================
export MASTER_IP="${MASTER_IP:-${MY_IP}}"
NUM_NODES_CUR="${NUM_NODES:-4}"
NEED_UP=0
for ((i = 1; i <= $#; i++)); do
  arg="${!i}"
  case "${arg}" in
    --num-nodes=*)      NUM_NODES_CUR="${arg#*=}" ;;
    --num-nodes)        j=$(( i + 1 )); [ "${j}" -le "$#" ] && NUM_NODES_CUR="${!j}" ;;
    --include-upstream) NEED_UP=1 ;;
  esac
done
export NUM_NODES="${NUM_NODES_CUR}"

ensure_local_vcomm_and_amem "${NEED_UP}"

echo "========================================================================"
echo ">>> 4x8 H20 (32 GPUs) 4-Memory-Type Reclamation: Ant_AMem vs VComm"
echo ">>> Cluster : NUM_NODES=${NUM_NODES}, MASTER_IP=${MASTER_IP}"
echo ">>> Targets : 1) P2P  2) RDMA_Buffer  3) DeepEP  4) All_Mix"
if [ "${NUM_NODES}" -gt 1 ]; then
  echo ">>> 若从节点尚未启动常驻 Worker，请在 Node 1..$((NUM_NODES - 1)) 粘贴执行："
  for ((r = 1; r < NUM_NODES; r++)); do
    echo "  [Node ${r}]: cd ${REPO_ROOT} && pkill -f zero_ssh_coordinator.py 2>/dev/null || true; nohup env MASTER_IP=${MASTER_IP} NODE_RANK=${r} bash scripts/h20_32gpu/start_worker.sh > /tmp/vcomm_worker.log 2>&1 &"
  done
fi
echo "========================================================================"

if [ "${NUM_NODES}" -gt 1 ]; then
  echo "=== [1/2] Auto-syncing latest repo & VComm hooks to Worker Nodes 1..$((NUM_NODES - 1)) (Zero-SSH) ==="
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
    "pkill -9 -f '[e]val_subeval|[e]val_amem' 2>/dev/null || true; "
    "rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* 2>/dev/null || true; "
    "if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then "
    "  git config --global url.'https://mirrors.tencent.com/github.com/'.insteadOf 'https://github.com/' || true; "
    "fi; "
    "git fetch origin main && git reset --hard origin/main && "
    "cp -f python/vcomm/*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true; "
    "cp -f scripts/h20_32gpu/*.py scripts/h20_32gpu/*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true; "
    "cp -f benchmarks/h20_32gpu/*.py /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true"
)
res = ctrl.run_single_per_node(range(1, n_nodes), ["bash", "-lc", sync_cmd], cwd=os.getcwd(), label="git_sync_workers")
for nr, r in sorted(res.items()):
    print(f"  [Node {nr} sync] rc={r['rc']} {r['stderr'].strip()}")
ctrl.shutdown_all()
PY
  sleep 2
fi

echo "=== [2/2] Running 4-Memory-Type Ant_AMem vs VComm Evaluation ==="
exec python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" "$@"
