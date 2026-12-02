#!/usr/bin/env bash
# ==============================================================================
# VComm Pure-NCCL Communicator-Count Scalability Launcher (K = 1, 2, 4, 8, 16)
#
# Evaluates VComm's memory reclamation capacity, Suspend/Resume latency,
# per-communicator amortized switching cost, effective offload bandwidth, and
# 5-stage Resume breakdown across K in {1, 2, 4, 8, 16} heterogeneous 5D-Parallel
# orthogonal NCCL ProcessGroups (PURE NCCL buffers, 0 DeepEP, 0 baselines).
#
# Usage Mode 1 — Via Ray Cluster on Node 0 (RECOMMENDED when 32-GPU Ray is online):
#   SYNC_GIT=1 REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master nccl_k
#
# Usage Mode 2 — Direct Multi-Node `torchrun` (no Ray needed):
#   # Node 0 (Master, e.g. 29.191.137.55):
#   bash scripts/h20_32gpu/run_nccl_k_scaling.sh --torchrun 4 0 29.191.137.55
#   # Nodes 1..3 (Workers):
#   bash scripts/h20_32gpu/run_nccl_k_scaling.sh --torchrun 4 <node_rank> 29.191.137.55
#
# Optional env overrides:
#   K_LIST="1,2,4,8,16"     # Comma-separated K values (e.g. K_LIST="16" with RESET_K=0 to append)
#   VARIANTS="vcomm"        # Default 'vcomm' (WithWorld Batch); optional: 'vcomm,vcomm-nobatch'
#   ITERS=6                 # 1 cold warmup + 5 steady-state cycles
#   NCCL_CHANNELS=8         # Channels per NCCL ProcessGroup
#   NVLS_ENABLE=0           # Match 5D multi-PG standard setting
#   RESET_K=1               # Set RESET_K=0 to keep prior JSONs when re-running a subset of K_LIST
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

detect_roce_bond_list() {
  for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    local b
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      echo "$b"
    fi
  done | sort -V
}

ensure_vcomm_runtime_no_mtime() {
  # Content-safe runtime sync: never triggers mtime-based C++/NVCC rebuilds after `git pull`.
  local vcomm_prefix="${PREFIX_DIR:-/opt/vcomm}"
  mkdir -p "${vcomm_prefix}/lib" "${vcomm_prefix}/python/vcomm/lib" "${vcomm_prefix}/python/vcomm"

  if [ -f "${SCRIPT_DIR}/vcomm_hostname_shim.c" ] && [ ! -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so" ]; then
    local cc_bin
    cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
    "${cc_bin}" -x c -shared -fPIC -O2 -o "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl
    mv -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${vcomm_prefix}/lib/libvcomm_hostname_shim.so"
  fi

  if [ ! -f "${vcomm_prefix}/lib/libnccl.so.2.32.7" ] || \
     [ ! -f "${vcomm_prefix}/lib/libvcomm_pool.so" ] || \
     [ ! -f "${vcomm_prefix}/lib/libvcomm_pg_hook.so" ]; then
    echo ">>> [SETUP] Missing VComm runtime binaries under ${vcomm_prefix}; running node setup ..."
    SKIP_BASHRC=1 bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --no-slime --prefix="${vcomm_prefix}"
  fi

  cp -f "${REPO_ROOT}/python/vcomm/"*.py "${vcomm_prefix}/python/vcomm/" 2>/dev/null || true
}

if [ -f /etc/profile.d/vcomm.sh ]; then
  # shellcheck source=/dev/null
  source /etc/profile.d/vcomm.sh
fi
ulimit -l unlimited 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true

if [ "${1:-}" = "--torchrun" ]; then
  shift
fi

NUM_NODES="${1:-${NUM_NODES:-4}}"
NODE_RANK="${2:-${NODE_RANK:-0}}"
MY_IP="$(detect_local_ip)"
MASTER_ADDR="${3:-${MASTER_ADDR:-${MY_IP}}}"
shift $(( $# >= 3 ? 3 : $# )) || true
EXTRA_WORKER_ARGS=("$@")

SOCK_IF="$(detect_sock_if "${MY_IP}")"
BOND_LIST="$(detect_roce_bond_list || true)"
ROCE_HCAS=""
if [ -n "${BOND_LIST}" ]; then
  ROCE_HCAS="=$(echo "${BOND_LIST}" | paste -sd, -)"
fi

GPUS_PER_NODE="${GPUS_PER_NODE:-$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)}"
[ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

K_LIST="${K_LIST:-1,2,4,8,16}"
VARIANTS="${VARIANTS:-vcomm}"
ITERS="${ITERS:-6}"
NCCL_CHANNELS="${NCCL_CHANNELS:-8}"
NVLS_ENABLE="${NVLS_ENABLE:-${NCCL_NVLS_ENABLE:-0}}"
SLEEP_ALLOC_MB="${SLEEP_ALLOC_MB:-256}"
BASE_PORT="${BASE_PORT:-29710}"
K_TIMEOUT="${K_TIMEOUT:-${BENCH_TIMEOUT:-600}}"
RESET_K="${RESET_K:-1}"

export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
RUN_DIR="${VCOMM_OUT_DIR}/logs/nccl_k_scaling/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
mkdir -p "${VCOMM_OUT_DIR}/results" "${RUN_DIR}" "${REPO_ROOT}/results/h20_32gpu"

if [ "${RESET_K}" = "1" ] && [ "${NODE_RANK}" = "0" ]; then
  rm -f "${RUN_DIR}"/*.json "${RUN_DIR}"/*.log "${RUN_DIR}"/*.status 2>/dev/null || true
fi

bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
ensure_vcomm_runtime_no_mtime

REAL_HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
NODE_HOST_OVR="${VCOMM_HOSTNAME_OVERRIDE:-${REAL_HOST}-node${NODE_RANK}}"
SYS_PRELOAD="$(echo "${LD_PRELOAD:-}" | tr ',:' '\n' | grep -vE '(^$|libvcomm|libnccl|libamem|torch_memory_saver)' | paste -sd: - || true)"
VCOMM_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so:/opt/vcomm/lib/libvcomm_pg_hook.so:/opt/vcomm/lib/libnccl.so.2.32.7"
if [ -n "${SYS_PRELOAD}" ]; then
  VCOMM_PRELOAD="${SYS_PRELOAD}:${VCOMM_PRELOAD}"
fi

COMMON_ENV=(
  "OMP_NUM_THREADS=1"
  "PYTHONUNBUFFERED=1"
  "PYTHONDONTWRITEBYTECODE=1"
  "PYTORCH_CUDA_ALLOC_CONF="
  "SLIME_ENABLE_EXPANDABLE_SEGMENTS=0"
  "VCOMM_HOSTNAME_OVERRIDE=${NODE_HOST_OVR}"
  "LD_LIBRARY_PATH=/opt/vcomm/lib:${CUDA_HOME:-/usr/local/cuda}/lib64:${LD_LIBRARY_PATH:-}"
  "LD_PRELOAD=${VCOMM_PRELOAD}"
  "NCCL_CUMEM_ENABLE=1"
  "NCCL_NET_GDR_LEVEL=SYS"
  "NCCL_NET_PLUGIN=none"
  "NCCL_PROFILER_PLUGIN=none"
  "NCCL_TUNER_PLUGIN=none"
  "NCCL_ENV_PLUGIN=none"
  "NCCL_MNNVL_ENABLE=0"
  "NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-1}"
  "NCCL_NVLS_ENABLE=${NVLS_ENABLE}"
  "NCCL_BUFFSIZE=${NCCL_BUFFSIZE:-4194304}"
  "NCCL_MIN_NCHANNELS=${NCCL_CHANNELS}"
  "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}"
  "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-${SOCK_IF}}"
  "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-${SOCK_IF}}"
  "NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}"
  "NCCL_IB_TC=${NCCL_IB_TC:-160}"
  "NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION:-4}"
)
if [ -n "${ROCE_HCAS}" ]; then
  COMMON_ENV+=("NCCL_IB_HCA=${NCCL_IB_HCA:-${ROCE_HCAS}}")
fi

IFS=',' read -r -a K_ARR <<< "${K_LIST}"
IFS=',' read -r -a VAR_ARR <<< "${VARIANTS}"

echo "================================================================================"
echo "  VComm Pure-NCCL Communicator-Count Scalability (K = ${K_LIST})"
echo "  Cluster  : ${NUM_NODES} node(s) x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs | NodeRank=${NODE_RANK} (${NODE_HOST_OVR}) | Master=${MASTER_ADDR}"
echo "  Settings : Variants=${VARIANTS} | Channels=${NCCL_CHANNELS} | NVLS=${NVLS_ENABLE} | Iters=${ITERS} (1 cold + $((ITERS - 1)) steady) | 0 DeepEP"
echo "================================================================================"

STEP_IDX=0
for VAR_RAW in "${VAR_ARR[@]}"; do
  VAR_NAME="$(echo "${VAR_RAW}" | tr -d ' ')"
  [ -n "${VAR_NAME}" ] || continue
  for K_RAW in "${K_ARR[@]}"; do
    K_VAL="$(echo "${K_RAW}" | tr -d ' ')"
    [ -n "${K_VAL}" ] || continue
    STEP_IDX=$(( STEP_IDX + 1 ))
    PORT=$(( BASE_PORT + K_VAL * 10 + STEP_IDX ))
    STEM="${VAR_NAME}_k$(printf '%02d' "${K_VAL}")"

    bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
    rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* "${RUN_DIR}/${STEM}.json" "${RUN_DIR}/${STEM}.status" 2>/dev/null || true

    echo ""
    echo ">>> [Step ${STEP_IDX}: ${VAR_NAME} | K=${K_VAL}] port=${PORT} iters=${ITERS} timeout=${K_TIMEOUT}s ..."

    W_ARGS=(
      "--variant=${VAR_NAME}"
      "--k-groups=${K_VAL}"
      "--iters=${ITERS}"
      "--sleep-alloc-mb=${SLEEP_ALLOC_MB}"
      "--out-json=${RUN_DIR}/${STEM}.json"
    )
    W_ARGS+=(${EXTRA_WORKER_ARGS[@]+"${EXTRA_WORKER_ARGS[@]}"})

    set +e
    timeout -k 10 "${K_TIMEOUT}" env "${COMMON_ENV[@]}" torchrun \
      --nnodes="${NUM_NODES}" \
      --nproc_per_node="${GPUS_PER_NODE}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" \
      --master_port="${PORT}" \
      "${REPO_ROOT}/benchmarks/h20_32gpu/eval_nccl_k_scaling.py" \
      "${W_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/${STEM}.log"
    RC="${PIPESTATUS[0]}"
    set -e

    if [ "${RC}" != "0" ]; then
      echo "ERROR_RC_${RC}" > "${RUN_DIR}/${STEM}.status"
      echo "  [ERROR] ${STEM} failed with rc=${RC} (see ${RUN_DIR}/${STEM}.log)"
      bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
      exit "${RC}"
    fi

    if [ "${NODE_RANK}" = "0" ] && [ "${#K_ARR[@]}" -gt 1 ]; then
      VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_nccl_k_scaling.py" \
        --summarize-json-dir "${RUN_DIR}" \
        --out-dir "${VCOMM_OUT_DIR}" \
        --num-nodes "${NUM_NODES}" \
        --gpus-per-node "${GPUS_PER_NODE}" || true
    fi
  done
done

if [ "${NODE_RANK}" = "0" ]; then
  VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_nccl_k_scaling.py" \
    --summarize-json-dir "${RUN_DIR}" \
    --out-dir "${VCOMM_OUT_DIR}" \
    --num-nodes "${NUM_NODES}" \
    --gpus-per-node "${GPUS_PER_NODE}"
fi
