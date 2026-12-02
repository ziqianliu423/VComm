#!/usr/bin/env bash
# ==============================================================================
# One-Click Focused Benchmark:
#   1) Native NCCL AllReduce (5 msg sizes) + Native DeepEP (3 token counts)
#   2) VComm + NCCL AllReduce + VComm + DeepEP (Steady-State + Post-Offload/Onload)
#   3) Side-by-Side Comparison Table + CSV
#
# Supports BOTH 1-node (8 GPUs) and 2+ nodes (16+ GPUs) on Tencent H20!
#
# Usage:
#   - Single-node (8 GPUs):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh
#
#   - 2-node (16 GPUs):
#       # Node 0 (Master, e.g. 28.49.193.42):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 0 28.49.193.42
#       # Node 1 (Worker):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 1 28.49.193.42
#
#   - 4-node (32 GPUs, 4x8 H20):
#       # Node 0 (Master):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 4 0 <MASTER_IP>
#       # Node 1 / 2 / 3 (Workers):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 4 1 <MASTER_IP>
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 4 2 <MASTER_IP>
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 4 3 <MASTER_IP>
#
# Optional env overrides:
#   SIZES_MB="1,8,32,128,512"  EP_TOKENS="512,2048,4096"  HIDDEN=4096  ITERS=20  TRIALS=7
# ==============================================================================

set -euo pipefail

NUM_NODES="${1:-1}"
NODE_RANK="${2:-0}"
MASTER_ADDR="${3:-127.0.0.1}"
shift $(( $# >= 3 ? 3 : $# )) || true
EXTRA_ARGS=("$@")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
[ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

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
if [ "${NUM_NODES}" -gt 1 ] && [ "${MASTER_ADDR}" = "127.0.0.1" ]; then
  MASTER_ADDR="${MY_IP}"
fi
SOCK_IF="$(detect_sock_if "${MY_IP}")"
BOND_LIST="$(detect_roce_bond_list || true)"
ROCE_HCAS=""
NVSHMEM_HCAS=""
if [ -n "${BOND_LIST}" ]; then
  ROCE_HCAS="=$(echo "${BOND_LIST}" | paste -sd, -)"
  NVSHMEM_HCAS="$(echo "${BOND_LIST}" | awk '{printf "%s%s:1", (NR>1?",":""), $1}')"
fi

# Optional cleanup of leftover processes (disabled by default to avoid hanging on ray/nvidia-smi;
# pass SKIP_CLEAN=0 to enable a bounded non-blocking cleanup)
SKIP_CLEAN="${SKIP_CLEAN:-1}"
if [ "${SKIP_CLEAN}" = "0" ]; then
  echo ">>> [CLEAN] 清理残留 GPU / Ray / Torch 进程 ..."
  timeout 5 env VCOMM_AUTOLOAD=0 ray stop --force >/dev/null 2>&1 || true
  for kp in $(pgrep -f "RealSlimeDeepEP2NodeActor|eval_slime_deepep|bench_nccl_deepep_vcomm\.py|test_real_deepep|torchrun|gcs_server|raylet|plasma_store" 2>/dev/null || true); do
    [ "${kp}" = "$$" ] && continue
    [ "${kp}" = "${PPID:-0}" ] && continue
    kill -9 "${kp}" 2>/dev/null || true
  done
  GPU_PIDS="$(timeout 5 nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -E '^[0-9]+$' | sort -u || true)"
  if [ -n "${GPU_PIDS}" ]; then
    echo "  [CLEAN] 释放残留 GPU 进程: $(echo "${GPU_PIDS}" | tr '\n' ' ')"
    for gp in ${GPU_PIDS}; do
      [ "${gp}" = "$$" ] && continue
      [ "${gp}" = "${PPID:-0}" ] && continue
      kill -9 "${gp}" 2>/dev/null || true
    done
    sleep 2
  fi
fi

ulimit -l unlimited 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true

# Ensure libvcomm_hostname_shim.so, libvcomm_pool.so & libvcomm_pg_hook.so are up-to-date
mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm
if [ -f "${SCRIPT_DIR}/vcomm_hostname_shim.c" ]; then
  CC_BIN="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  if [ ! -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] || \
     [ "${SCRIPT_DIR}/vcomm_hostname_shim.c" -nt /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
    echo ">>> [REBUILD] Updating libvcomm_hostname_shim.so ..."
    "${CC_BIN}" -x c -shared -fPIC -O2 -o /opt/vcomm/lib/libvcomm_hostname_shim.so "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl || true
  fi
fi

if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
  CUDA_HOME_CUR="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${CUDA_HOME_CUR}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then CUDA_HOME_CUR="${cand}"; break; fi
    done
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ "${REPO_ROOT}/vcomm_pool/src/vcomm_pool.cpp" -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     ! strings /opt/vcomm/lib/libvcomm_pool.so 2>/dev/null | grep -q "UMR CQE error"; then
    echo ">>> [REBUILD] Updating libvcomm_pool.so ..."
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
     [ "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_tms_enter_disable || \
     ! strings /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q "VCOMM_USE_BATCH_SUSPEND"; then
    echo ">>> [REBUILD] Updating libvcomm_pg_hook.so + libvcomm_symm_ep.so ..."
    mkdir -p "${REPO_ROOT}/python/vcomm/lib" /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${CUDA_HOME_CUR}" || true
    make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${CUDA_HOME_CUR}" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/lib/libvcomm_symm_ep.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so
  fi
  cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
fi

# Auto-build clean Upstream NVIDIA NCCL 2.32.7 baseline if missing (set AUTO_BUILD_UPSTREAM=0 to skip)
if [ "${AUTO_BUILD_UPSTREAM:-1}" = "1" ] && \
   [ ! -f /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 ] && \
   [ -f "${SCRIPT_DIR}/build_optional_baselines.sh" ]; then
  echo ">>> [BASELINE] 未检测到纯净 Upstream NCCL 2.32.7，自动编译 (一次性 ~45s) ..."
  bash "${SCRIPT_DIR}/build_optional_baselines.sh" --upstream-only || true
fi

# Locate stock/upstream libnccl.so.2 for a 100% clean Native baseline
# Prefer same-version Upstream NCCL 2.32.7 (apples-to-apples vs VComm-NCCL 2.32.7) if built,
# otherwise fall back to backed-up stock PyTorch NCCL (`stock_nccl` / `libnccl.so.2.orig_stock`).
ORIG_NCCL_SO="${VCOMM_NATIVE_NCCL_SO:-}"
if [ -z "${ORIG_NCCL_SO}" ] || [ ! -f "${ORIG_NCCL_SO}" ]; then
  ORIG_NCCL_SO=""
  PY_NCCL_DIR="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
  PY_ORIG_NCCL="${PY_NCCL_DIR:+${PY_NCCL_DIR}/libnccl.so.2.orig_stock}"
  PY_VER_NCCL=""
  if [ -n "${PY_NCCL_DIR}" ] && [ -d "${PY_NCCL_DIR}" ]; then
    for f in "${PY_NCCL_DIR}"/libnccl.so.2.[0-9]*; do
      if [ -f "$f" ] && [ ! -L "$f" ]; then
        PY_VER_NCCL="$f"
        break
      fi
    done
  fi
  for cand in \
    /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 \
    /opt/vcomm_baselines/upstream_nccl/libnccl.so.2 \
    /opt/vcomm_baselines/nccl_upstream/lib/libnccl.so.2 \
    /opt/vcomm_baselines/stock_nccl/libnccl.so.2 \
    "${PY_ORIG_NCCL}" \
    "${PY_VER_NCCL}" \
    /opt/vcomm_baselines/nccl/lib/libnccl.so.2 \
    $(find /opt /usr/lib /usr/local -maxdepth 12 -name "libnccl.so.2.orig_stock" 2>/dev/null || true); do
    if [ -n "${cand}" ] && [ -f "${cand}" ]; then
      ORIG_NCCL_SO="${cand}"
      break
    fi
  done
fi

OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}/results"
mkdir -p "${OUT_DIR}"
NAT_JSON="${OUT_DIR}/bench_native_${WORLD_SIZE}gpu.json"
VCM_JSON="${OUT_DIR}/bench_vcomm_${WORLD_SIZE}gpu.json"
CMP_CSV="${OUT_DIR}/bench_nccl_deepep_vcomm_${WORLD_SIZE}gpu.csv"
TRIALS_JSON="${OUT_DIR}/bench_nccl_deepep_vcomm_${WORLD_SIZE}gpu_all_trials.json"

SIZES_MB="${SIZES_MB:-1,8,32,128,512}"
EP_TOKENS="${EP_TOKENS:-512,2048,4096}"
HIDDEN="${HIDDEN:-4096}"
EXPERTS="${EXPERTS:-64}"
TOPK="${TOPK:-4}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-20}"
TRIALS="${TRIALS:-7}"

PORT_NATIVE="${PORT_NATIVE:-29611}"
PORT_VCOMM="${PORT_VCOMM:-29612}"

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
  "NCCL_SOCKET_IFNAME=${SOCK_IF}"
  "GLOO_SOCKET_IFNAME=${SOCK_IF}"
  "NCCL_IB_GID_INDEX=3"
  "NCCL_IB_TC=160"
  "NCCL_IB_QPS_PER_CONNECTION=4"
  "NVSHMEM_IB_GID_INDEX=3"
  "NVSHMEM_IB_ENABLE_IBGDA=1"
  "NVSHMEM_IB_TRAFFIC_CLASS=160"
  "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}"
  "NVSHMEM_ENABLE_NIC_PE_MAPPING=1"
  "TORCH_NCCL_ASYNC_ERROR_HANDLING=1"
)
if [ -n "${ROCE_HCAS}" ]; then
  COMMON_NET_ENV+=("NCCL_IB_HCA=${ROCE_HCAS}" "NVSHMEM_HCA_LIST=${NVSHMEM_HCAS}" "NVSHMEM_IB_HCA=${NVSHMEM_HCAS}")
fi

BENCH_COMMON_ARGS=(
  "--sizes-mb=${SIZES_MB}"
  "--ep-tokens=${EP_TOKENS}"
  "--hidden=${HIDDEN}"
  "--experts=${EXPERTS}"
  "--topk=${TOPK}"
  "--warmup=${WARMUP}"
  "--iters=${ITERS}"
  "--trials=${TRIALS}"
)
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  BENCH_COMMON_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "================================================================================"
echo "  VComm vs Native Benchmark | ${NUM_NODES} node(s) x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs"
echo "  NodeRank=${NODE_RANK} | LocalIP=${MY_IP} (${SOCK_IF}) | Master=${MASTER_ADDR}"
echo "  NCCL Sizes (MB): ${SIZES_MB} | DeepEP Tokens: ${EP_TOKENS} (H=${HIDDEN}, E=${EXPERTS}, Top-${TOPK})"
if [ -n "${ORIG_NCCL_SO}" ]; then
  echo "  Native NCCL Lib: ${ORIG_NCCL_SO}"
else
  echo "  Native NCCL Lib: (stock backup not found -> running with VCOMM_ENABLE_OFFLOAD=0, no pg_hook)"
fi
echo "================================================================================"

REAL_HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
NODE_HOST_OVR="${VCOMM_HOSTNAME_OVERRIDE:-${REAL_HOST}-node${NODE_RANK}}"
SYS_PRELOAD="$(echo "${LD_PRELOAD:-}" | tr ',:' '\n' | grep -vE '(^$|libvcomm|libnccl|libamem|torch_memory_saver)' | paste -sd: - || true)"
SHIM_PRELOAD=""
if [ -f /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
  SHIM_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so"
fi

# ==============================================================================
# Phase 1: Native NCCL + Native DeepEP (ZERO VComm hooks, stock NCCL if present)
# ==============================================================================
echo ""
echo ">>> [Phase 1/2] Running NATIVE NCCL + NATIVE DeepEP ..."
CLEAN_LD_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/vcomm/lib$' | paste -sd: - || true)"
NATIVE_LD_PATH="${CLEAN_LD_PATH}"
if [ -n "${ORIG_NCCL_SO}" ]; then
  ORIG_NCCL_DIR="$(dirname "${ORIG_NCCL_SO}")"
  NATIVE_LD_PATH="${ORIG_NCCL_DIR}${CLEAN_LD_PATH:+:${CLEAN_LD_PATH}}"
fi
NATIVE_PRELOAD=""
for _p in "${SYS_PRELOAD}" "${SHIM_PRELOAD}" "${ORIG_NCCL_SO}"; do
  [ -n "${_p}" ] && NATIVE_PRELOAD="${NATIVE_PRELOAD:+${NATIVE_PRELOAD}:}${_p}"
done
NATIVE_ENV=(
  "${COMMON_NET_ENV[@]}"
  "VCOMM_HOSTNAME_OVERRIDE=${NODE_HOST_OVR}"
  "VCOMM_AUTOLOAD=0"
  "VCOMM_ENABLE_OFFLOAD=0"
  "VCOMM_POOL_ENABLE_OFFLOAD=0"
  "VLLM_NCCL_SO_PATH="
  "LD_LIBRARY_PATH=${NATIVE_LD_PATH}"
  "LD_PRELOAD=${NATIVE_PRELOAD}"
)

env "${NATIVE_ENV[@]}" torchrun \
  --nnodes="${NUM_NODES}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${PORT_NATIVE}" \
  "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
  --mode native \
  --out-json "${NAT_JSON}" \
  "${BENCH_COMMON_ARGS[@]}"

sleep 3

# ==============================================================================
# Phase 2: VComm + NCCL + VComm + DeepEP (Steady-State + Offload/Onload + Post-Resume)
# ==============================================================================
echo ""
echo ">>> [Phase 2/2] Running VCOMM + NCCL + VCOMM + DeepEP ..."
VCOMM_PRELOAD=""
for _p in "${SYS_PRELOAD}" "${SHIM_PRELOAD}" "/opt/vcomm/lib/libvcomm_pg_hook.so" "/opt/vcomm/lib/libnccl.so.2.32.7"; do
  [ -n "${_p}" ] && VCOMM_PRELOAD="${VCOMM_PRELOAD:+${VCOMM_PRELOAD}:}${_p}"
done
VCOMM_ENV=(
  "${COMMON_NET_ENV[@]}"
  "VCOMM_HOSTNAME_OVERRIDE=${NODE_HOST_OVR}"
  "VCOMM_AUTOLOAD=1"
  "VCOMM_ENABLE_OFFLOAD=1"
  "VCOMM_POOL_ENABLE_OFFLOAD=1"
  "VCOMM_POOL_OPT_CTRL_COMPACT=1"
  "VCOMM_POOL_STATEFUL_RESIDENT_MB=0"
  "VCOMM_POOL_OPT_SUPERSLAB=1"
  "VCOMM_POOL_OPT_UMBRELLA=1"
  "VCOMM_POOL_OPT_BATCH=1"
  "NCCL_CUMEM_ENABLE=1"
  "LD_PRELOAD=${VCOMM_PRELOAD}"
  "LD_LIBRARY_PATH=/opt/vcomm/lib:${CUDA_HOME:-/usr/local/cuda}/lib64:${LD_LIBRARY_PATH:-}"
)

env "${VCOMM_ENV[@]}" torchrun \
  --nnodes="${NUM_NODES}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${PORT_VCOMM}" \
  "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
  --mode vcomm \
  --out-json "${VCM_JSON}" \
  "${BENCH_COMMON_ARGS[@]}"

# ==============================================================================
# Phase 3: Side-by-Side Comparison Summary (Master Node 0)
# ==============================================================================
if [ "${NODE_RANK}" = "0" ] && [ -f "${NAT_JSON}" ] && [ -f "${VCM_JSON}" ]; then
  VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
    --compare-json "${NAT_JSON}" "${VCM_JSON}" \
    --out-csv "${CMP_CSV}" \
    --out-trials-json "${TRIALS_JSON}"
fi
