#!/usr/bin/env bash
# ==============================================================================
# 4x8 H20 (32 GPUs) Multi-Memory-Type Reclamation Comparison:
#   Upstream_NCCL_232 vs VComm (plus optional --include-amem)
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
#   # Optional flags: --num-nodes 4 --include-amem --nvl-mb 1024 --rdma-mb 2040
#
# Usage Mode 2 — Direct `torchrun` (run in 4 terminals or via Ray):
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

ensure_local_vcomm_and_baselines() {
  local need_upstream="${1:-1}"
  local need_amem="${2:-0}"
  local bundle="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"
  local cuda_home_cur="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${cuda_home_cur}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then cuda_home_cur="${cand}"; break; fi
    done
  fi

  mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm
  if [ -f "${SCRIPT_DIR}/vcomm_hostname_shim.c" ]; then
    local cc_bin
    cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
    if [ ! -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] || \
       [ "${SCRIPT_DIR}/vcomm_hostname_shim.c" -nt /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
      echo ">>> [REBUILD] Updating libvcomm_hostname_shim.so ..."
      "${cc_bin}" -x c -shared -fPIC -O2 -o /opt/vcomm/lib/libvcomm_hostname_shim.so "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl
    fi
  fi

  if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || \
     find "${REPO_ROOT}/vcomm_nccl/src" -type f \( -name '*.cc' -o -name '*.cu' -o -name '*.h' \) -newer /opt/vcomm/lib/libnccl.so.2.32.7 -print -quit 2>/dev/null | grep -q .; then
    echo ">>> [REBUILD] Detected missing or updated vcomm_nccl C++/CUDA sources; rebuilding VComm stack ..."
    bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --no-slime --prefix=/opt/vcomm
  fi

  # 1. Ensure VComm core & hooks are up-to-date
  if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
    if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
       find "${REPO_ROOT}/vcomm_pool" -type f \( -name '*.cpp' -o -name '*.c' -o -name '*.h' \) -newer /opt/vcomm/lib/libvcomm_pool.so -print -quit 2>/dev/null | grep -q .; then
      echo ">>> [REBUILD] Updating libvcomm_pool.so ..."
      make -C "${REPO_ROOT}/vcomm_pool" build/libvcomm_pool.so CUDA_HOME="${cuda_home_cur}"
      mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
      cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/lib/libvcomm_pool.so
      cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
      local py_nccl_dir
      py_nccl_dir="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
      if [ -n "${py_nccl_dir}" ] && [ -d "${py_nccl_dir}" ]; then
        cp -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${py_nccl_dir}/libvcomm_pool.so"
      fi
    fi
    if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
       find "${REPO_ROOT}/python/vcomm/csrc" -type f \( -name '*.cpp' -o -name '*.c' -o -name '*.h' \) -newer /opt/vcomm/lib/libvcomm_pg_hook.so -print -quit 2>/dev/null | grep -q . || \
       [ "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
       ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_deepep_tag_local_chunks; then
      echo ">>> [REBUILD] Updating libvcomm_pg_hook.so ..."
      mkdir -p "${REPO_ROOT}/python/vcomm/lib" /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
      make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${cuda_home_cur}" || true
      make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${cuda_home_cur}" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
    fi
    cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${REPO_ROOT}/scripts/h20_32gpu/"*.sh /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true
  fi

  # 2. Ensure Upstream_NCCL_232 (and optional Ant_AMem if explicitly requested) is built locally
  local missing_up=0 missing_amem=0
  if [ "${need_upstream}" = "1" ] && [ ! -f "${bundle}/upstream_nccl/libnccl.so.2.32.7" ]; then
    missing_up=1
  fi
  if [ "${need_amem}" = "1" ] && { [ ! -f "${bundle}/amem/libamem_nccl.so.1" ] || [ ! -f "${bundle}/amem/libnccl.so.2" ] || [ ! -f "${bundle}/amem/libamem_torch_compat.so" ]; }; then
    missing_amem=1
  fi
  if [ "${missing_up}" = "1" ] || [ "${missing_amem}" = "1" ]; then
    local bflag="--upstream-only"
    if [ "${missing_amem}" = "1" ] && [ "${missing_up}" = "1" ]; then
      bflag=""
    elif [ "${missing_amem}" = "1" ]; then
      bflag="--amem-only"
    fi
    echo ">>> [BUILD] Ensuring baseline (${bflag:-all}) is compiled into ${bundle} ..."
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

  INCLUDE_UPSTREAM="${INCLUDE_UPSTREAM:-1}"
  INCLUDE_AMEM="${INCLUDE_AMEM:-0}"
  GROUPS_FILTER="${VCOMM_GROUPS:-all}"
  EXPLICIT_SYSTEMS="${SYSTEMS:-}"
  for arg in "$@"; do
    case "${arg}" in
      --include-upstream) INCLUDE_UPSTREAM=1 ;;
      --include-amem)     INCLUDE_AMEM=1 ;;
      --systems=*)        EXPLICIT_SYSTEMS="${arg#*=}" ;;
      --groups=*)         GROUPS_FILTER="${arg#*=}" ;;
    esac
  done

  GPUS_PER_NODE="${GPUS_PER_NODE:-$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)}"
  [ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
  WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

  NCCL_CHANNELS="${NCCL_CHANNELS:-8}"
  DEEPEP_NVL_MB="${DEEPEP_NVL_MB:-1024}"
  DEEPEP_RDMA_MB="${DEEPEP_RDMA_MB:-2040}"
  RDMA_GROUPS="${RDMA_GROUPS:-6}"
  ITERS="${ITERS:-5}"
  AMEM_TIMEOUT="${AMEM_TIMEOUT:-60}"
  BASELINE_TIMEOUT="${BENCH_TIMEOUT:-90}"
  VCOMM_TIMEOUT="${VCOMM_TIMEOUT:-${BENCH_TIMEOUT:-120}}"
  AMEM_FREE_TAG="${AMEM_NCCL_OFFLOAD_FREE_TAG:-7}"
  DEEPEP_BACKEND="${DEEPEP_BACKEND:-auto}"
  BASE_PORT="${BASE_PORT:-29540}"
  BUNDLE="${BASELINE_BUNDLE_DIR:-/opt/vcomm_baselines}"

  if [ -n "${EXPLICIT_SYSTEMS}" ]; then
    IFS=',' read -r -a SYSTEMS_ARR <<< "${EXPLICIT_SYSTEMS}"
    INCLUDE_UPSTREAM=0
    INCLUDE_AMEM=0
    for s in "${SYSTEMS_ARR[@]}"; do
      [ "${s}" = "Upstream_NCCL_232" ] && INCLUDE_UPSTREAM=1
      [ "${s}" = "Ant_AMem" ] && INCLUDE_AMEM=1
    done
  else
    SYSTEMS_ARR=()
    [ "${INCLUDE_AMEM}" = "1" ] && SYSTEMS_ARR+=("Ant_AMem")
    [ "${INCLUDE_UPSTREAM}" = "1" ] && SYSTEMS_ARR+=("Upstream_NCCL_232")
    SYSTEMS_ARR+=("VComm")
  fi

  ensure_local_vcomm_and_baselines "${INCLUDE_UPSTREAM}" "${INCLUDE_AMEM}"

  RUN_JSON_DIR="${VCOMM_OUT_DIR}/logs/amem_vs_vcomm/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
  mkdir -p "${RUN_JSON_DIR}"

  REAL_HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
  NODE_HOST_OVR="${VCOMM_HOSTNAME_OVERRIDE:-${REAL_HOST}-node${NODE_RANK}}"
  CLEAN_LD="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -vE '(/opt/vcomm|vcomm_nccl|vcomm_pool)' | paste -sd: - || true)"
  SYS_PRELOAD="$(echo "${LD_PRELOAD:-}" | tr ',:' '\n' | grep -vE '(^$|libvcomm|libnccl|libamem|torch_memory_saver)' | paste -sd: - || true)"
  SHIM_SO=""
  [ -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] && SHIM_SO="/opt/vcomm/lib/libvcomm_hostname_shim.so"
  BASE_PRELOAD=""
  for _p in "${SYS_PRELOAD}" "${SHIM_SO}"; do
    [ -n "${_p}" ] && BASE_PRELOAD="${BASE_PRELOAD:+${BASE_PRELOAD}:}${_p}"
  done
  CUDA_LIB="${CUDA_HOME:-/usr/local/cuda}/lib64"

  COMMON_NET_ENV=(
    "OMP_NUM_THREADS=1"
    "PYTHONUNBUFFERED=1"
    "PYTHONDONTWRITEBYTECODE=1"
    "EP_SUPPRESS_NCCL_CHECK=1"
    "VCOMM_HOSTNAME_OVERRIDE=${NODE_HOST_OVR}"
    "NCCL_CUMEM_ENABLE=1"
    "NCCL_GIN_ENABLE=1"
    "NCCL_NET_GDR_LEVEL=SYS"
    "NCCL_NET_PLUGIN=none"
    "NCCL_PROFILER_PLUGIN=none"
    "NCCL_TUNER_PLUGIN=none"
    "NCCL_ENV_PLUGIN=none"
    "NCCL_MNNVL_ENABLE=0"
    "NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-1}"
    "NCCL_NVLS_ENABLE=${NCCL_NVLS_ENABLE:-0}"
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
    "NVSHMEM_ENABLE_NIC_PE_MAPPING=${VCOMM_NVSHMEM_NIC_PE_MAPPING:-0}"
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
    "deepep_v2:G5_DeepEP_V2:G5_${TAG}_DeepEP_V2"
    "mix:G4_All_Mix:G4_${TAG}_All_Mix"
  )

  echo "================================================================================"
  echo "  4-Memory-Type Reclamation Benchmark (torchrun): ${SYSTEMS_ARR[*]}"
  echo "  Cluster : ${NUM_NODES}x${GPUS_PER_NODE} = ${WORLD_SIZE} H20 GPUs | NodeRank=${NODE_RANK} (${NODE_HOST_OVR}) | Master=${MASTER_ADDR}"
  echo "  Config  : NCCL=${NCCL_CHANNELS}ch | DeepEP NVL=${DEEPEP_NVL_MB}MB + RDMA=${DEEPEP_RDMA_MB}MB | Iters=${ITERS}"
  echo "================================================================================"

  PORT="${BASE_PORT}"
  RUN_SEQ=0
  for gspec in "${ALL_GROUPS[@]}"; do
    IFS=':' read -r SHORT_K GID DISP_ID <<< "${gspec}"
    if [ "${GROUPS_FILTER}" != "all" ] && [[ ",${GROUPS_FILTER,,}," != *",${SHORT_K},"* ]] && [[ ",${GROUPS_FILTER,,}," != *",${GID,,},"* ]] && ! ( [ "${SHORT_K}" = "deepep_v2" ] && ( [[ ",${GROUPS_FILTER,,}," == *",deepepv2,"* ]] || [[ ",${GROUPS_FILTER,,}," == *",v2,"* ]] ) ); then
      continue
    fi
    for SYS_NAME in "${SYSTEMS_ARR[@]}"; do
      RUN_SEQ=$(( RUN_SEQ + 1 ))
      PORT=$(( PORT + 1 ))
      bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
      rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true

      JSON_OUT="${RUN_JSON_DIR}/${DISP_ID}_${SYS_NAME}.json"
      ST_OUT="${RUN_JSON_DIR}/${DISP_ID}_${SYS_NAME}.status"
      rm -f "${JSON_OUT}" "${ST_OUT}"

      SYS_ENV=("${COMMON_NET_ENV[@]}")
      TLIM="${VCOMM_TIMEOUT}"
      if [ "${SYS_NAME}" = "Ant_AMem" ]; then
        TLIM="${AMEM_TIMEOUT}"
        AMEM_PRE="${BASE_PRELOAD:+${BASE_PRELOAD}:}${BUNDLE}/amem/libamem_nccl.so.1:${BUNDLE}/amem/libnccl.so.2"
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
        TLIM="${BASELINE_TIMEOUT}"
        SYS_ENV+=(
          "LD_PRELOAD=${BASE_PRELOAD:+${BASE_PRELOAD}:}/opt/vcomm/lib/libvcomm_pg_hook.so:${BUNDLE}/upstream_nccl/libnccl.so.2.32.7"
          "LD_LIBRARY_PATH=${BUNDLE}/upstream_nccl:${CUDA_LIB}${CLEAN_LD:+:${CLEAN_LD}}"
          "VLLM_NCCL_SO_PATH=${BUNDLE}/upstream_nccl/libnccl.so.2.32.7"
          "VCOMM_AUTOLOAD=0"
          "VCOMM_ENABLE_OFFLOAD=0"
          "VCOMM_POOL_ENABLE_OFFLOAD=0"
        )
      else
        SYS_ENV+=(
          "LD_PRELOAD=${BASE_PRELOAD:+${BASE_PRELOAD}:}/opt/vcomm/lib/libvcomm_pg_hook.so:/opt/vcomm/lib/libnccl.so.2.32.7"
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

      bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
      if [ "${NODE_RANK}" = "0" ]; then
        SYS_CSV="$(IFS=,; echo "${SYSTEMS_ARR[*]}")"
        VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" \
          --num-nodes "${NUM_NODES}" \
          --gpus-per-node "${GPUS_PER_NODE}" \
          --systems "${SYS_CSV}" \
          --groups "all" \
          --out-dir "${VCOMM_OUT_DIR}" \
          --summarize-json-dir "${RUN_JSON_DIR}" >/dev/null 2>&1 || true
      fi
      sleep 3
    done
  done

  if [ "${NODE_RANK}" = "0" ]; then
    SYS_CSV="$(IFS=,; echo "${SYSTEMS_ARR[*]}")"
    VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" \
      --num-nodes "${NUM_NODES}" \
      --gpus-per-node "${GPUS_PER_NODE}" \
      --systems "${SYS_CSV}" \
      --groups "all" \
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
NEED_UP=1
NEED_AMEM="${INCLUDE_AMEM:-0}"
for ((i = 1; i <= $#; i++)); do
  arg="${!i}"
  case "${arg}" in
    --num-nodes=*)      NUM_NODES_CUR="${arg#*=}" ;;
    --num-nodes)        j=$(( i + 1 )); [ "${j}" -le "$#" ] && NUM_NODES_CUR="${!j}" ;;
    --include-upstream) NEED_UP=1 ;;
    --include-amem)     NEED_AMEM=1 ;;
  esac
done
export NUM_NODES="${NUM_NODES_CUR}"

ensure_local_vcomm_and_baselines "${NEED_UP}" "${NEED_AMEM}"

echo "========================================================================"
echo ">>> 4x8 H20 (32 GPUs) 4-Memory-Type Reclamation: Upstream_NCCL_232 vs VComm"
echo ">>> Cluster : NUM_NODES=${NUM_NODES}, MASTER_IP=${MASTER_IP}"
echo ">>> Targets : 1) P2P  2) RDMA_Buffer  3) DeepEP  4) DeepEP_V2  5) All_Mix"
if [ "${NUM_NODES}" -gt 1 ]; then
  echo ">>> 若从节点尚未启动常驻 Worker，请在 Node 1..$((NUM_NODES - 1)) 粘贴执行："
  for ((r = 1; r < NUM_NODES; r++)); do
    echo "  [Node ${r}]: cd ${REPO_ROOT} && bash scripts/h20_32gpu/clean_gpu.sh && nohup env MASTER_IP=${MASTER_IP} NODE_RANK=${r} bash scripts/h20_32gpu/start_worker.sh </dev/null >/tmp/vcomm_worker.log 2>&1 &"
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
    "if curl -fsSI --connect-timeout 2 https://mirrors.tencent.com >/dev/null 2>&1; then "
    "  git config --global url.'https://mirrors.tencent.com/github.com/'.insteadOf 'https://github.com/' || true; "
    "fi; "
    "git fetch origin main && git reset --hard origin/main && "
    "bash scripts/h20_32gpu/clean_gpu.sh --keep-worker >/dev/null 2>&1 || true; "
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

echo "=== [2/2] Running 4-Memory-Type Reclamation Evaluation ==="
exec python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" "$@"
