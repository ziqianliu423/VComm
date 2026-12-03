#!/usr/bin/env bash
# ==============================================================================
# One-Command VComm 4-Group Ablation Study Launcher
# (`VComm-Base (Bilateral Only)` -> `VComm-Base` -> `+Opt1+2+3` -> `+Opt1+2+3+4 / VComm-Fast`)
#
# Runs ONE fixed complex 5D-Parallel + Colocated RL multi-buffer setting covering
# ALL GPU communication buffer types simultaneously:
#   - 10 orthogonal NCCL ProcessGroups (8 on 1-node fallback):
#       * Pure Intra-Node NVLink P2P:
#           tp_intra4 (4-GPU TP + AlltoAll), tp_intra8_nvl (8-GPU NVL + multi-hop P2P),
#           cp_intra2_p2p (2-GPU Ring-Attn P2P), etp_intra2_p2p (stride-2 Expert-TP P2P)
#       * Pure Cross-Node GPUDirect RDMA (0 intra-node peers):
#           pp_rdma_rail (rail-aligned Send/Recv + AlltoAll), edp_rdma_xrail (staggered cross-rail RDMA/PXN)
#       * Hybrid Cross-Node RDMA + Intra-Node P2P:
#           world_global (full cluster AR + Ring P2P), dp_attn_rdma (FSDP RS+AG+AR),
#           ep_moe_hybrid (full-mesh hybrid AlltoAll), rl_wsync_bcast (RL Broadcast + AR)
#   - 1 Real DeepEP V1 Hybrid Buffer (`deep_ep.Buffer`: NVLink CUDA IPC + NVSHMEM IBGDA RDMA,
#     default 512 MB NVL + 1024 MB RDMA, clamped <= 2040 MB)
#
# 4-Group Ablation Matrix:
#   0. vcomm-base-bilateral (0,0,0,0, ep_offload=0) : VComm-Base supporting ONLY bilateral NCCL (RDMA + P2P);
#                                                     one-sided DeepEP V1 stays pinned in HBM during sleep
#   1. vcomm-base           (0,0,0,0, ep_offload=1) : Full Layer-1 offload mechanism (+One-Sided DeepEP V1)
#   2. vcomm-opt123         (1,1,1,0, ep_offload=1) : + Opt 1+2+3 (Packed STATEFUL + 4KB P2P + SuperSlab VMM/IPC +
#                                                     Umbrella MR + GPU/CPU Overlap + DeepEP Batched Access; serial)
#   3. vcomm-fast           (1,1,1,1, ep_offload=1) : + Opt 1+2+3+4 (Unified Multi-Pool Batch + WithWorld Barrier +
#                                                     Fused AllGather + Parallel UDS + Skip Redundant EP Barrier #2)
#
# Usage Mode 1 — Zero-SSH Master (recommended when workers run `start_worker.sh`):
#   # 2x8 H20 (16 GPUs, default):
#   bash scripts/h20_32gpu/run_vcomm_ablation.sh --num-nodes 2
#   # 4x8 H20 (32 GPUs):
#   bash scripts/h20_32gpu/run_vcomm_ablation.sh --num-nodes 4
#
# Usage Mode 2 — Direct `torchrun` (no `start_worker.sh` needed):
#   # Node 0 (Master, e.g. 28.49.193.42):
#   bash scripts/h20_32gpu/run_vcomm_ablation.sh --torchrun 4 0 28.49.193.42
#   # Nodes 1..3 (Workers):
#   bash scripts/h20_32gpu/run_vcomm_ablation.sh --torchrun 4 <node_rank> 28.49.193.42
#
# Optional env overrides:
#   NCCL_CHANNELS=8  NVLS_ENABLE=0  DEEPEP_NVL_MB=512  DEEPEP_RDMA_MB=1024  ITERS=5  BASE_ITERS=3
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
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      echo "$b"
    fi
  done | sort -V
}

_vcomm_src_hash() {
  for p in "$@"; do
    find "${p}" -type f \( -name '*.cc' -o -name '*.cu' -o -name '*.cpp' -o -name '*.c' -o -name '*.h' \) -print0 2>/dev/null \
      | LC_ALL=C sort -z \
      | while IFS= read -r -d '' f; do
          printf 'PATH %s\n' "${f}"
          tr -d '\r' < "${f}"
        done
  done | sha256sum | awk '{print $1}'
}

rebuild_vcomm_libs_if_needed() {
  mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm /opt/vcomm/.build_stamps
  local cc_bin
  cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  if [ ! -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] || \
     [ "${SCRIPT_DIR}/vcomm_hostname_shim.c" -nt /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
    echo ">>> [REBUILD] Updating libvcomm_hostname_shim.so ..."
    "${cc_bin}" -x c -shared -fPIC -O2 -o "/opt/vcomm/lib/libvcomm_hostname_shim.so.tmp.$$" "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl
    mv -f "/opt/vcomm/lib/libvcomm_hostname_shim.so.tmp.$$" /opt/vcomm/lib/libvcomm_hostname_shim.so
  fi

  local nccl_stamp_file="/opt/vcomm/.build_stamps/abl_nccl.sha256"
  local nccl_hash_cur
  nccl_hash_cur="$(_vcomm_src_hash "${REPO_ROOT}/vcomm_nccl/src" "${REPO_ROOT}/vcomm_pool/include")"
  if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ] && [ ! -f "${nccl_stamp_file}" ]; then
    printf '%s\n' "${nccl_hash_cur}" > "${nccl_stamp_file}"
  fi
  if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || \
     [ "$(cat "${nccl_stamp_file}" 2>/dev/null || echo none)" != "${nccl_hash_cur}" ]; then
    echo ">>> [REBUILD] Detected missing or updated vcomm_nccl C++/CUDA sources; rebuilding VComm stack ..."
    SKIP_BASHRC=1 bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --no-slime --prefix=/opt/vcomm
    printf '%s\n' "${nccl_hash_cur}" > "${nccl_stamp_file}"
  fi

  if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
    local cuda_home_cur="${CUDA_HOME:-/usr/local/cuda}"
    if [ ! -d "${cuda_home_cur}/include" ]; then
      for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
        if [ -d "${cand}/include" ]; then cuda_home_cur="${cand}"; break; fi
      done
    fi

    local pool_stamp_file="/opt/vcomm/.build_stamps/abl_pool.sha256"
    local pool_hash_cur
    pool_hash_cur="$(_vcomm_src_hash "${REPO_ROOT}/vcomm_pool/src" "${REPO_ROOT}/vcomm_pool/include")"
    if [ -f /opt/vcomm/lib/libvcomm_pool.so ] && [ ! -f "${pool_stamp_file}" ]; then
      printf '%s\n' "${pool_hash_cur}" > "${pool_stamp_file}"
    fi
    if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
       [ "$(cat "${pool_stamp_file}" 2>/dev/null || echo none)" != "${pool_hash_cur}" ] || \
       ! strings /opt/vcomm/lib/libvcomm_pool.so 2>/dev/null | grep -q "UMR CQE error"; then
      echo ">>> [REBUILD] Updating libvcomm_pool.so ..."
      make -C "${REPO_ROOT}/vcomm_pool" build/libvcomm_pool.so CUDA_HOME="${cuda_home_cur}"
      cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/lib/libvcomm_pool.so
      cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
      printf '%s\n' "${pool_hash_cur}" > "${pool_stamp_file}"
      local py_nccl_dir
      py_nccl_dir="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
      if [ -n "${py_nccl_dir}" ] && [ -d "${py_nccl_dir}" ]; then
        cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${py_nccl_dir}/libvcomm_pool.so"
      fi
    fi

    local hook_stamp_file="/opt/vcomm/.build_stamps/abl_pyhook.sha256"
    local hook_hash_cur
    hook_hash_cur="$(_vcomm_src_hash "${REPO_ROOT}/python/vcomm/csrc" "${REPO_ROOT}/vcomm_pool/include")"
    if [ -f /opt/vcomm/lib/libvcomm_pg_hook.so ] && [ ! -f "${hook_stamp_file}" ]; then
      printf '%s\n' "${hook_hash_cur}" > "${hook_stamp_file}"
    fi
    if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
       [ "$(cat "${hook_stamp_file}" 2>/dev/null || echo none)" != "${hook_hash_cur}" ] || \
       ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_deepep_tag_local_chunks || \
       ! strings /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q "VCOMM_POOL_OPT_UMBRELLA"; then
      echo ">>> [REBUILD] Updating libvcomm_pg_hook.so ..."
      mkdir -p "${REPO_ROOT}/python/vcomm/lib"
      make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${cuda_home_cur}" || true
      make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${cuda_home_cur}" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
      printf '%s\n' "${hook_hash_cur}" > "${hook_stamp_file}"
    fi
    cp -f "${REPO_ROOT}/python/vcomm/"*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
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
BOND_LIST="$(detect_roce_bond_list || true)"
ROCE_HCAS=""
NVSHMEM_HCAS=""
if [ -n "${BOND_LIST}" ]; then
  ROCE_HCAS="=$(echo "${BOND_LIST}" | paste -sd, -)"
  NVSHMEM_HCAS="$(echo "${BOND_LIST}" | awk '{printf "%s%s:1", (NR>1?",":""), $1}')"
fi

export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
mkdir -p "${VCOMM_OUT_DIR}/results" "${VCOMM_OUT_DIR}/logs/vcomm_ablation"

# ==============================================================================
# MODE 2: Direct `torchrun` execution (`--torchrun NUM_NODES NODE_RANK MASTER_ADDR`)
# ==============================================================================
if [ "${1:-}" = "--torchrun" ]; then
  shift
  NUM_NODES="${1:-2}"
  NODE_RANK="${2:-0}"
  MASTER_ADDR="${3:-${MY_IP}}"
  shift $(( $# >= 3 ? 3 : $# )) || true
  EXTRA_WORKER_ARGS=("$@")

  GPUS_PER_NODE="${GPUS_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')}"
  [ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
  WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

  NCCL_CHANNELS="${NCCL_CHANNELS:-8}"
  DEEPEP_NVL_MB="${DEEPEP_NVL_MB:-512}"
  DEEPEP_RDMA_MB="${DEEPEP_RDMA_MB:-1024}"
  ITERS="${ITERS:-5}"
  BASE_ITERS="${BASE_ITERS:-3}"
  NVLS_ENABLE="${NVLS_ENABLE:-0}"
  DEEPEP_BACKEND="${DEEPEP_BACKEND:-v1_hybrid}"
  BASE_PORT="${BASE_PORT:-29641}"

  bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
  rebuild_vcomm_libs_if_needed

  RUN_DIR="${VCOMM_OUT_DIR}/logs/vcomm_ablation/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
  mkdir -p "${RUN_DIR}"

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
    "EP_SUPPRESS_NCCL_CHECK=1"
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
    "NCCL_BUFFSIZE=4194304"
    "NCCL_MIN_NCHANNELS=${NCCL_CHANNELS}"
    "NCCL_MAX_NCHANNELS=${NCCL_CHANNELS}"
    "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-${SOCK_IF}}"
    "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-${SOCK_IF}}"
    "NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}"
    "NCCL_IB_TC=${NCCL_IB_TC:-160}"
    "NCCL_IB_QPS_PER_CONNECTION=${NCCL_IB_QPS_PER_CONNECTION:-4}"
    "NVSHMEM_IB_GID_INDEX=${NVSHMEM_IB_GID_INDEX:-3}"
    "NVSHMEM_IB_ENABLE_IBGDA=1"
    "NVSHMEM_IB_TRAFFIC_CLASS=${NVSHMEM_IB_TRAFFIC_CLASS:-160}"
    "NVSHMEM_ENABLE_NIC_PE_MAPPING=${VCOMM_NVSHMEM_NIC_PE_MAPPING:-0}"
    "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}"
    "VCOMM_AUTOLOAD=1"
    "VCOMM_ENABLE_OFFLOAD=1"
    "VCOMM_POOL_ENABLE_OFFLOAD=1"
    "VCOMM_POOL_STATEFUL_RESIDENT_MB=0"
    "VCOMM_RESUME_PROF=1"
  )
  if [ -n "${ROCE_HCAS}" ]; then
    COMMON_ENV+=("NCCL_IB_HCA=${NCCL_IB_HCA:-${ROCE_HCAS}}")
  fi
  if [ -n "${NVSHMEM_HCAS}" ]; then
    COMMON_ENV+=("NVSHMEM_HCA_LIST=${NVSHMEM_HCA_LIST:-${NVSHMEM_HCAS}}" "NVSHMEM_IB_HCA=${NVSHMEM_IB_HCA:-${NVSHMEM_HCAS}}")
  fi

  # 4-Group Ablation: config:opt1:opt2:opt3:opt4:ep_final_barrier:ep_offload:iters
  # Group 0 isolates bilateral-only VComm-Base (NCCL RDMA + P2P); Group 1 adds one-sided DeepEP;
  # Group 2 adds Intra-Pool Opt1+2+3; Group 3 adds Cross-Pool Opt4.
  CONFIG_SPECS=(
    "vcomm-base-bilateral:0:0:0:0:1:0:${BASE_ITERS}"
    "vcomm-base:0:0:0:0:1:1:${BASE_ITERS}"
    "vcomm-opt123:1:1:1:0:1:1:${ITERS}"
    "vcomm-fast:1:1:1:1:0:1:${ITERS}"
  )

  echo "================================================================================"
  echo "  VComm 4-Group Ablation Study (torchrun): Bilateral-Only -> VComm-Base -> +Opt1+2+3 -> VComm-Fast"
  echo "  Cluster : ${NUM_NODES} node(s) x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs | NodeRank=${NODE_RANK} (${NODE_HOST_OVR}) | Master=${MASTER_ADDR}"
  echo "  Setting : 10 Orthogonal NCCL Groups (P2P + RDMA + Hybrid, ${NCCL_CHANNELS}ch) + 1x Real DeepEP V1 Hybrid (NVL=${DEEPEP_NVL_MB}MB, RDMA=${DEEPEP_RDMA_MB}MB)"
  echo "================================================================================"

  ABLATION_TIMEOUT="${ABLATION_TIMEOUT:-${BENCH_TIMEOUT:-600}}"
  ABLATION_CONFIGS_FILTER="${ABLATION_CONFIGS:-all}"
  CFG_IDX=0
  for spec in "${CONFIG_SPECS[@]}"; do
    PORT=$(( BASE_PORT + CFG_IDX ))
    CFG_IDX=$(( CFG_IDX + 1 ))
    IFS=':' read -r CFG OPT1 OPT2 OPT3 OPT4 EP_BAR2 EP_OFFLOAD N_IT <<< "${spec}"
    if [ "${ABLATION_CONFIGS_FILTER}" != "all" ]; then
      MATCH_CFG=0
      IFS=',' read -r -a _want_list <<< "${ABLATION_CONFIGS_FILTER}"
      for _w in "${_want_list[@]}"; do
        _w_trim="${_w//[[:space:]]/}"
        case "${_w_trim}" in
          bilateral|base-bilateral|vcomm-bilateral|vcomm-base-bilateral|vcomm-base-nccl) _w_canon="vcomm-base-bilateral" ;;
          base|vcomm-base) _w_canon="vcomm-base" ;;
          opt1|vcomm-base+opt1|opt123|vcomm-opt123) _w_canon="vcomm-opt123" ;;
          opt1234|vcomm-opt1234|fast|vcomm-fast) _w_canon="vcomm-fast" ;;
          *) _w_canon="${_w_trim}" ;;
        esac
        if [ "${_w_canon}" = "${CFG}" ]; then
          MATCH_CFG=1
          break
        fi
      done
      if [ "${MATCH_CFG}" = "0" ]; then
        continue
      fi
    fi
    bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
    rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* "${RUN_DIR}/${CFG}.json" "${RUN_DIR}/${CFG}.status" 2>/dev/null || true
    echo ""
    echo ">>> [${CFG}] opts=(${OPT1},${OPT2},${OPT3},${OPT4}) ep_bar2=${EP_BAR2} ep_offload=${EP_OFFLOAD} iters=${N_IT} port=${PORT} timeout=${ABLATION_TIMEOUT}s ..."
    CFG_ENV=(
      "${COMMON_ENV[@]}"
      "VCOMM_ENABLE_DEEPEP_OFFLOAD=${EP_OFFLOAD}"
      "VCOMM_POOL_OPT_CTRL_COMPACT=${OPT1}"
      "VCOMM_POOL_OPT_SUPERSLAB=${OPT2}"
      "VCOMM_POOL_OPT_UMBRELLA=${OPT3}"
      "VCOMM_POOL_OPT_BATCH=${OPT4}"
      "VCOMM_DEEPEP_RESUME_FINAL_BARRIER=${EP_BAR2}"
    )
    W_ARGS=(
      "--config=${CFG}"
      "--iters=${N_IT}"
      "--nvl-mb=${DEEPEP_NVL_MB}"
      "--rdma-mb=${DEEPEP_RDMA_MB}"
      "--deepep-backend=${DEEPEP_BACKEND}"
      "--out-json=${RUN_DIR}/${CFG}.json"
    )
    W_ARGS+=(${EXTRA_WORKER_ARGS[@]+"${EXTRA_WORKER_ARGS[@]}"})
    set +e
    timeout -k 5 "${ABLATION_TIMEOUT}" env "${CFG_ENV[@]}" torchrun \
      --nnodes="${NUM_NODES}" \
      --nproc_per_node="${GPUS_PER_NODE}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" \
      --master_port="${PORT}" \
      "${REPO_ROOT}/benchmarks/h20_32gpu/eval_vcomm_ablation.py" \
      "${W_ARGS[@]}" 2>&1 | tee "${RUN_DIR}/${CFG}.log"
    RC="${PIPESTATUS[0]}"
    set -e
    if [ "${RC}" = "124" ] || [ "${RC}" = "137" ]; then
      echo "DEADLOCK_TIMEOUT" > "${RUN_DIR}/${CFG}.status"
      echo "  [WARN] ${CFG} timed out after ${ABLATION_TIMEOUT}s -> DEADLOCK_TIMEOUT"
    elif [ "${RC}" != "0" ] && [ ! -f "${RUN_DIR}/${CFG}.json" ]; then
      echo "ERROR" > "${RUN_DIR}/${CFG}.status"
      echo "  [WARN] ${CFG} exited with rc=${RC} -> ERROR"
    fi
    bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
    if [ "${NODE_RANK}" = "0" ]; then
      VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_vcomm_ablation.py" \
        --num-nodes "${NUM_NODES}" \
        --gpus-per-node "${GPUS_PER_NODE}" \
        --iters "${ITERS}" \
        --base-iters "${BASE_ITERS}" \
        --nccl-channels "${NCCL_CHANNELS}" \
        --nvls-enable "${NVLS_ENABLE}" \
        --nvl-mb "${DEEPEP_NVL_MB}" \
        --rdma-mb "${DEEPEP_RDMA_MB}" \
        --deepep-backend "${DEEPEP_BACKEND}" \
        --out-dir "${VCOMM_OUT_DIR}" \
        --summarize-json-dir "${RUN_DIR}" >/dev/null 2>&1 || true
    fi
    sync 2>/dev/null || true
    sleep 4
  done

  if [ "${NODE_RANK}" = "0" ]; then
    VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_vcomm_ablation.py" \
      --num-nodes "${NUM_NODES}" \
      --gpus-per-node "${GPUS_PER_NODE}" \
      --iters "${ITERS}" \
      --base-iters "${BASE_ITERS}" \
      --nccl-channels "${NCCL_CHANNELS}" \
      --nvls-enable "${NVLS_ENABLE}" \
      --nvl-mb "${DEEPEP_NVL_MB}" \
      --rdma-mb "${DEEPEP_RDMA_MB}" \
      --deepep-backend "${DEEPEP_BACKEND}" \
      --out-dir "${VCOMM_OUT_DIR}" \
      --summarize-json-dir "${RUN_DIR}"
  fi
  exit 0
fi

# ==============================================================================
# MODE 1: Zero-SSH Master Orchestrator (default)
# ==============================================================================
NUM_NODES_ARG=""
EXTRA_ARGS=()
if [ $# -ge 1 ] && [[ "$1" =~ ^[0-9]+$ ]]; then
  NUM_NODES_ARG="$1"
  shift
fi
while [ $# -gt 0 ]; do
  case "$1" in
    --num-nodes)
      NUM_NODES_ARG="${2:?--num-nodes requires an integer}"
      shift 2
      ;;
    --num-nodes=*)
      NUM_NODES_ARG="${1#*=}"
      shift
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

export NUM_NODES="${NUM_NODES_ARG:-${NUM_NODES:-2}}"
export MASTER_IP="${MASTER_IP:-${MY_IP}}"
export PYTHONDONTWRITEBYTECODE=1
export EP_SUPPRESS_NCCL_CHECK=1
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_NET_PLUGIN=none
export NCCL_PROFILER_PLUGIN=none
export NCCL_TUNER_PLUGIN=none
export NCCL_ENV_PLUGIN=none
export NCCL_MNNVL_ENABLE=0
export NCCL_NVLS_ENABLE="${NVLS_ENABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${SOCK_IF}}"
export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${SOCK_IF}}"
export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
export NCCL_IB_TC="${NCCL_IB_TC:-160}"
export NCCL_IB_QPS_PER_CONNECTION="${NCCL_IB_QPS_PER_CONNECTION:-4}"
export NVSHMEM_ENABLE_NIC_PE_MAPPING="${VCOMM_NVSHMEM_NIC_PE_MAPPING:-0}"
if [ -n "${ROCE_HCAS}" ] && [ -z "${NCCL_IB_HCA:-}" ]; then
  export NCCL_IB_HCA="${ROCE_HCAS}"
fi
if [ -n "${NVSHMEM_HCAS}" ] && [ -z "${NVSHMEM_HCA_LIST:-}" ]; then
  export NVSHMEM_HCA_LIST="${NVSHMEM_HCAS}"
fi

# Lock-free cleanup on Node 0 (avoids pkill -f / pgrep -f hanging on D-state processes)
bash "${SCRIPT_DIR}/clean_gpu.sh" >/dev/null 2>&1 || true
sleep 1

echo "========================================================================"
echo ">>> VComm 4-Group Ablation Study: Bilateral-Only -> VComm-Base -> +Opt1+2+3 -> VComm-Fast"
echo ">>> Cluster: NUM_NODES=${NUM_NODES}, MASTER_IP=${MASTER_IP}"
echo ">>> Setting: 10 Orthogonal NCCL Groups (P2P + RDMA + Hybrid) + 1x Real DeepEP V1 Hybrid Buffer"
if [ "${NUM_NODES}" -gt 1 ]; then
  echo ">>> 若从节点尚未运行 worker，请在其余 $((NUM_NODES - 1)) 台节点分别执行："
  for ((r = 1; r < NUM_NODES; r++)); do
    echo "【从节点 ${r}】:"
    echo "  git config --global url.\"https://mirrors.tencent.com/github.com/\".insteadOf \"https://github.com/\" && mkdir -p /root/workspace && cd /root/workspace && ([ -d VComm ] || git clone https://github.com/ziqianliu423/VComm.git) && cd VComm && git fetch origin main && git reset --hard origin/main && bash scripts/h20_32gpu/auto_cluster.sh worker ${MASTER_IP} ${r}"
  done
  echo ">>> (如果从节点已连着 start_worker.sh，本脚本会自动 Zero-SSH 拉取最新代码)"
fi
echo "========================================================================"

if [ "${NUM_NODES}" -gt 1 ]; then
  echo "=== [1/2] Syncing latest git main to Worker Nodes 1..$((NUM_NODES - 1)) via Zero-SSH ==="
  python3 - <<'PY'
import os, sys
sys.path.insert(0, "scripts/h20_32gpu")
from zero_ssh_coordinator import ClusterController

n_nodes = int(os.environ.get("NUM_NODES", "2"))
ctrl = ClusterController(
    master_ip=os.environ["MASTER_IP"],
    ctrl_port=int(os.environ.get("MASTER_CTRL_PORT", "29600")),
    num_nodes=n_nodes,
)
ctrl.start_and_wait_for_workers(start_local_rank0=True)
sync_cmd = (
    "bash scripts/h20_32gpu/clean_gpu.sh --keep-worker >/dev/null 2>&1 || true; "
    "git config --global url.'https://mirrors.tencent.com/github.com/'.insteadOf 'https://github.com/'; "
    "git fetch origin main && git reset --hard origin/main"
)
res = ctrl.run_single_per_node(range(1, n_nodes), ["bash", "-lc", sync_cmd], cwd=os.getcwd(), label="git_sync_workers")
for nr, r in sorted(res.items()):
    print(f"  [Node {nr} git sync] rc={r['rc']} {r['stderr'].strip()}")
    if r["rc"] != 0:
        ctrl.shutdown_all()
        sys.exit(r["rc"])
ctrl.shutdown_all()
PY
  sleep 2
fi

echo "=== [2/2] Running 4-Group Ablation (vcomm-base-bilateral -> vcomm-base -> vcomm-opt123 -> vcomm-fast) ==="
exec python3 "${SCRIPT_DIR}/run_vcomm_ablation.py" \
  --master-ip "${MASTER_IP}" \
  --num-nodes "${NUM_NODES}" \
  --out-dir "${VCOMM_OUT_DIR}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
