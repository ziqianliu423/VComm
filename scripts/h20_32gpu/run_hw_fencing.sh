#!/usr/bin/env bash
# ==============================================================================
# VComm ConnectX-7 Hardware Sleep Fencing Experiment Launcher
# (`scripts/h20_32gpu/run_hw_fencing.sh`)
#
# Runs `benchmarks/h20_32gpu/eval_hw_fencing.cu` across Node 0 (Victim/Target
# GPU + 8-GPU Node Scalability) and Node 1 (8-QP GPUDirect RDMA Initiator):
#   - Exp 1: In-flight & stray one-sided RDMA Write isolation (`Sw_LocalTable`,
#            `Sw_RPC_Coop`, `Sw_RPC_SkewedPeer`, `Kernel_DirectDereg`,
#            `VComm_IMKey_LocalInv`) + Rollout KV Cache Canary check + Resume
#   - Exp 2: Sub-microsecond RDMA-calibrated transition timeline [-60, +800 us]
#   - Exp 3: 1-GPU & 8-GPU concurrent M={1,4,16,64} fencing scalability
#
# One-liner on Node 0 (when 4-node Ray cluster is online, zero SSH required):
#   SYNC_GIT=1 REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master fencing
#
# Direct 2-node execution without Ray:
#   # Node 0: bash scripts/h20_32gpu/run_hw_fencing.sh --torchrun 2 0 <NODE0_IP>
#   # Node 1: bash scripts/h20_32gpu/run_hw_fencing.sh --torchrun 2 1 <NODE0_IP>
# ==============================================================================

set -euo pipefail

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

detect_primary_rdma_hca() {
  # Outputs: "<GID_INDEX>|<FIRST_ACTIVE_HCA>"
  local gid="3"
  local first_hca=""

  for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    local b
    b="$(basename "$d")"
    [ "$b" = "mlx5_bond_0" ] && continue
    if grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
      first_hca="$b"
      gid="3"
      break
    fi
  done

  if [ -z "${first_hca}" ]; then
    for d in /sys/class/infiniband/*; do
      [ -d "$d/ports/1" ] || continue
      local b
      b="$(basename "$d")"
      [ "$b" = "mlx5_bond_0" ] && continue
      grep -q "ACTIVE" "$d/ports/1/state" 2>/dev/null || continue
      if grep -qi "InfiniBand" "$d/ports/1/link_layer" 2>/dev/null; then
        first_hca="$b"
        gid="0"
        break
      elif grep -q '^0000:0000:0000:0000:0000:ffff:' "$d/ports/1/gids/"* 2>/dev/null; then
        first_hca="$b"
        gid="3"
        break
      fi
    done
  fi
  echo "${gid}|${first_hca}"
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

if [ "${NUM_NODES}" -lt 2 ]; then
  echo "[ERROR] Hardware sleep fencing benchmark requires at least 2 nodes (got NUM_NODES=${NUM_NODES})."
  exit 1
fi

# Nodes 2..N-1 are not needed for the 2-node cross-RNIC fault injection + 8-GPU local node scaling
if [ "${NODE_RANK}" -ge 2 ]; then
  echo "[NodeRank=${NODE_RANK}] Idle participant for 2-node ConnectX-7 hardware fencing suite; exiting cleanly."
  exit 0
fi

bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true

CUDA_H="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -d "${CUDA_H}/include" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
    if [ -d "${cand}/include" ]; then
      CUDA_H="${cand}"
      break
    fi
  done
fi

if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] && [ ! -f "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" ]; then
  make -C "${REPO_ROOT}/vcomm_pool" -j 4 build/libvcomm_pool.so CUDA_HOME="${CUDA_H}"
fi

FENCE_BIN="/tmp/eval_hw_fencing"
echo "[NodeRank=${NODE_RANK}] Compiling ConnectX-7 hardware fencing benchmark (${FENCE_BIN}) ..."
make -C "${REPO_ROOT}/benchmarks/h20_32gpu" "${FENCE_BIN}" FENCE_BIN="${FENCE_BIN}" CUDA_HOME="${CUDA_H}" GPU_ARCH="${GPU_ARCH:-sm_90}"

RDMA_INFO="$(detect_primary_rdma_hca)"
DET_GID="${RDMA_INFO%%|*}"
PRIMARY_HCA="${RDMA_INFO#*|}"
GID_INDEX="${NCCL_IB_GID_INDEX:-${DET_GID}}"
export NCCL_IB_TC="${NCCL_IB_TC:-160}"

FENCE_PORT="${FENCE_PORT:-29810}"
FENCE_TRIALS="${FENCE_TRIALS:-16}"
FENCE_HEAP_MB="${FENCE_HEAP_MB:-64}"

export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
RES_DIR="${VCOMM_OUT_DIR}/results"
LOG_DIR="${VCOMM_OUT_DIR}/logs/hw_fencing"
mkdir -p "${RES_DIR}" "${LOG_DIR}" "${REPO_ROOT}/paper_eval/figures"

CMD_ARGS=(
  "${FENCE_BIN}"
  "--rank" "${NODE_RANK}"
  "--master-ip" "${MASTER_ADDR}"
  "--port" "${FENCE_PORT}"
  "--gid-index" "${GID_INDEX}"
  "--trials" "${FENCE_TRIALS}"
  "--heap-mb" "${FENCE_HEAP_MB}"
  "--out-dir" "${RES_DIR}"
)
if [ -n "${PRIMARY_HCA}" ]; then
  CMD_ARGS+=("--nic" "${PRIMARY_HCA}")
fi

echo "[NodeRank=${NODE_RANK}] Launching: ${CMD_ARGS[*]}"
if [ "${NODE_RANK}" = "0" ]; then
  env -u LD_PRELOAD "${CMD_ARGS[@]}" | tee "${LOG_DIR}/hw_fencing_rank0.log"
  for csv_name in hw_fencing_summary.csv hw_fencing_timeline.csv hw_fencing_scalability.csv; do
    if [ -f "${RES_DIR}/${csv_name}" ]; then
      cp -f "${RES_DIR}/${csv_name}" "${REPO_ROOT}/paper_eval/${csv_name}"
    fi
  done
  if [ -f "${REPO_ROOT}/paper_eval/plot_hw_fencing.py" ]; then
    echo "[NodeRank=0] Generating publication PDF/PNG figures via paper_eval/plot_hw_fencing.py ..."
    python3 "${REPO_ROOT}/paper_eval/plot_hw_fencing.py" \
      --input-dir "${RES_DIR}" \
      --out-dir "${RES_DIR}" || true
    for ext in pdf png; do
      if [ -f "${RES_DIR}/fig_hw_fencing_32gpu.${ext}" ]; then
        cp -f "${RES_DIR}/fig_hw_fencing_32gpu.${ext}" "${REPO_ROOT}/paper_eval/figures/fig_hw_fencing_32gpu.${ext}"
      fi
    done
  fi
else
  env -u LD_PRELOAD "${CMD_ARGS[@]}" 2>&1 | tee "${LOG_DIR}/hw_fencing_rank1.log"
fi
