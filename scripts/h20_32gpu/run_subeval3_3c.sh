#!/usr/bin/env bash
# ==============================================================================
# VComm 4x8 H20 (32-GPU) Sub-Eval 3C Launcher:
#   Virtualization Overhead Bill & 500-Cycle Cross-Layer Zero-Leak Audit (Table 2)
#
# Usage Mode 1 — Via Ray Cluster on Node 0 (recommended when Ray workers are online):
#   SYNC_GIT=1 REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master audit3c
#
# Usage Mode 2 — Direct multi-node `torchrun`:
#   # Node 0 (Master):
#   bash scripts/h20_32gpu/run_subeval3_3c.sh --torchrun 4 0 <MASTER_IP>
#   # Nodes 1..3 (Workers):
#   bash scripts/h20_32gpu/run_subeval3_3c.sh --torchrun 4 <node_rank> <MASTER_IP>
#
# Optional env overrides:
#   AUDIT_CYCLES=500   STEADY_SECONDS=60   EP_HEAP_MB=8192   BASE_PORT=29688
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

vhash_pool() {
  for q in "${REPO_ROOT}/vcomm_pool/src" "${REPO_ROOT}/vcomm_pool/include"; do
    if [ -d "$q" ]; then
      find "$q" -type f \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.c' -o -name '*.cu' \) \
        -print0 2>/dev/null | LC_ALL=C sort -z | while IFS= read -r -d '' f; do
          printf 'PATH %s\n' "${f#./}"
          tr -d '\r' < "$f" 2>/dev/null || true
        done
    fi
  done | sha256sum | awk '{print $1}'
}

ensure_fast_pool_and_tools() {
  local vcomm_prefix="${PREFIX_DIR:-/opt/vcomm}"
  mkdir -p "${vcomm_prefix}/lib" "${vcomm_prefix}/python/vcomm/lib" "${vcomm_prefix}/python/vcomm" "${vcomm_prefix}/.build_stamps"

  local cc_bin
  cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  if [ ! -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so" ]; then
    "${cc_bin}" -x c -shared -fPIC -O2 -o "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl
    mv -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${vcomm_prefix}/lib/libvcomm_hostname_shim.so"
  fi

  local cuda_h="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${cuda_h}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then cuda_h="${cand}"; break; fi
    done
  fi

  local pool_hash_cur
  pool_hash_cur="$(vhash_pool)"
  local pool_stamp="${vcomm_prefix}/.build_stamps/pool.sha256"
  if [ ! -f "${vcomm_prefix}/lib/libvcomm_pool.so" ] || \
     [ "$(cat "${pool_stamp}" 2>/dev/null || echo none)" != "${pool_hash_cur}" ] || \
     ! nm -D "${vcomm_prefix}/lib/libvcomm_pool.so" 2>/dev/null | grep -q "vcommPoolGetProcessAuditInfo"; then
    echo ">>> [FAST-BUILD] Compiling updated libvcomm_pool.so (~1.5s, 0 NVCC files) ..."
    make -C "${REPO_ROOT}/vcomm_pool" -j 4 build/libvcomm_pool.so CUDA_HOME="${cuda_h}"
    cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${vcomm_prefix}/lib/libvcomm_pool.so"
    cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${vcomm_prefix}/python/vcomm/lib/libvcomm_pool.so"
    local py_nccl_dir
    py_nccl_dir="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
    if [ -n "${py_nccl_dir}" ] && [ -d "${py_nccl_dir}" ]; then
      cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${py_nccl_dir}/libvcomm_pool.so"
    fi
    printf '%s\n' "${pool_hash_cur}" > "${pool_stamp}"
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
EXTRA_ARGS=("$@")

SOCK_IF="$(detect_sock_if "${MY_IP}")"
BOND_LIST="$(detect_roce_bond_list || true)"
ROCE_HCAS=""
if [ -n "${BOND_LIST}" ]; then
  ROCE_HCAS="=$(echo "${BOND_LIST}" | paste -sd, -)"
fi

GPUS_PER_NODE="${GPUS_PER_NODE:-$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)}"
[ "${GPUS_PER_NODE:-0}" -ge 1 ] || GPUS_PER_NODE=8
WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))

AUDIT_CYCLES="${AUDIT_CYCLES:-${CYCLES:-500}}"
STEADY_SECONDS="${STEADY_SECONDS:-60}"
EP_HEAP_MB="${EP_HEAP_MB:-8192}"
PORT="${BASE_PORT:-29688}"
AUDIT_TIMEOUT="${AUDIT_TIMEOUT:-${BENCH_TIMEOUT:-2400}}"

export VCOMM_OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
RUN_DIR="${VCOMM_OUT_DIR}/logs/subeval3"
mkdir -p "${VCOMM_OUT_DIR}/results" "${RUN_DIR}" "${REPO_ROOT}/results/h20_32gpu"

bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
ensure_fast_pool_and_tools

if [ "${NODE_RANK}" = "0" ] && ! command -v pidstat >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    timeout 15 apt-get install -y -qq sysstat >/dev/null 2>&1 || true
  fi
fi

REAL_HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
NODE_HOST_OVR="${VCOMM_HOSTNAME_OVERRIDE:-${REAL_HOST}-node${NODE_RANK}}"
VCOMM_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so:/opt/vcomm/lib/libvcomm_pg_hook.so:/opt/vcomm/lib/libnccl.so.2.32.7"

RUN_ENV=(
  "PATH=/usr/sbin:/sbin:${PATH}"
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
  "NCCL_MNNVL_ENABLE=0"
  "NCCL_NVLS_ENABLE=0"
  "NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-1}"
  "NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-${SOCK_IF}}"
  "GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-${SOCK_IF}}"
  "NCCL_IB_GID_INDEX=${NCCL_IB_GID_INDEX:-3}"
  "NCCL_IB_TC=${NCCL_IB_TC:-160}"
  "VCOMM_AUTOLOAD=1"
  "VCOMM_ENABLE_OFFLOAD=1"
  "VCOMM_POOL_ENABLE_OFFLOAD=1"
  "VCOMM_POOL_OPT_CTRL_COMPACT=1"
  "VCOMM_POOL_OPT_SUPERSLAB=1"
  "VCOMM_POOL_OPT_UMBRELLA=1"
  "VCOMM_POOL_OPT_BATCH=1"
  "VCOMM_POOL_STATEFUL_RESIDENT_MB=0"
)
if [ -n "${ROCE_HCAS}" ]; then
  RUN_ENV+=("NCCL_IB_HCA=${NCCL_IB_HCA:-${ROCE_HCAS}}")
fi

echo "================================================================================"
echo "  VComm 32-GPU Sub-Eval 3C: Overhead Bill & ${AUDIT_CYCLES}-Cycle Zero-Leak Audit (Table 2)"
echo "  Cluster : ${NUM_NODES} node(s) x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs | NodeRank=${NODE_RANK} (${NODE_HOST_OVR})"
echo "  Setting : 8 NCCL Pools (~1,280 MRs) + 1x ${EP_HEAP_MB} MiB DeepEP Pool | Steady=${STEADY_SECONDS}s | Cycles=${AUDIT_CYCLES}"
echo "================================================================================"

timeout -k 10 "${AUDIT_TIMEOUT}" env "${RUN_ENV[@]}" torchrun \
  --nnodes="${NUM_NODES}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --node_rank="${NODE_RANK}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${PORT}" \
  "${REPO_ROOT}/benchmarks/h20_32gpu/eval_subeval3_dataplane_and_audit.py" \
  --mode="3c" \
  --heap-mb="${EP_HEAP_MB}" \
  --cycles="${AUDIT_CYCLES}" \
  --steady-seconds="${STEADY_SECONDS}" \
  --out-dir="${VCOMM_OUT_DIR}" \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "${RUN_DIR}/subeval3_3c_node${NODE_RANK}.log"
