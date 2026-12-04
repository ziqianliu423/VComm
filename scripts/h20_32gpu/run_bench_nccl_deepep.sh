#!/usr/bin/env bash
# ==============================================================================
# One-Click Focused Benchmark:
#   1) Native NCCL AllReduce (5 msg sizes) + Native DeepEP (3 token counts)
#   2) VComm + NCCL AllReduce + VComm + DeepEP (Steady-State + Post-Offload/Onload)
#   3) Side-by-Side Comparison Table + CSV
#
# Supports BOTH 1-node (8 GPUs) and 2+ nodes (16/32 GPUs) on Tencent H20!
#
# Usage:
#   - Single-node (8 GPUs):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh
#
#   - 2-node (16 GPUs):
#       # Node 0 (Master):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 0 <MASTER_IP>
#       # Node 1 (Worker):
#       bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 1 <MASTER_IP>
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

GPUS_PER_NODE="${GPUS_PER_NODE:-$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)}"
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

# D-state-safe cleanup of leftover GPU/RDMA processes (preserves Ray daemons when VCOMM_KEEP_RAY=1)
SKIP_CLEAN="${SKIP_CLEAN:-0}"
if [ "${SKIP_CLEAN}" = "0" ]; then
  bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
fi

ulimit -l unlimited 2>/dev/null || true
ulimit -n 65536 2>/dev/null || true

# Ensure libvcomm_hostname_shim.so, libnccl.so.2.32.7, libvcomm_pool.so & libvcomm_pg_hook.so are up-to-date
mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm
if [ -f "${SCRIPT_DIR}/vcomm_hostname_shim.c" ]; then
  CC_BIN="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  if [ ! -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] || \
     [ "${SCRIPT_DIR}/vcomm_hostname_shim.c" -nt /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
    echo ">>> [REBUILD] Updating libvcomm_hostname_shim.so ..."
    "${CC_BIN}" -x c -shared -fPIC -O2 -o /opt/vcomm/lib/libvcomm_hostname_shim.so "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl || true
  fi
fi

if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || \
   find "${REPO_ROOT}/vcomm_nccl/src" -type f \( -name '*.cc' -o -name '*.cu' -o -name '*.h' \) -newer /opt/vcomm/lib/libnccl.so.2.32.7 -print -quit 2>/dev/null | grep -q .; then
  echo ">>> [REBUILD] Detected missing or updated vcomm_nccl C++/CUDA sources; rebuilding VComm stack ..."
  bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --no-slime --prefix=/opt/vcomm
fi

if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
  CUDA_HOME_CUR="${CUDA_HOME:-/usr/local/cuda}"
  if [ ! -d "${CUDA_HOME_CUR}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${cand}/include" ]; then CUDA_HOME_CUR="${cand}"; break; fi
    done
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
     find "${REPO_ROOT}/vcomm_pool" -type f \( -name '*.cpp' -o -name '*.c' -o -name '*.h' \) -newer /opt/vcomm/lib/libvcomm_pool.so -print -quit 2>/dev/null | grep -q . || \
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
     find "${REPO_ROOT}/python/vcomm/csrc" -type f \( -name '*.cpp' -o -name '*.c' -o -name '*.h' \) -newer /opt/vcomm/lib/libvcomm_pg_hook.so -print -quit 2>/dev/null | grep -q . || \
     [ "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_tms_enter_disable || \
     ! strings /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q "VCOMM_USE_BATCH_SUSPEND"; then
    echo ">>> [REBUILD] Updating libvcomm_pg_hook.so + libvcomm_symm_ep.so ..."
    mkdir -p "${REPO_ROOT}/python/vcomm/lib" /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${CUDA_HOME_CUR}" || true
    make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${CUDA_HOME_CUR}" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
    cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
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
NAT_V2_JSON="${OUT_DIR}/bench_native_v2_${WORLD_SIZE}gpu.json"
VCM_V2_JSON="${OUT_DIR}/bench_vcomm_v2_${WORLD_SIZE}gpu.json"
CMP_CSV="${OUT_DIR}/bench_nccl_deepep_vcomm_${WORLD_SIZE}gpu.csv"
CMP_V2_CSV="${OUT_DIR}/bench_deepep_v2_vcomm_${WORLD_SIZE}gpu.csv"
TRIALS_JSON="${OUT_DIR}/bench_nccl_deepep_vcomm_${WORLD_SIZE}gpu_all_trials.json"
TRIALS_V2_JSON="${OUT_DIR}/bench_deepep_v2_vcomm_${WORLD_SIZE}gpu_all_trials.json"

SIZES_MB="${SIZES_MB:-1,8,32,128,512}"
EP_TOKENS="${EP_TOKENS:-512,2048,4096}"
HIDDEN="${HIDDEN:-4096}"
EXPERTS="${EXPERTS:-64}"
TOPK="${TOPK:-4}"
EP_NUM_SMS="${EP_NUM_SMS:-16}"
EP_V1_NUM_SMS="${EP_V1_NUM_SMS:-24}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-20}"
USER_TRIALS="${TRIALS:-}"

# Control which DeepEP backend(s) to measure:
#   BENCH_EP_MODE="both" (default): runs NCCL + DeepEP V1, then DeepEP V2 (ElasticBuffer/EPBuffer) if installed
#   BENCH_EP_MODE="v1"            : runs only DeepEP V1 (+ NCCL unless SKIP_NCCL=1)
#   BENCH_EP_MODE="v2"            : runs only DeepEP V2 (skips NCCL AllReduce unless SKIP_NCCL=0)
#   BENCH_EP_MODE="nccl"          : runs ONLY NCCL AllReduce (3 interleaved AB/BA rounds x 10 = 30 trials)
RAW_EP_MODE="${BENCH_EP_MODE:-${DEEPEP_BACKEND:-both}}"
V1_SKIP_DEEPEP="${SKIP_DEEPEP:-0}"
case "$(echo "${RAW_EP_MODE}" | tr '[:upper:]' '[:lower:]')" in
  nccl|nccl_only|allreduce|ar)
    RUN_V1=1
    RUN_V2=0
    V1_SKIP_NCCL="0"
    V1_SKIP_DEEPEP="1"
    V2_SKIP_NCCL="1"
    BENCH_ROUNDS="${BENCH_ROUNDS:-3}"
    TRIALS="${USER_TRIALS:-10}"
    ;;
  v2|elastic|epbuffer|v2_only|v2_nccl_gin|gin)
    RUN_V1=0
    RUN_V2=1
    V1_SKIP_NCCL="0"
    V2_SKIP_NCCL="${SKIP_NCCL:-1}"
    ;;
  v1|v1_only|v1_hybrid|v1_nvl|v1_nvshmem|buffer)
    RUN_V1=1
    RUN_V2=0
    V1_SKIP_NCCL="${SKIP_NCCL:-0}"
    V2_SKIP_NCCL="1"
    ;;
  *)
    # Note: `run_32gpu_all.sh` defaults `DEEPEP_BACKEND=v1_hybrid` globally for RL/ablation;
    # treat `BENCH_EP_MODE=both` (or unset `BENCH_EP_MODE`) as running BOTH V1 and V2 here!
    RUN_V1=1
    RUN_V2=1
    V1_SKIP_NCCL="${SKIP_NCCL:-0}"
    V2_SKIP_NCCL="1"
    ;;
esac
if [ -n "${BENCH_EP_MODE:-}" ]; then
  : # explicit BENCH_EP_MODE respected above
elif [ "${DEEPEP_BACKEND:-}" = "v1_hybrid" ] && [ "${RUN_DEEPEP_V2:-1}" = "1" ]; then
  RUN_V1=1
  RUN_V2=1
  V2_SKIP_NCCL="1"
fi

TRIALS="${TRIALS:-${USER_TRIALS:-7}}"
BENCH_ROUNDS="${BENCH_ROUNDS:-1}"
PORT_NATIVE="${PORT_NATIVE:-29611}"
PORT_VCOMM="${PORT_VCOMM:-29612}"
PORT_NATIVE_V2="${PORT_NATIVE_V2:-29613}"
PORT_VCOMM_V2="${PORT_VCOMM_V2:-29614}"

CUDA_HOME_CUR="${CUDA_HOME:-/usr/local/cuda}"
if [ ! -d "${CUDA_HOME_CUR}/include" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12* /usr/local/cuda*; do
    if [ -d "${cand}/include" ]; then CUDA_HOME_CUR="${cand}"; break; fi
  done
fi

# Ensure `/opt/vcomm/include` has `nccl_device.h` + `doca_gpunetio_device.h` for DeepEP V2 & DeepJIT
if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
  [ -e /opt/vcomm/lib/libnccl.so.2 ] || ln -sf libnccl.so.2.32.7 /opt/vcomm/lib/libnccl.so.2 2>/dev/null || true
  [ -e /opt/vcomm/lib/libnccl.so ] || ln -sf libnccl.so.2 /opt/vcomm/lib/libnccl.so 2>/dev/null || true
  if [ ! -f /opt/vcomm/include/nccl_device/gin/gdaki/doca_gpunetio/doca_gpunetio_device.h ] && \
     [ -d "${REPO_ROOT}/vcomm_nccl/src/include/nccl_device" ]; then
    mkdir -p /opt/vcomm/include/nccl_device/gin/gdaki/doca_gpunetio
    cp -f "${REPO_ROOT}/vcomm_nccl/src/include/nccl_device.h" /opt/vcomm/include/ 2>/dev/null || true
    cp -af "${REPO_ROOT}/vcomm_nccl/src/include/nccl_device" /opt/vcomm/include/ 2>/dev/null || true
    cp -af "${REPO_ROOT}/vcomm_nccl/src/transport/net_ib/gdaki/doca-gpunetio/include/"* \
      /opt/vcomm/include/nccl_device/gin/gdaki/doca_gpunetio/ 2>/dev/null || true
  fi
fi

# DeepEP V2 (`ElasticBuffer`/`EPBuffer`) requires NCCL >= 2.30 GIN symbols (`ncclDevCommCreate`, `ncclTeamWorld`).
# Ensure the Native V2 run uses Upstream NCCL 2.32.7 (not an older PyTorch stock 2.21/2.26 libnccl.so.2).
ORIG_NCCL_V2_SO="${ORIG_NCCL_SO}"
if [ -z "${ORIG_NCCL_V2_SO}" ] || ! nm -D "${ORIG_NCCL_V2_SO}" 2>/dev/null | grep -q "ncclDevCommCreate"; then
  if [ -f /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 ]; then
    ORIG_NCCL_V2_SO="/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7"
  elif [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
    ORIG_NCCL_V2_SO="/opt/vcomm/lib/libnccl.so.2.32.7"
  fi
fi

probe_deepep_v2_ready() {
  VCOMM_AUTOLOAD=0 VCOMM_ENABLE_OFFLOAD=0 VCOMM_POOL_ENABLE_OFFLOAD=0 \
    EP_NCCL_ROOT_DIR=/opt/vcomm python3 - "${ORIG_NCCL_V2_SO}" <<'PY' >/dev/null 2>&1
import ctypes, sys
so = sys.argv[1] if len(sys.argv) > 1 else ""
for cand in ("/opt/vcomm/lib/libvcomm_pool.so", so, "/opt/vcomm/lib/libnccl.so.2.32.7"):
    if cand:
        try:
            ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass
import torch, deep_ep
sys.exit(0 if (hasattr(deep_ep, "ElasticBuffer") or hasattr(deep_ep, "EPBuffer")) else 1)
PY
}

# Guarantee `deep_ep` with V2 (`ElasticBuffer` / `EPBuffer`) is installed when `RUN_V2=1`
HAS_DEEPEP_V2=0
if [ "${RUN_V2}" = "1" ]; then
  if probe_deepep_v2_ready; then
    HAS_DEEPEP_V2=1
  else
    echo ">>> [AUTO-INSTALL] 当前节点尚未安装支持 V2 (ElasticBuffer/EPBuffer) 的 DeepEP，正在自动编译安装双模 V1+V2 DeepEP ..."
    if VCOMM_REQUIRE_DEEPEP_V2=1 PREFIX_DIR=/opt/vcomm EP_NCCL_ROOT_DIR=/opt/vcomm \
         bash "${SCRIPT_DIR}/ensure_runtime_deps.sh" && probe_deepep_v2_ready; then
      HAS_DEEPEP_V2=1
      echo ">>> [AUTO-INSTALL OK] 本节点 DeepEP V2 (ElasticBuffer/EPBuffer) 已就绪！"
    elif [ "${RUN_V1}" = "0" ]; then
      echo "[ERROR] DeepEP V2 自动编译安装失败！请检查日志: $(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out/logs/ensure_runtime_deps_deepep.log" >&2
      exit 1
    else
      echo ">>> [WARN] DeepEP V2 自动编译未成功，回退为仅运行 NCCL + DeepEP V1。"
      RUN_V2=0
    fi
  fi
fi

REAL_HOST="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
NODE_HOST_OVR="${VCOMM_HOSTNAME_OVERRIDE:-${REAL_HOST}-node${NODE_RANK}}"
SYS_PRELOAD="$(echo "${LD_PRELOAD:-}" | tr ',:' '\n' | grep -vE '(^$|libvcomm|libnccl|libamem|torch_memory_saver)' | paste -sd: - || true)"
SHIM_PRELOAD=""
if [ -f /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
  SHIM_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so"
fi
JIT_CACHE_DIR="/tmp/vcomm_deepep_jit_node${NODE_RANK}"
mkdir -p "${JIT_CACHE_DIR}" 2>/dev/null || true

COMMON_NET_ENV=(
  "OMP_NUM_THREADS=1"
  "PYTHONUNBUFFERED=1"
  "PYTHONDONTWRITEBYTECODE=1"
  "CUDA_HOME=${CUDA_HOME_CUR}"
  "PATH=${CUDA_HOME_CUR}/bin:${PATH}"
  "EP_NCCL_ROOT_DIR=/opt/vcomm"
  "EP_JIT_CACHE_DIR=${JIT_CACHE_DIR}"
  "EP_SUPPRESS_NCCL_CHECK=1"
  "NCCL_CUMEM_ENABLE=1"
  "NCCL_GIN_ENABLE=1"
  "NCCL_NET_GDR_LEVEL=SYS"
  "NCCL_NET_PLUGIN=none"
  "NCCL_PROFILER_PLUGIN=none"
  "NCCL_TUNER_PLUGIN=none"
  "NCCL_ENV_PLUGIN=none"
  "NCCL_MNNVL_ENABLE=0"
  "NCCL_NVLS_ENABLE=${BENCH_NVLS_ENABLE:-1}"
  "NCCL_PXN_DISABLE=${NCCL_PXN_DISABLE:-1}"
  "NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-0}"
  "NCCL_SOCKET_IFNAME=${SOCK_IF}"
  "GLOO_SOCKET_IFNAME=${SOCK_IF}"
  "NCCL_IB_GID_INDEX=3"
  "NCCL_IB_TC=160"
  "NCCL_IB_QPS_PER_CONNECTION=4"
  "NVSHMEM_IB_GID_INDEX=3"
  "NVSHMEM_IB_ENABLE_IBGDA=1"
  "NVSHMEM_IB_TRAFFIC_CLASS=160"
  "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME=${SOCK_IF}"
  "NVSHMEM_ENABLE_NIC_PE_MAPPING=${VCOMM_NVSHMEM_NIC_PE_MAPPING:-0}"
  "VCOMM_HOSTNAME_OVERRIDE=${NODE_HOST_OVR}"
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
  "--ep-num-sms=${EP_NUM_SMS}"
  "--ep-v1-num-sms=${EP_V1_NUM_SMS}"
  "--warmup=${WARMUP}"
  "--iters=${ITERS}"
  "--trials=${TRIALS}"
)
if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
  BENCH_COMMON_ARGS+=("${EXTRA_ARGS[@]}")
fi

echo "================================================================================"
echo "  VComm vs Native Benchmark | ${NUM_NODES} node(s) x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs"
echo "  NodeRank=${NODE_RANK} (${NODE_HOST_OVR}) | LocalIP=${MY_IP} (${SOCK_IF}) | Master=${MASTER_ADDR}"
echo "  NCCL Sizes (MB): ${SIZES_MB} | DeepEP Tokens: ${EP_TOKENS} (H=${HIDDEN}, E=${EXPERTS}, Top-${TOPK})"
echo "  Suites Enabled : DeepEP_V1=${RUN_V1} | DeepEP_V2=${RUN_V2} (skip_nccl_in_v2=${V2_SKIP_NCCL})"
if [ -n "${ORIG_NCCL_SO}" ]; then
  echo "  Native NCCL Lib: ${ORIG_NCCL_SO} (V2: ${ORIG_NCCL_V2_SO:-none})"
else
  echo "  Native NCCL Lib: (stock backup not found -> running with VCOMM_ENABLE_OFFLOAD=0, no pg_hook)"
fi
echo "================================================================================"

CLEAN_LD_PATH="$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '^/opt/vcomm/lib$' | paste -sd: - || true)"

VCOMM_PRELOAD=""
for _p in "${SYS_PRELOAD}" "${SHIM_PRELOAD}" "/opt/vcomm/lib/libvcomm_pg_hook.so" "/opt/vcomm/lib/libnccl.so.2.32.7"; do
  [ -n "${_p}" ] && VCOMM_PRELOAD="${VCOMM_PRELOAD:+${VCOMM_PRELOAD}:}${_p}"
done
VCOMM_ENV=(
  "${COMMON_NET_ENV[@]}"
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

# ==============================================================================
# Pass A: NCCL AllReduce + DeepEP V1 (`deep_ep.Buffer`: NVSHMEM IBGDA + NVLink IPC)
# ==============================================================================
if [ "${RUN_V1}" = "1" ]; then
  V1_EXTRA_FLAGS=("--deepep-backend=v1")
  if [ "${V1_SKIP_NCCL}" = "1" ]; then
    V1_EXTRA_FLAGS+=("--skip-nccl")
  fi
  if [ "${V1_SKIP_DEEPEP}" = "1" ]; then
    V1_EXTRA_FLAGS+=("--skip-deepep")
  fi

  echo ""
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
    "VCOMM_AUTOLOAD=0"
    "VCOMM_ENABLE_OFFLOAD=0"
    "VCOMM_POOL_ENABLE_OFFLOAD=0"
    "VLLM_NCCL_SO_PATH="
    "LD_LIBRARY_PATH=${NATIVE_LD_PATH}"
    "LD_PRELOAD=${NATIVE_PRELOAD}"
  )

  run_native_pass() {
    local r_idx="$1"
    local p_port="$2"
    local extra_round_flags=()
    [ "${r_idx}" -gt 1 ] && extra_round_flags+=("--append-trials")
    echo ""
    echo ">>> [Round ${r_idx}/${BENCH_ROUNDS}] Running NATIVE (NVLS=${BENCH_NVLS_ENABLE:-1}, PXN_DISABLE=${NCCL_PXN_DISABLE:-1}, trials=${TRIALS}) ..."
    env "${NATIVE_ENV[@]}" torchrun \
      --nnodes="${NUM_NODES}" \
      --nproc_per_node="${GPUS_PER_NODE}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" \
      --master_port="${p_port}" \
      "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
      --mode native \
      "${V1_EXTRA_FLAGS[@]}" \
      ${extra_round_flags[@]+"${extra_round_flags[@]}"} \
      --out-json "${NAT_JSON}" \
      "${BENCH_COMMON_ARGS[@]}"
    bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
    sleep 2
  }

  run_vcomm_pass() {
    local r_idx="$1"
    local p_port="$2"
    local extra_round_flags=()
    [ "${r_idx}" -gt 1 ] && extra_round_flags+=("--append-trials")
    echo ""
    echo ">>> [Round ${r_idx}/${BENCH_ROUNDS}] Running VCOMM (NVLS=${BENCH_NVLS_ENABLE:-1}, PXN_DISABLE=${NCCL_PXN_DISABLE:-1}, trials=${TRIALS}) ..."
    env "${VCOMM_ENV[@]}" torchrun \
      --nnodes="${NUM_NODES}" \
      --nproc_per_node="${GPUS_PER_NODE}" \
      --node_rank="${NODE_RANK}" \
      --master_addr="${MASTER_ADDR}" \
      --master_port="${p_port}" \
      "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
      --mode vcomm \
      "${V1_EXTRA_FLAGS[@]}" \
      ${extra_round_flags[@]+"${extra_round_flags[@]}"} \
      --out-json "${VCM_JSON}" \
      "${BENCH_COMMON_ARGS[@]}"
    bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
    sleep 2
  }

  # Interleaved AB/BA order across rounds (R1: Native->VComm, R2: VComm->Native, R3: Native->VComm)
  # cancels both cold-start order bias and multi-tenant Spine drift!
  for (( _rnd=1; _rnd<=BENCH_ROUNDS; _rnd++ )); do
    _p_nat=$(( PORT_NATIVE + (_rnd - 1) * 20 ))
    _p_vcm=$(( PORT_VCOMM + (_rnd - 1) * 20 ))
    if [ $(( _rnd % 2 )) -eq 1 ]; then
      run_native_pass "${_rnd}" "${_p_nat}"
      run_vcomm_pass "${_rnd}" "${_p_vcm}"
    else
      run_vcomm_pass "${_rnd}" "${_p_vcm}"
      run_native_pass "${_rnd}" "${_p_nat}"
    fi
  done
fi

# ==============================================================================
# Pass B: DeepEP V2 (`ElasticBuffer` / `EPBuffer`: NCCL 2.32 GIN + Symmetric Windows)
# ==============================================================================
if [ "${RUN_V2}" = "1" ] && [ "${HAS_DEEPEP_V2}" = "1" ]; then
  V2_EXTRA_FLAGS=("--deepep-backend=v2" "--allow-missing-v2")
  if [ "${V2_SKIP_NCCL}" = "1" ]; then
    V2_EXTRA_FLAGS+=("--skip-nccl")
  fi

  echo ""
  echo ">>> [Pass B - 1/2] Running NATIVE DeepEP V2 (NCCL GIN) ..."
  NATIVE_V2_LD_PATH="${CLEAN_LD_PATH}"
  if [ -n "${ORIG_NCCL_V2_SO}" ]; then
    ORIG_V2_DIR="$(dirname "${ORIG_NCCL_V2_SO}")"
    NATIVE_V2_LD_PATH="${ORIG_V2_DIR}:/opt/vcomm/lib${CLEAN_LD_PATH:+:${CLEAN_LD_PATH}}"
  fi
  NATIVE_V2_PRELOAD=""
  for _p in "${SYS_PRELOAD}" "${SHIM_PRELOAD}" "${ORIG_NCCL_V2_SO}"; do
    [ -n "${_p}" ] && NATIVE_V2_PRELOAD="${NATIVE_V2_PRELOAD:+${NATIVE_V2_PRELOAD}:}${_p}"
  done
  NATIVE_V2_ENV=(
    "${COMMON_NET_ENV[@]}"
    "VCOMM_AUTOLOAD=0"
    "VCOMM_ENABLE_OFFLOAD=0"
    "VCOMM_POOL_ENABLE_OFFLOAD=0"
    "VLLM_NCCL_SO_PATH="
    "LD_LIBRARY_PATH=${NATIVE_V2_LD_PATH}"
    "LD_PRELOAD=${NATIVE_V2_PRELOAD}"
  )

  env "${NATIVE_V2_ENV[@]}" torchrun \
    --nnodes="${NUM_NODES}" \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${PORT_NATIVE_V2}" \
    "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
    --mode native \
    "${V2_EXTRA_FLAGS[@]}" \
    --out-json "${NAT_V2_JSON}" \
    "${BENCH_COMMON_ARGS[@]}"

  bash "${SCRIPT_DIR}/clean_gpu.sh" --keep-worker ${VCOMM_KEEP_RAY:+--keep-ray} >/dev/null 2>&1 || true
  sleep 3

  echo ""
  echo ">>> [Pass B - 2/2] Running VCOMM + DeepEP V2 (NCCL GIN + Symmetric Window Offload) ..."
  env "${VCOMM_ENV[@]}" torchrun \
    --nnodes="${NUM_NODES}" \
    --nproc_per_node="${GPUS_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${PORT_VCOMM_V2}" \
    "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
    --mode vcomm \
    "${V2_EXTRA_FLAGS[@]}" \
    --out-json "${VCM_V2_JSON}" \
    "${BENCH_COMMON_ARGS[@]}"
fi

# ==============================================================================
# Final Phase: Side-by-Side Comparison Summary (Master Node 0)
# ==============================================================================
if [ "${NODE_RANK}" = "0" ]; then
  if [ -f "${NAT_JSON}" ] && [ -f "${VCM_JSON}" ] && [ -f "${NAT_V2_JSON}" ] && [ -f "${VCM_V2_JSON}" ]; then
    VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
      --compare-json "${NAT_JSON}" "${VCM_JSON}" \
      --compare-v2-json "${NAT_V2_JSON}" "${VCM_V2_JSON}" \
      --out-csv "${CMP_CSV}" \
      --out-v2-csv "${CMP_V2_CSV}" \
      --out-trials-json "${TRIALS_JSON}"
  elif [ "${RUN_V1}" = "0" ] && [ -f "${NAT_V2_JSON}" ] && [ -f "${VCM_V2_JSON}" ]; then
    VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
      --compare-json "${NAT_V2_JSON}" "${VCM_V2_JSON}" \
      --out-csv "${CMP_V2_CSV}" \
      --out-v2-csv "${CMP_V2_CSV}" \
      --out-trials-json "${TRIALS_V2_JSON}"
  elif [ -f "${NAT_JSON}" ] && [ -f "${VCM_JSON}" ]; then
    VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/bench_nccl_deepep_vcomm.py" \
      --compare-json "${NAT_JSON}" "${VCM_JSON}" \
      --out-csv "${CMP_CSV}" \
      --out-trials-json "${TRIALS_JSON}"
  fi
fi
