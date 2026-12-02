#!/usr/bin/env bash
# =============================================================================
# VComm Motivation M1 Environment Auto-Detector & Setup Script (4x8 H20, 32 GPUs)
#
# Stack chosen for easiest, most reliable deployment on 4x8 H20 (no SSH needed):
#   - Ray (32-GPU multi-node orchestration, head + 3 workers, ZERO SSH required)
#   - veRL (Volcano Engine RL framework, native FSDP2 + vLLM sleep/wake GRPO)
#   - vLLM (native sleep_mode + Decode CUDA Graphs + Qwen3-30B-A3B MoE support)
#   - Pure Upstream NVIDIA NCCL v2.32.7 (NO AMem, NO VComm code -> pure M1 baseline)
#   - Scope-aware LD_PRELOAD hook (libm1_upstream_nccl_hook.so) calling official
#     ncclCommSuspend / ncclCommResume / ncclCommMemStats
#
# Usage (run on EACH of the 4 H20 nodes):
#   bash setup_m1_node.sh [options]
#
# Options:
#   --model NAME       HF/ModelScope model id (default: Qwen/Qwen3-30B-A3B)
#   --model-dir PATH   Base dir to search/download models (default: /data/models)
#   --venv PATH        Isolated Python venv path (default: /workspace/m1_venv)
#   --dst PATH         M1 workspace dir (default: /workspace/m1_env)
#   --master-ip IP     Node 0 bond1 IP (default: 28.58.243.48)
#   --node-rank N      Override auto-detected node rank 0..3
#   --skip-download    Skip model weight & dataset download (setup software only)
#   --skip-test        Skip final smoke verification
#   -h, --help         Show this help
#
# Idempotent: safe to re-run on every node.
# =============================================================================
set -eu

RED=$'\033[31m'; GRN=$'\033[32m'; YEL=$'\033[33m'; CYN=$'\033[36m'; BLD=$'\033[1m'; RST=$'\033[0m'
log()     { echo "${CYN}[m1-setup]${RST} $*"; }
ok()      { echo "${GRN}[  OK  ]${RST} $*"; }
warn()    { echo "${YEL}[ WARN ]${RST} $*"; }
die()     { echo "${RED}[ FAIL ]${RST} $*" >&2; exit 1; }
section() { echo; echo "${BLD}==== $* ====${RST}"; }

MODEL_ID="Qwen/Qwen3-30B-A3B"
MODEL_BASE="/data/models"
VENV_DIR="/workspace/m1_venv"
M1_DIR="/workspace/m1_env"
UPSTREAM_NCCL_DIR="/workspace/upstream_nccl"
VCOMM_HOME="/workspace/VComm"
MASTER_IP="28.58.243.48"
NODE_RANK=""
SKIP_DOWNLOAD=0
SKIP_TEST=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model)         MODEL_ID="$2"; shift 2 ;;
    --model-dir)     MODEL_BASE="$2"; shift 2 ;;
    --venv)          VENV_DIR="$2"; shift 2 ;;
    --dst)           M1_DIR="$2"; shift 2 ;;
    --master-ip)     MASTER_IP="$2"; shift 2 ;;
    --node-rank)     NODE_RANK="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --skip-test)     SKIP_TEST=1; shift ;;
    -h|--help)       sed -n '2,28p' "$0"; exit 0 ;;
    *)               die "Unknown option: $1" ;;
  esac
done

mkdir -p "${M1_DIR}"/{lib,logs,data,scripts}

# ---------------------------------------------------------------- 1/8 Hardware & Fabric Auto-Detect
section "1/8 Auto-Detect Hardware, Network Fabric & Existing Environment"

command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found"
NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)
[[ "${NGPU}" -ge 1 ]] || die "No NVIDIA GPU visible"
GPU_NAME=$(nvidia-smi -i 0 --query-gpu=name --format=csv,noheader)
VRAM_MB=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')
DRV=$(nvidia-smi -i 0 --query-gpu=driver_version --format=csv,noheader)
HBM_GB=$(( (VRAM_MB + 512) / 1024 ))
ok "Host=$(hostname)  GPUs=${NGPU} x ${GPU_NAME} (${HBM_GB} GB)  Driver=${DRV}"

# Detect CUDA_HOME
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
if [[ ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
  for c in /usr/local/cuda-12.*; do [[ -x "$c/bin/nvcc" ]] && CUDA_HOME="$c" && break; done
fi
[[ -x "${CUDA_HOME}/bin/nvcc" ]] || die "nvcc not found (set CUDA_HOME)"
ok "CUDA_HOME=${CUDA_HOME} ($("${CUDA_HOME}/bin/nvcc" --version | awk '/release/ {print $5}' | tr -d ,))"

# Detect GPU_ARCH
case "${GPU_NAME}" in
  *H20*|*H100*|*H800*|*H200*) GPU_ARCH="sm_90" ;;
  *A100*|*A800*)              GPU_ARCH="sm_80" ;;
  *B200*|*B100*|*GB200*)      GPU_ARCH="sm_100" ;;
  *)                          GPU_ARCH="sm_90"; warn "Unknown GPU '${GPU_NAME}', defaulting GPU_ARCH=sm_90" ;;
esac

# Detect OOB management interface & IP
SOCKET_IFNAME="bond1"
NODE_IP=$(ip -4 -o addr show dev "${SOCKET_IFNAME}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1 || true)
if [[ -z "${NODE_IP}" ]]; then
  SOCKET_IFNAME=$(ip -4 route get "${MASTER_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev") print $(i+1)}' | head -1 || echo "eth0")
  NODE_IP=$(ip -4 -o addr show dev "${SOCKET_IFNAME}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -1 || hostname -I | awk '{print $1}')
fi

# Auto-detect NODE_RANK from known 4-node cluster IPs if not specified
if [[ -z "${NODE_RANK}" ]]; then
  IPS="$(ip -4 addr)"
  if   [[ "$IPS" == *"28.58.243.48/"* ]]; then NODE_RANK=0
  elif [[ "$IPS" == *"28.59.80.104/"* ]]; then NODE_RANK=1
  elif [[ "$IPS" == *"28.59.2.114/"*  ]]; then NODE_RANK=2
  elif [[ "$IPS" == *"28.49.193.42/"* ]]; then NODE_RANK=3
  elif [[ "${NODE_IP}" == "${MASTER_IP}" ]]; then NODE_RANK=0
  else
    warn "Could not auto-map IP ${NODE_IP} to NODE_RANK 0..3; defaulting to 0 (override with --node-rank)"
    NODE_RANK=0
  fi
fi
ok "Network OOB: ifname=${SOCKET_IFNAME}  node_ip=${NODE_IP}  master_ip=${MASTER_IP}  NODE_RANK=${NODE_RANK}"

# Auto-detect RDMA bond HCAs & RoCE v2 IPv4 GID index
BOND_HCAS=$(ls -d /sys/class/infiniband/mlx5_bond_* 2>/dev/null | xargs -r -n1 basename | sort -V | paste -sd, - || true)
if [[ -n "${BOND_HCAS}" ]]; then
  IB_HCA="=${BOND_HCAS}"
  FIRST_HCA=$(echo "${BOND_HCAS}" | cut -d, -f1)
else
  ALL_HCAS=$(ls -d /sys/class/infiniband/mlx5_* 2>/dev/null | xargs -r -n1 basename | sort -V | paste -sd, - || true)
  IB_HCA="=${ALL_HCAS}"
  FIRST_HCA=$(echo "${ALL_HCAS}" | cut -d, -f1)
fi

GID_INDEX=""
if [[ -n "${FIRST_HCA:-}" ]]; then
  for i in 0 1 2 3 4 5 6 7; do
    g=$(cat "/sys/class/infiniband/${FIRST_HCA}/ports/1/gids/${i}" 2>/dev/null || continue)
    t=$(cat "/sys/class/infiniband/${FIRST_HCA}/ports/1/gid_attrs/types/${i}" 2>/dev/null || true)
    if [[ "$t" == *"RoCE v2"* && "$g" == *"0000:ffff:"* ]]; then GID_INDEX="$i"; break; fi
  done
fi
GID_INDEX="${GID_INDEX:-${NCCL_IB_GID_INDEX:-3}}"
IB_TC="${NCCL_IB_TC:-160}"
IB_QPS="${NCCL_IB_QPS_PER_CONNECTION:-4}"
ok "RDMA Fabric: NCCL_IB_HCA=${IB_HCA}  GID=${GID_INDEX}  TC=${IB_TC}  QPS=${IB_QPS}"

# Detect external HPC-X libnccl-net.so (must disable via NCCL_NET_PLUGIN=none)
EXT_NET_PLUGINS=$(find /opt/hpcx /usr/lib /usr/local/lib -name "libnccl-net.so*" 2>/dev/null | head -n 3 | paste -sd' ' - || true)
if [[ -n "${EXT_NET_PLUGINS}" ]]; then
  warn "Detected external NCCL net plugin(s): ${EXT_NET_PLUGINS}"
  ok   "Will enforce NCCL_NET_PLUGIN=none so Upstream NCCL v2.32.7 built-in IB is used cleanly"
fi

# Detect download mirror reachability
HAS_GITHUB=0; HAS_MODELSCOPE=0; HAS_HFMIRROR=0
curl -sI --connect-timeout 3 https://github.com >/dev/null 2>&1 && HAS_GITHUB=1 || true
curl -sI --connect-timeout 3 https://modelscope.cn >/dev/null 2>&1 && HAS_MODELSCOPE=1 || true
curl -sI --connect-timeout 3 https://hf-mirror.com >/dev/null 2>&1 && HAS_HFMIRROR=1 || true
ok "Connectivity: github=${HAS_GITHUB}  modelscope=${HAS_MODELSCOPE}  hf-mirror=${HAS_HFMIRROR}"

# Check disk free space
AVAIL_GB=$(df -BG "${MODEL_BASE}" 2>/dev/null | awk 'NR==2 {gsub(/G/,"",$4); print $4}' || df -BG /workspace | awk 'NR==2 {gsub(/G/,"",$4); print $4}')
ok "Disk free at ${MODEL_BASE}: ${AVAIL_GB} GB"
ulimit -l unlimited 2>/dev/null || warn "Could not raise memlock limit"

# Check base system Python torch status (warn if broken cu130 on 12.9 driver — we isolate in m1_venv!)
SYS_TORCH_INFO=$(python3 -c "import torch; print(f'{torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}')" 2>/dev/null || echo "none")
log "Base system torch: ${SYS_TORCH_INFO}"
if [[ "${SYS_TORCH_INFO}" == *"avail=False"* || "${SYS_TORCH_INFO}" == *"cu130"* ]]; then
  warn "Base system Python torch is incompatible with driver ${DRV} (CUDA 12.9). Isolated venv ${VENV_DIR} will install matched CUDA 12.x wheels!"
fi

# Check if any existing models are already cached in MODEL_BASE
log "Scanning ${MODEL_BASE} for existing models..."
ls -la "${MODEL_BASE}" 2>/dev/null | head -n 25 || true

# ---------------------------------------------------------------- 2/8 Clean Upstream NCCL 2.32.7 + M1 Hook
section "2/8 Pure Upstream NCCL v2.32.7 + Scope-Aware M1 Offload Hook (0 lines VComm)"

UPSTREAM_LIB="${UPSTREAM_NCCL_DIR}/build/lib/libnccl.so.2.32.7"
if [[ -f "${UPSTREAM_LIB}" ]] && ! ldd "${UPSTREAM_LIB}" 2>/dev/null | grep -qi vcomm; then
  ok "Clean Upstream NCCL v2.32.7 already built at ${UPSTREAM_LIB}"
else
  log "Building clean Upstream NVIDIA NCCL v2.32.7 (reversing VComm patch)..."
  [[ -d "${VCOMM_HOME}/vcomm_nccl" ]] || die "${VCOMM_HOME}/vcomm_nccl not found"
  [[ -f "${VCOMM_HOME}/patches/vcomm_nccl_v2.32.7.patch" ]] || die "vcomm_nccl_v2.32.7.patch not found"
  rm -rf "${UPSTREAM_NCCL_DIR}"
  cp -a "${VCOMM_HOME}/vcomm_nccl" "${UPSTREAM_NCCL_DIR}"
  rm -rf "${UPSTREAM_NCCL_DIR}/.git" "${UPSTREAM_NCCL_DIR}/build"
  (
    cd "${UPSTREAM_NCCL_DIR}"
    git apply -R "${VCOMM_HOME}/patches/vcomm_nccl_v2.32.7.patch"
    JOBS=$(nproc); JOBS=$(( JOBS > 64 ? 64 : JOBS ))
    COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
    make -j "${JOBS}" src.build CUDA_HOME="${CUDA_HOME}" CXX=g++ \
      NVCC_GENCODE="-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}"
  ) > "${M1_DIR}/logs/build_upstream_nccl.log" 2>&1 || die "Upstream NCCL build failed (see ${M1_DIR}/logs/build_upstream_nccl.log)"
  ldd "${UPSTREAM_LIB}" | grep -qi vcomm && die "Upstream NCCL unexpectedly links libvcomm_pool!"
  ok "Built clean Upstream NCCL v2.32.7 at ${UPSTREAM_LIB}"
fi

# Build scope-aware pure-Upstream NCCL ProcessGroup hook (calls ONLY official ncclCommSuspend/Resume!)
HOOK_SRC="${M1_DIR}/lib/m1_upstream_nccl_hook.cpp"
HOOK_SO="${M1_DIR}/lib/libm1_upstream_nccl_hook.so"
cat > "${HOOK_SRC}" <<'CPP'
// Pure-Upstream NCCL v2.32.7 Scope-Aware LD_PRELOAD Hook for M1 Evaluation
// Zero VComm code: strictly calls official NVIDIA ncclCommSuspend / ncclCommResume / ncclCommMemStats.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <nccl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
struct CommRec {
  ncclComm_t comm = nullptr;
  int dev = -1;
  int nRanks = 0;
  int rank = -1;
  int scope = 0; // 0=default/train, 1=rollout, 2=weight_sync
  uint64_t seq = 0;
  bool suspended = false;
};

static std::mutex g_mtx;
static std::unordered_map<ncclComm_t, CommRec> g_comms;
static std::atomic<uint64_t> g_seq{1};
static std::atomic<int> g_cur_scope{0};
static thread_local int g_depth = 0;

struct Guard {
  Guard() { g_depth++; }
  ~Guard() { g_depth--; }
};

template <typename Fn>
static Fn resolveSym(const char* name) {
  void* s = dlsym(RTLD_NEXT, name);
  if (!s) s = dlsym(RTLD_DEFAULT, name);
  return reinterpret_cast<Fn>(s);
}

using FnInitRank = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int);
using FnInitRankCfg = ncclResult_t (*)(ncclComm_t*, int, ncclUniqueId, int, ncclConfig_t*);
using FnInitRankScal = ncclResult_t (*)(ncclComm_t*, int, int, int, ncclUniqueId*, ncclConfig_t*);
using FnSplit = ncclResult_t (*)(ncclComm_t, int, int, ncclComm_t*, ncclConfig_t*);
using FnDestroy = ncclResult_t (*)(ncclComm_t);
using FnAbort = ncclResult_t (*)(ncclComm_t);
using FnSuspend = ncclResult_t (*)(ncclComm_t, int);
using FnResume = ncclResult_t (*)(ncclComm_t);
using FnMemStats = ncclResult_t (*)(ncclComm_t, ncclCommMemStat_t, uint64_t*);
using FnAsyncErr = ncclResult_t (*)(ncclComm_t, ncclResult_t*);

static void waitReady(ncclComm_t comm) {
  auto fn = resolveSym<FnAsyncErr>("ncclCommGetAsyncError");
  if (!fn || !comm) return;
  ncclResult_t e = ncclInProgress;
  for (int i = 0; i < 600000; i++) {
    if (fn(comm, &e) != ncclSuccess || e != ncclInProgress) break;
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
}

static void track(ncclComm_t comm, int nr, int rk) {
  if (!comm) return;
  int dev = -1;
  cudaGetDevice(&dev);
  std::lock_guard<std::mutex> lk(g_mtx);
  if (g_comms.count(comm)) return;
  CommRec r;
  r.comm = comm;
  r.dev = dev;
  r.nRanks = nr;
  r.rank = rk;
  r.scope = g_cur_scope.load(std::memory_order_relaxed);
  r.seq = g_seq.fetch_add(1, std::memory_order_relaxed);
  g_comms[comm] = r;
}

static void untrack(ncclComm_t comm) {
  if (!comm) return;
  std::lock_guard<std::mutex> lk(g_mtx);
  g_comms.erase(comm);
}
} // namespace

extern "C" {

ncclResult_t ncclCommInitRank(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank) {
  auto fn = resolveSym<FnInitRank>("ncclCommInitRank");
  if (!fn) return ncclInternalError;
  bool top = (g_depth == 0);
  Guard g;
  ncclResult_t r = fn(comm, nranks, commId, rank);
  if (top && (r == ncclSuccess || r == ncclInProgress) && comm && *comm) track(*comm, nranks, rank);
  return r;
}

ncclResult_t ncclCommInitRankConfig(ncclComm_t* comm, int nranks, ncclUniqueId commId, int rank, ncclConfig_t* cfg) {
  auto fn = resolveSym<FnInitRankCfg>("ncclCommInitRankConfig");
  if (!fn) return ncclInternalError;
  bool top = (g_depth == 0);
  Guard g;
  ncclResult_t r = fn(comm, nranks, commId, rank, cfg);
  if (top && (r == ncclSuccess || r == ncclInProgress) && comm && *comm) track(*comm, nranks, rank);
  return r;
}

ncclResult_t ncclCommInitRankScalable(ncclComm_t* nc, int nr, int rk, int nid, ncclUniqueId* ids, ncclConfig_t* cfg) {
  auto fn = resolveSym<FnInitRankScal>("ncclCommInitRankScalable");
  if (!fn) return ncclInternalError;
  bool top = (g_depth == 0);
  Guard g;
  ncclResult_t r = fn(nc, nr, rk, nid, ids, cfg);
  if (top && (r == ncclSuccess || r == ncclInProgress) && nc && *nc) track(*nc, nr, rk);
  return r;
}

ncclResult_t ncclCommSplit(ncclComm_t comm, int color, int key, ncclComm_t* newcomm, ncclConfig_t* cfg) {
  auto fn = resolveSym<FnSplit>("ncclCommSplit");
  if (!fn) return ncclInternalError;
  bool top = (g_depth == 0);
  Guard g;
  ncclResult_t r = fn(comm, color, key, newcomm, cfg);
  if (top && (r == ncclSuccess || r == ncclInProgress) && newcomm && *newcomm) track(*newcomm, -1, -1);
  return r;
}

ncclResult_t ncclCommDestroy(ncclComm_t comm) {
  untrack(comm);
  auto fn = resolveSym<FnDestroy>("ncclCommDestroy");
  return fn ? fn(comm) : ncclInternalError;
}

ncclResult_t ncclCommAbort(ncclComm_t comm) {
  untrack(comm);
  auto fn = resolveSym<FnAbort>("ncclCommAbort");
  return fn ? fn(comm) : ncclInternalError;
}

void m1_nccl_set_scope(int scope) { g_cur_scope.store(scope, std::memory_order_relaxed); }

int m1_nccl_comm_count(int scope) {
  std::lock_guard<std::mutex> lk(g_mtx);
  int n = 0;
  for (const auto& kv : g_comms) {
    if (scope < 0 || kv.second.scope == scope) n++;
  }
  return n;
}

// Calls OFFICIAL Upstream NVIDIA ncclCommSuspend(comm, NCCL_SUSPEND_MEM) per communicator
int m1_nccl_suspend_scope(int scope) {
  auto fnSusp = resolveSym<FnSuspend>("ncclCommSuspend");
  if (!fnSusp) return -1;
  std::vector<CommRec> list;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (const auto& kv : g_comms) {
      if ((scope < 0 || kv.second.scope == scope) && !kv.second.suspended) list.push_back(kv.second);
    }
  }
  std::sort(list.begin(), list.end(), [](const CommRec& a, const CommRec& b) { return a.seq < b.seq; });
  for (auto& rec : list) {
    waitReady(rec.comm);
    ncclResult_t r = fnSusp(rec.comm, NCCL_SUSPEND_MEM);
    if (r != ncclSuccess) return (int)r;
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_comms.count(rec.comm)) g_comms[rec.comm].suspended = true;
  }
  return 0;
}

// Calls OFFICIAL Upstream NVIDIA ncclCommResume(comm) per communicator
int m1_nccl_resume_scope(int scope) {
  auto fnRes = resolveSym<FnResume>("ncclCommResume");
  if (!fnRes) return -1;
  std::vector<CommRec> list;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (const auto& kv : g_comms) {
      if ((scope < 0 || kv.second.scope == scope) && kv.second.suspended) list.push_back(kv.second);
    }
  }
  std::sort(list.begin(), list.end(), [](const CommRec& a, const CommRec& b) { return a.seq < b.seq; });
  for (auto& rec : list) {
    waitReady(rec.comm);
    ncclResult_t r = fnRes(rec.comm);
    if (r != ncclSuccess) return (int)r;
    std::lock_guard<std::mutex> lk(g_mtx);
    if (g_comms.count(rec.comm)) g_comms[rec.comm].suspended = false;
  }
  return 0;
}

int m1_nccl_get_stats(int scope, uint64_t* outTotal, uint64_t* outSuspend, uint64_t* outPersist, int* outCount) {
  auto fnStats = resolveSym<FnMemStats>("ncclCommMemStats");
  uint64_t tot = 0, susp = 0, pers = 0;
  int cnt = 0;
  std::vector<ncclComm_t> comms;
  {
    std::lock_guard<std::mutex> lk(g_mtx);
    for (const auto& kv : g_comms) {
      if (scope < 0 || kv.second.scope == scope) comms.push_back(kv.second.comm);
    }
  }
  cnt = (int)comms.size();
  if (fnStats) {
    for (ncclComm_t c : comms) {
      uint64_t v = 0;
      if (fnStats(c, ncclStatGpuMemTotal, &v) == ncclSuccess) tot += v;
      if (fnStats(c, ncclStatGpuMemSuspend, &v) == ncclSuccess) susp += v;
      if (fnStats(c, ncclStatGpuMemPersist, &v) == ncclSuccess) pers += v;
    }
  }
  if (outTotal) *outTotal = tot;
  if (outSuspend) *outSuspend = susp;
  if (outPersist) *outPersist = pers;
  if (outCount) *outCount = cnt;
  return 0;
}

} // extern "C"
CPP

g++ -O3 -std=c++17 -fPIC -shared -Wall -Wno-unused-function \
  -I"${UPSTREAM_NCCL_DIR}/build/include" -I"${CUDA_HOME}/include" \
  -L"${CUDA_HOME}/lib64" -L"${CUDA_HOME}/lib64/stubs" \
  "${HOOK_SRC}" -lcudart -ldl -lpthread -o "${HOOK_SO}"
ok "Built pure-Upstream M1 NCCL hook: ${HOOK_SO}"

# Python helper wrapper for M1 Upstream NCCL hook
cat > "${M1_DIR}/m1_nccl_hook.py" <<'PY'
"""Pure Upstream NCCL v2.32.7 scope-aware suspend/resume controller for M1 experiments."""
import ctypes, time

SCOPE_ALL = -1
SCOPE_TRAIN = 0
SCOPE_ROLLOUT = 1
SCOPE_WEIGHT_SYNC = 2

class UpstreamNcclHook:
    def __init__(self):
        self._lib = ctypes.CDLL(None)
        if not hasattr(self._lib, "m1_nccl_suspend_scope"):
            raise RuntimeError(
                "libm1_upstream_nccl_hook.so not preloaded. "
                "Launch with LD_PRELOAD=/workspace/m1_env/lib/libm1_upstream_nccl_hook.so:/workspace/upstream_nccl/build/lib/libnccl.so.2.32.7"
            )
        self._lib.m1_nccl_set_scope.argtypes = [ctypes.c_int]
        self._lib.m1_nccl_comm_count.argtypes = [ctypes.c_int]
        self._lib.m1_nccl_comm_count.restype = ctypes.c_int
        self._lib.m1_nccl_suspend_scope.argtypes = [ctypes.c_int]
        self._lib.m1_nccl_suspend_scope.restype = ctypes.c_int
        self._lib.m1_nccl_resume_scope.argtypes = [ctypes.c_int]
        self._lib.m1_nccl_resume_scope.restype = ctypes.c_int
        self._lib.m1_nccl_get_stats.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int),
        ]

    def set_scope(self, scope: int):
        self._lib.m1_nccl_set_scope(int(scope))

    def comm_count(self, scope: int = SCOPE_ALL) -> int:
        return int(self._lib.m1_nccl_comm_count(int(scope)))

    def suspend(self, scope: int = SCOPE_TRAIN) -> float:
        t0 = time.perf_counter()
        rc = int(self._lib.m1_nccl_suspend_scope(int(scope)))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"Upstream ncclCommSuspend failed: ncclResult_t={rc}")
        return dt_ms

    def resume(self, scope: int = SCOPE_TRAIN) -> float:
        t0 = time.perf_counter()
        rc = int(self._lib.m1_nccl_resume_scope(int(scope)))
        dt_ms = (time.perf_counter() - t0) * 1e3
        if rc != 0:
            raise RuntimeError(f"Upstream ncclCommResume failed: ncclResult_t={rc}")
        return dt_ms

    def stats(self, scope: int = SCOPE_ALL) -> dict:
        tot, susp, pers, cnt = ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_int(0)
        self._lib.m1_nccl_get_stats(int(scope), ctypes.byref(tot), ctypes.byref(susp), ctypes.byref(pers), ctypes.byref(cnt))
        return {
            "comms": int(cnt.value),
            "total_mb": tot.value / 1048576.0,
            "suspendable_mb": susp.value / 1048576.0,
            "persist_mb": pers.value / 1048576.0,
        }
PY
ok "Wrote ${M1_DIR}/m1_nccl_hook.py"

# ---------------------------------------------------------------- 3/8 Isolated Python Venv: vLLM + Ray + veRL
section "3/8 Install Isolated Python Env (vLLM + Ray + veRL + FSDP2)"

# Pick fastest PyPI mirror in China if reachable, else official PyPI
PIP_INDEX_URL="https://pypi.org/simple"
if curl -sI --connect-timeout 3 https://pypi.tuna.tsinghua.edu.cn/simple/ >/dev/null 2>&1; then
  PIP_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
elif curl -sI --connect-timeout 3 https://mirrors.cloud.tencent.com/pypi/simple/ >/dev/null 2>&1; then
  PIP_INDEX_URL="https://mirrors.cloud.tencent.com/pypi/simple"
fi
ok "PyPI index: ${PIP_INDEX_URL}"

# Ensure uv is available (handles slim Ubuntu containers even without python3-venv/ensurepip)
UV_BIN=$(command -v uv || true)
if [[ -z "${UV_BIN}" && ! -x "${VENV_DIR}/bin/uv" ]]; then
  python3 -m pip install -q -i "${PIP_INDEX_URL}" --break-system-packages uv 2>/dev/null \
    || python3 -m pip install -q -i "${PIP_INDEX_URL}" uv
  UV_BIN=$(command -v uv)
fi

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  log "Creating isolated venv at ${VENV_DIR} (does NOT touch base NGC container Python)..."
  if [[ -n "${UV_BIN}" ]]; then
    "${UV_BIN}" venv --python python3 --seed "${VENV_DIR}"
  else
    python3 -m venv "${VENV_DIR}"
  fi
fi
VPY="${VENV_DIR}/bin/python"
UV="${UV_BIN:-${VENV_DIR}/bin/uv}"
if [[ ! -x "${UV}" ]]; then
  "${VENV_DIR}/bin/pip" install -q -i "${PIP_INDEX_URL}" uv
  UV="${VENV_DIR}/bin/uv"
fi

# Strip broken base-container system torch/lib (cu130) from LD_LIBRARY_PATH while keeping cuda/compat & nvidia libs
CLEAN_LD=$(echo "${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/dist-packages/torch' | paste -sd: - || true)

# Check if vllm + ray + transformers + working CUDA 12.x torch are already installed cleanly
if LD_LIBRARY_PATH="${CLEAN_LD}" "${VPY}" -c "import torch, vllm, ray, transformers; assert torch.cuda.is_available() and str(torch.version.cuda).startswith('12.')" >/dev/null 2>&1; then
  ok "Core CUDA 12.x wheels (torch, vllm, ray, transformers) already verified in ${VENV_DIR}"
else
  log "Installing matched CUDA 12.x stack: vllm==0.8.5.post1 (torch 2.6.0+cu124 <= driver 12.9) + Ray + Transformers 4.51.3..."
  UV_DEFAULT_INDEX="${PIP_INDEX_URL}" "${UV}" pip install --python "${VPY}" \
    "vllm==0.8.5.post1" \
    "ray[default]>=2.40.0,<2.48.0" \
    "transformers==4.51.3" \
    "accelerate>=1.4.0,<1.8.0" \
    "datasets>=3.0.0,<4.0.0" \
    "pyarrow" \
    "pandas" \
    "hydra-core" \
    "omegaconf" \
    "tensordict==0.6.2" \
    "codetiming" \
    "peft" \
    "pylatexenc" \
    "math-verify" \
    "modelscope" \
    "huggingface_hub[hf_transfer]" \
    "wandb"
  # Hard assert CUDA 12.x torch works on this H20 driver before proceeding
  LD_LIBRARY_PATH="${CLEAN_LD}" "${VPY}" -c "import torch; print('[CHECK] venv torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA still unavailable in venv!'" \
    || die "PyTorch CUDA check failed inside ${VENV_DIR}"
  ok "Installed & verified CUDA 12.x vLLM + PyTorch + Ray + Transformers"
fi

# Install veRL (tag v0.4.1 matches vllm==0.8.5.post1 + Qwen3-30B-A3B; --no-deps preserves vLLM/PyTorch ABI!)
VERL_DIR="${M1_DIR}/verl"
if [[ ! -d "${VERL_DIR}/.git" ]]; then
  log "Cloning volcengine/verl (v0.4.1) into ${VERL_DIR}..."
  git clone --depth 1 --branch v0.4.1 https://github.com/volcengine/verl.git "${VERL_DIR}" 2>/dev/null \
    || git clone --depth 1 https://github.com/volcengine/verl.git "${VERL_DIR}" \
    || die "git clone volcengine/verl failed"
fi
if ! "${VPY}" -c "import verl" >/dev/null 2>&1; then
  log "Installing veRL (editable, --no-deps to preserve vLLM/PyTorch ABI)..."
  UV_DEFAULT_INDEX="${PIP_INDEX_URL}" "${UV}" pip install --python "${VPY}" \
    --no-build-isolation --no-deps -e "${VERL_DIR}"
fi
ok "veRL ready at ${VERL_DIR}"

# ---------------------------------------------------------------- 4/8 Model Auto-Detect / Download
section "4/8 Model Check & Download (${MODEL_ID})"

MODEL_SHORT="${MODEL_ID##*/}"
MODEL_PATH=""

# First search existing directories under MODEL_BASE and /workspace/models
for root in "${MODEL_BASE}" "/workspace/models"; do
  [[ -d "${root}" ]] || continue
  found=$(find "${root}" -maxdepth 3 -type f -name "config.json" 2>/dev/null \
    | grep -i "${MODEL_SHORT}" | head -n 1 || true)
  if [[ -n "${found}" ]]; then
    MODEL_PATH="$(dirname "${found}")"
    break
  fi
done

if [[ -n "${MODEL_PATH}" && -f "${MODEL_PATH}/config.json" ]]; then
  ok "Found existing model weights at ${MODEL_PATH} (skipping download)"
else
  MODEL_PATH="${MODEL_BASE}/${MODEL_SHORT}"
  if [[ "${SKIP_DOWNLOAD}" -eq 1 ]]; then
    warn "--skip-download set; expected model path: ${MODEL_PATH}"
  else
    mkdir -p "${MODEL_PATH}"
    log "Downloading ${MODEL_ID} (~61 GB for Qwen3-30B-A3B) to ${MODEL_PATH}..."
    if [[ "${HAS_MODELSCOPE}" -eq 1 ]]; then
      log "Using ModelScope mirror (fast in China)..."
      "${VENV_DIR}/bin/modelscope" download --model "${MODEL_ID}" --local_dir "${MODEL_PATH}" \
        || { warn "ModelScope failed, falling back to hf-mirror..."; HAS_MODELSCOPE=0; }
    fi
    if [[ ! -f "${MODEL_PATH}/config.json" && "${HAS_HFMIRROR}" -eq 1 ]]; then
      log "Using hf-mirror.com with hf_transfer..."
      HF_ENDPOINT="https://hf-mirror.com" HF_HUB_ENABLE_HF_TRANSFER=1 \
        "${VPY}" -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', local_dir='${MODEL_PATH}')"
    fi
    [[ -f "${MODEL_PATH}/config.json" ]] || die "Model download failed (config.json missing in ${MODEL_PATH})"
    ok "Model downloaded cleanly to ${MODEL_PATH} ($(du -sh "${MODEL_PATH}" | cut -f1))"
  fi
fi

# ---------------------------------------------------------------- 5/8 GRPO Dataset Preparation
section "5/8 Prepare Fixed-Seed GRPO Math Dataset (veRL Parquet Format)"

TRAIN_PQ="${M1_DIR}/data/m1_math_train.parquet"
VAL_PQ="${M1_DIR}/data/m1_math_val.parquet"

if [[ -f "${TRAIN_PQ}" && -f "${VAL_PQ}" ]]; then
  ok "GRPO dataset already prepared at ${M1_DIR}/data/"
elif [[ "${SKIP_DOWNLOAD}" -eq 1 ]]; then
  warn "--skip-download set; skipping dataset preparation"
else
  log "Preparing deterministic GRPO MATH/GSM8K parquet dataset..."
  HF_ENDPOINT="https://hf-mirror.com" "${VPY}" - "${TRAIN_PQ}" "${VAL_PQ}" <<'PY'
import sys, random, pandas as pd
train_out, val_out = sys.argv[1], sys.argv[2]

sys_prompt = "Solve the following math problem step by step and put your final answer inside \\boxed{}."
records = []

# Try downloading MATH or GSM8K from hf-mirror; fall back to deterministic synthetic math prompts
try:
    from datasets import load_dataset
    for ds_name, cfg, split, q_key, a_key in [
        ("DigitalLearningGmbH/MATH-lighteval", None, "train", "problem", "solution"),
        ("openai/gsm8k", "main", "train", "question", "answer"),
    ]:
        try:
            ds = load_dataset(ds_name, cfg, split=split) if cfg else load_dataset(ds_name, split=split)
            for idx, ex in enumerate(ds):
                if idx >= 2048:
                    break
                q = str(ex[q_key])
                a = str(ex[a_key])
                records.append({
                    "data_source": ds_name,
                    "prompt": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": q},
                    ],
                    "ability": "math",
                    "reward_model": {"style": "rule", "ground_truth": a[-64:]},
                    "extra_info": {"split": "train", "index": idx},
                })
            if len(records) >= 512:
                print(f"[OK] Loaded {len(records)} real prompts from {ds_name}")
                break
        except Exception as e:
            print(f"[WARN] Could not load {ds_name}: {e}")
except Exception as e:
    print(f"[WARN] datasets import issue: {e}")

if len(records) < 512:
    rng = random.Random(42)
    records = []
    for idx in range(1024):
        a, b, c = rng.randint(17, 997), rng.randint(13, 887), rng.randint(5, 97)
        ans = a * b + c * c
        q = (f"Compute the exact integer value of {a} * {b} + {c}^2. "
             f"Show a complete, rigorous step-by-step verification and factorize the result.")
        records.append({
            "data_source": "m1_synthetic_math",
            "prompt": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": q},
            ],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(ans)},
            "extra_info": {"split": "train", "index": idx},
        })
    print(f"[OK] Generated {len(records)} deterministic fixed-seed math prompts")

rng = random.Random(2026)
rng.shuffle(records)
pd.DataFrame(records[:-128]).to_parquet(train_out)
pd.DataFrame(records[-128:]).to_parquet(val_out)
print(f"[OK] Saved train={len(records)-128} -> {train_out}, val=128 -> {val_out}")
PY
  ok "Dataset ready: ${TRAIN_PQ}"
fi

# ---------------------------------------------------------------- 6/8 Unified Env & 32-GPU Ray Launcher
section "6/8 Generate M1 Runtime Env & No-SSH 32-GPU Ray Cluster Scripts"

cat > "${M1_DIR}/m1_env.sh" <<EOF
# Source this before starting Ray or running M1 experiments on 4x8 H20
export M1_DIR="${M1_DIR}"
export M1_VENV="${VENV_DIR}"
export M1_MODEL_PATH="${MODEL_PATH}"
export M1_TRAIN_PARQUET="${TRAIN_PQ}"
export M1_VAL_PARQUET="${VAL_PQ}"
export M1_MASTER_IP="${MASTER_IP}"
export M1_NODE_IP="${NODE_IP}"
export M1_NODE_RANK="${NODE_RANK}"
export HBM_GB="${HBM_GB}"

export PATH="${VENV_DIR}/bin:\${PATH}"
export PYTHONPATH="${M1_DIR}:\${PYTHONPATH:-}"

# Pure Upstream NVIDIA NCCL v2.32.7 (NO VComm, NO AMem)
# Strip any broken system dist-packages/torch (cu130) from LD_LIBRARY_PATH while keeping cuda/compat & nvidia libs
_M1_BASE_LD=\$(echo "\${LD_LIBRARY_PATH:-}" | tr ':' '\n' | grep -v '/dist-packages/torch' | paste -sd: - || true)
export M1_UPSTREAM_NCCL_LIB="${UPSTREAM_LIB}"
export M1_NCCL_HOOK_LIB="${HOOK_SO}"
export VLLM_NCCL_SO_PATH="${UPSTREAM_LIB}"
export LD_LIBRARY_PATH="${UPSTREAM_NCCL_DIR}/build/lib:${M1_DIR}/lib:${CUDA_HOME}/lib64:\${_M1_BASE_LD}"

# Verified 4x8 H20 RoCEv2 NCCL settings (CRITICAL: disable HPC-X libnccl-net.so!)
export NCCL_NET_PLUGIN=none
export NCCL_COLLNET_ENABLE=0
export NCCL_CUMEM_ENABLE=1
export NCCL_MNNVL_ENABLE=0
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${IB_HCA}"
export NCCL_IB_GID_INDEX="${GID_INDEX}"
export NCCL_IB_TC="${IB_TC}"
export NCCL_IB_QPS_PER_CONNECTION="${IB_QPS}"
export NCCL_DEBUG=WARN
unset NCCL_DEBUG_SUBSYS

# Ray & vLLM runtime settings (let vLLM auto-select best Hopper attention backend)
export RAY_DEDUP_LOGS=0
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
ulimit -l unlimited 2>/dev/null || true
EOF
ok "Wrote ${M1_DIR}/m1_env.sh"

# No-SSH 32-GPU Ray Cluster Starter (run identical command on all 4 nodes; Node 0 starts first!)
cat > "${M1_DIR}/start_ray_node.sh" <<'EOF'
#!/usr/bin/env bash
set -eu
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/m1_env.sh"

# Set M1_PRELOAD_UPSTREAM_NCCL=1 (default) so every Ray GPU worker loads Upstream NCCL v2.32.7 + M1 Hook
if [[ "${M1_PRELOAD_UPSTREAM_NCCL:-1}" == "1" ]]; then
  export LD_PRELOAD="${M1_NCCL_HOOK_LIB}:${M1_UPSTREAM_NCCL_LIB}"
else
  unset LD_PRELOAD
fi

ray stop --force >/dev/null 2>&1 || true

if [[ "${M1_NODE_RANK}" -eq 0 ]]; then
  echo "[Ray Head] Starting on ${M1_NODE_IP}:6379 (8 GPUs, LD_PRELOAD=${LD_PRELOAD:-none})..."
  ray start --head \
    --node-ip-address="${M1_NODE_IP}" \
    --port=6379 \
    --num-gpus=8 \
    --disable-usage-stats
  echo "[Ray Head] Ready! Now run 'bash /workspace/m1_env/start_ray_node.sh' on Nodes 1, 2, 3."
  echo "[Ray Head] Then verify 32 GPUs with: source /workspace/m1_env/m1_env.sh && ray status"
else
  echo "[Ray Worker ${M1_NODE_RANK}] Joining ${M1_MASTER_IP}:6379 from ${M1_NODE_IP} (8 GPUs)..."
  ray start \
    --address="${M1_MASTER_IP}:6379" \
    --node-ip-address="${M1_NODE_IP}" \
    --num-gpus=8 \
    --disable-usage-stats
  echo "[Ray Worker ${M1_NODE_RANK}] Joined successfully!"
fi
EOF
chmod +x "${M1_DIR}/start_ray_node.sh"
ok "Wrote ${M1_DIR}/start_ray_node.sh"

# ---------------------------------------------------------------- 7/8 Smoke Verification
section "7/8 Smoke Verification (Packages + Upstream NCCL v2.32.7 LD_PRELOAD Check)"

if [[ "${SKIP_TEST}" -eq 0 ]]; then
  (
    source "${M1_DIR}/m1_env.sh"
    export LD_PRELOAD="${M1_NCCL_HOOK_LIB}:${M1_UPSTREAM_NCCL_LIB}"
    python3 - <<'PY'
import os, torch, vllm, ray, transformers, verl
from m1_nccl_hook import UpstreamNcclHook

nccl_ver = torch.cuda.nccl.version()
print(f"[OK] torch={torch.__version__}  cuda={torch.version.cuda}  gpus={torch.cuda.device_count()}")
print(f"[OK] nccl={nccl_ver}  vllm={vllm.__version__}  ray={ray.__version__}  transformers={transformers.__version__}")
assert torch.cuda.is_available() and torch.cuda.device_count() >= 1, "CUDA unavailable!"
assert nccl_ver == (2, 32, 7), f"Expected Upstream NCCL (2, 32, 7), got {nccl_ver}!"

hook = UpstreamNcclHook()
print(f"[OK] UpstreamNcclHook loaded cleanly (tracked_comms={hook.comm_count()})")

mp = os.environ.get("M1_MODEL_PATH", "")
if mp and os.path.isfile(os.path.join(mp, "config.json")):
    cfg = transformers.AutoConfig.from_pretrained(mp, trust_remote_code=True)
    print(f"[OK] Model config verified: {mp} (model_type={cfg.model_type}, layers={getattr(cfg, 'num_hidden_layers', '?')})")
else:
    print(f"[WARN] Model config.json not present yet at {mp} (normal if --skip-download)")
PY
  ) || die "Smoke verification failed!"
  ok "All M1 software & pure Upstream NCCL v2.32.7 hook checks PASSED!"
else
  warn "Skipped smoke verification (--skip-test)"
fi

# ---------------------------------------------------------------- 8/8 Next Steps
section "8/8 DONE (Node ${NODE_RANK}: ${NODE_IP})"
echo "${GRN}M1 environment is ready on Node ${NODE_RANK}!${RST}"
echo "  1) Run this exact setup_m1_node.sh on all 4 nodes."
echo "  2) Form the 32-GPU Ray cluster (ZERO SSH needed):"
echo "       Node 0 first : bash ${M1_DIR}/start_ray_node.sh"
echo "       Nodes 1,2,3  : bash ${M1_DIR}/start_ray_node.sh"
echo "  3) Verify 32 GPUs on Node 0:"
echo "       source ${M1_DIR}/m1_env.sh && ray status"
