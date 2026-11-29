#!/usr/bin/env bash
# ==============================================================================
# VComm + DeepEP + NCCL 全栈自动检测、编译、配置与验收一体化脚本
#
# 适用场景：
#   - 单节点独立执行（零 SSH 依赖，多机集群各节点拉取代码后直接运行同一条命令）
#   - 自动发现本机已 clone 的 VComm / DeepEP / NCCL 仓库，不重复 clone、不破坏原代码
#   - 自动保护当前健康的 PyTorch（严格 --no-deps / --no-build-isolation，绝不覆写 torch）
#   - 智能增量编译（按组件源码变化 + GPU_ARCH + CUDA 版本判断是否需要重编，已编好秒过）
#
# 9 阶段全流程：
#   [1/9] 硬件 / GPU 架构 / CUDA / 编译器 / 内核 RDMA & IBGDA 能力体检
#   [2/9] RDMA 网卡 (IB / RoCEv2 / mlx5_bond) / GID / OOB / HPC-X 冲突与 GPU-NIC 亲和探测
#   [3/9] 健康 CUDA Python 自动优选 + 已 clone 仓库 (VComm / DeepEP / NCCL / AMem) 自动扫描
#   [4/9] 编译 VComm 核心纯 C++ 统一内存池 (libvcomm_pool.so + 单元测试)
#   [5/9] 编译与配置 NCCL (内置 VComm-NCCL v2.32.7 + 已 clone 外部/官方 Upstream NCCL)
#   [6/9] 编译 VComm Python 运行时 Hooks (libvcomm_pg_hook.so / libvcomm_symm_ep.so) 与 Benchmarks
#   [7/9] 自动检测/配置 NVSHMEM (含 IBGDA 与 libnvshmem_host.so 软链) 并编译安装 DeepEP
#   [8/9] 打包运行时 Bundle 并生成一键可 source 的环境脚本 (env_vcomm_full.sh / env_upstream_nccl.sh)
#   [9/9] 全链路动态库依赖 (ldd)、导出符号、CUDA VMM、RDMA、PyTorch/DeepEP/VComm & LD_PRELOAD 实机验收
#
# 用法示例：
#   # 默认全自动检测并配置（推荐，直接运行即可）：
#   bash scripts/setup_all.sh
#
#   # 仅体检与探测已 clone 路径，不做任何编译或安装：
#   bash scripts/setup_all.sh --check-only
#
#   # 手动指定已 clone 的 DeepEP / NCCL 路径或 Python：
#   bash scripts/setup_all.sh --deepep-dir /root/workspace/DeepEP --nccl-dir /root/workspace/nccl
#
#   # 同时强制生成一份纯官方 Upstream NCCL v2.32.7 基线（即使未单独 clone nccl）：
#   bash scripts/setup_all.sh --build-upstream-nccl
#
#   # 对外部干净的官方 NCCL v2.32.7 应用 VComm Thin Adapter 并编译：
#   bash scripts/setup_all.sh --nccl-dir /root/workspace/nccl --nccl-mode patch-external
# ==============================================================================

set -euo pipefail

# ======================== 全局状态与错误捕获 ========================
CURRENT_PHASE="init"
CURRENT_LOG=""

RED=$'\033[0;31m'
GRN=$'\033[0;32m'
YEL=$'\033[1;33m'
CYN=$'\033[0;36m'
BLU=$'\033[0;34m'
BLD=$'\033[1m'
RST=$'\033[0m'

log_info()    { printf '%s[SETUP]%s %s\n' "${CYN}" "${RST}" "$*"; }
log_ok()      { printf '%s[  OK ]%s %s\n' "${GRN}" "${RST}" "$*"; }
log_warn()    { printf '%s[ WARN]%s %s\n' "${YEL}" "${RST}" "$*"; }
log_err()     { printf '%s[ FAIL]%s %s\n' "${RED}" "${RST}" "$*" >&2; }
log_section() { printf '\n%s==============================================================================%s\n' "${BLD}${BLU}" "${RST}"; printf '%s  %s%s\n' "${BLD}${BLU}" "$*" "${RST}"; printf '%s==============================================================================%s\n' "${BLD}${BLU}" "${RST}"; }

on_err() {
    local rc=$?
    local line=$1
    local cmd=$2
    log_err "阶段 [${CURRENT_PHASE}] 第 ${line} 行异常退出 (exit=${rc}): ${cmd}"
    if [[ -n "${CURRENT_LOG}" && -f "${CURRENT_LOG}" ]]; then
        local err_lines
        err_lines="$(grep -nE 'error:|fatal error:|FAILED:|No such file|undefined reference|cannot find -l' "${CURRENT_LOG}" 2>/dev/null | awk 'NR<=35{print}' || true)"
        if [[ -n "${err_lines}" ]]; then
            log_err "关键报错摘要 (${CURRENT_LOG}):"
            printf '%s\n' "${err_lines}" >&2
        fi
        log_err "相关日志最后 40 行 (${CURRENT_LOG}):"
        tail -n 40 "${CURRENT_LOG}" >&2 || true
    fi
    exit "${rc}"
}
trap 'on_err "${LINENO}" "${BASH_COMMAND}"' ERR

# ======================== 默认路径与可配参数 ========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PARENT_DIR="$(dirname "${REPO_ROOT}")"

WORK_BASE="${WORK_BASE:-${HOME}/vcomm_workspace}"
BUNDLE_DIR="${BUNDLE_DIR:-/tmp/vcomm_h20_bundle}"
ENV_DIR="${ENV_DIR:-${REPO_ROOT}/results/env}"
LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs/setup_all}"

# 可手动覆盖的探测目标
DEEPEP_DIR="${DEEPEP_DIR:-}"
DEEPEP_NCCL_ROOT="${EP_NCCL_ROOT_DIR:-}"
EXT_NCCL_DIR="${NCCL_DIR:-}"
NVSHMEM_DIR="${NVSHMEM_DIR:-}"
PYTHON_BIN="${PYTHON_BIN:-}"
CUDA_HOME="${CUDA_HOME:-}"
CXX="${CXX:-}"
GPU_ARCH_OVERRIDE="${GPU_ARCH:-}"
JOBS="${JOBS:-}"
DEEPEP_MAX_JOBS="${DEEPEP_MAX_JOBS:-}"

# 集群/网络覆盖
HOSTS_CSV="${HOSTS:-}"
MASTER_IP="${MASTER_IP:-}"
LOCAL_IP="${LOCAL_IP:-}"
NODE_RANK_OVERRIDE="${NODE_RANK:-}"

# 模式与开关
NCCL_MODE="auto"            # auto | both | vcomm-only | patch-external
BUILD_UPSTREAM_NCCL=0
BUILD_NVSHMEM_SRC=0
REBUILD_VCOMM=0
REBUILD_NCCL=0
REBUILD_DEEPEP=0
SKIP_DEEPEP=0
USE_EXISTING_DEEPEP=0
SKIP_NCCL=0
SKIP_BENCHMARKS=0
SKIP_VERIFY=0
NO_APT=0
CHECK_ONLY=0
ALLOW_CLONE_MISSING=1

GITHUB_PREFIX="${GITHUB_PREFIX:-https://mirrors.tencent.com/github.com}"
PIP_INDEX_URL="${PIP_INDEX_URL:-}"

# 状态统计
declare -A STATUS_MAP=()
declare -a WARNINGS=()
add_warn() {
    WARNINGS+=("$1")
    log_warn "$1"
}

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_all.sh [options]

核心路径与检测覆盖（不传则全部自动探测）：
  --deepep-dir DIR             指定已 clone 的 DeepEP 源码目录
  --deepep-nccl-dir DIR        指定 DeepEP V2 (NCCL GIN) 链接的 NCCL 根目录（默认 VComm-NCCL build）
  --nccl-dir DIR               指定已 clone 的外部 NCCL 源码目录
  --nvshmem-dir DIR            指定本机已安装的 NVSHMEM 目录
  --python PATH                指定带 CUDA PyTorch 的 python 路径
  --cuda-home DIR              指定 CUDA_HOME（默认自动探测）
  --gpu-arch ARCH              指定 GPU 架构（如 sm_90 / sm_80 / sm_120，默认自动探测）
  --bundle-dir DIR             统一运行时打包目录（默认 /tmp/vcomm_h20_bundle）
  --work-base DIR              工作与辅助源码缓存目录（默认 ~/vcomm_workspace）
  --jobs N                     C++/NCCL 并行编译线程数（默认自动取 min(nproc, 64)）

模式与行为控制：
  --check-only                 仅做全量环境、硬件、仓库、依赖体检，不修改不编译
  --nccl-mode MODE             auto（默认：编 VComm-NCCL + 自动编已发现的外部 NCCL）
                               both（编 VComm-NCCL + 强制确保有纯 Upstream NCCL 基线）
                               vcomm-only（仅编 VComm-NCCL，跳过外部/Upstream NCCL）
                               patch-external（对外部干净 NCCL 2.32.7 应用 VComm Thin Adapter 并编译）
  --build-upstream-nccl        确保编译纯官方 Upstream NCCL v2.32.7 基线（即使未单独 clone nccl）
  --build-nvshmem-from-source  强制从源码编译 NVSHMEM 3.2.5（开启 IBGDA + 应用 DeepEP 补丁）
  --github-prefix URL          git clone 镜像前缀（默认 https://mirrors.tencent.com/github.com）
  --no-clone                   若未找到 DeepEP 仓库则报错退出，不自动 git clone
  --no-apt                     缺少系统头文件时不尝试 apt-get 自动补装

重编 / 跳过开关：
  --rebuild-vcomm              强制重编 libvcomm_pool.so、python hooks、benchmarks
  --rebuild-nccl               强制重编 VComm-NCCL 与外部 NCCL
  --rebuild-deepep             强制重编 DeepEP
  --rebuild-all                强制全部重编
  --skip-deepep                跳过 NVSHMEM 与 DeepEP 配置
  --use-existing-deepep        若当前 Python/镜像已自带可用的 deep_ep，直接复用，不从源码覆盖重编
  --skip-nccl                  跳过 NCCL 编译（仅保留已有构建）
  --skip-benchmarks            跳过 benchmarks 编译
  --skip-verify                跳过末尾全链路自检

网络 / 集群覆盖（可选）：
  --hosts IP0,IP1,...          集群节点 IP 列表（用于自动映射 NODE_RANK 与 MASTER_IP）
  --master-ip IP               主节点 IP
  --local-ip IP                本机通信 IP
  --node-rank N                本机节点编号 (0..N-1)
  -h, --help                   显示帮助
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deepep-dir)                DEEPEP_DIR="$2"; shift 2 ;;
        --deepep-nccl-dir)           DEEPEP_NCCL_ROOT="$2"; shift 2 ;;
        --nccl-dir)                  EXT_NCCL_DIR="$2"; shift 2 ;;
        --nvshmem-dir)               NVSHMEM_DIR="$2"; shift 2 ;;
        --python)                    PYTHON_BIN="$2"; shift 2 ;;
        --cuda-home)                 CUDA_HOME="$2"; shift 2 ;;
        --gpu-arch)                  GPU_ARCH_OVERRIDE="$2"; shift 2 ;;
        --bundle-dir)                BUNDLE_DIR="$2"; shift 2 ;;
        --work-base)                 WORK_BASE="$2"; shift 2 ;;
        --jobs)                      JOBS="$2"; shift 2 ;;
        --check-only)                CHECK_ONLY=1; shift ;;
        --nccl-mode)                 NCCL_MODE="$2"; shift 2 ;;
        --build-upstream-nccl)       BUILD_UPSTREAM_NCCL=1; shift ;;
        --build-nvshmem-from-source) BUILD_NVSHMEM_SRC=1; shift ;;
        --github-prefix)             GITHUB_PREFIX="$2"; shift 2 ;;
        --no-clone)                  ALLOW_CLONE_MISSING=0; shift ;;
        --no-apt)                    NO_APT=1; shift ;;
        --rebuild-vcomm)             REBUILD_VCOMM=1; shift ;;
        --rebuild-nccl)              REBUILD_NCCL=1; shift ;;
        --rebuild-deepep)            REBUILD_DEEPEP=1; shift ;;
        --rebuild-all)               REBUILD_VCOMM=1; REBUILD_NCCL=1; REBUILD_DEEPEP=1; shift ;;
        --skip-deepep)               SKIP_DEEPEP=1; shift ;;
        --use-existing-deepep)       USE_EXISTING_DEEPEP=1; shift ;;
        --skip-nccl)                 SKIP_NCCL=1; shift ;;
        --skip-benchmarks)           SKIP_BENCHMARKS=1; shift ;;
        --skip-verify)               SKIP_VERIFY=1; shift ;;
        --hosts)                     HOSTS_CSV="$2"; shift 2 ;;
        --master-ip)                 MASTER_IP="$2"; shift 2 ;;
        --local-ip)                  LOCAL_IP="$2"; shift 2 ;;
        --node-rank)                 NODE_RANK_OVERRIDE="$2"; shift 2 ;;
        -h|--help)                   usage; exit 0 ;;
        *)                           log_err "未知参数: $1"; usage; exit 1 ;;
    esac
done

GITHUB_PREFIX="${GITHUB_PREFIX%/}"

case "${NCCL_MODE}" in
    auto|both|vcomm-only|patch-external) ;;
    *) log_err "不支持的 --nccl-mode: ${NCCL_MODE}（可选 auto|both|vcomm-only|patch-external）"; exit 1 ;;
esac
if [[ "${NCCL_MODE}" == "both" ]]; then BUILD_UPSTREAM_NCCL=1; fi

if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    mkdir -p "${WORK_BASE}/src" "${WORK_BASE}/locks" "${ENV_DIR}" "${LOG_DIR}"
fi

# ======================== 通用工具函数 ========================
canonical_path() {
    local p="$1"
    if command -v realpath >/dev/null 2>&1; then
        realpath -m "$p" 2>/dev/null || echo "$p"
    elif command -v readlink >/dev/null 2>&1; then
        readlink -f "$p" 2>/dev/null || echo "$p"
    else
        echo "$p"
    fi
}

component_fingerprint() {
    # 基于该子目录的 git tree hash + 未提交改动 hash 生成精确指纹，避免其他目录 commit 触发误重编
    local repo="$1"
    local subpath="$2"
    local extra="${3:-}"
    local tree_hash="nogit"
    local dirty_hash="clean"
    if [[ -d "${repo}/.git" ]] || git -C "${repo}" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        if [[ -n "${subpath}" && "${subpath}" != "." ]]; then
            tree_hash="$(git -C "${repo}" rev-parse "HEAD:${subpath}" 2>/dev/null || git -C "${repo}" rev-parse HEAD 2>/dev/null || echo nogit)"
            dirty_hash="$(git -C "${repo}" diff HEAD -- "${subpath}" 2>/dev/null | sha256sum | awk '{print $1}')"
        else
            tree_hash="$(git -C "${repo}" rev-parse HEAD 2>/dev/null || echo nogit)"
            dirty_hash="$(git -C "${repo}" diff HEAD 2>/dev/null | sha256sum | awk '{print $1}')"
        fi
    fi
    printf '%s|%s|%s\n' "${tree_hash}" "${dirty_hash}" "${extra}"
}

check_target_up_to_date() {
    # 若目标产物已存在，且 (stamp 匹配 OR 无任何源文件比产物更新) 则视为无需重编
    local force_rebuild="$1"
    local target_file="$2"
    local stamp_file="$3"
    local expected_fp="$4"
    local src_dir="$5"

    [[ "${force_rebuild}" -eq 0 ]] || return 1
    [[ -f "${target_file}" ]] || return 1

    if [[ -f "${stamp_file}" ]]; then
        local prev_fp
        prev_fp="$(cat "${stamp_file}" 2>/dev/null || true)"
        if [[ "${prev_fp}" == "${expected_fp}" ]]; then
            return 0
        fi
        return 1
    fi

    # 兼容脚本首次运行前用户已经手动编好的产物（无 stamp 文件，但产物比源码更新）
    if [[ -d "${src_dir}" ]]; then
        local newer
        newer="$(find "${src_dir}" -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.hpp' -o -name 'Makefile' -o -name '*.mk' \) -newer "${target_file}" 2>/dev/null | awk 'NR==1{print}' || true)"
        if [[ -z "${newer}" ]]; then
            mkdir -p "$(dirname "${stamp_file}")" 2>/dev/null || true
            printf '%s\n' "${expected_fp}" > "${stamp_file}" 2>/dev/null || true
            return 0
        fi
    fi
    return 1
}

check_ldd_clean() {
    local bin="$1"
    local extra_ld="${2:-}"
    local out
    out="$(LD_LIBRARY_PATH="${extra_ld}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" ldd "${bin}" 2>&1 || true)"
    if grep -q "not found" <<< "${out}"; then
        log_err "动态库缺失 (${bin}):"
        grep "not found" <<< "${out}" >&2 || true
        return 1
    fi
    return 0
}

check_symbols_exported() {
    local lib="$1"
    shift
    local syms_dump
    syms_dump="$(nm -D --defined-only "${lib}" 2>/dev/null || readelf -Ws "${lib}" 2>/dev/null || true)"
    local missing=()
    local s
    for s in "$@"; do
        if ! grep -qw "${s}" <<< "${syms_dump}"; then
            missing+=("${s}")
        fi
    done
    if [[ ${#missing[@]} -gt 0 ]]; then
        log_err "${lib} 缺少预期导出符号: ${missing[*]}"
        return 1
    fi
    return 0
}

# ==============================================================================
# [1/9] 硬件 / GPU 架构 / CUDA / 编译器 / 内核能力体检
# ==============================================================================
CURRENT_PHASE="1/9 Hardware & Toolchain"
log_section "[1/9] 硬件、GPU 架构、CUDA 工具链与内核能力自动体检"

if ! command -v nvidia-smi >/dev/null 2>&1; then
    log_err "未检测到 nvidia-smi！请确认容器已正确挂载 NVIDIA GPU。"
    exit 1
fi

NVIDIA_SMI_FULL="$(nvidia-smi)"
GPU_QUERY="$(nvidia-smi --query-gpu=index,name,memory.total,compute_cap,driver_version --format=csv,noheader,nounits)"
GPUS_PER_NODE="$(printf '%s\n' "${GPU_QUERY}" | wc -l | tr -d ' ')"
GPU_NAME="$(printf '%s\n' "${GPU_QUERY}" | awk -F',' 'NR==1{print $2}' | xargs)"
VRAM_MB="$(printf '%s\n' "${GPU_QUERY}" | awk -F',' 'NR==1{print $3}' | xargs)"
COMPUTE_CAP_DOT="$(printf '%s\n' "${GPU_QUERY}" | awk -F',' 'NR==1{print $4}' | xargs)"
DRV_VER="$(printf '%s\n' "${GPU_QUERY}" | awk -F',' 'NR==1{print $5}' | xargs)"
HBM_GB=$(( (VRAM_MB + 512) / 1024 ))

DRIVER_CUDA_STR="$(printf '%s\n' "${NVIDIA_SMI_FULL}" | awk '/CUDA Version:/ {for(i=2;i<=NF;i++) if($(i-1)=="CUDA" && $i=="Version:" && !f){print $(i+1); f=1}} END{if(!f) print "12.8"}')"
DRIVER_CUDA_MAJOR="${DRIVER_CUDA_STR%%.*}"
DRIVER_CUDA_MINOR="$(echo "${DRIVER_CUDA_STR#*.}" | cut -d'.' -f1)"
DRIVER_CUDA_INT=$(( DRIVER_CUDA_MAJOR * 1000 + DRIVER_CUDA_MINOR * 10 ))

COMPUTE_CAP_INT="$(printf '%s' "${COMPUTE_CAP_DOT}" | tr -d '. ')"
if [[ -n "${GPU_ARCH_OVERRIDE}" ]]; then
    GPU_ARCH="${GPU_ARCH_OVERRIDE}"
    COMPUTE_CAP_INT="${GPU_ARCH#sm_}"
    if [[ "${#COMPUTE_CAP_INT}" -ge 2 ]]; then
        TORCH_CUDA_ARCH_LIST="${COMPUTE_CAP_INT:0:$((${#COMPUTE_CAP_INT}-1))}.${COMPUTE_CAP_INT:$((${#COMPUTE_CAP_INT}-1)):1}"
    else
        TORCH_CUDA_ARCH_LIST="${COMPUTE_CAP_DOT}"
    fi
else
    GPU_ARCH="sm_${COMPUTE_CAP_INT:-90}"
    TORCH_CUDA_ARCH_LIST="${COMPUTE_CAP_DOT:-9.0}"
fi
COMPUTE_ARCH="${GPU_ARCH/sm_/compute_}"
NVCC_GENCODE="-gencode=arch=${COMPUTE_ARCH},code=${GPU_ARCH}"

log_ok "主机: $(hostname) | GPU: ${GPUS_PER_NODE}x ${GPU_NAME} (${HBM_GB} GB HBM, cc=${COMPUTE_CAP_DOT}, arch=${GPU_ARCH})"
log_ok "驱动: ${DRV_VER} (Driver Max CUDA=${DRIVER_CUDA_STR})"

# 探测 CUDA_HOME
if [[ -z "${CUDA_HOME}" ]]; then
    if [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        CUDA_HOME="/usr/local/cuda"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA_HOME="$(dirname "$(dirname "$(canonical_path "$(command -v nvcc)")")")"
    else
        CUDA_HOME="$(ls -d /usr/local/cuda-* 2>/dev/null | sort -V | awk 'END{print}' || true)"
    fi
fi
if [[ -z "${CUDA_HOME}" || ! -x "${CUDA_HOME}/bin/nvcc" ]]; then
    log_err "未找到可用 nvcc（CUDA_HOME=${CUDA_HOME:-<empty>}），请使用 --cuda-home 指定。"
    exit 1
fi
NVCC_VER="$("${CUDA_HOME}/bin/nvcc" --version | awk '/release/ {for(i=1;i<=NF;i++) if($i=="release") {gsub(/,/, "", $(i+1)); print $(i+1); exit}}')"
CUDA_MAJOR="${NVCC_VER%%.*}"
CUDA_MINOR="$(echo "${NVCC_VER#*.}" | cut -d'.' -f1)"
log_ok "CUDA_HOME=${CUDA_HOME} | nvcc=${NVCC_VER} | NVCC_GENCODE=${NVCC_GENCODE}"

# 探测编译器与构建工具
if [[ -z "${CXX}" ]]; then
    CXX="$(command -v g++ || command -v c++ || true)"
fi
if [[ -z "${CXX}" || ! -x "$(command -v "${CXX}" 2>/dev/null || echo "${CXX}")" ]]; then
    log_err "未找到 C++ 编译器 g++！"
    exit 1
fi
CXX_VER="$("${CXX}" -dumpversion 2>/dev/null || echo 0)"
CXX_MAJOR="${CXX_VER%%.*}"

NPROC_TOTAL="$(nproc 2>/dev/null || echo 16)"
if [[ -z "${JOBS}" ]]; then
    JOBS=$(( NPROC_TOTAL > 64 ? 64 : NPROC_TOTAL ))
fi
if [[ -z "${DEEPEP_MAX_JOBS}" ]]; then
    DEEPEP_MAX_JOBS=$(( NPROC_TOTAL > 16 ? 16 : NPROC_TOTAL ))
fi
log_ok "编译器: CXX=${CXX} (v${CXX_VER}) | CPU=${NPROC_TOTAL} 核 | JOBS=${JOBS} | DEEPEP_MAX_JOBS=${DEEPEP_MAX_JOBS}"

# 自动补齐缺失的系统 RDMA / 构建开发包（仅 root 且未 --no-apt 且非 --check-only）
MISSING_SYS_PKGS=()
[[ -f /usr/include/infiniband/verbs.h ]]  || MISSING_SYS_PKGS+=(libibverbs-dev)
[[ -f /usr/include/infiniband/mlx5dv.h ]] || MISSING_SYS_PKGS+=(libibverbs-dev)
[[ -f /usr/include/elfutils/libdwfl.h ]]  || MISSING_SYS_PKGS+=(libdw-dev libelf-dev)
command -v ibv_devinfo >/dev/null 2>&1    || MISSING_SYS_PKGS+=(ibverbs-utils)
command -v make >/dev/null 2>&1           || MISSING_SYS_PKGS+=(build-essential)
command -v cmake >/dev/null 2>&1          || MISSING_SYS_PKGS+=(cmake)
command -v ninja >/dev/null 2>&1          || MISSING_SYS_PKGS+=(ninja-build)

if [[ ${#MISSING_SYS_PKGS[@]} -gt 0 ]]; then
    # 去重
    UNIQUE_PKGS="$(printf '%s\n' "${MISSING_SYS_PKGS[@]}" | sort -u | tr '\n' ' ')"
    if [[ "${CHECK_ONLY}" -eq 1 || "${NO_APT}" -eq 1 ]]; then
        add_warn "缺少系统开发包/工具: ${UNIQUE_PKGS}（可手动 apt-get install 或去掉 --no-apt）"
    elif command -v apt-get >/dev/null 2>&1 && [[ "$(id -u)" -eq 0 ]]; then
        log_info "自动补装缺失系统包: ${UNIQUE_PKGS}"
        apt-get update -qq && apt-get install -y -qq ${UNIQUE_PKGS} rdma-core ibverbs-providers || add_warn "apt-get 补装部分失败，请检查网络或手动安装: ${UNIQUE_PKGS}"
    else
        add_warn "非 root 或无 apt-get，请手动安装缺失包: ${UNIQUE_PKGS}"
    fi
fi

# 检查 libcuda.so 链接路径（部分容器仅有 libcuda.so.1 无 libcuda.so，编译期需 LIBRARY_PATH 含 stubs）
if ! ldconfig -p 2>/dev/null | grep -q 'libcuda\.so ' && [[ -f "${CUDA_HOME}/lib64/stubs/libcuda.so" ]]; then
    export LIBRARY_PATH="${CUDA_HOME}/lib64/stubs${LIBRARY_PATH:+:${LIBRARY_PATH}}"
    log_info "检测到编译期缺少 unversioned libcuda.so，已自动附加 LIBRARY_PATH=${CUDA_HOME}/lib64/stubs（仅编译链接用，不影响运行时）"
fi

# 检查 ulimit -l / 内核模块 / IMEX / IBGDA StreamMemOPs
ulimit -l unlimited 2>/dev/null || true
MEMLOCK_CUR="$(ulimit -l 2>/dev/null || echo unknown)"
if [[ "${MEMLOCK_CUR}" == "unlimited" ]]; then
    log_ok "ulimit -l = unlimited（满足 multi-GiB dma-buf MR 与 mlx5dv UMR 要求）"
else
    add_warn "ulimit -l = ${MEMLOCK_CUR}（非 unlimited！GPUDirect RDMA / UMR 大内存注册可能 ENOMEM，建议配置 /etc/security/limits.d/99-rdma.conf）"
fi

LSMOD_OUT="$(lsmod 2>/dev/null || true)"
HAS_IB_UVERBS=0; if grep -q '^ib_uverbs' <<< "${LSMOD_OUT}"; then HAS_IB_UVERBS=1; fi
HAS_MLX5_IB=0;   if grep -q '^mlx5_ib' <<< "${LSMOD_OUT}"; then HAS_MLX5_IB=1; fi
HAS_PEERMEM=0;   if grep -qE '^(nvidia_peermem|nv_peer_mem)' <<< "${LSMOD_OUT}"; then HAS_PEERMEM=1; fi

if [[ -e /dev/nvidia-caps-imex-channels ]]; then
    IPC_HANDLE_MODE="FABRIC_AVAILABLE"
else
    IPC_HANDLE_MODE="POSIX_FD"
fi

STREAM_MEMOPS="unknown"
if [[ -r /proc/driver/nvidia/params ]]; then
    STREAM_MEMOPS="$(awk -F':' '/EnableStreamMemOPs/ {gsub(/[[:space:]]/, "", $2); print $2; exit}' /proc/driver/nvidia/params 2>/dev/null || echo unknown)"
fi
log_info "内核与驱动特性: ib_uverbs=${HAS_IB_UVERBS} mlx5_ib=${HAS_MLX5_IB} peermem=${HAS_PEERMEM} IPC=${IPC_HANDLE_MODE} EnableStreamMemOPs=${STREAM_MEMOPS}"
if [[ "${STREAM_MEMOPS}" == "0" ]]; then
    add_warn "NVIDIA 驱动 EnableStreamMemOPs=0：DeepEP Normal 模式正常，但 DeepEP Low-Latency IBGDA 需要 NVreg_EnableStreamMemOPs=1（宿主机驱动参数）"
fi

# ==============================================================================
# [2/9] RDMA 网络拓扑、OOB 网卡、GID Index、HPC-X 冲突探测
# ==============================================================================
CURRENT_PHASE="2/9 RDMA & Network Fabric"
log_section "[2/9] RDMA 网络拓扑、GID Index、HPC-X 插件与 GPU-NIC 亲和探测"

# 节点列表与本机 IP / NODE_RANK
declare -a NODES=()
if [[ -n "${HOSTS_CSV}" ]]; then
    IFS=',' read -r -a NODES <<< "${HOSTS_CSV}"
fi

# 自动选择 OOB 接口（优先 bond1，其次到 MASTER_IP 的路由口，最后首个非回环 IPv4 口）
SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-}"
if [[ -z "${LOCAL_IP}" ]]; then
    ALL_LOCAL_IPS=" $(hostname -I 2>/dev/null || true) "
    if [[ ${#NODES[@]} -gt 0 ]]; then
        for cand_ip in "${NODES[@]}"; do
            if [[ "${ALL_LOCAL_IPS}" == *" ${cand_ip} "* ]]; then
                LOCAL_IP="${cand_ip}"
                break
            fi
        done
    fi
fi

if [[ -z "${SOCKET_IFNAME}" ]]; then
    if [[ -n "${LOCAL_IP}" ]]; then
        SOCKET_IFNAME="$(ip -o -4 addr show 2>/dev/null | awk -v ip="${LOCAL_IP}" '$4 ~ "^"ip"/" {print $2; exit}' || true)"
    fi
fi
if [[ -z "${SOCKET_IFNAME}" ]]; then
    BOND1_IP="$(ip -4 -o addr show dev bond1 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | awk 'NR==1{print}' || true)"
    if [[ -n "${BOND1_IP}" ]]; then
        SOCKET_IFNAME="bond1"
        LOCAL_IP="${LOCAL_IP:-${BOND1_IP}}"
    elif [[ -n "${MASTER_IP}" ]]; then
        SOCKET_IFNAME="$(ip -4 route get "${MASTER_IP}" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="dev"){print $(i+1); exit}}' || true)"
    fi
fi
if [[ -z "${SOCKET_IFNAME}" ]]; then
    SOCKET_IFNAME="$(ip -o -4 addr show scope global 2>/dev/null | awk 'NR==1{print $2}' || echo eth0)"
fi
if [[ -z "${LOCAL_IP}" ]]; then
    LOCAL_IP="$(ip -4 -o addr show dev "${SOCKET_IFNAME}" 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | awk 'NR==1{print}' || hostname -I 2>/dev/null | awk '{print $1}' || echo 127.0.0.1)"
fi
if [[ -z "${MASTER_IP}" ]]; then
    if [[ ${#NODES[@]} -gt 0 ]]; then
        MASTER_IP="${NODES[0]}"
    else
        MASTER_IP="${LOCAL_IP}"
    fi
fi

NODE_RANK=0
if [[ -n "${NODE_RANK_OVERRIDE}" ]]; then
    NODE_RANK="${NODE_RANK_OVERRIDE}"
elif [[ ${#NODES[@]} -gt 0 ]]; then
    for idx in "${!NODES[@]}"; do
        if [[ "${NODES[$idx]}" == "${LOCAL_IP}" ]]; then
            NODE_RANK="${idx}"
            break
        fi
    done
fi
log_ok "OOB 网络: IF=${SOCKET_IFNAME} | LOCAL_IP=${LOCAL_IP} | MASTER_IP=${MASTER_IP} | NODE_RANK=${NODE_RANK}"

# 自动探测 RDMA HCA（优先 mlx5_bond_*，其次 PORT_ACTIVE 的 mlx5_*）
VCOMM_IB_HCAS=""
NCCL_IB_HCA_VAL="${NCCL_IB_HCA:-}"
FIRST_HCA=""

BOND_HCAS="$(ls -d /sys/class/infiniband/mlx5_bond_* 2>/dev/null | xargs -r -n1 basename | sort -V | paste -sd, - || true)"
if [[ -n "${BOND_HCAS}" ]]; then
    VCOMM_IB_HCAS="${BOND_HCAS}"
    if [[ -z "${NCCL_IB_HCA_VAL}" ]]; then NCCL_IB_HCA_VAL="=${BOND_HCAS}"; fi
    FIRST_HCA="$(echo "${BOND_HCAS}" | cut -d, -f1)"
elif command -v ibv_devinfo >/dev/null 2>&1; then
    IB_INFO_FULL="$(ibv_devinfo -v 2>/dev/null || true)"
    ACTIVE_HCAS="$(printf '%s\n' "${IB_INFO_FULL}" | awk '
        /hca_id:/ { hca=$2 }
        /state:[[:space:]]+PORT_ACTIVE/ { if (hca != "" && !seen[hca]++) list=(list?list","hca:hca) }
        END { print list }
    ')"
    VCOMM_IB_HCAS="${ACTIVE_HCAS}"
    if [[ -z "${NCCL_IB_HCA_VAL}" && -n "${ACTIVE_HCAS}" ]]; then NCCL_IB_HCA_VAL="=${ACTIVE_HCAS}"; fi
    FIRST_HCA="$(echo "${ACTIVE_HCAS}" | cut -d, -f1)"
elif [[ -d /sys/class/infiniband ]]; then
    ALL_HCAS="$(ls -1 /sys/class/infiniband 2>/dev/null | sort -V | paste -sd, - || true)"
    VCOMM_IB_HCAS="${ALL_HCAS}"
    if [[ -z "${NCCL_IB_HCA_VAL}" && -n "${ALL_HCAS}" ]]; then NCCL_IB_HCA_VAL="=${ALL_HCAS}"; fi
    FIRST_HCA="$(echo "${ALL_HCAS}" | cut -d, -f1)"
fi

# 探测链路类型 (IB vs RoCEv2) 与精确 GID_INDEX
LINK_TYPE="UNKNOWN"
GID_INDEX="${NCCL_IB_GID_INDEX:-}"
if [[ -n "${FIRST_HCA}" ]]; then
    LINK_LAYER="$(cat "/sys/class/infiniband/${FIRST_HCA}/ports/1/link_layer" 2>/dev/null || true)"
    if [[ "${LINK_LAYER}" == *"InfiniBand"* ]]; then
        LINK_TYPE="IB"
        GID_INDEX="${GID_INDEX:-0}"
    elif [[ "${LINK_LAYER}" == *"Ethernet"* ]]; then
        LINK_TYPE="RoCEv2"
        if [[ -z "${GID_INDEX}" ]]; then
            for i in 0 1 2 3 4 5 6 7 8 9 10 11; do
                g="$(cat "/sys/class/infiniband/${FIRST_HCA}/ports/1/gids/${i}" 2>/dev/null || continue)"
                t="$(cat "/sys/class/infiniband/${FIRST_HCA}/ports/1/gid_attrs/types/${i}" 2>/dev/null || true)"
                if [[ "${t}" == *"RoCE v2"* && "${g}" == *"0000:ffff:"* ]]; then
                    GID_INDEX="${i}"
                    break
                fi
            done
            GID_INDEX="${GID_INDEX:-3}"
        fi
    fi
fi
GID_INDEX="${GID_INDEX:-0}"
IB_TC="${NCCL_IB_TC:-160}"
IB_QPS="${NCCL_IB_QPS_PER_CONNECTION:-4}"

if [[ -n "${VCOMM_IB_HCAS}" ]]; then
    log_ok "RDMA Fabric: LINK=${LINK_TYPE} | NCCL_IB_HCA=${NCCL_IB_HCA_VAL} | GID_INDEX=${GID_INDEX} | TC=${IB_TC} | QPS=${IB_QPS}"
else
    add_warn "未检测到活跃的 InfiniBand/RoCE HCA（/sys/class/infiniband 为空），单机模式可用，跨机 RDMA 需检查网卡驱动"
fi

# 检查外部 HPC-X libnccl-net.so 插件冲突（H20 容器中常见坑！）
EXT_NET_PLUGINS="$(find /opt/hpcx /usr/lib /usr/local/lib -maxdepth 4 -name "libnccl-net.so*" 2>/dev/null | awk 'NR<=3{print}' | paste -sd' ' - || true)"
NEED_DISABLE_NET_PLUGIN=0
if [[ -n "${EXT_NET_PLUGINS}" ]]; then
    NEED_DISABLE_NET_PLUGIN=1
    log_warn "检测到容器预装外部 NCCL 网络插件: ${EXT_NET_PLUGINS}"
    log_ok   "将在生成的环境配置中强制设置 NCCL_NET_PLUGIN=none，避免与 NCCL v2.32.7 内置 NET/IB 冲突"
fi

# 检查 NVSwitch / NVLS 拓扑
TOPO_OUT="$(nvidia-smi topo -m 2>/dev/null || true)"
HAS_NVLINK=0; if grep -qE 'NV[0-9]+' <<< "${TOPO_OUT}"; then HAS_NVLINK=1; fi
log_info "机内 GPU 互联: NVLink=${HAS_NVLINK}（详细拓扑将写入 ${LOG_DIR}/gpu_topo.txt）"
if [[ "${CHECK_ONLY}" -eq 0 ]]; then
    printf '%s\n' "${TOPO_OUT}" > "${LOG_DIR}/gpu_topo.txt"
fi

# ==============================================================================
# [3/9] Python/PyTorch 自动优选 + 已 clone 仓库 (VComm / DeepEP / NCCL) 扫描
# ==============================================================================
CURRENT_PHASE="3/9 Repo & Python Discovery"
log_section "[3/9] 健康 CUDA Python 自动优选 & 已 clone 仓库自动扫描"

test_python_cuda() {
    local py="$1"
    [[ -x "${py}" ]] || return 1
    "${py}" -c "import torch, sys; assert torch.cuda.is_available(), 'cuda_unavail'; print(f'{torch.__version__}|{torch.version.cuda}|{torch.cuda.device_count()}')" 2>/dev/null
}

select_healthy_python() {
    local candidates=()
    if [[ -n "${PYTHON_BIN}" ]]; then candidates+=("${PYTHON_BIN}"); fi
    if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("${VIRTUAL_ENV}/bin/python"); fi
    if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("${CONDA_PREFIX}/bin/python"); fi
    local which_py3
    which_py3="$(command -v python3 2>/dev/null || true)"
    if [[ -n "${which_py3}" ]]; then candidates+=("${which_py3}"); fi
    candidates+=(
        "/workspace/m1_venv/bin/python"
        "/root/workspace/m1_venv/bin/python"
        "/opt/conda/bin/python"
        "/usr/local/bin/python3"
        "/usr/bin/python3"
    )
    local env_py
    for env_py in /opt/conda/envs/*/bin/python /root/miniconda3/envs/*/bin/python /root/anaconda3/envs/*/bin/python "${HOME}"/miniconda3/envs/*/bin/python; do
        if [[ -x "${env_py}" ]]; then candidates+=("${env_py}"); fi
    done

    local seen=" "
    local py info
    for py in "${candidates[@]}"; do
        [[ -x "${py}" ]] || continue
        local real_py
        real_py="$(canonical_path "${py}")"
        [[ "${seen}" == *" ${real_py} "* ]] && continue
        seen+="${real_py} "
        if info="$(test_python_cuda "${py}")"; then
            echo "${py}|${info}"
            return 0
        else
            local raw_info
            raw_info="$("${py}" -c "import torch; print(f'{torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}')" 2>/dev/null || echo "no_torch")"
            log_warn "候选 Python 不可用于 CUDA: ${py} (${raw_info})" >&2
        fi
    done
    return 1
}

ORIG_TORCH_VER=""
ORIG_TORCH_CUDA=""
TORCH_GPU_CNT=0
if PY_RES="$(select_healthy_python)"; then
    PYTHON_BIN="$(echo "${PY_RES}" | cut -d'|' -f1)"
    ORIG_TORCH_VER="$(echo "${PY_RES}" | cut -d'|' -f2)"
    ORIG_TORCH_CUDA="$(echo "${PY_RES}" | cut -d'|' -f3)"
    TORCH_GPU_CNT="$(echo "${PY_RES}" | cut -d'|' -f4)"
    log_ok "已选定健康 CUDA Python: ${PYTHON_BIN} (PyTorch=${ORIG_TORCH_VER}, CUDA=${ORIG_TORCH_CUDA}, GPUs=${TORCH_GPU_CNT})"
else
    if [[ "${SKIP_DEEPEP}" -eq 1 && "${CHECK_ONLY}" -eq 0 ]]; then
        PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
        add_warn "未找到 torch.cuda 可用的 Python（已 --skip-deepep，继续 C++ 组件构建）"
    else
        log_err "所有候选 Python 均无可用的 CUDA PyTorch（常见原因：pip 误装了 +cu130 与当前驱动 CUDA ${DRIVER_CUDA_STR} 不兼容）。请先修复 PyTorch 或用 --python 指定健康环境。"
        [[ "${CHECK_ONLY}" -eq 1 ]] || exit 1
        PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"
    fi
fi

# 检查 VComm 自身仓库状态
VCOMM_BRANCH="$(git -C "${REPO_ROOT}" rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown)"
VCOMM_COMMIT="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"
VCOMM_SUBJECT="$(git -C "${REPO_ROOT}" log -1 --format='%s' 2>/dev/null || echo unknown)"
log_ok "VComm 仓库: ${REPO_ROOT} (branch=${VCOMM_BRANCH}, commit=${VCOMM_COMMIT})"
log_info "  最新提交: ${VCOMM_SUBJECT}"

# 自动发现已 clone 的 DeepEP 目录
is_valid_deepep_dir() {
    local d="$1"
    [[ -n "${d}" && -d "${d}" && -f "${d}/setup.py" && ( -d "${d}/deep_ep" || -d "${d}/csrc" ) ]]
}

discover_deepep_dir() {
    local cands=()
    if [[ -n "${DEEPEP_DIR}" ]]; then cands+=("${DEEPEP_DIR}"); fi
    cands+=(
        "${PARENT_DIR}/DeepEP"
        "${PARENT_DIR}/deepep"
        "${PARENT_DIR}/deep_ep"
        "/root/workspace/DeepEP"
        "/root/workspace/deepep"
        "/workspace/DeepEP"
        "/workspace/deepep"
        "${HOME}/DeepEP"
        "${HOME}/deepep"
        "${WORK_BASE}/src/DeepEP"
        "${HOME}/vcomm_m1_workspace/src/DeepEP"
        "/data/DeepEP"
        "/opt/DeepEP"
    )
    local d
    for d in "${cands[@]}"; do
        if is_valid_deepep_dir "${d}"; then
            canonical_path "${d}"
            return 0
        fi
    done
    # 兜底浅层搜索（maxdepth 3，跳过 VComm 本身，避免 pipe 内 break 触发 SIGPIPE）
    local search_root sub p
    for search_root in "${PARENT_DIR}" /root/workspace /workspace "${HOME}"; do
        [[ -d "${search_root}" ]] || continue
        while IFS= read -r sub; do
            [[ -n "${sub}" ]] || continue
            p="$(dirname "${sub}")"
            if is_valid_deepep_dir "${p}"; then
                canonical_path "${p}"
                return 0
            fi
        done < <(find "${search_root}" -maxdepth 3 -path "${REPO_ROOT}" -prune -o -name "deep_ep" -type d -print 2>/dev/null || true)
    done
    return 1
}

if found_deepep="$(discover_deepep_dir)"; then
    DEEPEP_DIR="${found_deepep}"
    DEEPEP_COMMIT="$(git -C "${DEEPEP_DIR}" rev-parse --short HEAD 2>/dev/null || echo nogit)"
    log_ok "已自动发现已 clone 的 DeepEP: ${DEEPEP_DIR} (commit=${DEEPEP_COMMIT})"
else
    log_warn "未自动发现本地已 clone 的 DeepEP 目录（可用 --deepep-dir 手动指定；未指定 --no-clone 时阶段 7 将自动克隆）"
fi

# 自动发现已 clone 的外部 NCCL 目录（排除 VComm/vcomm_nccl 本身）
VCOMM_NCCL_CANON="$(canonical_path "${REPO_ROOT}/vcomm_nccl")"

is_valid_ext_nccl_dir() {
    local d="$1"
    [[ -n "${d}" && -d "${d}" && -f "${d}/makefiles/version.mk" && -f "${d}/src/nccl.h.in" ]] || return 1
    local cd
    cd="$(canonical_path "${d}")"
    [[ "${cd}" != "${VCOMM_NCCL_CANON}" ]] || return 1
    return 0
}

inspect_nccl_repo() {
    local d="$1"
    local maj min pat ver flavor commit
    maj="$(awk -F'=' '/^[[:space:]]*NCCL_MAJOR[[:space:]]*:?=/{gsub(/[^0-9]/,"",$2); print $2; exit}' "${d}/makefiles/version.mk" 2>/dev/null || echo 0)"
    min="$(awk -F'=' '/^[[:space:]]*NCCL_MINOR[[:space:]]*:?=/{gsub(/[^0-9]/,"",$2); print $2; exit}' "${d}/makefiles/version.mk" 2>/dev/null || echo 0)"
    pat="$(awk -F'=' '/^[[:space:]]*NCCL_PATCH[[:space:]]*:?=/{gsub(/[^0-9]/,"",$2); print $2; exit}' "${d}/makefiles/version.mk" 2>/dev/null || echo 0)"
    ver="${maj}.${min}.${pat}"
    commit="$(git -C "${d}" rev-parse --short HEAD 2>/dev/null || echo nogit)"
    if grep -qE "vcomm_pool|VCOMM_POOL" "${d}/src/Makefile" "${d}/src/mem_manager.cc" 2>/dev/null; then
        flavor="VCOMM_PATCHED"
    elif grep -qiE "libamem|amem_nccl|gmm_common" "${d}/src/Makefile" "${d}/src/init.cc" "${d}/src/mem_manager.cc" 2>/dev/null; then
        flavor="AMEM_PATCHED"
    else
        flavor="CLEAN_UPSTREAM"
    fi
    echo "${ver}|${flavor}|${commit}"
}

discover_ext_nccl_dir() {
    local cands=()
    if [[ -n "${EXT_NCCL_DIR}" ]]; then cands+=("${EXT_NCCL_DIR}"); fi
    cands+=(
        "${PARENT_DIR}/nccl"
        "${PARENT_DIR}/NCCL"
        "${PARENT_DIR}/upstream_nccl"
        "${PARENT_DIR}/nccl-2.32.7"
        "${PARENT_DIR}/nccl_v2.32.7"
        "/root/workspace/nccl"
        "/root/workspace/upstream_nccl"
        "/workspace/nccl"
        "/workspace/upstream_nccl"
        "${HOME}/nccl"
        "${HOME}/upstream_nccl"
        "${WORK_BASE}/upstream_nccl"
        "${HOME}/vcomm_m1_workspace/src/nccl"
        "/data/nccl"
    )
    local d
    for d in "${cands[@]}"; do
        if is_valid_ext_nccl_dir "${d}"; then
            canonical_path "${d}"
            return 0
        fi
    done
    local search_root f p
    for search_root in "${PARENT_DIR}" /root/workspace /workspace "${HOME}"; do
        [[ -d "${search_root}" ]] || continue
        while IFS= read -r f; do
            [[ -n "${f}" ]] || continue
            p="$(dirname "$(dirname "${f}")")"
            if is_valid_ext_nccl_dir "${p}"; then
                canonical_path "${p}"
                return 0
            fi
        done < <(find "${search_root}" -maxdepth 3 -path "${REPO_ROOT}" -prune -o -name "nccl.h.in" -type f -print 2>/dev/null || true)
    done
    return 1
}

EXT_NCCL_VER=""
EXT_NCCL_FLAVOR=""
EXT_NCCL_COMMIT=""
if found_nccl="$(discover_ext_nccl_dir)"; then
    EXT_NCCL_DIR="${found_nccl}"
    NCCL_META="$(inspect_nccl_repo "${EXT_NCCL_DIR}")"
    EXT_NCCL_VER="$(echo "${NCCL_META}" | cut -d'|' -f1)"
    EXT_NCCL_FLAVOR="$(echo "${NCCL_META}" | cut -d'|' -f2)"
    EXT_NCCL_COMMIT="$(echo "${NCCL_META}" | cut -d'|' -f3)"
    log_ok "已自动发现已 clone 的外部 NCCL: ${EXT_NCCL_DIR} (v${EXT_NCCL_VER}, flavor=${EXT_NCCL_FLAVOR}, commit=${EXT_NCCL_COMMIT})"
else
    log_info "未发现独立外部 NCCL 仓库；将直接使用仓库内置的 ${REPO_ROOT}/vcomm_nccl（如需纯官方基线可加 --build-upstream-nccl）"
fi

# 顺带检测 NVSHMEM 当前状态（仅信息汇报，不修改）
nvshmem_dir_valid() {
    local d="$1"
    [[ -n "${d}" && -f "${d}/include/nvshmem.h" ]] && \
        ([[ -f "${d}/lib/libnvshmem_device.a" ]] || [[ -f "${d}/lib/libnvshmem_device.bc" ]] || [[ -f "${d}/lib64/libnvshmem_device.a" ]])
}

detect_existing_nvshmem() {
    local cands=()
    if [[ -n "${NVSHMEM_DIR}" ]]; then cands+=("${NVSHMEM_DIR}"); fi
    if [[ -n "${PYTHON_BIN}" && -x "${PYTHON_BIN}" ]]; then
        local py_nv
        py_nv="$("${PYTHON_BIN}" -c "import nvidia.nvshmem, pathlib; print(pathlib.Path(nvidia.nvshmem.__file__).parent)" 2>/dev/null || true)"
        if [[ -n "${py_nv}" ]]; then cands+=("${py_nv}"); fi
    fi
    cands+=(
        "/sgl-workspace/nvshmem/install"
        "/sgl-workspace/nvshmem"
        "${WORK_BASE}/nvshmem_install"
        "${HOME}/vcomm_m1_workspace/nvshmem_install"
        "${PARENT_DIR}/nvshmem"
        "/root/workspace/nvshmem"
        "/workspace/nvshmem"
        "/usr/local/nvshmem"
        "/opt/nvidia/nvshmem"
        "/usr"
    )
    local d
    for d in "${cands[@]}"; do
        if nvshmem_dir_valid "${d}"; then
            canonical_path "${d}"
            return 0
        fi
    done
    local dev_a
    dev_a="$(find /usr /opt "${HOME}" /workspace /root/workspace -maxdepth 5 -name "libnvshmem_device.a" 2>/dev/null | awk 'NR==1{print}' || true)"
    if [[ -n "${dev_a}" ]]; then
        local root_d
        root_d="$(dirname "$(dirname "${dev_a}")")"
        if nvshmem_dir_valid "${root_d}"; then
            canonical_path "${root_d}"
            return 0
        fi
    fi
    return 1
}

PRE_NVSHMEM="$(detect_existing_nvshmem || true)"
if [[ -n "${PRE_NVSHMEM}" ]]; then
    log_ok "已检测到本地 NVSHMEM: ${PRE_NVSHMEM}"
else
    log_info "暂未检测到本地完整 NVSHMEM（阶段 7 将自动安装 nvidia-nvshmem-cu${CUDA_MAJOR} 或源码编译）"
fi

# 顺带检测 AMem（仅供记录）
AMEM_DIR=""
for cand_amem in "${PARENT_DIR}/asystem-amem" /root/workspace/asystem-amem /workspace/asystem-amem "${HOME}/asystem-amem"; do
    if [[ -d "${cand_amem}" ]]; then
        AMEM_DIR="$(canonical_path "${cand_amem}")"
        log_info "检测到可选基线 AMem 仓库: ${AMEM_DIR}"
        break
    fi
done

if [[ "${CHECK_ONLY}" -eq 1 ]]; then
    log_section "CHECK-ONLY 体检报告汇总"
    printf '  GPU / Arch     : %sx %s (%s GB, %s, driver=%s, max_cuda=%s)\n' "${GPUS_PER_NODE}" "${GPU_NAME}" "${HBM_GB}" "${GPU_ARCH}" "${DRV_VER}" "${DRIVER_CUDA_STR}"
    printf '  CUDA / CXX     : %s (nvcc %s) | %s (v%s)\n' "${CUDA_HOME}" "${NVCC_VER}" "${CXX}" "${CXX_VER}"
    printf '  RDMA / OOB     : %s | HCA=%s | GID=%s | IF=%s | IP=%s | HPC-X_disable=%s\n' "${LINK_TYPE}" "${NCCL_IB_HCA_VAL:-none}" "${GID_INDEX}" "${SOCKET_IFNAME}" "${LOCAL_IP}" "${NEED_DISABLE_NET_PLUGIN}"
    printf '  Python / Torch : %s | PyTorch=%s (CUDA %s)\n' "${PYTHON_BIN:-none}" "${ORIG_TORCH_VER:-none}" "${ORIG_TORCH_CUDA:-none}"
    printf '  VComm Repo     : %s (%s @ %s)\n' "${REPO_ROOT}" "${VCOMM_BRANCH}" "${VCOMM_COMMIT}"
    printf '  DeepEP Repo    : %s\n' "${DEEPEP_DIR:-<未找到>}"
    printf '  Ext NCCL Repo  : %s (%s %s)\n' "${EXT_NCCL_DIR:-<未找到>}" "${EXT_NCCL_VER:-}" "${EXT_NCCL_FLAVOR:-}"
    printf '  NVSHMEM        : %s\n' "${PRE_NVSHMEM:-<待安装>}"
    if [[ ${#WARNINGS[@]} -gt 0 ]]; then
        printf '\n  注意事项 (%d):\n' "${#WARNINGS[@]}"
        for w in "${WARNINGS[@]}"; do printf '    - %s\n' "${w}"; done
    fi
    exit 0
fi

# ==============================================================================
# [4/9] 编译 VComm 核心纯 C++ 统一内存池 (libvcomm_pool.so)
# ==============================================================================
CURRENT_PHASE="4/9 Build libvcomm_pool"
log_section "[4/9] 编译 VComm 核心统一内存池 (libvcomm_pool.so)"

VCOMM_POOL_SO="${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so"
VCOMM_POOL_STAMP="${REPO_ROOT}/vcomm_pool/build/.vcomm_build_stamp"
VCOMM_POOL_FP="$(component_fingerprint "${REPO_ROOT}" "vcomm_pool" "${GPU_ARCH}|${NVCC_VER}|${CXX_VER}")"

if check_target_up_to_date "${REBUILD_VCOMM}" "${VCOMM_POOL_SO}" "${VCOMM_POOL_STAMP}" "${VCOMM_POOL_FP}" "${REPO_ROOT}/vcomm_pool" && \
   [[ -x "${REPO_ROOT}/vcomm_pool/build/test_unified_pool_e2e" ]]; then
    log_ok "libvcomm_pool.so 及测试已是最新，跳过重复编译（强制重编请加 --rebuild-vcomm）"
else
    CURRENT_LOG="${LOG_DIR}/build_vcomm_pool.log"
    log_info "正在编译 vcomm_pool (GPU_ARCH=${GPU_ARCH}, CUDA_HOME=${CUDA_HOME}) -> ${CURRENT_LOG}"
    [[ "${REBUILD_VCOMM}" -eq 1 ]] && make -C "${REPO_ROOT}/vcomm_pool" clean >/dev/null 2>&1 || true
    make -C "${REPO_ROOT}/vcomm_pool" all \
        CUDA_HOME="${CUDA_HOME}" \
        GPU_ARCH="${GPU_ARCH}" \
        CXX="${CXX}" \
        2>&1 | tee "${CURRENT_LOG}"
    printf '%s\n' "${VCOMM_POOL_FP}" > "${VCOMM_POOL_STAMP}"
    CURRENT_LOG=""
fi

check_ldd_clean "${VCOMM_POOL_SO}" "${CUDA_HOME}/lib64"
check_symbols_exported "${VCOMM_POOL_SO}" \
    vcommPoolCreate vcommPoolDestroy vcommPoolAlloc vcommPoolAllocIpc \
    vcommPoolPreparePeerIpcImport vcommPoolTryRegMr vcommPoolSuspendBatch vcommPoolResumeBatch \
    vcommSymmMrReg vcommSymmMrSuspend vcommSymmMrResume vcommSymmMrDereg
STATUS_MAP[vcomm_pool]="PASS"
log_ok "libvcomm_pool.so 验收通过: $(ls -lh "${VCOMM_POOL_SO}" | awk '{print $5, $9}')"

# ==============================================================================
# [5/9] 编译与配置 NCCL（VComm-NCCL + 外部/Upstream NCCL）
# ==============================================================================
CURRENT_PHASE="5/9 Build NCCL"
log_section "[5/9] 编译与配置 NCCL（VComm-NCCL + 外部/官方 Upstream NCCL）"

VCOMM_NCCL_DIR="${REPO_ROOT}/vcomm_nccl"
VCOMM_NCCL_LIB="${VCOMM_NCCL_DIR}/build/lib/libnccl.so.2.32.7"
VCOMM_NCCL_STAMP="${VCOMM_NCCL_DIR}/build/.vcomm_build_stamp"
VCOMM_NCCL_FP="$(component_fingerprint "${REPO_ROOT}" "vcomm_nccl" "${VCOMM_POOL_FP}|${NVCC_GENCODE}")"

UPSTREAM_NCCL_DIR=""
UPSTREAM_NCCL_LIB=""
EXT_NCCL_BUILT_LIB=""

if [[ "${SKIP_NCCL}" -eq 1 ]]; then
    STATUS_MAP[vcomm_nccl]="SKIP"
    STATUS_MAP[ext_nccl]="SKIP"
    log_warn "已指定 --skip-nccl，跳过 NCCL 编译"
else
    # 5A. 编译仓库内置 Thin-Adapter VComm-NCCL v2.32.7
    VCOMM_NCCL_HDR_NEWER=""
    if [[ -f "${VCOMM_NCCL_LIB}" && -f "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" && "${REPO_ROOT}/vcomm_pool/include/vcomm_pool.h" -nt "${VCOMM_NCCL_LIB}" ]]; then
        VCOMM_NCCL_HDR_NEWER="1"
    fi
    if [[ -z "${VCOMM_NCCL_HDR_NEWER}" ]] && check_target_up_to_date "${REBUILD_NCCL}" "${VCOMM_NCCL_LIB}" "${VCOMM_NCCL_STAMP}" "${VCOMM_NCCL_FP}" "${VCOMM_NCCL_DIR}/src"; then
        log_ok "VComm-NCCL (v2.32.7) 已是最新，跳过重复编译（强制重编请加 --rebuild-nccl）"
    else
        CURRENT_LOG="${LOG_DIR}/build_vcomm_nccl.log"
        log_info "正在编译 VComm-NCCL (JOBS=${JOBS}, NVCC_GENCODE='${NVCC_GENCODE}') -> ${CURRENT_LOG}"
        [[ "${REBUILD_NCCL}" -eq 1 ]] && make -C "${VCOMM_NCCL_DIR}" clean >/dev/null 2>&1 || true
        make -C "${VCOMM_NCCL_DIR}" -j "${JOBS}" src.build \
            VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool" \
            CUDA_HOME="${CUDA_HOME}" \
            CXX="${CXX}" \
            NVCC_GENCODE="${NVCC_GENCODE}" \
            > "${CURRENT_LOG}" 2>&1
        printf '%s\n' "${VCOMM_NCCL_FP}" > "${VCOMM_NCCL_STAMP}"
        CURRENT_LOG=""
    fi
    # 始终保证最新的 libvcomm_pool.so 与 libnccl.so.2.32.7 同目录（供 $ORIGIN rpath 解析）
    cp -f "${VCOMM_POOL_SO}" "${VCOMM_NCCL_DIR}/build/lib/libvcomm_pool.so"
    check_ldd_clean "${VCOMM_NCCL_LIB}" "${VCOMM_NCCL_DIR}/build/lib:${CUDA_HOME}/lib64"
    if ! ldd "${VCOMM_NCCL_LIB}" | grep -q "libvcomm_pool.so"; then
        log_err "VComm-NCCL (${VCOMM_NCCL_LIB}) 未链接 libvcomm_pool.so！"
        exit 1
    fi
    check_symbols_exported "${VCOMM_NCCL_LIB}" \
        ncclCommSuspend ncclCommResume ncclCommSuspendBatch ncclCommResumeBatch \
        ncclCommSuspendBatchWithWorld ncclCommResumeBatchWithWorld ncclCommMemStats
    STATUS_MAP[vcomm_nccl]="PASS"
    log_ok "VComm-NCCL 验收通过: $(ls -lh "${VCOMM_NCCL_LIB}" | awk '{print $5, $9}')"

    # 5B. 处理已发现的外部 NCCL 仓库或按需构造纯官方 Upstream NCCL v2.32.7
    if [[ "${NCCL_MODE}" == "vcomm-only" ]]; then
        STATUS_MAP[ext_nccl]="SKIP"
        log_info "NCCL_MODE=vcomm-only，跳过外部/Upstream NCCL 编译"
    elif [[ -n "${EXT_NCCL_DIR}" ]]; then
        # 若用户显式请求 patch-external，则对干净的 2.32.7 应用 Thin Adapter
        if [[ "${NCCL_MODE}" == "patch-external" ]]; then
            if [[ "${EXT_NCCL_FLAVOR}" == "CLEAN_UPSTREAM" ]]; then
                if [[ "${EXT_NCCL_VER}" == "2.32.7" ]]; then
                    log_info "正在将 VComm Thin Adapter 应用到外部 NCCL (${EXT_NCCL_DIR})..."
                    "${PYTHON_BIN}" "${REPO_ROOT}/vcomm_pool/adapters/apply_nccl_thin_adapter.py" \
                        "${EXT_NCCL_DIR}" "${REPO_ROOT}/vcomm_pool"
                    EXT_NCCL_FLAVOR="VCOMM_PATCHED"
                else
                    add_warn "外部 NCCL 版本为 ${EXT_NCCL_VER}（非 2.32.7），跳过 patch-external 以避免破坏仓库"
                fi
            else
                log_info "外部 NCCL (${EXT_NCCL_DIR}) 状态为 ${EXT_NCCL_FLAVOR}，无需重复打补丁"
            fi
        fi

        EXT_TARGET_SO="${EXT_NCCL_DIR}/build/lib/libnccl.so.${EXT_NCCL_VER}"
        EXT_STAMP="${EXT_NCCL_DIR}/build/.vcomm_build_stamp"
        EXT_FP="$(component_fingerprint "${EXT_NCCL_DIR}" "." "${EXT_NCCL_FLAVOR}|${NVCC_GENCODE}|${NVCC_VER}|${CXX_VER}")"

        if check_target_up_to_date "${REBUILD_NCCL}" "${EXT_TARGET_SO}" "${EXT_STAMP}" "${EXT_FP}" "${EXT_NCCL_DIR}/src"; then
            log_ok "外部 NCCL (${EXT_NCCL_FLAVOR} v${EXT_NCCL_VER}) 已是最新，跳过重复编译: ${EXT_TARGET_SO}"
        else
            CURRENT_LOG="${LOG_DIR}/build_ext_nccl.log"
            log_info "正在编译外部 NCCL (${EXT_NCCL_DIR}, v${EXT_NCCL_VER}, ${EXT_NCCL_FLAVOR}) -> ${CURRENT_LOG}"
            [[ "${REBUILD_NCCL}" -eq 1 ]] && make -C "${EXT_NCCL_DIR}" clean >/dev/null 2>&1 || true
            EXT_MAKE_ARGS=(
                -C "${EXT_NCCL_DIR}" -j "${JOBS}" src.build
                CUDA_HOME="${CUDA_HOME}"
                CXX="${CXX}"
                NVCC_GENCODE="${NVCC_GENCODE}"
            )
            if [[ "${EXT_NCCL_FLAVOR}" == "VCOMM_PATCHED" ]]; then
                EXT_MAKE_ARGS+=(VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool")
            fi
            # GCC 14 编译旧版 NCCL 2.27.x (AMem) 需要 -std=c++17
            if [[ "${CXX_MAJOR}" -ge 14 && "${EXT_NCCL_VER}" == 2.27.* ]]; then
                EXT_MAKE_ARGS+=(CXXSTD="-std=c++17")
            fi
            make "${EXT_MAKE_ARGS[@]}" > "${CURRENT_LOG}" 2>&1
            printf '%s\n' "${EXT_FP}" > "${EXT_STAMP}"
            CURRENT_LOG=""
        fi

        if [[ -f "${EXT_TARGET_SO}" ]]; then
            EXT_NCCL_BUILT_LIB="${EXT_TARGET_SO}"
        else
            EXT_NCCL_BUILT_LIB="$(ls "${EXT_NCCL_DIR}"/build/lib/libnccl.so.*.*.* 2>/dev/null | awk 'NR==1{print}' || true)"
        fi
        if [[ -z "${EXT_NCCL_BUILT_LIB}" || ! -f "${EXT_NCCL_BUILT_LIB}" ]]; then
            log_err "外部 NCCL 编译后未找到 libnccl.so.*（请检查 ${LOG_DIR}/build_ext_nccl.log）"
            exit 1
        fi
        if [[ "${EXT_NCCL_FLAVOR}" == "VCOMM_PATCHED" ]]; then
            cp -f "${VCOMM_POOL_SO}" "${EXT_NCCL_DIR}/build/lib/libvcomm_pool.so"
        elif [[ "${EXT_NCCL_FLAVOR}" == "CLEAN_UPSTREAM" ]]; then
            if ldd "${EXT_NCCL_BUILT_LIB}" 2>/dev/null | grep -qi vcomm; then
                log_err "纯官方 Upstream NCCL (${EXT_NCCL_BUILT_LIB}) 意外链接了 libvcomm_pool！"
                exit 1
            fi
            UPSTREAM_NCCL_DIR="${EXT_NCCL_DIR}"
            UPSTREAM_NCCL_LIB="${EXT_NCCL_BUILT_LIB}"
        fi
        check_ldd_clean "${EXT_NCCL_BUILT_LIB}" "${EXT_NCCL_DIR}/build/lib:${CUDA_HOME}/lib64"
        STATUS_MAP[ext_nccl]="PASS (${EXT_NCCL_FLAVOR} v${EXT_NCCL_VER})"
        log_ok "外部 NCCL 验收通过: ${EXT_NCCL_BUILT_LIB} (${EXT_NCCL_FLAVOR})"
    elif [[ "${BUILD_UPSTREAM_NCCL}" -eq 1 ]]; then
        # 从 vcomm_nccl 反向撤销补丁生成纯官方 Upstream NCCL v2.32.7（无需外网 clone）
        UPSTREAM_NCCL_DIR="${WORK_BASE}/upstream_nccl_v2.32.7"
        UPSTREAM_NCCL_LIB="${UPSTREAM_NCCL_DIR}/build/lib/libnccl.so.2.32.7"
        if [[ "${REBUILD_NCCL}" -eq 0 && -f "${UPSTREAM_NCCL_LIB}" ]] && ! ldd "${UPSTREAM_NCCL_LIB}" 2>/dev/null | grep -qi vcomm; then
            log_ok "纯官方 Upstream NCCL v2.32.7 已存在于 ${UPSTREAM_NCCL_LIB}"
        else
            CURRENT_LOG="${LOG_DIR}/build_upstream_nccl.log"
            log_info "未发现外部干净 NCCL，自动通过反向补丁构建纯官方 Upstream NCCL v2.32.7 -> ${UPSTREAM_NCCL_DIR}"
            rm -rf "${UPSTREAM_NCCL_DIR}"
            cp -a "${VCOMM_NCCL_DIR}" "${UPSTREAM_NCCL_DIR}"
            rm -rf "${UPSTREAM_NCCL_DIR}/.git" "${UPSTREAM_NCCL_DIR}/build"
            (
                cd "${UPSTREAM_NCCL_DIR}"
                git apply -R "${REPO_ROOT}/patches/vcomm_nccl_v2.32.7.patch"
                make -j "${JOBS}" src.build \
                    CUDA_HOME="${CUDA_HOME}" \
                    CXX="${CXX}" \
                    NVCC_GENCODE="${NVCC_GENCODE}"
            ) > "${CURRENT_LOG}" 2>&1
            CURRENT_LOG=""
            if ldd "${UPSTREAM_NCCL_LIB}" 2>/dev/null | grep -qi vcomm; then
                log_err "反向构建的 Upstream NCCL 仍链接 libvcomm_pool，请检查补丁！"
                exit 1
            fi
        fi
        STATUS_MAP[ext_nccl]="PASS (Derived Upstream v2.32.7)"
        log_ok "纯官方 Upstream NCCL v2.32.7 就绪: ${UPSTREAM_NCCL_LIB}"
    else
        STATUS_MAP[ext_nccl]="SKIP (无外部克隆)"
    fi
fi

# ==============================================================================
# [6/9] 编译 VComm Python Runtime Hooks & Benchmarks
# ==============================================================================
CURRENT_PHASE="6/9 Build Python Hooks & Benchmarks"
log_section "[6/9] 编译 VComm Python Hooks (libvcomm_pg_hook / libvcomm_symm_ep) 与 Benchmarks"

PG_HOOK_SO="${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so"
SYMM_EP_SO="${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so"
PYHOOK_STAMP="${REPO_ROOT}/python/vcomm/lib/.vcomm_build_stamp"
PYHOOK_FP="$(component_fingerprint "${REPO_ROOT}" "python/vcomm" "${NVCC_VER}|${CXX_VER}")"

if check_target_up_to_date "${REBUILD_VCOMM}" "${PG_HOOK_SO}" "${PYHOOK_STAMP}" "${PYHOOK_FP}" "${REPO_ROOT}/python/vcomm/csrc" && \
   [[ -f "${SYMM_EP_SO}" ]]; then
    log_ok "VComm Python Hooks 已是最新，跳过重复编译"
else
    CURRENT_LOG="${LOG_DIR}/build_python_hooks.log"
    log_info "正在编译 python/vcomm 共享库 -> ${CURRENT_LOG}"
    [[ "${REBUILD_VCOMM}" -eq 1 ]] && make -C "${REPO_ROOT}/python/vcomm" clean >/dev/null 2>&1 || true
    make -C "${REPO_ROOT}/python/vcomm" -j 2 all \
        CUDA_HOME="${CUDA_HOME}" \
        NCCL_HOME="${VCOMM_NCCL_DIR}/build" \
        CXX="${CXX}" \
        2>&1 | tee "${CURRENT_LOG}"
    printf '%s\n' "${PYHOOK_FP}" > "${PYHOOK_STAMP}"
    CURRENT_LOG=""
fi
cp -f "${VCOMM_POOL_SO}" "${REPO_ROOT}/python/vcomm/lib/libvcomm_pool.so"
check_ldd_clean "${PG_HOOK_SO}" "${CUDA_HOME}/lib64"
check_ldd_clean "${SYMM_EP_SO}" "${CUDA_HOME}/lib64"
STATUS_MAP[python_hooks]="PASS"
log_ok "Python Hooks 验收通过: libvcomm_pg_hook.so + libvcomm_symm_ep.so"

BENCH_BINS=(
    vcomm_invariant_rkey_bench
    vcomm_symm_ep_bench
    vcomm_nccl_e2e_bench
    vcomm_colocated_rl_e2e
    vcomm_hetero_ortho_bench
    vcomm_p2p_ipc_bench
)

if [[ "${SKIP_BENCHMARKS}" -eq 1 ]]; then
    STATUS_MAP[benchmarks]="SKIP"
    log_info "已指定 --skip-benchmarks，跳过 Benchmark 编译"
else
    BENCH_STAMP="${REPO_ROOT}/benchmarks/.vcomm_build_stamp"
    BENCH_FP="$(component_fingerprint "${REPO_ROOT}" "benchmarks" "${GPU_ARCH}|${NVCC_VER}|${CXX_VER}")"
    ALL_BENCH_PRESENT=1
    for b in "${BENCH_BINS[@]}"; do
        [[ -x "${REPO_ROOT}/benchmarks/${b}" ]] || { ALL_BENCH_PRESENT=0; break; }
    done

    if [[ "${ALL_BENCH_PRESENT}" -eq 1 ]] && \
       check_target_up_to_date "${REBUILD_VCOMM}" "${REPO_ROOT}/benchmarks/vcomm_nccl_e2e_bench" "${BENCH_STAMP}" "${BENCH_FP}" "${REPO_ROOT}/benchmarks"; then
        log_ok "全部 6 个 VComm Benchmarks 已是最新，跳过重复编译"
    else
        CURRENT_LOG="${LOG_DIR}/build_benchmarks.log"
        log_info "正在编译全部 6 个 VComm Benchmarks (GPU_ARCH=${GPU_ARCH}) -> ${CURRENT_LOG}"
        [[ "${REBUILD_VCOMM}" -eq 1 ]] && make -C "${REPO_ROOT}/benchmarks" clean >/dev/null 2>&1 || true
        make -C "${REPO_ROOT}/benchmarks" -j 4 all \
            CUDA_HOME="${CUDA_HOME}" \
            NCCL_HOME="${VCOMM_NCCL_DIR}/build" \
            CXX="${CXX}" \
            GPU_ARCH="${GPU_ARCH}" \
            2>&1 | tee "${CURRENT_LOG}"
        printf '%s\n' "${BENCH_FP}" > "${BENCH_STAMP}"
        CURRENT_LOG=""
    fi
    for b in "${BENCH_BINS[@]}"; do
        check_ldd_clean "${REPO_ROOT}/benchmarks/${b}" "${VCOMM_NCCL_DIR}/build/lib:${CUDA_HOME}/lib64"
    done
    STATUS_MAP[benchmarks]="PASS (6/6)"
    log_ok "全部 6 个 VComm Benchmarks 编译与动态依赖验收通过"
fi

# ==============================================================================
# [7/9] 配置 DeepEP（自动适配 V1-NVSHMEM / V2-NCCL-GIN+DeepJIT，严格保护 PyTorch）
# ==============================================================================
CURRENT_PHASE="7/9 NVSHMEM & DeepEP"
log_section "[7/9] 配置 DeepEP（自动适配 V1-NVSHMEM 与 V2-NCCL-GIN + DeepJIT，保护 PyTorch）"

NVSHMEM_LIB_DIR=""
HAS_IBGDA=0
DEEPEP_GEN="unknown"

ensure_nvshmem_symlinks() {
    local d="$1"
    if [[ ! -e "${d}/lib" && -d "${d}/lib64" && -w "${d}" ]]; then
        ln -sf lib64 "${d}/lib"
        log_ok "已补齐 NVSHMEM lib 软链: ${d}/lib -> lib64"
    fi
    local libd="${d}/lib"
    [[ -d "${libd}" ]] || libd="${d}/lib64"
    [[ -d "${libd}" ]] || return 0
    if [[ ! -e "${libd}/libnvshmem_host.so" ]]; then
        local real_host
        real_host="$(ls "${libd}"/libnvshmem_host.so.* 2>/dev/null | sort -V | awk 'END{print}' || true)"
        if [[ -n "${real_host}" ]]; then
            ln -sf "$(basename "${real_host}")" "${libd}/libnvshmem_host.so"
            log_ok "已补齐 DeepEP 链接软链: ${libd}/libnvshmem_host.so -> $(basename "${real_host}")"
        fi
    fi
}

build_nvshmem_from_source() {
    local install_dir="${WORK_BASE}/nvshmem_install"
    local ver="3.2.5-1"
    local tarball="${WORK_BASE}/src/nvshmem_src_${ver}.txz"
    local src_unpack="${WORK_BASE}/src/nvshmem_src"
    CURRENT_LOG="${LOG_DIR}/build_nvshmem.log"
    log_info "开始源码编译 NVSHMEM ${ver}（开启 IBGDA，arch=${COMPUTE_CAP_INT} -> ${install_dir}）-> ${CURRENT_LOG}"

    if [[ ! -f "${tarball}" ]]; then
        local url="https://developer.download.nvidia.com/compute/redist/nvshmem/3.2.5/source/nvshmem_src_${ver}.txz"
        curl -fL --retry 3 -o "${tarball}" "${url}" || wget -O "${tarball}" "${url}"
    fi
    if [[ ! -d "${src_unpack}/src" ]]; then
        mkdir -p "${src_unpack}"
        tar -xf "${tarball}" -C "${src_unpack}" --strip-components=1
    fi

    # 若 DeepEP 仓库包含 third-party/nvshmem.patch，幂等应用
    if [[ -n "${DEEPEP_DIR}" && -f "${DEEPEP_DIR}/third-party/nvshmem.patch" ]]; then
        (
            cd "${src_unpack}"
            if git apply --check "${DEEPEP_DIR}/third-party/nvshmem.patch" 2>/dev/null; then
                git apply "${DEEPEP_DIR}/third-party/nvshmem.patch"
            else
                patch -p1 -N -r - < "${DEEPEP_DIR}/third-party/nvshmem.patch" || true
            fi
        )
    fi

    (
        cd "${src_unpack}"
        NVSHMEM_SHMEM_SUPPORT=0 \
        NVSHMEM_UCX_SUPPORT=0 \
        NVSHMEM_USE_NCCL=0 \
        NVSHMEM_MPI_SUPPORT=0 \
        NVSHMEM_IBGDA_SUPPORT=1 \
        NVSHMEM_PMIX_SUPPORT=0 \
        NVSHMEM_TIMEOUT_DEVICE_POLLING=0 \
        NVSHMEM_USE_GDRCOPY=0 \
        cmake -S . -B build \
            -DCMAKE_INSTALL_PREFIX="${install_dir}" \
            -DCMAKE_CUDA_ARCHITECTURES="${COMPUTE_CAP_INT:-90}" \
            -DCUDA_HOME="${CUDA_HOME}"
        cmake --build build -j "${JOBS}"
        cmake --install build
    ) > "${CURRENT_LOG}" 2>&1
    CURRENT_LOG=""
    NVSHMEM_DIR="${install_dir}"
}

if [[ "${SKIP_DEEPEP}" -eq 1 ]]; then
    STATUS_MAP[nvshmem]="SKIP"
    STATUS_MAP[deepep]="SKIP"
    log_info "已指定 --skip-deepep，跳过 NVSHMEM 与 DeepEP 配置"
else
    # 7A. 先确认 DeepEP 源码目录、自动初始化 submodules（如 third-party/deep_jit），并识别 V1 vs V2
    if [[ -z "${DEEPEP_DIR}" ]]; then
        if [[ "${ALLOW_CLONE_MISSING}" -eq 0 ]]; then
            log_err "未找到已 clone 的 DeepEP 目录且已开启 --no-clone，请用 --deepep-dir 指定路径！"
            exit 1
        fi
        DEEPEP_DIR="${WORK_BASE}/src/DeepEP"
        if [[ ! -d "${DEEPEP_DIR}/.git" ]]; then
            log_info "本地未找到 DeepEP，正在克隆 ${GITHUB_PREFIX}/deepseek-ai/DeepEP.git -> ${DEEPEP_DIR}"
            git -c "url.${GITHUB_PREFIX}/.insteadOf=https://github.com/" \
                -c "url.${GITHUB_PREFIX}/.insteadOf=git@github.com:" \
                clone --depth 1 --recursive "${GITHUB_PREFIX}/deepseek-ai/DeepEP.git" "${DEEPEP_DIR}"
        fi
    fi

    # 自动初始化 DeepEP 的 git submodules（DeepEP V2 的 third-party/deep_jit 等，统一走镜像前缀）
    if [[ -f "${DEEPEP_DIR}/.gitmodules" ]]; then
        NEED_SUBMOD=0
        if git -C "${DEEPEP_DIR}" submodule status --recursive 2>/dev/null | grep -qE '^[[:space:]]*-'; then
            NEED_SUBMOD=1
        fi
        if grep -q "deep_jit" "${DEEPEP_DIR}/.gitmodules" && [[ ! -f "${DEEPEP_DIR}/third-party/deep_jit/include/deep_jit/backend/cuda/driver.hpp" ]]; then
            NEED_SUBMOD=1
        fi
        if [[ "${NEED_SUBMOD}" -eq 1 ]]; then
            log_info "检测到 DeepEP 缺少 git submodule（如 third-party/deep_jit），通过镜像 ${GITHUB_PREFIX} 自动拉取..."
            git -C "${DEEPEP_DIR}" \
                -c "url.${GITHUB_PREFIX}/.insteadOf=https://github.com/" \
                -c "url.${GITHUB_PREFIX}/.insteadOf=git@github.com:" \
                submodule sync --recursive || true
            git -C "${DEEPEP_DIR}" \
                -c "url.${GITHUB_PREFIX}/.insteadOf=https://github.com/" \
                -c "url.${GITHUB_PREFIX}/.insteadOf=git@github.com:" \
                submodule update --init --recursive
            log_ok "DeepEP git submodules 初始化完成"
        else
            log_ok "DeepEP git submodules 已就绪"
        fi
    fi

    # 自动识别 DeepEP 架构代际：V2 (NCCL GIN: nccl_device.h / EP_NCCL_ROOT_DIR) vs V1 (NVSHMEM)
    if grep -rqE 'nccl_device\.h|EP_NCCL_ROOT_DIR|deep_jit' "${DEEPEP_DIR}/csrc" "${DEEPEP_DIR}/setup.py" "${DEEPEP_DIR}/deep_ep" 2>/dev/null; then
        DEEPEP_GEN="v2_nccl_gin"
        log_ok "识别到 DeepEP V2 (NCCL GIN + DeepJIT 架构)"
    else
        DEEPEP_GEN="v1_nvshmem"
        log_ok "识别到 DeepEP V1 (NVSHMEM 架构)"
    fi

    # 7B. 配置底层通信依赖：V2 配 EP_NCCL_ROOT_DIR（默认接入已编好的 VComm-NCCL v2.32.7）；V1/可选复用 NVSHMEM
    if [[ "${DEEPEP_GEN}" == "v2_nccl_gin" ]]; then
        if [[ -z "${DEEPEP_NCCL_ROOT}" ]]; then
            if [[ -f "${VCOMM_NCCL_DIR}/build/include/nccl_device.h" && -f "${VCOMM_NCCL_DIR}/build/lib/libnccl.so" ]]; then
                DEEPEP_NCCL_ROOT="${VCOMM_NCCL_DIR}/build"
            elif [[ -n "${UPSTREAM_NCCL_DIR}" && -f "${UPSTREAM_NCCL_DIR}/build/include/nccl_device.h" ]]; then
                DEEPEP_NCCL_ROOT="${UPSTREAM_NCCL_DIR}/build"
            else
                log_err "DeepEP V2 需要包含 include/nccl_device.h 与 lib/libnccl.so 的 NCCL (>=2.30.4) 目录；请先编译 VComm-NCCL 或用 --deepep-nccl-dir 指定！"
                exit 1
            fi
        fi
        if [[ ! -f "${DEEPEP_NCCL_ROOT}/include/nccl_device.h" || ! -f "${DEEPEP_NCCL_ROOT}/include/nccl_device/core.h" ]]; then
            log_err "指定的 EP_NCCL_ROOT_DIR (${DEEPEP_NCCL_ROOT}) 缺少 include/nccl_device.h 或 include/nccl_device/core.h！"
            exit 1
        fi
        log_ok "DeepEP V2 已绑定 NCCL GIN 根目录: EP_NCCL_ROOT_DIR=${DEEPEP_NCCL_ROOT}"
    fi

    # NVSHMEM 检测（V1 必需；V2 若本机已有则一并复用记录，若缺失且为 V2 则无需强行安装）
    if [[ "${BUILD_NVSHMEM_SRC}" -eq 1 ]]; then
        build_nvshmem_from_source
    elif found_nv="$(detect_existing_nvshmem)"; then
        NVSHMEM_DIR="${found_nv}"
        log_ok "复用已存在的 NVSHMEM: ${NVSHMEM_DIR}"
    elif [[ "${DEEPEP_GEN}" == "v1_nvshmem" ]]; then
        local_nv_pkg="nvidia-nvshmem-cu12>=3.2.5"
        if [[ "${CUDA_MAJOR}" -ge 13 ]]; then local_nv_pkg="nvidia-nvshmem-cu13"; fi
        log_info "未检测到本地 NVSHMEM，通过 pip 安装 ${local_nv_pkg}（严格 --no-deps，绝不动 torch）..."
        PIP_EXTRA=()
        if [[ -n "${PIP_INDEX_URL}" ]]; then PIP_EXTRA+=(-i "${PIP_INDEX_URL}"); fi
        "${PYTHON_BIN}" -m pip install --no-deps ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} "${local_nv_pkg}" || true
        if found_nv="$(detect_existing_nvshmem)"; then
            NVSHMEM_DIR="${found_nv}"
            log_ok "已通过 ${local_nv_pkg} 配置好 NVSHMEM: ${NVSHMEM_DIR}"
        else
            log_warn "pip wheel 缺少头文件或 libnvshmem_device.a，自动切换源码编译 NVSHMEM 3.2.5（带 IBGDA）..."
            build_nvshmem_from_source
        fi
    fi

    if [[ -n "${NVSHMEM_DIR}" ]]; then
        ensure_nvshmem_symlinks "${NVSHMEM_DIR}"
        NVSHMEM_LIB_DIR="${NVSHMEM_DIR}/lib"
        [[ -d "${NVSHMEM_LIB_DIR}" ]] || NVSHMEM_LIB_DIR="${NVSHMEM_DIR}/lib64"
        if ls "${NVSHMEM_LIB_DIR}"/*ibgda* >/dev/null 2>&1 || grep -qa "ibgda" "${NVSHMEM_LIB_DIR}"/libnvshmem_host.so* 2>/dev/null; then
            HAS_IBGDA=1
        fi
        STATUS_MAP[nvshmem]="PASS (IBGDA=${HAS_IBGDA})"
        log_ok "NVSHMEM 就绪: ${NVSHMEM_DIR} (lib=${NVSHMEM_LIB_DIR}, IBGDA=${HAS_IBGDA})"
    else
        STATUS_MAP[nvshmem]="SKIP (DeepEP V2 走 NCCL GIN)"
        log_info "DeepEP V2 使用 NCCL GIN 后端，无需强制安装 NVSHMEM"
    fi

    # 7C. 确认 --no-build-isolation 所需的轻量构建依赖存在（绝不触碰 torch）
    for mod in setuptools wheel packaging; do
        if ! "${PYTHON_BIN}" -c "import ${mod}" >/dev/null 2>&1; then
            log_info "补装轻量构建工具 ${mod}（--no-deps）..."
            PIP_EXTRA=()
            if [[ -n "${PIP_INDEX_URL}" ]]; then PIP_EXTRA+=(-i "${PIP_INDEX_URL}"); fi
            "${PYTHON_BIN}" -m pip install --no-deps ${PIP_EXTRA[@]+"${PIP_EXTRA[@]}"} "${mod}"
        fi
    done

    # 组装 DeepEP 编译与运行时库路径
    DEEPEP_LD_EXTRA="${CUDA_HOME}/lib64"
    if [[ -n "${NVSHMEM_LIB_DIR}" ]]; then
        DEEPEP_LD_EXTRA="${NVSHMEM_LIB_DIR}:${DEEPEP_LD_EXTRA}"
    fi
    if [[ -n "${DEEPEP_NCCL_ROOT}" && -d "${DEEPEP_NCCL_ROOT}/lib" ]]; then
        DEEPEP_LD_EXTRA="${DEEPEP_NCCL_ROOT}/lib:${REPO_ROOT}/vcomm_pool/build:${DEEPEP_LD_EXTRA}"
    fi

    DEEPEP_IMPORT_CHECK_PY='
import torch, deep_ep
exported = [n for n in ("EPBuffer", "BucketBuffer", "Buffer") if hasattr(deep_ep, n)]
assert exported, f"deep_ep loaded from {deep_ep.__file__} without EPBuffer/BucketBuffer/Buffer"
'

    DEEPEP_STAMP="${DEEPEP_DIR}/.vcomm_build_stamp"
    DEEPEP_FP="$(component_fingerprint "${DEEPEP_DIR}" "." "${DEEPEP_GEN}|${DEEPEP_NCCL_ROOT}|${NVSHMEM_DIR}|${TORCH_CUDA_ARCH_LIST}|${ORIG_TORCH_VER}|${NVCC_VER}")"

    DEEPEP_PRELOAD=""
    if [[ "${DEEPEP_GEN}" == "v2_nccl_gin" && -f "${DEEPEP_NCCL_ROOT}/lib/libnccl.so.2" ]]; then
        DEEPEP_PRELOAD="${DEEPEP_NCCL_ROOT}/lib/libnccl.so.2"
    fi

    DEEPEP_READY=0
    if [[ "${USE_EXISTING_DEEPEP}" -eq 1 && "${REBUILD_DEEPEP}" -eq 0 ]]; then
        EXISTING_ANY_DEEPEP="$(LD_PRELOAD="${DEEPEP_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}" LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${LD_LIBRARY_PATH:-}" "${PYTHON_BIN}" -c "import torch, deep_ep; print(deep_ep.__file__)" 2>/dev/null || true)"
        if [[ -n "${EXISTING_ANY_DEEPEP}" ]]; then
            DEEPEP_READY=1
            DEEPEP_GEN="prebuilt"
            log_ok "已指定 --use-existing-deepep，直接复用镜像自带 DeepEP: ${EXISTING_ANY_DEEPEP}"
        else
            log_warn "已指定 --use-existing-deepep 但当前 Python 无法导入 deep_ep，继续从 ${DEEPEP_DIR} 编译..."
        fi
    fi

    if [[ "${DEEPEP_READY}" -eq 0 && "${REBUILD_DEEPEP}" -eq 0 && -f "${DEEPEP_STAMP}" && "$(cat "${DEEPEP_STAMP}" 2>/dev/null || true)" == "${DEEPEP_FP}" ]]; then
        if LD_PRELOAD="${DEEPEP_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}" LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${LD_LIBRARY_PATH:-}" "${PYTHON_BIN}" -c "${DEEPEP_IMPORT_CHECK_PY}" >/dev/null 2>&1; then
            DEEPEP_READY=1
        fi
    elif [[ "${DEEPEP_READY}" -eq 0 && "${REBUILD_DEEPEP}" -eq 0 ]]; then
        EXISTING_DEEPEP_FILE="$(LD_PRELOAD="${DEEPEP_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}" LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${LD_LIBRARY_PATH:-}" "${PYTHON_BIN}" -c "import deep_ep, pathlib; print(pathlib.Path(deep_ep.__file__).resolve())" 2>/dev/null || true)"
        if [[ -n "${EXISTING_DEEPEP_FILE}" && "${EXISTING_DEEPEP_FILE}" == "$(canonical_path "${DEEPEP_DIR}")"* ]]; then
            if LD_PRELOAD="${DEEPEP_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}" LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${LD_LIBRARY_PATH:-}" "${PYTHON_BIN}" -c "${DEEPEP_IMPORT_CHECK_PY}" >/dev/null 2>&1; then
                DEEPEP_READY=1
                printf '%s\n' "${DEEPEP_FP}" > "${DEEPEP_STAMP}"
            fi
        elif [[ -n "${EXISTING_DEEPEP_FILE}" ]]; then
            log_warn "检测到镜像已自带 DeepEP (${EXISTING_DEEPEP_FILE})；当前将改为以 editable 模式安装 ${DEEPEP_DIR}（若想保留镜像原装 DeepEP，可加 --use-existing-deepep）"
        fi
    fi

    if [[ "${DEEPEP_READY}" -eq 1 ]]; then
        log_ok "DeepEP (${DEEPEP_DIR}, ${DEEPEP_GEN}) 已编译安装且可用，跳过重复编译（强制重编请加 --rebuild-deepep）"
    else
        CURRENT_LOG="${LOG_DIR}/build_deepep.log"
        log_info "正在编译安装 DeepEP (${DEEPEP_DIR}, gen=${DEEPEP_GEN}, arch=${TORCH_CUDA_ARCH_LIST}, EP_NCCL_ROOT_DIR=${DEEPEP_NCCL_ROOT:-N/A}, NVSHMEM=${NVSHMEM_DIR:-N/A}) -> ${CURRENT_LOG}"
        (
            cd "${DEEPEP_DIR}"
            if [[ "${REBUILD_DEEPEP}" -eq 1 ]]; then
                rm -rf build dist ./*.egg-info deep_ep_cpp*.so deep_ep/deep_ep_cpp*.so deep_ep/_C*.so 2>/dev/null || true
            fi
            export MAX_JOBS="${DEEPEP_MAX_JOBS}"
            export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
            export CUDA_HOME="${CUDA_HOME}"
            if [[ -n "${NVSHMEM_DIR}" ]]; then
                export NVSHMEM_DIR="${NVSHMEM_DIR}"
            fi
            if [[ -n "${DEEPEP_NCCL_ROOT}" ]]; then
                export EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}"
                export NCCL_HOME="${DEEPEP_NCCL_ROOT}"
                export NCCL_DIR="${DEEPEP_NCCL_ROOT}"
            fi
            export LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${LD_LIBRARY_PATH:-}"
            # 非 Hopper/Blackwell (< sm_90) 自动关闭 SM90 TMA 特性；H20 (sm_90) 保持开启
            if [[ "${COMPUTE_CAP_INT:-90}" -lt 90 ]]; then
                export DISABLE_SM90_FEATURES=1
            fi
            "${PYTHON_BIN}" -m pip install --no-build-isolation --no-deps -v -e .
        ) > "${CURRENT_LOG}" 2>&1
        printf '%s\n' "${DEEPEP_FP}" > "${DEEPEP_STAMP}"
        CURRENT_LOG=""
    fi

    # 校验 PyTorch 丝毫未被篡改
    CUR_TORCH_VER="$("${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__)")"
    if [[ -n "${ORIG_TORCH_VER}" && "${CUR_TORCH_VER}" != "${ORIG_TORCH_VER}" ]]; then
        log_err "检测到 PyTorch 被意外改动 (${ORIG_TORCH_VER} -> ${CUR_TORCH_VER})！"
        exit 1
    fi

    # 验证 deep_ep 可导入（兼容 V1 Buffer 与 V2 EPBuffer/BucketBuffer）且 C++ 扩展动态依赖干净
    TORCH_EXTRA_LIBS="$("${PYTHON_BIN}" -c "
import pathlib, torch
libs = [str(pathlib.Path(torch.__file__).parent / 'lib')]
sp = pathlib.Path(torch.__file__).parent.parent
nv = sp / 'nvidia'
if nv.is_dir():
    for d in sorted(nv.glob('*/lib')):
        if d.is_dir():
            libs.append(str(d))
print(':'.join(libs))
" 2>/dev/null || true)"
    DEEPEP_SO_PATH="$(LD_PRELOAD="${DEEPEP_PRELOAD}${LD_PRELOAD:+:${LD_PRELOAD}}" EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}" LD_LIBRARY_PATH="${DEEPEP_LD_EXTRA}:${TORCH_EXTRA_LIBS}:${LD_LIBRARY_PATH:-}" "${PYTHON_BIN}" -c "
import torch, deep_ep
exported = [n for n in ('EPBuffer', 'BucketBuffer', 'Buffer') if hasattr(deep_ep, n)]
assert exported, f'No DeepEP buffer class found in {deep_ep.__file__}'
ext_path = deep_ep.__file__
for mod_name in ('deep_ep._C', 'deep_ep_cpp'):
    try:
        m = __import__(mod_name, fromlist=['*'])
        if getattr(m, '__file__', None):
            ext_path = m.__file__
            break
    except Exception:
        pass
print(ext_path)
")"
    if [[ "${DEEPEP_SO_PATH}" == *.so ]]; then
        check_ldd_clean "${DEEPEP_SO_PATH}" "${DEEPEP_LD_EXTRA}:${TORCH_EXTRA_LIBS}"
    fi
    STATUS_MAP[deepep]="PASS (${DEEPEP_GEN})"
    log_ok "DeepEP 验收通过 (${DEEPEP_GEN}): ${DEEPEP_SO_PATH}（PyTorch=${CUR_TORCH_VER} 完整未改动）"
fi

# ==============================================================================
# [8/9] 打包运行时 Bundle & 生成可一键 source 的环境配置脚本
# ==============================================================================
CURRENT_PHASE="8/9 Stage Bundle & Generate Env"
log_section "[8/9] 打包运行时 Bundle 与生成一键环境脚本"

mkdir -p "${BUNDLE_DIR}"/{vcomm_nccl,upstream_nccl,python_hooks,benchmarks} "${ENV_DIR}"

if [[ -f "${VCOMM_NCCL_LIB}" ]]; then
    cp -a "${VCOMM_NCCL_DIR}"/build/lib/libnccl.so* "${BUNDLE_DIR}/vcomm_nccl/"
    cp -f "${VCOMM_POOL_SO}" "${BUNDLE_DIR}/vcomm_nccl/libvcomm_pool.so"
fi
if [[ -n "${UPSTREAM_NCCL_LIB}" && -f "${UPSTREAM_NCCL_LIB}" ]]; then
    cp -a "$(dirname "${UPSTREAM_NCCL_LIB}")"/libnccl.so* "${BUNDLE_DIR}/upstream_nccl/"
fi
cp -f "${PG_HOOK_SO}" "${SYMM_EP_SO}" "${BUNDLE_DIR}/python_hooks/"
cp -f "${VCOMM_POOL_SO}" "${BUNDLE_DIR}/python_hooks/libvcomm_pool.so"
if [[ "${SKIP_BENCHMARKS}" -eq 0 ]]; then
    for b in "${BENCH_BINS[@]}"; do
        if [[ -x "${REPO_ROOT}/benchmarks/${b}" ]]; then
            cp -f "${REPO_ROOT}/benchmarks/${b}" "${BUNDLE_DIR}/benchmarks/"
        fi
    done
fi
log_ok "运行时 Bundle 已同步至: ${BUNDLE_DIR}"

# 组装公共 LD_LIBRARY_PATH
COMMON_LD_PARTS=("${REPO_ROOT}/vcomm_pool/build" "${VCOMM_NCCL_DIR}/build/lib" "${REPO_ROOT}/python/vcomm/lib")
if [[ -n "${NVSHMEM_LIB_DIR}" ]]; then
    COMMON_LD_PARTS=("${NVSHMEM_LIB_DIR}" "${COMMON_LD_PARTS[@]}")
fi
COMMON_LD_PARTS+=("${CUDA_HOME}/lib64")
VCOMM_LD_PATH="$(IFS=':'; echo "${COMMON_LD_PARTS[*]}")"

ENV_VCOMM_FULL="${ENV_DIR}/env_vcomm_full.sh"
ENV_UPSTREAM="${ENV_DIR}/env_upstream_nccl.sh"
CLUSTER_PROFILE="${ENV_DIR}/cluster_profile.env"

cat > "${ENV_VCOMM_FULL}" <<EOF
# Auto-generated by scripts/setup_all.sh on $(date '+%Y-%m-%d %H:%M:%S')
# 用法：source ${ENV_VCOMM_FULL}
# 然后用 vcomm_run <命令> 以 LD_PRELOAD 透明拦截模式运行 PyTorch/veRL/slime/DeepEP

export VCOMM_HOME="${REPO_ROOT}"
export VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool"
export VCOMM_POOL_LIB="${VCOMM_POOL_SO}"
export VCOMM_NCCL_DIR="${VCOMM_NCCL_DIR}"
export VCOMM_NCCL_LIB="${VCOMM_NCCL_LIB}"
export VCOMM_PG_HOOK_LIB="${PG_HOOK_SO}"
export VCOMM_SYMM_EP_LIB="${SYMM_EP_SO}"
export UPSTREAM_NCCL_DIR="${UPSTREAM_NCCL_DIR}"
export UPSTREAM_NCCL_LIB="${UPSTREAM_NCCL_LIB}"
export EXT_NCCL_DIR="${EXT_NCCL_DIR}"
export DEEPEP_DIR="${DEEPEP_DIR}"
export DEEPEP_GEN="${DEEPEP_GEN}"
$( if [[ -n "${DEEPEP_NCCL_ROOT}" ]]; then echo "export EP_NCCL_ROOT_DIR=\"${DEEPEP_NCCL_ROOT}\""; fi )
export NVSHMEM_DIR="${NVSHMEM_DIR}"
export NVSHMEM_LIB_DIR="${NVSHMEM_LIB_DIR}"
export BUNDLE_DIR="${BUNDLE_DIR}"

export CUDA_HOME="${CUDA_HOME}"
export GPU_ARCH="${GPU_ARCH}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
export PYTHON_BIN="${PYTHON_BIN}"

# 集群与 RDMA 拓扑
export LOCAL_IP="${LOCAL_IP}"
export MASTER_IP="${MASTER_IP}"
export MASTER_ADDR="${MASTER_IP}"
export NODE_RANK="${NODE_RANK}"
export GPUS_PER_NODE="${GPUS_PER_NODE}"
export LINK_TYPE="${LINK_TYPE}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
$( if [[ -n "${NCCL_IB_HCA_VAL}" ]]; then echo "export NCCL_IB_HCA=\"${NCCL_IB_HCA_VAL}\""; fi )
$( if [[ -n "${VCOMM_IB_HCAS}" ]]; then echo "export VCOMM_IB_HCAS=\"${VCOMM_IB_HCAS}\""; fi )
export NCCL_IB_GID_INDEX="${GID_INDEX}"
export NCCL_IB_TC="${IB_TC}"
export NCCL_IB_QPS_PER_CONNECTION="${IB_QPS}"
$( if [[ "${NEED_DISABLE_NET_PLUGIN}" -eq 1 ]]; then echo "export NCCL_NET_PLUGIN=none"; fi )

# VComm & NCCL 核心开关（默认全开 Opt1~Opt4，0B 休眠残余）
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_IB_DISABLE=0
export VCOMM_POOL_ENABLE_OFFLOAD=1
export VCOMM_POOL_OPT_CTRL_COMPACT=1
export VCOMM_POOL_STATEFUL_RESIDENT_MB=0
export VCOMM_POOL_OPT_SUPERSLAB=1
export VCOMM_POOL_OPT_UMBRELLA=1
export VCOMM_POOL_OPT_BATCH=1
export NVSHMEM_IB_ENABLE_IBGDA="${HAS_IBGDA}"

# 动态库与 Python 路径（不全局污染 LD_PRELOAD，避免影响普通 shell 命令）
export LD_LIBRARY_PATH="${VCOMM_LD_PATH}\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}"
export PYTHONPATH="${REPO_ROOT}/python\${PYTHONPATH:+:\${PYTHONPATH}}"
export VCOMM_LD_PRELOAD="${PG_HOOK_SO}:${VCOMM_NCCL_LIB}"

ulimit -l unlimited 2>/dev/null || true

# 安全启动包装函数：仅对目标训练/推理进程注入 LD_PRELOAD
vcomm_run() {
    LD_PRELOAD="\${VCOMM_LD_PRELOAD}\${LD_PRELOAD:+:\${LD_PRELOAD}}" "\$@"
}

vcomm_status() {
    echo "VCOMM_HOME       = \${VCOMM_HOME}"
    echo "VCOMM_POOL_LIB   = \${VCOMM_POOL_LIB}"
    echo "VCOMM_NCCL_LIB   = \${VCOMM_NCCL_LIB}"
    echo "VCOMM_LD_PRELOAD = \${VCOMM_LD_PRELOAD}"
    echo "DEEPEP_DIR       = \${DEEPEP_DIR} (\${DEEPEP_GEN:-unknown})"
    echo "EP_NCCL_ROOT_DIR = \${EP_NCCL_ROOT_DIR:-<unset>}"
    echo "NVSHMEM_DIR      = \${NVSHMEM_DIR} (IBGDA=\${NVSHMEM_IB_ENABLE_IBGDA})"
    echo "RDMA             = \${LINK_TYPE} | HCA=\${NCCL_IB_HCA:-auto} | GID=\${NCCL_IB_GID_INDEX} | IF=\${NCCL_SOCKET_IFNAME}"
}
EOF

cat > "${ENV_UPSTREAM}" <<EOF
# Pure Upstream NVIDIA NCCL Baseline Environment (ZERO VComm libraries)
# 用法：source ${ENV_UPSTREAM} && upstream_nccl_run <命令>

export UPSTREAM_NCCL_DIR="${UPSTREAM_NCCL_DIR}"
export UPSTREAM_NCCL_LIB="${UPSTREAM_NCCL_LIB}"
export CUDA_HOME="${CUDA_HOME}"
export PYTHON_BIN="${PYTHON_BIN}"
export LOCAL_IP="${LOCAL_IP}"
export MASTER_IP="${MASTER_IP}"
export MASTER_ADDR="${MASTER_IP}"
export NODE_RANK="${NODE_RANK}"
export GPUS_PER_NODE="${GPUS_PER_NODE}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
$( if [[ -n "${NCCL_IB_HCA_VAL}" ]]; then echo "export NCCL_IB_HCA=\"${NCCL_IB_HCA_VAL}\""; fi )
export NCCL_IB_GID_INDEX="${GID_INDEX}"
export NCCL_IB_TC="${IB_TC}"
export NCCL_IB_QPS_PER_CONNECTION="${IB_QPS}"
$( if [[ "${NEED_DISABLE_NET_PLUGIN}" -eq 1 ]]; then echo "export NCCL_NET_PLUGIN=none"; fi )
export NCCL_CUMEM_ENABLE=1
export NCCL_NET_GDR_LEVEL=SYS
export NCCL_IB_DISABLE=0
$( if [[ -n "${UPSTREAM_NCCL_LIB}" ]]; then echo "export LD_LIBRARY_PATH=\"$(dirname "${UPSTREAM_NCCL_LIB}"):${CUDA_HOME}/lib64\${LD_LIBRARY_PATH:+:\${LD_LIBRARY_PATH}}\""; fi )

ulimit -l unlimited 2>/dev/null || true

upstream_nccl_run() {
    if [[ -z "\${UPSTREAM_NCCL_LIB}" || ! -f "\${UPSTREAM_NCCL_LIB}" ]]; then
        echo "[FAIL] 未构建纯官方 Upstream NCCL（可运行 bash scripts/setup_all.sh --build-upstream-nccl）" >&2
        return 1
    fi
    LD_PRELOAD="\${UPSTREAM_NCCL_LIB}\${LD_PRELOAD:+:\${LD_PRELOAD}}" "\$@"
}
EOF

cat > "${CLUSTER_PROFILE}" <<EOF
# Machine-readable cluster & stack profile generated on $(date '+%Y-%m-%d %H:%M:%S')
export HOSTNAME="$(hostname)"
export HOSTS="${HOSTS_CSV}"
export MASTER_ADDR="${MASTER_IP}"
export LOCAL_IP="${LOCAL_IP}"
export NODE_RANK="${NODE_RANK}"
export GPUS_PER_NODE="${GPUS_PER_NODE}"
export GPU_NAME="${GPU_NAME}"
export GPU_ARCH="${GPU_ARCH}"
export HBM_GB="${HBM_GB}"
export DRIVER_VERSION="${DRV_VER}"
export DRIVER_MAX_CUDA="${DRIVER_CUDA_STR}"
export CUDA_HOME="${CUDA_HOME}"
export NVCC_VERSION="${NVCC_VER}"
export CXX="${CXX}"
export LINK_TYPE="${LINK_TYPE}"
export NCCL_SOCKET_IFNAME="${SOCKET_IFNAME}"
export NCCL_IB_HCA="${NCCL_IB_HCA_VAL}"
export VCOMM_IB_HCAS="${VCOMM_IB_HCAS}"
export NCCL_IB_GID_INDEX="${GID_INDEX}"
export NCCL_IB_TC="${IB_TC}"
export NCCL_IB_QPS_PER_CONNECTION="${IB_QPS}"
export NCCL_NET_PLUGIN_DISABLED="${NEED_DISABLE_NET_PLUGIN}"
export IPC_HANDLE_MODE="${IPC_HANDLE_MODE}"
export ENABLE_STREAM_MEMOPS="${STREAM_MEMOPS}"
export PYTHON_BIN="${PYTHON_BIN}"
export TORCH_VERSION="${ORIG_TORCH_VER}"
export VCOMM_HOME="${REPO_ROOT}"
export VCOMM_COMMIT="${VCOMM_COMMIT}"
export VCOMM_NCCL_LIB="${VCOMM_NCCL_LIB}"
export UPSTREAM_NCCL_LIB="${UPSTREAM_NCCL_LIB}"
export EXT_NCCL_DIR="${EXT_NCCL_DIR}"
export EXT_NCCL_FLAVOR="${EXT_NCCL_FLAVOR}"
export DEEPEP_DIR="${DEEPEP_DIR}"
export DEEPEP_GEN="${DEEPEP_GEN}"
export EP_NCCL_ROOT_DIR="${DEEPEP_NCCL_ROOT}"
export NVSHMEM_DIR="${NVSHMEM_DIR}"
export HAS_IBGDA="${HAS_IBGDA}"
export AMEM_DIR="${AMEM_DIR}"
export BUNDLE_DIR="${BUNDLE_DIR}"
EOF

log_ok "环境脚本已生成:"
log_info "  1) VComm 全栈环境 : ${ENV_VCOMM_FULL}"
log_info "  2) 纯官方 NCCL    : ${ENV_UPSTREAM}"
log_info "  3) 集群画像文件   : ${CLUSTER_PROFILE}"

# ==============================================================================
# [9/9] 全链路实机验收（CUDA VMM + RDMA + PyTorch + DeepEP + VComm + LD_PRELOAD）
# ==============================================================================
CURRENT_PHASE="9/9 End-to-End Verification"
log_section "[9/9] 全链路实机验收（CUDA VMM / RDMA / PyTorch / DeepEP / VComm / LD_PRELOAD）"

if [[ "${SKIP_VERIFY}" -eq 1 ]]; then
    STATUS_MAP[verify]="SKIP"
    log_info "已指定 --skip-verify，跳过末尾实机验收"
else
    CURRENT_LOG="${LOG_DIR}/verify_e2e.log"
    # shellcheck disable=SC1090
    source "${ENV_VCOMM_FULL}"

    # 9A. Python 全栈 + CUDA Driver VMM/GDRDMA 属性 + VComm 模块校验
    # 注：DeepEP V2 在 import 时校验加载的 libnccl.so 与 EP_NCCL_ROOT_DIR 一致，故优先走 9B 的 vcomm_run (LD_PRELOAD) 联合验收
    VERIFY_SKIP_DEEPEP="${SKIP_DEEPEP}" "${PYTHON_BIN}" - <<'PY' 2>&1 | tee "${CURRENT_LOG}"
import ctypes
import os
import re
from pathlib import Path

# 1. PyTorch & real GPU GEMM
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False!"
x = torch.randn((256, 256), device="cuda:0", dtype=torch.bfloat16)
y = x @ x.T
torch.cuda.synchronize()
print(f"[PASS] PyTorch {torch.__version__} (CUDA {torch.version.cuda}, GPUs={torch.cuda.device_count()}) BF16 GEMM OK (norm={y.float().norm().item():.2f})")

# 2. CUDA Driver VMM & GPUDirect RDMA with VMM capability check (parse exact enum IDs from cuda.h)
libcuda = ctypes.CDLL("libcuda.so.1")
assert libcuda.cuInit(0) == 0, "cuInit failed"
dev = ctypes.c_int(0)
assert libcuda.cuDeviceGet(ctypes.byref(dev), 0) == 0, "cuDeviceGet failed"

cuda_h = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda")) / "include" / "cuda.h"
cuda_h_text = cuda_h.read_text(errors="ignore") if cuda_h.is_file() else ""
def get_attr_by_name(name, fallback=None):
    m = re.search(rf"\b{name}\s*=\s*(\d+)", cuda_h_text)
    attr_id = int(m.group(1)) if m else fallback
    if attr_id is None:
        return -1
    val = ctypes.c_int(0)
    rc = libcuda.cuDeviceGetAttribute(ctypes.byref(val), attr_id, dev)
    return val.value if rc == 0 else -1

vmm_ok = get_attr_by_name("CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED", 102)
gdr_vmm_ok = get_attr_by_name("CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WITH_CUDA_VMM_SUPPORTED", 117)
dmabuf_ok = get_attr_by_name("CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED", 124)
mc_ok = get_attr_by_name("CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED", 132)
print(f"[PASS] CUDA Driver Caps: VMM={vmm_ok} GDRDMA_VMM={gdr_vmm_ok} DMA_BUF={dmabuf_ok} NVLS_Multicast={mc_ok}")
assert vmm_ok == 1, "CUDA VMM not supported on GPU 0!"

# 3. libvcomm_pool.so & VComm Python package
pool_lib = ctypes.CDLL(os.environ["VCOMM_POOL_LIB"])
assert hasattr(pool_lib, "vcommPoolCreate") and hasattr(pool_lib, "vcommPoolAllocIpc"), "libvcomm_pool symbols missing"
print(f"[PASS] libvcomm_pool.so loaded: {os.environ['VCOMM_POOL_LIB']}")

import vcomm
from vcomm.deepep_hook import VCommDeepEPBuffer, _load_symm_ep_lib
from vcomm.nccl_hook import VCommProcessGroupHook
from vcomm.rl_lifecycle import VCommColocatedManager
symm_lib = _load_symm_ep_lib()
print(f"[PASS] vcomm Python package + libvcomm_symm_ep.so loaded: {symm_lib._name}")

# 4. DeepEP (if enabled and V1; V2 with NCCL GIN is verified under LD_PRELOAD in 9B so libnccl.so.2.32.7 loads first)
if os.environ.get("VERIFY_SKIP_DEEPEP") != "1" and os.environ.get("DEEPEP_DIR") and os.environ.get("DEEPEP_GEN") != "v2_nccl_gin":
    import deep_ep
    exported = [n for n in ("EPBuffer", "BucketBuffer", "Buffer") if hasattr(deep_ep, n)]
    assert exported, f"deep_ep imported from {deep_ep.__file__} without EPBuffer/BucketBuffer/Buffer"
    print(f"[PASS] DeepEP ({os.environ.get('DEEPEP_GEN', 'unknown')}) imported cleanly: {deep_ep.__file__} (exports={exported})")

# 5. libibverbs / mlx5dv probe
try:
    ibv = ctypes.CDLL("libibverbs.so.1")
    num_devs = ctypes.c_int(0)
    ibv.ibv_get_device_list.restype = ctypes.c_void_p
    ibv.ibv_get_device_list.argtypes = [ctypes.POINTER(ctypes.c_int)]
    dev_list = ibv.ibv_get_device_list(ctypes.byref(num_devs))
    if dev_list:
        ibv.ibv_free_device_list.argtypes = [ctypes.c_void_p]
        ibv.ibv_free_device_list(dev_list)
    print(f"[PASS] libibverbs detected {num_devs.value} RDMA device(s)")
except Exception as e:
    print(f"[WARN] libibverbs runtime probe skipped: {e}")
PY

    # 9B. 真实 LD_PRELOAD 拦截验收（验证 libvcomm_pg_hook.so + VComm-NCCL + DeepEP 同时加载无冲突）
    if [[ -f "${VCOMM_NCCL_LIB}" ]]; then
        log_info "正在验证 LD_PRELOAD 透明拦截链路 (libvcomm_pg_hook.so -> libnccl.so.2.32.7 -> libvcomm_pool.so + DeepEP)..."
        VERIFY_SKIP_DEEPEP="${SKIP_DEEPEP}" vcomm_run "${PYTHON_BIN}" - <<'PY' 2>&1 | tee -a "${CURRENT_LOG}"
import ctypes
import os
import torch
proc = ctypes.CDLL(None)
assert hasattr(proc, "vcomm_pg_suspend_all"), "LD_PRELOAD did not expose vcomm_pg_suspend_all!"
assert hasattr(proc, "ncclCommSuspendBatchWithWorld"), "LD_PRELOAD did not expose ncclCommSuspendBatchWithWorld!"
assert hasattr(proc, "vcommPoolCreate"), "VComm-NCCL did not pull in libvcomm_pool.so!"
proc.vcomm_pg_get_comm_count.argtypes = [ctypes.c_int]
proc.vcomm_pg_get_comm_count.restype = ctypes.c_int
cnt = proc.vcomm_pg_get_comm_count(-1)
assert torch.cuda.is_available()
extra = ""
if os.environ.get("VERIFY_SKIP_DEEPEP") != "1" and os.environ.get("DEEPEP_DIR"):
    import deep_ep
    exported = [n for n in ("EPBuffer", "BucketBuffer", "Buffer") if hasattr(deep_ep, n)]
    assert exported, f"deep_ep loaded without buffer classes: {deep_ep.__file__}"
    extra = f", deep_ep={os.environ.get('DEEPEP_GEN', 'ok')}({','.join(exported)})"
print(f"[PASS] LD_PRELOAD 透明拦截链路验收通过 (tracked_comms={cnt}, torch_cuda=True{extra})")
PY
    fi

    STATUS_MAP[verify]="PASS"
fi

# ==============================================================================
# 最终汇总报告
# ==============================================================================
log_section "VComm + DeepEP + NCCL 全栈配置完成"
printf '  %-20s : %s\n' "主机 / GPU"        "$(hostname) | ${GPUS_PER_NODE}x ${GPU_NAME} (${HBM_GB} GB, ${GPU_ARCH})"
printf '  %-20s : %s\n' "CUDA / 编译器"     "${CUDA_HOME} (nvcc ${NVCC_VER}) | ${CXX} (v${CXX_VER})"
printf '  %-20s : %s\n' "RDMA / OOB"        "${LINK_TYPE} | HCA=${NCCL_IB_HCA_VAL:-auto} | GID=${GID_INDEX} | IF=${SOCKET_IFNAME} | IP=${LOCAL_IP}"
printf '  %-20s : %s\n' "Python / PyTorch"  "${PYTHON_BIN} (PyTorch ${ORIG_TORCH_VER:-N/A})"
printf '  ----------------------------------------------------------------------------\n'
printf '  %-20s : %s\n' "1. libvcomm_pool"  "${STATUS_MAP[vcomm_pool]:-N/A} -> ${VCOMM_POOL_SO}"
printf '  %-20s : %s\n' "2. VComm-NCCL"     "${STATUS_MAP[vcomm_nccl]:-N/A} -> ${VCOMM_NCCL_LIB}"
printf '  %-20s : %s\n' "3. 外部/Upstream"  "${STATUS_MAP[ext_nccl]:-N/A} ${UPSTREAM_NCCL_LIB:+-> ${UPSTREAM_NCCL_LIB}}"
printf '  %-20s : %s\n' "4. Python Hooks"   "${STATUS_MAP[python_hooks]:-N/A} -> ${REPO_ROOT}/python/vcomm/lib/"
printf '  %-20s : %s\n' "5. Benchmarks"     "${STATUS_MAP[benchmarks]:-N/A} -> ${REPO_ROOT}/benchmarks/"
printf '  %-20s : %s\n' "6. NVSHMEM"        "${STATUS_MAP[nvshmem]:-N/A} ${NVSHMEM_DIR:+-> ${NVSHMEM_DIR}}"
printf '  %-20s : %s\n' "7. DeepEP"         "${STATUS_MAP[deepep]:-N/A} ${DEEPEP_DIR:+-> ${DEEPEP_DIR}}"
printf '  %-20s : %s\n' "8. 实机全链路验收" "${STATUS_MAP[verify]:-N/A}"
printf '  ----------------------------------------------------------------------------\n'
printf '  Runtime Bundle       : %s\n' "${BUNDLE_DIR}"
printf '  VComm 全栈环境脚本   : %s\n' "${ENV_VCOMM_FULL}"
printf '  纯官方 NCCL 脚本     : %s\n' "${ENV_UPSTREAM}"
printf '  集群画像文件         : %s\n' "${CLUSTER_PROFILE}"

if [[ ${#WARNINGS[@]} -gt 0 ]]; then
    printf '\n  %s[注意事项 (%d)]%s\n' "${YEL}" "${#WARNINGS[@]}" "${RST}"
    for w in "${WARNINGS[@]}"; do
        printf '    - %s\n' "${w}"
    done
fi

cat <<EOF

  常用下一步命令：
    # 1) 加载 VComm + DeepEP + NCCL 全栈环境并查看状态：
    source ${ENV_VCOMM_FULL}
    vcomm_status

    # 2) 用 LD_PRELOAD 透明拦截模式运行 PyTorch + DeepEP + VComm E2E 测试：
    vcomm_run python3 ${REPO_ROOT}/benchmarks/test_pytorch_vcomm_e2e.py --help

    # 3) 运行 VComm-NCCL 32 卡 / 多机基准：
    ${REPO_ROOT}/benchmarks/vcomm_nccl_e2e_bench --help
EOF
