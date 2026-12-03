#!/usr/bin/env bash
# ==============================================================================
# VComm 2x8 H20 (16-GPU) One-Click Setup & High-Gain Slime RL Launcher
# (`scripts/h20_32gpu/h20_oneclick.sh`)
#
# Quick Start on 2x8 H20:
#   Step 1 — One-click setup on BOTH Node 0 and Node 1 (compiles VComm-Pool,
#            VComm-NCCL 2.32.7, DeepEP/PG hooks, THUDM/slime, TMS, RoCE/IB env):
#     bash scripts/h20_32gpu/h20_oneclick.sh setup
#
#   Step 2 — Start Master on Node 0 (prints exact 1-line Worker command for Node 1):
#     bash scripts/h20_32gpu/h20_oneclick.sh master all
#
#   Step 3 — Paste the printed Worker command on Node 1:
#     bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>
#
# Modes for `master <mode>`:
#   - rl     : Real THUDM/slime + Exact MoE + DeepEP + VComm + TMS
#              (High-Gain Asymmetric Long-CoT Multi-Wave GRPO)
#   - e2e    : Side-by-side H20 E2E Comparison (`No-Offload`, `Upstream_NCCL_232`,
#              `Full_Teardown`, `VCommPool_Full`) for a single `MODEL_NAME`
#   - scale  : Scale 4-scheme E2E RL across multiple MoE models (`Qwen3-30B-A3B`,
#              `GLM-4.5-Air`, `Qwen3-235B-A22B`, plus `Qwen3.5-122B-A10B`) with
#              minimalist observability (End-to-End Gain, 1-Iter Time, 1-Iter Workload)
#   - all    : Run `rl` + `e2e` sequentially
#   - train  : Launch real `/root/slime/train.py` with optimal High-Gain H20 GRPO args
# ==============================================================================

set -euo pipefail

CMD="${1:-help}"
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

detect_sock_if() {
  local target_ip="$1"
  local ifc=""
  ifc="$(ip -4 -o addr show 2>/dev/null | awk -v ip="${target_ip}" '$4 ~ ip {print $2; exit}' || true)"
  echo "${ifc:-eth0}"
}

detect_rdma_fabric() {
  # Outputs: "<GID_INDEX>|<NCCL_IB_HCA>|<NVSHMEM_HCA_LIST>"
  local gid="3"
  local active_hcas=""
  local nvshmem_hcas=""

  local bonds
  bonds="$(for d in /sys/class/infiniband/mlx5_bond_*; do
    [ -d "$d" ] || continue
    local b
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
        local b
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

detect_gpu_count() {
  # Instant /dev/nvidia[0-9]* count — never calls nvidia-smi (immune to NVML hangs)
  local cnt
  cnt="$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)"
  if [ "${cnt:-0}" -ge 1 ]; then
    echo "${cnt}"
  else
    echo "8"
  fi
}

install_dstate_safe_psutil() {
  # Installs a <0.2ms Python startup hook (00_vcomm_dstate_safe.pth) that makes
  # `psutil` (both system psutil and Ray's bundled ray/thirdparty_files/psutil)
  # check /proc/<pid>/stat & /proc/<pid>/task/*/stat BEFORE opening /proc/<pid>/cmdline.
  # Result: even `ray stop --force`, `ray start`, `dashboard_agent`, and `memory_monitor`
  # can NEVER hang in kernel D-state on a node with stuck D-state processes!
  local src="${REPO_ROOT}/python/vcomm/dstate_safe_psutil.py"
  [ -f "${src}" ] || return 0
  if [ -d /opt/vcomm/python/vcomm ]; then
    cp -f "${src}" /opt/vcomm/python/vcomm/dstate_safe_psutil.py 2>/dev/null || true
  fi
  python3 - "${src}" <<'PY'
import os, shutil, sys, sysconfig

src = sys.argv[1]
paths = sysconfig.get_paths()
dirs = []
for k in ("purelib", "platlib"):
    d = paths.get(k)
    if d and os.path.isdir(d) and d not in dirs:
        dirs.append(d)

pth_line = "import _vcomm_dstate_safe_psutil; _vcomm_dstate_safe_psutil.install()\n"
for d in dirs:
    try:
        dst_py = os.path.join(d, "_vcomm_dstate_safe_psutil.py")
        dst_pth = os.path.join(d, "00_vcomm_dstate_safe.pth")
        shutil.copyfile(src, dst_py)
        with open(dst_pth, "w", encoding="utf-8") as f:
            f.write(pth_line)
    except Exception:
        pass
PY
}

safe_stop_ray() {
  # 100% D-state-safe Ray cleanup:
  # NEVER calls `ray stop`, `ps`, `pgrep -f`, `pkill -f`, or reads `/proc/*/cmdline`
  # (reading cmdline acquires mm->mmap_lock and permanently freezes on D-state processes!).
  # Reads ONLY `/proc/<pid>/comm`, `/proc/<pid>/stat`, `/proc/<pid>/task/*/stat`, and `/proc/<pid>/wchan`.
  install_dstate_safe_psutil
  echo ">>> [SAFE-STOP-RAY] 安全清理本机 Ray 进程 + 安装 psutil D-state 免疫补丁 (永不卡死) ..."
  python3 - "$$" "${PPID:-0}" <<'PY'
import glob, os, shutil, signal, sys, time

skip_pids = {1, os.getpid()}
for arg in sys.argv[1:]:
    if arg.isdigit():
        skip_pids.add(int(arg))

ray_prefixes = (
    "raylet",
    "gcs_server",
    "plasma_store",
    "ray::",
    "redis-server",
    "dashboard_agent",
    "dashboard",
    "runtime_env_age",
    "log_monitor",
)

def _read_stat(path):
    try:
        with open(path, "rb") as f:
            st = f.read().decode("utf-8", "ignore")
        rest = st.rsplit(")", 1)[1].strip().split()
        return rest[0], int(rest[1])
    except Exception:
        return "", 0

def _has_d_thread(pid, main_state):
    if main_state == "D":
        return True
    try:
        for tid in os.listdir(f"/proc/{pid}/task"):
            if tid == str(pid):
                continue
            ts, _ = _read_stat(f"/proc/{pid}/task/{tid}/stat")
            if ts == "D":
                return True
    except Exception:
        pass
    return False

def _read_wchan(pid):
    try:
        with open(f"/proc/{pid}/wchan", "rb") as f:
            w = f.read().decode("utf-8", "ignore").strip()
        if w and w != "0":
            return w
        for tid in os.listdir(f"/proc/{pid}/task"):
            ts, _ = _read_stat(f"/proc/{pid}/task/{tid}/stat")
            if ts == "D":
                with open(f"/proc/{pid}/task/{tid}/wchan", "rb") as f:
                    tw = f.read().decode("utf-8", "ignore").strip()
                if tw and tw != "0":
                    return tw
    except Exception:
        pass
    return "?"

info = {}      # pid -> (comm, state, ppid)
children = {}  # ppid -> [pid, ...]
for ent in os.listdir("/proc"):
    if not ent.isdigit():
        continue
    pid = int(ent)
    try:
        with open(f"/proc/{pid}/comm", "rb") as f:
            comm = f.read().decode("utf-8", "ignore").strip()
        state, ppid = _read_stat(f"/proc/{pid}/stat")
        if not state:
            continue
        info[pid] = (comm, state, ppid)
        children.setdefault(ppid, []).append(pid)
    except Exception:
        continue

# Exclude our own ancestor chain so we can never kill the caller shell / sshd
cur = os.getpid()
for _ in range(64):
    skip_pids.add(cur)
    if cur not in info:
        break
    nxt = info[cur][2]
    if nxt <= 1 or nxt == cur:
        break
    cur = nxt

roots = set()
for pid, (comm, state, ppid) in info.items():
    if pid in skip_pids or state == "Z":
        continue
    if any(comm == p or comm.startswith(p) for p in ray_prefixes):
        roots.add(pid)

# Full BFS descendant sweep under matched Ray processes (dashboard_agent.py, runtime_env_agent.py, workers)
targets = set()
queue = list(roots)
while queue:
    p = queue.pop()
    if p in targets or p in skip_pids:
        continue
    st = info.get(p, ("", "Z", 0))[1]
    if st == "Z":
        continue
    targets.add(p)
    for ch in children.get(p, ()):
        if ch not in targets and ch not in skip_pids:
            queue.append(ch)

# os.kill(SIGKILL) is strictly non-blocking even if target is in D-state
killed = 0
for pid in sorted(targets):
    try:
        os.kill(pid, signal.SIGKILL)
        killed += 1
    except Exception:
        pass

for stale in ("/tmp/ray/ray_current_cluster",):
    try:
        if os.path.exists(stale):
            os.remove(stale)
    except Exception:
        pass

for d in glob.glob("/tmp/rv_*") + glob.glob("/tmp/ray_vcomm_*"):
    try:
        shutil.rmtree(d, ignore_errors=True)
    except Exception:
        pass

# Quick lockless D-state health diagnostic (detects any persistently wedged process on host)
d_cands = []
for pid, (comm, state, _) in info.items():
    if pid in skip_pids or state == "Z":
        continue
    if _has_d_thread(pid, state):
        d_cands.append((pid, comm))

wedged_msgs = []
gpu_driver_suspect = False
if d_cands:
    time.sleep(0.05)
    for pid, comm in d_cands:
        st2, _ = _read_stat(f"/proc/{pid}/stat")
        if st2 and _has_d_thread(pid, st2):
            wc = _read_wchan(pid)
            wedged_msgs.append(f"{pid}({comm}, wchan={wc})")
            if any(k in wc.lower() for k in ("nv_", "nvidia", "uvm", "rm_", "mlx5", "ib_")):
                gpu_driver_suspect = True

print(f"  [SAFE-STOP-RAY] Killed {killed} Ray processes + installed global psutil D-state guard.", flush=True)
if wedged_msgs:
    print(f"  [INFO] 本机检测到 {len(wedged_msgs)} 个历史 D-state 残留进程: {', '.join(wedged_msgs[:8])}", flush=True)
    print("  [INFO] 已通过 psutil D-state 补丁 + 独立 Ray 临时目录/端口自动绕过，后续 ray start / ray stop 不会再卡死。", flush=True)
    if gpu_driver_suspect:
        print("  [WARN] 注意：有 D-state 进程停在 GPU/RDMA 驱动函数内，若后续 CUDA 初始化卡住请重启该容器。", flush=True)
else:
    print("  [OK] 本机无 D-state 卡死进程，环境干净！", flush=True)
PY
  sleep 1
}

pick_free_port() {
  local base_port="${1:-6389}"
  local bind_ip="${2:-127.0.0.1}"
  python3 - "${base_port}" "${bind_ip}" <<'PY'
import socket, sys
base = int(sys.argv[1])
ip = sys.argv[2]

def _port_is_free(p: int) -> bool:
    # 1) Verify nothing is actively accepting connections on 127.0.0.1 or local IP
    for host in ({ip, "127.0.0.1"}):
        cs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cs.settimeout(0.15)
        try:
            if cs.connect_ex((host, p)) == 0:
                return False
        except OSError:
            pass
        finally:
            cs.close()
    # 2) Verify exclusive bind (NO SO_REUSEADDR) succeeds on 0.0.0.0 and local IP
    for host in ("0.0.0.0", ip):
        bs = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            bs.bind((host, p))
        except OSError:
            return False
        finally:
            bs.close()
    return True

for p in range(base, base + 100):
    if _port_is_free(p):
        print(p)
        sys.exit(0)
print(base)
PY
}

clean_gpu_procs() {
  # Kill every leftover process holding /dev/nvidia* or /dev/infiniband/uverbs*
  # on THIS node (old eval / vLLM / SGLang / torchrun / Ray workers), lock-free
  # and D-state safe (see clean_gpu.sh), then wait until HBM is actually freed.
  if [ "${SKIP_GPU_CLEAN:-0}" = "1" ]; then
    echo ">>> [CLEAN] SKIP_GPU_CLEAN=1，跳过 GPU 残留进程清理"
    return 0
  fi
  echo ">>> [CLEAN] 启动前清理本节点占用 GPU / RDMA 的残留进程 ..."
  bash "${SCRIPT_DIR}/clean_gpu.sh" || true

  local thr="${GPU_CLEAN_MAX_USED_MB:-2048}" used="" i
  for i in $(seq 1 "${GPU_CLEAN_WAIT_S:-20}"); do
    used="$(timeout -k 1 3 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | sort -n | tail -n 1 || true)"
    if [ -z "${used}" ]; then
      echo "  [WARN] nvidia-smi 无响应，无法确认显存已释放（若后续 CUDA 卡住请重启容器）"
      return 0
    fi
    if [ "${used}" -le "${thr}" ] 2>/dev/null; then
      echo "  [OK] 本节点所有 GPU 显存占用 <= ${thr} MiB（最大 ${used} MiB），GPU 已干净"
      return 0
    fi
    sleep 1
  done
  echo "  [WARN] 清理后仍有 GPU 占用 ${used} MiB > ${thr} MiB（可能是宿主机/其他容器进程，本容器内不可见）："
  timeout -k 1 3 nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader 2>/dev/null || true
  timeout -k 1 3 nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true
  if [ "${GPU_CLEAN_STRICT:-0}" = "1" ]; then
    echo "  [FAIL] GPU_CLEAN_STRICT=1：GPU 未清空，终止启动" >&2
    exit 1
  fi
}

clean_stale_processes() {
  safe_stop_ray
  clean_gpu_procs
}

ensure_node_built_and_loaded() {
  local node_tag="${1:-0}"
  local force_rebuild="${2:-${FORCE_REBUILD:-0}}"
  local vcomm_prefix="${PREFIX_DIR:-${VCOMM_HOME:-/opt/vcomm}}"
  local env_file="/etc/profile.d/vcomm.sh"
  if [ "${vcomm_prefix}" != "/opt/vcomm" ] || [ ! -f "${env_file}" ]; then
    [ -f "${vcomm_prefix}/env.sh" ] && env_file="${vcomm_prefix}/env.sh"
  fi

  # ------------------------------------------------------------------------------------------------
  # Rebuild decision is CONTENT-based, never mtime-based.
  #
  # A `git pull` (or a fresh `git clone` on a dev laptop, or a CRLF/`core.autocrlf` checkout) rewrites
  # every file's mtime, so an `[ src -nt artifact ]` test fires on untouched C++ and silently triggers
  # a 40-90 min full NVCC rebuild — the exact thing we must avoid after only touching Python/shell.
  # Instead we compare the *content* stamp that `build_vcomm.sh` itself records (a sha256 over
  # vcomm_pool/src+include, the vcomm_nccl host TUs, and python/vcomm/csrc). Identical content => skip.
  # ------------------------------------------------------------------------------------------------
  local stamps_dir="${vcomm_prefix}/.build_stamps"
  local stamp_files_missing=0
  mkdir -p "${stamps_dir}"

  _vcomm_hash_tree() {  # content-only sha256 (names included, mtimes ignored) for one or more dirs/files
    for p in "$@"; do
      if [ -d "${p}" ]; then
        find "${p}" -type f \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.c' -o -name '*.cu' \) \
          -print0 2>/dev/null | LC_ALL=C sort -z | while IFS= read -r -d '' f; do
            printf 'PATH %s\n' "${f#./}"
            tr -d '\r' < "${f}" 2>/dev/null || true
          done
      elif [ -f "${p}" ]; then
        printf 'PATH %s\n' "${p#./}"
        tr -d '\r' < "${p}" 2>/dev/null || true
      fi
    done | sha256sum | awk '{print $1}'
  }

  local pool_hash nccl_hash pyhook_hash
  pool_hash="$(_vcomm_hash_tree "${REPO_ROOT}/vcomm_pool/src" "${REPO_ROOT}/vcomm_pool/include")"
  nccl_hash="$(_vcomm_hash_tree "${REPO_ROOT}/vcomm_nccl/src")"
  pyhook_hash="$(_vcomm_hash_tree "${REPO_ROOT}/python/vcomm/csrc")"
  for s in pool nccl pyhook; do
    [ -f "${stamps_dir}/${s}.sha256" ] || stamp_files_missing=1
  done

  local content_changed=0
  [ "${stamp_files_missing}" = "1" ] && content_changed=1
  [ "$(cat "${stamps_dir}/pool.sha256" 2>/dev/null || echo none)" != "${pool_hash}" ] && content_changed=1
  [ "$(cat "${stamps_dir}/nccl.sha256" 2>/dev/null || echo none)" != "${nccl_hash}" ] && content_changed=1
  [ "$(cat "${stamps_dir}/pyhook.sha256" 2>/dev/null || echo none)" != "${pyhook_hash}" ] && content_changed=1

  local artifacts_missing=0
  for f in lib/libnccl.so.2.32.7 lib/libvcomm_pool.so lib/libvcomm_pg_hook.so; do
    [ -f "${vcomm_prefix}/${f}" ] || artifacts_missing=1
  done

  # `--check`: report and exit without touching a single byte (safe pre-flight before a long run).
  if [ "${VCOMM_BUILD_CHECK_ONLY:-0}" = "1" ]; then
    echo ">>> [BUILD-CHECK] prefix=${vcomm_prefix}"
    echo "    artifacts     : $([ "${artifacts_missing}" = "1" ] && echo 'MISSING -> will build' || echo present)"
    echo "    content stamps: $([ "${content_changed}" = "1" ] && echo 'changed/first-run -> will build' || echo 'unchanged -> SKIP compile')"
    echo "    vcomm_nccl/build/obj: $(du -sh "${REPO_ROOT}/vcomm_nccl/build/obj" 2>/dev/null | awk '{print $1}' || echo absent)"
    echo "    CLEAN_BUILD_OBJS   : ${CLEAN_BUILD_OBJS:-0} (0 = .o 缓存保留)"
    # `--check` must be side-effect free: no env sourcing, no pip/DeepEP verification, no GPU touch.
    return 0
  fi

  if [ "${force_rebuild}" = "1" ] || [ "${artifacts_missing}" = "1" ] || [ "${content_changed}" = "1" ]; then
    if [ "${content_changed}" = "1" ] && [ "${artifacts_missing}" = "0" ]; then
      echo ">>> [REBUILD] C++ 内容哈希变化（非 mtime），执行完整一键编译安装 ..."
    elif [ "${artifacts_missing}" = "1" ]; then
      echo ">>> [BUILD] 安装产物缺失（首次安装），执行完整一键编译安装 ..."
    else
      echo ">>> [BUILD] FORCE_REBUILD=${force_rebuild}，强制完整编译安装 ..."
    fi
    # CLEAN_BUILD_OBJS 显式传 0：即使外部环境把它设成 1，也不允许删掉 .o 缓存。
    CLEAN_BUILD_OBJS="${CLEAN_BUILD_OBJS:-0}" PREFIX_DIR="${vcomm_prefix}" \
      bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime --node-rank="${node_tag}" --prefix="${vcomm_prefix}"
    printf '%s\n' "${pool_hash}"   > "${stamps_dir}/pool.sha256"
    printf '%s\n' "${nccl_hash}"   > "${stamps_dir}/nccl.sha256"
    printf '%s\n' "${pyhook_hash}" > "${stamps_dir}/pyhook.sha256"
    if [ "${vcomm_prefix}" = "/opt/vcomm" ] && [ -f /etc/profile.d/vcomm.sh ]; then
      env_file="/etc/profile.d/vcomm.sh"
    else
      env_file="${vcomm_prefix}/env.sh"
    fi
  elif [ ! -f "${vcomm_prefix}/lib/libvcomm_pg_hook.so" ] || \
       ! nm -D "${vcomm_prefix}/lib/libvcomm_pg_hook.so" 2>/dev/null | grep -q vcomm_tms_enter_disable; then
    echo ">>> [FAST-BUILD] libvcomm_pg_hook.so 缺失/符号不全，增量重编 (~2s) ..."
    local cur_cuda="${CUDA_HOME:-/usr/local/cuda}"
    [ -x "${cur_cuda}/bin/nvcc" ] || cur_cuda="$(dirname "$(dirname "$(command -v nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)")")"
    if make -C "${REPO_ROOT}/python/vcomm" all \
         CUDA_HOME="${cur_cuda}" NCCL_HOME="${vcomm_prefix}" \
         EXTRA_LDFLAGS="-L${vcomm_prefix}/lib" >/dev/null 2>&1; then
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" "${vcomm_prefix}/lib/"
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" "${vcomm_prefix}/lib/" 2>/dev/null || true
      mkdir -p "${vcomm_prefix}/python/vcomm/lib"
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" "${vcomm_prefix}/python/vcomm/lib/"
      cp -f "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" "${vcomm_prefix}/python/vcomm/lib/" 2>/dev/null || true
      printf '%s\n' "${pyhook_hash}" > "${stamps_dir}/pyhook.sha256"
      echo "  [OK] libvcomm_pg_hook.so 增量更新完成"
    else
      echo "  [WARN] 增量编译失败，回退至完整编译安装 ..."
      CLEAN_BUILD_OBJS=0 PREFIX_DIR="${vcomm_prefix}" \
        bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime --node-rank="${node_tag}" --prefix="${vcomm_prefix}"
      printf '%s\n' "${pool_hash}"   > "${stamps_dir}/pool.sha256"
      printf '%s\n' "${nccl_hash}"   > "${stamps_dir}/nccl.sha256"
      printf '%s\n' "${pyhook_hash}" > "${stamps_dir}/pyhook.sha256"
    fi
  else
    echo ">>> [BUILD] C++ 内容与产物均未变化 -> 跳过编译（只同步 Python/脚本）"
  fi

  # Python / shell / benchmark 永远走纯拷贝同步：这一步不触发任何编译，也不碰 .o
  {
    cp -f "${REPO_ROOT}/python/vcomm/"*.py "${vcomm_prefix}/python/vcomm/" 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/"*.py "${vcomm_prefix}/benchmarks/" 2>/dev/null || true
    cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py "${vcomm_prefix}/benchmarks/h20_32gpu/" 2>/dev/null || true
    cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.sh "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${vcomm_prefix}/scripts/h20_32gpu/" 2>/dev/null || true
  }

  # Ensure THUDM/slime is registered & early-hooked
  local slime_rpg
  slime_rpg="$(find "${SLIME_DIR:-/nonexistent}" /root /sgl-workspace /opt /workspace /tmp -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
  if [ -n "${slime_rpg}" ]; then
    local slime_root py_site
    slime_root="$(cd "$(dirname "${slime_rpg}")/../.." && pwd)"
    py_site="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    if [ -d "${py_site}" ] && [ -w "${py_site}" ]; then
      echo "${slime_root}" > "${py_site}/00_slime.pth"
    fi
    if [ -f "${slime_root}/slime/__init__.py" ] && [ -w "${slime_root}/slime/__init__.py" ] && ! grep -q "vcomm.slime_integration" "${slime_root}/slime/__init__.py"; then
      python3 - "${slime_root}/slime/__init__.py" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
hook = (
    "try:\n"
    "    import os as _vos\n"
    "    if _vos.environ.get('VCOMM_AUTOLOAD', '1') != '0':\n"
    "        import vcomm.slime_integration as _vsi\n"
    "        _vsi.auto_activate()\n"
    "except Exception:\n"
    "    pass\n\n"
)
p.write_text(hook + src)
PY
    fi
  fi

  # shellcheck source=/dev/null
  source "${env_file}"
  ulimit -l unlimited 2>/dev/null || true

  # HARD preflight: installs & verifies ALL Slime + Ray + WandB + TMS + real DeepEP deps!
  PREFIX_DIR="${vcomm_prefix}" EP_NCCL_ROOT_DIR="${vcomm_prefix}" \
    bash "${SCRIPT_DIR}/ensure_runtime_deps.sh"
}

export_cluster_env() {
  local my_ip="$1"
  local sock_if="$2"
  local vcomm_prefix="${PREFIX_DIR:-${VCOMM_HOME:-/opt/vcomm}}"
  local rdma_info
  rdma_info="$(detect_rdma_fabric)"
  local det_gid="${rdma_info%%|*}"
  local rest="${rdma_info#*|}"
  local nccl_hcas="${rest%%|*}"
  local nvshmem_hcas="${rest#*|}"

  export VCOMM_ENABLE_OFFLOAD=1
  export VCOMM_AUTOLOAD=1
  export VCOMM_DSTATE_SAFE_PSUTIL=1
  # slime/observability/logging_utils.py imports wandb unconditionally; benchmarks
  # must never block on a wandb login / API key prompt inside Ray workers.
  export WANDB_MODE="${WANDB_MODE:-disabled}"
  export RAY_memory_monitor_refresh_ms=0
  export RAY_USAGE_STATS_ENABLED=0
  export VCOMM_POOL_ENABLE_OFFLOAD=1
  export VCOMM_POOL_OPT_CTRL_COMPACT=1
  export VCOMM_POOL_STATEFUL_RESIDENT_MB=0
  export VCOMM_POOL_OPT_SUPERSLAB=1
  export VCOMM_POOL_OPT_UMBRELLA=1
  export VCOMM_POOL_OPT_BATCH=1
  export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
  export SLIME_ENABLE_EXPANDABLE_SEGMENTS=1
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export EP_NCCL_ROOT_DIR="${vcomm_prefix}"
  export EP_SUPPRESS_NCCL_CHECK=1
  export NCCL_CUMEM_ENABLE=1
  export NCCL_NET_GDR_LEVEL=SYS
  export NCCL_NET_PLUGIN=none
  export NCCL_MNNVL_ENABLE=0
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  # 32 卡多正交子组 all_to_all_single 下必须关闭跨进程 PXN 代理：TKE 容器
  # somaxconn=128 会在并发握手时丢包，进而代理死锁（Upstream_NCCL_232 尤其容易触发）。
  export NCCL_PXN_DISABLE="${NCCL_PXN_DISABLE:-1}"
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${sock_if}}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${sock_if}}"
  export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-${det_gid}}"
  export NCCL_IB_TC=160
  export NCCL_IB_QPS_PER_CONNECTION=4
  export NVSHMEM_IB_GID_INDEX="${NVSHMEM_IB_GID_INDEX:-${det_gid}}"
  export NVSHMEM_IB_ENABLE_IBGDA=1
  export NVSHMEM_IB_TRAFFIC_CLASS=160
  # DeepEP V1 normal mode runs one NVSHMEM job per local GPU index with ONE PE per
  # node, so every PE has local index 0: NIC_PE_MAPPING=1 (round-robin by local PE)
  # pins all 8 GPUs to the first HCA (cross-socket GDR for GPUs 4-7). 0 = NVSHMEM
  # picks the topologically closest NIC per GPU (same as NCCL's GPU7->NET/IB/7).
  export NVSHMEM_ENABLE_NIC_PE_MAPPING="${VCOMM_NVSHMEM_NIC_PE_MAPPING:-0}"
  export NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME="${NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME:-${sock_if}}"
  if [ -z "${NCCL_IB_HCA:-}" ] && [ -n "${nccl_hcas}" ]; then
    export NCCL_IB_HCA="${nccl_hcas}"
  fi
  if [ -z "${NVSHMEM_HCA_LIST:-}" ] && [ -n "${nvshmem_hcas}" ]; then
    export NVSHMEM_HCA_LIST="${nvshmem_hcas}"
  fi
  ensure_unique_hostname "${my_ip}"
}

ensure_unique_hostname() {
  # NVSHMEM (DeepEP V1 internode) decides which PEs share a node ONLY from
  # gethostname(). Tencent H20 containers all report the same hostname
  # (e.g. TENCENT64) -> NVSHMEM thinks every PE is local and dies with
  #   "exchange_heap_memory_handle: Fatal IPC Failure ... No such file or directory".
  # Unprivileged fix: LD_PRELOAD a tiny gethostname()/uname() shim into ray start
  # (inherited by raylet + every Ray worker on this node) with a per-node name.
  local my_ip="$1"
  if [ "${VCOMM_UNIQUE_HOSTNAME:-1}" = "0" ]; then
    echo ">>> [HOSTNAME] VCOMM_UNIQUE_HOSTNAME=0，跳过主机名唯一化"
    return 0
  fi
  local real_host src so vcomm_prefix cc_bin
  vcomm_prefix="${PREFIX_DIR:-${VCOMM_HOME:-/opt/vcomm}}"
  real_host="$(hostname -s 2>/dev/null || hostname 2>/dev/null || echo node)"
  src="${SCRIPT_DIR}/vcomm_hostname_shim.c"
  so="${vcomm_prefix}/lib/libvcomm_hostname_shim.so"
  mkdir -p "${vcomm_prefix}/lib"
  cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  # Content hash, not mtime: a `git pull` refreshes this .c's mtime and would recompile for nothing.
  _shim_stamp="${vcomm_prefix}/.build_stamps/hostname_shim.sha256"
  mkdir -p "$(dirname "${_shim_stamp}")"
  _shim_hash="$(sha256sum "${src}" 2>/dev/null | awk '{print $1}')"
  if [ ! -f "${so}" ] || [ "$(cat "${_shim_stamp}" 2>/dev/null || echo none)" != "${_shim_hash}" ]; then
    if ! "${cc_bin}" -x c -shared -fPIC -O2 -o "${so}" "${src}" -ldl; then
      echo "  [WARN] 编译 ${so} 失败；多机 DeepEP V1/NVSHMEM 可能因主机名相同 (${real_host}) 而崩溃" >&2
      return 0
    fi
    printf '%s\n' "${_shim_hash}" > "${_shim_stamp}"
  fi
  export VCOMM_HOSTNAME_OVERRIDE="${VCOMM_HOSTNAME_OVERRIDE:-${real_host}-${my_ip//./-}}"
  case ":${LD_PRELOAD:-}:" in
    *":${so}:"*) ;;
    *) export LD_PRELOAD="${so}${LD_PRELOAD:+:${LD_PRELOAD}}" ;;
  esac
  echo ">>> [HOSTNAME] 本节点对 Ray/NVSHMEM 呈现唯一主机名: ${VCOMM_HOSTNAME_OVERRIDE} (真实: ${real_host}, 通过 LD_PRELOAD ${so})"
}

case "${CMD}" in
  check|build-check)
    # Pure pre-flight: reports whether a compile WOULD happen, touching nothing (no rm, no make).
    VCOMM_BUILD_CHECK_ONLY=1 ensure_node_built_and_loaded "0"
    echo ">>> [CHECK] 只读检查完成：未删除任何 .o、未触发任何编译、未安装任何依赖。"
    exit 0
    ;;

  setup)
    shift || true
    for sarg in "$@"; do
      case "${sarg}" in
        --prefix=*) export PREFIX_DIR="${sarg#*=}" ;;
      esac
    done
    clean_stale_processes
    bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime "$@"
    ensure_node_built_and_loaded "0"
    echo ""
    echo "========================================================================"
    echo ">>> [SETUP OK] 本节点 VComm + NCCL + DeepEP + Slime 环境已一键安装完成！"
    echo ">>> 请确保 2 台 H20 机器都执行完 setup 后："
    echo ">>>   1) 在主节点 (Node 0) 运行: bash scripts/h20_32gpu/h20_oneclick.sh master all"
    echo ">>>   2) 在从节点 (Node 1) 粘贴主节点输出的 worker 命令即可！"
    echo "========================================================================"
    ;;

  stop)
    safe_stop_ray
    ;;

  clean)
    safe_stop_ray
    clean_gpu_procs
    ;;

  worker)
    MASTER_IP="${2:?用法: bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>}"
    RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="$(detect_local_ip)"
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(detect_gpu_count)}"

    safe_stop_ray
    clean_gpu_procs
    ensure_node_built_and_loaded "1"
    export_cluster_env "${MY_IP}" "${SOCK_IF}"
    AGENT_LISTEN_PORT="$(pick_free_port "${RAY_AGENT_LISTEN_PORT:-52365}" "${MY_IP}")"
    RAY_TMP_DIR="/tmp/rv_${RAY_PORT}_$(date +%M%S)"
    mkdir -p "${RAY_TMP_DIR}"

    echo ">>> [WORKER] 节点 ${MY_IP} (${GPUS_PER_NODE} GPUs, IF=${NCCL_SOCKET_IFNAME}, HCA=${NCCL_IB_HCA:-auto}, AgentPort=${AGENT_LISTEN_PORT}, Tmp=${RAY_TMP_DIR}) 正在加入 Ray 主节点 ${MASTER_IP}:${RAY_PORT} ..."
    ray start --address="${MASTER_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
      --num-gpus="${GPUS_PER_NODE}" --object-store-memory="${RAY_OBJECT_STORE_BYTES:-2147483648}" \
      --temp-dir="${RAY_TMP_DIR}" \
      --dashboard-agent-listen-port="${AGENT_LISTEN_PORT}" --disable-usage-stats
    echo "========================================================================"
    echo ">>> [WORKER OK] 从节点 ${MY_IP} 已成功加入 Ray 集群！所有任务将由主节点自动调度。"
    echo "========================================================================"
    ;;

  master)
    MODE="${2:-all}"          # rl | e2e | scale | all | train
    NUM_NODES="${NUM_NODES:-2}"
    DEEPEP_BACKEND="${DEEPEP_BACKEND:-auto}"   # auto | v1_hybrid | elastic | v1_ll
    REQ_RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="${MASTER_IP:-$(detect_local_ip)}"
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(detect_gpu_count)}"
    EXPECTED_GPUS=$(( NUM_NODES * GPUS_PER_NODE ))
    OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
    mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

    if [ "${REUSE_RAY:-0}" = "1" ]; then
      RAY_PORT="${REQ_RAY_PORT}"
      ensure_node_built_and_loaded "0"
      export_cluster_env "${MY_IP}" "${SOCK_IF}"
      export MASTER_IP="${MY_IP}"
      echo ">>> [MASTER] REUSE_RAY=1：直接复用现有 Ray 集群 (${MASTER_IP}:${RAY_PORT})，无需重启从节点 ..."
    else
      safe_stop_ray
      clean_gpu_procs
      RAY_PORT="$(pick_free_port "${REQ_RAY_PORT}" "${MY_IP}")"
      if [ "${RAY_PORT}" != "${REQ_RAY_PORT}" ]; then
        echo ">>> [MASTER] 端口 ${REQ_RAY_PORT} 仍被占用，已自动切换空闲 Ray 端口: ${RAY_PORT}"
      fi
      AGENT_LISTEN_PORT="$(pick_free_port "${RAY_AGENT_LISTEN_PORT:-52365}" "${MY_IP}")"
      RAY_TMP_DIR="/tmp/rv_${RAY_PORT}_$(date +%M%S)"
      mkdir -p "${RAY_TMP_DIR}"
      ensure_node_built_and_loaded "0"
      export_cluster_env "${MY_IP}" "${SOCK_IF}"
      export MASTER_IP="${MY_IP}"

      echo ">>> [MASTER] 启动 Ray Head (${MASTER_IP}:${RAY_PORT}, AgentPort=${AGENT_LISTEN_PORT}, Tmp=${RAY_TMP_DIR}, 本机 ${GPUS_PER_NODE} GPUs, 目标总卡数 ${EXPECTED_GPUS}) ..."
      ray start --head --node-ip-address="${MASTER_IP}" --port="${RAY_PORT}" \
        --num-gpus="${GPUS_PER_NODE}" --object-store-memory="${RAY_OBJECT_STORE_BYTES:-2147483648}" \
        --temp-dir="${RAY_TMP_DIR}" \
        --dashboard-agent-listen-port="${AGENT_LISTEN_PORT}" \
        --include-dashboard=false --disable-usage-stats

      if [ "${NUM_NODES}" -gt 1 ]; then
        echo ""
        echo "========================================================================"
        echo ">>> Ray Head 已启动！请在另外 $((NUM_NODES - 1)) 台 H20 从节点执行下面这一行命令："
        echo "------------------------------------------------------------------------"
        echo "cd ${REPO_ROOT} && RAY_HEAD_PORT=${RAY_PORT} bash scripts/h20_32gpu/h20_oneclick.sh worker ${MASTER_IP}"
        echo "========================================================================"
      fi
    fi

    python3 - "${EXPECTED_GPUS}" "${MASTER_IP}:${RAY_PORT}" <<'PY'
import sys, time, ray
target = int(sys.argv[1])
ray_addr = sys.argv[2]
ray.init(address=ray_addr, ignore_reinit_error=True)
last_cur = -1
while True:
    cur = int(ray.cluster_resources().get("GPU", 0))
    if cur != last_cur:
        print(f"  [Ray Cluster] GPUs online: {cur}/{target}", flush=True)
        last_cur = cur
    if cur >= target:
        break
    time.sleep(2.0)
print(f"  [OK] 全部 {cur}/{target} 张 H20 GPU 已在线！", flush=True)
PY

    # Guard against container images pre-setting MODEL_NAME to an internal checkpoint string
    # (e.g. Tencent container's `MODEL_NAME=HY4P-R3-SFT0820-RL0823-...`)
    case "${VCOMM_MODEL_NAME:-${MODEL_NAME:-}}" in
      Qwen3-235B-A22B|Qwen3.5-397B-A17B|Qwen3.5-122B-A10B|gpt-oss-120b|GLM-4.5-Air|Qwen3-30B-A3B|Mixtral-8x22B|Qwen2.5-72B)
        CLEAN_MODEL_NAME="${VCOMM_MODEL_NAME:-${MODEL_NAME}}"
        ;;
      *)
        CLEAN_MODEL_NAME=""
        ;;
    esac

    resolve_model_defaults() {
      # Outputs: "<MODEL_ARCH>|<ROLLOUT_TP>|<MAX_RESP_LEN>|<NUM_PROMPTS>"
      local m="$1"
      local n_nodes="$2"
      case "${m}" in
        Qwen3-235B-A22B)
          echo "qwen3_235b_a22b|8|32768|128"
          ;;
        Qwen3.5-397B-A17B)
          # 60L hybrid / 512E-Top10: Train TP16-PP2, Rollout TP16 x 2 replicas (738 GiB BF16 weights)
          echo "qwen3_5_397b_a17b|16|32768|128"
          ;;
        gpt-oss-120b)
          # 36L alt-sliding / 128E-Top4: Train TP2 within one NVLink node, Rollout TP4 x 8 replicas.
          # 32K ctx keeps the KV-pressure ratio (289 MiB/seq) high, which is where VComm's gain lives.
          echo "gpt_oss_120b|4|32768|128"
          ;;
        Qwen3.5-122B-A10B)
          echo "qwen3_5_122b_a10b|4|32768|128"
          ;;
        GLM-4.5-Air)
          echo "glm_4_5_air|4|32768|128"
          ;;
        Qwen3-30B-A3B)
          # Unified workload across all registered models: 32K MaxResp x 128 prompts (G=8).
          echo "qwen3_30b_a3b|1|32768|128"
          ;;
        Mixtral-8x22B)
          echo "mixtral_8x22b|4|32768|128"
          ;;
        Qwen2.5-72B)
          echo "qwen2_5_72b|2|32768|128"
          ;;
        *)
          # NEVER silently fall back to a different architecture: doing so launched 397B/gpt-oss runs
          # under the 122B arch name, produced a misleading result filename, and then died inside
          # `eval_e2e_slime_32gpu.py --model-name` (which validates against WORKLOAD_PROFILES).
          # An unknown name is a hard error that names the supported set instead.
          echo "ERR|unknown|${m}"
          return 1
          ;;
      esac
    }

    if [ "${NUM_NODES}" -ge 4 ]; then
      MODEL_NAME="${CLEAN_MODEL_NAME:-Qwen3.5-122B-A10B}"
    else
      MODEL_NAME="${CLEAN_MODEL_NAME:-Qwen3-30B-A3B}"
    fi
    DEF_LINE="$(resolve_model_defaults "${MODEL_NAME}" "${NUM_NODES}" || true)"
    if [ "${DEF_LINE%%|*}" = "ERR" ] || [ -z "${DEF_LINE}" ]; then
      echo "[FAIL] 不支持的 MODEL_NAME='${MODEL_NAME}'。" >&2
      echo "       已支持: Qwen3-235B-A22B Qwen3.5-397B-A17B Qwen3.5-122B-A10B gpt-oss-120b GLM-4.5-Air Qwen3-30B-A3B Mixtral-8x22B Qwen2.5-72B" >&2
      echo "       (若这是刚加的模型，请确认所有节点都已 git pull 到同一 commit)" >&2
      exit 2
    fi
    IFS='|' read -r DEF_ARCH DEF_RTP DEF_MAX_RESP DEF_PROMPTS <<< "${DEF_LINE}"
    MODEL_ARCH="${MODEL_ARCH:-${DEF_ARCH}}"
    ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-${DEF_RTP}}"
    ROLLOUT_CTX_LEN="${ROLLOUT_CTX_LEN:-32768}"
    TRAJECTORIES_PER_GPU="${TRAJECTORIES_PER_GPU:-32}"
    MAX_RESP_LEN="${MAX_RESP_LEN:-${DEF_MAX_RESP}}"
    NUM_PROMPTS="${NUM_PROMPTS:-${DEF_PROMPTS}}"

    if [ "${MODE}" = "rl" ] || [ "${MODE}" = "all" ]; then
      echo ""
      echo "========================================================================"
      echo ">>> [1] 运行真实 THUDM/slime + ${MODEL_NAME} (${MODEL_ARCH}) + DeepEP + VComm (High-Gain Long-CoT GRPO)"
      echo "========================================================================"
      CSV_RL="${OUT_DIR}/results/h20_slime_${MODEL_ARCH}_${NUM_NODES}x${GPUS_PER_NODE}.csv"
      python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_slime_deepep_rl_2node.py" \
        --ray-address="${MASTER_IP}:${RAY_PORT}" \
        --master-ip="${MASTER_IP}" \
        --num-nodes="${NUM_NODES}" \
        --gpus-per-node="${GPUS_PER_NODE}" \
        --deepep-backend="${DEEPEP_BACKEND}" \
        --model-arch="${MODEL_ARCH}" \
        --rollout-tp="${ROLLOUT_TP_SIZE}" \
        --profile="${RL_PROFILE:-h20_high_gain}" \
        --nvl-mb="${NVL_MB:-2040}" \
        --rdma-mb="${RDMA_MB:-2040}" \
        --rollout-gpu-util="${ROLLOUT_GPU_UTIL:-0.70}" \
        --rollout-runtime-mb="${ROLLOUT_RUNTIME_MB:-15872}" \
        --rollout-ctx-len="${ROLLOUT_CTX_LEN}" \
        --trajectories-per-gpu="${TRAJECTORIES_PER_GPU}" \
        --steps="${STEPS:-3}" \
        --out-csv="${CSV_RL}"
    fi

    if [ "${MODE}" = "e2e" ] || [ "${MODE}" = "all" ]; then
      E2E_SCHEMES="${E2E_SCHEMES:-No-Offload Upstream_NCCL_232 Full_Teardown VCommPool_Full}"
      echo ""
      echo "========================================================================"
      echo ">>> [2] 运行双向共置 RL 端到端对比 (${MODEL_NAME}: ${E2E_SCHEMES})"
      echo "========================================================================"
      # Parallel Ray preflight across all nodes: ensure latest libvcomm_pg_hook.so + Upstream NCCL 2.32.7 (zero SSH!)
      python3 - "${MASTER_IP}:${RAY_PORT}" "${REPO_ROOT}" "${E2E_SCHEMES}" <<'PY'
import os, subprocess, sys, ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray_addr, repo_root, schemes = sys.argv[1], sys.argv[2], sys.argv[3]
need_upstream = "Upstream_NCCL_232" in schemes.split()
ray.init(address=ray_addr, ignore_reinit_error=True)
alive_nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]

@ray.remote(num_cpus=1)
def _prep_node(repo: str, build_up: bool) -> str:
    ip = ray.util.get_node_ip_address()
    vcomm_prefix = os.environ.get("VCOMM_HOME", "/opt/vcomm")
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    if os.path.isdir(os.path.join(repo, "python", "vcomm")):
        subprocess.call(
            ["make", "-C", os.path.join(repo, "python", "vcomm"), "all", f"CUDA_HOME={cuda_home}", f"NCCL_HOME={vcomm_prefix}", f"EXTRA_LDFLAGS=-L{vcomm_prefix}/lib"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        src_so = os.path.join(repo, "python", "vcomm", "lib", "libvcomm_pg_hook.so")
        if os.path.isfile(src_so):
            for dst in (os.path.join(vcomm_prefix, "lib", "libvcomm_pg_hook.so"), os.path.join(vcomm_prefix, "python", "vcomm", "lib", "libvcomm_pg_hook.so")):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                subprocess.call(["cp", "-f", src_so, dst])
    up_so = "/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7"
    if build_up and not os.path.isfile(up_so):
        b_sh = os.path.join(repo, "scripts", "h20_32gpu", "build_optional_baselines.sh")
        if os.path.isfile(b_sh):
            subprocess.call(["bash", b_sh, "--upstream-only"])
    return f"{ip}:upstream_nccl={'ok' if os.path.isfile(up_so) else 'fallback'}"

if alive_nodes:
    print("  [Preflight] Syncing libvcomm_pg_hook.so" + (" + building Upstream NCCL 2.32.7 in parallel across all nodes ..." if need_upstream else " ..."), flush=True)
    futs = [
        _prep_node.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote(repo_root, need_upstream)
        for n in alive_nodes
    ]
    print("  [Preflight] " + ", ".join(ray.get(futs)), flush=True)
PY
      E2E_LOG="${OUT_DIR}/results/h20_e2e_compare_${MODEL_ARCH}_${NUM_NODES}x${GPUS_PER_NODE}.jsonl"
      if [ "${RESET_E2E:-0}" = "1" ]; then
        rm -f "${E2E_LOG}"
      fi
      PORT_BASE=29610
      for SCHEME in ${E2E_SCHEMES}; do
        PORT_BASE=$(( PORT_BASE + 10 ))
        echo "  -> Running scheme: ${SCHEME} ..."
        OUT_LINE="$(python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py" \
          --ray-address="${MASTER_IP}:${RAY_PORT}" \
          --master-addr="${MASTER_IP}" \
          --master-port="${PORT_BASE}" \
          --num-nodes="${NUM_NODES}" \
          --gpus-per-node="${GPUS_PER_NODE}" \
          --model-name="${MODEL_NAME}" \
          --scheme="${SCHEME}" \
          --steps="${E2E_STEPS:-4}" \
          --num-prompts="${NUM_PROMPTS}" \
          --group-size="${GROUP_SIZE:-8}" \
          --max-resp-len="${MAX_RESP_LEN}" \
          --parallel-override="${PARALLEL_OVERRIDE:-}" | tee /dev/stderr | grep '^JSON_E2E_SUMMARY,' | tail -n 1)"
        NEW_JSON="${OUT_LINE#JSON_E2E_SUMMARY,}"
        if [ -n "${NEW_JSON}" ]; then
          python3 - "${E2E_LOG}" "${SCHEME}" "${NEW_JSON}" <<'PY'
import json, sys
from pathlib import Path

log_p = Path(sys.argv[1])
sch = sys.argv[2]
new_row = sys.argv[3].strip()
kept = []
if log_p.is_file():
    for ln in log_p.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            if json.loads(ln).get("scheme") != sch:
                kept.append(ln)
        except Exception:
            pass
kept.append(new_row)
log_p.write_text("\n".join(kept) + "\n")
PY
        fi
      done

      python3 - "${E2E_LOG}" "${NUM_NODES}x${GPUS_PER_NODE}" <<'PY'
import json, sys
from pathlib import Path

order = ["No-Offload", "AMem", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_InfOnly", "VCommPool_Full"]
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
rows.sort(key=lambda r: order.index(r["scheme"]) if r["scheme"] in order else 99)
cluster_lbl = sys.argv[2]
base_no = next((r for r in rows if r["scheme"] == "No-Offload"), rows[0])

print("\n" + "=" * 142)
print(f"=== [{cluster_lbl} H20 E2E RL SUMMARY] Model={rows[0]['model']} | Rollout Larger-Batch + Train Less-Recompute + CUDA Graph Re-Capture ===")
print(
    f"{'Scheme':<16} | {'E2E tok/s':>10} | {'vs NoOff':>8} | {'Avail KV':>9} | {'MaxBS':>5} | {'Waves':>5} | "
    f"{'Recompute':<28} | {'Roll(s)':>7} | {'Train(s)':>8} | {'Switch(s)':>9} | {'GraphRecap(s)':>13}"
)
print("-" * 142)
for r in rows:
    m = r["mem_ref"]
    sp_no = r["e2e_tok_per_s"] / max(1e-6, base_no["e2e_tok_per_s"])
    print(
        f"{r['scheme']:<16} | {r['e2e_tok_per_s']:>10.1f} | {sp_no:>7.2f}x | "
        f"{m['avail_kv_gib']:>6.2f} GB | {int(m['rollout_max_bs']):>5d} | {int(m['rollout_waves']):>5d} | "
        f"{str(m['train_recompute_policy']):<28} | {r['t_rollout_s']:>7.2f} | {r['t_train_s']:>8.2f} | "
        f"{r['t_comm_switch_s']:>8.3f}s | {r['t_graph_recapture_s']:>12.3f}s"
    )
print("=" * 142 + "\n")
PY
    fi

    if [ "${MODE}" = "scale" ]; then
      # Scale colocated RL E2E evaluation across the 3 additional MoE models (and merge existing Qwen3.5-122B-A10B
      # results into a unified 4-MoE End-to-End Gain + 1-Iter Time + 1-Iter Workload table).
      SCALE_MODELS="${SCALE_MODELS:-Qwen3-30B-A3B GLM-4.5-Air Qwen3-235B-A22B}"
      E2E_SCHEMES="${E2E_SCHEMES:-No-Offload Upstream_NCCL_232 Full_Teardown VCommPool_Full}"
      SCALE_STEPS="${E2E_STEPS:-3}"
      echo ""
      echo "======================================================================================================"
      echo ">>> [SCALE] 4x8 H20 多 MoE 模型共置 RL 扩展评测 (极简视图: 端到端 Gain + 单轮耗时 + 单轮训练量)"
      echo ">>>   Models  : ${SCALE_MODELS}"
      echo ">>>   Schemes : ${E2E_SCHEMES} (Steps=${SCALE_STEPS}: Step 1 Warmup + Steady-State Mean)"
      echo "======================================================================================================"

      # One-time parallel Ray preflight across all nodes
      python3 - "${MASTER_IP}:${RAY_PORT}" "${REPO_ROOT}" "${E2E_SCHEMES}" <<'PY'
import os, subprocess, sys, ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray_addr, repo_root, schemes = sys.argv[1], sys.argv[2], sys.argv[3]
need_upstream = ("Upstream_NCCL_232" in schemes.split()) or ("Full_Teardown" in schemes.split())
ray.init(address=ray_addr, ignore_reinit_error=True)
alive_nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]

@ray.remote(num_cpus=1)
def _prep_node(repo: str, build_up: bool) -> str:
    ip = ray.util.get_node_ip_address()
    vcomm_prefix = os.environ.get("VCOMM_HOME", "/opt/vcomm")
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    if os.path.isdir(os.path.join(repo, "python", "vcomm")):
        subprocess.call(
            ["make", "-C", os.path.join(repo, "python", "vcomm"), "all", f"CUDA_HOME={cuda_home}", f"NCCL_HOME={vcomm_prefix}", f"EXTRA_LDFLAGS=-L{vcomm_prefix}/lib"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        src_so = os.path.join(repo, "python", "vcomm", "lib", "libvcomm_pg_hook.so")
        if os.path.isfile(src_so):
            for dst in (os.path.join(vcomm_prefix, "lib", "libvcomm_pg_hook.so"), os.path.join(vcomm_prefix, "python", "vcomm", "lib", "libvcomm_pg_hook.so")):
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                subprocess.call(["cp", "-f", src_so, dst])
    for sub in (("python", "vcomm"), ("benchmarks",), ("benchmarks", "h20_32gpu")):
        sdir = os.path.join(repo, *sub)
        ddir = os.path.join(vcomm_prefix, *sub)
        if os.path.isdir(sdir) and os.path.isdir(ddir):
            for fn in os.listdir(sdir):
                if fn.endswith(".py"):
                    subprocess.call(["cp", "-f", os.path.join(sdir, fn), os.path.join(ddir, fn)])
    up_so = "/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7"
    if build_up and not os.path.isfile(up_so):
        b_sh = os.path.join(repo, "scripts", "h20_32gpu", "build_optional_baselines.sh")
        if os.path.isfile(b_sh):
            subprocess.call(["bash", b_sh, "--upstream-only"])
    return f"{ip}:ok"

if alive_nodes:
    futs = [
        _prep_node.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote(repo_root, need_upstream)
        for n in alive_nodes
    ]
    print("  [Preflight] " + ", ".join(ray.get(futs)), flush=True)
PY

      PORT_BASE=29700
      MODEL_IDX=0
      TOTAL_MODELS="$(echo "${SCALE_MODELS}" | wc -w | tr -d ' ')"
      for CUR_MODEL in ${SCALE_MODELS}; do
        MODEL_IDX=$(( MODEL_IDX + 1 ))
        CUR_LINE="$(resolve_model_defaults "${CUR_MODEL}" "${NUM_NODES}" || true)"
        if [ "${CUR_LINE%%|*}" = "ERR" ] || [ -z "${CUR_LINE}" ]; then
          echo "[FAIL] SCALE_MODELS 里含不支持的模型 '${CUR_MODEL}'。" >&2
          echo "       已支持: Qwen3-235B-A22B Qwen3.5-397B-A17B Qwen3.5-122B-A10B gpt-oss-120b GLM-4.5-Air Qwen3-30B-A3B Mixtral-8x22B Qwen2.5-72B" >&2
          echo "       注意: 该分支说明脚本版本过旧 —— 请确认 4 台节点都已 pull 到同一 commit ('git log -1 --oneline')" >&2
          exit 2
        fi
        IFS='|' read -r CUR_ARCH CUR_RTP CUR_MAX_RESP CUR_PROMPTS <<< "${CUR_LINE}"
        # One-off workload sweeps (e.g. 8K/64K ctx ablation) override the registered 32K default.
        if [ -n "${SCALE_MAX_RESP_LEN:-}" ]; then
          CUR_MAX_RESP="${SCALE_MAX_RESP_LEN}"
        fi
        # Keep the default 32K filename intact; add a ctx suffix for any other workload so an
        # ablation run never overwrites the archived baseline JSONL.
        CUR_CTX_TAG=""
        if [ "${CUR_MAX_RESP}" != "32768" ] || [ "${CUR_PROMPTS}" != "128" ]; then
          CUR_CTX_TAG="_ctx${CUR_MAX_RESP}_p${CUR_PROMPTS}"
        fi
        # Keep the default (single parallel topology) filenames intact; when sweeping
        # train TP/PP/EP via PARALLEL_OVERRIDE, tag both the JSONL and the raw log so
        # different topologies never overwrite the baseline or each other.
        CUR_PAR_TAG=""
        if [ -n "${PARALLEL_OVERRIDE:-}" ]; then
          _OVR_CLEAN="$(echo "${PARALLEL_OVERRIDE}" | tr -d ' ')"
          IFS=',' read -r _OVR_TP _OVR_PP _OVR_EP <<< "${_OVR_CLEAN}"
          CUR_PAR_TAG="_tp${_OVR_TP}_pp${_OVR_PP}_ep${_OVR_EP}"
        fi
        CUR_E2E_LOG="${OUT_DIR}/results/h20_e2e_compare_${CUR_ARCH}${CUR_CTX_TAG}${CUR_PAR_TAG}_${NUM_NODES}x${GPUS_PER_NODE}.jsonl"
        if [ "${RESET_E2E:-0}" = "1" ]; then
          rm -f "${CUR_E2E_LOG}"
        fi
        echo ""
        echo "------------------------------------------------------------------------------------------------------"
        echo ">>> [Model ${MODEL_IDX}/${TOTAL_MODELS}] ${CUR_MODEL} (Rollout TP=${CUR_RTP}, MaxResp=${CUR_MAX_RESP}, Prompts=${CUR_PROMPTS}x${GROUP_SIZE:-8})"
        echo "------------------------------------------------------------------------------------------------------"

        for SCHEME in ${E2E_SCHEMES}; do
          PORT_BASE=$(( PORT_BASE + 10 ))
          RAW_RUN_LOG="${OUT_DIR}/logs/scale_${CUR_ARCH}_${SCHEME}${CUR_PAR_TAG}_${NUM_NODES}x${GPUS_PER_NODE}.log"
          echo "  -> [${CUR_MODEL}] Running ${SCHEME} ..."
          if [ "${SCALE_VERBOSE:-0}" = "1" ]; then
            python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py" \
              --ray-address="${MASTER_IP}:${RAY_PORT}" \
              --master-addr="${MASTER_IP}" \
              --master-port="${PORT_BASE}" \
              --num-nodes="${NUM_NODES}" \
              --gpus-per-node="${GPUS_PER_NODE}" \
              --model-name="${CUR_MODEL}" \
              --scheme="${SCHEME}" \
              --steps="${SCALE_STEPS}" \
              --num-prompts="${CUR_PROMPTS}" \
              --group-size="${GROUP_SIZE:-8}" \
              --max-resp-len="${CUR_MAX_RESP}" \
              --parallel-override="${PARALLEL_OVERRIDE:-}" 2>&1 | tee "${RAW_RUN_LOG}"
          else
            # Minimalist live progress: keep full log on disk, show only step completion lines on terminal
            python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py" \
              --ray-address="${MASTER_IP}:${RAY_PORT}" \
              --master-addr="${MASTER_IP}" \
              --master-port="${PORT_BASE}" \
              --num-nodes="${NUM_NODES}" \
              --gpus-per-node="${GPUS_PER_NODE}" \
              --model-name="${CUR_MODEL}" \
              --scheme="${SCHEME}" \
              --steps="${SCALE_STEPS}" \
              --num-prompts="${CUR_PROMPTS}" \
              --group-size="${GROUP_SIZE:-8}" \
              --max-resp-len="${CUR_MAX_RESP}" \
              --parallel-override="${PARALLEL_OVERRIDE:-}" 2>&1 | tee "${RAW_RUN_LOG}" | grep --line-buffered -E 'Step [0-9]+/[0-9]+\]' || true
          fi
          OUT_LINE="$(grep '^JSON_E2E_SUMMARY,' "${RAW_RUN_LOG}" | tail -n 1 || true)"
          if [ -z "${OUT_LINE}" ]; then
            echo "  [ERROR] ${CUR_MODEL} / ${SCHEME} 未生成 JSON_E2E_SUMMARY，末尾日志 (${RAW_RUN_LOG})：" >&2
            tail -n 30 "${RAW_RUN_LOG}" >&2 || true
            exit 1
          fi
          NEW_JSON="${OUT_LINE#JSON_E2E_SUMMARY,}"
          python3 - "${CUR_E2E_LOG}" "${SCHEME}" "${NEW_JSON}" <<'PY'
import json, sys
from pathlib import Path

log_p = Path(sys.argv[1])
sch = sys.argv[2]
new_row = sys.argv[3].strip()
kept = []
if log_p.is_file():
    for ln in log_p.read_text().splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            if json.loads(ln).get("scheme") != sch:
                kept.append(ln)
        except Exception:
            pass
kept.append(new_row)
log_p.write_text("\n".join(kept) + "\n")
PY
        done

        # Print concise Per-Model End-to-End Gain + 1-Iter Time + 1-Iter Workload table
        python3 - "${CUR_E2E_LOG}" "${NUM_NODES}x${GPUS_PER_NODE}" <<'PY'
import json, sys
from pathlib import Path

order = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]
rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
rows.sort(key=lambda r: order.index(r["scheme"]) if r["scheme"] in order else 99)
base_no = next((r for r in rows if r["scheme"] == "No-Offload"), rows[0])
r0 = rows[0]
m0 = r0["mem_ref"]
trajs = int(r0.get("trajectories_per_iter", m0.get("total_seqs", 0)))
gen_m = float(r0.get("gen_tokens_per_iter", m0.get("total_gen_tokens", 0))) / 1e6
arch_str = r0.get("arch_spec", "")

print("\n" + "=" * 118)
print(f"[{sys.argv[2]} H20 RL] Model={r0['model']} ({arch_str})")
print(f"  1-Iter Training Workload : {trajs} trajectories/iter | {gen_m:.2f}M generated & scored tokens/iter")
print("-" * 118)
print(f"{'Scheme':<18} | {'Iter Time(s)':>12} | {'Stage (Roll/Trn/Sw+Gr)':>24} | {'1-Iter Workload':>21} | {'E2E tok/s':>11} | {'E2E Gain':>9}")
print("-" * 118)
for r in rows:
    gain = r["e2e_tok_per_s"] / max(1e-6, base_no["e2e_tok_per_s"])
    sw_gr = r["t_comm_switch_s"] + r["t_graph_recapture_s"]
    stg = f"{r['t_rollout_s']:5.1f}/{r['t_train_s']:4.1f}/{sw_gr:5.1f}s"
    wkl = f"{trajs:4d} traj ({gen_m:5.2f}M)"
    print(
        f"{r['scheme']:<18} | {r['t_step_total_s']:>11.2f}s | {stg:>24} | {wkl:>21} | "
        f"{r['e2e_tok_per_s']:>11.1f} | {gain:>8.2f}x"
    )
print("=" * 118)
PY
      done

      # Aggregate ALL available MoE models (including Qwen3.5-122B-A10B if present) into one unified 4-MoE summary!
      SCALE_SUMMARY_JSONL="${OUT_DIR}/results/h20_moe_scale_summary_${NUM_NODES}x${GPUS_PER_NODE}.jsonl"
      python3 - "${OUT_DIR}/results" "${REPO_ROOT}/results/h20_32gpu" "${NUM_NODES}x${GPUS_PER_NODE}" "${SCALE_SUMMARY_JSONL}" <<'PY'
import json, sys
from pathlib import Path

out_res_dir = Path(sys.argv[1])
repo_res_dir = Path(sys.argv[2])
cluster_lbl = sys.argv[3]
summary_out = Path(sys.argv[4])

model_specs = [
    ("Qwen3-30B-A3B", "qwen3_30b_a3b", "30.5B/A3.3B (48L,128E,TP2EP32<->TP1)"),
    ("GLM-4.5-Air", "glm_4_5_air", "106.3B/A12.1B (46L,128E+1S,TP2EP32<->TP4)"),
    ("Qwen3.5-122B-A10B", "qwen3_5_122b_a10b", "122.1B/A9.8B (48L-Hyb,256E+1S,TP2EP32<->TP4)"),
    ("Qwen3-235B-A22B", "qwen3_235b_a22b", "235.1B/A22.1B (94L,128E,TP4PP2EP32<->TP8)"),
    ("Qwen3.5-397B-A17B", "qwen3_5_397b_a17b", "396.4B/A17.4B (60L-Hyb,512E-Top10,TP16PP2EP32<->TP16)"),
    ("gpt-oss-120b", "gpt_oss_120b", "116.8B/A5.7B (36L-Slide/Full,128E-Top4,TP2EP32<->TP4)"),
    ("Mixtral-8x22B", "mixtral_8x22b", "140.6B/A39.2B (56L,8E-Top2 EP8+ETP2,TP4PP2<->TP4)"),
    ("Qwen2.5-72B", "qwen2_5_72b", "72B dense control (80L, GQA64/8, TP4PP2CP2<->TP2)"),
]
scheme_order = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]

merged_lines = []
table_entries = []
for m_name, m_arch, m_desc in model_specs:
    fname = f"h20_e2e_compare_{m_arch}_{cluster_lbl}.jsonl"
    cand = out_res_dir / fname
    if not cand.is_file():
        cand = repo_res_dir / fname
    if not cand.is_file():
        continue
    by_sch = {}
    for ln in cand.read_text().splitlines():
        if ln.strip():
            obj = json.loads(ln)
            by_sch[obj["scheme"]] = obj
    for s in scheme_order:
        if s in by_sch:
            merged_lines.append(json.dumps(by_sch[s]))
    if "No-Offload" in by_sch and "VCommPool_Full" in by_sch:
        table_entries.append((m_name, m_desc, by_sch))

if merged_lines:
    summary_out.write_text("\n".join(merged_lines) + "\n")

if table_entries:
    print("\n" + "=" * 144)
    print(f"=== [{cluster_lbl} H20 MULTI-MOE RL SCALING SUMMARY] End-to-End Gain + 1-Iteration Time + 1-Iteration Workload ===")
    print(
        f"{'Model':<18} | {'1-Iter Workload':<21} | {'NoOff(s)':>8} | {'NCCL232(s)':>10} | "
        f"{'Teardown(s)':>11} | {'VComm(s)':>8} | {'vs NoOff':>8} | {'vs NCCL232':>10} | {'vs Teardown':>11}"
    )
    print("-" * 144)
    for m_name, m_desc, by_sch in table_entries:
        r_no = by_sch["No-Offload"]
        r_vc = by_sch["VCommPool_Full"]
        r_up = by_sch.get("Upstream_NCCL_232")
        r_td = by_sch.get("Full_Teardown")
        m_ref = r_vc["mem_ref"]
        trajs = int(r_vc.get("trajectories_per_iter", m_ref.get("total_seqs", 0)))
        gen_m = float(r_vc.get("gen_tokens_per_iter", m_ref.get("total_gen_tokens", 0))) / 1e6
        wkl_s = f"{trajs:4d} traj / {gen_m:5.2f}M tok"
        t_no = r_no["t_step_total_s"]
        t_vc = r_vc["t_step_total_s"]
        t_up_s = f"{r_up['t_step_total_s']:9.2f}s" if r_up else "      N/A "
        t_td_s = f"{r_td['t_step_total_s']:10.2f}s" if r_td else "       N/A "
        g_no = f"{r_vc['e2e_tok_per_s'] / max(1e-6, r_no['e2e_tok_per_s']):7.2f}x"
        g_up = f"{r_vc['e2e_tok_per_s'] / max(1e-6, r_up['e2e_tok_per_s']):9.2f}x" if r_up else "       N/A"
        g_td = f"{r_vc['e2e_tok_per_s'] / max(1e-6, r_td['e2e_tok_per_s']):10.2f}x" if r_td else "        N/A"
        print(
            f"{m_name:<18} | {wkl_s:<21} | {t_no:7.2f}s | {t_up_s} | "
            f"{t_td_s} | {t_vc:7.2f}s | {g_no} | {g_up} | {g_td}"
        )
    print("=" * 144)
    print(f"  [Saved Combined JSONL] {summary_out}\n")
PY
    fi

    if [ "${MODE}" = "train" ]; then
      MODEL_DIR="${MODEL_DIR:?请指定 MODEL_DIR=/path/to/Qwen3-30B-A3B}"
      DATASET_PATH="${DATASET_PATH:?请指定 DATASET_PATH=/path/to/dapo-math-17k.jsonl}"
      SLIME_DIR="${SLIME_DIR:-/root/slime}"
      echo ""
      echo "========================================================================"
      echo ">>> [TRAIN] 启动真实 THUDM/slime 2x8 H20 高收益非对称 Long-CoT GRPO 训练"
      echo ">>>   Model=${MODEL_DIR} | Dataset=${DATASET_PATH}"
      echo "========================================================================"
      cd "${SLIME_DIR}"
      python3 "${SLIME_DIR}/train.py" \
        --actor-num-nodes "${NUM_NODES}" \
        --actor-num-gpus-per-node "${GPUS_PER_NODE}" \
        --colocate \
        --offload \
        --hf-checkpoint "${MODEL_DIR}" \
        --prompt-data "${DATASET_PATH}" \
        --tensor-model-parallel-size "${TP_SIZE:-2}" \
        --pipeline-model-parallel-size "${PP_SIZE:-1}" \
        --expert-model-parallel-size "${EP_SIZE:-${EXPECTED_GPUS}}" \
        --context-parallel-size "${CP_SIZE:-2}" \
        --recompute-granularity "${RECOMPUTE_GRANULARITY:-selective}" \
        --rollout-num-gpus-per-engine "${ROLLOUT_TP_SIZE:-1}" \
        --sglang-mem-fraction-static "${SGLANG_MEM_FRAC:-0.90}" \
        --rollout-batch-size "${ROLLOUT_BATCH_SIZE:-32}" \
        --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT:-8}" \
        --rollout-max-response-len "${MAX_RESP_LEN:-32768}"
    fi
    ;;

  *)
    cat <<'EOF'
用法 (2x8 / 4x8 H20 一键安装与高收益 Slime RL 启动器):
  0. D-state 安全清理 Ray 并安装全局 psutil D-state 免疫补丁 (绝不卡死，替代 ray stop --force):
       bash scripts/h20_32gpu/h20_oneclick.sh stop
     (停 Ray + 清理所有占用 GPU/RDMA 的残留进程并等待显存释放；master/worker 启动时也会自动执行):
       bash scripts/h20_32gpu/h20_oneclick.sh clean
     (跳过自动清理: SKIP_GPU_CLEAN=1；清不干净即终止: GPU_CLEAN_STRICT=1)

  1. 所有机器分别执行一键安装与环境自检:
       bash scripts/h20_32gpu/h20_oneclick.sh setup

  2. 在主节点 (Node 0) 启动 (支持 rl | e2e | scale | all | train):
       - 2x8 H20 (默认 Qwen3-30B-A3B):
           bash scripts/h20_32gpu/h20_oneclick.sh master all
       - 4x8 H20 主模型 (精确 Qwen3.5-122B-A10B, TP=2+EP=32+DP=16 <-> Rollout TP=4):
           NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master e2e
       - 只读构建预检（不删 .o / 不编译，秒级返回）:
           bash scripts/h20_32gpu/h20_oneclick.sh check
       - 4x8 H20 多 MoE 模型扩展评测 (Qwen3-30B-A3B + GLM-4.5-Air + Qwen3-235B-A22B + Qwen3.5-397B-A17B + gpt-oss-120b，自动合并 Qwen3.5-122B-A10B 输出多模型总表):
           REUSE_RAY=1 NUM_NODES=4 bash scripts/h20_32gpu/h20_oneclick.sh master scale

  3. 在其余从节点执行主节点打印的加入命令:
       RAY_HEAD_PORT=<PORT> bash scripts/h20_32gpu/h20_oneclick.sh worker <MASTER_IP>

  4. (可选) 双机 Native vs VComm 通信+DeepEP 吞吐等价性基准:
       Node 0: bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 0 <MASTER_IP>
       Node 1: bash scripts/h20_32gpu/run_bench_nccl_deepep.sh 2 1 <MASTER_IP>
EOF
    ;;
esac
