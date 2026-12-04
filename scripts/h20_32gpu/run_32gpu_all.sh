#!/usr/bin/env bash
# ==============================================================================
# VComm 4x8 H20 (32-GPU) Unified Rebuild & Full Experiment Suite Launcher
# (`scripts/h20_32gpu/run_32gpu_all.sh`)
#
# Designed for Tencent 4x8 NVIDIA H20 (32 GPUs, 8-Rail RoCEv2, Zero-SSH):
#   - Automatically detects & compiles all optimized C++/CUDA/Python sources
#     (`vcomm_nccl`, `vcomm_pool`, `python/vcomm`, `libvcomm_hostname_shim.so`,
#     and clean `Upstream NCCL 2.32.7` baseline).
#   - Injects per-node unique hostname shim (`LD_PRELOAD=libvcomm_hostname_shim.so`)
#     and 8-Rail RoCEv2 topology affinity (`NVSHMEM_ENABLE_NIC_PE_MAPPING=0`) so
#     32-GPU DeepEP V1 / NVSHMEM IBGDA never collides on `TENCENT64`.
#   - Uses a single Ray cluster across all 4 nodes so Workers only run ONE
#     command once; Master orchestrates both `torchrun` suites (`4groups`,
#     `ablation`, `dataplane`, `kscale`) and Ray suites (`rl`, `e2e`).
#
# Quick Start on 4x8 H20 (32 GPUs):
#   Step 1 — On ALL 4 nodes (rebuilds optimized VComm + checks runtime deps):
#     bash scripts/h20_32gpu/run_32gpu_all.sh setup
#     # (Pass `--force-rebuild` to force a full clean rebuild of vcomm_nccl)
#
#   Step 2 — On Node 0 (Master):
#     bash scripts/h20_32gpu/run_32gpu_all.sh master all
#
#   Step 3 — On Nodes 1, 2, 3 (Workers), paste the 1-line command printed by Node 0:
#     RAY_HEAD_PORT=6389 bash scripts/h20_32gpu/run_32gpu_all.sh worker <MASTER_IP>
#
# Re-running any individual suite without restarting Workers (`REUSE_RAY=1`):
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master 4groups
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master ablation
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master dataplane
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master rl
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master e2e
#   REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master kscale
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
  echo "${ifc:-bond1}"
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
  local cnt
  cnt="$(ls -1 /dev/nvidia[0-9]* 2>/dev/null | grep -E '^/dev/nvidia[0-9]+$' | wc -l | tr -d ' ' || true)"
  if [ "${cnt:-0}" -ge 1 ]; then
    echo "${cnt}"
  else
    echo "8"
  fi
}

install_dstate_safe_psutil() {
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
  install_dstate_safe_psutil
  echo ">>> [SAFE-STOP-RAY] 安全清理本机旧 Ray 进程 + 安装 psutil D-state 免疫补丁 ..."
  python3 - "$$" "${PPID:-0}" <<'PY'
import glob, os, shutil, signal, sys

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

info = {}
children = {}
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
for pid, (comm, state, _) in info.items():
    if pid in skip_pids or state == "Z":
        continue
    if any(comm == p or comm.startswith(p) for p in ray_prefixes):
        roots.add(pid)

targets = set()
queue = list(roots)
while queue:
    p = queue.pop()
    if p in targets or p in skip_pids:
        continue
    if info.get(p, ("", "Z", 0))[1] == "Z":
        continue
    targets.add(p)
    for ch in children.get(p, ()):
        if ch not in targets and ch not in skip_pids:
            queue.append(ch)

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

print(f"  [SAFE-STOP-RAY] Killed {killed} Ray processes.", flush=True)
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
  local keep_ray_flag="${1:-}"
  if [ "${SKIP_GPU_CLEAN:-0}" = "1" ]; then
    return 0
  fi
  echo ">>> [CLEAN] 清理本节点残留 GPU / RDMA 进程 ${keep_ray_flag:+(保留 Ray 守护进程)} ..."
  bash "${SCRIPT_DIR}/clean_gpu.sh" ${keep_ray_flag} || true
  rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true

  local thr="${GPU_CLEAN_MAX_USED_MB:-2048}" used="" i
  for i in $(seq 1 "${GPU_CLEAN_WAIT_S:-15}"); do
    used="$(timeout -k 1 3 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null \
      | tr -d ' ' | sort -n | tail -n 1 || true)"
    if [ -z "${used}" ] || [ "${used}" -le "${thr}" ] 2>/dev/null; then
      echo "  [OK] 本节点 GPU 显存已干净 (最大占用 ${used:-0} MiB <= ${thr} MiB)"
      return 0
    fi
    sleep 1
  done
  echo "  [WARN] 清理后最大显存占用仍为 ${used} MiB (阈值 ${thr} MiB)"
}

# CONTENT hash, not `git status` + mtime. Rationale:
#   * `git status --porcelain` reports a checkout dirty for reasons that do not change a single byte of
#     compilable source (line-ending normalisation on a CRLF checkout, docs/patch churn), which used to
#     trigger a 40-90 min full NVCC rebuild after a trivial `git pull`.
#   * `git rev-parse HEAD:vcomm_nccl` misses uncommitted-but-real source edits.
# Hashing the actual .cc/.h/.cu bytes captures exactly what the compiler consumes.
# NOTE: keep this at top level. It used to be nested inside compute_nccl_tree_stamp(), so
# ensure_node_built_and_loaded() could call it before that outer function ever ran
# (`_vcomm_content_hash: command not found`).
_vcomm_content_hash() {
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

compute_nccl_tree_stamp() {
  # Hash actual source bytes; see the note above for why git status/mtime are avoided.
  echo "nccl=$(_vcomm_content_hash "${REPO_ROOT}/vcomm_nccl/src")_pool=$(_vcomm_content_hash "${REPO_ROOT}/vcomm_pool/src" "${REPO_ROOT}/vcomm_pool/include")_hook=$(_vcomm_content_hash "${REPO_ROOT}/python/vcomm/csrc")"
}

ensure_unique_hostname() {
  local my_ip="$1"
  if [ "${VCOMM_UNIQUE_HOSTNAME:-1}" = "0" ]; then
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
    if "${cc_bin}" -x c -shared -fPIC -O2 -o "${so}.tmp.$$" "${src}" -ldl; then
      mv -f "${so}.tmp.$$" "${so}"
      printf '%s\n' "${_shim_hash}" > "${_shim_stamp}"
    else
      rm -f "${so}.tmp.$$" 2>/dev/null || true
    fi
  fi
  export VCOMM_HOSTNAME_OVERRIDE="${VCOMM_HOSTNAME_OVERRIDE:-${real_host}-${my_ip//./-}}"
  case ":${LD_PRELOAD:-}:" in
    *":${so}:"*) ;;
    *) [ -f "${so}" ] && export LD_PRELOAD="${so}${LD_PRELOAD:+:${LD_PRELOAD}}" ;;
  esac
  echo ">>> [HOSTNAME] 本节点唯一主机名: ${VCOMM_HOSTNAME_OVERRIDE} (LD_PRELOAD=${so})"
}

ensure_node_built_and_loaded() {
  local node_tag="${1:-0}"
  local force_rebuild="${2:-${FORCE_REBUILD:-0}}"
  local vcomm_prefix="${PREFIX_DIR:-${VCOMM_HOME:-/opt/vcomm}}"
  local env_file="/etc/profile.d/vcomm.sh"
  mkdir -p "${vcomm_prefix}/lib" "${vcomm_prefix}/python/vcomm/lib" "${vcomm_prefix}/python/vcomm"

  local stamp_file="${vcomm_prefix}/.vcomm_nccl_tree_stamp"
  local cur_stamp old_stamp=""
  cur_stamp="$(compute_nccl_tree_stamp)"
  [ -f "${stamp_file}" ] && old_stamp="$(cat "${stamp_file}" 2>/dev/null || true)"
  local cur_nccl_only="${cur_stamp%%_pool=*}"
  local old_nccl_only="${old_stamp%%_pool=*}"
  local pool_hdr_stamp="${vcomm_prefix}/.build_stamps/pool_hdr.sha256"
  local pool_hdr_cur
  pool_hdr_cur="$(_vcomm_content_hash "${REPO_ROOT}/vcomm_pool/include")"
  mkdir -p "${vcomm_prefix}/.build_stamps"
  [ -f "${pool_hdr_stamp}" ] || printf '%s\n' "${pool_hdr_cur}" > "${pool_hdr_stamp}"

  local need_full_nccl=0
  if [ "${force_rebuild}" = "1" ] || \
     [ ! -f "${vcomm_prefix}/lib/libnccl.so.2.32.7" ] || \
     { [ -n "${old_nccl_only}" ] && [ "${cur_nccl_only}" != "${old_nccl_only}" ]; } || \
     [ "$(cat "${pool_hdr_stamp}" 2>/dev/null || echo none)" != "${pool_hdr_cur}" ]; then
    need_full_nccl=1
  fi

  if [ "${need_full_nccl}" = "1" ]; then
    echo ">>> [BUILD] 编译安装完整 VComm (vcomm_nccl + vcomm_pool + python/vcomm + Slime) ..."
    PREFIX_DIR="${vcomm_prefix}" bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime --node-rank="${node_tag}" --prefix="${vcomm_prefix}"
    echo "${cur_stamp}" > "${stamp_file}"
  else
    local cur_cuda="${CUDA_HOME:-/usr/local/cuda}"
    if [ ! -d "${cur_cuda}/include" ]; then
      for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
        if [ -d "${cand}/include" ]; then cur_cuda="${cand}"; break; fi
      done
    fi

    local pool_hash_file="${vcomm_prefix}/.build_stamps/pool.sha256"
    local pool_hash_cur=""
    pool_hash_cur="$(_vcomm_content_hash "${REPO_ROOT}/vcomm_pool/src" "${REPO_ROOT}/vcomm_pool/include")"
    if [ "${force_rebuild}" = "pool" ] || \
       [ ! -f "${vcomm_prefix}/lib/libvcomm_pool.so" ] || \
       [ "$(cat "${pool_hash_file}" 2>/dev/null || echo none)" != "${pool_hash_cur}" ]; then
      echo ">>> [FAST-BUILD] 检测到 vcomm_pool 源码更新，重编 libvcomm_pool.so ..."
      make -C "${REPO_ROOT}/vcomm_pool" clean CUDA_HOME="${cur_cuda}" >/dev/null 2>&1 || true
      make -C "${REPO_ROOT}/vcomm_pool" -j 4 build/libvcomm_pool.so CUDA_HOME="${cur_cuda}"
      cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${vcomm_prefix}/lib/libvcomm_pool.so"
      cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${vcomm_prefix}/python/vcomm/lib/libvcomm_pool.so"
      mkdir -p "${vcomm_prefix}/.build_stamps" && printf '%s\n' "${pool_hash_cur}" > "${pool_hash_file}"
      local py_nccl_dir
      py_nccl_dir="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
      if [ -n "${py_nccl_dir}" ] && [ -d "${py_nccl_dir}" ]; then
        cp -f --remove-destination "${REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so" "${py_nccl_dir}/libvcomm_pool.so"
      fi
    fi

    local hook_hash_file="${vcomm_prefix}/.build_stamps/pyhook.sha256"
    local hook_hash_cur=""
    hook_hash_cur="$(_vcomm_content_hash "${REPO_ROOT}/python/vcomm/csrc")"
    if [ ! -f "${vcomm_prefix}/lib/libvcomm_pg_hook.so" ] || \
       [ "$(cat "${hook_hash_file}" 2>/dev/null || echo none)" != "${hook_hash_cur}" ]; then
      echo ">>> [FAST-BUILD] 检测到 python/vcomm C++ hook 更新，重编 libvcomm_pg_hook.so + libvcomm_symm_ep.so ..."
      mkdir -p "${REPO_ROOT}/python/vcomm/lib"
      make -C "${REPO_ROOT}/python/vcomm" clean CUDA_HOME="${cur_cuda}" >/dev/null 2>&1 || true
      make -C "${REPO_ROOT}/python/vcomm" -j 2 all CUDA_HOME="${cur_cuda}" NCCL_HOME="${vcomm_prefix}" VCOMM_POOL_DIR="${REPO_ROOT}/vcomm_pool" EXTRA_LDFLAGS="-L${vcomm_prefix}/lib"
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" "${vcomm_prefix}/lib/libvcomm_pg_hook.so"
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so" "${vcomm_prefix}/python/vcomm/lib/libvcomm_pg_hook.so"
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" "${vcomm_prefix}/lib/libvcomm_symm_ep.so" 2>/dev/null || true
      cp -f --remove-destination "${REPO_ROOT}/python/vcomm/lib/libvcomm_symm_ep.so" "${vcomm_prefix}/python/vcomm/lib/libvcomm_symm_ep.so" 2>/dev/null || true
      mkdir -p "${vcomm_prefix}/.build_stamps" && printf '%s\n' "${hook_hash_cur}" > "${hook_hash_file}"
    fi

    echo "${cur_stamp}" > "${stamp_file}"
  fi

  # Always sync Python modules, benchmarks, scripts, and hostname shim
  local cc_bin
  cc_bin="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
  if [ ! -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so" ] || \
     [ "${SCRIPT_DIR}/vcomm_hostname_shim.c" -nt "${vcomm_prefix}/lib/libvcomm_hostname_shim.so" ]; then
    "${cc_bin}" -x c -shared -fPIC -O2 -o "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${SCRIPT_DIR}/vcomm_hostname_shim.c" -ldl
    mv -f "${vcomm_prefix}/lib/libvcomm_hostname_shim.so.tmp.$$" "${vcomm_prefix}/lib/libvcomm_hostname_shim.so"
  fi
  mkdir -p "${vcomm_prefix}/benchmarks/h20_32gpu" "${vcomm_prefix}/scripts/h20_32gpu"
  cp -f "${REPO_ROOT}/python/vcomm/"*.py "${vcomm_prefix}/python/vcomm/" 2>/dev/null || true
  cp -f "${REPO_ROOT}/benchmarks/"*.py "${vcomm_prefix}/benchmarks/" 2>/dev/null || true
  cp -f "${REPO_ROOT}/benchmarks/h20_32gpu/"*.py "${vcomm_prefix}/benchmarks/h20_32gpu/" 2>/dev/null || true
  cp -f "${REPO_ROOT}/scripts/h20_32gpu/"*.sh "${REPO_ROOT}/scripts/h20_32gpu/"*.py "${vcomm_prefix}/scripts/h20_32gpu/" 2>/dev/null || true

  # Ensure Upstream NVIDIA NCCL 2.32.7 clean baseline is compiled once
  if [ "${AUTO_BUILD_UPSTREAM:-1}" = "1" ] && [ ! -f /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 ]; then
    echo ">>> [BASELINE] 编译纯净 Upstream NCCL 2.32.7 对照基线 (一次性 ~45s) ..."
    GPU_ARCH=sm_90 bash "${SCRIPT_DIR}/build_optional_baselines.sh" --upstream-only
  fi

  # Ensure THUDM/slime is registered
  local slime_rpg
  slime_rpg="$(find "${SLIME_DIR:-/nonexistent}" /root /sgl-workspace /opt /workspace /tmp -maxdepth 4 -path "*/slime/utils/reloadable_process_group.py" 2>/dev/null | head -n 1 || true)"
  if [ -n "${slime_rpg}" ]; then
    local slime_root py_site
    slime_root="$(cd "$(dirname "${slime_rpg}")/../.." && pwd)"
    py_site="$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
    if [ -d "${py_site}" ] && [ -w "${py_site}" ]; then
      echo "${slime_root}" > "${py_site}/00_slime.pth"
    fi
  fi

  if [ "${vcomm_prefix}" != "/opt/vcomm" ] || [ ! -f "${env_file}" ]; then
    [ -f "${vcomm_prefix}/env.sh" ] && env_file="${vcomm_prefix}/env.sh"
  fi
  if [ -f "${env_file}" ]; then
    # shellcheck source=/dev/null
    source "${env_file}"
  fi
  ulimit -l unlimited 2>/dev/null || true
  ulimit -n 65536 2>/dev/null || true

  VCOMM_REQUIRE_DEEPEP_V2="${VCOMM_REQUIRE_DEEPEP_V2:-1}" PREFIX_DIR="${vcomm_prefix}" EP_NCCL_ROOT_DIR="${vcomm_prefix}" \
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
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-${sock_if}}"
  export GLOO_SOCKET_IFNAME="${GLOO_SOCKET_IFNAME:-${sock_if}}"
  export NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-${det_gid}}"
  export NCCL_IB_TC=160
  export NCCL_IB_QPS_PER_CONNECTION=4
  export NVSHMEM_IB_GID_INDEX="${NVSHMEM_IB_GID_INDEX:-${det_gid}}"
  export NVSHMEM_IB_ENABLE_IBGDA=1
  export NVSHMEM_IB_TRAFFIC_CLASS=160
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

run_ray_preflight_all_nodes() {
  local ray_addr="$1"
  local num_nodes="$2"
  local sync_git="${SYNC_GIT:-0}"
  local force_rebuild="${FORCE_REBUILD:-0}"
  echo ">>> [PREFLIGHT] 并行校验全部 ${num_nodes} 台节点的最新编译产物与 Upstream NCCL 2.32.7 ..."
  env -u LD_PRELOAD VCOMM_AUTOLOAD=0 python3 - "${ray_addr}" "${REPO_ROOT}" "${sync_git}" "${force_rebuild}" <<'PY'
import os, subprocess, sys, ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

ray_addr, repo_root, sync_git, force_rebuild = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
ray.init(address=ray_addr, ignore_reinit_error=True)
alive_nodes = sorted(
    [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0],
    key=lambda x: x.get("NodeManagerAddress", ""),
)

@ray.remote(num_cpus=1)
def _prep_node(repo: str, do_git: str, force_rb: str) -> str:
    import signal
    ip = ray.util.get_node_ip_address()
    env = dict(os.environ)
    env["VCOMM_KEEP_RAY"] = "1"
    env["VCOMM_AUTOLOAD"] = "0"

    # Lockless cleanup of any interrupted suite wrapper (`bash -> timeout -> torchrun`)
    pgid_file = "/tmp/vcomm_active_suite.pgid"
    if os.path.isfile(pgid_file):
        try:
            old_pgid = int(open(pgid_file, "r").read().strip())
            if old_pgid > 1:
                os.killpg(old_pgid, signal.SIGKILL)
        except Exception:
            pass
        try:
            os.remove(pgid_file)
        except Exception:
            pass
    proc_info = {}
    for ent in os.listdir("/proc"):
        if not ent.isdigit():
            continue
        pid = int(ent)
        try:
            comm = open(f"/proc/{pid}/comm", "rb").read().decode("utf-8", "ignore").strip()
            st = open(f"/proc/{pid}/stat", "rb").read().decode("utf-8", "ignore")
            ppid = int(st.rsplit(")", 1)[1].strip().split()[1])
            proc_info[pid] = (comm, ppid)
        except Exception:
            pass
    my_anc = {1, os.getpid()}
    cur_p = os.getpid()
    for _ in range(32):
        my_anc.add(cur_p)
        if cur_p not in proc_info:
            break
        cur_p = proc_info[cur_p][1]
    for pid, (comm, ppid) in list(proc_info.items()):
        if pid in my_anc:
            continue
        if comm in ("timeout", "torchrun"):
            p_comm, p_ppid = proc_info.get(ppid, ("", 0))
            if p_comm == "bash" and ppid not in my_anc and ppid > 1:
                try:
                    os.kill(ppid, signal.SIGKILL)
                except Exception:
                    pass
            try:
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass

    if do_git == "1":
        git_cmd = (
            "(git fetch origin main || git fetch https://github.com/ziqianliu423/VComm.git main:refs/remotes/origin/main) "
            "&& git reset --hard origin/main"
        )
        subprocess.check_call(["bash", "-lc", git_cmd], cwd=repo, env=env)

    env["VCOMM_REPO_DIR"] = repo
    env["VCOMM_FORCE_RB"] = force_rb
    prep_cmd = r"""
set -euo pipefail
cd "$VCOMM_REPO_DIR"
bash scripts/h20_32gpu/clean_gpu.sh --keep-ray >/dev/null 2>&1 || true
rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true
CUDA_H="${CUDA_HOME:-/usr/local/cuda}"
[ -d "$CUDA_H/include" ] || for c in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do [ -d "$c/include" ] && CUDA_H="$c" && break; done
CC_BIN="$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)"
mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm
if [ ! -f /opt/vcomm/lib/libvcomm_hostname_shim.so ] || [ scripts/h20_32gpu/vcomm_hostname_shim.c -nt /opt/vcomm/lib/libvcomm_hostname_shim.so ]; then
  "$CC_BIN" -x c -shared -fPIC -O2 -o /opt/vcomm/lib/libvcomm_hostname_shim.so.tmp.$$ scripts/h20_32gpu/vcomm_hostname_shim.c -ldl
  mv -f /opt/vcomm/lib/libvcomm_hostname_shim.so.tmp.$$ /opt/vcomm/lib/libvcomm_hostname_shim.so
fi
# CONTENT-hash gates (never mtime). A `git pull` / CRLF checkout rewrites mtimes on every node and used to
# force a 40-90 min NVCC rebuild per node; hashing the bytes the compiler actually reads is mtime-proof.
vhash() {
  for q in "$@"; do
    if [ -d "$q" ]; then
      find "$q" -type f \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.c' -o -name '*.cu' \) \
        -print0 2>/dev/null | LC_ALL=C sort -z | while IFS= read -r -d '' f; do
          printf 'PATH %s\n' "${f#./}"; tr -d '\r' < "$f" 2>/dev/null || true
        done
    elif [ -f "$q" ]; then
      printf 'PATH %s\n' "${q#./}"; tr -d '\r' < "$q" 2>/dev/null || true
    fi
  done | sha256sum | awk '{print $1}'
}
S=/opt/vcomm/.build_stamps
mkdir -p "$S"
H_NCCL="$(vhash vcomm_nccl/src)"
H_POOL_HDR="$(vhash vcomm_pool/include)"
H_POOL="$(vhash vcomm_pool/src vcomm_pool/include)"
H_HOOK="$(vhash python/vcomm/csrc)"
[ -f "$S/pool_hdr.sha256" ] || printf '%s\n' "$H_POOL_HDR" > "$S/pool_hdr.sha256"
NEED_FULL=0
if [ "${VCOMM_FORCE_RB:-0}" = "1" ]; then NEED_FULL=1; fi
if [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then NEED_FULL=1; fi
if [ "$(cat "$S/nccl.sha256" 2>/dev/null || echo none)" != "$H_NCCL" ]; then NEED_FULL=1; fi
if [ "$(cat "$S/pool_hdr.sha256" 2>/dev/null || echo none)" != "$H_POOL_HDR" ]; then NEED_FULL=1; fi
if [ "$(cat "$S/hook.sha256" 2>/dev/null || echo none)" != "$H_HOOK" ]; then NEED_FULL=1; fi
if [ "$NEED_FULL" = "1" ]; then
  echo ">>> [PREFLIGHT] C++ content changed or artifacts missing -> full build (obj cache kept)"
  SKIP_BASHRC=1 CLEAN_BUILD_OBJS=0 bash scripts/h20_32gpu/setup_tencent_h20_node.sh --no-slime --prefix=/opt/vcomm
  printf '%s\n' "$H_NCCL" > "$S/nccl.sha256"
  printf '%s\n' "$H_POOL_HDR" > "$S/pool_hdr.sha256"
  printf '%s\n' "$H_POOL" > "$S/pool.sha256"
  printf '%s\n' "$H_HOOK" > "$S/hook.sha256"
else
  echo ">>> [PREFLIGHT] C++ content unchanged -> skip compile, restage Python/scripts only"
fi
if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
   [ "$(cat "$S/pool.sha256" 2>/dev/null || echo none)" != "$H_POOL" ]; then
  echo ">>> [PREFLIGHT] Fast-rebuilding libvcomm_pool.so (~1.5s, 0 NVCC files) ..."
  make -C vcomm_pool -j 4 build/libvcomm_pool.so CUDA_HOME="$CUDA_H"
  cp -f --remove-destination vcomm_pool/build/libvcomm_pool.so /opt/vcomm/lib/libvcomm_pool.so
  cp -f --remove-destination vcomm_pool/build/libvcomm_pool.so /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
  PY_NCCL_DIR="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
  [ -n "$PY_NCCL_DIR" ] && [ -d "$PY_NCCL_DIR" ] && cp -f --remove-destination vcomm_pool/build/libvcomm_pool.so "$PY_NCCL_DIR/libvcomm_pool.so" || true
  printf '%s\n' "$H_POOL" > "$S/pool.sha256"
fi
if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
   [ "$(cat "$S/hook.sha256" 2>/dev/null || echo none)" != "$H_HOOK" ]; then
  mkdir -p python/vcomm/lib
  make -C python/vcomm clean CUDA_HOME="$CUDA_H" >/dev/null 2>&1 || true
  make -C python/vcomm -j 2 all CUDA_HOME="$CUDA_H" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR="$PWD/vcomm_pool" EXTRA_LDFLAGS="-L/opt/vcomm/lib"
  cp -f --remove-destination python/vcomm/lib/libvcomm_pg_hook.so /opt/vcomm/lib/libvcomm_pg_hook.so
  cp -f --remove-destination python/vcomm/lib/libvcomm_pg_hook.so /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
  cp -f --remove-destination python/vcomm/lib/libvcomm_symm_ep.so /opt/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
  cp -f --remove-destination python/vcomm/lib/libvcomm_symm_ep.so /opt/vcomm/python/vcomm/lib/libvcomm_symm_ep.so 2>/dev/null || true
fi
cp -f python/vcomm/*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
if [ ! -f /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 ]; then
  GPU_ARCH=sm_90 bash scripts/h20_32gpu/build_optional_baselines.sh --upstream-only
fi
VCOMM_REQUIRE_DEEPEP_V2=1 PREFIX_DIR=/opt/vcomm EP_NCCL_ROOT_DIR=/opt/vcomm \
  bash scripts/h20_32gpu/ensure_runtime_deps.sh
"""
    subprocess.check_call(["bash", "-lc", prep_cmd], cwd=repo, env=env)
    head = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=repo, text=True).strip()
    up_ok = os.path.isfile("/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7")
    return f"{ip}(git={head}, upstream={'ok' if up_ok else 'missing'}, deepep_v2=ok)"

futs = [
    _prep_node.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=n["NodeID"], soft=False)).remote(
        repo_root, sync_git, force_rebuild
    )
    for n in alive_nodes
]
results = ray.get(futs)
print("  [PREFLIGHT OK] " + " | ".join(results), flush=True)
PY
}

# Launch a multi-node `torchrun` bash script across ALL Ray GPU nodes simultaneously:
#   Usage: dispatch_ray_torchrun <suite_label> <master_ip> <ray_port> <num_nodes> <gpus_per_node> <out_dir> <script_rel_path> <mode_prefix_or_empty> [extra_args...]
#   If <mode_prefix_or_empty> is "--torchrun", invokes:
#     bash <script_rel_path> --torchrun <num_nodes> <node_rank> <master_ip> [extra_args...]
#   Otherwise ("POS"), invokes:
#     bash <script_rel_path> <num_nodes> <node_rank> <master_ip> [extra_args...]
dispatch_ray_torchrun() {
  local suite_lbl="$1"
  local master_ip="$2"
  local ray_port="$3"
  local num_nodes="$4"
  local gpus_per_node="$5"
  local out_dir="$6"
  local script_rel="$7"
  local mode_prefix="$8"
  shift 8 || true

  env -u LD_PRELOAD VCOMM_AUTOLOAD=0 python3 - "${suite_lbl}" "${master_ip}" "${ray_port}" "${num_nodes}" "${gpus_per_node}" "${out_dir}" "${REPO_ROOT}" "${script_rel}" "${mode_prefix}" "$@" <<'PY'
import os, socket, subprocess, sys, ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

suite_lbl = sys.argv[1]
master_ip = sys.argv[2]
ray_port = sys.argv[3]
num_nodes = int(sys.argv[4])
gpus_per_node = int(sys.argv[5])
out_dir = sys.argv[6]
repo_root = sys.argv[7]
script_rel = sys.argv[8]
mode_prefix = sys.argv[9]
extra_args = sys.argv[10:]

ray.init(address=f"{master_ip}:{ray_port}", ignore_reinit_error=True)
alive_nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]
master_nodes = [n for n in alive_nodes if n.get("NodeManagerAddress") == master_ip]
worker_nodes = sorted(
    [n for n in alive_nodes if n.get("NodeManagerAddress") != master_ip],
    key=lambda x: x.get("NodeManagerAddress", ""),
)

if len(worker_nodes) < num_nodes - 1:
    raise RuntimeError(
        f"[{suite_lbl}] Need {num_nodes - 1} remote Ray GPU worker nodes, found {len(worker_nodes)} "
        f"(alive IPs: {[n.get('NodeManagerAddress') for n in alive_nodes]})"
    )
worker_nodes = worker_nodes[: num_nodes - 1]

def _build_cmd(node_rank: int):
    cmd = ["bash", os.path.join(repo_root, script_rel)]
    if mode_prefix == "--torchrun":
        cmd += ["--torchrun", str(num_nodes), str(node_rank), master_ip]
    else:
        cmd += [str(num_nodes), str(node_rank), master_ip]
    cmd += extra_args
    return cmd

FORWARD_ENV_KEYS = (
    "ABLATION_CONFIGS",
    "ABLATION_TIMEOUT",
    "BENCH_TIMEOUT",
    "AMEM_TIMEOUT",
    "VCOMM_TIMEOUT",
    "ITERS",
    "BASE_ITERS",
    "BASE_PORT",
    "DEEPEP_NVL_MB",
    "DEEPEP_RDMA_MB",
    "DEEPEP_BACKEND",
    "BENCH_EP_MODE",
    "BENCH_ROUNDS",
    "BENCH_NVLS_ENABLE",
    "RUN_DEEPEP_V2",
    "SKIP_NCCL",
    "SKIP_DEEPEP",
    "EP_NUM_SMS",
    "EP_V1_NUM_SMS",
    "EP_V1_QPS_PER_RANK",
    "VCOMM_V1_NIC_MODE",
    "VCOMM_V1_PER_RANK_NIC",
    "EP_TOKENS",
    "SIZES_MB",
    "TRIALS",
    "WARMUP",
    "HIDDEN",
    "EXPERTS",
    "TOPK",
    "NCCL_CHANNELS",
    "NVLS_ENABLE",
    "NCCL_NVLS_ENABLE",
    "NCCL_PXN_DISABLE",
    "NCCL_CROSS_NIC",
    "RDMA_GROUPS",
    "SYSTEMS",
    "INCLUDE_AMEM",
    "VCOMM_GROUPS",
    "K_LIST",
    "VARIANTS",
    "ITERS",
    "RESET_K",
    "SLEEP_ALLOC_MB",
    "K_TIMEOUT",
    "STEPS",
    "E2E_STEPS",
    "E2E_SCHEMES",
    "UPSTREAM_SAMPLES",
    "SWITCH_SAMPLES",
    "STEADY_SECONDS",
    "EP_HEAP_MB",
    "AUDIT_TIMEOUT",
    "FENCE_TRIALS",
    "FENCE_HEAP_MB",
    "FENCE_PORT",
)
fwd_env = {k: os.environ[k] for k in FORWARD_ENV_KEYS if k in os.environ}

@ray.remote(num_cpus=1)
def _run_remote_rank(node_rank: int, cmd: list, log_path: str, gpus_n: int, vcomm_out: str, extra_env: dict) -> dict:
    import signal
    ip = ray.util.get_node_ip_address()
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    env = dict(os.environ)
    env.update(extra_env)
    # Critical: num_cpus=1 Ray tasks default to CUDA_VISIBLE_DEVICES=""; restore all local GPUs!
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpus_n))
    env["GPUS_PER_NODE"] = str(gpus_n)
    env["VCOMM_KEEP_RAY"] = "1"
    env["VCOMM_OUT_DIR"] = vcomm_out
    real_h = socket.gethostname().split(".")[0] or "node"
    env["VCOMM_HOSTNAME_OVERRIDE"] = f"{real_h}-node{node_rank}"
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.Popen(
            cmd, cwd=repo_root, env=env, stdout=lf, stderr=subprocess.STDOUT, text=True, start_new_session=True
        )
        try:
            with open("/tmp/vcomm_active_suite.pgid", "w", encoding="utf-8") as pf:
                pf.write(str(p.pid))
        except Exception:
            pass
        try:
            rc = p.wait()
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except Exception:
                pass
    tail = ""
    if rc != 0 and os.path.isfile(log_path):
        with open(log_path, "r", encoding="utf-8", errors="ignore") as rf:
            tail = "".join(rf.readlines()[-30:])
    return {"node_rank": node_rank, "ip": ip, "rc": rc, "log": log_path, "tail": tail}

worker_futs = []
for idx, wn in enumerate(worker_nodes, start=1):
    w_cmd = _build_cmd(idx)
    w_log = os.path.join(out_dir, "logs", f"{suite_lbl}_worker_node{idx}.log")
    print(f"  [Ray Dispatch] NodeRank={idx} -> {wn.get('NodeManagerAddress')} (log: {w_log})", flush=True)
    worker_futs.append(
        _run_remote_rank.options(
            scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=wn["NodeID"], soft=False)
        ).remote(idx, w_cmd, w_log, gpus_per_node, out_dir, fwd_env)
    )

m_cmd = _build_cmd(0)
m_env = dict(os.environ)
m_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpus_per_node))
m_env["GPUS_PER_NODE"] = str(gpus_per_node)
m_env["VCOMM_KEEP_RAY"] = "1"
m_env["VCOMM_OUT_DIR"] = out_dir
real_h0 = socket.gethostname().split(".")[0] or "node"
m_env["VCOMM_HOSTNAME_OVERRIDE"] = f"{real_h0}-node0"

print(f"  [Master NodeRank=0] Running live: {' '.join(m_cmd)}", flush=True)
m_proc = subprocess.Popen(m_cmd, cwd=repo_root, env=m_env)
m_rc = m_proc.wait()
w_res = ray.get(worker_futs)

failed = []
if m_rc != 0:
    failed.append(f"NodeRank=0(master, rc={m_rc})")
for r in w_res:
    if r["rc"] != 0:
        failed.append(f"NodeRank={r['node_rank']}({r['ip']}, rc={r['rc']})")
        print(f"\n  [ERROR] Worker NodeRank={r['node_rank']} ({r['ip']}) tail ({r['log']}):\n{r['tail']}", flush=True)

if failed:
    print(f"  [FAIL] [{suite_lbl}] FAILED on: {', '.join(failed)}", flush=True)
    ray.shutdown()
    os._exit(1)
print(f"  [OK] Suite '{suite_lbl}' completed cleanly across all {num_nodes} nodes!", flush=True)
ray.shutdown()
os._exit(0)
PY
}

dispatch_ray_kscale() {
  local master_ip="$1"
  local ray_port="$2"
  local num_nodes="$3"
  local gpus_per_node="$4"
  local out_dir="$5"
  local k_list="${K_LIST:-1,2,4,8}"

  python3 - "${master_ip}" "${ray_port}" "${num_nodes}" "${gpus_per_node}" "${out_dir}" "${REPO_ROOT}" "${k_list}" <<'PY'
import os, socket, subprocess, sys, ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

master_ip, ray_port = sys.argv[1], sys.argv[2]
num_nodes, gpus_per_node = int(sys.argv[3]), int(sys.argv[4])
out_dir, repo_root, k_list = sys.argv[5], sys.argv[6], sys.argv[7]
ctrl_port = int(os.environ.get("MASTER_CTRL_PORT", "29605"))

ray.init(address=f"{master_ip}:{ray_port}", ignore_reinit_error=True)
alive_nodes = [n for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]
worker_nodes = sorted(
    [n for n in alive_nodes if n.get("NodeManagerAddress") != master_ip],
    key=lambda x: x.get("NodeManagerAddress", ""),
)[: max(0, num_nodes - 1)]

@ray.remote(num_cpus=1)
def _temp_zssh_worker(node_rank: int, mip: str, cport: int, gpus_n: int) -> int:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpus_n))
    env["VCOMM_KEEP_RAY"] = "1"
    real_h = socket.gethostname().split(".")[0] or "node"
    env["VCOMM_HOSTNAME_OVERRIDE"] = f"{real_h}-node{node_rank}"
    cmd = [
        "python3",
        os.path.join(repo_root, "scripts/h20_32gpu/zero_ssh_coordinator.py"),
        "worker",
        "--master-ip", mip,
        "--ctrl-port", str(cport),
        "--node-rank", str(node_rank),
    ]
    return subprocess.call(cmd, cwd=repo_root, env=env)

futs = [
    _temp_zssh_worker.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(node_id=wn["NodeID"], soft=False)
    ).remote(idx, master_ip, ctrl_port, gpus_per_node)
    for idx, wn in enumerate(worker_nodes, start=1)
]

m_env = dict(os.environ)
m_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(gpus_per_node))
m_env["VCOMM_KEEP_RAY"] = "1"
m_cmd = [
    "python3",
    os.path.join(repo_root, "scripts/h20_32gpu/run_vcomm_resume_breakdown.py"),
    "--master-ip", master_ip,
    "--ctrl-port", str(ctrl_port),
    "--num-nodes", str(num_nodes),
    "--gpus-per-node", str(gpus_per_node),
    "--k-list", k_list,
    "--out-dir", out_dir,
]
rc = subprocess.call(m_cmd, cwd=repo_root, env=m_env)
ray.get(futs)
if rc != 0:
    sys.exit(rc)
PY
}

case "${CMD}" in
  setup)
    shift || true
    FORCE_RB="${FORCE_REBUILD:-0}"
    PASSTHRU=()
    for sarg in "$@"; do
      case "${sarg}" in
        --force-rebuild) FORCE_RB="1" ;;
        --prefix=*)      export PREFIX_DIR="${sarg#*=}"; PASSTHRU+=("${sarg}") ;;
        *)               PASSTHRU+=("${sarg}") ;;
      esac
    done
    safe_stop_ray
    clean_gpu_procs ""
    if [ "${FORCE_RB}" = "1" ]; then
      bash "${SCRIPT_DIR}/setup_tencent_h20_node.sh" --with-slime ${PASSTHRU[@]+"${PASSTHRU[@]}"}
      compute_nccl_tree_stamp > "${PREFIX_DIR:-/opt/vcomm}/.vcomm_nccl_tree_stamp"
    fi
    ensure_node_built_and_loaded "0" "0"
    echo ""
    echo "========================================================================"
    echo ">>> [SETUP OK] 本节点优化后的 VComm + DeepEP + Upstream NCCL 2.32.7 + Slime 已就绪！"
    echo ">>> 4台机器均执行完 setup 后："
    echo ">>>   1) 主节点 (Node 0) 运行: bash scripts/h20_32gpu/run_32gpu_all.sh master all"
    echo ">>>   2) 从节点 (Node 1..3) 粘贴主节点输出的 worker 命令即可！"
    echo "========================================================================"
    ;;

  export)
    NUM_NODES="${NUM_NODES:-4}"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(detect_gpu_count)}"
    WORLD_SIZE=$(( NUM_NODES * GPUS_PER_NODE ))
    OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
    FG_JSON_DIR="${OUT_DIR}/logs/amem_vs_vcomm/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
    if [ -d "${FG_JSON_DIR}" ]; then
      echo ">>> [EXPORT] 导出已完成的 4groups JSON 结果 (${FG_JSON_DIR}) ..."
      VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_amem_vs_vcomm.py" \
        --num-nodes "${NUM_NODES}" \
        --gpus-per-node "${GPUS_PER_NODE}" \
        --systems "${SYSTEMS:-Upstream_NCCL_232,VComm}" \
        --groups "all" \
        --out-dir "${OUT_DIR}" \
        --summarize-json-dir "${FG_JSON_DIR}"
    fi
    AB_JSON_DIR="${OUT_DIR}/logs/vcomm_ablation/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
    if [ -d "${AB_JSON_DIR}" ]; then
      echo ">>> [EXPORT] 导出已完成的 ablation JSON 结果 (${AB_JSON_DIR}) ..."
      VCOMM_AUTOLOAD=0 python3 "${SCRIPT_DIR}/run_vcomm_ablation.py" \
        --num-nodes "${NUM_NODES}" \
        --gpus-per-node "${GPUS_PER_NODE}" \
        --out-dir "${OUT_DIR}" \
        --summarize-json-dir "${AB_JSON_DIR}" || true
    fi
    NK_JSON_DIR="${OUT_DIR}/logs/nccl_k_scaling/torchrun_${NUM_NODES}n${WORLD_SIZE}g"
    if [ -d "${NK_JSON_DIR}" ]; then
      echo ">>> [EXPORT] 导出已完成的 nccl_k (K=1,2,4,8,16) JSON 结果 (${NK_JSON_DIR}) ..."
      VCOMM_AUTOLOAD=0 python3 "${REPO_ROOT}/benchmarks/h20_32gpu/eval_nccl_k_scaling.py" \
        --num-nodes "${NUM_NODES}" \
        --gpus-per-node "${GPUS_PER_NODE}" \
        --out-dir "${OUT_DIR}" \
        --summarize-json-dir "${NK_JSON_DIR}" || true
    fi
    ;;

  stop)
    safe_stop_ray
    ;;

  install_v2)
    VCOMM_PREFIX_CUR="${PREFIX_DIR:-${VCOMM_HOME:-/opt/vcomm}}"
    echo ">>> [INSTALL-V2] 正在本节点自动编译并验收双模 DeepEP (V1 Buffer + V2 ElasticBuffer/EPBuffer) ..."
    VCOMM_REQUIRE_DEEPEP_V2=1 PREFIX_DIR="${VCOMM_PREFIX_CUR}" EP_NCCL_ROOT_DIR="${VCOMM_PREFIX_CUR}" \
      bash "${SCRIPT_DIR}/ensure_runtime_deps.sh"
    ;;

  clean)
    safe_stop_ray
    clean_gpu_procs ""
    ;;

  worker)
    MASTER_IP="${2:?用法: bash scripts/h20_32gpu/run_32gpu_all.sh worker <MASTER_IP>}"
    RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="$(detect_local_ip)"
    if [ "${MY_IP}" = "${MASTER_IP}" ]; then
      echo ">>> [SKIP-SELF] 当前节点 (${MY_IP}) 就是 Ray Master 主节点！已自动拦截 worker 命令，防止误杀本机 Ray Head (gcs_server)。"
      echo ">>> 请去另外 3 台非 ${MASTER_IP} 的机器上粘贴执行该 worker 命令。"
      exit 0
    fi
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(detect_gpu_count)}"

    safe_stop_ray
    clean_gpu_procs ""
    ensure_node_built_and_loaded "1" "${FORCE_REBUILD:-0}"
    export_cluster_env "${MY_IP}" "${SOCK_IF}"
    AGENT_LISTEN_PORT="$(pick_free_port "${RAY_AGENT_LISTEN_PORT:-52365}" "${MY_IP}")"
    RAY_TMP_DIR="/tmp/rv_${RAY_PORT}_$(date +%M%S)"
    mkdir -p "${RAY_TMP_DIR}"

    echo ">>> [WORKER] 节点 ${MY_IP} (${GPUS_PER_NODE} GPUs, IF=${NCCL_SOCKET_IFNAME}, HCA=${NCCL_IB_HCA:-auto}) 正在加入 Ray 主节点 ${MASTER_IP}:${RAY_PORT} ..."
    env LD_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so" VCOMM_AUTOLOAD=0 RAY_health_check_failure_threshold=60 \
      ray start --address="${MASTER_IP}:${RAY_PORT}" --node-ip-address="${MY_IP}" \
      --num-gpus="${GPUS_PER_NODE}" --object-store-memory="${RAY_OBJECT_STORE_BYTES:-2147483648}" \
      --temp-dir="${RAY_TMP_DIR}" --dashboard-agent-listen-port="${AGENT_LISTEN_PORT}" --disable-usage-stats
    echo "========================================================================"
    echo ">>> [WORKER OK] 从节点 ${MY_IP} 已常驻加入 32卡 Ray 集群！后续主节点跑所有实验均无需再次操作从节点。"
    echo "========================================================================"
    ;;

  master)
    SUITES_RAW="${2:-all}"    # all | 4groups | ablation | dataplane | rl | e2e | kscale (comma-separated supported)
    NUM_NODES="${NUM_NODES:-4}"
    GPUS_PER_NODE="${GPUS_PER_NODE:-$(detect_gpu_count)}"
    EXPECTED_GPUS=$(( NUM_NODES * GPUS_PER_NODE ))
    DEEPEP_BACKEND="${DEEPEP_BACKEND:-auto}"
    REQ_RAY_PORT="${RAY_HEAD_PORT:-6389}"
    MY_IP="${MASTER_IP:-$(detect_local_ip)}"
    SOCK_IF="$(detect_sock_if "${MY_IP}")"
    OUT_DIR="${VCOMM_OUT_DIR:-$(cd "${REPO_ROOT}/.." && pwd)/vcomm_eval_out}"
    mkdir -p "${OUT_DIR}/results" "${OUT_DIR}/logs"

    LIVE_RAY_PORT=""
    if [ "${REUSE_RAY:-0}" = "1" ]; then
      LIVE_RAY_PORT="$(env -u LD_PRELOAD VCOMM_AUTOLOAD=0 python3 - "${MY_IP}" "${REQ_RAY_PORT}" <<'PY' 2>/dev/null || true
import glob, socket, sys
mip, req_p = sys.argv[1], int(sys.argv[2])
cands = [(mip, req_p)]
for pat in ("/tmp/rv_*/ray_current_cluster", "/tmp/ray/ray_current_cluster"):
    for p in sorted(glob.glob(pat), reverse=True):
        try:
            raw = open(p, "r", encoding="utf-8", errors="ignore").read().strip()
            if ":" in raw:
                h, prt = raw.rsplit(":", 1)
                cands.append((h.strip() or mip, int(prt.strip())))
        except Exception:
            pass
for prt in (6389, 6390, 6391, 6379):
    cands.append((mip, prt))
seen = set()
for h, prt in cands:
    if (h, prt) in seen:
        continue
    seen.add((h, prt))
    try:
        with socket.create_connection((h, prt), timeout=0.8):
            print(prt)
            sys.exit(0)
    except OSError:
        pass
PY
)"
      if [ -z "${LIVE_RAY_PORT}" ]; then
        echo ">>> [MASTER] REUSE_RAY=1 未检测到在线的 Ray GCS，自动切换为重新拉起 Ray Head ..."
        REUSE_RAY=0
      fi
    fi

    if [ "${REUSE_RAY:-0}" = "1" ]; then
      RAY_PORT="${LIVE_RAY_PORT}"
      ensure_node_built_and_loaded "0" "${FORCE_REBUILD:-0}"
      export_cluster_env "${MY_IP}" "${SOCK_IF}"
      export MASTER_IP="${MY_IP}"
      echo ">>> [MASTER] REUSE_RAY=1：直接复用在线 Ray 集群 (${MASTER_IP}:${RAY_PORT}) ..."
    else
      safe_stop_ray
      clean_gpu_procs ""
      RAY_PORT="$(pick_free_port "${REQ_RAY_PORT}" "${MY_IP}")"
      if [ "${RAY_PORT}" != "${REQ_RAY_PORT}" ]; then
        echo ">>> [MASTER] 端口 ${REQ_RAY_PORT} 被占用，自动切换空闲端口: ${RAY_PORT}"
      fi
      AGENT_LISTEN_PORT="$(pick_free_port "${RAY_AGENT_LISTEN_PORT:-52365}" "${MY_IP}")"
      RAY_TMP_DIR="/tmp/rv_${RAY_PORT}_$(date +%M%S)"
      mkdir -p "${RAY_TMP_DIR}"
      ensure_node_built_and_loaded "0" "${FORCE_REBUILD:-0}"
      export_cluster_env "${MY_IP}" "${SOCK_IF}"
      export MASTER_IP="${MY_IP}"

      echo ">>> [MASTER] 启动 32卡 Ray Head (${MASTER_IP}:${RAY_PORT}, 本机 ${GPUS_PER_NODE} GPUs, 目标总卡数 ${EXPECTED_GPUS}) ..."
      env LD_PRELOAD="/opt/vcomm/lib/libvcomm_hostname_shim.so" VCOMM_AUTOLOAD=0 RAY_health_check_failure_threshold=60 \
        ray start --head --node-ip-address="${MASTER_IP}" --port="${RAY_PORT}" \
        --num-gpus="${GPUS_PER_NODE}" --object-store-memory="${RAY_OBJECT_STORE_BYTES:-2147483648}" \
        --temp-dir="${RAY_TMP_DIR}" --dashboard-agent-listen-port="${AGENT_LISTEN_PORT}" \
        --include-dashboard=false --disable-usage-stats

      if [ "${NUM_NODES}" -gt 1 ]; then
        echo ""
        echo "========================================================================"
        echo ">>> Ray Head 已启动！请在另外 $((NUM_NODES - 1)) 台 H20 从节点 (Node 1..$((NUM_NODES - 1))) 粘贴下面这一行命令："
        echo "------------------------------------------------------------------------"
        echo "cd ${REPO_ROOT} && git fetch origin main && git reset --hard origin/main && RAY_HEAD_PORT=${RAY_PORT} bash scripts/h20_32gpu/run_32gpu_all.sh worker ${MASTER_IP}"
        echo "========================================================================"
      fi
    fi

    env -u LD_PRELOAD VCOMM_AUTOLOAD=0 python3 - "${EXPECTED_GPUS}" "${MASTER_IP}:${RAY_PORT}" <<'PY'
import sys, time, ray
target = int(sys.argv[1])
ray_addr = sys.argv[2]
ray.init(address=ray_addr, ignore_reinit_error=True)
last_msg = ""
while True:
    alive = sorted(
        [n.get("NodeManagerAddress", "?") for n in ray.nodes() if n.get("Alive") and n.get("Resources", {}).get("GPU", 0) > 0]
    )
    cur = int(ray.cluster_resources().get("GPU", 0))
    msg = f"  [Ray Cluster] GPUs online: {cur}/{target} (alive nodes: {', '.join(alive) if alive else 'none'})"
    if msg != last_msg:
        print(msg, flush=True)
        last_msg = msg
    if cur >= target:
        break
    time.sleep(2.0)
print(f"  [OK] 全部 {cur}/{target} 张 H20 GPU 已在线！", flush=True)
ray.shutdown()
PY

    run_ray_preflight_all_nodes "${MASTER_IP}:${RAY_PORT}" "${NUM_NODES}"

    want_suite() {
      local target="$1"
      local item
      IFS=',' read -r -a _slist <<< "${SUITES_RAW,,}"
      for item in "${_slist[@]}"; do
        if [ "${item}" = "all" ] && [ "${target}" != "kscale" ] && [ "${target}" != "audit3c" ] && [ "${target}" != "nccl_k" ] && [ "${target}" != "dataplane_nccl" ] && [ "${target}" != "dataplane_v1" ] && [ "${target}" != "dataplane_v2" ] && [ "${target}" != "fencing" ]; then
          return 0
        fi
        if [ "${item}" = "full" ] && [ "${target}" != "dataplane_nccl" ] && [ "${target}" != "dataplane_v1" ] && [ "${target}" != "dataplane_v2" ]; then
          return 0
        fi
        if [ "${target}" = "fencing" ] && { [ "${item}" = "fencing" ] || [ "${item}" = "hw_fencing" ] || [ "${item}" = "fence" ]; }; then
          return 0
        fi
        if [ "${target}" = "dataplane_nccl" ] && { [ "${item}" = "dataplane_nccl" ] || [ "${item}" = "nccl_only" ] || [ "${item}" = "bench_nccl" ]; }; then
          return 0
        fi
        if [ "${target}" = "dataplane_v1" ] && { [ "${item}" = "dataplane_v1" ] || [ "${item}" = "deepep_v1" ] || [ "${item}" = "ep_v1" ]; }; then
          return 0
        fi
        if [ "${target}" = "dataplane_v2" ] && { [ "${item}" = "dataplane_v2" ] || [ "${item}" = "deepep_v2" ] || [ "${item}" = "ep_v2" ]; }; then
          return 0
        fi
        if [ "${target}" = "audit3c" ] && { [ "${item}" = "audit3c" ] || [ "${item}" = "3c" ] || [ "${item}" = "subeval3_3c" ]; }; then
          return 0
        fi
        if [ "${target}" = "nccl_k" ] && { [ "${item}" = "nccl_k" ] || [ "${item}" = "k_nccl" ] || [ "${item}" = "k16" ] || [ "${item}" = "subeval4a" ] || [ "${item}" = "4a" ]; }; then
          return 0
        fi
        if [ "${item}" = "${target}" ]; then
          return 0
        fi
      done
      return 1
    }

    case "${VCOMM_MODEL_NAME:-${MODEL_NAME:-}}" in
      Qwen3-235B-A22B|Qwen3.5-397B-A17B|Qwen3.5-122B-A10B|gpt-oss-120b|GLM-4.5-Air|Qwen3-30B-A3B|Mixtral-8x22B|Qwen2.5-72B)
        CLEAN_MODEL_NAME="${VCOMM_MODEL_NAME:-${MODEL_NAME}}"
        ;;
      *)
        CLEAN_MODEL_NAME=""
        ;;
    esac

    if [ "${NUM_NODES}" -ge 4 ]; then
      MODEL_ARCH="${MODEL_ARCH:-qwen3_5_122b_a10b}"
      MODEL_NAME="${CLEAN_MODEL_NAME:-Qwen3.5-122B-A10B}"
      ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-4}"
      ROLLOUT_CTX_LEN="${ROLLOUT_CTX_LEN:-32768}"
      TRAJECTORIES_PER_GPU="${TRAJECTORIES_PER_GPU:-32}"
      MAX_RESP_LEN="${MAX_RESP_LEN:-32768}"
      NUM_PROMPTS="${NUM_PROMPTS:-128}"
    else
      MODEL_ARCH="${MODEL_ARCH:-qwen3_30b_a3b}"
      MODEL_NAME="${CLEAN_MODEL_NAME:-Qwen3-30B-A3B}"
      ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
      ROLLOUT_CTX_LEN="${ROLLOUT_CTX_LEN:-32768}"
      TRAJECTORIES_PER_GPU="${TRAJECTORIES_PER_GPU:-32}"
      MAX_RESP_LEN="${MAX_RESP_LEN:-32768}"
      NUM_PROMPTS="${NUM_PROMPTS:-128}"
    fi

    # --------------------------------------------------------------------------
    # Suite 1: 32-GPU 4-Memory-Type Reclamation (Upstream_NCCL_232 vs VComm)
    # --------------------------------------------------------------------------
    if want_suite "4groups"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 1/5: 4groups] 32卡四类通信显存回收与切换延迟 (Upstream_NCCL_232 vs VComm)"
      echo "========================================================================"
      FG_ARGS=()
      [ "${INCLUDE_AMEM:-0}" = "1" ] && FG_ARGS+=("--include-amem")
      [ -n "${VCOMM_GROUPS:-}" ] && FG_ARGS+=("--groups=${VCOMM_GROUPS}")
      dispatch_ray_torchrun "4groups" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_4groups.sh" "--torchrun" ${FG_ARGS[@]+"${FG_ARGS[@]}"}
    fi

    # --------------------------------------------------------------------------
    # Suite 2: 32-GPU 4-Group Ablation (vcomm-base-bilateral -> vcomm-base -> vcomm-opt123 -> vcomm-fast)
    # --------------------------------------------------------------------------
    if want_suite "ablation"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 2/5: ablation] 32卡 5D并行(10正交PG + DeepEP V1) 四组消融实验"
      echo "========================================================================"
      dispatch_ray_torchrun "ablation" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_vcomm_ablation.sh" "--torchrun"
    fi

    # --------------------------------------------------------------------------
    # Suite 3: 32-GPU Native vs VComm Data-Plane Throughput & Switch Breakdown
    # --------------------------------------------------------------------------
    if want_suite "dataplane"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 3/5: dataplane] 32卡 Native vs VComm 数据面等价性 (NCCL + DeepEP V1 & V2)"
      echo "========================================================================"
      dispatch_ray_torchrun "dataplane" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_bench_nccl_deepep.sh" "POS"
    fi

    if want_suite "dataplane_nccl"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 3n: dataplane_nccl] 32卡仅快速重测 NCCL AllReduce (NVLS=1, PXN_DISABLE=1, ~25s)"
      echo "========================================================================"
      BENCH_EP_MODE="nccl" \
        dispatch_ray_torchrun "dataplane_nccl" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_bench_nccl_deepep.sh" "POS"
    fi

    if want_suite "dataplane_v1"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 3a: dataplane_v1] 32卡仅增量补跑 DeepEP V1 (8-Rail NVSHMEM IBGDA) 数据面与切换开销"
      echo "========================================================================"
      BENCH_EP_MODE="v1" SKIP_NCCL="${SKIP_NCCL:-1}" \
        dispatch_ray_torchrun "dataplane_v1" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_bench_nccl_deepep.sh" "POS"
    fi

    if want_suite "dataplane_v2"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 3b: dataplane_v2] 32卡仅增量补跑 DeepEP V2 (NCCL GIN) 数据面与切换开销"
      echo "========================================================================"
      BENCH_EP_MODE="v2" SKIP_NCCL="${SKIP_NCCL:-1}" \
        dispatch_ray_torchrun "dataplane_v2" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_bench_nccl_deepep.sh" "POS"
    fi

    # --------------------------------------------------------------------------
    # Suite 4: 32-GPU Real THUDM/slime + Qwen3.5-122B-A10B + DeepEP + VComm RL
    # --------------------------------------------------------------------------
    if want_suite "rl"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 4/5: rl] 32卡真实 THUDM/slime + ${MODEL_NAME} + DeepEP + VComm (32K Long-CoT)"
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

    # --------------------------------------------------------------------------
    # Suite 5: 32-GPU Bidirectional Colocated RL 4-Scheme E2E Comparison
    # --------------------------------------------------------------------------
    if want_suite "e2e"; then
      E2E_SCHEMES="${E2E_SCHEMES:-No-Offload Upstream_NCCL_232 Full_Teardown VCommPool_Full}"
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 5/5: e2e] 32卡共置 RL 端到端四方案对比 (${MODEL_NAME}: ${E2E_SCHEMES})"
      echo "========================================================================"
      E2E_LOG="${OUT_DIR}/results/h20_e2e_compare_${MODEL_ARCH}_${NUM_NODES}x${GPUS_PER_NODE}.jsonl"
      rm -f "${E2E_LOG}"
      PORT_BASE=29660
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
        echo "${OUT_LINE#JSON_E2E_SUMMARY,}" >> "${E2E_LOG}"
      done

      python3 - "${E2E_LOG}" "${NUM_NODES}x${GPUS_PER_NODE}" <<'PY'
import json, sys
from pathlib import Path

rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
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

    # --------------------------------------------------------------------------
    # Optional Suite 6: 32-GPU Resume 5-Stage Breakdown & K=1,2,4,8 Scaling
    # --------------------------------------------------------------------------
    if want_suite "kscale"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 6: kscale] 32卡 Resume 5阶段微秒分解与 K=${K_LIST:-1,2,4,8} 扩展实验"
      echo "========================================================================"
      dispatch_ray_kscale "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}"
    fi

    # --------------------------------------------------------------------------
    # Optional Suite 7: 32-GPU Sub-Eval 3C Overhead Bill (Table 2)
    # --------------------------------------------------------------------------
    if want_suite "audit3c"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 7: audit3c] 32卡虚拟化层管理开销账单 (Table 2)"
      echo "========================================================================"
      dispatch_ray_torchrun "audit3c" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_subeval3_3c.sh" "--torchrun"
    fi

    # --------------------------------------------------------------------------
    # Optional Suite 8: 32-GPU Pure-NCCL K=1,2,4,8,16 Scalability (5D Hetero PGs)
    # --------------------------------------------------------------------------
    if want_suite "nccl_k"; then
      NK_K_LIST="${K_LIST:-1,2,4,8,16}"
      NK_RESET_INIT="${RESET_K:-1}"
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 8: nccl_k] 32卡纯 NCCL Buffer 异构 5D 并行 K=${NK_K_LIST} 可扩展性实验"
      echo "========================================================================"
      IFS=',' read -r -a _nk_arr <<< "${NK_K_LIST}"
      _nk_first=1
      for _k_raw in "${_nk_arr[@]}"; do
        _k_one="$(echo "${_k_raw}" | tr -d ' ')"
        [ -n "${_k_one}" ] || continue
        if [ "${_nk_first}" = "1" ]; then
          _cur_reset="${NK_RESET_INIT}"
          _nk_first=0
        else
          _cur_reset="0"
        fi
        K_LIST="${_k_one}" RESET_K="${_cur_reset}" \
          dispatch_ray_torchrun "nccl_k_K${_k_one}" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
          "scripts/h20_32gpu/run_nccl_k_scaling.sh" "--torchrun"
      done
    fi

    # --------------------------------------------------------------------------
    # Optional Suite 9: ConnectX-7 Microsecond Hardware Sleep Fencing (`fencing`)
    # --------------------------------------------------------------------------
    if want_suite "fencing"; then
      echo ""
      echo "========================================================================"
      echo ">>> [Suite 9: fencing] ConnectX-7 微秒级硬件休眠隔离实验 (软件改表 vs ibv_dereg_mr vs Indirect MKey Local_Inv)"
      echo "========================================================================"
      dispatch_ray_torchrun "fencing" "${MASTER_IP}" "${RAY_PORT}" "${NUM_NODES}" "${GPUS_PER_NODE}" "${OUT_DIR}" \
        "scripts/h20_32gpu/run_hw_fencing.sh" "--torchrun"
    fi

    echo ""
    echo "========================================================================"
    echo ">>> [DONE] 32卡 (${NUM_NODES}x${GPUS_PER_NODE} H20) 实验已完成！结果文件目录: ${OUT_DIR}/results"
    ls -lh "${OUT_DIR}/results" 2>/dev/null || true
    echo "========================================================================"
    ;;

  *)
    cat <<'EOF'
用法 (4x8 = 32卡 H20 一键重编译与全量实验启动器):
  1. 4台节点分别执行安装与增量/全量编译:
       bash scripts/h20_32gpu/run_32gpu_all.sh setup
     (若需强制完整重编 vcomm_nccl: bash scripts/h20_32gpu/run_32gpu_all.sh setup --force-rebuild)

  2. 在主节点 (Node 0) 启动 (默认 NUM_NODES=4, 32 GPUs):
       bash scripts/h20_32gpu/run_32gpu_all.sh master all
     支持指定单项或组合 (逗号分隔):
       - all       : 依次跑完 4groups + ablation + dataplane + rl + e2e (推荐)
       - full      : 依次跑完 4groups + ablation + dataplane + rl + e2e + kscale + audit3c + nccl_k
       - 4groups   : 32卡 4类通信显存回收与切换开销 (Upstream_NCCL_232 vs VComm)
       - ablation  : 32卡 10正交PG + DeepEP V1 三组消融 (Base -> +Opt1+2+3 -> +Opt1+2+3+4)
       - dataplane : 32卡 Native vs VComm AllReduce + DeepEP 数据面吞吐与双栈切换分解
       - rl        : 32卡 THUDM/slime + Qwen3.5-122B-A10B (32K Long-CoT) + DeepEP + VComm
       - e2e       : 32卡 Qwen3.5-122B-A10B 双向共置 RL 四方案端到端吞吐对比
       - kscale    : 32卡 Resume 5阶段微秒拆解 + K=1,2,4,8 同构全局组扩展性测试
       - audit3c   : 32卡 虚拟化层管理开销账单 (Table 2)
       - nccl_k    : 32卡 纯 NCCL Buffer 异构 5D 并行 K=1,2,4,8,16 可扩展性实验
       - fencing   : ConnectX-7 微秒级硬件休眠隔离实验 (在途/误发单边写拦截 + 时间线 + 8卡并发扩展)

  3. 在 3 台从节点 (Node 1..3) 粘贴主节点打印的一行命令 (全程只需执行一次):
       RAY_HEAD_PORT=6389 bash scripts/h20_32gpu/run_32gpu_all.sh worker <MASTER_IP>

  4. 后续在主节点单独重跑任意实验 (无需重启从节点!):
       REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master ablation
     (若刚 git push 了新优化代码，可加 SYNC_GIT=1 自动在全部4节点 git pull 并增量重编):
       SYNC_GIT=1 REUSE_RAY=1 bash scripts/h20_32gpu/run_32gpu_all.sh master all

  5. 安全停止 Ray 并清理所有节点本地残留 GPU 进程:
       bash scripts/h20_32gpu/run_32gpu_all.sh clean
EOF
    ;;
esac
