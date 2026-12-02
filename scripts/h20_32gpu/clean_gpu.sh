#!/usr/bin/env bash
# ==============================================================================
# H20 容器/宿主机 零卡死残留 GPU & RDMA & Ray & Worker 进程强力清理脚本
#
# 为什么之前 `pkill -f` / `ps aux` / `nvidia-smi` 会卡死不动？
#   当任意旧进程卡在内核 D 状态 (如 cuMem*/ib_umem 持有 mmap_lock 或 NVIDIA RM 锁) 时，
#   `pkill -f` / `pgrep -f` / `ps aux` 读取 `/proc/<pid>/cmdline` 会被内核阻塞卡死！
#
# 本脚本完全绕开 `/proc/<pid>/cmdline` 阻塞与 `nvidia-smi` 锁：
#   1. 先读无锁的 `/proc/<pid>/stat` 与 `/proc/<pid>/comm` 识别 D 状态进程；
#   2. 直接扫描无锁的 `/proc/<pid>/fd/* -> /dev/nvidia* | /dev/infiniband/uverbs*`
#      精准定位所有占用 GPU / RDMA 网卡句柄的进程并 `kill -9`；
#   3. 清理残留 `raylet` / `gcs_server` / `torchrun` / `zero_ssh_coordinator` / 占卡脚本；
#   4. 清理 `/dev/shm/gmm*`、`/tmp/gmm*`、`/dev/shm/nccl-*` 等共享内存锁残留。
#
# 用法：
#   bash scripts/h20_32gpu/clean_gpu.sh            # 清理全部残留 GPU/Ray/评测/Worker 进程
#   bash scripts/h20_32gpu/clean_gpu.sh --keep-worker  # 仅清评测与 GPU 残留，保留 start_worker.sh
# ==============================================================================

set -uo pipefail

KEEP_WORKER=0
KEEP_RAY="${VCOMM_KEEP_RAY:-0}"
for arg in "$@"; do
  case "${arg}" in
    --keep-worker) KEEP_WORKER=1 ;;
    --keep-ray)    KEEP_RAY=1 ;;
  esac
done

SELF_PID="$$"
PARENT_PID="${PPID:-0}"

# 收集当前 shell 的祖先链，绝不误杀当前终端会话 (bash / sshd / docker-exec)
ANCESTORS=" ${SELF_PID} ${PARENT_PID} 1 "
cur_p="${PARENT_PID}"
for _ in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
  [ -r "/proc/${cur_p}/stat" ] || break
  next_p="$(awk '{gsub(/^.*\)[[:space:]]*/, ""); print $2}' "/proc/${cur_p}/stat" 2>/dev/null || echo 0)"
  [ -n "${next_p}" ] && [ "${next_p}" -gt 1 ] 2>/dev/null || break
  ANCESTORS="${ANCESTORS}${next_p} "
  cur_p="${next_p}"
done

is_protected_pid() {
  local p="$1"
  [[ "${ANCESTORS}" == *" ${p} "* ]]
}

echo "=== [1/4] 扫描占用 GPU (/dev/nvidia*)、RDMA (/dev/infiniband/*) 及残留进程 (无锁模式) ==="

KILL_LIST=()
D_STATE_PIDS=()

for proc_dir in /proc/[0-9]*; do
  [ -d "${proc_dir}" ] || continue
  pid="${proc_dir#/proc/}"
  is_protected_pid "${pid}" && continue

  comm="$(cat "${proc_dir}/comm" 2>/dev/null || true)"
  # 绝不杀 sshd / container init / systemd / dockerd
  case "${comm}" in
    sshd|systemd*|docker*|containerd*|init|pause|tini|dumb-init) continue ;;
  esac

  # 读取无锁的 /proc/<pid>/stat 获取进程状态码 (第 3 列: R/S/D/Z/T)
  state="$(awk '{gsub(/^.*\)[[:space:]]*/, ""); print $1}' "${proc_dir}/stat" 2>/dev/null || echo "?")"

  # 1) 若启用了 --keep-ray，绝对保护所有 Ray 守护进程（raylet/dashboard_agent 会打开 /dev/nvidiactl 做监控，绝不能按 holds_dev 误杀！）
  if [ "${KEEP_RAY}" = "1" ]; then
    case "${comm}" in
      raylet|gcs_server|plasma_store|redis-server|dashboard*|runtime_env*|log_monitor|ray::IDLE*)
        continue
        ;;
    esac
  fi

  # 2) 检查是否持有 GPU 计算设备 (/dev/nvidia[0-9]* / uvm) 或 RDMA (/dev/infiniband/uverbs*) 句柄
  holds_dev=0
  for fd in "${proc_dir}"/fd/*; do
    [ -L "${fd}" ] || continue
    target="$(readlink "${fd}" 2>/dev/null || true)"
    case "${target}" in
      /dev/nvidia[0-9]*|/dev/nvidia-uvm*|/dev/infiniband/uverbs*|anon_inode:infiniband*)
        holds_dev=1
        break
        ;;
      /dev/nvidiactl*)
        [ "${KEEP_RAY}" = "1" ] || { holds_dev=1; break; }
        ;;
    esac
  done

  # 3) 按无锁 comm 名称匹配已知残留守护/计算进程
  match_comm=0
  case "${comm}" in
    raylet|gcs_server|plasma_store|redis-server|dashboard*|runtime_env*|log_monitor)
      [ "${KEEP_RAY}" = "1" ] || match_comm=1
      ;;
    torchrun|pt_main_thread|nccl*|vllm*|sglang*)
      match_comm=1
      ;;
    python|python3|python3.*)
      if [ "${KEEP_RAY}" = "1" ] && [ "${state}" != "D" ]; then
        cmdline="$(timeout -k 1 1 tr '\0' ' ' < "${proc_dir}/cmdline" 2>/dev/null || true)"
        if [[ "${cmdline}" =~ (dashboard_agent|runtime_env_agent|log_monitor|ray_32gpu_dispatch|run_32gpu_all|h20_oneclick) ]]; then
          continue
        fi
        if [ "${holds_dev}" = "0" ] && [[ "${cmdline}" =~ (ray/core/src/ray|default_worker\.py) ]]; then
          continue
        fi
      fi
      if [ "${holds_dev}" = "1" ]; then
        match_comm=1
      elif [ "${state}" != "D" ]; then
        cmdline="${cmdline:-$(timeout -k 1 1 tr '\0' ' ' < "${proc_dir}/cmdline" 2>/dev/null || true)}"
        if [ "${KEEP_WORKER}" = "1" ] && [[ "${cmdline}" == *"zero_ssh_coordinator.py worker"* ]]; then
          match_comm=0
        elif [ "${KEEP_RAY}" = "1" ]; then
          if [[ "${cmdline}" =~ (zero_ssh_coordinator|eval_|bench_|run_amem|run_vcomm|gpu_guard_holder|vllm|sglang|torchrun) ]]; then
            match_comm=1
          fi
        elif [[ "${cmdline}" =~ (zero_ssh_coordinator|eval_|bench_|run_amem|run_vcomm|gpu_guard_holder|ray|vllm|sglang|slime|torchrun|multiprocessing) ]]; then
          match_comm=1
        fi
      else
        match_comm=1
      fi
      ;;
  esac
  unset cmdline

  if [ "${holds_dev}" = "1" ] || [ "${match_comm}" = "1" ]; then
    KILL_LIST+=("${pid}:${comm}:${state}")
    [ "${state}" = "D" ] && D_STATE_PIDS+=("${pid}(${comm})")
  fi
done

if [ "${#KILL_LIST[@]}" -eq 0 ]; then
  echo "  [OK] 未发现残留的 GPU / RDMA / Ray / Worker 进程。"
else
  echo "  发现 ${#KILL_LIST[@]} 个残留进程，正在发送 SIGKILL (-9)："
  for item in "${KILL_LIST[@]}"; do
    pid="${item%%:*}"
    rest="${item#*:}"
    comm="${rest%%:*}"
    st="${rest#*:}"
    echo "    -> kill -9 PID=${pid} (comm=${comm}, state=${st})"
    kill -9 "${pid}" 2>/dev/null || true
  done
  sleep 1.5
fi

echo "=== [2/4] 清理共享内存锁与临时套接字 (/dev/shm/gmm*, /dev/shm/nccl-*, /tmp/ray) ==="
rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* /tmp/gpu_guard_holder.pid /tmp/gpu_guard_holder.py 2>/dev/null || true

echo "=== [3/4] 验证残留存活状态 ==="
STILL_ALIVE=()
for item in "${KILL_LIST[@]+"${KILL_LIST[@]}"}"; do
  [ -n "${item}" ] || continue
  pid="${item%%:*}"
  if [ -d "/proc/${pid}" ]; then
    st="$(awk '{gsub(/^.*\)[[:space:]]*/, ""); print $1}' "/proc/${pid}/stat" 2>/dev/null || echo "?")"
    comm="$(cat "/proc/${pid}/comm" 2>/dev/null || echo "?")"
    STILL_ALIVE+=("PID=${pid}(${comm},state=${st})")
  fi
done

if [ "${#STILL_ALIVE[@]}" -gt 0 ]; then
  echo "  [WARN] 以下进程处于内核不可中断状态 (state=D/Z)：${STILL_ALIVE[*]}"
  echo "         注意：此后切勿运行不带保护的 pkill -f / ps aux，请始终用本脚本清理！"
else
  echo "  [OK] 所有目标残留进程已 100% 退出！"
fi

echo "=== [4/4] 检查当前 GPU 显存状态 (3 秒超时保护) ==="
if timeout -k 1 3 nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null; then
  echo "=== [DONE] 本节点 GPU 已干净就绪！ ==="
else
  echo "  [WARN] nvidia-smi 响应超时（可能有旧内核 D 状态句柄或需在宿主机 docker restart 容器）。"
fi
