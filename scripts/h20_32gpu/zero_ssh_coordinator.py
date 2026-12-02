#!/usr/bin/env python3
"""
Zero-SSH Manual 4-Node (4x8 H20 = 32 GPUs) Coordinator & Local Multi-GPU Rank Spawner.

Why this exists:
  In containerized H20 clusters where inter-node SSH is unavailable or prohibited,
  the user manually starts `start_worker.sh` on Worker Nodes 1..3 (and runs
  `run_evaluation_master.sh` on Master Node 0, which automatically starts Node 0's
  local worker). Workers connect outbound over TCP to `MASTER_IP:MASTER_CTRL_PORT`
  so the Master script orchestrates all 32-GPU Evaluation suites with ZERO SSH.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ==============================================================================
# Framed JSON-over-TCP Transport
# ==============================================================================

def send_msg(sock: socket.socket, payload: Dict[str, Any]) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    hdr = struct.pack("!Q", len(raw))
    sock.sendall(hdr + raw)


def recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    chunks: List[bytes] = []
    rem = nbytes
    while rem > 0:
        buf = sock.recv(min(rem, 1048576))
        if not buf:
            raise ConnectionError("Peer closed TCP control connection")
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)


def recv_msg(sock: socket.socket) -> Dict[str, Any]:
    hdr = recv_exact(sock, 8)
    (length,) = struct.unpack("!Q", hdr)
    raw = recv_exact(sock, length)
    return json.loads(raw.decode("utf-8"))


# ==============================================================================
# Step 0: Hardware Topology & Affinity Auto-Detection (Per Node)
# ==============================================================================

def _run_quick(argv: List[str], timeout: float = 10.0) -> str:
    try:
        res = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
        return (res.stdout or "") + ("\n" + res.stderr if res.stderr and not res.stdout else "")
    except Exception:
        return ""


def _parse_cpu_list(spec: str) -> List[int]:
    cores: List[int] = []
    for part in spec.strip().split(","):
        part = part.strip()
        if not part or not re.match(r"^\d+(-\d+)?$", part):
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cores.extend(range(int(lo), int(hi) + 1))
        else:
            cores.append(int(part))
    return sorted(set(cores))


def collect_node_hardware_profile(master_ip: str = "") -> Dict[str, Any]:
    """Probe GPUs, HBM GB, GPU->mlx5 NIC affinity, GPU->NUMA CPU cores, IB/RoCEv2 GID, and IMEX."""
    hostname = socket.gethostname()

    # 1. Detect local IP on the same subnet / route toward master_ip
    local_ip = "127.0.0.1"
    socket_ifname = os.environ.get("NCCL_SOCKET_IFNAME", "").strip()
    if master_ip:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect((master_ip, 80))
            local_ip = s.getsockname()[0]
            s.close()
        except Exception:
            pass
    if not socket_ifname and local_ip != "127.0.0.1":
        ip_out = _run_quick(["ip", "-o", "-4", "addr", "show"])
        for ln in ip_out.splitlines():
            parts = ln.split()
            if len(parts) >= 4 and parts[3].split("/")[0] == local_ip:
                socket_ifname = parts[1]
                break

    # 2. Query GPUs via nvidia-smi
    gpu_csv = _run_quick(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"]
    )
    gpus: List[Dict[str, Any]] = []
    for ln in gpu_csv.splitlines():
        cols = [c.strip() for c in ln.split(",")]
        if len(cols) >= 4 and cols[0].isdigit():
            mem_mib = float(cols[2])
            gpus.append(
                {
                    "index": int(cols[0]),
                    "name": cols[1],
                    "memory_mib": mem_mib,
                    "memory_gb": int(round(mem_mib / 1024.0)),
                    "driver_version": cols[3],
                }
            )
    num_gpus = len(gpus)
    hbm_gb = gpus[0]["memory_gb"] if gpus else 96

    # 3. Active ConnectX RDMA NICs (supports mlx5_*, mlx5_bond_*, rocep*, ibp*), link_layer, and GID index
    active_nics: List[str] = []
    link_type = "IB"
    ib_sys_dirs = sorted(glob.glob("/sys/class/infiniband/*"))
    for d in ib_sys_dirs:
        nic = os.path.basename(d)
        if nic.startswith(("siw", "rxe", "lo")):
            continue
        state_file = os.path.join(d, "ports", "1", "state")
        ll_file = os.path.join(d, "ports", "1", "link_layer")
        try:
            st = Path(state_file).read_text().strip()
        except Exception:
            st = "ACTIVE"
        if "ACTIVE" not in st.upper():
            continue
        active_nics.append(nic)
        try:
            ll = Path(ll_file).read_text().strip()
            if "ETHERNET" in ll.upper():
                link_type = "RoCEv2"
            elif "INFINIBAND" in ll.upper():
                link_type = "IB"
        except Exception:
            pass

    # Filter `active_nics` by explicit `NCCL_IB_HCA` allowlist (or bonded RoCEv2 data-plane rails)
    hca_env = os.environ.get("NCCL_IB_HCA", "").strip()
    if hca_env and not hca_env.startswith("^"):
        allow = [tok.split(":")[0].strip() for tok in hca_env.lstrip("=").split(",") if tok.strip()]
        filtered = [n for n in allow if n in active_nics]
        if not filtered:
            filtered = [n for n in active_nics if any(n.startswith(p) for p in allow)]
        if filtered:
            active_nics = filtered
    elif link_type == "RoCEv2" and any(n.startswith("mlx5_bond_") for n in active_nics):
        bond_rails: List[str] = []
        for n in active_nics:
            if not n.startswith("mlx5_bond_"):
                continue
            ndir = f"/sys/class/infiniband/{n}/ports/1/gids"
            has_v4 = False
            if os.path.isdir(ndir):
                for idx in range(16):
                    try:
                        gv = Path(os.path.join(ndir, str(idx))).read_text().strip()
                        if gv.startswith("0000:0000:0000:0000:0000:ffff:"):
                            has_v4 = True
                            break
                    except Exception:
                        continue
            if has_v4 and n != "mlx5_bond_0":
                bond_rails.append(n)
        if bond_rails:
            active_nics = bond_rails

    gid_index_env = os.environ.get("NCCL_IB_GID_INDEX", "").strip()
    if gid_index_env:
        gid_index = int(gid_index_env)
    else:
        gid_index = 0 if link_type == "IB" else 3
        # Refine RoCEv2 GIDv2 IPv4 index if sysfs gid_attrs/types is readable
        if link_type == "RoCEv2" and active_nics:
            gdir = f"/sys/class/infiniband/{active_nics[0]}/ports/1/gid_attrs/types"
            ndir = f"/sys/class/infiniband/{active_nics[0]}/ports/1/gids"
            if os.path.isdir(gdir):
                for idx in range(16):
                    tf = os.path.join(gdir, str(idx))
                    gf = os.path.join(ndir, str(idx))
                    try:
                        tval = Path(tf).read_text().strip()
                        gval = Path(gf).read_text().strip()
                        if "v2" in tval.lower() and gval.startswith("0000:0000:0000:0000:0000:ffff:"):
                            gid_index = idx
                            break
                    except Exception:
                        continue

    # 4. Parse `nvidia-smi topo -m` for GPU -> closest mlx5 NIC and GPU -> NUMA CPU Affinity
    topo_raw = re.sub(r"\x1b\[[0-9;]*m", "", _run_quick(["nvidia-smi", "topo", "-m"]))
    gpu_to_nic: Dict[str, str] = {}
    gpu_to_cpus: Dict[str, List[int]] = {}
    score_rank = {"PIX": 0, "PXB": 1, "PHB": 2, "NODE": 3, "SYS": 4}

    if topo_raw:
        lines = [ln for ln in topo_raw.splitlines() if ln.strip()]
        header_cols: List[str] = []
        legend_map: Dict[str, str] = {}
        for ln in lines:
            m_leg = re.match(r"^\s*(NIC\d+|mlx5_\d+)\s*:\s*(\S+)", ln)
            if m_leg:
                legend_map[m_leg.group(1)] = m_leg.group(2)
        for ln in lines:
            if "GPU0" in ln and ("CPU Affinity" in ln or "NUMA" in ln):
                # Split by tab or 2+ spaces so "CPU Affinity" remains one column
                header_cols = [c.strip() for c in re.split(r"\t+|\s{2,}", ln.strip()) if c.strip()]
                if header_cols and header_cols[0].startswith("GPU0"):
                    header_cols = ["ROW"] + header_cols
                break
        for ln in lines:
            if not re.match(r"^GPU\d+\b", ln.strip()):
                continue
            cols = [c.strip() for c in re.split(r"\t+|\s{2,}", ln.strip())]
            gpu_tag = cols[0]
            g_idx = gpu_tag.replace("GPU", "")
            best_nic = ""
            best_score = 999
            for ci in range(1, min(len(cols), len(header_cols))):
                col_name = header_cols[ci]
                val = cols[ci]
                resolved_nic = legend_map.get(col_name, col_name)
                if (resolved_nic in active_nics) or resolved_nic.startswith(("mlx5", "roce", "ibp")):
                    if not active_nics or resolved_nic in active_nics:
                        sc = score_rank.get(val, 50)
                        if sc < best_score:
                            best_score = sc
                            best_nic = resolved_nic
                elif "CPU Affinity" in col_name:
                    parsed = _parse_cpu_list(val)
                    if parsed:
                        gpu_to_cpus[g_idx] = parsed
            if best_nic:
                gpu_to_nic[g_idx] = best_nic

    total_cpus = os.cpu_count() or 64
    for g in range(max(num_gpus, 1)):
        gs = str(g)
        if gs not in gpu_to_nic and active_nics:
            gpu_to_nic[gs] = active_nics[g % len(active_nics)]
        if gs not in gpu_to_cpus:
            chunk = max(1, total_cpus // max(num_gpus, 1))
            lo = g * chunk
            hi = min(total_cpus, lo + chunk)
            gpu_to_cpus[gs] = list(range(lo, max(lo + 1, hi)))

    has_imex = os.path.exists("/dev/nvidia-caps-imex-channels")
    return {
        "hostname": hostname,
        "local_ip": local_ip,
        "socket_ifname": socket_ifname,
        "num_gpus": num_gpus,
        "gpu_name": gpus[0]["name"] if gpus else "UNKNOWN",
        "hbm_gb": hbm_gb,
        "driver_version": gpus[0]["driver_version"] if gpus else "",
        "active_nics": active_nics,
        "link_type": link_type,
        "gid_index": gid_index,
        "gpu_to_nic": gpu_to_nic,
        "gpu_to_cpus": gpu_to_cpus,
        "ipc_handle_type": "FABRIC" if has_imex else "POSIX_FD",
        "has_imex": has_imex,
    }


# ==============================================================================
# Local Command & Multi-GPU Rank Executor (Inside Each Worker)
# ==============================================================================

def _execute_single_proc(
    argv: List[str],
    env_overrides: Dict[str, str],
    cwd: str,
    timeout_sec: float,
    cpu_affinity: Optional[List[int]] = None,
) -> Dict[str, Any]:
    env = os.environ.copy()
    env.update({k: str(v) for k, v in env_overrides.items()})
    t0 = time.perf_counter()

    def _preexec() -> None:
        os.setsid()
        if cpu_affinity and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(cpu_affinity))
            except Exception:
                pass

    proc = subprocess.Popen(
        argv,
        cwd=cwd or None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_preexec,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_sec if timeout_sec > 0 else None)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:
            proc.kill()
        out, err = proc.communicate()
        rc = -9
    elapsed = time.perf_counter() - t0
    return {
        "rc": rc,
        "timed_out": timed_out,
        "elapsed_s": elapsed,
        "stdout": out or "",
        "stderr": err or "",
    }


def execute_worker_task(task: Dict[str, Any], hw_profile: Dict[str, Any], node_rank: int) -> Dict[str, Any]:
    kind = task.get("kind", "single")
    cwd = task.get("cwd", os.getcwd())
    timeout_sec = float(task.get("timeout_sec", 1800.0))
    base_env: Dict[str, str] = dict(task.get("env", {}))

    if kind == "ping":
        return {"ok": True, "node_rank": node_rank, "profile": hw_profile}

    if kind == "single":
        if base_env.get("VCOMM_UNIQUE_HOSTNAME", "1") != "0" and not base_env.get("VCOMM_HOSTNAME_OVERRIDE"):
            h_base = (hw_profile.get("hostname", "node") or "node").split(".")[0]
            base_env["VCOMM_HOSTNAME_OVERRIDE"] = f"{h_base}-node{node_rank}"
        argv = list(task["argv"])
        res = _execute_single_proc(argv, base_env, cwd, timeout_sec)
        res["node_rank"] = node_rank
        return res

    if kind == "multi_gpu_ranks":
        # Spawns `local_ranks` GPU worker processes concurrently on this node with NUMA + NIC affinity!
        argv_template: List[str] = list(task["argv"])
        local_ranks: List[int] = [int(x) for x in task["local_ranks"]]
        rank_offset = int(task.get("rank_offset", node_rank * len(local_ranks)))
        world_size = int(task["world_size"])
        master_addr = str(task["master_addr"])
        master_port = int(task["master_port"])
        pin_single_nic = bool(task.get("pin_single_nic", False))

        rank_results: Dict[int, Dict[str, Any]] = {}
        lock = threading.Lock()

        def _run_local(idx_in_list: int, gpu_id: int) -> None:
            global_rank = rank_offset + idx_in_list
            env_r = dict(base_env)
            env_r["RANK"] = str(global_rank)
            env_r["LOCAL_RANK"] = str(idx_in_list if task.get("compact_local_rank", False) else gpu_id)
            env_r["LOCAL_WORLD_SIZE"] = str(len(local_ranks))
            env_r["PHYSICAL_GPU_ID"] = str(gpu_id)
            env_r["WORLD_SIZE"] = str(world_size)
            env_r["NODE_RANK"] = str(node_rank)
            env_r["MASTER_ADDR"] = master_addr
            env_r["MASTER_PORT"] = str(master_port)
            if env_r.get("VCOMM_UNIQUE_HOSTNAME", "1") != "0" and not env_r.get("VCOMM_HOSTNAME_OVERRIDE"):
                h_base = (hw_profile.get("hostname", "node") or "node").split(".")[0]
                env_r["VCOMM_HOSTNAME_OVERRIDE"] = f"{h_base}-node{node_rank}"
            if env_r.get("AMEM_ENABLE") == "1":
                try:
                    base_gid = int(env_r.get("AMEM_GROUPID", "200") or "200")
                except ValueError:
                    base_gid = 200
                env_r["AMEM_GROUPID"] = str(base_gid + node_rank)
            if env_r.get("AUTO_NODE_FABRIC") == "1":
                node_if = hw_profile.get("socket_ifname", "")
                if node_if:
                    env_r["NCCL_SOCKET_IFNAME"] = node_if
                    env_r["GLOO_SOCKET_IFNAME"] = node_if
                    env_r["NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME"] = node_if
                node_gid = str(hw_profile.get("gid_index", 3))
                env_r["NCCL_IB_GID_INDEX"] = node_gid
                env_r["NVSHMEM_IB_GID_INDEX"] = node_gid
                node_nics = hw_profile.get("active_nics", [])
                if node_nics:
                    env_r["NCCL_IB_HCA"] = "=" + ",".join(node_nics)
                    nv_hcas = ",".join(f"{n}:1" for n in node_nics)
                    env_r["NVSHMEM_HCA_LIST"] = nv_hcas
                    env_r["NVSHMEM_IB_HCA"] = nv_hcas
            if task.get("isolate_cuda_visible_devices", False):
                env_r["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
                env_r["LOCAL_RANK"] = "0"

            closest_nic = hw_profile.get("gpu_to_nic", {}).get(str(gpu_id), "")
            if closest_nic:
                env_r["VCOMM_CLOSEST_NIC"] = closest_nic
                if pin_single_nic:
                    env_r["NCCL_IB_HCA"] = closest_nic

            cpus = hw_profile.get("gpu_to_cpus", {}).get(str(gpu_id))
            expanded_argv = [
                tok.replace("{RANK}", str(global_rank))
                .replace("{LOCAL_RANK}", str(gpu_id))
                .replace("{WORLD_SIZE}", str(world_size))
                .replace("{MASTER_ADDR}", master_addr)
                .replace("{MASTER_PORT}", str(master_port))
                .replace("{CLOSEST_NIC}", closest_nic)
                for tok in argv_template
            ]
            r = _execute_single_proc(expanded_argv, env_r, cwd, timeout_sec, cpu_affinity=cpus)
            with lock:
                rank_results[global_rank] = r

        threads = [
            threading.Thread(target=_run_local, args=(i, g), daemon=True)
            for i, g in enumerate(local_ranks)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        any_timeout = any(v["timed_out"] for v in rank_results.values())
        bad_rcs = [v["rc"] for v in rank_results.values() if v["rc"] != 0]
        first_rank = min(rank_results.keys()) if rank_results else 0
        combined_err = "\n".join(
            f"[Rank {rk} rc={rv['rc']}] {rv['stderr']}"
            for rk, rv in sorted(rank_results.items())
            if rv["rc"] != 0 or rv["stderr"].strip()
        )
        return {
            "node_rank": node_rank,
            "rc": -9 if any_timeout else (bad_rcs[0] if bad_rcs else 0),
            "timed_out": any_timeout,
            "elapsed_s": max((v["elapsed_s"] for v in rank_results.values()), default=0.0),
            "stdout": rank_results.get(first_rank, {}).get("stdout", ""),
            "stderr": combined_err,
            "per_rank": {str(k): v for k, v in sorted(rank_results.items())},
        }

    return {"node_rank": node_rank, "rc": 1, "timed_out": False, "stdout": "", "stderr": f"Unknown task kind: {kind}"}


# ==============================================================================
# Worker Daemon (Run Manually on Nodes 1..3 via `start_worker.sh`)
# ==============================================================================

def run_worker_daemon(master_ip: str, ctrl_port: int, node_rank: int, once: bool = False) -> None:
    print(f"=== [VComm Zero-SSH Worker] NODE_RANK={node_rank} -> Master {master_ip}:{ctrl_port} ===", flush=True)
    hw = collect_node_hardware_profile(master_ip=master_ip)
    print(
        f"  Detected Host={hw['hostname']} ({hw['local_ip']}) | GPUs={hw['num_gpus']}x {hw['gpu_name']} ({hw['hbm_gb']}GB) | "
        f"NICs={len(hw['active_nics'])} ({hw['link_type']}, GID={hw['gid_index']}) | IPC={hw['ipc_handle_type']}",
        flush=True,
    )

    while True:
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.connect((master_ip, ctrl_port))
            send_msg(sock, {"hello": "vcomm_worker", "node_rank": node_rank, "profile": hw})
            ack = recv_msg(sock)
            if not ack.get("accepted"):
                raise RuntimeError(f"Master rejected worker registration: {ack}")
            print(f"[Worker {node_rank}] Connected to Master {master_ip}:{ctrl_port}. Waiting for benchmark tasks...", flush=True)

            while True:
                task = recv_msg(sock)
                if task.get("kind") == "shutdown":
                    print(f"[Worker {node_rank}] Master completed session.", flush=True)
                    sock.close()
                    if once:
                        return
                    time.sleep(1.0)
                    break
                label = task.get("label", task.get("kind", "task"))
                print(f"[Worker {node_rank}] >>> Executing [{label}] ...", flush=True)
                res = execute_worker_task(task, hw, node_rank)
                print(
                    f"[Worker {node_rank}] <<< Finished [{label}] rc={res.get('rc')} elapsed={res.get('elapsed_s', 0.0):.2f}s",
                    flush=True,
                )
                send_msg(sock, res)
        except KeyboardInterrupt:
            print(f"\n[Worker {node_rank}] Stopped by user.", flush=True)
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass
            return
        except Exception as exc:
            if sock:
                try:
                    sock.close()
                except Exception:
                    pass
            if once:
                raise
            print(f"[Worker {node_rank}] Waiting for Master at {master_ip}:{ctrl_port} ({exc}) — retrying in 2s...", flush=True)
            time.sleep(2.0)


# ==============================================================================
# Master Cluster Controller (Used by `run_h20_evaluation.py` on Node 0)
# ==============================================================================

class ClusterController:
    """Zero-SSH Multi-Node Controller running on Master Node 0."""

    def __init__(self, master_ip: str, ctrl_port: int, num_nodes: int = 4, bind_ip: str = "0.0.0.0") -> None:
        self.master_ip = master_ip
        self.ctrl_port = ctrl_port
        self.num_nodes = num_nodes
        self.bind_ip = bind_ip
        self._srv_sock: Optional[socket.socket] = None
        self._workers: Dict[int, Tuple[socket.socket, threading.Lock]] = {}
        self.profiles: Dict[int, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._local_worker_thread: Optional[threading.Thread] = None

    def start_and_wait_for_workers(self, start_local_rank0: bool = True, wait_timeout_s: float = 3600.0) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.bind_ip, self.ctrl_port))
        srv.listen(max(16, self.num_nodes * 2))
        srv.settimeout(2.0)
        self._srv_sock = srv

        if start_local_rank0:
            self._local_worker_thread = threading.Thread(
                target=run_worker_daemon,
                args=(self.master_ip, self.ctrl_port, 0, True),
                daemon=True,
            )
            self._local_worker_thread.start()

        print(
            f"\n=== [VComm Zero-SSH Master] Listening on {self.master_ip}:{self.ctrl_port} "
            f"(Expecting {self.num_nodes} nodes: NODE_RANK 0..{self.num_nodes - 1}) ===",
            flush=True,
        )
        if self.num_nodes > 1:
            print("  Please manually start the worker script on the remaining machines:", flush=True)
            for nr in range(1, self.num_nodes):
                print(f"    [Machine {nr}] MASTER_IP={self.master_ip} NODE_RANK={nr} bash scripts/h20_32gpu/start_worker.sh", flush=True)

        t0 = time.time()
        last_report = 0.0
        while len(self._workers) < self.num_nodes:
            if time.time() - t0 > wait_timeout_s:
                raise TimeoutError(
                    f"Timed out waiting for manual workers: connected={sorted(self._workers.keys())}, expected=0..{self.num_nodes - 1}"
                )
            try:
                conn, addr = srv.accept()
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                hello = recv_msg(conn)
                nr = int(hello["node_rank"])
                if nr < 0 or nr >= self.num_nodes:
                    send_msg(conn, {"accepted": False, "reason": f"Invalid NODE_RANK={nr} for NUM_NODES={self.num_nodes}"})
                    conn.close()
                    continue
                with self._lock:
                    if nr in self._workers:
                        try:
                            self._workers[nr][0].close()
                        except Exception:
                            pass
                    self._workers[nr] = (conn, threading.Lock())
                    self.profiles[nr] = hello["profile"]
                send_msg(conn, {"accepted": True, "node_rank": nr})
                p = hello["profile"]
                print(
                    f"  [Connected NODE_RANK={nr}] host={p['hostname']} ip={p['local_ip']} "
                    f"gpus={p['num_gpus']}x {p['gpu_name']} ({p['hbm_gb']}GB) nics={len(p['active_nics'])} ({p['link_type']})",
                    flush=True,
                )
            except socket.timeout:
                now = time.time()
                if now - last_report >= 15.0:
                    missing = [r for r in range(self.num_nodes) if r not in self._workers]
                    print(f"  ... Connected: {sorted(self._workers.keys())} | Still waiting for NODE_RANK: {missing}", flush=True)
                    last_report = now

        total_gpus = sum(p["num_gpus"] for p in self.profiles.values())
        print(f"=== All {self.num_nodes} nodes connected! Total Cluster GPUs = {total_gpus} ===\n", flush=True)

    def dispatch(self, tasks_by_node: Dict[int, Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
        results: Dict[int, Dict[str, Any]] = {}
        errors: Dict[int, Exception] = {}
        res_lock = threading.Lock()

        def _call_node(nr: int, payload: Dict[str, Any]) -> None:
            sock, io_lock = self._workers[nr]
            try:
                with io_lock:
                    send_msg(sock, payload)
                    reply = recv_msg(sock)
                with res_lock:
                    results[nr] = reply
            except Exception as exc:
                with res_lock:
                    errors[nr] = exc

        threads = [threading.Thread(target=_call_node, args=(nr, pl), daemon=True) for nr, pl in tasks_by_node.items()]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        if errors:
            raise RuntimeError(f"Worker communication failure on nodes {list(errors.keys())}: {errors}")
        return results

    def run_single_per_node(
        self,
        node_ranks: Sequence[int],
        argv_or_map: Any,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout_sec: float = 1800.0,
        label: str = "cmd",
    ) -> Dict[int, Dict[str, Any]]:
        tasks: Dict[int, Dict[str, Any]] = {}
        for nr in node_ranks:
            argv = argv_or_map[nr] if isinstance(argv_or_map, dict) else list(argv_or_map)
            tasks[nr] = {
                "kind": "single",
                "label": label,
                "argv": argv,
                "env": dict(env or {}),
                "cwd": cwd or os.getcwd(),
                "timeout_sec": timeout_sec,
            }
        return self.dispatch(tasks)

    def run_distributed_ranks(
        self,
        node_ranks: Sequence[int],
        gpus_per_node_list: Sequence[int],
        argv: List[str],
        master_port: int,
        env: Optional[Dict[str, str]] = None,
        cwd: Optional[str] = None,
        timeout_sec: float = 1800.0,
        label: str = "dist_job",
        pin_single_nic: bool = False,
        isolate_cuda_visible_devices: bool = False,
        compact_local_rank: bool = False,
    ) -> Dict[int, Dict[str, Any]]:
        world_size = len(node_ranks) * len(gpus_per_node_list)
        master_addr = self.profiles[node_ranks[0]]["local_ip"] if node_ranks[0] != 0 else self.master_ip
        tasks: Dict[int, Dict[str, Any]] = {}
        for idx, nr in enumerate(node_ranks):
            tasks[nr] = {
                "kind": "multi_gpu_ranks",
                "label": label,
                "argv": list(argv),
                "local_ranks": list(gpus_per_node_list),
                "rank_offset": idx * len(gpus_per_node_list),
                "world_size": world_size,
                "master_addr": master_addr,
                "master_port": master_port,
                "env": dict(env or {}),
                "cwd": cwd or os.getcwd(),
                "timeout_sec": timeout_sec,
                "pin_single_nic": pin_single_nic,
                "isolate_cuda_visible_devices": isolate_cuda_visible_devices,
                "compact_local_rank": compact_local_rank,
            }
        return self.dispatch(tasks)

    def shutdown_all(self) -> None:
        for nr, (sock, io_lock) in list(self._workers.items()):
            try:
                with io_lock:
                    send_msg(sock, {"kind": "shutdown"})
                sock.close()
            except Exception:
                pass
        self._workers.clear()
        if self._srv_sock:
            try:
                self._srv_sock.close()
            except Exception:
                pass
            self._srv_sock = None


def main() -> None:
    parser = argparse.ArgumentParser(description="VComm Zero-SSH 4-Node H20 Worker Daemon")
    sub = parser.add_subparsers(dest="mode", required=True)

    pw = sub.add_parser("worker", help="Run manual worker daemon on a cluster node")
    pw.add_argument("--master-ip", type=str, required=True)
    pw.add_argument("--ctrl-port", type=int, default=29600)
    pw.add_argument("--node-rank", type=int, required=True)
    pw.add_argument("--once", action="store_true")

    pp = sub.add_parser("probe", help="Print local node hardware profile as JSON")
    pp.add_argument("--master-ip", type=str, default="")

    args = parser.parse_args()
    if args.mode == "worker":
        run_worker_daemon(args.master_ip, args.ctrl_port, args.node_rank, once=args.once)
    elif args.mode == "probe":
        print(json.dumps(collect_node_hardware_profile(args.master_ip), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
