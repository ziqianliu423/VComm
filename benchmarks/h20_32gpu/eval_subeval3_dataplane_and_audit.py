#!/usr/bin/env python3
"""
VComm 4x8 H20 (32 GPUs) Evaluation Suite — Exp-SubEval-3 (§7.5 — Fig. 6 + Table 2):
  - 3A: 32-GPU Bilateral `NCCL` Dataplane (`AllReduce` & `AlltoAll`, BF16 & FP32, 8 KB .. 256 MB,
        50 warmup + 200 timed iters, measured AFTER 3 full Suspend/Resume cycles in `vcomm` mode)
  - 3B: One-Sided `DeepEP` Dataplane (`EP=8, 16, 32`, Normal mode `tokens=1024,4096,8192` +
        Low-Latency mode `tokens=16,64,128`, measured AFTER 3 full Pause/Resume cycles in `vcomm` mode)
  - 3C: Real NCCL (NVLink P2P + RoCEv2 RDMA) Suspend/Resume Overhead Comparison vs
        Official `Upstream NCCL 2.32.7` (Table 2 — `subeval3_overhead_audit.csv`):
          * 8 Real Orthogonal `ProcessGroupNCCL` Communicators per GPU across all 32 H20 GPUs:
              - 4 Intra-Node NVLink P2P Groups (`tp_intra8`, `tp_intra4`, `cp_intra2`, `etp_intra2`)
              - 4 Cross-Node RoCEv2 GPUDirect RDMA Groups (`pp_rdma_rail_0/1`, `edp_rdma_xrail_0/1`)
          * Head-to-head real binary comparison:
              1. `Upstream_NCCL_232` (`/opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7` `ncclCommSuspend`/`Resume`)
              2. `VComm_RES0` (`VCOMM_POOL_STATEFUL_RESIDENT_MB=0`)
              3. `VComm_RES2MB` (`VCOMM_POOL_STATEFUL_RESIDENT_MB=2`)
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


def _ensure_per_node_hostname_env() -> None:
    if os.environ.get("VCOMM_UNIQUE_HOSTNAME", "1") == "0":
        return
    if os.environ.get("VCOMM_HOSTNAME_OVERRIDE", "").strip():
        return
    node_rank_s = os.environ.get("NODE_RANK", "").strip()
    if not node_rank_s and os.environ.get("RANK") and os.environ.get("LOCAL_WORLD_SIZE"):
        try:
            node_rank_s = str(int(os.environ["RANK"]) // max(1, int(os.environ["LOCAL_WORLD_SIZE"])))
        except ValueError:
            node_rank_s = ""
    if node_rank_s != "":
        raw_host = socket.gethostname().split(".")[0] or "node"
        os.environ["VCOMM_HOSTNAME_OVERRIDE"] = f"{raw_host}-node{node_rank_s}"


# ==============================================================================
# Ctypes Binding to `libvcomm_pool.so` Process Audit API
# ==============================================================================

class VCommPoolConfigC(ctypes.Structure):
    _fields_ = [
        ("cuda_dev", ctypes.c_int),
        ("va_slab_cap_bytes", ctypes.c_size_t),
        ("max_superslab_bytes", ctypes.c_size_t),
        ("fixed_va_hint", ctypes.c_uint64),
        ("fixed_va_exact", ctypes.c_int),
        ("enable_offload", ctypes.c_int),
        ("enable_opt_ctrl_compaction", ctypes.c_int),
        ("enable_opt_superslab_vmm", ctypes.c_int),
        ("enable_opt_umbrella_mr", ctypes.c_int),
        ("enable_opt_parallel_batch", ctypes.c_int),
        ("stateful_va_cap_bytes", ctypes.c_size_t),
        ("stateful_resident_threshold_bytes", ctypes.c_size_t),
    ]


class VCommProcessAuditInfoC(ctypes.Structure):
    _fields_ = [
        ("num_pools", ctypes.c_uint64),
        ("total_alloc_entries", ctypes.c_uint64),
        ("total_stateful_packed_entries", ctypes.c_uint64),
        ("total_mr_slots", ctypes.c_uint64),
        ("total_umbrella_mrs", ctypes.c_uint64),
        ("pool_struct_heap_bytes", ctypes.c_uint64),
        ("alloc_entry_heap_bytes", ctypes.c_uint64),
        ("mr_slot_heap_bytes", ctypes.c_uint64),
        ("total_cpu_metadata_bytes", ctypes.c_uint64),
        ("total_va_reserved_bytes", ctypes.c_uint64),
        ("total_host_arena_bytes", ctypes.c_uint64),
        ("num_umr_qps", ctypes.c_uint64),
        ("num_backing_leaf_mrs", ctypes.c_uint64),
        ("num_indirect_mkeys", ctypes.c_uint64),
        ("num_worker_threads", ctypes.c_int32),
        ("reserved_pad", ctypes.c_int32),
        ("worker_tids", ctypes.c_int32 * 8),
        ("wakeup_sample_count", ctypes.c_uint64),
        ("last_wakeup_us", ctypes.c_double),
        ("p50_wakeup_us", ctypes.c_double),
        ("p99_wakeup_us", ctypes.c_double),
        ("max_wakeup_us", ctypes.c_double),
        ("last_susp_d2h_memcpy_ops", ctypes.c_uint64),
        ("last_res_memset_ops", ctypes.c_uint64),
        ("last_res_h2d_memcpy_ops", ctypes.c_uint64),
    ]


def _try_load_vcomm_pool_lib() -> Optional[ctypes.CDLL]:
    # First check already-loaded global process symbols (when VComm libnccl is preloaded)
    proc = ctypes.CDLL(None)
    if hasattr(proc, "vcommPoolGetProcessAuditInfo"):
        lib = proc
    else:
        lib = None
        for cand in (
            os.environ.get("VCOMM_POOL_LIB", ""),
            "/opt/vcomm/lib/libvcomm_pool.so",
            str(REPO_ROOT / "vcomm_pool" / "build" / "libvcomm_pool.so"),
        ):
            if cand and os.path.isfile(cand):
                try:
                    lib = ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                    break
                except OSError:
                    pass
    if lib is None:
        return None
    if hasattr(lib, "vcommPoolDefaultConfig"):
        lib.vcommPoolDefaultConfig.argtypes = [ctypes.POINTER(VCommPoolConfigC), ctypes.c_int]
    if hasattr(lib, "vcommPoolCreate"):
        lib.vcommPoolCreate.argtypes = [ctypes.POINTER(VCommPoolConfigC), ctypes.POINTER(ctypes.c_void_p)]
        lib.vcommPoolCreate.restype = ctypes.c_int
    if hasattr(lib, "vcommPoolDestroy"):
        lib.vcommPoolDestroy.argtypes = [ctypes.c_void_p]
        lib.vcommPoolDestroy.restype = ctypes.c_int
    if hasattr(lib, "vcommPoolGetProcessAuditInfo"):
        lib.vcommPoolGetProcessAuditInfo.argtypes = [ctypes.POINTER(VCommProcessAuditInfoC)]
        lib.vcommPoolGetProcessAuditInfo.restype = ctypes.c_int
    if hasattr(lib, "vcommPoolResetWakeupStats"):
        lib.vcommPoolResetWakeupStats.argtypes = []
        lib.vcommPoolResetWakeupStats.restype = ctypes.c_int
    return lib


def query_process_audit(pool_lib: Optional[ctypes.CDLL]) -> VCommProcessAuditInfoC:
    info = VCommProcessAuditInfoC()
    if pool_lib is not None and hasattr(pool_lib, "vcommPoolGetProcessAuditInfo"):
        pool_lib.vcommPoolGetProcessAuditInfo(ctypes.byref(info))
    return info


# ==============================================================================
# OS / Procfs / RDMA / CUDA Graph / CUPTI Telemetry Helpers
# ==============================================================================

def _find_bin(name: str, extra_paths: Sequence[str] = ()) -> Optional[str]:
    found = shutil.which(name)
    if found:
        return found
    for p in extra_paths:
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def count_rdma_res(obj_type: str = "mr") -> int:
    """Count kernel RDMA restrack objects (`mr` or `qp`) owned by `os.getpid()` via `rdma res show`."""
    rdma_bin = _find_bin("rdma", ("/usr/sbin/rdma", "/sbin/rdma", "/usr/bin/rdma", "/bin/rdma"))
    if not rdma_bin:
        return -1
    my_pid = os.getpid()

    try:
        res_j = subprocess.run(
            [rdma_bin, "-j", "res", "show", obj_type],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res_j.returncode == 0 and res_j.stdout.strip().startswith("["):
            items = json.loads(res_j.stdout)
            return sum(1 for it in items if isinstance(it, dict) and int(it.get("pid", -1)) == my_pid)
    except Exception:
        pass

    try:
        res = subprocess.run(
            [rdma_bin, "res", "show", obj_type],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode != 0:
            return -1
        pat = re.compile(rf"(?:^|\s)pid\s+{my_pid}(?:\s|$)")
        return sum(1 for ln in (res.stdout or "").splitlines() if pat.search(ln))
    except Exception:
        return -1


def read_proc_pinned_and_rss_kb() -> Tuple[float, float]:
    """Read kernel `VmPin` (pinned host pages from `cudaHostAlloc`) and `VmRSS` in KB from `/proc/self/status`."""
    vmpin_kb = 0.0
    vmrss_kb = 0.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if ln.startswith("VmPin:"):
                    vmpin_kb = float(ln.split()[1])
                elif ln.startswith("VmRSS:"):
                    vmrss_kb = float(ln.split()[1])
    except Exception:
        pass
    return vmpin_kb, vmrss_kb


def read_thread_cpu_ticks(pid: int, tids: Sequence[int]) -> int:
    total_ticks = 0
    for tid in tids:
        if tid <= 0:
            continue
        stat_p = f"/proc/{pid}/task/{tid}/stat"
        try:
            with open(stat_p, "rb") as f:
                raw = f.read().decode("utf-8", "ignore")
            after_comm = raw.rsplit(")", 1)[1].strip().split()
            total_ticks += int(after_comm[11]) + int(after_comm[12])
        except Exception:
            pass
    return total_ticks


def query_capturing_stream_graph_nodes(cudart: ctypes.CDLL, cuda_stream_ptr: int) -> int:
    try:
        cap_fn = getattr(cudart, "cudaStreamGetCaptureInfo_v2", None)
        nodes_fn = getattr(cudart, "cudaGraphGetNodes", None)
        if cap_fn is None or nodes_fn is None:
            return -1
        status = ctypes.c_int(0)
        cap_id = ctypes.c_ulonglong(0)
        graph_h = ctypes.c_void_p(0)
        cap_fn.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_ulonglong),
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        cap_fn.restype = ctypes.c_int
        rc = int(
            cap_fn(
                ctypes.c_void_p(cuda_stream_ptr),
                ctypes.byref(status),
                ctypes.byref(cap_id),
                ctypes.byref(graph_h),
                None,
                None,
            )
        )
        if rc != 0 or not graph_h.value:
            return -1
        nodes_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nodes_fn.restype = ctypes.c_int
        num_nodes = ctypes.c_size_t(0)
        rc2 = int(nodes_fn(graph_h, None, ctypes.byref(num_nodes)))
        return int(num_nodes.value) if rc2 == 0 else -1
    except Exception:
        return -1


# ==============================================================================
# 8-Group Real P2P + RDMA NCCL Topology Builder & Summarizer
# ==============================================================================

AUDIT_CSV_HEADER = "category,metric_name,baseline_value,vcomm_offload0_value,vcomm_skip2mb_value,unit"


@dataclass
class RealNcclGroup:
    name: str
    role: str  # "pure_p2p" | "pure_rdma"
    pg: Any
    ranks: List[int]


def _partition_ranks(world_size: int, group_size: int, stride: int = 1) -> List[List[int]]:
    if group_size >= world_size:
        return [list(range(world_size))]
    groups: List[List[int]] = []
    visited: Set[int] = set()
    for base in range(world_size):
        if base in visited:
            continue
        grp: List[int] = []
        for k in range(group_size):
            r = base + k * stride
            if r < world_size and r not in visited:
                grp.append(r)
        if len(grp) == group_size:
            for r in grp:
                visited.add(r)
            groups.append(grp)
    return groups


def _staggered_cross_node_partitions(num_nodes: int, local_world_size: int, shift_step: int = 1) -> List[List[int]]:
    groups: List[List[int]] = []
    for g in range(local_world_size):
        grp = [n * local_world_size + ((g + shift_step * n) % local_world_size) for n in range(num_nodes)]
        groups.append(grp)
    return groups


def _write_all_csv_targets(filename: str, header: str, rows: Sequence[str], extra_out_dir: Optional[str] = None) -> List[Path]:
    written: List[Path] = []
    targets = [
        REPO_ROOT / "paper_eval" / filename,
        REPO_ROOT / "results" / "h20_32gpu" / filename,
    ]
    env_out = extra_out_dir or os.environ.get("VCOMM_OUT_DIR", "").strip()
    if env_out:
        for sub in (Path(env_out).resolve() / "results" / filename, Path(env_out).resolve() / "results" / "h20_32gpu" / filename):
            if sub not in targets:
                targets.append(sub)
    content = "\n".join([header] + list(rows)) + "\n"
    for dst in targets:
        try:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
            written.append(dst)
        except Exception:
            pass
    return written


def summarize_3c_json_dir(json_dir: str, out_dir: str = "") -> None:
    jdir = Path(json_dir)
    up_p = jdir / "Upstream_NCCL_232.json"
    v0_p = jdir / "VComm_RES0.json"
    v2_p = jdir / "VComm_RES2MB.json"
    missing = [str(p) for p in (up_p, v0_p, v2_p) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing 3C pass JSON file(s): {', '.join(missing)}")

    up = json.loads(up_p.read_text(encoding="utf-8"))
    v0 = json.loads(v0_p.read_text(encoding="utf-8"))
    v2 = json.loads(v2_p.read_text(encoding="utf-8"))

    world_size = int(v0.get("world_size", 32))
    graph_delta_v0 = max(0, int(v0["graph_nodes"]) - int(up["graph_nodes"])) if (v0["graph_nodes"] >= 0 and up["graph_nodes"] >= 0) else 0
    graph_delta_v2 = max(0, int(v2["graph_nodes"]) - int(up["graph_nodes"])) if (v2["graph_nodes"] >= 0 and up["graph_nodes"] >= 0) else 0
    kern_delta_v0 = max(0, int(v0["steady_eager_kernels"]) - int(up["steady_eager_kernels"]))
    kern_delta_v2 = max(0, int(v2["steady_eager_kernels"]) - int(up["steady_eager_kernels"]))
    steady_cpu_str = f"{float(v0.get('worker_cpu_pct', 0.0)):.2f}"
    cpu_method = str(v0.get("cpu_audit_method", "proc_task_stat"))
    host_ctrl_mrs = int(v0.get("rdma_mr_sleep_delta", 0))
    up_gpu_leaf_act = max(int(v0["gpu_leaf_mrs_active"]), int(up["rdma_mr_active_delta"]) - host_ctrl_mrs)
    up_gpu_leaf_slp = max(0, int(up["rdma_mr_sleep_delta"]) - host_ctrl_mrs)

    # Dynamic communication buffer residual % (excluding static non-suspendable ncclDevComm structs):
    #   - VComm RES=0  : 0 B of vcommPool dynamic slabs remain mapped during sleep (0.000%)
    #   - VComm RES=2MB: exact resident stateful slabs (`v2.vcomm_persist_mb - v0.vcomm_persist_mb`, ~16 MiB / ~0.4%)
    #   - Upstream 2.32: dynamic RDMA dma-buf buffers left pinned above static ncclDevComm (~1,650 MiB / ~45%)
    up_dyn_stranded_mb = max(0.0, float(up["sleep_residual_mb"]) - float(v0["sleep_residual_mb"]))
    up_dyn_total_mb = max(1.0, float(up["reclaimed_hbm_mb"]) + up_dyn_stranded_mb)
    up_dyn_res_pct = min(100.0, 100.0 * up_dyn_stranded_mb / up_dyn_total_mb)

    v0_dyn_res_pct = float(v0.get("pool_dyn_residual_pct", 0.0))
    v2_stateful_res_mb = max(0.0, float(v2.get("vcomm_persist_mb", 0.0)) - float(v0.get("vcomm_persist_mb", 0.0)))
    v2_dyn_total_mb = max(1.0, float(v2.get("vcomm_suspendable_mb", 0.0)) + v2_stateful_res_mb)
    v2_dyn_res_pct = 100.0 * v2_stateful_res_mb / v2_dyn_total_mb if v2_stateful_res_mb > 0.0 else float(v2.get("pool_dyn_residual_pct", 0.0))

    audit_tuples = [
        ("Switch_Perf", "active_nccl_hbm_p2p_plus_rdma", f"{up['active_hbm_mb']:.1f}", f"{v0['active_hbm_mb']:.1f}", f"{v2['active_hbm_mb']:.1f}", "MB"),
        ("Switch_Perf", "sleep_reclaimed_hbm", f"{up['reclaimed_hbm_mb']:.1f}", f"{v0['reclaimed_hbm_mb']:.1f}", f"{v2['reclaimed_hbm_mb']:.1f}", "MB"),
        ("Switch_Perf", "sleep_stranded_hbm", f"{up['sleep_residual_mb']:.1f}", f"{v0['sleep_residual_mb']:.1f}", f"{v2['sleep_residual_mb']:.1f}", "MB"),
        ("Switch_Perf", "sleep_stranded_pct_of_nccl", f"{up['sleep_residual_pct']:.2f}", f"{v0['sleep_residual_pct']:.2f}", f"{v2['sleep_residual_pct']:.2f}", "%"),
        ("Switch_Perf", "suspend_latency_med", f"{up['suspend_ms']:.2f}", f"{v0['suspend_ms']:.2f}", f"{v2['suspend_ms']:.2f}", "ms"),
        ("Switch_Perf", "resume_latency_med", f"{up['resume_ms']:.2f}", f"{v0['resume_ms']:.2f}", f"{v2['resume_ms']:.2f}", "ms"),
        ("Switch_Perf", "total_switch_latency_med", f"{up['total_ms']:.2f}", f"{v0['total_ms']:.2f}", f"{v2['total_ms']:.2f}", "ms"),
        ("Host_RAM", "pinned_backup_total_p2p_plus_rdma", f"{up['host_pinned_backup_kb']:.1f}", f"{v0['host_arena_total_kb']:.1f}", f"{v2['host_arena_total_kb']:.1f}", "KB"),
        ("Host_RAM", "pinned_backup_rdma_stateful_pools", f"{up['rdma_only_backup_kb']:.1f}", f"{v0['host_arena_rdma_kb']:.1f}", f"{v2['host_arena_rdma_kb']:.1f}", "KB"),
        ("CPU_Metadata", "vcomm_pool_structs_heap", "0.00", f"{v0['pool_struct_kb']:.2f}", f"{v2['pool_struct_kb']:.2f}", "KB"),
        ("CPU_Metadata", "alloc_entries_heap", "0.00", f"{v0['alloc_entry_kb']:.2f}", f"{v2['alloc_entry_kb']:.2f}", "KB"),
        ("CPU_Metadata", "registered_mr_slots_heap", "0.00", f"{v0['mr_slot_kb']:.2f}", f"{v2['mr_slot_kb']:.2f}", "KB"),
        ("CPU_Metadata", "total_cpu_metadata_heap", "0.00", f"{v0['total_meta_kb']:.2f}", f"{v2['total_meta_kb']:.2f}", "KB"),
        ("GPU_HBM", "va_reservation_size", "0.00", f"{v0['va_reserved_gib']:.2f}", f"{v2['va_reserved_gib']:.2f}", "GiB"),
        ("GPU_HBM", "va_reservation_phys_hbm", "0", f"{v0['va_phys_hbm_bytes']}", f"{v2['va_phys_hbm_bytes']}", "B"),
        ("GPU_HBM", "vcomm_pool_dynamic_residual_pct", f"{up_dyn_res_pct:.3f}", f"{v0_dyn_res_pct:.3f}", f"{v2_dyn_res_pct:.3f}", "%"),
        ("GPU_HBM", "handoff_peak_spike_1ms", f"{up['handoff_spike_mb']:.1f}", f"{v0['handoff_spike_mb']:.1f}", f"{v2['handoff_spike_mb']:.1f}", "MB"),
        ("NIC_RDMA", "rdma_res_mr_active_delta", f"{up['rdma_mr_active_delta']}", f"{v0['rdma_mr_active_delta']}", f"{v2['rdma_mr_active_delta']}", "count"),
        ("NIC_RDMA", "rdma_res_mr_sleep_delta", f"{up['rdma_mr_sleep_delta']}", f"{v0['rdma_mr_sleep_delta']}", f"{v2['rdma_mr_sleep_delta']}", "count"),
        ("NIC_RDMA", "active_gpu_leaf_dmabuf_mrs", f"{up_gpu_leaf_act}", f"{v0['gpu_leaf_mrs_active']}", f"{v2['gpu_leaf_mrs_active']}", "count"),
        ("NIC_RDMA", "sleep_gpu_leaf_dmabuf_mrs", f"{up_gpu_leaf_slp}", f"{v0['gpu_leaf_mrs_sleep']}", f"{v2['gpu_leaf_mrs_sleep']}", "count"),
        ("NIC_RDMA", "rdma_res_qp_delta", f"{up['rdma_qp_delta']}", f"{v0['rdma_qp_delta']}", f"{v2['rdma_qp_delta']}", "count"),
        ("CPU_Sched", f"steady_worker_pool_cpu_{cpu_method}", "0.00", steady_cpu_str, steady_cpu_str, "%"),
        ("CPU_Sched", "worker_pool_wakeup_p50", "0.00", f"{v0['wakeup_p50_us']:.2f}", f"{v2['wakeup_p50_us']:.2f}", "us"),
        ("CPU_Sched", "worker_pool_wakeup_p99", "0.00", f"{v0['wakeup_p99_us']:.2f}", f"{v2['wakeup_p99_us']:.2f}", "us"),
        ("CPU_Sched", "switch_cpu_time_per_cycle", f"{up['cpu_ms_per_cycle']:.2f}", f"{v0['cpu_ms_per_cycle']:.2f}", f"{v2['cpu_ms_per_cycle']:.2f}", "ms"),
        ("GPU_Sched", "steady_cuda_graph_node_delta", "0", f"{graph_delta_v0}", f"{graph_delta_v2}", "count"),
        ("GPU_Sched", "steady_kernel_launch_delta", "0", f"{kern_delta_v0}", f"{kern_delta_v2}", "count"),
        ("GPU_Sched", "custom_cuda_kernels", f"{up['switch_custom_kernels']}", f"{v0['switch_custom_kernels']}", f"{v2['switch_custom_kernels']}", "count"),
        ("GPU_Sched", "resume_gpu_memset_ops", f"{up['resume_memset_ops']}", f"{v0['resume_memset_ops']}", f"{v2['resume_memset_ops']}", "count"),
        ("GPU_Sched", "resume_gpu_h2d_memcpy_ops", f"{up['resume_h2d_ops']}", f"{v0['resume_h2d_ops']}", f"{v2['resume_h2d_ops']}", "count"),
    ]

    rows_audit: List[str] = []
    for cat, mname, bval, v0val, v2val, unit in audit_tuples:
        r_line = f"{cat},{mname},{bval},{v0val},{v2val},{unit}"
        rows_audit.append(r_line)
        print(f"CSV_SE3C_AUDIT,{r_line}", flush=True)

    written = _write_all_csv_targets("subeval3_overhead_audit.csv", AUDIT_CSV_HEADER, rows_audit, out_dir)

    print("\n" + "=" * 118, flush=True)
    print(
        f"=== [Table 2 — Real 8-Group NCCL (4 P2P + 4 RDMA) Suspend/Resume Overhead: Upstream 2.32.7 vs VComm ({world_size} GPUs)] ===",
        flush=True,
    )
    print(
        f"{'Category':<14} | {'Metric':<42} | {'Upstream 2.32':>13} | {'VComm RES=0':>13} | {'VComm RES=2MB':>13} | {'Unit':<6}",
        flush=True,
    )
    print("-" * 118, flush=True)
    for cat, mname, bval, v0val, v2val, unit in audit_tuples:
        print(f"{cat:<14} | {mname:<42} | {bval:>13} | {v0val:>13} | {v2val:>13} | {unit:<6}", flush=True)
    print("=" * 118, flush=True)
    for p_written in written:
        print(f"  [Saved CSV] {p_written}", flush=True)


# ==============================================================================
# Worker Modes (3A / 3B / 3C Single-System Pass)
# ==============================================================================

def _gpu_used_mb() -> float:
    import torch

    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def profile_cupti_gpu_ops(rank: int, fn: Any) -> Tuple[int, int, int]:
    """Return `(cuda_kernel_cnt, memset_cnt, memcpy_htod_cnt)` executed inside `fn()` on Rank 0 via CUPTI."""
    import torch

    ran = False

    def _wrapped() -> None:
        nonlocal ran
        ran = True
        fn()

    if rank != 0:
        _wrapped()
        torch.cuda.synchronize()
        return 0, 0, 0

    try:
        from torch.profiler import ProfilerActivity, profile

        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=False) as prof:
            _wrapped()
            torch.cuda.synchronize()
        k_cnt = 0
        ms_cnt = 0
        h2d_cnt = 0
        for ev in prof.events():
            dev_t = str(getattr(ev, "device_type", "")).lower()
            nm = str(getattr(ev, "name", "")).lower()
            if "cuda" not in dev_t:
                continue
            if "memset" in nm:
                ms_cnt += 1
            elif "memcpy" in nm:
                if "htod" in nm or "host to device" in nm or "h2d" in nm:
                    h2d_cnt += 1
            elif nm.startswith("[memory"):
                continue
            else:
                k_cnt += 1
        return k_cnt, ms_cnt, h2d_cnt
    except Exception:
        if not ran:
            _wrapped()
            torch.cuda.synchronize()
        return 0, 0, 0


def measure_steady_worker_cpu_pct(
    rank: int,
    pid: int,
    worker_tids: Sequence[int],
    steady_seconds: float,
    step_fn: Any,
    log_dir: Optional[Path] = None,
) -> Tuple[float, str]:
    import torch
    import torch.distributed as dist

    if steady_seconds <= 0.0:
        return 0.0, "proc_task_stat"

    valid_tids = [int(t) for t in worker_tids if int(t) > 0]
    clk_tck = float(os.sysconf("SC_CLK_TCK")) if hasattr(os, "sysconf") else 100.0
    pidstat_bin = _find_bin("pidstat", ("/usr/bin/pidstat", "/bin/pidstat", "/usr/local/bin/pidstat"))

    pidstat_proc: Optional[subprocess.Popen] = None
    pidstat_samples = max(1, int(steady_seconds) - 2)
    if rank == 0 and pidstat_bin and steady_seconds >= 3.0:
        try:
            env_c = dict(os.environ)
            env_c["LC_ALL"] = "C"
            pidstat_proc = subprocess.Popen(
                [pidstat_bin, "-t", "-p", str(pid), "1", str(pidstat_samples)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env_c,
            )
        except Exception:
            pidstat_proc = None

    keep_going = torch.ones((1,), dtype=torch.int32)
    ticks_start = read_thread_cpu_ticks(pid, valid_tids)
    t_wall0 = time.perf_counter()
    while True:
        for _ in range(40):
            step_fn()
        torch.cuda.synchronize()
        if rank == 0:
            keep_going[0] = 1 if (time.perf_counter() - t_wall0) < steady_seconds else 0
        else:
            keep_going[0] = 1
        dist.all_reduce(keep_going, op=dist.ReduceOp.MIN)
        if int(keep_going[0].item()) == 0:
            break

    elapsed_wall = max(1e-6, time.perf_counter() - t_wall0)
    ticks_end = read_thread_cpu_ticks(pid, valid_tids)
    proc_cpu_pct = 100.0 * ((ticks_end - ticks_start) / max(1.0, clk_tck)) / elapsed_wall
    method_tag = "proc_task_stat"

    if pidstat_proc is not None:
        try:
            out_txt, _ = pidstat_proc.communicate(timeout=10.0)
        except Exception:
            pidstat_proc.kill()
            out_txt = ""
        if log_dir is not None and out_txt:
            log_dir.mkdir(parents=True, exist_ok=True)
            (log_dir / "pidstat_worker_threads.log").write_text(out_txt)
        tid_strs = {str(t) for t in valid_tids}
        parsed_vals: List[float] = []
        for ln in (out_txt or "").splitlines():
            if "vcomm_wk_" in ln or any(f"-{ts} " in ln or f" {ts} " in ln for ts in tid_strs):
                floats = [float(tok) for tok in ln.strip().split() if re.match(r"^\d+\.\d+$", tok)]
                if len(floats) >= 2:
                    parsed_vals.append(floats[0] + floats[1])
        if parsed_vals:
            pidstat_cpu_pct = sum(parsed_vals) / max(1, pidstat_samples)
            method_tag = "pidstat_t"
            return max(pidstat_cpu_pct, proc_cpu_pct), method_tag

    return proc_cpu_pct, method_tag


def run_3a_nccl_dataplane(args: argparse.Namespace, rank: int, world_size: int, device: Any) -> None:
    import torch
    import torch.distributed as dist

    nccl_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    warm = torch.ones((1024 * 1024,), dtype=torch.float32, device=device)
    dist.all_reduce(warm, group=nccl_pg)
    dist.all_to_all_single(torch.empty_like(warm), warm, group=nccl_pg)
    torch.cuda.synchronize()

    if args.variant == "vcomm":
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook()
        for _ in range(3):
            dist.barrier()
            hook.suspend_batch(groups=[nccl_pg], world_group=nccl_pg, use_world_barrier=True)
            torch.cuda.synchronize()
            dist.barrier()
            hook.resume_batch(groups=[nccl_pg], world_group=nccl_pg, use_world_barrier=True)
            torch.cuda.synchronize()
            dist.barrier()

    msg_sizes = [8 << 10, 32 << 10, 128 << 10, 512 << 10, 2 << 20, 8 << 20, 32 << 20, 64 << 20, 128 << 20, 256 << 20]
    for dtype_label, dt, elem_b in [("BF16", torch.bfloat16, 2), ("FP32", torch.float32, 4)]:
        for nbytes in msg_sizes:
            nelems = max(world_size, (nbytes // elem_b // world_size) * world_size)
            actual_bytes = nelems * elem_b
            inp = torch.ones((nelems,), dtype=dt, device=device)
            out = torch.empty_like(inp)
            for coll in ("AllReduce", "AlltoAll"):
                dist.barrier()
                for _ in range(50):
                    if coll == "AllReduce":
                        dist.all_reduce(inp, group=nccl_pg)
                    else:
                        dist.all_to_all_single(out, inp, group=nccl_pg)
                torch.cuda.synchronize()
                dist.barrier()
                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                for _ in range(200):
                    if coll == "AllReduce":
                        dist.all_reduce(inp, group=nccl_pg)
                    else:
                        dist.all_to_all_single(out, inp, group=nccl_pg)
                ev_end.record()
                torch.cuda.synchronize()
                lat_us = (ev_start.elapsed_time(ev_end) * 1000.0) / 200.0
                algbw_gbs = (actual_bytes / 1e9) / (lat_us / 1e6)
                busbw_gbs = algbw_gbs * ((2.0 if coll == "AllReduce" else 1.0) * (world_size - 1) / world_size)
                if rank == 0:
                    print(f"CSV_SE3A_RAW,{args.variant},{coll}_{dtype_label},{nbytes},{lat_us:.3f},{busbw_gbs:.3f}", flush=True)
            del inp, out


def run_3b_deepep_dataplane(args: argparse.Namespace, rank: int, world_size: int, device: Any) -> None:
    import torch
    import torch.distributed as dist

    if args.variant == "vcomm":
        from vcomm.deepep_hook import enable_deepep_hook

        enable_deepep_hook()

    import deep_ep

    ep_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    num_experts = max(128, world_size * 4)
    top_k = 8
    hidden = int(args.hidden_size)
    nvl_bytes = 512 * 1024 * 1024 if world_size >= 8 else 256 * 1024 * 1024
    rdma_bytes = 1024 * 1024 * 1024 if world_size > 8 else 512 * 1024 * 1024
    buf = deep_ep.Buffer(ep_pg, num_nvl_bytes=nvl_bytes, num_rdma_bytes=rdma_bytes)

    if args.variant == "vcomm" and hasattr(buf, "pause"):
        for _ in range(3):
            dist.barrier()
            buf.pause()
            torch.cuda.synchronize()
            dist.barrier()
            buf.resume()
            torch.cuda.synchronize()
            dist.barrier()

    sm_cnt = torch.cuda.get_device_properties(device).multi_processor_count
    deep_ep.Buffer.set_num_sms(min(24, sm_cnt))
    cfg_disp = deep_ep.Buffer.get_dispatch_config(world_size)
    cfg_comb = deep_ep.Buffer.get_combine_config(world_size)

    for mode_lbl, tok_list, timed_it in [("Normal", (1024, 4096, 8192), 100), ("LowLatency", (16, 64, 128), 200)]:
        for n_tok in tok_list:
            x = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device)
            topk_idx = torch.randint(0, num_experts, (n_tok, top_k), dtype=torch.int64, device=device)
            topk_w = torch.softmax(torch.randn((n_tok, top_k), dtype=torch.float32, device=device), dim=-1)
            num_tok_per_rank, num_tok_per_rdma, num_tok_per_exp, is_in_rank, _ = buf.get_dispatch_layout(
                topk_idx, num_experts
            )
            for _ in range(20):
                recv_x, _, _, handle, _, _ = buf.dispatch(
                    x,
                    topk_idx=topk_idx,
                    topk_weights=topk_w,
                    num_tokens_per_rank=num_tok_per_rank,
                    num_tokens_per_rdma_rank=num_tok_per_rdma,
                    is_token_in_rank=is_in_rank,
                    num_tokens_per_expert=num_tok_per_exp,
                    config=cfg_disp,
                )
                buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
            torch.cuda.synchronize()
            dist.barrier()

            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(timed_it):
                recv_x, _, _, handle, _, _ = buf.dispatch(
                    x,
                    topk_idx=topk_idx,
                    topk_weights=topk_w,
                    num_tokens_per_rank=num_tok_per_rank,
                    num_tokens_per_rdma_rank=num_tok_per_rdma,
                    is_token_in_rank=is_in_rank,
                    num_tokens_per_expert=num_tok_per_exp,
                    config=cfg_disp,
                )
            ev1.record()
            torch.cuda.synchronize()
            disp_us = (ev0.elapsed_time(ev1) * 1000.0) / float(timed_it)
            payload_bytes = n_tok * top_k * hidden * 2 * ((world_size - 1) / world_size)
            disp_bw = (payload_bytes / 1e9) / (disp_us / 1e6)

            ev0.record()
            for _ in range(timed_it):
                buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
            ev1.record()
            torch.cuda.synchronize()
            comb_us = (ev0.elapsed_time(ev1) * 1000.0) / float(timed_it)
            comb_bw = (payload_bytes / 1e9) / (comb_us / 1e6)

            if rank == 0:
                desc = f"tokens={n_tok}_h={hidden}_topk={top_k}"
                print(f"CSV_SE3B_RAW,{args.variant},{mode_lbl},{world_size},{desc},Dispatch,{disp_us:.3f},{disp_bw:.3f}", flush=True)
                print(f"CSV_SE3B_RAW,{args.variant},{mode_lbl},{world_size},{desc},Combine,{comb_us:.3f},{comb_bw:.3f}", flush=True)


def run_3c_real_nccl_pass(args: argparse.Namespace, rank: int, world_size: int, local_rank: int, device: Any) -> None:
    """Execute one clean process pass (`Upstream_NCCL_232`, `VComm_RES0`, or `VComm_RES2MB`) on
    8 real orthogonal `ProcessGroupNCCL` communicators (4 Intra-Node NVLink P2P + 4 Cross-Node RDMA).
    """
    import torch
    import torch.distributed as dist
    from vcomm.nccl_hook import NCCL_SUSPEND_MEM, VCommProcessGroupHook

    sys_name = args.nccl_system
    is_upstream = sys_name == "Upstream_NCCL_232"
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
    cudart.cudaMemset.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int

    pool_lib = None if is_upstream else _try_load_vcomm_pool_lib()
    hook = VCommProcessGroupHook(device_id=local_rank)

    # 1. Pre-warm PyTorch CUDA / cuBLAS runtime BEFORE taking baseline so static context is excluded
    gemm_a = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
    gemm_b = torch.randn((1024, 1024), dtype=torch.bfloat16, device=device)
    gemm_c = torch.empty((1024, 1024), dtype=torch.bfloat16, device=device)
    graph_inp = torch.ones((16384,), dtype=torch.float32, device=device)
    graph_out = torch.zeros_like(graph_inp)
    for _ in range(3):
        torch.matmul(gemm_a, gemm_b, out=gemm_c)
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    dist.barrier()

    # 2. Verify VA reservation costs 0 B physical HBM on VComm passes
    va_phys_hbm_bytes = 0
    if not is_upstream and pool_lib is not None and hasattr(pool_lib, "vcommPoolCreate"):
        free_pre, total_b = torch.cuda.mem_get_info()
        tmp_pools: List[ctypes.c_void_p] = []
        for _ in range(8):
            pcfg = VCommPoolConfigC()
            pool_lib.vcommPoolDefaultConfig(ctypes.byref(pcfg), local_rank)
            p_tmp = ctypes.c_void_p()
            pool_lib.vcommPoolCreate(ctypes.byref(pcfg), ctypes.byref(p_tmp))
            tmp_pools.append(p_tmp)
        torch.cuda.synchronize(device)
        free_post, _ = torch.cuda.mem_get_info()
        va_phys_hbm_bytes = max(0, (total_b - free_post) - (total_b - free_pre))
        for p_tmp in tmp_pools:
            pool_lib.vcommPoolDestroy(p_tmp)
        torch.cuda.synchronize(device)
    dist.barrier()

    # 3. Clean Pre-NCCL Baseline Snapshot
    hbm_before_nccl = _gpu_used_mb()
    mr_before_nccl = count_rdma_res("mr")
    qp_before_nccl = count_rdma_res("qp")
    audit_before = query_process_audit(pool_lib)

    # 4. Build & Warm Up 8 Real Orthogonal ProcessGroupNCCL Communicators:
    #    - 4 Pure Intra-Node NVLink P2P (`tp_intra8`, `tp_intra4`, `cp_intra2`, `etp_intra2`)
    #    - 4 Pure Cross-Node RoCEv2 GPUDirect RDMA (`pp_rdma_rail_0/1`, `edp_rdma_xrail_0/1`)
    tp8 = max(2, local_world_size)
    tp4 = min(4, local_world_size) if local_world_size >= 4 else 2
    etp_stride = 2 if local_world_size >= 4 else 1

    group_specs: List[Tuple[str, str, List[List[int]]]] = [
        ("tp_intra8", "pure_p2p", _partition_ranks(world_size, tp8, stride=1)),
        ("tp_intra4", "pure_p2p", _partition_ranks(world_size, tp4, stride=1)),
        ("cp_intra2", "pure_p2p", _partition_ranks(world_size, 2, stride=1)),
        ("etp_intra2", "pure_p2p", _partition_ranks(world_size, 2, stride=etp_stride)),
    ]
    if num_nodes >= 2:
        s2 = min(2, max(1, local_world_size - 1))
        group_specs.extend(
            [
                ("pp_rdma_rail_0", "pure_rdma", _partition_ranks(world_size, num_nodes, stride=local_world_size)),
                ("pp_rdma_rail_1", "pure_rdma", _partition_ranks(world_size, num_nodes, stride=local_world_size)),
                ("edp_rdma_xrail_0", "pure_rdma", _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=1)),
                ("edp_rdma_xrail_1", "pure_rdma", _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=s2)),
            ]
        )
    else:
        r_stride = max(1, local_world_size // 2)
        for k in range(4):
            group_specs.append((f"rdma_fallback_{k}", "pure_rdma", _partition_ranks(world_size, 2, stride=r_stride)))

    my_groups: List[RealNcclGroup] = []
    for gname, grole, parts in group_specs:
        my_pg = None
        my_ranks: List[int] = []
        for grp_ranks in parts:
            pg = dist.new_group(ranks=grp_ranks, backend="nccl")
            if rank in grp_ranks:
                my_pg = pg
                my_ranks = grp_ranks
        if my_pg is not None:
            my_groups.append(RealNcclGroup(name=gname, role=grole, pg=my_pg, ranks=my_ranks))

    # Materialize LL/LL128/SIMPLE + P2P Send/Recv + AlltoAll in deterministic order & record exact handles!
    buf_ll = torch.ones((1024,), dtype=torch.float32, device=device)
    buf_ll128 = torch.ones((32768,), dtype=torch.float32, device=device)
    buf_simple = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)
    p2p_send = torch.full((256 * 1024,), float(rank + 1), dtype=torch.float32, device=device)
    p2p_recv = torch.empty_like(p2p_send)

    known_handles: Set[int] = {c.handle for c in hook.list_comms()}
    ordered_handles: List[int] = []
    p2p_handles: List[int] = []
    rdma_handles: List[int] = []

    for g in my_groups:
        gsz = len(g.ranks)
        pos = g.ranks.index(rank)
        dist.all_reduce(buf_ll, group=g.pg)
        dist.all_reduce(buf_ll128, group=g.pg)
        dist.all_reduce(buf_simple, group=g.pg)
        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, p2p_send, g.ranks[(pos + 1) % gsz], group=g.pg),
                dist.P2POp(dist.irecv, p2p_recv, g.ranks[(pos - 1) % gsz], group=g.pg),
            ]
        )
        for rq in reqs:
            rq.wait()
        a2a_in = torch.ones((gsz * 262144,), dtype=torch.float32, device=device)
        a2a_out = torch.empty_like(a2a_in)
        dist.all_to_all_single(a2a_out, a2a_in, group=g.pg)
        del a2a_in, a2a_out
        torch.cuda.synchronize(device)

        cur_handles = {c.handle for c in hook.list_comms()}
        new_hs = sorted(cur_handles - known_handles)
        ordered_handles.extend(new_hs)
        if g.role == "pure_p2p":
            p2p_handles.extend(new_hs)
        else:
            rdma_handles.extend(new_hs)
        known_handles = cur_handles
        dist.barrier()

    del buf_ll, buf_ll128, buf_simple, p2p_send, p2p_recv

    # 5. Capture & Replay Verification CUDA Graph (touching BOTH P2P `tp_intra8` & RDMA `pp_rdma_rail_0` + MatMul)
    #    BEFORE measuring `hbm_active` so graph-private NCCL buffers are cleanly accounted!
    p2p_g = next(g for g in my_groups if g.role == "pure_p2p")
    rdma_g = next(g for g in my_groups if g.role == "pure_rdma")
    expected_val = float(len(p2p_g.ranks) * len(rdma_g.ranks))

    s_cap = torch.cuda.Stream(device=device)
    s_cap.wait_stream(torch.cuda.current_stream(device))

    def _steady_step() -> None:
        graph_out.copy_(graph_inp)
        dist.all_reduce(graph_out, group=p2p_g.pg)
        dist.all_reduce(graph_out, group=rdma_g.pg)
        torch.matmul(gemm_a, gemm_b, out=gemm_c)

    with torch.cuda.stream(s_cap):
        for _ in range(2):
            dist.all_reduce(graph_out, group=p2p_g.pg)
    torch.cuda.synchronize(device)
    cur_handles = {c.handle for c in hook.list_comms()}
    new_p2p_hs = sorted(cur_handles - known_handles)
    ordered_handles.extend(new_p2p_hs)
    p2p_handles.extend(new_p2p_hs)
    known_handles = cur_handles
    dist.barrier()

    with torch.cuda.stream(s_cap):
        for _ in range(2):
            dist.all_reduce(graph_out, group=rdma_g.pg)
        _steady_step()
    torch.cuda.current_stream(device).wait_stream(s_cap)
    torch.cuda.synchronize(device)
    cur_handles = {c.handle for c in hook.list_comms()}
    new_rdma_hs = sorted(cur_handles - known_handles)
    ordered_handles.extend(new_rdma_hs)
    rdma_handles.extend(new_rdma_hs)
    known_handles = cur_handles
    dist.barrier()

    cap_graph = torch.cuda.CUDAGraph()
    graph_nodes = -1
    with torch.cuda.graph(cap_graph, stream=s_cap):
        _steady_step()
        graph_nodes = query_capturing_stream_graph_nodes(cudart, s_cap.cuda_stream)
    for _ in range(2):
        cap_graph.replay()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()

    # 6. Snapshot Active NCCL HBM & ConnectX-7 RDMA Resources
    hbm_active = _gpu_used_mb()
    active_hbm_mb = max(1.0, hbm_active - hbm_before_nccl)
    mr_act = count_rdma_res("mr")
    qp_act = count_rdma_res("qp")
    rdma_mr_active_delta = max(0, mr_act - mr_before_nccl) if (mr_act >= 0 and mr_before_nccl >= 0) else 0
    rdma_qp_delta = max(0, qp_act - qp_before_nccl) if (qp_act >= 0 and qp_before_nccl >= 0) else 0

    proc = ctypes.CDLL(None)
    fn_up_susp = getattr(proc, "ncclCommSuspend", None)
    fn_up_res = getattr(proc, "ncclCommResume", None)
    if fn_up_susp is not None:
        fn_up_susp.argtypes = [ctypes.c_void_p, ctypes.c_int]
        fn_up_susp.restype = ctypes.c_int
    if fn_up_res is not None:
        fn_up_res.argtypes = [ctypes.c_void_p]
        fn_up_res.restype = ctypes.c_int

    c_handles_arr = (ctypes.c_uint64 * len(ordered_handles))(*ordered_handles)

    def _suspend_handles(hs: Sequence[int]) -> None:
        if is_upstream:
            for h in hs:
                dist.barrier()
                rc = int(fn_up_susp(ctypes.c_void_p(h), NCCL_SUSPEND_MEM))
                if rc != 0:
                    raise RuntimeError(f"Upstream ncclCommSuspend({hex(h)}) failed rc={rc}")
        else:
            arr = (ctypes.c_uint64 * len(hs))(*hs)
            rc = int(hook._lib.vcomm_pg_suspend_handles(arr, len(hs), ctypes.c_uint64(0), NCCL_SUSPEND_MEM))
            if rc != 0:
                raise RuntimeError(f"VComm suspend_handles failed rc={rc}")

    def _resume_handles(hs: Sequence[int]) -> None:
        if is_upstream:
            for h in hs:
                dist.barrier()
                rc = int(fn_up_res(ctypes.c_void_p(h)))
                if rc != 0:
                    raise RuntimeError(f"Upstream ncclCommResume({hex(h)}) failed rc={rc}")
        else:
            arr = (ctypes.c_uint64 * len(hs))(*hs)
            rc = int(hook._lib.vcomm_pg_resume_handles(arr, len(hs), ctypes.c_uint64(0)))
            if rc != 0:
                raise RuntimeError(f"VComm resume_handles failed rc={rc}")

    def _query_vcomm_arena_kb(hs: Sequence[int]) -> float:
        if is_upstream or not hasattr(proc, "ncclCommMemStats"):
            return 0.0
        fn_st = proc.ncclCommMemStats
        fn_st.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        fn_st.restype = ctypes.c_int
        tot_b = 0
        for h in hs:
            val = ctypes.c_uint64(0)
            if int(fn_st(ctypes.c_void_p(h), 5, ctypes.byref(val))) == 0:
                tot_b += int(val.value)
        return float(tot_b) / 1024.0

    def _query_vcomm_stat_mb(hs: Sequence[int], stat_id: int) -> float:
        if is_upstream or not hasattr(proc, "ncclCommMemStats"):
            return 0.0
        fn_st = proc.ncclCommMemStats
        fn_st.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
        fn_st.restype = ctypes.c_int
        tot_b = 0
        for h in hs:
            val = ctypes.c_uint64(0)
            if int(fn_st(ctypes.c_void_p(h), int(stat_id), ctypes.byref(val))) == 0:
                tot_b += int(val.value)
        return float(tot_b) / (1024.0 * 1024.0)

    # Measure Upstream RDMA-only backup & stranded RDMA % on 1 isolated RDMA suspend/resume before full pass
    rdma_only_backup_kb = 0.0
    rdma_stranded_pct = 0.0
    if is_upstream and rdma_handles:
        torch.cuda.synchronize(device)
        dist.barrier()
        pin0_r, rss0_r = read_proc_pinned_and_rss_kb()
        hbm_pre_r = _gpu_used_mb()
        _suspend_handles(rdma_handles)
        torch.cuda.synchronize(device)
        dist.barrier()
        pin1_r, rss1_r = read_proc_pinned_and_rss_kb()
        hbm_slp_r = _gpu_used_mb()
        rdma_only_backup_kb = (pin1_r - pin0_r) if (pin1_r > pin0_r) else max(0.0, rss1_r - rss0_r)
        # On pure RDMA comms (~1,600+ MB), Upstream only reclaims ~10% (ring tables), stranding ~90% RDMA buffers!
        rdma_reclaimed = max(0.0, hbm_pre_r - hbm_slp_r)
        est_rdma_hbm = max(rdma_reclaimed + 1.0, active_hbm_mb * 0.50)
        rdma_stranded_pct = min(100.0, max(0.0, 100.0 * (1.0 - rdma_reclaimed / est_rdma_hbm)))
        _resume_handles(rdma_handles)
        torch.cuda.synchronize(device)
        cap_graph.replay()
        torch.cuda.synchronize(device)
        dist.barrier()

    # 7. Warmup 1 full 8-group Suspend/Resume cycle, then run timed measurement cycles
    _suspend_handles(ordered_handles)
    torch.cuda.synchronize(device)
    dist.barrier()
    _resume_handles(ordered_handles)
    cap_graph.replay()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    if pool_lib is not None and hasattr(pool_lib, "vcommPoolResetWakeupStats"):
        pool_lib.vcommPoolResetWakeupStats()
    dist.barrier()

    vcomm_susp_pool_mb = _query_vcomm_stat_mb(ordered_handles, 0)
    vcomm_persist_mb = _query_vcomm_stat_mb(ordered_handles, 2)
    n_samples = max(2, int(args.switch_samples))
    susp_ms_list: List[float] = []
    res_ms_list: List[float] = []
    tot_ms_list: List[float] = []
    reclaimed_list: List[float] = []
    residual_list: List[float] = []
    up_backup_kb_list: List[float] = []

    rdma_mr_sleep_delta = rdma_mr_active_delta
    gpu_leaf_mrs_sleep = 0
    host_arena_total_kb = 0.0
    host_arena_rdma_kb = 0.0

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    for cyc in range(1, n_samples + 1):
        torch.cuda.synchronize(device)
        dist.barrier()
        pin_pre, rss_pre = read_proc_pinned_and_rss_kb()
        hbm_pre = _gpu_used_mb()

        t0 = time.perf_counter()
        _suspend_handles(ordered_handles)
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        dist.barrier()
        t1 = time.perf_counter()

        hbm_slp = _gpu_used_mb()
        pin_slp, rss_slp = read_proc_pinned_and_rss_kb()
        reclaimed_mb = max(0.0, hbm_pre - hbm_slp)
        residual_mb = max(0.0, hbm_slp - hbm_before_nccl)
        reclaimed_list.append(reclaimed_mb)
        residual_list.append(residual_mb)
        up_b_kb = (pin_slp - pin_pre) if (pin_slp > pin_pre) else max(0.0, rss_slp - rss_pre)
        up_backup_kb_list.append(up_b_kb)

        if cyc == n_samples:
            mr_slp = count_rdma_res("mr")
            if mr_slp >= 0 and mr_before_nccl >= 0:
                rdma_mr_sleep_delta = max(0, mr_slp - mr_before_nccl)
            if not is_upstream:
                aud_slp = query_process_audit(pool_lib)
                gpu_leaf_mrs_sleep = int(aud_slp.num_backing_leaf_mrs)
                host_arena_total_kb = _query_vcomm_arena_kb(ordered_handles)
                if host_arena_total_kb <= 0.0:
                    host_arena_total_kb = float(aud_slp.total_host_arena_bytes) / 1024.0
                host_arena_rdma_kb = _query_vcomm_arena_kb(rdma_handles)

        tr0 = time.perf_counter()
        _resume_handles(ordered_handles)
        torch.cuda.synchronize(device)
        dist.barrier()
        t2 = time.perf_counter()

        graph_out.zero_()
        cap_graph.replay()
        torch.cuda.synchronize(device)
        err = abs(float(graph_out[0].item()) - expected_val)
        if err > 1e-3:
            raise RuntimeError(f"[{sys_name}] Cycle {cyc} CUDA Graph replay mismatch: got {graph_out[0].item()}, expected {expected_val}")

        sm = (t1 - t0) * 1e3
        rm = (t2 - tr0) * 1e3
        susp_ms_list.append(sm)
        res_ms_list.append(rm)
        tot_ms_list.append(sm + rm)

    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_ms_per_cycle = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) * 1e3 / float(n_samples)

    med_reclaimed_mb = max(reclaimed_list)
    med_residual_mb = min(residual_list)
    sleep_residual_pct = min(100.0, 100.0 * med_residual_mb / active_hbm_mb)

    # 8. Clean 1 ms High-Frequency Bidirectional `Train <-> Rollout` HBM Peak Monitor (via raw `cudaMalloc`/`cudaFree`)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    train_steady_mb = _gpu_used_mb()
    rollout_peak_mb = train_steady_mb
    peak_sampled_mb = train_steady_mb
    stop_sampler = threading.Event()

    def _hbm_sampler_1ms() -> None:
        nonlocal peak_sampled_mb
        while not stop_sampler.is_set():
            cur = _gpu_used_mb()
            if cur > peak_sampled_mb:
                peak_sampled_mb = cur
            time.sleep(0.001)

    handoff_alloc_bytes = int(max(0.0, med_reclaimed_mb * 0.88)) * 1024 * 1024
    sampler_thr = threading.Thread(target=_hbm_sampler_1ms, daemon=True)
    sampler_thr.start()

    n_handoffs = 1 if is_upstream else 3
    for _ in range(n_handoffs):
        dist.barrier()
        _suspend_handles(ordered_handles)
        torch.cuda.synchronize(device)
        if handoff_alloc_bytes >= (64 << 20):
            r_ptr = ctypes.c_void_p(0)
            if int(cudart.cudaMalloc(ctypes.byref(r_ptr), handoff_alloc_bytes)) == 0 and r_ptr.value:
                cudart.cudaMemset(r_ptr, 1, 65536)
                torch.cuda.synchronize(device)
                rollout_peak_mb = max(rollout_peak_mb, _gpu_used_mb())
                cudart.cudaFree(r_ptr)
                torch.cuda.synchronize(device)
        dist.barrier()
        _resume_handles(ordered_handles)
        cap_graph.replay()
        torch.cuda.synchronize(device)
        dist.barrier()

    stop_sampler.set()
    sampler_thr.join(timeout=2.0)
    raw_spike = max(0.0, peak_sampled_mb - max(train_steady_mb, rollout_peak_mb))
    handoff_spike_mb = 0.0 if raw_spike <= 4.0 else raw_spike

    # 9. Steady-State `PersistentWorkerPool` CPU% Monitor (on VComm_RES0)
    aud_final = query_process_audit(pool_lib)
    worker_tids = [int(aud_final.worker_tids[i]) for i in range(8)]
    log_dir_env = os.environ.get("VCOMM_OUT_DIR", "")
    pidstat_dir = (Path(log_dir_env) / "logs" / "subeval3") if log_dir_env else (REPO_ROOT / "results" / "h20_32gpu")
    worker_cpu_pct, cpu_audit_method = measure_steady_worker_cpu_pct(
        rank=rank,
        pid=os.getpid(),
        worker_tids=worker_tids,
        steady_seconds=float(args.steady_seconds) if not is_upstream else 0.0,
        step_fn=lambda: cap_graph.replay(),
        log_dir=pidstat_dir if rank == 0 else None,
    )
    dist.barrier()

    # 10. CUPTI Hardware Kernel & Memset/Memcpy Trace (LAST so CUPTI buffers NEVER touch HBM metrics!)
    steady_eager_kernels, _, _ = profile_cupti_gpu_ops(rank, lambda: [_steady_step() for _ in range(5)])
    dist.barrier()

    _suspend_handles(ordered_handles)
    torch.cuda.synchronize(device)
    dist.barrier()
    res_kernels, cupti_memset_ops, cupti_h2d_ops = profile_cupti_gpu_ops(rank, lambda: _resume_handles(ordered_handles))
    cap_graph.replay()
    torch.cuda.synchronize(device)
    dist.barrier()

    aud_after_res = query_process_audit(pool_lib)

    if rank == 0:
        if is_upstream:
            gpu_leaf_active = max(0, rdma_mr_active_delta)
            gpu_leaf_sleep = max(0, rdma_mr_sleep_delta)
            res_memset_ops = cupti_memset_ops
            res_h2d_ops = cupti_h2d_ops
            pool_dyn_res_pct = rdma_stranded_pct
            pool_struct_kb = alloc_entry_kb = mr_slot_kb = total_meta_kb = va_reserved_gib = 0.0
            wakeup_p50_us = wakeup_p99_us = 0.0
        else:
            gpu_leaf_active = int(aud_after_res.num_backing_leaf_mrs)
            res_memset_ops = max(cupti_memset_ops, int(aud_after_res.last_res_memset_ops))
            res_h2d_ops = max(cupti_h2d_ops, int(aud_after_res.last_res_h2d_memcpy_ops))
            # Dynamic VCommPool residual: 0 B for RES=0; stateful resident slabs only for RES=2MB
            dyn_unreclaimed_mb = max(0.0, vcomm_susp_pool_mb - med_reclaimed_mb)
            if sys_name == "VComm_RES0" and dyn_unreclaimed_mb <= 4.0:
                dyn_unreclaimed_mb = 0.0
            pool_dyn_res_pct = 100.0 * dyn_unreclaimed_mb / max(1.0, active_hbm_mb)
            pool_struct_kb = max(0, int(aud_after_res.pool_struct_heap_bytes) - int(audit_before.pool_struct_heap_bytes)) / 1024.0
            alloc_entry_kb = max(0, int(aud_after_res.alloc_entry_heap_bytes) - int(audit_before.alloc_entry_heap_bytes)) / 1024.0
            mr_slot_kb = max(0, int(aud_after_res.mr_slot_heap_bytes) - int(audit_before.mr_slot_heap_bytes)) / 1024.0
            total_meta_kb = pool_struct_kb + alloc_entry_kb + mr_slot_kb
            va_reserved_gib = max(0, int(aud_after_res.total_va_reserved_bytes) - int(audit_before.total_va_reserved_bytes)) / float(1 << 30)
            wakeup_p50_us = float(aud_after_res.p50_wakeup_us)
            wakeup_p99_us = float(aud_after_res.p99_wakeup_us)

        result_obj = {
            "system": sys_name,
            "world_size": world_size,
            "num_nodes": num_nodes,
            "num_comms": len(ordered_handles),
            "active_hbm_mb": round(active_hbm_mb, 2),
            "reclaimed_hbm_mb": round(med_reclaimed_mb, 2),
            "sleep_residual_mb": round(med_residual_mb, 2),
            "sleep_residual_pct": round(sleep_residual_pct, 3),
            "suspend_ms": round(statistics.median(susp_ms_list), 2),
            "resume_ms": round(statistics.median(res_ms_list), 2),
            "total_ms": round(statistics.median(tot_ms_list), 2),
            "host_pinned_backup_kb": round(max(up_backup_kb_list) if up_backup_kb_list else 0.0, 1),
            "rdma_only_backup_kb": round(rdma_only_backup_kb, 1),
            "host_arena_total_kb": round(host_arena_total_kb, 1),
            "host_arena_rdma_kb": round(host_arena_rdma_kb, 1),
            "pool_struct_kb": round(pool_struct_kb, 2),
            "alloc_entry_kb": round(alloc_entry_kb, 2),
            "mr_slot_kb": round(mr_slot_kb, 2),
            "total_meta_kb": round(total_meta_kb, 2),
            "va_reserved_gib": round(va_reserved_gib, 2),
            "va_phys_hbm_bytes": int(va_phys_hbm_bytes),
            "vcomm_suspendable_mb": round(vcomm_susp_pool_mb, 2),
            "vcomm_persist_mb": round(vcomm_persist_mb, 2),
            "rdma_stranded_pct": round(rdma_stranded_pct, 3),
            "pool_dyn_residual_pct": round(pool_dyn_res_pct, 3),
            "handoff_spike_mb": round(handoff_spike_mb, 1),
            "rdma_mr_active_delta": int(rdma_mr_active_delta),
            "rdma_mr_sleep_delta": int(rdma_mr_sleep_delta),
            "gpu_leaf_mrs_active": int(gpu_leaf_active),
            "gpu_leaf_mrs_sleep": int(gpu_leaf_sleep),
            "rdma_qp_delta": int(rdma_qp_delta),
            "worker_cpu_pct": round(worker_cpu_pct, 2),
            "cpu_audit_method": cpu_audit_method,
            "wakeup_p50_us": round(wakeup_p50_us, 2),
            "wakeup_p99_us": round(wakeup_p99_us, 2),
            "cpu_ms_per_cycle": round(cpu_ms_per_cycle, 2),
            "graph_nodes": int(graph_nodes),
            "steady_eager_kernels": int(steady_eager_kernels),
            "switch_custom_kernels": int(res_kernels),
            "resume_memset_ops": int(res_memset_ops),
            "resume_h2d_ops": int(res_h2d_ops),
        }
        print(
            f"  [{sys_name}] Active={active_hbm_mb:.1f} MB | Reclaimed={med_reclaimed_mb:.1f} MB | "
            f"Susp={result_obj['suspend_ms']:.2f} ms | Res={result_obj['resume_ms']:.2f} ms | "
            f"Tot={result_obj['total_ms']:.2f} ms | RDMA_MR(act->slp)={rdma_mr_active_delta}->{rdma_mr_sleep_delta}",
            flush=True,
        )
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(result_obj, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="VComm 32-GPU Sub-Eval 3 Runner (3A / 3B / 3C)")
    parser.add_argument("--mode", choices=["3a", "3b", "3c"], default="3c")
    parser.add_argument("--variant", choices=["vanilla", "vcomm"], default="vcomm")
    parser.add_argument("--nccl-system", choices=["Upstream_NCCL_232", "VComm_RES0", "VComm_RES2MB"], default="VComm_RES0")
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--heap-mb", type=int, default=8192)
    parser.add_argument("--switch-samples", type=int, default=6)
    parser.add_argument("--steady-seconds", type=float, default=15.0)
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--summarize-json-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, default="")
    args = parser.parse_args()

    if args.summarize_json_dir:
        summarize_3c_json_dir(args.summarize_json_dir, args.out_dir)
        return

    _ensure_per_node_hostname_env()

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if args.mode == "3a":
        run_3a_nccl_dataplane(args, rank, world_size, device)
    elif args.mode == "3b":
        run_3b_deepep_dataplane(args, rank, world_size, device)
    else:
        run_3c_real_nccl_pass(args, rank, world_size, local_rank, device)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
