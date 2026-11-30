#!/usr/bin/env python3
"""
Zero-SSH H20 Multi-Node VComm Resume 5-Stage Microsecond Breakdown Orchestrator.

Measures the EXACT missing VComm data for the Resume Breakdown figure
(apples-to-apples with Upstream NCCL v2.32.7 `m2_1_k1_resume_breakdown.csv`):
  - Runs `vcomm_nccl_e2e_bench --ncomms K --batch 1 --mode suspend` across all
    `NUM_NODES x GPUS_PER_NODE` GPUs (default 4x8 = 32 GPUs; also supports 2x8 = 16 GPUs)
    with `VCOMM_RESUME_PROF=1` (pure `std::chrono::steady_clock`, zero NCCL_DEBUG bloat).
  - Auto-syncs and incrementally rebuilds `libnccl.so.2.32.7` + `vcomm_nccl_e2e_bench`
    on all nodes if `/opt/vcomm` does not yet contain `VCOMM_RESUME_PROF`.
  - Extracts all 5 aligned Resume stages (R1, R2_3, R4a, R4b [cnt/avg/max], R5, R_TOT),
    plus `vcommPool` internal timings, HBM reclamation %, CUDA Graph verification, and
    256 MB AllReduce / P2P bandwidth.
  - Optionally runs:
      * A clean `VCOMM_RESUME_PROF=0` timing pass to confirm ~0 ms profiling overhead.
      * A 2-GPU single-node low-contention reference pass (1 peer import/rank) to anchor
        the uncontended `cuMemImport+Map` baseline on H20.
  - Saves CSVs into `${VCOMM_OUT_DIR}/results/`, prints a copy-pasteable summary, and
    automatically renders `fig_resume_breakdown_k1.{pdf,png}` if matplotlib is installed.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from zero_ssh_coordinator import ClusterController, collect_node_hardware_profile


# Real 32-GPU H20 Upstream NCCL v2.32.7 reference (for live side-by-side console report)
UPSTREAM_REF = {
    "R1": 262.35,
    "R2_3": 64.83,
    "R4a": 307.55,
    "R4b": 5020.35,
    "R4b_cnt": 57,
    "R4b_avg": 88.08,
    "R4b_max": 292.10,
    "R5": 1972.17,
    "R_TOT": 7627.25,
    "reclaim_pct": 29.89,
    "reclaimed_mb": 434.0,
}

PROF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([-+]?\d+(?:\.\d+)?)")
NCCL_TS_RE = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\.(\d{6})\]_")


def _parse_nccl_ts_ms(line: str) -> Optional[float]:
    m = NCCL_TS_RE.search(line)
    if not m:
        return None
    hh, mm, ss, us = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return ((hh * 3600 + mm * 60 + ss) * 1000.0) + (us / 1000.0)


def parse_upstream_nccl_resume_log(
    log_text: str,
    measured_resume_ms: Optional[float] = None,
    nranks: int = 16,
    local_ranks: int = 8,
) -> Optional[Dict[str, Any]]:
    """
    Parse Rank-0 microsecond-timestamped stock Upstream NCCL v2.32.7 log
    (NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ALLOC,PROXY, format '[%T.%6f]_')
    into the exact 5 Resume stages (R1, R2_3, R4a, R4b [cnt/avg/max], R5, R_TOT).
    """
    cycles: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    day_offset_ms = 0.0
    prev_raw_ts: Optional[float] = None

    for ln in log_text.splitlines():
        raw_ts = _parse_nccl_ts_ms(ln)
        if raw_ts is None:
            continue
        if prev_raw_ts is not None and raw_ts + 60000.0 < prev_raw_ts:
            day_offset_ms += 86400000.0
        prev_raw_ts = raw_ts
        ts = raw_ts + day_offset_ms

        if "ncclCommResume: rank 0 resuming all resources" in ln:
            cur = {
                "t_start": ts,
                "t_local_done": None,
                "t_all_resumed": None,
                "local_entries": 0,
                "peer_entries": 0,
                "uds_starts": [],
                "uds_ends": [],
            }
            continue
        if cur is None:
            continue

        if "MemManager: rank 0 resumed " in ln and "local entries, waiting at barrier" in ln:
            cur["t_local_done"] = ts
            m_loc = re.search(r"resumed\s+(\d+)\s+local entries", ln)
            if m_loc:
                cur["local_entries"] = int(m_loc.group(1))
        elif "ProxyCall UDS comm" in ln and "- DONE" not in ln and cur["t_local_done"] is not None and cur["t_all_resumed"] is None:
            cur["uds_starts"].append(ts)
        elif "UDS: ClientGetFd handle" in ln and cur["t_local_done"] is not None and cur["t_all_resumed"] is None:
            cur["uds_ends"].append(ts)
        elif "MemManager: rank 0 resumed " in ln and "peer entries" in ln:
            cur["t_all_resumed"] = ts
            m_both = re.search(r"resumed\s+(\d+)\s+local\s+\+\s+(\d+)\s+peer entries", ln)
            if m_both:
                cur["local_entries"] = int(m_both.group(1))
                cur["peer_entries"] = int(m_both.group(2))
            cycles.append(cur)
            cur = None

    if not cycles:
        return None
    # Prefer the steady-state cycle (last cycle when >= 2 iters)
    cyc = cycles[-1]
    t0 = cyc["t_start"]
    t_loc = cyc["t_local_done"]
    t_all = cyc["t_all_resumed"]
    if t_loc is None or t_all is None:
        return None

    starts: List[float] = cyc["uds_starts"]
    ends: List[float] = cyc["uds_ends"]
    n_ops = min(len(starts), len(ends))

    r1_ms = max(0.0, t_loc - t0)
    if n_ops > 0:
        r23_ms = max(0.0, starts[0] - t_loc)
        r4a_ops = [max(0.0, ends[i] - starts[i]) for i in range(n_ops)]
        r4b_ops = [
            max(0.0, (starts[i + 1] if i + 1 < n_ops else t_all) - ends[i])
            for i in range(n_ops)
        ]
        r4a_ms = sum(r4a_ops)
        r4b_ms = sum(r4b_ops)
        r4a_avg = r4a_ms / n_ops
        r4a_max = max(r4a_ops)
        r4b_avg = r4b_ms / n_ops
        r4b_max = max(r4b_ops)
    else:
        r23_ms = max(0.0, t_all - t_loc)
        r4a_ms = r4b_ms = r4a_avg = r4a_max = r4b_avg = r4b_max = 0.0

    pre_barrier_ms = max(0.0, t_all - t0)
    r_tot_ms = measured_resume_ms if (measured_resume_ms is not None and measured_resume_ms >= pre_barrier_ms) else pre_barrier_ms
    r5_ms = max(0.0, r_tot_ms - pre_barrier_ms)

    return {
        "nRanks": float(nranks),
        "localRanks": float(local_ranks),
        "local_entries": int(cyc["local_entries"]),
        "peer_entries": int(cyc["peer_entries"] or n_ops),
        "R1_ms": r1_ms,
        "R2_3_ms": r23_ms,
        "R4a_ms": r4a_ms,
        "R4a_cnt": float(n_ops),
        "R4a_avg_ms": r4a_avg,
        "R4a_max_ms": r4a_max,
        "R4b_ms": r4b_ms,
        "R4b_cnt": float(n_ops),
        "R4b_avg_ms": r4b_avg,
        "R4b_max_ms": r4b_max,
        "R5_ms": r5_ms,
        "R_TOT_ms": r_tot_ms,
    }


def write_upstream_breakdown_csv(
    csv_path: Path,
    sample: Dict[str, Any],
    suspend_ms: float,
    gpus_per_node: int,
) -> None:
    """Write `upstream_k1_resume_breakdown.csv` with the exact same schema as `m2_1_k1_resume_breakdown.csv`."""
    r1 = sample["R1_ms"]
    r23 = sample["R2_3_ms"]
    r4a = sample["R4a_ms"]
    r4b = sample["R4b_ms"]
    r5 = sample["R5_ms"]
    rtot = sample["R_TOT_ms"]
    denom = max(rtot, 1e-6)
    nranks = int(round(sample.get("nRanks", 16)))
    local_ranks = int(round(sample.get("localRanks", gpus_per_node)))
    loc_cnt = int(sample.get("local_entries", 0))
    peer_cnt = int(round(sample.get("R4b_cnt", 0)))

    rows = [
        {
            "phase": "Suspend",
            "stage_id": "S0",
            "stage_name": f"Suspend_Total_Local{loc_cnt}_Peer{peer_cnt}",
            "call_count": loc_cnt + peer_cnt,
            "latency_ms": f"{suspend_ms:.2f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": "0.00",
            "root_cause": f"{loc_cnt} discrete cuMemUnmap/Release + sync D2H cudaMemcpy + {peer_cnt} peer unmap",
        },
        {
            "phase": "Resume",
            "stage_id": "R1",
            "stage_name": f"Stage1_Local_{loc_cnt}_VMM_CreateMap_H2D",
            "call_count": loc_cnt,
            "latency_ms": f"{r1:.2f}",
            "avg_ms": f"{(r1 / max(loc_cnt, 1)):.2f}",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r1 / denom:.2f}",
            "root_cause": f"{loc_cnt} discrete cuMemCreate/Map + sync H2D cudaMemcpy",
        },
        {
            "phase": "Resume",
            "stage_id": "R2_3",
            "stage_name": f"Stage2_3_Barrier_And_{nranks}Rank_ON2_HandleExchange",
            "call_count": nranks,
            "latency_ms": f"{r23:.2f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r23 / denom:.2f}",
            "root_cause": f"bootstrapBarrier(0xBEEF) + O(N^2) bootstrapSend/Recv across all {nranks} ranks",
        },
        {
            "phase": "Resume",
            "stage_id": "R4a",
            "stage_name": "Stage4a_Serial_UDS_GetFd_RPC",
            "call_count": peer_cnt,
            "latency_ms": f"{r4a:.2f}",
            "avg_ms": f"{sample.get('R4a_avg_ms', 0.0):.2f}",
            "max_ms": f"{sample.get('R4a_max_ms', 0.0):.2f}",
            "pct_of_resume": f"{100.0 * r4a / denom:.2f}",
            "root_cause": "Serial UDS RPC to peer proxy thread calling cuMemExportToShareableHandle under RM lock contention",
        },
        {
            "phase": "Resume",
            "stage_id": "R4b",
            "stage_name": "Stage4b_Serial_cuMemImport_cuMemMap_SetAccess",
            "call_count": peer_cnt,
            "latency_ms": f"{r4b:.2f}",
            "avg_ms": f"{sample.get('R4b_avg_ms', 0.0):.2f}",
            "max_ms": f"{sample.get('R4b_max_ms', 0.0):.2f}",
            "pct_of_resume": f"{100.0 * r4b / denom:.2f}",
            "root_cause": (
                f"PRIMARY BOTTLENECK: {local_ranks} GPUs/node x {peer_cnt} handles = {local_ranks * peer_cnt} "
                f"concurrent cross-GPU P2P ioctls serialized on NVIDIA RM lock & NVLink TLB shootdown"
            ),
        },
        {
            "phase": "Resume",
            "stage_id": "R5",
            "stage_name": "Stage5_Final_Barrier_Straggler_Wait",
            "call_count": nranks,
            "latency_ms": f"{r5:.2f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r5 / denom:.2f}",
            "root_cause": f"Unbalanced {local_ranks}-GPU RM lock tail latency across {nranks} ranks waiting at bootstrapBarrier(0xCAFE)",
        },
        {
            "phase": "Resume",
            "stage_id": "R_TOT",
            "stage_name": "Resume_Total_Measured",
            "call_count": loc_cnt + peer_cnt,
            "latency_ms": f"{rtot:.2f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": "100.00",
            "root_cause": f"Stage 4b + Stage 5 account for {r4b + r5:.2f} ms ({100.0 * (r4b + r5) / denom:.2f}%) of total Resume latency",
        },
    ]

    fieldnames = [
        "phase", "stage_id", "stage_name", "call_count",
        "latency_ms", "avg_ms", "max_ms", "pct_of_resume", "root_cause",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _default_master_ip() -> str:
    env_ip = os.environ.get("MASTER_IP", "").strip()
    if env_ip:
        return env_ip
    hw = collect_node_hardware_profile()
    lip = hw.get("local_ip", "")
    if lip and lip != "127.0.0.1":
        return lip
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "bond1"], text=True, stderr=subprocess.DEVNULL
        )
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 4:
                return parts[3].split("/")[0]
    except Exception:
        pass
    return "127.0.0.1"


def parse_prof_lines(text: str) -> List[Dict[str, float]]:
    samples: List[Dict[str, float]] = []
    for ln in text.splitlines():
        if "[VCOMM_RESUME_PROF]" not in ln:
            continue
        row: Dict[str, float] = {}
        for k, v in PROF_KV_RE.findall(ln):
            row[k] = float(v)
        if "R_TOT_ms" in row:
            samples.append(row)
    return samples


def parse_csv_summary(stdout_text: str) -> Optional[Dict[str, Any]]:
    cols = [
        "label", "mode", "nranks", "ncomms", "batch_api", "init_ms",
        "active_hbm_mb", "reclaimed_hbm_mb", "residual_hbm_mb", "reclaim_pct",
        "steady_suspend_ms", "steady_resume_ms", "steady_total_ms",
        "graph_pass", "graph_total", "allreduce_busbw_gbs", "p2p_bibw_gbs",
    ]
    for ln in stdout_text.splitlines():
        if ln.startswith("CSV_SUMMARY,"):
            parts = ln.split(",")[1:]
            if len(parts) >= len(cols):
                out: Dict[str, Any] = {}
                for c, val in zip(cols, parts):
                    if c in ("label", "mode"):
                        out[c] = val.strip()
                    elif c in ("nranks", "ncomms", "batch_api", "graph_pass", "graph_total"):
                        out[c] = int(val.strip())
                    else:
                        out[c] = float(val.strip())
                return out
    return None


def pick_median_sample(samples: List[Dict[str, float]]) -> Tuple[Dict[str, float], int]:
    """Drop iter 0 (cold start) when >= 2 samples exist, and pick the steady iteration with median R_TOT_ms."""
    if not samples:
        raise ValueError("No [VCOMM_RESUME_PROF] samples captured!")
    steady_indexed = list(enumerate(samples))[1:] if len(samples) >= 2 else list(enumerate(samples))
    steady_indexed.sort(key=lambda kv: kv[1]["R_TOT_ms"])
    mid = len(steady_indexed) // 2
    iter_idx, chosen = steady_indexed[mid]
    return chosen, iter_idx


def ensure_instrumented_build(
    ctrl: ClusterController,
    node_ranks: List[int],
    repo_root: Path,
    force_rebuild: bool = False,
) -> None:
    """Sync latest repo onto worker nodes and rebuild libnccl.so.2.32.7 + vcomm_nccl_e2e_bench if needed."""
    force_flag = "1" if force_rebuild else "0"
    build_cmd = f"""
set -euo pipefail
cd "{repo_root}"
FORCE="{force_flag}"
NEED_BUILD=0
if [ "${{FORCE}}" = "1" ]; then
  NEED_BUILD=1
elif [ ! -f /opt/vcomm/lib/libnccl.so.2.32.7 ] || ! strings /opt/vcomm/lib/libnccl.so.2.32.7 | grep -q 'VCOMM_RESUME_PROF'; then
  NEED_BUILD=1
elif [ ! -x /opt/vcomm/bin/vcomm_nccl_e2e_bench ] || ! strings /opt/vcomm/bin/vcomm_nccl_e2e_bench | grep -q -- '--local-rank'; then
  NEED_BUILD=1
fi

if [ "${{NEED_BUILD}}" = "0" ]; then
  echo "[OK] /opt/vcomm already has VCOMM_RESUME_PROF + multi-GPU vcomm_nccl_e2e_bench"
  exit 0
fi

CUDA_HOME="${{CUDA_HOME:-/usr/local/cuda}}"
if [ ! -x "${{CUDA_HOME}}/bin/nvcc" ]; then
  for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
    if [ -x "${{cand}}/bin/nvcc" ]; then
      CUDA_HOME="${{cand}}"
      break
    fi
  done
fi
export CUDA_HOME
JOBS="$(nproc 2>/dev/null || echo 32)"
echo "[BUILD] Rebuilding VComm-NCCL (VCOMM_RESUME_PROF) + vcomm_nccl_e2e_bench (CUDA_HOME=${{CUDA_HOME}}, JOBS=${{JOBS}}) ..."

mkdir -p vcomm_pool/build vcomm_nccl/build/lib /opt/vcomm/lib /opt/vcomm/bin
if [ ! -f vcomm_pool/build/libvcomm_pool.so ]; then
  if [ -f /opt/vcomm/lib/libvcomm_pool.so ]; then
    cp -f /opt/vcomm/lib/libvcomm_pool.so vcomm_pool/build/libvcomm_pool.so
  else
    make -C vcomm_pool all CUDA_HOME="${{CUDA_HOME}}" GPU_ARCH=sm_90
  fi
fi
cp -f vcomm_pool/build/libvcomm_pool.so vcomm_nccl/build/lib/libvcomm_pool.so

make -C vcomm_nccl -j "${{JOBS}}" src.build \
  VCOMM_POOL_DIR="${{PWD}}/vcomm_pool" \
  CUDA_HOME="${{CUDA_HOME}}" \
  NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"

make -C benchmarks -B vcomm_nccl_e2e_bench \
  CUDA_HOME="${{CUDA_HOME}}" \
  NCCL_HOME="${{PWD}}/vcomm_nccl/build" \
  GPU_ARCH=sm_90

cp -f vcomm_pool/build/libvcomm_pool.so /opt/vcomm/lib/libvcomm_pool.so
cp -f vcomm_nccl/build/lib/libnccl.so.2.32.7 /opt/vcomm/lib/libnccl.so.2.32.7
ln -sf libnccl.so.2.32.7 /opt/vcomm/lib/libnccl.so.2
ln -sf libnccl.so.2 /opt/vcomm/lib/libnccl.so
cp -f benchmarks/vcomm_nccl_e2e_bench /opt/vcomm/bin/vcomm_nccl_e2e_bench
chmod +x /opt/vcomm/bin/vcomm_nccl_e2e_bench
echo "[OK] Installed instrumented libnccl.so.2.32.7 and vcomm_nccl_e2e_bench to /opt/vcomm"
"""
    print(f"\n=== [Build Check] Verifying VCOMM_RESUME_PROF build on nodes {node_ranks} ===", flush=True)
    res = ctrl.run_single_per_node(
        node_ranks,
        ["bash", "-lc", build_cmd],
        cwd=str(repo_root),
        timeout_sec=900.0,
        label="ensure_vcomm_resume_prof_build",
    )
    for nr, r in sorted(res.items()):
        tail = (r.get("stdout", "") + "\n" + r.get("stderr", "")).strip().splitlines()[-3:]
        print(f"  [Node {nr}] rc={r.get('rc')} elapsed={r.get('elapsed_s', 0):.1f}s | {' | '.join(tail)}", flush=True)
        if r.get("rc") != 0:
            raise RuntimeError(
                f"Build failed on Node {nr}:\nSTDOUT:\n{r.get('stdout', '')}\nSTDERR:\n{r.get('stderr', '')}"
            )


def write_breakdown_csv(
    csv_path: Path,
    sample: Dict[str, float],
    suspend_ms: float,
    gpus_per_node: int,
    cluster_max_r4b_op: float,
) -> None:
    """Write `vcomm_k1_resume_breakdown.csv` with the exact same schema as `m2_1_k1_resume_breakdown.csv`."""
    r1 = sample["R1_ms"]
    r23 = sample["R2_3_ms"]
    r4a = sample["R4a_ms"]
    r4b = sample["R4b_ms"]
    r5 = sample["R5_ms"]
    rtot = sample["R_TOT_ms"]
    denom = max(rtot, 1e-6)

    nranks = int(round(sample.get("nRanks", 32)))
    local_ranks = int(round(sample.get("localRanks", gpus_per_node)))
    r4a_cnt = int(round(sample.get("R4a_cnt", 0)))
    r4b_cnt = int(round(sample.get("R4b_cnt", 0)))
    superslabs = int(round(sample.get("superslabs", 0)))
    ctrl_kb = sample.get("ctrl_payload_kb", 0.0)

    rows = [
        {
            "phase": "Suspend",
            "stage_id": "S0",
            "stage_name": "VComm_Suspend_Total_ZeroCopy_SuperSlab_UmbrellaMR",
            "call_count": superslabs,
            "latency_ms": f"{suspend_ms:.3f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": "0.00",
            "root_cause": f"Zero-copy Scratch + compacted ctrl ({ctrl_kb:.1f} KB) + Umbrella MR dereg + SuperSlab VMM unmap",
        },
        {
            "phase": "Resume",
            "stage_id": "R1",
            "stage_name": "Stage1_Local_SuperSlab_VMM_Ctrl_UmbrellaMR_NVLS",
            "call_count": max(superslabs, 1),
            "latency_ms": f"{r1:.3f}",
            "avg_ms": f"{(r1 / max(superslabs, 1)):.3f}",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r1 / denom:.2f}",
            "root_cause": (
                f"pool={sample.get('R1_pool_ms', 0.0):.3f}ms "
                f"(vmm={sample.get('pool_vmm_ms', 0.0):.3f}ms, mr={sample.get('pool_mr_ms', 0.0):.3f}ms), "
                f"nvls={sample.get('R1_nvls_ms', 0.0):.3f}ms, ctrl_payload={ctrl_kb:.1f}KB"
            ),
        },
        {
            "phase": "Resume",
            "stage_id": "R2_3",
            "stage_name": "Stage2_3_IntraNode_DomainSlab_AllGather",
            "call_count": local_ranks,
            "latency_ms": f"{r23:.3f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r23 / denom:.2f}",
            "root_cause": f"Intra-node {local_ranks}-rank bootstrapIntraNodeAllGather only (no {nranks}-rank O(N^2) broadcast)",
        },
        {
            "phase": "Resume",
            "stage_id": "R4a",
            "stage_name": "Stage4a_Parallel_UDS_GetFd_RPC",
            "call_count": r4a_cnt,
            "latency_ms": f"{r4a:.3f}",
            "avg_ms": f"{sample.get('R4a_avg_ms', 0.0):.3f}",
            "max_ms": f"{sample.get('R4a_max_ms', 0.0):.3f}",
            "pct_of_resume": f"{100.0 * r4a / denom:.2f}",
            "root_cause": f"Parallel per-peer-PID UDS GetFd for {r4a_cnt} coalesced SuperSlab chunks",
        },
        {
            "phase": "Resume",
            "stage_id": "R4b",
            "stage_name": "Stage4b_Peer_SuperSlab_cuMemImport_Map_SetAccess",
            "call_count": r4b_cnt,
            "latency_ms": f"{r4b:.3f}",
            "avg_ms": f"{sample.get('R4b_avg_ms', 0.0):.3f}",
            "max_ms": f"{sample.get('R4b_max_ms', 0.0):.3f}",
            "pct_of_resume": f"{100.0 * r4b / denom:.2f}",
            "root_cause": (
                f"{local_ranks} GPUs/node x {r4b_cnt} SuperSlab chunks = {local_ranks * r4b_cnt} ioctls/node "
                f"(cluster_max_op={cluster_max_r4b_op:.3f}ms)"
            ),
        },
        {
            "phase": "Resume",
            "stage_id": "R5",
            "stage_name": "Stage5_Final_Barrier_Straggler_Wait",
            "call_count": nranks,
            "latency_ms": f"{r5:.3f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": f"{100.0 * r5 / denom:.2f}",
            "root_cause": f"Final {nranks}-rank bootstrapBarrier(0xCAFE) straggler wait",
        },
        {
            "phase": "Resume",
            "stage_id": "R_TOT",
            "stage_name": "Resume_Total_Measured",
            "call_count": r4b_cnt + max(superslabs, 1),
            "latency_ms": f"{rtot:.3f}",
            "avg_ms": "",
            "max_ms": "",
            "pct_of_resume": "100.00",
            "root_cause": f"Stage 4b + Stage 5 = {r4b + r5:.3f} ms ({100.0 * (r4b + r5) / denom:.2f}%)",
        },
    ]

    fieldnames = [
        "phase", "stage_id", "stage_name", "call_count",
        "latency_ms", "avg_ms", "max_ms", "pct_of_resume", "root_cause",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Zero-SSH H20 VComm 5-Stage Resume Microsecond Breakdown Evaluator"
    )
    ap.add_argument("--master-ip", default=_default_master_ip())
    ap.add_argument("--ctrl-port", type=int, default=int(os.environ.get("MASTER_CTRL_PORT", "29600")))
    ap.add_argument("--dist-port", type=int, default=int(os.environ.get("MASTER_DIST_PORT", "29620")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "4")))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    ap.add_argument("--k-list", default="1", help="Comma-separated comm counts to run, e.g. '1' or '1,2,4,8'")
    ap.add_argument("--iters", type=int, default=6, help="Suspend/Resume cycles (iter 0 = cold, iters 1..N-1 = steady)")
    ap.add_argument("--nvls-enable", type=int, default=1, choices=[0, 1], help="Match M2-1 NCCL_NVLS_ENABLE (default 1)")
    ap.add_argument("--force-rebuild", action="store_true", help="Force rebuild libnccl.so.2.32.7 + bench on all nodes")
    ap.add_argument("--no-timing-verify", action="store_true", help="Skip clean VCOMM_RESUME_PROF=0 overhead sanity pass")
    ap.add_argument("--no-1gpu-ref", action="store_true", help="Skip 2-GPU single-node low-contention cuMemImport ref")
    ap.add_argument(
        "--include-upstream",
        action="store_true",
        help="Also run stock Upstream NCCL 2.32.7 K=1 breakdown on the exact same cluster (auto-enabled when num_nodes != 4)",
    )
    ap.add_argument("--skip-upstream", action="store_true", help="Explicitly skip Upstream NCCL 2.32.7 even when num_nodes != 4")
    ap.add_argument("--out-dir", default=os.environ.get("VCOMM_OUT_DIR", str(REPO_ROOT.parent / "vcomm_eval_out")))
    args = ap.parse_args()

    k_list = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
    if 1 not in k_list:
        k_list.insert(0, 1)

    ctrl = ClusterController(master_ip=args.master_ip, ctrl_port=args.ctrl_port, num_nodes=args.num_nodes)
    ctrl.start_and_wait_for_workers(start_local_rank0=True)

    node_list = list(range(args.num_nodes))
    gpu_list = list(range(args.gpus_per_node))
    world_size = args.num_nodes * args.gpus_per_node

    try:
        ensure_instrumented_build(ctrl, node_list, REPO_ROOT, force_rebuild=args.force_rebuild)

        p0 = ctrl.profiles[0]
        sock_if = os.environ.get("NCCL_SOCKET_IFNAME", "").strip() or p0.get("socket_ifname", "bond1")
        gid_idx = os.environ.get("NCCL_IB_GID_INDEX", "").strip() or str(p0.get("gid_index", 3))
        ib_hca = os.environ.get("NCCL_IB_HCA", "").strip() or ",".join(p0.get("active_nics", []))
        if ib_hca and not ib_hca.startswith(("=", "^")):
            ib_hca = f"={ib_hca}"

        base_env: Dict[str, str] = {
            "LD_LIBRARY_PATH": f"/opt/vcomm/lib:{os.environ.get('LD_LIBRARY_PATH', '')}",
            "LD_PRELOAD": "/opt/vcomm/lib/libnccl.so.2.32.7",
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_NET_GDR_LEVEL": "SYS",
            "NCCL_NET_PLUGIN": "none",
            "NCCL_MNNVL_ENABLE": "0",
            "NCCL_NVLS_ENABLE": str(args.nvls_enable),
            "NCCL_SOCKET_IFNAME": sock_if,
            "NCCL_IB_GID_INDEX": str(gid_idx),
            "NCCL_IB_TC": os.environ.get("NCCL_IB_TC", "160"),
            "NCCL_IB_QPS_PER_CONNECTION": os.environ.get("NCCL_IB_QPS_PER_CONNECTION", "4"),
            "VCOMM_ENABLE_OFFLOAD": "1",
            "VCOMM_POOL_ENABLE_OFFLOAD": "1",
            "VCOMM_POOL_OPT_CTRL_COMPACT": "1",
            "VCOMM_POOL_OPT_SUPERSLAB": "1",
            "VCOMM_POOL_OPT_UMBRELLA": "1",
            "VCOMM_POOL_OPT_BATCH": "1",
            "VCOMM_POOL_STATEFUL_RESIDENT_MB": "0",
        }
        if ib_hca:
            base_env["NCCL_IB_HCA"] = ib_hca

        out_root = Path(args.out_dir).resolve()
        res_dir = out_root / "results"
        log_dir = out_root / "logs" / "vcomm_resume_breakdown"
        fig_dir = out_root / "figures"
        res_dir.mkdir(parents=True, exist_ok=True)
        log_dir.mkdir(parents=True, exist_ok=True)
        fig_dir.mkdir(parents=True, exist_ok=True)

        bench_bin = "/opt/vcomm/bin/vcomm_nccl_e2e_bench"
        port = args.dist_port

        summary_rows: List[Dict[str, Any]] = []
        raw_prof_rows: List[Dict[str, Any]] = []
        k1_chosen: Optional[Dict[str, float]] = None
        k1_summary: Optional[Dict[str, Any]] = None
        k1_cluster_max_r4b_op = 0.0
        k1_clean_resume_ms: Optional[float] = None
        uncontended_ref_ms: Optional[float] = None
        upstream_measured: Optional[Dict[str, Any]] = None
        upstream_summary: Optional[Dict[str, Any]] = None
        upstream_csv_path: Optional[Path] = None

        # Auto-run Upstream NCCL 2.32.7 on the exact same cluster when num_nodes != 4 (e.g. 2x8 = 16 GPUs)
        # so the figure is 100% apples-to-apples on the exact same cluster size!
        bundle_dir = os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines")
        up_nccl_so = f"{bundle_dir}/upstream_nccl/libnccl.so.2.32.7"
        want_upstream = (args.include_upstream or args.num_nodes != 4) and (not args.skip_upstream)

        # ---------------------------------------------------------------------
        # 0. Optional Apples-to-Apples Upstream NCCL v2.32.7 K=1 Breakdown
        # ---------------------------------------------------------------------
        if want_upstream:
            chk = ctrl.run_single_per_node(
                node_list,
                ["bash", "-lc", f"test -f '{up_nccl_so}'"],
                label="check_upstream_nccl",
            )
            if all(r.get("rc") == 0 for r in chk.values()):
                ctrl.run_single_per_node(
                    node_list,
                    ["bash", "-lc", "rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true"],
                    label="clean_shm_up",
                )
                port += 1
                env_up = dict(base_env)
                env_up["LD_PRELOAD"] = up_nccl_so
                env_up["LD_LIBRARY_PATH"] = f"{bundle_dir}/upstream_nccl:{os.environ.get('LD_LIBRARY_PATH', '')}"
                env_up["VCOMM_ENABLE_OFFLOAD"] = "0"
                env_up["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
                env_up["VCOMM_RESUME_PROF"] = "0"
                tag_up = f"Upstream_{args.num_nodes}N{world_size}G_K1_Prof"
                print(
                    f"\n>>> [Upstream] Running stock Upstream NCCL 2.32.7 {tag_up} "
                    f"({world_size} GPUs, ncomms=1, iters=2, Rank-0 microsecond timestamps) ...",
                    flush=True,
                )
                up_wrapper = (
                    'if [ "${RANK}" = "0" ]; then '
                    'export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,ALLOC,PROXY '
                    'NCCL_DEBUG_TIMESTAMP_LEVELS=ALL NCCL_DEBUG_TIMESTAMP_FORMAT="[%T.%6f]_"; '
                    'fi; exec ' + bench_bin + ' "$@"'
                )
                res_up = ctrl.run_distributed_ranks(
                    node_ranks=node_list,
                    gpus_per_node_list=gpu_list,
                    argv=[
                        "bash", "-c", up_wrapper, "_",
                        "--rank", "{RANK}",
                        "--local-rank", "{LOCAL_RANK}",
                        "--nranks", str(world_size),
                        "--master-ip", "{MASTER_ADDR}",
                        "--port", "{MASTER_PORT}",
                        "--ncomms", "1",
                        "--iters", "2",
                        "--batch", "0",
                        "--mode", "suspend",
                        "--label", tag_up,
                    ],
                    master_port=port,
                    env=env_up,
                    timeout_sec=600.0,
                    label=tag_up,
                )
                r0_up = res_up.get(0, {}).get("per_rank", {}).get("0", {})
                r0_up_out = r0_up.get("stdout", "") or res_up.get(0, {}).get("stdout", "")
                r0_up_err = r0_up.get("stderr", "")
                (log_dir / f"{tag_up}_rank0.log").write_text(r0_up_out + "\n" + r0_up_err, encoding="utf-8")
                if all(r.get("rc") == 0 for r in res_up.values()):
                    upstream_summary = parse_csv_summary(r0_up_out)
                    up_res_ms = upstream_summary["steady_resume_ms"] if upstream_summary else None
                    upstream_measured = parse_upstream_nccl_resume_log(
                        r0_up_out + "\n" + r0_up_err,
                        measured_resume_ms=up_res_ms,
                        nranks=world_size,
                        local_ranks=args.gpus_per_node,
                    )
                    if upstream_measured:
                        upstream_csv_path = res_dir / f"upstream_{args.num_nodes}n{world_size}g_k1_resume_breakdown.csv"
                        write_upstream_breakdown_csv(
                            upstream_csv_path,
                            sample=upstream_measured,
                            suspend_ms=upstream_summary["steady_suspend_ms"] if upstream_summary else 0.0,
                            gpus_per_node=args.gpus_per_node,
                        )
                        print(
                            f"  [Upstream {world_size}G K=1] "
                            f"R1={upstream_measured['R1_ms']:.2f}ms | R2+3={upstream_measured['R2_3_ms']:.2f}ms | "
                            f"R4a={upstream_measured['R4a_ms']:.2f}ms (x{int(upstream_measured['R4a_cnt'])}) | "
                            f"R4b={upstream_measured['R4b_ms']:.2f}ms (avg={upstream_measured['R4b_avg_ms']:.2f}, max={upstream_measured['R4b_max_ms']:.2f}) | "
                            f"R5={upstream_measured['R5_ms']:.2f}ms | TOT={upstream_measured['R_TOT_ms']:.2f}ms",
                            flush=True,
                        )
                        if upstream_summary:
                            print(
                                f"  [Upstream HBM] Active={upstream_summary['active_hbm_mb']:.1f}MB | "
                                f"Reclaimed={upstream_summary['reclaimed_hbm_mb']:.1f}MB ({upstream_summary['reclaim_pct']:.2f}%)",
                                flush=True,
                            )
                else:
                    print(f"  [WARN] Upstream NCCL run failed; falling back to embedded 32-GPU Upstream ref. See {log_dir / f'{tag_up}_rank0.log'}", flush=True)
            else:
                print(
                    f"  [WARN] {up_nccl_so} not found on all nodes; skipping Upstream run "
                    f"(build with `GPU_ARCH=sm_90 bash scripts/h20_32gpu/build_optional_baselines.sh`).",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # 1. Optional low-contention 2-GPU single-node reference (1 peer import)
        # ---------------------------------------------------------------------
        if (not args.no_1gpu_ref) and args.gpus_per_node >= 2:
            port += 1
            env_ref = dict(base_env)
            env_ref["VCOMM_RESUME_PROF"] = "1"
            print("\n>>> [Ref] Running 2-GPU single-node low-contention P2P Import reference ...", flush=True)
            res_ref = ctrl.run_distributed_ranks(
                node_ranks=[0],
                gpus_per_node_list=[0, 1],
                argv=[
                    bench_bin,
                    "--rank", "{RANK}",
                    "--local-rank", "{LOCAL_RANK}",
                    "--nranks", "2",
                    "--master-ip", "{MASTER_ADDR}",
                    "--port", "{MASTER_PORT}",
                    "--ncomms", "1",
                    "--iters", "4",
                    "--batch", "1",
                    "--mode", "suspend",
                    "--label", "VComm_1N2G_Ref",
                ],
                master_port=port,
                env=env_ref,
                timeout_sec=180.0,
                label="vcomm_1n2g_ref",
            )
            r0_ref_err = res_ref.get(0, {}).get("per_rank", {}).get("0", {}).get("stderr", "")
            ref_samples = parse_prof_lines(r0_ref_err)
            if ref_samples:
                ref_med, _ = pick_median_sample(ref_samples)
                uncontended_ref_ms = ref_med.get("R4b_avg_ms", 0.0)
                print(
                    f"  [Ref 1N2G] R4b_cnt={int(ref_med.get('R4b_cnt', 0))} "
                    f"R4b_avg={uncontended_ref_ms:.3f} ms | R_TOT={ref_med.get('R_TOT_ms', 0.0):.3f} ms",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # 2. Main VComm K-list profiling passes (K=1 breakdown + optional K=2,4,8)
        # ---------------------------------------------------------------------
        for k in k_list:
            ctrl.run_single_per_node(
                node_list,
                ["bash", "-lc", "rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true"],
                label="clean_shm",
            )
            port += 1
            env_prof = dict(base_env)
            env_prof["VCOMM_RESUME_PROF"] = "1"
            tag = f"VComm_{args.num_nodes}N{world_size}G_K{k}_Prof"
            print(
                f"\n>>> [Prof] Running {tag} ({world_size} GPUs, ncomms={k}, iters={args.iters}, "
                f"NVLS={args.nvls_enable}) ...",
                flush=True,
            )
            res = ctrl.run_distributed_ranks(
                node_ranks=node_list,
                gpus_per_node_list=gpu_list,
                argv=[
                    bench_bin,
                    "--rank", "{RANK}",
                    "--local-rank", "{LOCAL_RANK}",
                    "--nranks", str(world_size),
                    "--master-ip", "{MASTER_ADDR}",
                    "--port", "{MASTER_PORT}",
                    "--ncomms", str(k),
                    "--iters", str(args.iters),
                    "--batch", "1",
                    "--mode", "suspend",
                    "--label", tag,
                ],
                master_port=port,
                env=env_prof,
                timeout_sec=600.0,
                label=tag,
            )

            # Save full logs for auditability
            log_chunks: List[str] = []
            all_rank_samples: Dict[int, List[Dict[str, float]]] = {}
            for nr, r in sorted(res.items()):
                log_chunks.append(f"=== NODE {nr} rc={r.get('rc')} elapsed={r.get('elapsed_s', 0):.2f}s ===")
                for rk_s, rv in sorted(r.get("per_rank", {}).items(), key=lambda x: int(x[0])):
                    rk = int(rk_s)
                    samps = parse_prof_lines(rv.get("stderr", ""))
                    if samps:
                        all_rank_samples[rk] = samps
                    if rk == 0 or rv.get("rc") != 0:
                        log_chunks.append(f"--- Rank {rk} rc={rv.get('rc')} ---\n{rv.get('stdout', '')}\n{rv.get('stderr', '')}")
            (log_dir / f"{tag}.log").write_text("\n".join(log_chunks), encoding="utf-8")

            bad_nodes = [nr for nr, r in res.items() if r.get("rc") != 0]
            if bad_nodes:
                raise RuntimeError(f"{tag} failed on nodes {bad_nodes}; see {log_dir / f'{tag}.log'}")

            r0_stdout = res.get(0, {}).get("per_rank", {}).get("0", {}).get("stdout", "") or res.get(0, {}).get("stdout", "")
            summ = parse_csv_summary(r0_stdout)
            r0_samples = all_rank_samples.get(0, [])
            if not r0_samples:
                raise RuntimeError(f"No [VCOMM_RESUME_PROF] lines found on Rank 0 for {tag}!")

            chosen, med_iter = pick_median_sample(r0_samples)

            # Record all iterations for Rank 0 + cluster-wide maxima across all ranks
            cluster_max_r4b_steady = 0.0
            for it_idx, s in enumerate(r0_samples):
                all_r4b_max_this_it = [
                    rs[it_idx]["R4b_max_ms"] for rs in all_rank_samples.values() if it_idx < len(rs)
                ]
                all_rtot_this_it = [
                    rs[it_idx]["R_TOT_ms"] for rs in all_rank_samples.values() if it_idx < len(rs)
                ]
                c_max_op = max(all_r4b_max_this_it) if all_r4b_max_this_it else s["R4b_max_ms"]
                c_max_tot = max(all_rtot_this_it) if all_rtot_this_it else s["R_TOT_ms"]
                if it_idx >= 1 or len(r0_samples) == 1:
                    cluster_max_r4b_steady = max(cluster_max_r4b_steady, c_max_op)
                raw_row = dict(s)
                raw_row["ncomms"] = k
                raw_row["iter_idx"] = it_idx
                raw_row["is_cold"] = 1 if it_idx == 0 else 0
                raw_row["is_selected_median"] = 1 if it_idx == med_iter else 0
                raw_row["cluster_max_r4b_op_ms"] = round(c_max_op, 3)
                raw_row["cluster_max_rtot_ms"] = round(c_max_tot, 3)
                raw_prof_rows.append(raw_row)

            if summ:
                summ["r1_ms"] = round(chosen["R1_ms"], 3)
                summ["r2_3_ms"] = round(chosen["R2_3_ms"], 3)
                summ["r4a_ms"] = round(chosen["R4a_ms"], 3)
                summ["r4b_ms"] = round(chosen["R4b_ms"], 3)
                summ["r4b_cnt"] = int(round(chosen["R4b_cnt"]))
                summ["r4b_avg_ms"] = round(chosen["R4b_avg_ms"], 3)
                summ["r4b_max_ms"] = round(chosen["R4b_max_ms"], 3)
                summ["r5_ms"] = round(chosen["R5_ms"], 3)
                summ["r_tot_prof_ms"] = round(chosen["R_TOT_ms"], 3)
                summ["cluster_max_r4b_op_ms"] = round(cluster_max_r4b_steady, 3)
                summary_rows.append(summ)

            print(
                f"  [K={k} Steady Median iter={med_iter}] "
                f"R1={chosen['R1_ms']:.2f}ms | R2+3={chosen['R2_3_ms']:.2f}ms | "
                f"R4a={chosen['R4a_ms']:.2f}ms (x{int(chosen['R4a_cnt'])}) | "
                f"R4b={chosen['R4b_ms']:.2f}ms (x{int(chosen['R4b_cnt'])}, avg={chosen['R4b_avg_ms']:.2f}, max={chosen['R4b_max_ms']:.2f}) | "
                f"R5={chosen['R5_ms']:.2f}ms | TOT={chosen['R_TOT_ms']:.2f}ms",
                flush=True,
            )
            if summ:
                print(
                    f"  [K={k} HBM & Perf] Active={summ['active_hbm_mb']:.1f}MB | "
                    f"Reclaimed={summ['reclaimed_hbm_mb']:.1f}MB ({summ['reclaim_pct']:.2f}%) | "
                    f"Residual={summ['residual_hbm_mb']:.1f}MB | "
                    f"Graph={summ['graph_pass']}/{summ['graph_total']} | "
                    f"AR={summ['allreduce_busbw_gbs']:.2f} GB/s",
                    flush=True,
                )

            if k == 1:
                k1_chosen = chosen
                k1_summary = summ
                k1_cluster_max_r4b_op = cluster_max_r4b_steady

        # ---------------------------------------------------------------------
        # 3. Optional clean VCOMM_RESUME_PROF=0 timing verification for K=1
        # ---------------------------------------------------------------------
        if not args.no_timing_verify:
            port += 1
            env_clean = dict(base_env)
            env_clean["VCOMM_RESUME_PROF"] = "0"
            tag_clean = f"VComm_{args.num_nodes}N{world_size}G_K1_CleanTiming"
            print(f"\n>>> [Verify] Running clean no-prof timing check ({tag_clean}) ...", flush=True)
            res_c = ctrl.run_distributed_ranks(
                node_ranks=node_list,
                gpus_per_node_list=gpu_list,
                argv=[
                    bench_bin,
                    "--rank", "{RANK}",
                    "--local-rank", "{LOCAL_RANK}",
                    "--nranks", str(world_size),
                    "--master-ip", "{MASTER_ADDR}",
                    "--port", "{MASTER_PORT}",
                    "--ncomms", "1",
                    "--iters", str(args.iters),
                    "--batch", "1",
                    "--mode", "suspend",
                    "--label", tag_clean,
                ],
                master_port=port,
                env=env_clean,
                timeout_sec=300.0,
                label=tag_clean,
            )
            r0_c_out = res_c.get(0, {}).get("per_rank", {}).get("0", {}).get("stdout", "") or res_c.get(0, {}).get("stdout", "")
            summ_c = parse_csv_summary(r0_c_out)
            if summ_c:
                k1_clean_resume_ms = summ_c["steady_resume_ms"]
                print(
                    f"  [Clean Timing K=1] Suspend={summ_c['steady_suspend_ms']:.3f}ms | "
                    f"Resume={summ_c['steady_resume_ms']:.3f}ms | Total={summ_c['steady_total_ms']:.3f}ms "
                    f"(vs Prof Resume={k1_chosen['R_TOT_ms']:.3f}ms)",
                    flush=True,
                )

        # ---------------------------------------------------------------------
        # 4. Save CSVs + JSON + Auto-Plot
        # ---------------------------------------------------------------------
        assert k1_chosen is not None
        k1_csv = res_dir / "vcomm_k1_resume_breakdown.csv"
        write_breakdown_csv(
            k1_csv,
            sample=k1_chosen,
            suspend_ms=k1_summary["steady_suspend_ms"] if k1_summary else 0.0,
            gpus_per_node=args.gpus_per_node,
            cluster_max_r4b_op=k1_cluster_max_r4b_op,
        )

        raw_csv = res_dir / "vcomm_k1_resume_breakdown_raw.csv"
        if raw_prof_rows:
            raw_keys = list(raw_prof_rows[0].keys())
            with open(raw_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=raw_keys)
                w.writeheader()
                w.writerows(raw_prof_rows)

        summ_csv = res_dir / "vcomm_k_scaling_summary.csv"
        if summary_rows:
            s_keys = list(summary_rows[0].keys())
            with open(summ_csv, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=s_keys)
                w.writeheader()
                w.writerows(summary_rows)

        meta_json = res_dir / "vcomm_k1_resume_meta.json"
        meta_payload = {
            "num_nodes": args.num_nodes,
            "gpus_per_node": args.gpus_per_node,
            "world_size": world_size,
            "nvls_enable": args.nvls_enable,
            "k1_breakdown": k1_chosen,
            "k1_summary": k1_summary,
            "k1_cluster_max_r4b_op_ms": k1_cluster_max_r4b_op,
            "k1_clean_timing_resume_ms": k1_clean_resume_ms,
            "uncontended_1n2g_r4b_avg_ms": uncontended_ref_ms,
            "upstream_breakdown": upstream_measured,
            "upstream_summary": upstream_summary,
            "upstream_csv": str(upstream_csv_path) if upstream_csv_path else None,
        }
        meta_json.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

        # ---------------------------------------------------------------------
        # 5. Print side-by-side comparison & copy-paste plotting snippet
        # ---------------------------------------------------------------------
        up_ref = (
            {
                "R1": upstream_measured["R1_ms"],
                "R2_3": upstream_measured["R2_3_ms"],
                "R4a": upstream_measured["R4a_ms"],
                "R4b": upstream_measured["R4b_ms"],
                "R4b_cnt": int(round(upstream_measured["R4b_cnt"])),
                "R4b_avg": upstream_measured["R4b_avg_ms"],
                "R4b_max": upstream_measured["R4b_max_ms"],
                "R5": upstream_measured["R5_ms"],
                "R_TOT": upstream_measured["R_TOT_ms"],
                "reclaim_pct": upstream_summary["reclaim_pct"] if upstream_summary else UPSTREAM_REF["reclaim_pct"],
            }
            if upstream_measured
            else UPSTREAM_REF
        )
        up_tag = f"Upstream ({world_size}G Real)" if upstream_measured else "Upstream (32G Ref)"

        vc_tot = k1_chosen["R_TOT_ms"]
        vc_r4b_cnt = int(round(k1_chosen["R4b_cnt"]))
        vc_ioctls = vc_r4b_cnt * args.gpus_per_node
        up_ioctls = int(up_ref["R4b_cnt"]) * args.gpus_per_node

        print("\n" + "=" * 90)
        print(f" [DONE] VComm {args.num_nodes}x{args.gpus_per_node} ({world_size} GPUs) K=1 Resume Breakdown vs {up_tag}")
        print("=" * 90)
        print(f"{'Stage':<30} | {up_tag:>18} | {'VComm (ms)':>11} | {'Speedup':>9}")
        print("-" * 90)
        for name, uk, vk in [
            ("Stage 1: Local VMM+MR+NVLS", "R1", "R1_ms"),
            ("Stage 2+3: Meta Exchange",   "R2_3", "R2_3_ms"),
            ("Stage 4a: UDS GetFd RPC",    "R4a", "R4a_ms"),
            ("Stage 4b: Peer Import+Map",  "R4b", "R4b_ms"),
            ("Stage 5: Final Barrier",     "R5", "R5_ms"),
            ("Resume Total",               "R_TOT", "R_TOT_ms"),
        ]:
            uv = up_ref[uk]
            vv = k1_chosen[vk]
            sp = uv / max(vv, 1e-6)
            print(f"{name:<30} | {uv:18.2f} | {vv:11.2f} | {sp:8.1f}x")
        print("-" * 90)
        print(
            f"Stage 4b Ioctls/Node: Upstream={up_ioctls} ({args.gpus_per_node}x{int(up_ref['R4b_cnt'])}) vs "
            f"VComm={vc_ioctls} ({args.gpus_per_node}x{vc_r4b_cnt}) -> {up_ioctls / max(vc_ioctls, 1):.1f}x fewer"
        )
        print(
            f"Stage 4b Per-Op Avg : Upstream={up_ref['R4b_avg']:.2f} ms (max={up_ref['R4b_max']:.2f}) vs "
            f"VComm={k1_chosen['R4b_avg_ms']:.2f} ms (max={k1_chosen['R4b_max_ms']:.2f}, cluster_max={k1_cluster_max_r4b_op:.2f})"
        )
        if k1_summary:
            print(
                f"HBM Reclamation     : Active={k1_summary['active_hbm_mb']:.1f} MB | "
                f"Reclaimed={k1_summary['reclaimed_hbm_mb']:.1f} MB ({k1_summary['reclaim_pct']:.2f}%) | "
                f"Residual={k1_summary['residual_hbm_mb']:.1f} MB"
            )
        print("=" * 90)
        print("\n--- Copy-Paste into local `plot_resume_breakdown.py` ---")
        print(
            f"VCOMM_DATA = {{\n"
            f"    \"R1\": {k1_chosen['R1_ms']:.2f},\n"
            f"    \"R2_3\": {k1_chosen['R2_3_ms']:.2f},\n"
            f"    \"R4a\": {k1_chosen['R4a_ms']:.2f},\n"
            f"    \"R4b\": {k1_chosen['R4b_ms']:.2f},\n"
            f"    \"R5\": {k1_chosen['R5_ms']:.2f},\n"
            f"}}\n"
            f"VCOMM_STAGE4B_STATS = {{\n"
            f"    \"calls_per_rank\": {vc_r4b_cnt},\n"
            f"    \"gpus_per_node\": {args.gpus_per_node},\n"
            f"    \"avg_ms\": {k1_chosen['R4b_avg_ms']:.2f},\n"
            f"    \"max_ms\": {k1_chosen['R4b_max_ms']:.2f},\n"
            f"    \"reclaim_pct\": {(k1_summary['reclaim_pct'] if k1_summary else 0.0):.2f},\n"
            f"    \"reclaimed_mb\": {(k1_summary['reclaimed_hbm_mb'] if k1_summary else 0.0):.1f},\n"
            f"}}"
        )
        saved_list = [f"  - {k1_csv}", f"  - {raw_csv}", f"  - {summ_csv}", f"  - {meta_json}"]
        if upstream_csv_path:
            saved_list.insert(0, f"  - {upstream_csv_path}")
        print("\nSaved files:\n" + "\n".join(saved_list), flush=True)

        # Try auto-plotting right on the server if matplotlib is installed
        plotter = SCRIPT_DIR / "plot_resume_breakdown.py"
        if plotter.is_file():
            try:
                cmd = [
                    sys.executable, str(plotter),
                    "--vcomm-csv", str(k1_csv),
                    "--vcomm-meta", str(meta_json),
                    "--out-dir", str(fig_dir),
                ]
                if upstream_csv_path:
                    cmd.extend(["--upstream-csv", str(upstream_csv_path)])
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0:
                    print(proc.stdout.strip(), flush=True)
                else:
                    print(f"[INFO] Skipped server-side plotting (copy CSV locally to plot): {proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ''}", flush=True)
            except Exception as exc:
                print(f"[INFO] Skipped server-side plotting: {exc}", flush=True)
    finally:
        ctrl.shutdown_all()


if __name__ == "__main__":
    main()
