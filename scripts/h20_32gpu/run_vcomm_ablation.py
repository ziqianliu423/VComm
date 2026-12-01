#!/usr/bin/env python3
"""
Zero-SSH Multi-Node VComm Ablation Study Orchestrator (`vcomm-base` -> `vcomm-fast`).

Runs ALL 5 progressive ablation configurations on ONE fixed mixed multi-buffer MoE RL setting
containing intra-node NVLink P2P, cross-node GPUDirect RDMA, and DeepEP hybrid NVLink+RDMA buffers:
  0. `vcomm-base` (0,0,0,0) : Layer-1 mechanism only (per-comm serial, ~100% HBM reclamation)
  1. `vcomm-opt1` (1,0,0,0) : + Opt 1: Whole-Pool Packed STATEFUL Slab & P2P 4KB Header-Only Backup
  2. `vcomm-opt2` (1,1,0,0) : + Opt 2: Contiguous VA SuperSlab VMM & IPC SuperSlab Coalescing
  3. `vcomm-opt3` (1,1,1,0) : + Opt 3: Single Umbrella DMA-BUF MR & GPU/CPU Stream Overlap
  4. `vcomm-fast` (1,1,1,1) : + Opt 4: Unified Multi-Pool Batch + WithWorld Barrier + Parallel UDS

Outputs:
  - `${VCOMM_OUT_DIR}/results/vcomm_ablation_<N>n<G>g.csv` (and `vcomm_ablation.csv`)
  - `${VCOMM_OUT_DIR}/results/vcomm_ablation_meta.json`
  - `${VCOMM_OUT_DIR}/logs/vcomm_ablation/<config>.log`

Also supports `--summarize-json-dir <DIR>` so direct `torchrun` runs share the exact same
report formatting and CSV generation.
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


ABLATION_ORDER: List[Tuple[str, str, int, int, int, int]] = [
    ("vcomm-base", "vcomm-base (Mechanism Only)",         0, 0, 0, 0),
    ("vcomm-opt1", "+Opt1 CtrlCompact & P2P Header-Only", 1, 0, 0, 0),
    ("vcomm-opt2", "+Opt2 SuperSlab VMM & IPC Coalesce",  1, 1, 0, 0),
    ("vcomm-opt3", "+Opt3 Umbrella DMA-BUF MR & Overlap", 1, 1, 1, 0),
    ("vcomm-fast", "vcomm-fast (+Opt4 Batch & WorldBar)", 1, 1, 1, 1),
]

PROF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([-+]?\d+(?:\.\d+)?)")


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


def parse_prof_lines(stderr_text: str) -> List[Dict[str, float]]:
    samples: List[Dict[str, float]] = []
    for ln in stderr_text.splitlines():
        if "[VCOMM_RESUME_PROF]" not in ln:
            continue
        row: Dict[str, float] = {}
        for k, v in PROF_KV_RE.findall(ln):
            row[k] = float(v)
        if "R_TOT_ms" in row:
            samples.append(row)
    return samples


def aggregate_prof_steady(
    samples: List[Dict[str, float]],
    n_iters: int,
    n_comms: int,
    opt4_batch: int,
) -> Dict[str, float]:
    """Aggregate [VCOMM_RESUME_PROF] Rank-0 samples across steady iterations (dropping iter 0 cold)."""
    if not samples:
        return {}
    calls_per_iter = 1 if opt4_batch else max(1, n_comms)
    if len(samples) < calls_per_iter:
        return {}

    iter_aggs: List[Dict[str, float]] = []
    max_iters = min(n_iters, len(samples) // calls_per_iter)
    for it in range(max_iters):
        chunk = samples[it * calls_per_iter : (it + 1) * calls_per_iter]
        agg: Dict[str, float] = {
            "r1_ms": 0.0,
            "r2_3_ms": 0.0,
            "r4a_ms": 0.0,
            "r4b_ms": 0.0,
            "r4b_cnt": 0.0,
            "r5_ms": 0.0,
            "r_tot_prof_ms": 0.0,
            "pool_vmm_ms": 0.0,
            "pool_mr_ms": 0.0,
            "superslabs": 0.0,
            "leaf_mrs": 0.0,
            "ipc_exp_chunks": 0.0,
        }
        for s in chunk:
            nc = max(1.0, s.get("nComms", 1.0))
            agg["r1_ms"] += s.get("R1_ms", 0.0)
            agg["r2_3_ms"] += s.get("R2_3_ms", 0.0)
            agg["r4a_ms"] += s.get("R4a_ms", 0.0)
            agg["r4b_ms"] += s.get("R4b_ms", 0.0)
            agg["r4b_cnt"] += s.get("R4b_cnt", 0.0)
            agg["r5_ms"] += s.get("R5_ms", 0.0)
            agg["r_tot_prof_ms"] += s.get("R_TOT_ms", 0.0)
            # `vcommPoolResumeBatch` stamps batch-total vmm/mr latency onto each pool; divide by nComms to avoid overcount
            agg["pool_vmm_ms"] += s.get("pool_vmm_ms", 0.0) / nc
            agg["pool_mr_ms"] += s.get("pool_mr_ms", 0.0) / nc
            agg["superslabs"] += s.get("superslabs", 0.0)
            agg["leaf_mrs"] += s.get("leaf_mrs", 0.0)
            agg["ipc_exp_chunks"] += s.get("ipc_exp_chunks", 0.0)
        iter_aggs.append(agg)

    steady = iter_aggs[1:] if len(iter_aggs) >= 2 else iter_aggs
    out: Dict[str, float] = {}
    for k in steady[0].keys():
        out[k] = round(statistics.median([x[k] for x in steady]), 3)
    return out


def parse_csv_abl_line(stdout_text: str) -> Optional[Dict[str, Any]]:
    cols = [
        "config", "label", "opt1_compact", "opt2_superslab", "opt3_umbrella", "opt4_batch",
        "world_size", "num_nodes", "nccl_groups", "deepep_backend", "nvl_mb", "rdma_mb",
        "active_hbm_mb", "nccl_hbm_mb", "deepep_hbm_mb", "reclaimed_mb", "reclaim_pct", "residual_mb",
        "host_backup_kb", "nccl_susp_ms", "nccl_res_ms", "deepep_susp_ms", "deepep_res_ms",
        "suspend_ms", "resume_ms", "total_ms", "p99_total_ms", "eff_bw_gibs",
        "graph_pass", "nccl_ok", "deepep_ok", "va_invariant", "rkey_invariant", "status",
    ]
    int_cols = {
        "opt1_compact", "opt2_superslab", "opt3_umbrella", "opt4_batch",
        "world_size", "num_nodes", "nccl_groups", "nvl_mb", "rdma_mb",
        "graph_pass", "nccl_ok", "deepep_ok", "va_invariant", "rkey_invariant",
    }
    str_cols = {"config", "label", "deepep_backend", "status"}

    for ln in stdout_text.splitlines():
        if ln.startswith("CSV_ABL,"):
            parts = ln.split(",")[1:]
            if len(parts) >= len(cols):
                row: Dict[str, Any] = {}
                for c, val in zip(cols, parts):
                    v = val.strip()
                    if c in str_cols:
                        row[c] = v
                    elif c in int_cols:
                        row[c] = int(v)
                    else:
                        row[c] = float(v)
                return row
    return None


def ensure_pg_hook_synced(ctrl: ClusterController, node_list: List[int], repo_root: Path) -> None:
    """Ensure `libvcomm_pool.so`, `libvcomm_pg_hook.so`, and scripts are up-to-date on all participating nodes."""
    cmd = f"""
set -euo pipefail
cd "{repo_root}"
if [ -f /opt/vcomm/lib/libnccl.so.2.32.7 ]; then
  CUDA_HOME_CUR="${{CUDA_HOME:-/usr/local/cuda}}"
  if [ ! -d "${{CUDA_HOME_CUR}}/include" ]; then
    for cand in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do
      if [ -d "${{cand}}/include" ]; then CUDA_HOME_CUR="${{cand}}"; break; fi
    done
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ vcomm_pool/src/vcomm_pool.cpp -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     [ vcomm_pool/include/vcomm_pool.h -nt /opt/vcomm/lib/libvcomm_pool.so ] || \
     ! strings /opt/vcomm/lib/libvcomm_pool.so 2>/dev/null | grep -q "UMR CQE error"; then
    make -C vcomm_pool build/libvcomm_pool.so CUDA_HOME="${{CUDA_HOME_CUR}}"
    mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    cp -f vcomm_pool/build/libvcomm_pool.so /opt/vcomm/lib/libvcomm_pool.so
    cp -f vcomm_pool/build/libvcomm_pool.so /opt/vcomm/python/vcomm/lib/libvcomm_pool.so
    PY_NCCL_DIR="$(VCOMM_AUTOLOAD=0 python3 -c 'import os, nvidia.nccl as n; print(os.path.join(os.path.dirname(n.__file__), "lib"))' 2>/dev/null || true)"
    if [ -n "${{PY_NCCL_DIR}}" ] && [ -d "${{PY_NCCL_DIR}}" ]; then
      cp -f vcomm_pool/build/libvcomm_pool.so "${{PY_NCCL_DIR}}/libvcomm_pool.so"
    fi
    echo "[REBUILT] libvcomm_pool.so"
  fi
  if [ ! -f /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     [ python/vcomm/csrc/vcomm_pg_hook.cpp -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     [ vcomm_pool/include/vcomm_pool.h -nt /opt/vcomm/lib/libvcomm_pg_hook.so ] || \
     ! nm -D /opt/vcomm/lib/libvcomm_pg_hook.so 2>/dev/null | grep -q vcomm_deepep_tag_local_chunks; then
    mkdir -p python/vcomm/lib /opt/vcomm/lib /opt/vcomm/python/vcomm/lib
    g++ -O3 -std=c++17 -fPIC -shared -Wall -Wno-unused-function \
      python/vcomm/csrc/vcomm_pg_hook.cpp \
      -Ivcomm_pool/include -I/opt/vcomm/include -I"${{CUDA_HOME_CUR}}/include" \
      -L/opt/vcomm/lib -L"${{CUDA_HOME_CUR}}/lib64" -L"${{CUDA_HOME_CUR}}/lib64/stubs" \
      -Wl,-rpath,'$ORIGIN' -Wl,-rpath,/opt/vcomm/lib \
      -lvcomm_pool -lcuda -lcudart -libverbs -ldl -lpthread \
      -o python/vcomm/lib/libvcomm_pg_hook.so
    cp -f python/vcomm/lib/libvcomm_pg_hook.so /opt/vcomm/lib/libvcomm_pg_hook.so
    cp -f python/vcomm/lib/libvcomm_pg_hook.so /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so
    echo "[REBUILT] libvcomm_pg_hook.so"
  fi
  mkdir -p /opt/vcomm/python/vcomm /opt/vcomm/benchmarks/h20_32gpu /opt/vcomm/scripts/h20_32gpu
  cp -f python/vcomm/*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true
  cp -f benchmarks/h20_32gpu/eval_vcomm_ablation.py /opt/vcomm/benchmarks/h20_32gpu/ 2>/dev/null || true
  cp -f scripts/h20_32gpu/run_vcomm_ablation.* /opt/vcomm/scripts/h20_32gpu/ 2>/dev/null || true
fi
echo "[OK] VComm runtime synced"
"""
    print(f"\n=== [Sync Check] Verifying libvcomm_pool.so, libvcomm_pg_hook.so & scripts on nodes {node_list} ===", flush=True)
    res = ctrl.run_single_per_node(
        node_list, ["bash", "-lc", cmd], cwd=str(repo_root), timeout_sec=300.0, label="sync_vcomm_ablation_runtime"
    )
    for nr, r in sorted(res.items()):
        tail = (r.get("stdout", "") + " " + r.get("stderr", "")).strip().splitlines()[-1:]
        print(f"  [Node {nr}] rc={r.get('rc')} | {' '.join(tail)}", flush=True)
        if r.get("rc") != 0:
            raise RuntimeError(f"Runtime sync failed on Node {nr}:\n{r.get('stdout', '')}\n{r.get('stderr', '')}")


def finalize_and_report(
    records: List[Dict[str, Any]],
    out_dir: Path,
    num_nodes: int,
    world_size: int,
    setting_meta: Dict[str, Any],
) -> None:
    """Compute cumulative & step speedups, write CSV + JSON, and print the formatted ablation table."""
    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    base_total: Optional[float] = None
    base_nccl: Optional[float] = None
    prev_total: Optional[float] = None
    prev_nccl: Optional[float] = None
    base_active_hbm: Optional[float] = None

    enriched: List[Dict[str, Any]] = []
    for rec in records:
        r = dict(rec)
        tot = float(r.get("total_ms", -1.0))
        nccl_tot = float(r.get("nccl_susp_ms", 0.0)) + float(r.get("nccl_res_ms", 0.0))
        r["nccl_total_ms"] = round(nccl_tot, 2) if tot > 0 else -1.0

        if tot > 0 and base_total is None:
            base_total = tot
            base_nccl = nccl_tot
            base_active_hbm = float(r.get("active_hbm_mb", 0.0))

        if tot > 0 and base_total:
            r["speedup_vs_base"] = round(base_total / tot, 2)
            r["nccl_speedup_vs_base"] = round(base_nccl / max(nccl_tot, 1e-6), 2) if base_nccl else 1.0
            r["step_speedup"] = round(prev_total / tot, 2) if prev_total else 1.0
            r["nccl_step_speedup"] = round(prev_nccl / max(nccl_tot, 1e-6), 2) if prev_nccl else 1.0
            r["active_hbm_saved_mb"] = round(max(0.0, (base_active_hbm or 0.0) - float(r.get("active_hbm_mb", 0.0))), 1)
            prev_total = tot
            prev_nccl = nccl_tot
        else:
            r["speedup_vs_base"] = 0.0
            r["nccl_speedup_vs_base"] = 0.0
            r["step_speedup"] = 0.0
            r["nccl_step_speedup"] = 0.0
            r["active_hbm_saved_mb"] = 0.0

        for pf in (
            "r1_ms", "r2_3_ms", "r4a_ms", "r4b_ms", "r4b_cnt",
            "r5_ms", "pool_vmm_ms", "pool_mr_ms", "superslabs", "leaf_mrs", "ipc_exp_chunks",
        ):
            r.setdefault(pf, "")
        enriched.append(r)

    fieldnames = [
        "config", "label", "opt1_compact", "opt2_superslab", "opt3_umbrella", "opt4_batch",
        "world_size", "num_nodes", "nccl_groups", "deepep_backend", "nvl_mb", "rdma_mb",
        "active_hbm_mb", "active_hbm_saved_mb", "nccl_hbm_mb", "deepep_hbm_mb",
        "reclaimed_mb", "reclaim_pct", "residual_mb", "host_backup_kb",
        "nccl_susp_ms", "nccl_res_ms", "nccl_total_ms",
        "deepep_susp_ms", "deepep_res_ms",
        "suspend_ms", "resume_ms", "total_ms", "p99_total_ms", "eff_bw_gibs",
        "speedup_vs_base", "step_speedup", "nccl_speedup_vs_base", "nccl_step_speedup",
        "r1_ms", "r2_3_ms", "r4a_ms", "r4b_ms", "r4b_cnt", "r5_ms",
        "pool_vmm_ms", "pool_mr_ms", "superslabs", "leaf_mrs", "ipc_exp_chunks",
        "graph_pass", "nccl_ok", "deepep_ok", "va_invariant", "rkey_invariant", "status",
    ]

    csv_specific = res_dir / f"vcomm_ablation_{num_nodes}n{world_size}g.csv"
    csv_latest = res_dir / "vcomm_ablation.csv"
    for p in (csv_specific, csv_latest):
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(enriched)

    meta_path = res_dir / f"vcomm_ablation_{num_nodes}n{world_size}g_meta.json"
    meta_path.write_text(
        json.dumps({"setting": setting_meta, "results": enriched}, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 134)
    n_grps_disp = next((r.get("nccl_groups", 0) for r in enriched if r.get("nccl_groups", 0) > 0), 10)
    print(
        f" [VCOMM ABLATION SUMMARY: vcomm-base -> vcomm-fast] "
        f"{num_nodes} nodes x {world_size // max(num_nodes, 1)} GPUs = {world_size} GPUs | "
        f"Complex Setting: {n_grps_disp} NCCL Groups (P2P + RDMA + Hybrid AlltoAll + NVLS) + DeepEP ({setting_meta.get('deepep_backend', 'auto')})"
    )
    print("=" * 134)
    print(
        f"{'Config':<11} | {'Opts':<7} | {'ActiveMB':>8} | {'Recl(MB/%)':>15} | {'HostKB':>8} | "
        f"{'LeafMR':>6} | {'R4bCnt':>6} | {'Susp(ms)':>9} | {'Res(ms)':>9} | "
        f"{'Total(ms)':>9} | {'vsBase':>7} | {'Step':>6} | {'NCCL(ms)':>9} | {'St':>4}"
    )
    print("-" * 134)
    for r in enriched:
        opts_s = f"{r['opt1_compact']},{r['opt2_superslab']},{r['opt3_umbrella']},{r['opt4_batch']}"
        recl_s = f"{r['reclaimed_mb']:.0f}/{r['reclaim_pct']:.1f}%" if r["total_ms"] > 0 else "ERR"
        lm_s = f"{int(round(r['leaf_mrs']))}" if r["leaf_mrs"] != "" else "-"
        r4_s = f"{int(round(r['r4b_cnt']))}" if r["r4b_cnt"] != "" else "-"
        print(
            f"{r['config']:<11} | {opts_s:<7} | {r['active_hbm_mb']:>8.1f} | {recl_s:>15} | "
            f"{r['host_backup_kb']:>8.1f} | {lm_s:>6} | {r4_s:>6} | "
            f"{r['suspend_ms']:>9.2f} | {r['resume_ms']:>9.2f} | {r['total_ms']:>9.2f} | "
            f"{r['speedup_vs_base']:>6.2f}x | {r['step_speedup']:>5.2f}x | "
            f"{r['nccl_total_ms']:>9.2f} | {r['status']:>4}"
        )
    print("=" * 134)
    print(f"Saved CSV  : {csv_specific}")
    print(f"Latest CSV : {csv_latest}")
    print(f"Saved JSON : {meta_path}\n", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-SSH VComm Base->Fast 4-Opt Ablation Orchestrator")
    ap.add_argument("--master-ip", default=_default_master_ip())
    ap.add_argument("--ctrl-port", type=int, default=int(os.environ.get("MASTER_CTRL_PORT", "29600")))
    ap.add_argument("--dist-port", type=int, default=int(os.environ.get("MASTER_DIST_PORT", "29640")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "2")))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    ap.add_argument("--iters", type=int, default=int(os.environ.get("ITERS", "5")), help="Cycles for opt2=1 configs (1 cold + N-1 steady)")
    ap.add_argument("--base-iters", type=int, default=int(os.environ.get("BASE_ITERS", "3")), help="Cycles for opt2=0 configs (1 cold + N-1 steady)")
    ap.add_argument("--nccl-channels", type=int, default=int(os.environ.get("NCCL_CHANNELS", "8")))
    ap.add_argument("--nvls-enable", type=int, default=int(os.environ.get("NVLS_ENABLE", "1")), choices=[0, 1])
    ap.add_argument("--nvl-mb", type=int, default=int(os.environ.get("DEEPEP_NVL_MB", "512")))
    ap.add_argument("--rdma-mb", type=int, default=int(os.environ.get("DEEPEP_RDMA_MB", "1024")))
    ap.add_argument("--deepep-backend", choices=["auto", "v1_hybrid", "symmep"], default=os.environ.get("DEEPEP_BACKEND", "auto"))
    ap.add_argument("--configs", default=",".join(c[0] for c in ABLATION_ORDER), help="Comma-separated config subset")
    ap.add_argument("--timeout", type=float, default=1800.0, help="Per-config timeout in seconds")
    ap.add_argument("--out-dir", default=os.environ.get("VCOMM_OUT_DIR", str(REPO_ROOT.parent / "vcomm_eval_out")))
    ap.add_argument("--summarize-json-dir", default="", help="Aggregate pre-generated per-config JSONs (torchrun mode)")
    args = ap.parse_args()

    out_root = Path(args.out_dir).resolve()
    wanted = [x.strip() for x in args.configs.split(",") if x.strip()]
    selected = [c for c in ABLATION_ORDER if c[0] in wanted]
    if not selected:
        raise ValueError(f"No valid configs selected from {wanted}")

    # Mode B: Summarize JSON + stderr logs already produced by `--torchrun` mode
    if args.summarize_json_dir:
        jdir = Path(args.summarize_json_dir)
        records: List[Dict[str, Any]] = []
        ws_seen = args.num_nodes * args.gpus_per_node
        nn_seen = args.num_nodes
        backend_seen = args.deepep_backend
        for cfg_id, _, _, opt2, _, opt4 in selected:
            jp = jdir / f"{cfg_id}.json"
            if not jp.is_file():
                continue
            rec = json.loads(jp.read_text(encoding="utf-8"))
            ws_seen = int(rec.get("world_size", ws_seen))
            nn_seen = int(rec.get("num_nodes", nn_seen))
            backend_seen = str(rec.get("deepep_backend", backend_seen))
            log_p = jdir / f"{cfg_id}.log"
            if log_p.is_file():
                samps = parse_prof_lines(log_p.read_text(encoding="utf-8", errors="ignore"))
                n_it = args.base_iters if opt2 == 0 else args.iters
                prof = aggregate_prof_steady(samps, n_it, int(rec.get("tracked_comms", 10)), opt4)
                rec.update(prof)
            records.append(rec)
        finalize_and_report(
            records,
            out_dir=out_root,
            num_nodes=nn_seen,
            world_size=ws_seen,
            setting_meta={
                "nccl_channels": args.nccl_channels,
                "nvls_enable": args.nvls_enable,
                "nvl_mb": args.nvl_mb,
                "rdma_mb": args.rdma_mb,
                "deepep_backend": backend_seen,
            },
        )
        return

    # Mode A: Zero-SSH Multi-Node Orchestrator
    ctrl = ClusterController(master_ip=args.master_ip, ctrl_port=args.ctrl_port, num_nodes=args.num_nodes)
    ctrl.start_and_wait_for_workers(start_local_rank0=True)

    node_list = list(range(args.num_nodes))
    gpu_list = list(range(args.gpus_per_node))
    world_size = args.num_nodes * args.gpus_per_node

    try:
        ensure_pg_hook_synced(ctrl, node_list, REPO_ROOT)

        p0 = ctrl.profiles[0]
        sock_if = os.environ.get("NCCL_SOCKET_IFNAME", "").strip() or p0.get("socket_ifname", "bond1")
        gid_idx = os.environ.get("NCCL_IB_GID_INDEX", "").strip() or str(p0.get("gid_index", 3))
        active_nics = p0.get("active_nics", [])
        ib_hca = os.environ.get("NCCL_IB_HCA", "").strip()
        if not ib_hca and active_nics:
            ib_hca = "=" + ",".join(active_nics)
        elif ib_hca and not ib_hca.startswith(("=", "^")):
            ib_hca = "=" + ib_hca
        nvshmem_hcas = os.environ.get("NVSHMEM_HCA_LIST", "").strip()
        if not nvshmem_hcas and active_nics:
            nvshmem_hcas = ",".join(f"{nic}:1" for nic in active_nics)

        hook_so = "/opt/vcomm/lib/libvcomm_pg_hook.so"
        nccl_so = "/opt/vcomm/lib/libnccl.so.2.32.7"
        cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")

        base_env: Dict[str, str] = {
            "OMP_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LD_LIBRARY_PATH": f"/opt/vcomm/lib:{cuda_home}/lib64:{os.environ.get('LD_LIBRARY_PATH', '')}",
            "LD_PRELOAD": f"{hook_so}:{nccl_so}",
            "NCCL_CUMEM_ENABLE": "1",
            "NCCL_NET_GDR_LEVEL": "SYS",
            "NCCL_NET_PLUGIN": "none",
            "NCCL_PROFILER_PLUGIN": "none",
            "NCCL_TUNER_PLUGIN": "none",
            "NCCL_ENV_PLUGIN": "none",
            "NCCL_MNNVL_ENABLE": "0",
            "NCCL_NVLS_ENABLE": str(args.nvls_enable),
            "NCCL_BUFFSIZE": "4194304",
            "NCCL_MIN_NCHANNELS": str(args.nccl_channels),
            "NCCL_MAX_NCHANNELS": str(args.nccl_channels),
            "NCCL_SOCKET_IFNAME": sock_if,
            "GLOO_SOCKET_IFNAME": sock_if,
            "NCCL_IB_GID_INDEX": str(gid_idx),
            "NCCL_IB_TC": os.environ.get("NCCL_IB_TC", "160"),
            "NCCL_IB_QPS_PER_CONNECTION": os.environ.get("NCCL_IB_QPS_PER_CONNECTION", "4"),
            "NVSHMEM_IB_GID_INDEX": str(gid_idx),
            "NVSHMEM_IB_ENABLE_IBGDA": "1",
            "NVSHMEM_IB_TRAFFIC_CLASS": os.environ.get("NVSHMEM_IB_TRAFFIC_CLASS", "160"),
            "NVSHMEM_ENABLE_NIC_PE_MAPPING": "1",
            "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME": sock_if,
            "VCOMM_AUTOLOAD": "1",
            "VCOMM_ENABLE_OFFLOAD": "1",
            "VCOMM_POOL_ENABLE_OFFLOAD": "1",
            "VCOMM_POOL_STATEFUL_RESIDENT_MB": "0",
            "VCOMM_RESUME_PROF": "1",
        }
        if ib_hca:
            base_env["NCCL_IB_HCA"] = ib_hca
        if nvshmem_hcas:
            base_env["NVSHMEM_HCA_LIST"] = nvshmem_hcas
            base_env["NVSHMEM_IB_HCA"] = nvshmem_hcas

        log_dir = out_root / "logs" / "vcomm_ablation"
        log_dir.mkdir(parents=True, exist_ok=True)
        py_worker = str(REPO_ROOT / "benchmarks" / "h20_32gpu" / "eval_vcomm_ablation.py")

        records: List[Dict[str, Any]] = []
        port = args.dist_port
        backend_seen = args.deepep_backend

        for cfg_id, label, opt1, opt2, opt3, opt4 in selected:
            ctrl.run_single_per_node(
                node_list,
                ["bash", "-lc", "rm -rf /dev/shm/nccl-* /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true"],
                label="clean_shm",
            )
            port += 1
            n_it = args.base_iters if opt2 == 0 else args.iters
            env_cfg = dict(base_env)
            env_cfg["VCOMM_POOL_OPT_CTRL_COMPACT"] = str(opt1)
            env_cfg["VCOMM_POOL_OPT_SUPERSLAB"] = str(opt2)
            env_cfg["VCOMM_POOL_OPT_UMBRELLA"] = str(opt3)
            env_cfg["VCOMM_POOL_OPT_BATCH"] = str(opt4)

            print(
                f"\n>>> Running [{cfg_id}] ({label}) | opts=({opt1},{opt2},{opt3},{opt4}) | "
                f"{args.num_nodes}x{args.gpus_per_node}={world_size} GPUs | iters={n_it} ...",
                flush=True,
            )

            res = ctrl.run_distributed_ranks(
                node_ranks=node_list,
                gpus_per_node_list=gpu_list,
                argv=[
                    "python3",
                    py_worker,
                    "--config", cfg_id,
                    "--iters", str(n_it),
                    "--nvl-mb", str(args.nvl_mb),
                    "--rdma-mb", str(args.rdma_mb),
                    "--deepep-backend", args.deepep_backend,
                ],
                master_port=port,
                env=env_cfg,
                timeout_sec=args.timeout,
                label=f"ablation_{cfg_id}",
            )

            # Save audit logs
            log_parts: List[str] = []
            for nr, r in sorted(res.items()):
                log_parts.append(
                    f"=== NODE {nr} rc={r.get('rc')} timed_out={r.get('timed_out')} elapsed={r.get('elapsed_s', 0):.2f}s ==="
                )
                per_rank = r.get("per_rank", {})
                if per_rank:
                    for rk_s, rv in sorted(per_rank.items(), key=lambda kv: int(kv[0])):
                        if int(rk_s) == 0 or rv.get("rc") != 0:
                            log_parts.append(
                                f"--- Rank {rk_s} rc={rv.get('rc')} ---\n{rv.get('stdout', '')}\n--- STDERR ---\n{rv.get('stderr', '')}"
                            )
                else:
                    log_parts.append(f"{r.get('stdout', '')}\n--- STDERR ---\n{r.get('stderr', '')}")
            (log_dir / f"{cfg_id}.log").write_text("\n".join(log_parts), encoding="utf-8")

            r0_info = res.get(0, {}).get("per_rank", {}).get("0", {})
            r0_out = r0_info.get("stdout", "") or res.get(0, {}).get("stdout", "")
            r0_err = r0_info.get("stderr", "") or res.get(0, {}).get("stderr", "")

            parsed = parse_csv_abl_line(r0_out)
            if parsed is not None:
                backend_seen = str(parsed.get("deepep_backend", backend_seen))
                prof_samples = parse_prof_lines(r0_err)
                prof_agg = aggregate_prof_steady(
                    prof_samples, n_it, int(parsed.get("nccl_groups", 10)), opt4
                )
                parsed.update(prof_agg)
                records.append(parsed)
                print(
                    f"  [DONE {cfg_id}] Active={parsed['active_hbm_mb']:.1f}MB | "
                    f"Reclaimed={parsed['reclaimed_mb']:.1f}MB ({parsed['reclaim_pct']:.2f}%) | "
                    f"HostKB={parsed['host_backup_kb']:.1f} | "
                    f"Susp={parsed['suspend_ms']:.2f}ms + Res={parsed['resume_ms']:.2f}ms = "
                    f"Total={parsed['total_ms']:.2f}ms (NCCL={parsed['nccl_susp_ms'] + parsed['nccl_res_ms']:.2f}ms) | "
                    f"Status={parsed['status']}",
                    flush=True,
                )
            else:
                timed_out = any(r.get("timed_out") for r in res.values())
                st_str = "TIMEOUT" if timed_out else "ERROR"
                err_tail = (r0_err or r0_out)[-300:].replace("\n", " | ")
                print(f"  [FAIL {cfg_id}] {st_str}: {err_tail}", flush=True)
                records.append(
                    {
                        "config": cfg_id,
                        "label": label,
                        "opt1_compact": opt1,
                        "opt2_superslab": opt2,
                        "opt3_umbrella": opt3,
                        "opt4_batch": opt4,
                        "world_size": world_size,
                        "num_nodes": args.num_nodes,
                        "nccl_groups": 0,
                        "deepep_backend": backend_seen,
                        "nvl_mb": args.nvl_mb,
                        "rdma_mb": args.rdma_mb,
                        "active_hbm_mb": -1.0,
                        "nccl_hbm_mb": -1.0,
                        "deepep_hbm_mb": -1.0,
                        "reclaimed_mb": -1.0,
                        "reclaim_pct": 0.0,
                        "residual_mb": -1.0,
                        "host_backup_kb": -1.0,
                        "nccl_susp_ms": -1.0,
                        "nccl_res_ms": -1.0,
                        "deepep_susp_ms": -1.0,
                        "deepep_res_ms": -1.0,
                        "suspend_ms": -1.0,
                        "resume_ms": -1.0,
                        "total_ms": -1.0,
                        "p99_total_ms": -1.0,
                        "eff_bw_gibs": 0.0,
                        "graph_pass": 0,
                        "nccl_ok": 0,
                        "deepep_ok": 0,
                        "va_invariant": 0,
                        "rkey_invariant": 0,
                        "status": st_str,
                    }
                )

        finalize_and_report(
            records,
            out_dir=out_root,
            num_nodes=args.num_nodes,
            world_size=world_size,
            setting_meta={
                "nccl_channels": args.nccl_channels,
                "nvls_enable": args.nvls_enable,
                "nvl_mb": args.nvl_mb,
                "rdma_mb": args.rdma_mb,
                "deepep_backend": backend_seen,
            },
        )
    finally:
        ctrl.shutdown_all()


if __name__ == "__main__":
    main()
