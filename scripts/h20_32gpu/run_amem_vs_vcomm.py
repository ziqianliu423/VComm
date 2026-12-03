#!/usr/bin/env python3
"""
4x8 H20 (32 GPUs) 4-Memory-Type Master Orchestrator & Report Summarizer:
Compares Upstream_NCCL_232 vs VComm (plus optional Ant_AMem via --include-amem) across:
  1. G1_P2P         : Pure Intra-Node NVLink P2P Memory (32 GPUs)
  2. G2_RDMA_Buffer : Pure Cross-Node RoCEv2 GPUDirect RDMA Buffer (32 GPUs)
  3. G3_DeepEP      : Real DeepEP (`deep_ep.Buffer` NVLink IPC + NVSHMEM RDMA, 32 GPUs)
  4. G4_All_Mix     : Full-Stack Mixed P2P + RDMA Buffer + Hybrid NCCL + DeepEP (32 GPUs)

Outputs:
  - `<out_dir>/results/mem_types_amem_vs_vcomm_<N>n<G>g.csv`
  - `<out_dir>/results/amem_vs_vcomm_4groups.csv`
  - `<out_dir>/results/mem_types_amem_vs_vcomm_<N>n<G>g.json`
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

CSV_HEADER = (
    "group_id,memory_type,transports,num_gpus,system,"
    "active_hbm_mb,nccl_hbm_mb,deepep_hbm_mb,"
    "reclaimed_mb,cluster_reclaimed_gib,reclaim_pct,leaked_mb,"
    "suspend_ms,resume_ms,total_ms,p99_total_ms,"
    "nccl_susp_ms,deepep_susp_ms,nccl_res_ms,deepep_res_ms,"
    "eff_bw_gibs,va_invariant,rkey_invariant,status"
)


def _default_master_ip() -> str:
    env_ip = os.environ.get("MASTER_IP", "").strip()
    if env_ip:
        return env_ip
    try:
        from zero_ssh_coordinator import collect_node_hardware_profile

        hw = collect_node_hardware_profile()
        lip = hw.get("local_ip", "")
        if lip and lip != "127.0.0.1":
            return lip
    except Exception:
        pass
    try:
        import subprocess

        out = subprocess.check_output(["ip", "-4", "-o", "addr", "show", "bond1"], text=True, stderr=subprocess.DEVNULL)
        for ln in out.splitlines():
            parts = ln.split()
            if len(parts) >= 4:
                return parts[3].split("/")[0]
    except Exception:
        pass
    return "127.0.0.1"


def _strip_vcomm_ld_path(ld_path: str) -> str:
    kept = [
        p for p in ld_path.split(":")
        if p and "/opt/vcomm" not in p and "vcomm_nccl" not in p and "vcomm_pool" not in p
    ]
    return ":".join(kept)


def _parse_csv_row(row: str) -> Optional[Dict[str, Any]]:
    parts = [x.strip() for x in row.strip().split(",")]
    if len(parts) < 24:
        return None
    try:
        return {
            "group_id": parts[0],
            "memory_type": parts[1],
            "transports": parts[2],
            "num_gpus": int(parts[3]),
            "system": parts[4],
            "active_hbm_mb": float(parts[5]),
            "nccl_hbm_mb": float(parts[6]),
            "deepep_hbm_mb": float(parts[7]),
            "reclaimed_mb": float(parts[8]),
            "cluster_reclaimed_gib": float(parts[9]),
            "reclaim_pct": float(parts[10]),
            "leaked_mb": float(parts[11]),
            "suspend_ms": float(parts[12]),
            "resume_ms": float(parts[13]),
            "total_ms": float(parts[14]),
            "p99_total_ms": float(parts[15]),
            "nccl_susp_ms": float(parts[16]),
            "deepep_susp_ms": float(parts[17]),
            "nccl_res_ms": float(parts[18]),
            "deepep_res_ms": float(parts[19]),
            "eff_bw_gibs": float(parts[20]),
            "va_invariant": bool(int(parts[21])),
            "rkey_invariant": bool(int(parts[22])),
            "status": parts[23],
            "csv_row": row.strip(),
        }
    except Exception:
        return None


def print_and_save_summary(
    records: List[Dict[str, Any]],
    num_nodes: int,
    gpus_per_node: int,
    out_dir: Path,
) -> None:
    tot_g = num_nodes * gpus_per_node
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_rows = [r["csv_row"] for r in records]
    csv_text = "\n".join([CSV_HEADER] + csv_rows) + "\n"

    p_main = out_dir / f"mem_types_amem_vs_vcomm_{num_nodes}n{tot_g}g.csv"
    p_compat1 = out_dir / f"amem_vs_vcomm_{num_nodes}n{tot_g}g.csv"
    p_compat2 = out_dir / "amem_vs_vcomm_4groups.csv"
    p_json = out_dir / f"mem_types_amem_vs_vcomm_{num_nodes}n{tot_g}g.json"

    p_main.write_text(csv_text, encoding="utf-8")
    p_compat1.write_text(csv_text, encoding="utf-8")
    p_compat2.write_text(csv_text, encoding="utf-8")
    p_json.write_text(json.dumps({"cluster": f"{num_nodes}x{gpus_per_node}", "results": records}, indent=2) + "\n", encoding="utf-8")

    sys_names = sorted({r["system"] for r in records})
    print("\n" + "=" * 144)
    print(f"=== [4-MEMORY-TYPE RECLAMATION SUMMARY] Cluster: {num_nodes}x{gpus_per_node} = {tot_g} H20 GPUs ({' vs '.join(sys_names)}) ===")
    print("-" * 144)
    print(
        f"{'MemoryType':<13} | {'System':<17} | {'GPUs':>4} | {'Active(MB)':>10} | "
        f"{'Reclaim(MB)':>11} | {'Cluster(GiB)':>12} | {'Recl%':>7} | {'Leak(MB)':>9} | "
        f"{'Suspend(ms)':>11} | {'Resume(ms)':>10} | {'Total(ms)':>10} | {'Status':<16}"
    )
    print("-" * 144)

    for r in records:
        if r["active_hbm_mb"] < 0:
            print(
                f"{r['memory_type']:<13} | {r['system']:<17} | {r['num_gpus']:>4d} | {'--':>10} | "
                f"{'--':>11} | {'--':>12} | {'0.00%':>7} | {'--':>9} | "
                f"{'--':>11} | {'--':>10} | {'--':>10} | {r['status']:<16}"
            )
        else:
            print(
                f"{r['memory_type']:<13} | {r['system']:<17} | {r['num_gpus']:>4d} | {r['active_hbm_mb']:>10.1f} | "
                f"{r['reclaimed_mb']:>11.1f} | {r['cluster_reclaimed_gib']:>12.2f} | {r['reclaim_pct']:>6.2f}% | {r['leaked_mb']:>9.1f} | "
                f"{r['suspend_ms']:>11.2f} | {r['resume_ms']:>10.2f} | {r['total_ms']:>10.2f} | {r['status']:<16}"
            )
    print("=" * 144)

    by_type: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in records:
        by_type.setdefault(r["memory_type"], {})[r["system"]] = r

    print("\n--- [VComm vs Baseline Head-to-Head Takeaways] ---")
    for mtype in ("P2P", "RDMA_Buffer", "DeepEP", "DeepEP_V2", "All_Mix"):
        if mtype not in by_type:
            continue
        vc = by_type[mtype].get("VComm")
        up = by_type[mtype].get("Upstream_NCCL_232")
        am = by_type[mtype].get("Ant_AMem")
        if not vc or vc["active_hbm_mb"] < 0:
            continue
        if up and up["status"] == "PASS" and up["active_hbm_mb"] >= 0:
            upfront_saved = max(0.0, up["active_hbm_mb"] - vc["active_hbm_mb"])
            tot_freed = vc["reclaimed_mb"] + upfront_saved
            sp = up["total_ms"] / max(1e-3, vc["total_ms"]) if up["total_ms"] > 0.1 else 0.0
            sp_str = f"{sp:.2f}x faster" if up["reclaimed_mb"] > 10.0 else "Upstream 0% reclaim"
            print(
                f"  * {mtype:<12}: Sleep Leaked {up['leaked_mb']:.1f} -> {vc['leaked_mb']:.1f} MB/GPU | "
                f"Total Freed vs Baseline {up['reclaimed_mb']:.1f} -> {tot_freed:.1f} MB/GPU "
                f"(+{upfront_saved:.1f} MB Opt1 upfront) | Switch {up['total_ms']:.2f} -> {vc['total_ms']:.2f} ms ({sp_str})"
            )
        elif am:
            am_st = am["status"]
            print(
                f"  * {mtype:<12}: Ant_AMem -> {am_st} | "
                f"VComm -> Reclaimed {vc['reclaimed_mb']:.1f} MB/GPU ({vc['cluster_reclaimed_gib']:.2f} GiB cluster, {vc['reclaim_pct']:.2f}%), "
                f"Total={vc['total_ms']:.2f} ms"
            )

    print(f"\n=== [SAVED] CSV  -> {p_main} ===")
    print(f"=== [SAVED] JSON -> {p_json} ===\n", flush=True)


def build_plan(
    num_nodes: int,
    gpus_per_node: int,
    selected_groups: List[str],
) -> List[Tuple[str, str, str, str, List[int], List[int]]]:
    tot_g = num_nodes * gpus_per_node
    tag = f"{num_nodes}N{tot_g}G"
    all_nodes = list(range(num_nodes))
    all_gpus = list(range(gpus_per_node))

    full_plan = [
        ("p2p",       "G1_P2P",         f"G1_{tag}_P2P",         "P2P",         "IntraNode_NVLink_P2P_Only",          all_nodes, all_gpus),
        ("rdma",      "G2_RDMA_Buffer", f"G2_{tag}_RDMA_Buffer", "RDMA_Buffer", "CrossNode_RoCEv2_RDMA_Only",         all_nodes, all_gpus),
        ("deepep",    "G3_DeepEP",      f"G3_{tag}_DeepEP",      "DeepEP",      "DeepEP_Hybrid_NVLink+NVSHMEM_RDMA",  all_nodes, all_gpus),
        ("deepep_v2", "G5_DeepEP_V2",   f"G5_{tag}_DeepEP_V2",   "DeepEP_V2",   "DeepEP_V2_NCCL_GIN+SymmetricWindow", all_nodes, all_gpus),
        ("mix",       "G4_All_Mix",     f"G4_{tag}_All_Mix",     "All_Mix",     "Mixed_P2P+RDMA_Buffer+DeepEP",       all_nodes, all_gpus),
    ]
    sel = {s.strip().lower() for s in selected_groups if s.strip()}
    if not sel or "all" in sel:
        return [(gid, disp, mtype, tr, nl, gl) for _, gid, disp, mtype, tr, nl, gl in full_plan]
    alias_map = {
        "deepepv2": "deepep_v2",
        "v2": "deepep_v2",
        "g5": "g5_deepep_v2",
        "g1": "g1_p2p",
        "g2": "g2_rdma_buffer",
        "g3": "g3_deepep",
        "g4": "g4_all_mix",
    }
    norm_sel = {alias_map.get(s, s) for s in sel}
    out = []
    for short_k, gid, disp, mtype, tr, nl, gl in full_plan:
        if short_k in norm_sel or gid.lower() in norm_sel or disp.lower() in norm_sel or mtype.lower() in norm_sel:
            out.append((gid, disp, mtype, tr, nl, gl))
    if not out:
        valid = [f"{sk} ({gid})" for sk, gid, *_ in full_plan]
        raise ValueError(f"No matching groups for --groups={selected_groups}. Valid options: {', '.join(valid)}")
    return out


def summarize_from_json_dir(
    json_dir: Path,
    num_nodes: int,
    gpus_per_node: int,
    systems: List[str],
    selected_groups: List[str],
    out_dir: Path,
) -> None:
    plan = build_plan(num_nodes, gpus_per_node, selected_groups)
    records: List[Dict[str, Any]] = []
    for gid, disp_id, mem_type, tr_desc, n_list, g_list in plan:
        ws = len(n_list) * len(g_list)
        for sys_name in systems:
            jf = json_dir / f"{disp_id}_{sys_name}.json"
            status_file = json_dir / f"{disp_id}_{sys_name}.status"
            if jf.is_file():
                data = json.loads(jf.read_text(encoding="utf-8"))
                records.append(data)
            elif status_file.is_file():
                st = status_file.read_text(encoding="utf-8").strip() or "ERROR"
                row = (
                    f"{disp_id},{mem_type},{tr_desc},{ws},{sys_name},"
                    f"-1,-1,-1,-1,0.00,0.00,-1,-1,-1,-1,-1,-1,-1,-1,-1,0.000,0,0,{st}"
                )
                parsed = _parse_csv_row(row)
                if parsed:
                    records.append(parsed)
    print_and_save_summary(records, num_nodes, gpus_per_node, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="4x8 H20 4-Memory-Type Orchestrator (Upstream_NCCL_232 vs VComm)")
    ap.add_argument("--master-ip", default=_default_master_ip())
    ap.add_argument("--ctrl-port", type=int, default=int(os.environ.get("MASTER_CTRL_PORT", "29600")))
    ap.add_argument("--dist-port", type=int, default=int(os.environ.get("MASTER_DIST_PORT", "29520")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "4")))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    ap.add_argument("--groups", type=str, default="all", help="Comma-separated subset: p2p,rdma,deepep,deepep_v2,mix or all")
    ap.add_argument("--systems", type=str, default="", help="Optional explicit comma-separated systems: Upstream_NCCL_232,VComm[,Ant_AMem]")
    ap.add_argument("--iters", type=int, default=5, help="1 warmup + (iters-1) steady cycles")
    ap.add_argument("--nccl-channels", type=int, default=int(os.environ.get("NCCL_CHANNELS", "8")))
    ap.add_argument("--nvl-mb", type=int, default=int(os.environ.get("DEEPEP_NVL_MB", "1024")))
    ap.add_argument("--rdma-mb", type=int, default=int(os.environ.get("DEEPEP_RDMA_MB", "2040")))
    ap.add_argument("--ep-mb", type=int, default=0, help="Legacy alias overriding --rdma-mb if > 0")
    ap.add_argument("--rdma-groups", type=int, default=6)
    ap.add_argument("--deepep-backend", choices=["auto", "v1_hybrid", "symmep"], default="auto")
    ap.add_argument("--amem-free-tag", type=str, default=os.environ.get("AMEM_NCCL_OFFLOAD_FREE_TAG", "7"))
    ap.add_argument("--amem-timeout", type=float, default=90.0)
    ap.add_argument("--include-upstream", action="store_true", help="Compatibility flag (Upstream_NCCL_232 is included by default)")
    ap.add_argument("--include-amem", action="store_true", help="Also evaluate Ant_AMem (disabled by default on 8-GPU/node H20)")
    ap.add_argument("--skip-auto-build", action="store_true", help="Skip auto-building missing baselines on nodes")
    ap.add_argument("--out-dir", default=os.environ.get("VCOMM_OUT_DIR", str(REPO_ROOT.parent / "vcomm_eval_out")))
    ap.add_argument("--summarize-json-dir", type=str, default="", help="Summarize existing torchrun JSON outputs")
    args = ap.parse_args()

    if args.ep_mb > 0:
        args.rdma_mb = args.ep_mb

    out_root = Path(args.out_dir).resolve()
    out_dir = out_root / "results"
    log_dir = out_root / "logs" / "amem_vs_vcomm"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    selected_groups = [g.strip() for g in args.groups.split(",") if g.strip()]
    if args.systems.strip():
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    else:
        systems = ["Upstream_NCCL_232", "VComm"]
        if args.include_amem or os.environ.get("INCLUDE_AMEM", "0") == "1":
            systems = ["Ant_AMem"] + systems

    if args.summarize_json_dir:
        summarize_from_json_dir(
            Path(args.summarize_json_dir),
            args.num_nodes,
            args.gpus_per_node,
            systems,
            selected_groups,
            out_dir,
        )
        return

    from zero_ssh_coordinator import ClusterController

    ctrl = ClusterController(master_ip=args.master_ip, ctrl_port=args.ctrl_port, num_nodes=args.num_nodes)
    ctrl.start_and_wait_for_workers(start_local_rank0=True)

    bundle = os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines")
    shim_so = "/opt/vcomm/lib/libvcomm_hostname_shim.so"
    hook_so = "/opt/vcomm/lib/libvcomm_pg_hook.so"
    vcomm_nccl = "/opt/vcomm/lib/libnccl.so.2.32.7"

    # Auto-check & build VComm hooks + hostname shim + Upstream_NCCL_232 across all nodes in parallel!
    if not args.skip_auto_build:
        need_amem_flag = "1" if "Ant_AMem" in systems else "0"
        need_up_flag = "1" if "Upstream_NCCL_232" in systems else "0"
        if need_amem_flag == "1" and need_up_flag == "1":
            build_flag = ""
        elif need_amem_flag == "1":
            build_flag = "--amem-only"
        else:
            build_flag = "--upstream-only"

        check_and_build_cmd = (
            f"CUDA_H=\"${{CUDA_HOME:-/usr/local/cuda}}\"; "
            f"[ -d \"$CUDA_H/include\" ] || for c in /usr/local/cuda-12.9 /usr/local/cuda-12* /usr/local/cuda*; do [ -d \"$c/include\" ] && CUDA_H=\"$c\" && break; done; "
            f"mkdir -p /opt/vcomm/lib /opt/vcomm/python/vcomm/lib /opt/vcomm/python/vcomm; "
            f"CC_BIN=\"$(command -v gcc 2>/dev/null || command -v g++ 2>/dev/null || echo gcc)\"; "
            f"if [ ! -f '{shim_so}' ] || [ '{REPO_ROOT}/scripts/h20_32gpu/vcomm_hostname_shim.c' -nt '{shim_so}' ]; then "
            f"  \"$CC_BIN\" -x c -shared -fPIC -O2 -o '{shim_so}' '{REPO_ROOT}/scripts/h20_32gpu/vcomm_hostname_shim.c' -ldl; "
            f"fi; "
            f"if [ ! -f '{vcomm_nccl}' ] || find '{REPO_ROOT}/vcomm_nccl/src' -type f \\( -name '*.cc' -o -name '*.cu' -o -name '*.h' \\) -newer '{vcomm_nccl}' -print -quit 2>/dev/null | grep -q .; then "
            f"  bash '{REPO_ROOT}/scripts/h20_32gpu/setup_tencent_h20_node.sh' --no-slime --prefix=/opt/vcomm; "
            f"fi; "
            f"if [ -f '{vcomm_nccl}' ]; then "
            f"  if [ ! -f /opt/vcomm/lib/libvcomm_pool.so ] || find '{REPO_ROOT}/vcomm_pool' -type f \\( -name '*.cpp' -o -name '*.c' -o -name '*.h' \\) -newer /opt/vcomm/lib/libvcomm_pool.so -print -quit 2>/dev/null | grep -q .; then "
            f"    make -C '{REPO_ROOT}/vcomm_pool' build/libvcomm_pool.so CUDA_HOME=\"$CUDA_H\" && "
            f"    cp -f '{REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so' /opt/vcomm/lib/libvcomm_pool.so && "
            f"    cp -f '{REPO_ROOT}/vcomm_pool/build/libvcomm_pool.so' /opt/vcomm/python/vcomm/lib/libvcomm_pool.so; "
            f"  fi; "
            f"  if [ ! -f '{hook_so}' ] || find '{REPO_ROOT}/python/vcomm/csrc' -type f \\( -name '*.cpp' -o -name '*.c' -o -name '*.h' \\) -newer '{hook_so}' -print -quit 2>/dev/null | grep -q . || [ '{REPO_ROOT}/vcomm_pool/include/vcomm_pool.h' -nt '{hook_so}' ]; then "
            f"    mkdir -p '{REPO_ROOT}/python/vcomm/lib' /opt/vcomm/lib /opt/vcomm/python/vcomm/lib && "
            f"    make -C '{REPO_ROOT}/python/vcomm' clean CUDA_HOME=\"$CUDA_H\" || true; "
            f"    make -C '{REPO_ROOT}/python/vcomm' -j 2 all CUDA_HOME=\"$CUDA_H\" NCCL_HOME=/opt/vcomm VCOMM_POOL_DIR='{REPO_ROOT}/vcomm_pool' && "
            f"    cp -f '{REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so' '{hook_so}' && "
            f"    cp -f '{REPO_ROOT}/python/vcomm/lib/libvcomm_pg_hook.so' /opt/vcomm/python/vcomm/lib/libvcomm_pg_hook.so; "
            f"  fi; "
            f"  cp -f '{REPO_ROOT}'/python/vcomm/*.py /opt/vcomm/python/vcomm/ 2>/dev/null || true; "
            f"fi; "
            f"NEED=0; "
            f"if [ '{need_amem_flag}' = '1' ] && "
            f"{{ [ ! -f '{bundle}/amem/libamem_nccl.so.1' ] || [ ! -f '{bundle}/amem/libnccl.so.2' ] || [ ! -f '{bundle}/amem/libamem_torch_compat.so' ]; }}; then NEED=1; fi; "
            f"if [ '{need_up_flag}' = '1' ] && [ ! -f '{bundle}/upstream_nccl/libnccl.so.2.32.7' ]; then NEED=1; fi; "
            f"if [ \"$NEED\" = '1' ]; then "
            f"  echo '[Auto-Build] Building missing baseline(s) on '$(hostname)' ...'; "
            f"  CUDA_HOME=\"$CUDA_H\" BASELINE_BUNDLE_DIR='{bundle}' GPU_ARCH=sm_90 bash '{REPO_ROOT}/scripts/h20_32gpu/build_optional_baselines.sh' {build_flag}; "
            f"else "
            f"  echo '[Auto-Build] VComm & Baselines ready on '$(hostname); "
            f"fi"
        )
        print("=== [Prep] Checking / auto-building VComm stack & Upstream NCCL 2.32.7 across all nodes ===", flush=True)
        prep_res = ctrl.run_single_per_node(
            range(args.num_nodes),
            ["bash", "-lc", check_and_build_cmd],
            cwd=str(REPO_ROOT),
            timeout_sec=1800.0,
            label="prep_baselines",
        )
        for nr, r in sorted(prep_res.items()):
            tail = (r.get("stdout", "") or "").strip().splitlines()[-2:]
            print(f"  [Node {nr}] rc={r.get('rc')} {' | '.join(tail)}", flush=True)

    p0 = ctrl.profiles[0]
    sock_if = os.environ.get("NCCL_SOCKET_IFNAME", "").strip() or p0.get("socket_ifname", "bond1")
    gid_idx = os.environ.get("NCCL_IB_GID_INDEX", "").strip() or str(p0.get("gid_index", 3))
    active_nics = p0.get("active_nics", [])
    ib_hca = os.environ.get("NCCL_IB_HCA", "").strip() or ("=" + ",".join(active_nics) if active_nics else "")
    nv_hca = os.environ.get("NVSHMEM_HCA_LIST", "").strip() or (",".join(f"{n}:1" for n in active_nics) if active_nics else "")

    common_env: Dict[str, str] = {
        "OMP_NUM_THREADS": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "AUTO_NODE_FABRIC": "1",
        "VCOMM_UNIQUE_HOSTNAME": "1",
        "VCOMM_HOSTNAME_OVERRIDE": "",
        "EP_SUPPRESS_NCCL_CHECK": "1",
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_GIN_ENABLE": "1",
        "NCCL_NET_GDR_LEVEL": "SYS",
        "NCCL_NET_PLUGIN": "none",
        "NCCL_PROFILER_PLUGIN": "none",
        "NCCL_TUNER_PLUGIN": "none",
        "NCCL_ENV_PLUGIN": "none",
        "NCCL_MNNVL_ENABLE": "0",
        "NCCL_NVLS_ENABLE": os.environ.get("NCCL_NVLS_ENABLE", "0"),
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
        "NVSHMEM_ENABLE_NIC_PE_MAPPING": os.environ.get("VCOMM_NVSHMEM_NIC_PE_MAPPING", "0"),
        "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME": sock_if,
        "PYTORCH_CUDA_ALLOC_CONF": "",
        "SLIME_ENABLE_EXPANDABLE_SEGMENTS": "0",
    }
    if ib_hca:
        common_env["NCCL_IB_HCA"] = ib_hca
    if nv_hca:
        common_env["NVSHMEM_HCA_LIST"] = nv_hca
        common_env["NVSHMEM_IB_HCA"] = nv_hca

    cuda_lib = f"{os.environ.get('CUDA_HOME', '/usr/local/cuda')}/lib64"
    clean_ld = _strip_vcomm_ld_path(os.environ.get("LD_LIBRARY_PATH", ""))
    sys_preloads = [
        p.strip() for p in os.environ.get("LD_PRELOAD", "").replace(",", ":").split(":")
        if p.strip()
        and "libvcomm" not in p
        and "libnccl" not in p
        and "libamem" not in p
        and "torch_memory_saver" not in p
    ]
    base_preloads = list(sys_preloads) + [shim_so]

    def make_env(sys_name: str, run_seq: int) -> Dict[str, str]:
        e = dict(common_env)
        if sys_name == "Ant_AMem":
            amem_plug = f"{bundle}/amem/libamem_nccl.so.1"
            amem_nccl = f"{bundle}/amem/libnccl.so.2"
            amem_compat = f"{bundle}/amem/libamem_torch_compat.so"
            preloads = list(base_preloads) + [amem_plug, amem_nccl]
            if os.path.isfile(amem_compat):
                preloads.append(amem_compat)
            e["LD_PRELOAD"] = ":".join(preloads)
            e["LD_LIBRARY_PATH"] = ":".join(p for p in [f"{bundle}/amem", cuda_lib, clean_ld] if p)
            e["AMEM_ENABLE"] = "1"
            e["AMEM_GROUPID"] = str(300 + run_seq * 10)
            e["AMEM_LIB"] = amem_plug
            if args.amem_free_tag:
                e["AMEM_NCCL_OFFLOAD_FREE_TAG"] = str(args.amem_free_tag)
            e["VLLM_NCCL_SO_PATH"] = ""
            e["VCOMM_AUTOLOAD"] = "0"
            e["VCOMM_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
        elif sys_name == "Upstream_NCCL_232":
            up_nccl = f"{bundle}/upstream_nccl/libnccl.so.2.32.7"
            e["LD_PRELOAD"] = ":".join(list(base_preloads) + [hook_so, up_nccl])
            e["LD_LIBRARY_PATH"] = ":".join(p for p in [f"{bundle}/upstream_nccl", cuda_lib, clean_ld] if p)
            e["VLLM_NCCL_SO_PATH"] = up_nccl
            e["VCOMM_AUTOLOAD"] = "0"
            e["VCOMM_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
        else:
            e["LD_PRELOAD"] = ":".join(list(base_preloads) + [hook_so, vcomm_nccl])
            e["LD_LIBRARY_PATH"] = ":".join(p for p in ["/opt/vcomm/lib", cuda_lib, clean_ld] if p)
            e["VLLM_NCCL_SO_PATH"] = vcomm_nccl
            e["VCOMM_AUTOLOAD"] = "1"
            e["VCOMM_ENABLE_OFFLOAD"] = "1"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
            e["VCOMM_POOL_OPT_CTRL_COMPACT"] = "1"
            e["VCOMM_POOL_OPT_SUPERSLAB"] = "1"
            e["VCOMM_POOL_OPT_UMBRELLA"] = "1"
            e["VCOMM_POOL_OPT_BATCH"] = "1"
            e["VCOMM_POOL_STATEFUL_RESIDENT_MB"] = "0"
        return e

    plan = build_plan(args.num_nodes, args.gpus_per_node, selected_groups)
    py_bench = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_amem_vs_vcomm.py")
    json_run_dir = log_dir / f"json_{args.num_nodes}n{args.num_nodes * args.gpus_per_node}g"
    json_run_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, Any]] = []
    port = args.dist_port
    run_seq = 0

    for gid, disp_id, mem_type, tr_desc, n_list, g_list in plan:
        ws = len(n_list) * len(g_list)
        for sys_name in systems:
            run_seq += 1
            port += 1
            clean_cmd = (
                f"bash '{REPO_ROOT}/scripts/h20_32gpu/clean_gpu.sh' --keep-worker >/dev/null 2>&1 || true; "
                "rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* 2>/dev/null || true"
            )
            ctrl.run_single_per_node(n_list, ["bash", "-lc", clean_cmd], label="clean_shm")

            t_lim = (
                args.amem_timeout
                if sys_name == "Ant_AMem"
                else float(os.environ.get("BENCH_TIMEOUT", "60"))
            )
            out_jf = json_run_dir / f"{disp_id}_{sys_name}.json"
            out_jf.unlink(missing_ok=True)

            print(
                f"\n>>> Running [{disp_id} ({mem_type}) | {sys_name} | {ws} GPUs] "
                f"(channels={args.nccl_channels}, DeepEP={args.nvl_mb}+{args.rdma_mb}MB, timeout={t_lim:.0f}s) ...",
                flush=True,
            )

            res = ctrl.run_distributed_ranks(
                node_ranks=n_list,
                gpus_per_node_list=g_list,
                argv=[
                    "python3",
                    py_bench,
                    "--group-id", gid,
                    "--display-id", disp_id,
                    "--system", sys_name,
                    "--iters", str(args.iters),
                    "--nvl-mb", str(args.nvl_mb),
                    "--rdma-mb", str(args.rdma_mb),
                    "--rdma-groups", str(args.rdma_groups),
                    "--deepep-backend", args.deepep_backend,
                    "--out-json", str(out_jf),
                ],
                master_port=port,
                env=make_env(sys_name, run_seq),
                timeout_sec=t_lim,
                label=f"{disp_id}_{sys_name}",
            )

            log_txt = "\n".join(
                f"=== NODE {nr} rc={r.get('rc')} timed_out={r.get('timed_out')} ===\n{r.get('stdout','')}\n{r.get('stderr','')}"
                for nr, r in sorted(res.items())
            )
            (log_dir / f"{disp_id}_{sys_name}.log").write_text(log_txt, encoding="utf-8")

            out0 = res.get(0, {}).get("stdout", "")
            matched = [ln.split("CSV_CMP,", 1)[1].strip() for ln in out0.splitlines() if "CSV_CMP," in ln]
            if out_jf.is_file():
                rec = json.loads(out_jf.read_text(encoding="utf-8"))
                print(f"  [RESULT] {rec['csv_row']}", flush=True)
                records.append(rec)
            elif matched:
                parsed = _parse_csv_row(matched[-1])
                if parsed:
                    print(f"  [RESULT] {parsed['csv_row']}", flush=True)
                    records.append(parsed)
            elif any(r.get("timed_out") for r in res.values()):
                ctrl.run_single_per_node(n_list, ["bash", "-lc", clean_cmd], label="clean_timeout")
                dl = (
                    f"{disp_id},{mem_type},{tr_desc},{ws},{sys_name},"
                    f"-1,-1,-1,-1,0.00,0.00,-1,-1,-1,-1,-1,-1,-1,-1,-1,0.000,0,0,DEADLOCK_TIMEOUT"
                )
                print(f"  [RESULT] {dl}", flush=True)
                parsed = _parse_csv_row(dl)
                if parsed:
                    records.append(parsed)
            else:
                err_tail = (res.get(0, {}).get("stderr", "") or log_txt)[-350:].replace("\n", " | ")
                fl = (
                    f"{disp_id},{mem_type},{tr_desc},{ws},{sys_name},"
                    f"-1,-1,-1,-1,0.00,0.00,-1,-1,-1,-1,-1,-1,-1,-1,-1,0.000,0,0,ERROR"
                )
                print(f"  [RESULT] {fl}\n  [ERR] {err_tail}", flush=True)
                parsed = _parse_csv_row(fl)
                if parsed:
                    records.append(parsed)

    print_and_save_summary(records, args.num_nodes, args.gpus_per_node, out_dir)
    ctrl.shutdown_all()


if __name__ == "__main__":
    main()
