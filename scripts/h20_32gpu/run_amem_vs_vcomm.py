#!/usr/bin/env python3
"""
Focused 4-Group Master Orchestrator: Ant_AMem vs VComm on 4x8 H20 (32 GPUs).
Runs in ~3-5 minutes total (zero SSH) and outputs `results/h20_32gpu/amem_vs_vcomm_4groups.csv`.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from zero_ssh_coordinator import ClusterController, collect_node_hardware_profile


def _default_master_ip() -> str:
    env_ip = os.environ.get("MASTER_IP", "").strip()
    if env_ip:
        return env_ip
    hw = collect_node_hardware_profile()
    lip = hw.get("local_ip", "")
    if lip and lip != "127.0.0.1":
        return lip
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--master-ip", default=_default_master_ip())
    ap.add_argument("--ctrl-port", type=int, default=int(os.environ.get("MASTER_CTRL_PORT", "29600")))
    ap.add_argument("--dist-port", type=int, default=int(os.environ.get("MASTER_DIST_PORT", "29520")))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "4")))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    ap.add_argument("--ep-mb", type=int, default=4096)
    ap.add_argument("--amem-timeout", type=float, default=45.0)
    ap.add_argument("--include-upstream", action="store_true", help="Also evaluate Upstream_NCCL_232 alongside Ant_AMem and VComm")
    ap.add_argument("--out-dir", default=os.environ.get("VCOMM_OUT_DIR", str(REPO_ROOT.parent / "vcomm_eval_out")))
    args = ap.parse_args()

    ctrl = ClusterController(master_ip=args.master_ip, ctrl_port=args.ctrl_port, num_nodes=args.num_nodes)
    ctrl.start_and_wait_for_workers(start_local_rank0=True)

    p0 = ctrl.profiles[0]
    sock_if = os.environ.get("NCCL_SOCKET_IFNAME", "").strip() or p0.get("socket_ifname", "bond1")
    gid_idx = os.environ.get("NCCL_IB_GID_INDEX", "").strip() or str(p0.get("gid_index", 3))
    ib_hca = os.environ.get("NCCL_IB_HCA", "").strip() or ",".join(p0.get("active_nics", []))

    common_env: Dict[str, str] = {
        "PYTHONDONTWRITEBYTECODE": "1",
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_NET_GDR_LEVEL": "SYS",
        "NCCL_NET_PLUGIN": "none",
        "NCCL_MNNVL_ENABLE": "0",
        "NCCL_SOCKET_IFNAME": sock_if,
        "GLOO_SOCKET_IFNAME": sock_if,
        "NCCL_IB_GID_INDEX": str(gid_idx),
        "NCCL_IB_TC": os.environ.get("NCCL_IB_TC", "160"),
        "NCCL_IB_QPS_PER_CONNECTION": os.environ.get("NCCL_IB_QPS_PER_CONNECTION", "4"),
    }
    if ib_hca:
        common_env["NCCL_IB_HCA"] = ib_hca

    bundle = os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines")
    hook_so = "/opt/vcomm/lib/libvcomm_pg_hook.so"
    vcomm_nccl = "/opt/vcomm/lib/libnccl.so.2.32.7"

    def make_env(sys_name: str, port: int) -> Dict[str, str]:
        e = dict(common_env)
        if sys_name == "Ant_AMem":
            amem_plug = f"{bundle}/amem/libamem_nccl.so.1"
            amem_nccl = f"{bundle}/amem/libnccl.so.2"
            e["LD_PRELOAD"] = f"{amem_plug}:{amem_nccl}"
            e["LD_LIBRARY_PATH"] = f"{bundle}/amem:{os.environ.get('LD_LIBRARY_PATH', '')}"
            e["AMEM_ENABLE"] = "1"
            e["AMEM_GROUPID"] = str(170 + (port % 50))
            e["AMEM_LIB"] = amem_plug
            e["VCOMM_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_AUTOLOAD"] = "0"
        elif sys_name == "Upstream_NCCL_232":
            up_nccl = f"{bundle}/upstream_nccl/libnccl.so.2.32.7"
            e["LD_PRELOAD"] = f"{hook_so}:{up_nccl}"
            e["LD_LIBRARY_PATH"] = f"{bundle}/upstream_nccl:{os.environ.get('LD_LIBRARY_PATH', '')}"
            e["VCOMM_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            e["VCOMM_AUTOLOAD"] = "0"
        else:
            e["LD_PRELOAD"] = f"{hook_so}:{vcomm_nccl}"
            e["VCOMM_ENABLE_OFFLOAD"] = "1"
            e["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
            e["VCOMM_POOL_OPT_CTRL_COMPACT"] = "1"
            e["VCOMM_POOL_OPT_SUPERSLAB"] = "1"
            e["VCOMM_POOL_OPT_UMBRELLA"] = "1"
            e["VCOMM_POOL_OPT_BATCH"] = "1"
            e["VCOMM_POOL_STATEFUL_RESIDENT_MB"] = "0"
        return e

    tot_g = args.num_nodes * args.gpus_per_node
    tag_ng = f"{args.num_nodes}N{tot_g}G"
    plan = [
        ("G1_1N8G_P2P",        f"G1_1N{args.gpus_per_node}G_P2P",               "IntraNode_NVLink_P2P",            [0],                         list(range(args.gpus_per_node))),
        ("G2_4N32G_NCCL_RDMA", f"G2_{tag_ng}_NCCL_RDMA",                        "CrossNode_NCCL_RDMA+P2P",         list(range(args.num_nodes)), list(range(args.gpus_per_node))),
        ("G3_4N32G_SymmEP_4GB",f"G3_{tag_ng}_SymmEP_{args.ep_mb // 1024}GB",    "CrossNode_SymmEP_RDMA",           list(range(args.num_nodes)), list(range(args.gpus_per_node))),
        ("G4_4N32G_Full_MoE",  f"G4_{tag_ng}_Full_MoE",                         "Orthogonal_P2P+NCCL_RDMA+SymmEP", list(range(args.num_nodes)), list(range(args.gpus_per_node))),
    ]

    py_bench = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_amem_vs_vcomm.py")
    out_root = Path(args.out_dir).resolve()
    out_dir = out_root / "results"
    log_dir = out_root / "logs" / "amem_vs_vcomm"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    systems = ["Ant_AMem", "VComm"]
    if args.include_upstream and os.path.isfile(f"{bundle}/upstream_nccl/libnccl.so.2.32.7"):
        systems = ["Ant_AMem", "Upstream_NCCL_232", "VComm"]

    header = "group_id,transports,num_gpus,system,active_hbm_mb,reclaimed_mb,reclaim_pct,leaked_mb,suspend_ms,resume_ms,total_ms,status"
    rows: List[str] = []
    port = args.dist_port

    for gid, disp_id, tr_desc, n_list, g_list in plan:
        ws = len(n_list) * len(g_list)
        for sys_name in systems:
            ctrl.run_single_per_node(n_list, ["bash", "-lc", "rm -rf /dev/shm/gmm* /tmp/gmm* /dev/shm/nccl-* 2>/dev/null || true"], label="clean_shm")
            port += 1
            t_lim = args.amem_timeout if sys_name == "Ant_AMem" else 600.0
            print(f"\n>>> Running [{disp_id} | {sys_name} | {ws} GPUs] (timeout={t_lim:.0f}s) ...", flush=True)
            res = ctrl.run_distributed_ranks(
                node_ranks=n_list,
                gpus_per_node_list=g_list,
                argv=["python3", py_bench, "--group-id", gid, "--display-id", disp_id, "--system", sys_name, "--ep-mb", str(args.ep_mb)],
                master_port=port,
                env=make_env(sys_name, port),
                timeout_sec=t_lim,
                label=f"{disp_id}_{sys_name}",
            )
            log_txt = "\n".join(
                f"=== NODE {nr} rc={r.get('rc')} timed_out={r.get('timed_out')} ===\n{r.get('stdout','')}\n{r.get('stderr','')}"
                for nr, r in sorted(res.items())
            )
            (log_dir / f"{disp_id}_{sys_name}.log").write_text(log_txt)

            out0 = res.get(0, {}).get("stdout", "")
            matched = [ln.split("CSV_CMP,", 1)[1].strip() for ln in out0.splitlines() if "CSV_CMP," in ln]
            if matched:
                for m in matched:
                    print(f"  [RESULT] {m}", flush=True)
                    rows.append(m)
            elif any(r.get("timed_out") for r in res.values()):
                dl = f"{disp_id},{tr_desc},{ws},{sys_name},-1,-1,0.00,-1,-1,-1,-1,DEADLOCK_TIMEOUT"
                print(f"  [RESULT] {dl}", flush=True)
                rows.append(dl)
            else:
                err_tail = (res.get(0, {}).get("stderr", "") or log_txt)[-300:].replace("\n", " | ")
                fl = f"{disp_id},{tr_desc},{ws},{sys_name},-1,-1,0.00,-1,-1,-1,-1,ERROR"
                print(f"  [RESULT] {fl} ({err_tail})", flush=True)
                rows.append(fl)

    csv_text = "\n".join([header] + rows) + "\n"
    csv_path = out_dir / f"amem_vs_vcomm_{args.num_nodes}n{tot_g}g.csv"
    csv_path.write_text(csv_text)
    (out_dir / "amem_vs_vcomm_4groups.csv").write_text(csv_text)
    print(f"\n=== [COMPLETE] Saved Comparison CSV -> {csv_path} ===", flush=True)
    print("\n" + header)
    for r in rows:
        print(r)

    ctrl.shutdown_all()


if __name__ == "__main__":
    main()
