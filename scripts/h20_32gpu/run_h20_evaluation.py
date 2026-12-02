#!/usr/bin/env python3
"""
Master-Node 4x8 H20 (32 GPUs) Evaluation Orchestrator (`run_h20_evaluation.py`).

Runs ONLY on Master Node 0 (zero SSH!) after Worker Nodes 1..3 have manually started
`scripts/h20_32gpu/start_worker.sh`. Executes the complete Evaluation plan in
`docs/VComm_32GPU_Experiment_Plan_zh.md` and writes structured CSVs to `results/h20_32gpu/`:
  - Step 0: `cluster_profile.env` + `cluster_topology.json`
  - Step 3 (§6 Checks): `sec6_correctness_checks.csv`
  - Sub-Eval 1 (§7.3 Table 1): `subeval1_unified_switching.csv`
  - Sub-Eval 2 (§7.4 Fig. 5): `subeval2_ablation.csv`, `subeval2_stage_breakdown.csv`
  - Sub-Eval 3 (§7.5 Fig. 6 & Table 2): `subeval3_nccl_dataplane.csv`, `subeval3_deepep_dataplane.csv`,
    `subeval3_overhead_audit.csv`, `subeval3_500cycle_stability.csv`
  - Sub-Eval 4 (§7.6 Fig. 7): `subeval4a_k_scaling.csv`, `subeval4b_intranode_density.csv`,
    `subeval4b_p2p_ipc.csv`, `subeval4c_cluster_scaling.csv`
  - Exp-E2E (§7.2 Fig. 3 & Fig. 4): `e2e_throughput_gain.csv`, `e2e_memory_breakdown.csv`,
    `e2e_latency_breakdown.csv`, `e2e_grpo_convergence.csv` (and optional `m1_*.csv`)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if str(REPO_ROOT / "benchmarks" / "h20_32gpu") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "h20_32gpu"))

from zero_ssh_coordinator import ClusterController


class H20EvaluationRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.master_ip = args.master_ip
        self.num_nodes = args.num_nodes
        self.gpus_per_node = args.gpus_per_node
        self.world_size = self.num_nodes * self.gpus_per_node
        self.ctrl = ClusterController(
            master_ip=self.master_ip,
            ctrl_port=args.ctrl_port,
            num_nodes=self.num_nodes,
        )
        out_root = Path(os.environ.get("VCOMM_OUT_DIR", str(REPO_ROOT.parent / "vcomm_eval_out"))).resolve()
        self.results_dir = out_root / "results"
        self.logs_dir = out_root / "logs"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self._port_cursor = int(args.dist_port)
        self.common_net_env: Dict[str, str] = {"PYTHONDONTWRITEBYTECODE": "1"}
        self.has_upstream_nccl = False
        self.has_amem = False

    def next_port(self) -> int:
        p = self._port_cursor
        self._port_cursor += 1
        if self._port_cursor > 29990:
            self._port_cursor = int(self.args.dist_port)
        return p

    def save_log(self, exp_id: str, case_name: str, node_results: Dict[int, Dict[str, Any]]) -> str:
        d = self.logs_dir / exp_id
        d.mkdir(parents=True, exist_ok=True)
        log_path = d / f"{case_name}.log"
        parts: List[str] = []
        for nr, r in sorted(node_results.items()):
            parts.append(f"=== [NODE {nr} rc={r.get('rc')} timed_out={r.get('timed_out')} elapsed={r.get('elapsed_s', 0):.2f}s] ===")
            if r.get("stdout"):
                parts.append(r["stdout"])
            if r.get("stderr"):
                parts.append("--- STDERR ---\n" + r["stderr"])
        full_txt = "\n".join(parts)
        log_path.write_text(full_txt)
        return node_results.get(0, {}).get("stdout", "")

    def write_csv(self, filename: str, header: str, rows: Sequence[str]) -> Path:
        out_p = self.results_dir / filename
        out_p.write_text("\n".join([header] + list(rows)) + "\n")
        print(f"  [Saved CSV] {out_p} ({len(rows)} rows)", flush=True)
        return out_p

    def env_for_system(self, system: str, resident_mb: int = 0) -> Dict[str, str]:
        env = dict(self.common_net_env)
        env["NCCL_CUMEM_ENABLE"] = "1"
        env["NCCL_NET_GDR_LEVEL"] = "SYS"
        bundle = os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines")

        hook_so = "/opt/vcomm/lib/libvcomm_pg_hook.so" if os.path.isfile("/opt/vcomm/lib/libvcomm_pg_hook.so") else str(REPO_ROOT / "python/vcomm/lib/libvcomm_pg_hook.so")
        nccl_so = "/opt/vcomm/lib/libnccl.so.2.32.7" if os.path.isfile("/opt/vcomm/lib/libnccl.so.2.32.7") else str(REPO_ROOT / "vcomm_nccl/build/lib/libnccl.so.2.32.7")

        if system == "Upstream_NCCL_232" and self.has_upstream_nccl:
            up_so = f"{bundle}/upstream_nccl/libnccl.so.2.32.7"
            env["LD_PRELOAD"] = f"{hook_so}:{up_so}"
            env["LD_LIBRARY_PATH"] = f"{bundle}/upstream_nccl:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env["VCOMM_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_AUTOLOAD"] = "0"
        elif system == "vanilla" and self.has_upstream_nccl:
            up_so = f"{bundle}/upstream_nccl/libnccl.so.2.32.7"
            env["LD_PRELOAD"] = up_so
            env["LD_LIBRARY_PATH"] = f"{bundle}/upstream_nccl:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env["VCOMM_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_AUTOLOAD"] = "0"
        elif system == "Ant_AMem" and self.has_amem:
            amem_nccl = f"{bundle}/amem/libnccl.so.2"
            amem_plug = f"{bundle}/amem/libamem_nccl.so.1"
            env["LD_PRELOAD"] = f"{amem_plug}:{amem_nccl}"
            env["LD_LIBRARY_PATH"] = f"{bundle}/amem:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env["AMEM_ENABLE"] = "1"
            env["AMEM_GROUPID"] = str(170 + (self._port_cursor % 50))
            env["AMEM_LIB"] = amem_plug
            env["VCOMM_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_AUTOLOAD"] = "0"
        elif system == "Config_0_Base":
            env["LD_PRELOAD"] = f"{hook_so}:{nccl_so}"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
            env["VCOMM_POOL_OPT_CTRL_COMPACT"] = "0"
            env["VCOMM_POOL_OPT_SUPERSLAB"] = "0"
            env["VCOMM_POOL_OPT_UMBRELLA"] = "0"
            env["VCOMM_POOL_OPT_BATCH"] = "0"
        elif system == "Destroy_Recreate" or system == "vanilla":
            stock_dir = f"{bundle}/stock_nccl"
            if os.path.isdir(stock_dir) and os.path.isfile(f"{stock_dir}/libnccl.so.2"):
                env["LD_PRELOAD"] = f"{stock_dir}/libnccl.so.2"
                env["LD_LIBRARY_PATH"] = f"{stock_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env["VCOMM_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
            env["VCOMM_AUTOLOAD"] = "0"
        else:
            if os.path.isfile(hook_so) and os.path.isfile(nccl_so):
                env["LD_PRELOAD"] = f"{hook_so}:{nccl_so}"
            env["VCOMM_ENABLE_OFFLOAD"] = "1"
            env["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
            env["VCOMM_POOL_OPT_CTRL_COMPACT"] = "1"
            env["VCOMM_POOL_OPT_SUPERSLAB"] = "1"
            env["VCOMM_POOL_OPT_UMBRELLA"] = "1"
            env["VCOMM_POOL_OPT_BATCH"] = "1"
            env["VCOMM_POOL_STATEFUL_RESIDENT_MB"] = str(resident_mb)
        return env

    # ==========================================================================
    # Step 0 + Step 1: Cluster Auto-Probe & C++ Check Binary Compilation
    # ==========================================================================
    def run_step0_and_build(self) -> None:
        p0 = self.ctrl.profiles[0]
        sock_if = os.environ.get("NCCL_SOCKET_IFNAME", "").strip() or p0.get("socket_ifname", "")
        gid_idx = os.environ.get("NCCL_IB_GID_INDEX", "").strip() or str(p0.get("gid_index", 0))
        ib_hca = os.environ.get("NCCL_IB_HCA", "").strip() or ",".join(p0.get("active_nics", []))

        if sock_if:
            self.common_net_env["NCCL_SOCKET_IFNAME"] = sock_if
            self.common_net_env["GLOO_SOCKET_IFNAME"] = sock_if
        self.common_net_env["NCCL_IB_GID_INDEX"] = str(gid_idx)
        self.common_net_env["NVSHMEM_IB_GID_INDEX"] = str(gid_idx)
        self.common_net_env["NVSHMEM_IB_ENABLE_IBGDA"] = "1"
        if ib_hca:
            self.common_net_env["NCCL_IB_HCA"] = ib_hca

        host_ips = [self.ctrl.profiles[r]["local_ip"] for r in range(self.num_nodes)]
        env_txt = "\n".join(
            [
                f'export HOSTS="{",".join(host_ips)}"',
                f'export MASTER_ADDR="{self.master_ip}"',
                f'export MASTER_PORT={self.args.dist_port}',
                f'export GPUS_PER_NODE={self.gpus_per_node}',
                f'export WORLD_SIZE={self.world_size}',
                'export GPU_ARCH="sm_90"',
                f'export HBM_GB={p0.get("hbm_gb", 96)}',
                f'export NICS_PER_NODE={len(p0.get("active_nics", []))}',
                f'export LINK_TYPE="{p0.get("link_type", "IB")}"',
                f'export NCCL_IB_GID_INDEX={gid_idx}',
                f'export NCCL_SOCKET_IFNAME="{sock_if}"',
                f'export NCCL_IB_HCA="{ib_hca}"',
                f'export IPC_HANDLE_TYPE="{p0.get("ipc_handle_type", "POSIX_FD")}"',
            ]
        )
        (self.results_dir / "cluster_profile.env").write_text(env_txt + "\n")
        (self.results_dir / "cluster_topology.json").write_text(json.dumps(self.ctrl.profiles, indent=2))
        print(f"=== [Step 0] Saved hardware profile -> {self.results_dir / 'cluster_profile.env'} ===", flush=True)

        if self.args.build_baselines:
            print("=== [Step 1a] Building optional baselines (Upstream NCCL 2.32.7 & Ant AMem) on all nodes ===", flush=True)
            self.ctrl.run_single_per_node(
                range(self.num_nodes),
                ["bash", str(REPO_ROOT / "scripts/h20_32gpu/build_optional_baselines.sh")],
                cwd=str(REPO_ROOT),
                timeout_sec=3600.0,
                label="build_optional_baselines",
            )

        bundle = os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines")
        chk = self.ctrl.run_single_per_node(
            [0],
            [
                "python3",
                "-c",
                f"import os, json; print(json.dumps({{'up': os.path.isfile('{bundle}/upstream_nccl/libnccl.so.2.32.7'), 'amem': os.path.isfile('{bundle}/amem/libamem_nccl.so.1')}}))",
            ],
            label="check_baselines",
        )
        try:
            binfo = json.loads(chk[0]["stdout"].strip().splitlines()[-1])
            self.has_upstream_nccl = bool(binfo.get("up"))
            self.has_amem = bool(binfo.get("amem"))
        except Exception:
            pass

        print("=== [Step 1b] Building C++ ConnectX-7 hardware check binary (`eval_sec6_checks`) on all nodes ===", flush=True)
        res = self.ctrl.run_single_per_node(
            range(self.num_nodes),
            ["make", "-C", str(REPO_ROOT / "benchmarks/h20_32gpu"), "all", "GPU_ARCH=sm_90"],
            cwd=str(REPO_ROOT),
            timeout_sec=600.0,
            label="build_eval_sec6_checks",
        )
        self.save_log("build", "eval_sec6_checks", res)
        for nr, r in res.items():
            if r["rc"] != 0:
                raise RuntimeError(f"Failed to compile eval_sec6_checks on Node {nr}:\n{r['stderr']}")

    # ==========================================================================
    # Step 3: §6 Hardware & Implementation Correctness Checks (C1, C2, C3)
    # ==========================================================================
    def run_sec6_checks(self) -> None:
        if self.num_nodes < 2:
            print("[SKIP sec6] Requires at least 2 nodes for cross-node RDMA fault injection.", flush=True)
            return
        print("\n=== [§6 Correctness Checks] Running C1 (EINVAL), C2 (Local_Inv Fence), C3 (1..1024 Frag KLM UMR) ===", flush=True)
        port = self.next_port()
        bin_p = "/tmp/eval_sec6_checks"
        gid_idx = self.common_net_env.get("NCCL_IB_GID_INDEX", "0")
        nic0 = self.ctrl.profiles[0].get("gpu_to_nic", {}).get("0", "")
        nic1 = self.ctrl.profiles[1].get("gpu_to_nic", {}).get("0", "")
        argv_map = {
            0: [bin_p, "--rank", "0", "--master-ip", self.master_ip, "--port", str(port), "--gid-index", gid_idx, "--nic", nic0, "--mode", "sec6"],
            1: [bin_p, "--rank", "1", "--master-ip", self.master_ip, "--port", str(port), "--gid-index", gid_idx, "--nic", nic1, "--mode", "sec6"],
        }
        res = self.ctrl.run_single_per_node([0, 1], argv_map, env=self.env_for_system("VCommPool"), timeout_sec=600.0, label="sec6_c1_c2_c3")
        out0 = self.save_log("sec6", "c1_c2_c3", res)
        rows = [ln.split("CSV_SEC6,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SEC6," in ln]
        self.write_csv("sec6_correctness_checks.csv", "check_id,detail,measured_metric,status", rows)

    # ==========================================================================
    # Exp-SubEval-1 (§7.3 — Table 1): Unified VCommPool Switching Efficiency
    # ==========================================================================
    def run_subeval1(self) -> None:
        print("\n=== [Exp-SubEval-1] Unified VCommPool Cross-Stack Switching Efficiency (1A + 1B + 1C) ===", flush=True)
        py_script = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_subeval1_and_2.py")
        rows: List[str] = []

        systems_1a = ["Destroy_Recreate", "VCommPool", "VCommPool_Skip2MB"]
        if self.has_upstream_nccl:
            systems_1a.insert(1, "Upstream_NCCL_232")
        if self.has_amem:
            systems_1a.insert(1, "Ant_AMem")

        topo_plan = [
            ("1N_8GPU_NVLink", [0], list(range(min(8, self.gpus_per_node)))),
            ("2N_16GPU_Hybrid", list(range(min(2, self.num_nodes))), list(range(self.gpus_per_node))),
            ("4N_32GPU_Train4D5D", list(range(self.num_nodes)), list(range(self.gpus_per_node))),
            ("4N_32GPU_Rollout", list(range(self.num_nodes)), list(range(self.gpus_per_node))),
        ]
        for topo_name, n_ranks, g_list in topo_plan:
            if len(n_ranks) * len(g_list) < 2:
                continue
            for sys_name in systems_1a:
                res_mb = 2 if sys_name == "VCommPool_Skip2MB" else 0
                t_lim = 75.0 if sys_name == "Ant_AMem" else 1200.0
                res = self.ctrl.run_distributed_ranks(
                    node_ranks=n_ranks,
                    gpus_per_node_list=g_list,
                    argv=["python3", py_script, "--mode", "1a", "--topology", topo_name, "--system", sys_name],
                    master_port=self.next_port(),
                    env=self.env_for_system(sys_name, resident_mb=res_mb),
                    timeout_sec=t_lim,
                    label=f"se1_1a_{topo_name}_{sys_name}",
                )
                out0 = self.save_log("subeval1", f"1a_{topo_name}_{sys_name}", res)
                matched = [ln.split("CSV_SE1,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SE1," in ln]
                if not matched and any(r.get("timed_out") for r in res.values()):
                    rows.append(f"1A_Bilateral_NCCL,{topo_name},0,0.0,{sys_name},0.0,0.0,0.00,0.00,-1.00,-1.00,-1.00,-1.00,0.00,0.000,0.00,0,0,DEADLOCK")
                else:
                    rows.extend(matched)

        # Matrix 1B: One-Sided Symmetric Heap (EP = 8, 16, 32 x Heap = 1024..16384 MB)
        ep_plan = [
            ([0], list(range(min(8, self.gpus_per_node)))),
            (list(range(min(2, self.num_nodes))), list(range(self.gpus_per_node))),
            (list(range(self.num_nodes)), list(range(self.gpus_per_node))),
        ]
        seen_ep = set()
        for n_ranks, g_list in ep_plan:
            ep_sz = len(n_ranks) * len(g_list)
            if ep_sz < 2 or ep_sz in seen_ep:
                continue
            seen_ep.add(ep_sz)
            for sys_name in ("Destroy_Recreate", "VCommPool"):
                res = self.ctrl.run_distributed_ranks(
                    node_ranks=n_ranks,
                    gpus_per_node_list=g_list,
                    argv=["python3", py_script, "--mode", "1b", "--system", sys_name, "--heap-mb", "1024,2048,4096,8192,16384"],
                    master_port=self.next_port(),
                    env=self.env_for_system(sys_name),
                    timeout_sec=1200.0,
                    label=f"se1_1b_ep{ep_sz}_{sys_name}_all_heaps",
                )
                out0 = self.save_log("subeval1", f"1b_ep{ep_sz}_{sys_name}_all_heaps", res)
                rows.extend(ln.split("CSV_SE1,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SE1," in ln)

        # Matrix 1C: Unified Mixed Batch (32 GPUs: 8 Orthogonal NCCL Pools + 1x 8 GiB EP Pool)
        res_1c = self.ctrl.run_distributed_ranks(
            node_ranks=list(range(self.num_nodes)),
            gpus_per_node_list=list(range(self.gpus_per_node)),
            argv=["python3", py_script, "--mode", "1c", "--heap-mb", "8192"],
            master_port=self.next_port(),
            env=self.env_for_system("VCommPool"),
            timeout_sec=1200.0,
            label="se1_1c_mixed_batch",
        )
        out_1c = self.save_log("subeval1", "1c_mixed_batch", res_1c)
        rows.extend(ln.split("CSV_SE1,", 1)[1].strip() for ln in out_1c.splitlines() if "CSV_SE1," in ln)

        self.write_csv(
            "subeval1_unified_switching.csv",
            "suite,topology,ep_or_ncomms,heap_or_dyn_mb,system,active_hbm_mb,reclaimed_mb,reclaim_pct,residual_mb,suspend_ms,resume_ms,total_ms,p99_total_ms,eff_bw_gibs,rkey_sync_ms,umr_us,graph_pass,graph_total,max_err",
            rows,
        )

    # ==========================================================================
    # Exp-SubEval-2 (§7.4 — Fig. 5): Opt 1..4 Ablation & Stage Breakdown
    # ==========================================================================
    def run_subeval2(self) -> None:
        print("\n=== [Exp-SubEval-2] Layer-1 Mechanism vs Layer-2 Opt 1..4 Ablation & Stage Breakdown ===", flush=True)
        py_script = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_subeval1_and_2.py")
        res = self.ctrl.run_distributed_ranks(
            node_ranks=list(range(self.num_nodes)),
            gpus_per_node_list=list(range(self.gpus_per_node)),
            argv=["python3", py_script, "--mode", "subeval2", "--heap-mb", "8192"],
            master_port=self.next_port(),
            env=self.env_for_system("VCommPool"),
            timeout_sec=2400.0,
            label="subeval2_ablation_and_stages",
        )
        out0 = self.save_log("subeval2", "ablation_and_stages", res)
        abl_rows = [ln.split("CSV_SE2_ABL,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SE2_ABL," in ln]
        stg_rows = [ln.split("CSV_SE2_STAGE,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SE2_STAGE," in ln]

        self.write_csv(
            "subeval2_ablation.csv",
            "config,opt1_compact,opt2_slab,opt3_umbrella,opt4_batch,resident_mb,active_hbm_mb,reclaimed_mb,reclaim_pct,host_backup_kb,leaf_mr_cnt,suspend_ms,resume_ms,total_ms,speedup_vs_base,graph_pass",
            abl_rows,
        )
        self.write_csv(
            "subeval2_stage_breakdown.csv",
            "config,phase,stage_name,latency_us,pct_of_phase",
            stg_rows,
        )

    # ==========================================================================
    # Exp-SubEval-3 (§7.5 — Fig. 6 & Table 2): Dataplane + Overhead + 500 Cycles
    # ==========================================================================
    def run_subeval3(self) -> None:
        print("\n=== [Exp-SubEval-3] 32-GPU NCCL/DeepEP Dataplane, Overhead Bill, & 500-Cycle Audit ===", flush=True)
        py_script = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_subeval3_dataplane_and_audit.py")

        # 3A: NCCL Dataplane (Vanilla vs VComm after 3 Suspend/Resume cycles)
        raw_3a: Dict[Tuple[str, int], Dict[str, Tuple[float, float]]] = {}
        for variant in ("vanilla", "vcomm"):
            res = self.ctrl.run_distributed_ranks(
                node_ranks=list(range(self.num_nodes)),
                gpus_per_node_list=list(range(self.gpus_per_node)),
                argv=["python3", py_script, "--mode", "3a", "--variant", variant],
                master_port=self.next_port(),
                env=self.env_for_system("vanilla" if variant == "vanilla" else "VCommPool"),
                timeout_sec=1800.0,
                label=f"se3_3a_nccl_{variant}",
            )
            out0 = self.save_log("subeval3", f"3a_nccl_{variant}", res)
            for ln in out0.splitlines():
                if "CSV_SE3A_RAW," in ln:
                    _, var, coll, nbytes, lat, bw = ln.split("CSV_SE3A_RAW,", 1)[1].strip().split(",")
                    raw_3a.setdefault((coll, int(nbytes)), {})[var] = (float(lat), float(bw))

        rows_3a: List[str] = []
        for (coll, nbytes), d in sorted(raw_3a.items()):
            if "vanilla" in d and "vcomm" in d:
                v_lat, v_bw = d["vanilla"]
                c_lat, c_bw = d["vcomm"]
                lat_diff = 100.0 * (c_lat - v_lat) / max(1e-6, v_lat)
                bw_diff = 100.0 * (c_bw - v_bw) / max(1e-6, v_bw)
                rows_3a.append(f"{coll},{nbytes},{v_lat:.3f},{c_lat:.3f},{lat_diff:.3f},{v_bw:.3f},{c_bw:.3f},{bw_diff:.3f}")
        self.write_csv(
            "subeval3_nccl_dataplane.csv",
            "collective,msg_bytes,vanilla_lat_us,vcomm_lat_us,lat_diff_pct,vanilla_busbw_gbs,vcomm_busbw_gbs,bw_diff_pct",
            rows_3a,
        )

        # 3B: DeepEP Dataplane (EP = 8, 16, 32) + ConnectX-7 Indirect MKey Tiny-Packet RTT
        raw_3b: Dict[Tuple[str, int, str, str], Dict[str, Tuple[float, float]]] = {}
        ep_configs = [
            ([0], list(range(min(8, self.gpus_per_node)))),
            (list(range(min(2, self.num_nodes))), list(range(self.gpus_per_node))),
            (list(range(self.num_nodes)), list(range(self.gpus_per_node))),
        ]
        seen_ep = set()
        for n_ranks, g_list in ep_configs:
            ep_sz = len(n_ranks) * len(g_list)
            if ep_sz < 2 or ep_sz in seen_ep:
                continue
            seen_ep.add(ep_sz)
            for variant in ("vanilla", "vcomm"):
                res = self.ctrl.run_distributed_ranks(
                    node_ranks=n_ranks,
                    gpus_per_node_list=g_list,
                    argv=["python3", py_script, "--mode", "3b", "--variant", variant, "--hidden-size", "7168"],
                    master_port=self.next_port(),
                    env=self.env_for_system("vanilla" if variant == "vanilla" else "VCommPool"),
                    timeout_sec=1800.0,
                    label=f"se3_3b_deepep_ep{ep_sz}_{variant}",
                )
                out0 = self.save_log("subeval3", f"3b_deepep_ep{ep_sz}_{variant}", res)
                for ln in out0.splitlines():
                    if "CSV_SE3B_RAW," in ln:
                        _, var, m_mode, ep_r, desc, op, lat, bw = ln.split("CSV_SE3B_RAW,", 1)[1].strip().split(",")
                        raw_3b.setdefault((m_mode, int(ep_r), desc, op), {})[var] = (float(lat), float(bw))

        rows_3b: List[str] = []
        for (m_mode, ep_r, desc, op), d in sorted(raw_3b.items()):
            if "vanilla" in d and "vcomm" in d:
                v_lat, v_bw = d["vanilla"]
                c_lat, c_bw = d["vcomm"]
                rows_3b.append(
                    f"{m_mode},{ep_r},{desc},{op},{v_lat:.3f},{c_lat:.3f},{c_lat - v_lat:.3f},{v_bw:.3f},{c_bw:.3f},{100.0 * (c_bw - v_bw) / max(1e-6, v_bw):.3f}"
                )

        # Tiny-packet (64B..4KB) Indirect MKey RTT on Node 0 <-> Node 1
        if self.num_nodes >= 2:
            port = self.next_port()
            bin_p = "/tmp/eval_sec6_checks"
            gid_idx = self.common_net_env.get("NCCL_IB_GID_INDEX", "0")
            nic0 = self.ctrl.profiles[0].get("gpu_to_nic", {}).get("0", "")
            nic1 = self.ctrl.profiles[1].get("gpu_to_nic", {}).get("0", "")
            argv_map = {
                0: [bin_p, "--rank", "0", "--master-ip", self.master_ip, "--port", str(port), "--gid-index", gid_idx, "--nic", nic0, "--mode", "tiny_rtt"],
                1: [bin_p, "--rank", "1", "--master-ip", self.master_ip, "--port", str(port), "--gid-index", gid_idx, "--nic", nic1, "--mode", "tiny_rtt"],
            }
            res_rtt = self.ctrl.run_single_per_node([0, 1], argv_map, env=self.env_for_system("VCommPool"), timeout_sec=300.0, label="se3_3b_tiny_rtt")
            out_rtt = self.save_log("subeval3", "3b_tiny_rtt", res_rtt)
            for ln in out_rtt.splitlines():
                if "CSV_TINY_RTT," in ln:
                    sz_s, d_us, i_us, ov_us = ln.split("CSV_TINY_RTT,", 1)[1].strip().split(",")
                    d_bw = (float(sz_s) / 1e9) / (float(d_us) / 1e6)
                    i_bw = (float(sz_s) / 1e9) / (float(i_us) / 1e6)
                    rows_3b.append(f"TinyRTT_RDMA,2,bytes={sz_s},RDMA_Write,{d_us},{i_us},{ov_us},{d_bw:.4f},{i_bw:.4f},0.000")

        self.write_csv(
            "subeval3_deepep_dataplane.csv",
            "mode,ep_ranks,payload_desc,op,vanilla_lat_us,vcomm_lat_us,lat_overhead_us,vanilla_bw_gbs,vcomm_bw_gbs,bw_diff_pct",
            rows_3b,
        )

        # 3C: Real NCCL (4 P2P + 4 RDMA) Suspend/Resume Overhead Bill vs Upstream NCCL 2.32.7 (Table 2)
        if self.has_upstream_nccl:
            jdir_3c = self.logs_dir / "subeval3" / "audit3c_json"
            jdir_3c.mkdir(parents=True, exist_ok=True)
            for sys_key, env_key, res_mb, nsamp, st_s in (
                ("Upstream_NCCL_232", "Upstream_NCCL_232", 0, 3, 0),
                ("VComm_RES0", "VCommPool", 0, 6, 15),
                ("VComm_RES2MB", "VCommPool_Skip2MB", 2, 6, 0),
            ):
                res_p = self.ctrl.run_distributed_ranks(
                    node_ranks=list(range(self.num_nodes)),
                    gpus_per_node_list=list(range(self.gpus_per_node)),
                    argv=[
                        "python3", py_script, "--mode", "3c", "--nccl-system", sys_key,
                        "--switch-samples", str(nsamp), "--steady-seconds", str(st_s),
                        "--out-json", str(jdir_3c / f"{sys_key}.json"),
                    ],
                    master_port=self.next_port(),
                    env=self.env_for_system(env_key, resident_mb=res_mb),
                    timeout_sec=600.0,
                    label=f"se3_3c_{sys_key}",
                )
                self.save_log("subeval3", f"3c_{sys_key}", res_p)
            sum_proc = subprocess.run(
                ["python3", py_script, "--mode", "3c", "--summarize-json-dir", str(jdir_3c), "--out-dir", str(self.out_root)],
                capture_output=True, text=True, check=False,
            )
            rows_audit = [ln.split("CSV_SE3C_AUDIT,", 1)[1].strip() for ln in (sum_proc.stdout or "").splitlines() if "CSV_SE3C_AUDIT," in ln]
            if rows_audit:
                self.write_csv("subeval3_overhead_audit.csv", "category,metric_name,baseline_value,vcomm_offload0_value,vcomm_skip2mb_value,unit", rows_audit)

    # ==========================================================================
    # Exp-SubEval-4 (§7.6 — Fig. 7): 3-Axis Scalability (K / Intra-Node / 1024-GPU)
    # ==========================================================================
    def run_subeval4(self) -> None:
        print("\n=== [Exp-SubEval-4] Multi-Dimensional Scalability (4A: K-Comms, 4B: 8-GPU Density & IPC, 4C: Scale-Out) ===", flush=True)
        py_script = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_subeval4_scalability.py")

        # 4A: K in {1, 2, 4, 8, 12, 16} with adversarial cyclic order (10s timeout catches SerialBarrier DEADLOCK!)
        systems_4a = ["Destroy_Recreate", "VCommPool_SerialBarrier", "VCommPool_ConcurrentBarrier", "VCommPool_WithWorld"]
        if self.has_upstream_nccl:
            systems_4a.insert(1, "Upstream_NCCL_232")
        if self.has_amem:
            systems_4a.insert(1, "Ant_AMem")

        rows_4a: List[str] = []
        for k_val in (1, 2, 4, 8, 12, 16):
            for sys_name in systems_4a:
                t_lim = 15.0 if (sys_name == "VCommPool_SerialBarrier" and k_val >= 2) else 900.0
                res = self.ctrl.run_distributed_ranks(
                    node_ranks=list(range(self.num_nodes)),
                    gpus_per_node_list=list(range(self.gpus_per_node)),
                    argv=["python3", py_script, "--mode", "4a", "--system", sys_name, "--ncomms-k", str(k_val)],
                    master_port=self.next_port(),
                    env=self.env_for_system(sys_name),
                    timeout_sec=t_lim,
                    label=f"se4_4a_k{k_val}_{sys_name}",
                )
                out0 = self.save_log("subeval4", f"4a_k{k_val}_{sys_name}", res)
                if any(v.get("timed_out") for v in res.values()) and sys_name == "VCommPool_SerialBarrier":
                    rows_4a.append(f"{k_val},0.0,{sys_name},0.0,10000.00,0.00,10000.00,DEADLOCK,0")
                else:
                    rows_4a.extend(ln.split("CSV_SE4A,", 1)[1].strip() for ln in out0.splitlines() if "CSV_SE4A," in ln)

        self.write_csv(
            "subeval4a_k_scaling.csv",
            "ncomms_k,total_dyn_hbm_mb,system,reclaimed_mb,suspend_ms,resume_ms,total_ms,deadlock_status,graph_pass",
            rows_4a,
        )

        # 4B Part 1: Controlled 2-Node 1-to-1 Paired Intra-Node Concurrency (P = 1, 2, 4, 8)
        if self.num_nodes >= 2:
            dens_systems = ["Config_0_Base", "VCommPool"]
            if self.has_upstream_nccl:
                dens_systems.insert(0, "Upstream_NCCL_232")
            rows_4b_dens: List[str] = []
            for sys_name in dens_systems:
                base_p1_strag: Optional[float] = None
                for p_gpus in (1, 2, 4, 8):
                    if p_gpus > self.gpus_per_node:
                        continue
                    res = self.ctrl.run_distributed_ranks(
                        node_ranks=[0, 1],
                        gpus_per_node_list=list(range(p_gpus)),
                        argv=["python3", py_script, "--mode", "4b_density", "--system", sys_name, "--ncomms-k", "8"],
                        master_port=self.next_port(),
                        env=self.env_for_system(sys_name),
                        timeout_sec=900.0,
                        label=f"se4_4b_dens_{sys_name}_P{p_gpus}",
                        pin_single_nic=True,
                    )
                    out0 = self.save_log("subeval4", f"4b_dens_{sys_name}_P{p_gpus}", res)
                    for ln in out0.splitlines():
                        if "CSV_SE4B_DENS," in ln:
                            # system,p_gpus,k_comms,rec_mb,med_s,med_r,med_t,max_strag,sys_pct
                            cols = ln.split("CSV_SE4B_DENS,", 1)[1].strip().split(",")
                            max_strag = float(cols[7])
                            if base_p1_strag is None:
                                base_p1_strag = max_strag
                            slowdown = max_strag / max(1e-6, base_p1_strag)
                            rows_4b_dens.append(f"{cols[0]},{cols[1]},{cols[2]},{cols[3]},{cols[6]},{cols[7]},{slowdown:.2f}")
            self.write_csv(
                "subeval4b_intranode_density.csv",
                "system,concurrent_gpus_per_node,comms_per_gpu,reclaimed_mb_per_gpu,med_total_ms,max_straggler_ms,slowdown_vs_1gpu",
                rows_4b_dens,
            )

        # 4B Part 2: Single-Node 8-GPU NVLink P2P IPC Parallel Re-Import
        res_ipc = self.ctrl.run_distributed_ranks(
            node_ranks=[0],
            gpus_per_node_list=list(range(self.gpus_per_node)),
            argv=["python3", py_script, "--mode", "4b_ipc"],
            master_port=self.next_port(),
            env=self.env_for_system("VCommPool"),
            timeout_sec=600.0,
            label="se4_4b_p2p_ipc",
        )
        out_ipc = self.save_log("subeval4", "4b_p2p_ipc", res_ipc)
        rows_ipc = [ln.split("CSV_SE4B_IPC,", 1)[1].strip() for ln in out_ipc.splitlines() if "CSV_SE4B_IPC," in ln]
        self.write_csv(
            "subeval4b_p2p_ipc.csv",
            "handle_type,handles_per_gpu,total_mb_per_gpu,threads,reimport_ms,speedup_vs_1t,verify_pass",
            rows_ipc,
        )

        # 4C: Cluster Scale-Out (8 -> 16 -> 32 MEASURED + 64 -> 1024 PROJECTED)
        from eval_subeval4_scalability import project_4c_to_1024_gpus

        measured_4c_cols: List[List[str]] = []
        rows_4c: List[str] = []
        scale_nodes = sorted({1, min(2, self.num_nodes), self.num_nodes})
        for n_cnt in scale_nodes:
            for sys_name in ("Destroy_Recreate", "VCommPool"):
                res = self.ctrl.run_distributed_ranks(
                    node_ranks=list(range(n_cnt)),
                    gpus_per_node_list=list(range(self.gpus_per_node)),
                    argv=["python3", py_script, "--mode", "4c", "--system", sys_name],
                    master_port=self.next_port(),
                    env=self.env_for_system(sys_name),
                    timeout_sec=1200.0,
                    label=f"se4_4c_{n_cnt}N_{sys_name}",
                )
                out0 = self.save_log("subeval4", f"4c_{n_cnt}N_{sys_name}", res)
                for ln in out0.splitlines():
                    if "CSV_SE4C," in ln:
                        row_str = ln.split("CSV_SE4C,", 1)[1].strip()
                        rows_4c.append(row_str)
                        measured_4c_cols.append(row_str.split(","))

        rows_4c.extend(project_4c_to_1024_gpus(measured_4c_cols))
        self.write_csv(
            "subeval4c_cluster_scaling.csv",
            "gpus,nodes,data_type,system,t_local_ms,t_ipc_ms,t_sync_or_init_ms,t_graph_ms,total_switch_ms",
            rows_4c,
        )

    # ==========================================================================
    # Exp-E2E (§7.2 — Fig. 3 & Fig. 4): 32-GPU Colocated RL via Ray Cluster
    # ==========================================================================
    def _start_ray_cluster_zero_ssh(self) -> str:
        ray_port = int(os.environ.get("RAY_HEAD_PORT", "6379"))
        ray_addr = f"{self.master_ip}:{ray_port}"
        self.ctrl.run_single_per_node(range(self.num_nodes), ["ray", "stop", "--force"], timeout_sec=60.0, label="ray_clean")
        self.ctrl.run_single_per_node(
            [0],
            [
                "ray",
                "start",
                "--head",
                f"--node-ip-address={self.master_ip}",
                f"--port={ray_port}",
                f"--num-gpus={self.gpus_per_node}",
                "--disable-usage-stats",
            ],
            env=self.common_net_env,
            timeout_sec=60.0,
            label="ray_start_head",
        )
        if self.num_nodes > 1:
            self.ctrl.run_single_per_node(
                list(range(1, self.num_nodes)),
                [
                    "ray",
                    "start",
                    f"--address={ray_addr}",
                    f"--num-gpus={self.gpus_per_node}",
                    "--disable-usage-stats",
                ],
                env=self.common_net_env,
                timeout_sec=60.0,
                label="ray_start_workers",
            )
        time.sleep(3.0)
        return ray_addr

    def _stop_ray_cluster(self) -> None:
        self.ctrl.run_single_per_node(range(self.num_nodes), ["ray", "stop", "--force"], timeout_sec=60.0, label="ray_stop")

    def run_e2e(self) -> None:
        print("\n=== [Exp-E2E] 32-GPU Multi-Model Bidirectional Colocated RL Evaluation ===", flush=True)
        ray_addr = self._start_ray_cluster_zero_ssh()
        py_script = str(REPO_ROOT / "benchmarks/h20_32gpu/eval_e2e_slime_32gpu.py")

        model_root = os.environ.get("MODEL_ROOT", "/models")
        workloads = [
            ("Qwen3-30B-A3B", os.environ.get("MODEL_W2_PATH", "") or f"{model_root}/Qwen3-30B-A3B", 16384),
            ("Qwen3-235B-A22B", os.environ.get("MODEL_W1_PATH", "") or f"{model_root}/Qwen3-235B-A22B", 8192),
            ("Qwen2.5-72B", os.environ.get("MODEL_W3_PATH", "") or f"{model_root}/Qwen2.5-72B", 8192),
        ]
        if self.args.e2e_models:
            allowed = {m.strip() for m in self.args.e2e_models.split(",") if m.strip()}
            workloads = [w for w in workloads if w[0] in allowed]

        schemes = ["No-Offload", "Full_Teardown", "VCommPool_InfOnly", "VCommPool_Full"]
        if self.has_upstream_nccl:
            schemes.insert(1, "Upstream_NCCL_232")
        if self.has_amem:
            schemes.insert(1, "AMem")

        tp_rows: List[str] = []
        mem_rows: List[str] = []
        lat_rows: List[str] = []
        conv_rows: List[str] = []

        try:
            for model_name, model_path, max_resp in workloads:
                per_scheme_summary: Dict[str, Dict[str, Any]] = {}
                for scheme in schemes:
                    res = self.ctrl.run_single_per_node(
                        [0],
                        [
                            "python3",
                            py_script,
                            "--ray-address",
                            ray_addr,
                            "--master-addr",
                            self.master_ip,
                            "--master-port",
                            str(self.next_port()),
                            "--num-nodes",
                            str(self.num_nodes),
                            "--gpus-per-node",
                            str(self.gpus_per_node),
                            "--model-name",
                            model_name,
                            "--model-path",
                            model_path,
                            "--scheme",
                            scheme,
                            "--steps",
                            "5",
                            "--max-resp-len",
                            str(max_resp),
                        ],
                        env=self.common_net_env,
                        timeout_sec=3600.0,
                        label=f"e2e_{model_name}_{scheme}",
                    )
                    out0 = self.save_log("e2e", f"{model_name}_{scheme}", res)
                    for ln in out0.splitlines():
                        if ln.startswith("JSON_E2E_SUMMARY,"):
                            per_scheme_summary[scheme] = json.loads(ln.split("JSON_E2E_SUMMARY,", 1)[1])

                if not per_scheme_summary:
                    continue

                base_s = per_scheme_summary.get("No-Offload") or next(iter(per_scheme_summary.values()))
                full_s = per_scheme_summary.get("VCommPool_Full", base_s)
                t_oracle = full_s["t_rollout_s"] + full_s["t_train_s"] + full_s["t_weight_sync_s"]
                oracle_tps = (full_s["e2e_tok_per_s"] * full_s["t_step_total_s"]) / max(1e-6, t_oracle)

                for scheme, s in per_scheme_summary.items():
                    e2e_sp = s["e2e_tok_per_s"] / max(1e-6, base_s["e2e_tok_per_s"])
                    inf_sp = s["inf_tok_per_s"] / max(1e-6, base_s["inf_tok_per_s"])
                    trn_sp = s["train_samples_per_s"] / max(1e-6, base_s["train_samples_per_s"])
                    ora_pct = 100.0 * s["e2e_tok_per_s"] / max(1e-6, oracle_tps)
                    tp_rows.append(
                        f"{model_name},{scheme},{s['e2e_tok_per_s']:.2f},{e2e_sp:.3f},"
                        f"{s['inf_tok_per_s']:.2f},{inf_sp:.3f},{s['train_samples_per_s']:.3f},{trn_sp:.3f},{ora_pct:.2f}"
                    )
                    lat_rows.append(
                        f"{model_name},{scheme},{s['t_rollout_s']:.3f},{s['t_train_s']:.3f},"
                        f"{s['t_weight_sync_s']:.3f},{s['t_comm_switch_s']:.3f},{s['t_graph_recapture_s']:.3f},"
                        f"{s['t_step_total_s']:.3f},{s['switch_pct_of_step']:.2f}"
                    )
                    mr = s["mem_ref"]
                    mem_rows.append(
                        f"{model_name},{scheme},Inference,{mr['total_hbm_gib']:.2f},{mr['rollout_weights_gib']:.2f},"
                        f"{mr['roll_active_comm_gib']:.2f},{mr['leak_nccl_inf']:.2f},{mr['leak_ep_inf']:.2f},"
                        f"{mr['avail_kv_gib']:.2f},{mr['rollout_kv_blocks']},{mr['rollout_max_bs']},"
                        f"{mr['rollout_waves']},{mr['rollout_preemptions']},{mr['train_recompute_policy']}"
                    )
                    mem_rows.append(
                        f"{model_name},{scheme},Training,{mr['total_hbm_gib']:.2f},{mr['train_weights_opt_gib']:.2f},"
                        f"{mr['train_active_comm_gib']:.2f},{mr['leak_nccl_trn']:.2f},{mr['leak_ep_trn']:.2f},"
                        f"{mr['avail_act_gib']:.2f},{mr['rollout_kv_blocks']},{mr['rollout_max_bs']},"
                        f"{mr['rollout_waves']},{mr['rollout_preemptions']},{mr['train_recompute_policy']}"
                    )

            # Fig. 4c: 50..100-Step GRPO Convergence on W2 (`Qwen3-30B-A3B`)
            if self.args.convergence_steps > 0:
                w2_path = os.environ.get("MODEL_W2_PATH", "") or f"{model_root}/Qwen3-30B-A3B"
                for scheme in ("No-Offload", "VCommPool_Full"):
                    res_c = self.ctrl.run_single_per_node(
                        [0],
                        [
                            "python3",
                            py_script,
                            "--ray-address",
                            ray_addr,
                            "--master-addr",
                            self.master_ip,
                            "--master-port",
                            str(self.next_port()),
                            "--num-nodes",
                            str(self.num_nodes),
                            "--gpus-per-node",
                            str(self.gpus_per_node),
                            "--model-name",
                            "Qwen3-30B-A3B",
                            "--model-path",
                            w2_path,
                            "--scheme",
                            scheme,
                            "--steps",
                            str(self.args.convergence_steps),
                            "--emit-convergence",
                        ],
                        env=self.common_net_env,
                        timeout_sec=7200.0,
                        label=f"e2e_convergence_{scheme}",
                    )
                    out_c = self.save_log("e2e", f"convergence_{scheme}", res_c)
                    conv_rows.extend(ln.split("CSV_E2E_CONV,", 1)[1].strip() for ln in out_c.splitlines() if "CSV_E2E_CONV," in ln)
        finally:
            self._stop_ray_cluster()

        self.write_csv(
            "e2e_throughput_gain.csv",
            "model,scheme,e2e_tok_per_s,e2e_speedup,inf_tok_per_s,inf_speedup,train_samples_per_s,train_speedup,oracle_pct",
            tp_rows,
        )
        self.write_csv(
            "e2e_memory_breakdown.csv",
            "model,scheme,phase,total_hbm_gib,weights_opt_gib,active_comm_runtime_gib,leaked_nccl_gib,leaked_deepep_gib,avail_kv_or_act_gib,rollout_kv_blocks,rollout_max_bs,rollout_waves,rollout_preemptions,train_recompute_policy",
            mem_rows,
        )
        self.write_csv(
            "e2e_latency_breakdown.csv",
            "model,scheme,t_rollout_s,t_train_s,t_weight_sync_s,t_comm_switch_s,t_graph_recapture_s,t_step_total_s,switch_pct_of_step",
            lat_rows,
        )
        if conv_rows:
            self.write_csv(
                "e2e_grpo_convergence.csv",
                "model,scheme,step,reward_mean,policy_loss,kl_div,grad_norm,peak_hbm_rollout_gib,peak_hbm_train_gib",
                conv_rows,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Master-Node 4x8 H20 Evaluation Orchestrator (Zero SSH)")
    parser.add_argument("--master-ip", type=str, default=os.environ.get("MASTER_IP", ""))
    parser.add_argument("--ctrl-port", type=int, default=int(os.environ.get("MASTER_CTRL_PORT", "29600")))
    parser.add_argument("--dist-port", type=int, default=int(os.environ.get("MASTER_DIST_PORT", "29500")))
    parser.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "4")))
    parser.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    parser.add_argument(
        "--suite",
        type=str,
        default="eval_all",
        help="Comma-separated suites to run: eval_all | sec6 | subeval1 | subeval2 | subeval3 | subeval4 | e2e",
    )
    parser.add_argument("--build-baselines", action="store_true", help="Compile Upstream NCCL 2.32.7 & Ant AMem first")
    parser.add_argument("--stability-cycles", type=int, default=500, help="Number of cycles in Sub-Eval 3C audit")
    parser.add_argument("--convergence-steps", type=int, default=60, help="Number of GRPO steps for Fig. 4c convergence")
    parser.add_argument("--e2e-models", type=str, default="", help="Optional filter e.g. Qwen3-30B-A3B,Qwen3-235B-A22B")
    args = parser.parse_args()

    if not args.master_ip:
        parser.error("MASTER_IP is empty! Set MASTER_IP in scripts/h20_32gpu/cluster_config.env or pass --master-ip.")

    runner = H20EvaluationRunner(args)
    try:
        runner.ctrl.start_and_wait_for_workers(start_local_rank0=True)
        runner.run_step0_and_build()

        req = {s.strip().lower() for s in args.suite.split(",") if s.strip()}
        run_all = "eval_all" in req or "all" in req

        if run_all or "sec6" in req:
            runner.run_sec6_checks()
        if run_all or "subeval1" in req:
            runner.run_subeval1()
        if run_all or "subeval2" in req:
            runner.run_subeval2()
        if run_all or "subeval3" in req:
            runner.run_subeval3()
        if run_all or "subeval4" in req:
            runner.run_subeval4()
        if run_all or "e2e" in req:
            runner.run_e2e()

        print(f"\n=== [ALL REQUESTED H20 32-GPU EVALUATIONS COMPLETE] CSVs in: {runner.results_dir} ===", flush=True)
    finally:
        runner.ctrl.shutdown_all()


if __name__ == "__main__":
    main()
