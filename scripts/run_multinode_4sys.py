#!/usr/bin/env python3
"""
Multi-Node (2-Node & 3-Node) 4-System Bilateral Offload Benchmark Orchestrator.
Evaluates over GPUDirect RDMA (RoCE v2 / InfiniBand):
  1. Destroy/Recreate (teardown + re-init + CUDA Graph re-capture)
  2. Ant ASystem AMem (inclusionAI/asystem-amem: NCCL 2.27.5 + libamem_nccl.so)
  3. Upstream NVIDIA NCCL 2.32.7 (ncclCommSuspend / ncclCommResume)
  4. VComm-NCCL (Ours: Zero-Copy GDRDMA + SuperSlab + Umbrella MR + Arena/Pack + Batch)

Usage:
  python3 scripts/run_multinode_4sys.py \
      --hosts node0,node1,node2 \
      --master-ip 192.168.2.5 \
      --socket-ifname ens15f0np0 \
      --ib-gid-index 3 \
      --bundle-dir /tmp/vcomm_bundle
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def run_ssh(host: str, ssh_user: str, cmd: str) -> subprocess.CompletedProcess:
    target = f"{ssh_user}@{host}" if ssh_user else host
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", target, cmd],
        capture_output=True,
        text=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Run VComm multi-node 4-system bilateral benchmarks")
    parser.add_argument("--hosts", type=str, default=os.environ.get("VCOMM_HOSTS", ""),
                        help="Comma-separated SSH hostnames/IPs (2 or 3 GPU nodes)")
    parser.add_argument("--ssh-user", type=str, default=os.environ.get("VCOMM_SSH_USER", ""),
                        help="Optional SSH username")
    parser.add_argument("--master-ip", type=str, required=True,
                        help="Rank-0 RDMA/RoCE IP reachable by all nodes")
    parser.add_argument("--socket-ifname", type=str, default="ens15f0np0",
                        help="NCCL_SOCKET_IFNAME network interface")
    parser.add_argument("--ib-gid-index", type=int, default=3,
                        help="NCCL_IB_GID_INDEX (3 for RoCE v2)")
    parser.add_argument("--bundle-dir", type=str, default="/tmp/nccl_rdma_test/e2e_bundle",
                        help="Remote runtime directory containing vcomm/, baseline/, amem/, cuda/, and binaries")
    parser.add_argument("--skip-amem", action="store_true",
                        help="Skip Ant AMem cases if libamem_nccl.so is not installed in <bundle-dir>/amem")
    parser.add_argument("--out-csv", type=str, default=os.path.join(REPO_ROOT, "results", "multinode_4sys_results.csv"))
    args = parser.parse_args()

    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    if len(hosts) < 2:
        parser.error("Please provide at least 2 GPU hosts via --hosts node0,node1[,node2]")

    def run_case(label: str, lib_variant: str, mode: str, nranks: int, ncomms: int,
                 nchannels: int, batch: int, extra_env: str, port: int, iters: int):
        if nranks > len(hosts):
            return "", ""
        if lib_variant == "amem" and args.skip_amem:
            return "", ""

        lib_dir = f"{args.bundle_dir}/{lib_variant}"
        cuda_lib = f"{args.bundle_dir}/cuda"
        bin_path = f"{args.bundle_dir}/vcomm_nccl_e2e_bench"
        common_env = (
            f"LD_LIBRARY_PATH={lib_dir}:{cuda_lib}:$LD_LIBRARY_PATH "
            f"NCCL_CUMEM_ENABLE=1 "
            f"NCCL_NET_GDR_LEVEL=SYS "
            f"NCCL_IB_DISABLE=0 "
            f"NCCL_IB_GID_INDEX={args.ib_gid_index} "
            f"NCCL_SOCKET_IFNAME={args.socket_ifname} "
            f"NCCL_MIN_NCHANNELS={nchannels} "
            f"NCCL_MAX_NCHANNELS={nchannels} "
            f"NCCL_BUFFSIZE=4194304 "
            f"{extra_env}"
        ).strip()

        print(f"\n>>> Running [{label}] (nranks={nranks}, lib={lib_variant}, ncomms={ncomms}) ...", flush=True)

        def launch(r: int):
            cleanup = "rm -rf /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true"
            cmd = (
                f"{cleanup} && ulimit -l unlimited && {common_env} {bin_path} "
                f"--rank {r} --nranks {nranks} --master-ip {args.master_ip} --port {port} "
                f"--ncomms {ncomms} --iters {iters} --batch {batch} --mode {mode} --label {label}"
            )
            return run_ssh(hosts[r], args.ssh_user, cmd)

        with ThreadPoolExecutor(max_workers=nranks) as ex:
            res = list(ex.map(launch, range(nranks)))

        for r, out in enumerate(res):
            if out.returncode != 0:
                print(f"[FAILED {label} rank {r}] rc={out.returncode}\n{out.stdout}\n{out.stderr}", file=sys.stderr)
                sys.exit(1)

        out0 = res[0].stdout
        csv_line = ""
        for ln in out0.splitlines():
            if "CSV_SUMMARY," in ln:
                csv_line = ln[ln.index("CSV_SUMMARY,"):].strip()
        print(out0, flush=True)
        return out0, csv_line

    cases = [
        ("2N_8c_DestroyRecreate",   "vcomm",    "destroy", 2, 8, 16, 0, "",                                         29801, 2),
        ("2N_8c_Ant_AMem",          "amem",     "amem",    2, 8, 16, 0, "AMEM_ENABLE=1 AMEM_GROUPID=170 GMM_LOG=1", 29802, 8),
        ("2N_8c_Upstream_NCCL",     "baseline", "suspend", 2, 8, 16, 0, "",                                         29803, 8),
        ("2N_8c_VComm_Batched",     "vcomm",    "suspend", 2, 8, 16, 1, "",                                         29804, 8),
        ("3N_1c_DestroyRecreate",   "vcomm",    "destroy", 3, 1, 16, 0, "",                                         29811, 3),
        ("3N_1c_Ant_AMem",          "amem",     "amem",    3, 1, 16, 0, "AMEM_ENABLE=1 AMEM_GROUPID=172 GMM_LOG=1", 29812, 8),
        ("3N_1c_Upstream_NCCL",     "baseline", "suspend", 3, 1, 16, 0, "",                                         29813, 8),
        ("3N_1c_VComm_Batched",     "vcomm",    "suspend", 3, 1, 16, 1, "",                                         29814, 8),
        ("3N_4c_Upstream_NCCL",     "baseline", "suspend", 3, 4, 16, 0, "",                                         29815, 8),
        ("3N_4c_VComm_Batched",     "vcomm",    "suspend", 3, 4, 16, 1, "",                                         29816, 8),
        ("3N_8c_DestroyRecreate",   "vcomm",    "destroy", 3, 8, 16, 0, "",                                         29817, 2),
        ("3N_8c_Ant_AMem",          "amem",     "amem",    3, 8, 16, 0, "AMEM_ENABLE=1 AMEM_GROUPID=173 GMM_LOG=1", 29818, 8),
        ("3N_8c_Upstream_NCCL",     "baseline", "suspend", 3, 8, 16, 0, "",                                         29819, 8),
        ("3N_8c_VComm_LocalOnly",   "vcomm",    "suspend", 3, 8, 16, 1, "NCCL_VCOMM_NET_OFFLOAD_ENABLE=0",          29820, 8),
        ("3N_8c_VComm_Batched",     "vcomm",    "suspend", 3, 8, 16, 1, "",                                         29821, 8),
        ("3N_8c_Abl_Point3Only",    "vcomm",    "suspend", 3, 8, 16, 0, "NCCL_VCOMM_ARENA_ENABLE=0 NCCL_VCOMM_SUPERSLAB_ENABLE=0", 29822, 4),
        ("3N_8c_Abl_ArenaDirectOnly", "vcomm",  "suspend", 3, 8, 16, 1, "NCCL_VCOMM_SUPERSLAB_ENABLE=0",            29823, 6),
    ]

    csv_rows = [
        "tag,label,mode,nranks,ncomms,batch_api,init_ms,active_hbm_mb,reclaimed_hbm_mb,residual_hbm_mb,reclaim_pct,"
        "steady_suspend_ms,steady_resume_ms,steady_total_ms,graph_pass,graph_total,allreduce_busbw_gbs,p2p_bibw_gbs"
    ]
    for c in cases:
        _, csv_line = run_case(*c)
        if csv_line:
            csv_rows.append(csv_line)
        time.sleep(0.8)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("\n".join(csv_rows) + "\n")
    print(f"\n=== Saved summary CSV to {args.out_csv} ===")


if __name__ == "__main__":
    main()
