#!/usr/bin/env python3
"""
Multi-Node One-Sided VComm-SymmEP (Point 1 + Point 2) Benchmark Orchestrator.
Evaluates EP=2 and EP=3 symmetric GPU VMM heaps (512 MB - 8 GB) with ConnectX-7
Indirect MKey + UMR Invariant-RKey + 1.48 us Hardware Fencing + 32-Layer MoE CUDA Graph.

Usage:
  python3 scripts/run_symm_ep.py \
      --hosts node0,node1,node2 \
      --master-ip 192.168.2.5 \
      --bin-path /tmp/nccl_rdma_test/e2e_bundle/vcomm_symm_ep_bench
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
    parser = argparse.ArgumentParser(description="Run VComm-SymmEP one-sided MoE EP benchmarks")
    parser.add_argument("--hosts", type=str, default=os.environ.get("VCOMM_HOSTS", ""),
                        help="Comma-separated SSH hostnames/IPs (2 or 3 GPU nodes)")
    parser.add_argument("--ssh-user", type=str, default=os.environ.get("VCOMM_SSH_USER", ""))
    parser.add_argument("--master-ip", type=str, required=True, help="Rank-0 RoCE/IB IP")
    parser.add_argument("--ib-gid-index", type=int, default=3)
    parser.add_argument("--bin-path", type=str, default="/tmp/nccl_rdma_test/e2e_bundle/vcomm_symm_ep_bench")
    parser.add_argument("--cuda-lib", type=str, default="/tmp/nccl_rdma_test/e2e_bundle/cuda")
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--out-csv", type=str, default=os.path.join(REPO_ROOT, "results", "point1_symm_ep_results.csv"))
    args = parser.parse_args()

    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    if len(hosts) < 2:
        parser.error("Please provide at least 2 GPU hosts via --hosts node0,node1[,node2]")

    configs = [(2, 1024, 29901), (2, 8192, 29902)]
    if len(hosts) >= 3:
        configs.extend([(3, 512, 29911), (3, 1024, 29912), (3, 4096, 29913), (3, 8192, 29914)])

    csv_rows = [
        "tag,ep_ranks,heap_mb,scheme,reclaim_pct,suspend_ms,resume_local_ms,sync_ms,total_ms,graph_pass,graph_total,max_err"
    ]

    for nranks, heap_mb, port in configs:
        print(f"\n>>> Running VComm-SymmEP (EP={nranks}, heap={heap_mb} MB) ...", flush=True)

        def launch(r: int):
            cmd = (
                f"ulimit -l unlimited && LD_LIBRARY_PATH={args.cuda_lib}:$LD_LIBRARY_PATH "
                f"{args.bin_path} --rank {r} --nranks {nranks} --master-ip {args.master_ip} "
                f"--port {port} --gid-index {args.ib_gid_index} --heap-mb {heap_mb} --iters {args.iters}"
            )
            return run_ssh(hosts[r], args.ssh_user, cmd)

        with ThreadPoolExecutor(max_workers=nranks) as ex:
            res = list(ex.map(launch, range(nranks)))

        for r, out in enumerate(res):
            if out.returncode != 0:
                print(f"[FAILED EP={nranks} heap={heap_mb}MB rank {r}]\n{out.stdout}\n{out.stderr}", file=sys.stderr)
                sys.exit(1)

        out0 = res[0].stdout
        print(out0, flush=True)
        for ln in out0.splitlines():
            if "CSV_SYMMEP," in ln:
                csv_rows.append(ln[ln.index("CSV_SYMMEP,"):].strip())
        time.sleep(0.8)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("\n".join(csv_rows) + "\n")
    print(f"\n=== Saved summary CSV to {args.out_csv} ===")


if __name__ == "__main__":
    main()
