#!/usr/bin/env python3
"""
3-Node Colocated MoE RL (Rollout <-> Train) 5-System End-to-End Orchestrator.
Evaluates:
  1. No_Comm_Offload   (Dormant Train NCCL + SymmEP remain resident in HBM)
  2. Ant_ASystem_AMem  (inclusionAI/asystem-amem: NCCL 2.27.5 + libamem_nccl.so)
  3. Upstream_NCCL_232 (NVIDIA NCCL 2.32.7 ncclCommSuspend / ncclCommResume)
  4. Destroy_Recreate  (Full teardown & recreate of 8 NCCL comms + 8 GiB SymmEP + Graphs)
  5. VComm_Unified     (VComm-NCCL Turbo Batch + VComm-SymmEP Invariant-RKey + UMR)

Usage:
  python3 scripts/run_colocated_rl_e2e.py \
      --hosts node0,node1,node2 \
      --master-ip 192.168.2.5 \
      --bundle-dir /tmp/nccl_rdma_test/e2e_bundle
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
    parser = argparse.ArgumentParser(description="Run 3-node colocated MoE RL 5-system E2E benchmark")
    parser.add_argument("--hosts", type=str, default=os.environ.get("VCOMM_HOSTS", ""),
                        help="Comma-separated SSH hostnames/IPs (3 GPU nodes)")
    parser.add_argument("--ssh-user", type=str, default=os.environ.get("VCOMM_SSH_USER", ""))
    parser.add_argument("--master-ip", type=str, required=True, help="Rank-0 RoCE/IB IP")
    parser.add_argument("--socket-ifname", type=str, default="ens15f0np0")
    parser.add_argument("--ib-gid-index", type=int, default=3)
    parser.add_argument("--bundle-dir", type=str, default="/tmp/nccl_rdma_test/e2e_bundle")
    parser.add_argument("--skip-amem", action="store_true")
    parser.add_argument("--out-csv", type=str, default=os.path.join(REPO_ROOT, "results", "colocated_rl_e2e_results.csv"))
    args = parser.parse_args()

    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    if len(hosts) < 3:
        parser.error("Please provide 3 GPU hosts via --hosts node0,node1,node2")
    nranks = 3

    systems = [
        ("No_Comm_Offload",   "baseline", "no_offload", "",                                         29961, 2),
        ("Ant_ASystem_AMem",  "amem",     "amem",       "AMEM_ENABLE=1 AMEM_GROUPID=180 GMM_LOG=1", 29962, 2),
        ("Upstream_NCCL_232", "baseline", "upstream",   "",                                         29963, 2),
        ("Destroy_Recreate",  "vcomm",    "destroy",    "",                                         29964, 2),
        ("VComm_Unified",     "vcomm",    "vcomm",      "",                                         29965, 3),
    ]

    csv_rows = [
        "tag,label,sys_mode,nranks,train_comm_gib,leaked_comm_gib,avail_kv_gib,max_batch_seqs,num_waves,"
        "sw_to_rollout_ms,sw_to_train_ms,sw_total_ms,rollout_sec,switch_sec,train_sec,iter_total_sec,e2e_tok_per_sec"
    ]

    for label, lib_variant, sys_mode, extra_env, port, iters in systems:
        if lib_variant == "amem" and args.skip_amem:
            continue
        lib_dir = f"{args.bundle_dir}/{lib_variant}"
        cuda_lib = f"{args.bundle_dir}/cuda"
        bin_path = f"{args.bundle_dir}/vcomm_colocated_rl_e2e"
        common_env = (
            f"LD_LIBRARY_PATH={lib_dir}:{cuda_lib}:$LD_LIBRARY_PATH "
            f"NCCL_CUMEM_ENABLE=1 "
            f"NCCL_NET_GDR_LEVEL=SYS "
            f"NCCL_IB_DISABLE=0 "
            f"NCCL_IB_GID_INDEX={args.ib_gid_index} "
            f"NCCL_SOCKET_IFNAME={args.socket_ifname} "
            f"NCCL_MIN_NCHANNELS=16 "
            f"NCCL_MAX_NCHANNELS=16 "
            f"NCCL_BUFFSIZE=4194304 "
            f"{extra_env}"
        ).strip()

        print(f"\n>>> Running [{label}] (mode={sys_mode}, iters={iters}) ...", flush=True)

        def launch(r: int):
            cleanup = "rm -rf /dev/shm/gmm* /tmp/gmm* 2>/dev/null || true"
            cmd = (
                f"{cleanup} && ulimit -l unlimited && {common_env} {bin_path} "
                f"--rank {r} --nranks {nranks} --master-ip {args.master_ip} --port {port} "
                f"--system {sys_mode} --label {label} --iters {iters}"
            )
            return run_ssh(hosts[r], args.ssh_user, cmd)

        with ThreadPoolExecutor(max_workers=nranks) as ex:
            res = list(ex.map(launch, range(nranks)))

        for r, out in enumerate(res):
            if out.returncode != 0:
                print(f"[FAILED {label} rank {r}]\n{out.stdout}\n{out.stderr}", file=sys.stderr)
                sys.exit(1)

        out0 = res[0].stdout
        print(out0, flush=True)
        for ln in out0.splitlines():
            if "CSV_RLE2E," in ln:
                csv_rows.append(ln[ln.index("CSV_RLE2E,"):].strip())
        time.sleep(1.0)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w") as f:
        f.write("\n".join(csv_rows) + "\n")
    print(f"\n=== Saved summary CSV to {args.out_csv} ===")


if __name__ == "__main__":
    main()
