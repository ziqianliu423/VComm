#!/usr/bin/env python3
"""
Fast, Lightweight 4-Group Head-to-Head Evaluation: Ant_AMem vs VComm on 4x8 H20 (32 GPUs).
No CUDA Graph capture bloat; measures real physical HBM reclamation & Suspend/Resume latency:
  G1_1N8G_P2P        : Intra-node NVLink P2P + Control Plane (4 comms x 8 GPUs)
  G2_4N32G_NCCL_RDMA : Cross-node 8-Rail RoCEv2 NCCL GPUDirect RDMA + P2P (4 comms x 32 GPUs)
  G3_4N32G_SymmEP_4GB: Cross-node One-Sided Symmetric EP RDMA Heap (EP=32, 4 GiB/GPU)
  G4_4N32G_Full_MoE  : Orthogonal TP/PP/DP/EP NCCL [P2P + RDMA] + 4 GiB One-Sided EP Heap
"""

from __future__ import annotations

import argparse
import ctypes
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, List, Tuple

import torch
import torch.distributed as dist

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent)):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

from eval_subeval1_and_2 import (
    VCommPoolConfigC,
    VCommStableMrC,
    _partition_ranks,
    gpu_used_mb,
    load_vcomm_pool_lib,
    open_local_mlx5_pd,
)


def build_groups(group_id: str, rank: int, world_size: int) -> List[Tuple[str, Any, List[int]]]:
    out: List[Tuple[str, Any, List[int]]] = []
    if group_id in ("G1_1N8G_P2P", "G2_4N32G_NCCL_RDMA"):
        for idx in range(4):
            pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
            out.append((f"comm_{idx}", pg, list(range(world_size))))
        return out

    if group_id == "G4_4N32G_Full_MoE":
        tp = min(4, world_size)
        ep_sz = min(8, world_size)
        specs = [
            ("world", [list(range(world_size))]),
            ("tp", _partition_ranks(world_size, tp, 1)),
            ("pp", _partition_ranks(world_size, min(2, world_size), tp)),
            ("dp", _partition_ranks(world_size, max(2, world_size // max(1, tp * 2)), min(world_size, tp * 2))),
            ("ep", _partition_ranks(world_size, ep_sz, max(1, world_size // max(1, ep_sz)))),
        ]
        for name, parts in specs:
            my_pg = None
            my_r: List[int] = []
            for gr in parts:
                if len(gr) < 2:
                    continue
                pg = dist.new_group(ranks=gr, backend="nccl")
                if rank in gr:
                    my_pg = pg
                    my_r = gr
            if my_pg is not None:
                out.append((name, my_pg, my_r))
    return out


def warmup_nccl_channels(groups: List[Tuple[str, Any, List[int]]], device: torch.device) -> torch.Tensor:
    """Trigger real NCCL P2P & RDMA channel allocation without heavy CUDA Graph capture."""
    buf = torch.ones((1024 * 1024,), dtype=torch.float32, device=device)
    for _, pg, gr in groups:
        dist.all_reduce(buf, group=pg)
        a2a = torch.ones((len(gr) * 16384,), dtype=torch.float32, device=device)
        dist.all_to_all_single(torch.empty_like(a2a), a2a, group=pg)
    torch.cuda.synchronize()
    return buf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-id", required=True, choices=["G1_1N8G_P2P", "G2_4N32G_NCCL_RDMA", "G3_4N32G_SymmEP_4GB", "G4_4N32G_Full_MoE"])
    ap.add_argument("--display-id", default="")
    ap.add_argument("--system", required=True, choices=["Ant_AMem", "Upstream_NCCL_232", "VComm"])
    ap.add_argument("--ep-mb", type=int, default=4096)
    args = ap.parse_args()
    disp_id = args.display_id or args.group_id

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=3))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    has_nccl = args.group_id in ("G1_1N8G_P2P", "G2_4N32G_NCCL_RDMA", "G4_4N32G_Full_MoE")
    has_ep = args.group_id in ("G3_4N32G_SymmEP_4GB", "G4_4N32G_Full_MoE")
    transports = {
        "G1_1N8G_P2P": "IntraNode_NVLink_P2P",
        "G2_4N32G_NCCL_RDMA": "CrossNode_NCCL_RDMA+P2P",
        "G3_4N32G_SymmEP_4GB": "CrossNode_SymmEP_RDMA",
        "G4_4N32G_Full_MoE": "Orthogonal_P2P+NCCL_RDMA+SymmEP",
    }[args.group_id]

    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    hbm_base = gpu_used_mb()

    nccl_groups = build_groups(args.group_id, rank, world_size) if has_nccl else []
    verify_buf = warmup_nccl_channels(nccl_groups, device) if has_nccl else None

    pool_lib = None
    ibv_lib = ibv_ctx = ibv_pd = None
    ep_pool = ctypes.c_void_p()
    ep_ptr = ctypes.c_void_p()
    ep_mr = ctypes.POINTER(VCommStableMrC)()
    init_rkey = 0

    if has_ep:
        pool_lib = load_vcomm_pool_lib()
        ibv_lib, ibv_ctx, ibv_pd = open_local_mlx5_pd()
        gid_idx = int(os.environ.get("NCCL_IB_GID_INDEX", "3"))
        pool_lib.vcommPoolConfigureNicPd(ibv_pd, 1, gid_idx)
        ep_bytes = args.ep_mb * 1024 * 1024
        cfg = VCommPoolConfigC()
        pool_lib.vcommPoolDefaultConfig(ctypes.byref(cfg), local_rank)
        cfg.va_slab_cap_bytes = max(ep_bytes + (64 << 20), 2 << 30)
        cfg.max_superslab_bytes = max(ep_bytes, 2 << 30)
        cfg.enable_offload = 1 if args.system == "VComm" else 0
        pool_lib.vcommPoolCreate(ctypes.byref(cfg), ctypes.byref(ep_pool))
        pool_lib.vcommPoolAlloc(ep_pool, ep_bytes, 0x04, ctypes.byref(ep_ptr), None, None)
        mr_mode = 2 if args.system == "VComm" else 1
        pool_lib.vcommPoolRegMr(ep_pool, ibv_pd, ep_ptr, ep_bytes, 1 | 2 | 4, mr_mode, ctypes.byref(ep_mr))
        init_rkey = int(ep_mr.contents.pub.rkey)

    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    dist.barrier()
    active_mb = max(1.0, gpu_used_mb() - hbm_base)

    hook = None
    fn_pause = fn_resume = None
    if has_nccl:
        if args.system == "Ant_AMem":
            proc = ctypes.CDLL(None)
            if not hasattr(proc, "ncclPause"):
                proc = ctypes.CDLL(os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1"), mode=ctypes.RTLD_GLOBAL)
            fn_pause = proc.ncclPause
            fn_pause.argtypes = [ctypes.c_void_p]
            fn_resume = proc.ncclResume
            fn_resume.argtypes = [ctypes.c_void_p]
        else:
            from vcomm.nccl_hook import VCommProcessGroupHook
            hook = VCommProcessGroupHook()

    susp_ms: List[float] = []
    res_ms: List[float] = []
    tot_ms: List[float] = []
    reclaimed_mb = 0.0
    comm_ok = True

    pg_objs = [pg for _, pg, _ in nccl_groups]
    world_pg = nccl_groups[0][1] if nccl_groups else None

    for it in range(5):  # 1 warmup + 4 steady cycles (fast!)
        dist.barrier()
        hbm_pre = gpu_used_mb()
        t0 = time.perf_counter()

        if args.system == "Ant_AMem":
            if has_nccl:
                fn_pause(ctypes.c_void_p(None))
        else:
            if has_nccl:
                hook.suspend_batch(groups=pg_objs, world_group=world_pg, use_world_barrier=True)
            if has_ep and args.system == "VComm":
                pool_lib.vcommPoolSuspend(ep_pool)

        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()

        hbm_sleep = gpu_used_mb()
        reclaimed_mb = max(reclaimed_mb, max(0.0, hbm_pre - hbm_sleep))

        tr0 = time.perf_counter()
        if args.system == "Ant_AMem":
            if has_nccl:
                fn_resume(ctypes.c_void_p(None))
        else:
            if has_ep and args.system == "VComm":
                pool_lib.vcommPoolResume(ep_pool)
                if int(ep_mr.contents.pub.rkey) != init_rkey:
                    comm_ok = False
            if has_nccl:
                hook.resume_batch(groups=pg_objs, world_group=world_pg, use_world_barrier=True)

        torch.cuda.synchronize()
        dist.barrier()
        t2 = time.perf_counter()

        # Quick post-resume live communication sanity check (no CUDA Graph overhead)
        if has_nccl and verify_buf is not None:
            verify_buf.fill_(1.0)
            dist.all_reduce(verify_buf, group=world_pg)
            torch.cuda.synchronize()
            if abs(float(verify_buf[0].item()) - float(world_size)) > 1e-3:
                comm_ok = False

        if it >= 1:
            sm = (t1 - t0) * 1e3
            rm = (t2 - tr0) * 1e3
            susp_ms.append(sm)
            res_ms.append(rm)
            tot_ms.append(sm + rm)

    reclaimed_mb = min(reclaimed_mb, active_mb)
    leaked_mb = max(0.0, active_mb - reclaimed_mb)
    pct = 100.0 * reclaimed_mb / max(1e-6, active_mb)

    if rank == 0:
        print(
            f"CSV_CMP,{disp_id},{transports},{world_size},{args.system},"
            f"{active_mb:.1f},{reclaimed_mb:.1f},{pct:.2f},{leaked_mb:.1f},"
            f"{statistics.median(susp_ms):.2f},{statistics.median(res_ms):.2f},{statistics.median(tot_ms):.2f},"
            f"{'PASS' if comm_ok else 'FAIL'}",
            flush=True,
        )

    if has_ep:
        pool_lib.vcommPoolDeregMr(ep_mr)
        pool_lib.vcommPoolDestroy(ep_pool)
        ibv_lib.ibv_dealloc_pd(ibv_pd)
        ibv_lib.ibv_close_device(ibv_ctx)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
