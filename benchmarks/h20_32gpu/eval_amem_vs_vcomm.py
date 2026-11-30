#!/usr/bin/env python3
"""
Focused 4-Group Head-to-Head Evaluation: Ant_AMem vs VComm on 4x8 H20 (32 GPUs).
Covers all communication primitives in colocated MoE RL:
  G1: 1N_8GPU_P2P            (Intra-node NVLink P2P + Control Plane, 4 comms x 8 GPUs)
  G2: 4N_32GPU_NCCL_RDMA     (Cross-node 8-Rail RoCEv2 NCCL GPUDirect RDMA + P2P, 4 comms x 32 GPUs)
  G3: 4N_32GPU_SymmEP_4GB    (Cross-node One-Sided Symmetric EP RDMA Heap, EP=32, 4 GiB/GPU)
  G4: 4N_32GPU_Full_MoE_RL   (Orthogonal TP/PP/DP/EP NCCL [P2P + RDMA] + 4 GiB One-Sided EP Heap)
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
    VCommPoolStatsC,
    VCommStableMrC,
    _partition_ranks,
    gpu_used_mb,
    load_vcomm_pool_lib,
    open_local_mlx5_pd,
)


def build_groups(group_id: str, rank: int, world_size: int) -> List[Tuple[str, Any, List[int]]]:
    out: List[Tuple[str, Any, List[int]]] = []
    if group_id in ("G1_1N8G_P2P", "G2_4N32G_NCCL_RDMA"):
        # 4 full-span communicators so both systems test pure P2P (G1) or P2P+RDMA (G2) without subgroup order skew
        for idx in range(4):
            pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
            out.append((f"comm_{idx}", pg, list(range(world_size))))
        return out

    if group_id == "G4_4N32G_Full_MoE":
        tp = min(4, world_size)
        specs = [
            ("world", [list(range(world_size))]),
            ("tp", _partition_ranks(world_size, tp, 1)),
            ("pp", _partition_ranks(world_size, min(2, world_size), tp)),
            ("dp", _partition_ranks(world_size, max(2, world_size // max(1, tp * 2)), min(world_size, tp * 2))),
            ("ep", _partition_ranks(world_size, min(8, world_size), max(1, tp))),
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


def warmup_and_graph_nccl(groups: List[Tuple[str, Any, List[int]]], device: torch.device):
    buf = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)
    for _, pg, gr in groups:
        dist.all_reduce(buf, group=pg)
        a2a = torch.ones((len(gr) * 65536,), dtype=torch.float32, device=device)
        dist.all_to_all_single(torch.empty_like(a2a), a2a, group=pg)
    torch.cuda.synchronize()

    captured = []
    s = torch.cuda.Stream(device=device)
    for _, pg, gr in groups:
        inp = torch.ones((65536,), dtype=torch.float32, device=device)
        out = torch.zeros_like(inp)
        ref = torch.full_like(inp, float(len(gr)))
        with torch.cuda.stream(s):
            for _ in range(2):
                out.copy_(inp)
                dist.all_reduce(out, group=pg)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            out.copy_(inp)
            dist.all_reduce(out, group=pg)
        captured.append((g, out, ref))
    torch.cuda.synchronize()
    return captured


def capture_ep_graph(sym_ptr: int, device: torch.device):
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    s = torch.cuda.Stream(device=device)
    tok = torch.ones((4096, 256), dtype=torch.float32, device=device)
    out = torch.zeros_like(tok)
    w = torch.full((256, 256), 1.0 / 256.0, dtype=torch.float32, device=device)
    with torch.cuda.stream(s):
        for _ in range(2):
            x = tok
            for lyr in range(32):
                cudart.cudaMemcpyAsync(ctypes.c_void_p(sym_ptr + lyr * 4096), ctypes.c_void_p(x.data_ptr()), 4096, 3, ctypes.c_void_p(s.cuda_stream))
                x = x @ w
            out.copy_(x)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        x = tok
        for lyr in range(32):
            cudart.cudaMemcpyAsync(ctypes.c_void_p(sym_ptr + lyr * 4096), ctypes.c_void_p(x.data_ptr()), 4096, 3, ctypes.c_void_p(s.cuda_stream))
            x = x @ w
        out.copy_(x)
    torch.cuda.synchronize()
    return g, out, torch.ones_like(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--group-id", required=True, choices=["G1_1N8G_P2P", "G2_4N32G_NCCL_RDMA", "G3_4N32G_SymmEP_4GB", "G4_4N32G_Full_MoE"])
    ap.add_argument("--system", required=True, choices=["Ant_AMem", "VComm"])
    ap.add_argument("--ep-mb", type=int, default=4096)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=5))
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
    nccl_graphs = warmup_and_graph_nccl(nccl_groups, device) if has_nccl else []

    pool_lib = None
    ibv_lib = ibv_ctx = ibv_pd = None
    ep_pool = ctypes.c_void_p()
    ep_ptr = ctypes.c_void_p()
    ep_mr = ctypes.POINTER(VCommStableMrC)()
    ep_graph_bundle = None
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
        ep_graph_bundle = capture_ep_graph(int(ep_ptr.value), device)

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
    graph_ok = True

    pg_objs = [pg for _, pg, _ in nccl_groups]
    world_pg = nccl_groups[0][1] if nccl_groups else None

    for it in range(8):  # 2 warmup + 6 steady cycles
        dist.barrier()
        hbm_pre = gpu_used_mb()
        t0 = time.perf_counter()

        if args.system == "Ant_AMem":
            # Ant AMem can only attempt ncclPause; it has NO API to offload one-sided Symmetric EP RDMA heaps!
            if has_nccl:
                fn_pause(ctypes.c_void_p(None))
        else:
            if has_nccl:
                hook.suspend_batch(groups=pg_objs, world_group=world_pg, use_world_barrier=True)
            if has_ep:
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
            if has_ep:
                pool_lib.vcommPoolResume(ep_pool)
                assert int(ep_mr.contents.pub.rkey) == init_rkey, "EP RKey changed!"
            if has_nccl:
                hook.resume_batch(groups=pg_objs, world_group=world_pg, use_world_barrier=True)

        torch.cuda.synchronize()
        dist.barrier()
        t2 = time.perf_counter()

        for g, out, ref in nccl_graphs:
            out.zero_()
            g.replay()
            torch.cuda.synchronize()
            if float((out - ref).abs().max().item()) > 1e-4:
                graph_ok = False

        if ep_graph_bundle is not None:
            eg, eout, eref = ep_graph_bundle
            eout.zero_()
            eg.replay()
            torch.cuda.synchronize()
            if float((eout - eref).abs().max().item()) > 1e-4:
                graph_ok = False

        if it >= 2:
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
            f"CSV_CMP,{args.group_id},{transports},{world_size},{args.system},"
            f"{active_mb:.1f},{reclaimed_mb:.1f},{pct:.2f},{leaked_mb:.1f},"
            f"{statistics.median(susp_ms):.2f},{statistics.median(res_ms):.2f},{statistics.median(tot_ms):.2f},"
            f"{'PASS' if graph_ok else 'FAIL'}",
            flush=True,
        )

    if has_ep:
        del ep_graph_bundle
        pool_lib.vcommPoolDeregMr(ep_mr)
        pool_lib.vcommPoolDestroy(ep_pool)
        ibv_lib.ibv_dealloc_pd(ibv_pd)
        ibv_lib.ibv_close_device(ibv_ctx)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
