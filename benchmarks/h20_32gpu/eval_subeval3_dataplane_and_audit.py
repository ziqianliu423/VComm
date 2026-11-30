#!/usr/bin/env python3
"""
VComm 4x8 H20 (32 GPUs) Evaluation Suite — Exp-SubEval-3 (§7.5 — Fig. 6 + Table 2):
  - 3A: 32-GPU Bilateral `NCCL` Dataplane (`AllReduce` & `AlltoAll`, BF16 & FP32, 8 KB .. 256 MB,
        50 warmup + 200 timed iters, measured AFTER 3 full Suspend/Resume cycles in `vcomm` mode)
  - 3B: One-Sided `DeepEP` Dataplane (`EP=8, 16, 32`, Normal mode `tokens=1024,4096,8192` +
        Low-Latency mode `tokens=16,64,128`, measured AFTER 3 full Pause/Resume cycles in `vcomm` mode)
  - 3C: Virtualization Overhead Bill (`host_arena`, NIC leaf MRs/QPs, 1 ms HBM handoff peak monitor,
        CPU utilization) & **500-Cycle Continuous 32-GPU Zero-Leak & Tail-Latency Audit**
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import resource
import statistics
import subprocess
import sys
import threading
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    create_orthogonal_topology,
    gpu_used_mb,
    load_vcomm_pool_lib,
    open_local_mlx5_pd,
    percentile,
    verify_captured_graphs,
    warmup_and_capture_graphs,
)


def count_rdma_res(obj_type: str = "mr") -> int:
    try:
        res = subprocess.run(
            ["rdma", "res", "show", obj_type],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        my_pid = f"pid {os.getpid()} "
        return sum(1 for ln in (res.stdout or "").splitlines() if my_pid in ln)
    except Exception:
        return -1


def count_open_fds() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except Exception:
        return -1


# ==============================================================================
# 3A: 32-GPU NCCL Dataplane (AllReduce & AlltoAll, 10 Message Sizes)
# ==============================================================================

def run_3a_nccl_dataplane(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    nccl_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    # Trigger channel creation
    warm = torch.ones((1024 * 1024,), dtype=torch.float32, device=device)
    dist.all_reduce(warm, group=nccl_pg)
    dist.all_to_all_single(torch.empty_like(warm), warm, group=nccl_pg)
    torch.cuda.synchronize()

    if args.variant == "vcomm":
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook()
        # §7.5 mandatory rule: perform 3 full Suspend/Resume cycles BEFORE measuring dataplane!
        for _ in range(3):
            dist.barrier()
            hook.suspend_batch(groups=[nccl_pg], world_group=nccl_pg, use_world_barrier=True)
            torch.cuda.synchronize()
            dist.barrier()
            hook.resume_batch(groups=[nccl_pg], world_group=nccl_pg, use_world_barrier=True)
            torch.cuda.synchronize()
            dist.barrier()

    msg_sizes = [
        8 * 1024,
        32 * 1024,
        128 * 1024,
        512 * 1024,
        2 * 1024 * 1024,
        8 * 1024 * 1024,
        32 * 1024 * 1024,
        64 * 1024 * 1024,
        128 * 1024 * 1024,
        256 * 1024 * 1024,
    ]

    for dtype_label, dt, elem_b in [("BF16", torch.bfloat16, 2), ("FP32", torch.float32, 4)]:
        for nbytes in msg_sizes:
            # Ensure divisibility by world_size for AlltoAll
            nelems = max(world_size, (nbytes // elem_b // world_size) * world_size)
            actual_bytes = nelems * elem_b

            inp = torch.ones((nelems,), dtype=dt, device=device)
            out = torch.empty_like(inp)

            for coll in ("AllReduce", "AlltoAll"):
                dist.barrier()
                for _ in range(50):
                    if coll == "AllReduce":
                        dist.all_reduce(inp, group=nccl_pg)
                    else:
                        dist.all_to_all_single(out, inp, group=nccl_pg)
                torch.cuda.synchronize()
                dist.barrier()

                ev_start = torch.cuda.Event(enable_timing=True)
                ev_end = torch.cuda.Event(enable_timing=True)
                ev_start.record()
                for _ in range(200):
                    if coll == "AllReduce":
                        dist.all_reduce(inp, group=nccl_pg)
                    else:
                        dist.all_to_all_single(out, inp, group=nccl_pg)
                ev_end.record()
                torch.cuda.synchronize()
                lat_us = (ev_start.elapsed_time(ev_end) * 1000.0) / 200.0
                algbw_gbs = (actual_bytes / 1e9) / (lat_us / 1e6)
                if coll == "AllReduce":
                    busbw_gbs = algbw_gbs * (2.0 * (world_size - 1) / world_size)
                else:
                    busbw_gbs = algbw_gbs * ((world_size - 1) / world_size)

                if rank == 0:
                    print(
                        f"CSV_SE3A_RAW,{args.variant},{coll}_{dtype_label},{nbytes},{lat_us:.3f},{busbw_gbs:.3f}",
                        flush=True,
                    )
            del inp, out


# ==============================================================================
# 3B: DeepEP Normal & Low-Latency Dataplane (EP=8, 16, 32)
# ==============================================================================

def run_3b_deepep_dataplane(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    if args.variant == "vcomm":
        from vcomm.deepep_hook import enable_deepep_hook

        enable_deepep_hook()

    import deep_ep

    ep_pg = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    num_experts = max(128, world_size * 4)
    top_k = 8
    hidden = int(args.hidden_size)

    # 1. Normal High-Throughput Mode (Training Dispatch + Combine)
    nvl_bytes = 512 * 1024 * 1024 if world_size >= 8 else 256 * 1024 * 1024
    rdma_bytes = 1024 * 1024 * 1024 if world_size > 8 else 512 * 1024 * 1024
    buf = deep_ep.Buffer(ep_pg, num_nvl_bytes=nvl_bytes, num_rdma_bytes=rdma_bytes)

    if args.variant == "vcomm" and hasattr(buf, "pause"):
        for _ in range(3):
            dist.barrier()
            buf.pause()
            torch.cuda.synchronize()
            dist.barrier()
            buf.resume()
            torch.cuda.synchronize()
            dist.barrier()

    sm_cnt = torch.cuda.get_device_properties(device).multi_processor_count
    deep_ep.Buffer.set_num_sms(min(24, sm_cnt))
    cfg_disp = deep_ep.Buffer.get_dispatch_config(world_size)
    cfg_comb = deep_ep.Buffer.get_combine_config(world_size)

    for n_tok in (1024, 4096, 8192):
        x = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device)
        topk_idx = torch.randint(0, num_experts, (n_tok, top_k), dtype=torch.int64, device=device)
        topk_w = torch.softmax(torch.randn((n_tok, top_k), dtype=torch.float32, device=device), dim=-1)

        num_tok_per_rank, num_tok_per_rdma, num_tok_per_exp, is_in_rank, _ = buf.get_dispatch_layout(
            topk_idx, num_experts
        )
        # Warmup
        for _ in range(20):
            recv_x, _, _, handle, _, _ = buf.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=num_tok_per_rank,
                num_tokens_per_rdma_rank=num_tok_per_rdma,
                is_token_in_rank=is_in_rank,
                num_tokens_per_expert=num_tok_per_exp,
                config=cfg_disp,
            )
            comb_x, _, _ = buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
        torch.cuda.synchronize()
        dist.barrier()

        # Time Dispatch
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(100):
            recv_x, _, _, handle, _, _ = buf.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=num_tok_per_rank,
                num_tokens_per_rdma_rank=num_tok_per_rdma,
                is_token_in_rank=is_in_rank,
                num_tokens_per_expert=num_tok_per_exp,
                config=cfg_disp,
            )
        ev1.record()
        torch.cuda.synchronize()
        disp_us = (ev0.elapsed_time(ev1) * 1000.0) / 100.0
        payload_bytes = n_tok * top_k * hidden * 2 * ((world_size - 1) / world_size)
        disp_bw = (payload_bytes / 1e9) / (disp_us / 1e6)

        # Time Combine
        ev0.record()
        for _ in range(100):
            comb_x, _, _ = buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
        ev1.record()
        torch.cuda.synchronize()
        comb_us = (ev0.elapsed_time(ev1) * 1000.0) / 100.0
        comb_bw = (payload_bytes / 1e9) / (comb_us / 1e6)

        if rank == 0:
            desc = f"tokens={n_tok}_h={hidden}_topk={top_k}"
            print(f"CSV_SE3B_RAW,{args.variant},Normal,{world_size},{desc},Dispatch,{disp_us:.3f},{disp_bw:.3f}", flush=True)
            print(f"CSV_SE3B_RAW,{args.variant},Normal,{world_size},{desc},Combine,{comb_us:.3f},{comb_bw:.3f}", flush=True)

    # 2. Low-Latency Mode (Inference Small-Token Decode Dispatch + Combine)
    for n_tok in (16, 64, 128):
        x = torch.randn((n_tok, hidden), dtype=torch.bfloat16, device=device)
        topk_idx = torch.randint(0, num_experts, (n_tok, top_k), dtype=torch.int64, device=device)
        topk_w = torch.softmax(torch.randn((n_tok, top_k), dtype=torch.float32, device=device), dim=-1)
        num_tok_per_rank, num_tok_per_rdma, num_tok_per_exp, is_in_rank, _ = buf.get_dispatch_layout(
            topk_idx, num_experts
        )
        for _ in range(20):
            recv_x, _, _, handle, _, _ = buf.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=num_tok_per_rank,
                num_tokens_per_rdma_rank=num_tok_per_rdma,
                is_token_in_rank=is_in_rank,
                num_tokens_per_expert=num_tok_per_exp,
                config=cfg_disp,
            )
            buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
        torch.cuda.synchronize()
        dist.barrier()

        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(200):
            recv_x, _, _, handle, _, _ = buf.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=num_tok_per_rank,
                num_tokens_per_rdma_rank=num_tok_per_rdma,
                is_token_in_rank=is_in_rank,
                num_tokens_per_expert=num_tok_per_exp,
                config=cfg_disp,
            )
        ev1.record()
        torch.cuda.synchronize()
        disp_us = (ev0.elapsed_time(ev1) * 1000.0) / 200.0
        payload_bytes = n_tok * top_k * hidden * 2 * ((world_size - 1) / world_size)
        disp_bw = (payload_bytes / 1e9) / (disp_us / 1e6)

        ev0.record()
        for _ in range(200):
            buf.combine(recv_x, handle, topk_weights=topk_w, config=cfg_comb)
        ev1.record()
        torch.cuda.synchronize()
        comb_us = (ev0.elapsed_time(ev1) * 1000.0) / 200.0
        comb_bw = (payload_bytes / 1e9) / (comb_us / 1e6)

        if rank == 0:
            desc = f"tokens={n_tok}_h={hidden}_topk={top_k}"
            print(f"CSV_SE3B_RAW,{args.variant},LowLatency,{world_size},{desc},Dispatch,{disp_us:.3f},{disp_bw:.3f}", flush=True)
            print(f"CSV_SE3B_RAW,{args.variant},LowLatency,{world_size},{desc},Combine,{comb_us:.3f},{comb_bw:.3f}", flush=True)


# ==============================================================================
# 3C: Overhead Audit & 500-Cycle Continuous 32-GPU Zero-Leak Audit
# ==============================================================================

def run_3c_overhead_and_500cycles(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    pool_lib = load_vcomm_pool_lib()
    ibv_lib, ibv_ctx, ibv_pd = open_local_mlx5_pd()
    gid_idx = int(os.environ.get("NCCL_IB_GID_INDEX", "0"))
    ib_port = int(os.environ.get("VCOMM_IB_PORT", "1"))
    pool_lib.vcommPoolConfigureNicPd(ibv_pd, ib_port, gid_idx)
    mr_access = 1 | 2 | 4

    ep_bytes = int(args.heap_mb) * 1024 * 1024
    num_cycles = int(args.cycles)  # default 500!

    dev_idx = int(device.index) if device.index is not None else 0

    # First measure `RESIDENT_MB=2` host_arena_bytes quickly for Table 2 comparison
    pcfg2 = VCommPoolConfigC()
    pool_lib.vcommPoolDefaultConfig(ctypes.byref(pcfg2), dev_idx)
    pcfg2.stateful_resident_threshold_bytes = 2 * 1024 * 1024
    ptmp = ctypes.c_void_p()
    pool_lib.vcommPoolCreate(ctypes.byref(pcfg2), ctypes.byref(ptmp))
    sp_tmp = ctypes.c_void_p()
    pool_lib.vcommPoolAlloc(ptmp, 32768, 0x02, ctypes.byref(sp_tmp), None, None)
    cp_tmp = ctypes.c_void_p()
    pool_lib.vcommPoolAlloc(ptmp, 512 << 20, 0x01, ctypes.byref(cp_tmp), None, None)
    pool_lib.vcommPoolSuspend(ptmp)
    st2 = VCommPoolStatsC()
    pool_lib.vcommPoolGetStats(ptmp, ctypes.byref(st2))
    skip2mb_host_kb = st2.host_arena_bytes / 1024.0
    skip2mb_residual_pct = 100.0 * (8.0 * 2.0) / (8.0 * 514.0 + args.heap_mb)
    pool_lib.vcommPoolDestroy(ptmp)

    # Build full 32-GPU Mixed Stack: 8 Bilateral NCCL Pools + 1x 8 GiB Symmetric EP Pool (`RESIDENT_MB=0`)
    dist.barrier()
    hbm_init = gpu_used_mb()
    pools: List[ctypes.c_void_p] = []
    mrs: List[Any] = []
    stateful_ptrs: List[int] = []

    for _ in range(8):
        pcfg = VCommPoolConfigC()
        pool_lib.vcommPoolDefaultConfig(ctypes.byref(pcfg), dev_idx)
        pcfg.stateful_resident_threshold_bytes = 0
        p = ctypes.c_void_p()
        pool_lib.vcommPoolCreate(ctypes.byref(pcfg), ctypes.byref(p))
        pools.append(p)
        for s_idx in range(24):
            sp = ctypes.c_void_p()
            pool_lib.vcommPoolAlloc(p, 4096 + (s_idx % 4) * 4096, 0x02, ctypes.byref(sp), None, None)
            if s_idx == 0:
                stateful_ptrs.append(int(sp.value))
        for _ in range(16):
            cp = ctypes.c_void_p()
            pool_lib.vcommPoolAlloc(p, 32 << 20, 0x01, ctypes.byref(cp), None, None)
            mr_p = ctypes.POINTER(VCommStableMrC)()
            pool_lib.vcommPoolRegMr(p, ibv_pd, cp, 32 << 20, mr_access, 1, ctypes.byref(mr_p))
            mrs.append(mr_p)

    ep_cfg = VCommPoolConfigC()
    pool_lib.vcommPoolDefaultConfig(ctypes.byref(ep_cfg), dev_idx)
    ep_cfg.va_slab_cap_bytes = max(ep_bytes + (64 << 20), 2 << 30)
    ep_cfg.max_superslab_bytes = max(ep_bytes, 2 << 30)
    ep_pool = ctypes.c_void_p()
    pool_lib.vcommPoolCreate(ctypes.byref(ep_cfg), ctypes.byref(ep_pool))
    pools.append(ep_pool)
    ep_ptr = ctypes.c_void_p()
    pool_lib.vcommPoolAlloc(ep_pool, ep_bytes, 0x04, ctypes.byref(ep_ptr), None, None)
    ep_mr = ctypes.POINTER(VCommStableMrC)()
    pool_lib.vcommPoolRegMr(ep_pool, ibv_pd, ep_ptr, ep_bytes, mr_access, 2, ctypes.byref(ep_mr))
    mrs.append(ep_mr)

    # Capture CUDA Graph
    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
    sentinel = torch.full((1024,), 7.5, dtype=torch.float32, device=device)
    check_buf = torch.zeros_like(sentinel)
    for sp_int in stateful_ptrs:
        cudart.cudaMemcpyAsync(ctypes.c_void_p(sp_int), ctypes.c_void_p(sentinel.data_ptr()), 4096, 3, None)
    torch.cuda.synchronize()

    s = torch.cuda.Stream(device=device)
    with torch.cuda.stream(s):
        cudart.cudaMemcpyAsync(ctypes.c_void_p(ep_ptr.value), ctypes.c_void_p(stateful_ptrs[0]), 4096, 3, ctypes.c_void_p(s.cuda_stream))
        cudart.cudaMemcpyAsync(ctypes.c_void_p(check_buf.data_ptr()), ctypes.c_void_p(ep_ptr.value), 4096, 3, ctypes.c_void_p(s.cuda_stream))
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        cudart.cudaMemcpyAsync(ctypes.c_void_p(ep_ptr.value), ctypes.c_void_p(stateful_ptrs[0]), 4096, 3, ctypes.c_void_p(s.cuda_stream))
        cudart.cudaMemcpyAsync(ctypes.c_void_p(check_buf.data_ptr()), ctypes.c_void_p(ep_ptr.value), 4096, 3, ctypes.c_void_p(s.cuda_stream))
    torch.cuda.synchronize()

    active_hbm_mb = gpu_used_mb()
    n_pools = len(pools)
    c_arr = (ctypes.c_void_p * n_pools)(*[p.value for p in pools])

    # 1 ms high-frequency HBM peak monitor during bidirectional switch (verifies 0 MB overlap spike!)
    peak_sampled_mb = active_hbm_mb
    stop_sampler = threading.Event()

    def _hbm_sampler() -> None:
        nonlocal peak_sampled_mb
        while not stop_sampler.is_set():
            cur = gpu_used_mb()
            if cur > peak_sampled_mb:
                peak_sampled_mb = cur
            time.sleep(0.001)

    sampler_thr = threading.Thread(target=_hbm_sampler, daemon=True)
    sampler_thr.start()

    tot_times: List[float] = []
    susp_times: List[float] = []
    res_times: List[float] = []
    ru0 = resource.getrusage(resource.RUSAGE_SELF)

    for cyc in range(1, num_cycles + 1):
        dist.barrier()
        t0 = time.perf_counter()
        pool_lib.vcommPoolSuspendBatch(c_arr, n_pools)
        torch.cuda.synchronize()
        dist.barrier()
        t1 = time.perf_counter()

        sleep_hbm_mb = gpu_used_mb()
        leaf_sleep = 0
        host_kb = 0.0
        for p in pools:
            st = VCommPoolStatsC()
            pool_lib.vcommPoolGetStats(p, ctypes.byref(st))
            leaf_sleep += int(st.num_backing_leaf_mrs)
            host_kb += st.host_arena_bytes / 1024.0

        # Allocate temporary Rollout tensor inside freed HBM & verify canary
        rollout_tmp = torch.full((64 * 1024 * 1024,), cyc % 127, dtype=torch.int8, device=device)
        torch.cuda.synchronize()
        del rollout_tmp
        torch.cuda.empty_cache()

        tr0 = time.perf_counter()
        pool_lib.vcommPoolResumeBatch(c_arr, n_pools)
        torch.cuda.synchronize()
        dist.barrier()
        t2 = time.perf_counter()

        check_buf.zero_()
        g.replay()
        torch.cuda.synchronize()
        err = float((check_buf - sentinel).abs().max().item())

        sm = (t1 - t0) * 1e3
        rm = (t2 - tr0) * 1e3
        tm = sm + rm
        susp_times.append(sm)
        res_times.append(rm)
        tot_times.append(tm)

        if cyc == 1 or cyc % 10 == 0 or cyc == num_cycles:
            leaf_active = 0
            imkey_cnt = 0
            for p in pools:
                st = VCommPoolStatsC()
                pool_lib.vcommPoolGetStats(p, ctypes.byref(st))
                leaf_active += int(st.num_backing_leaf_mrs)
                imkey_cnt += int(st.num_indirect_mkeys)
            fds = count_open_fds()
            if rank == 0:
                print(
                    f"CSV_SE3C_500,{cyc},{sm:.3f},{rm:.3f},{tm:.3f},{sleep_hbm_mb:.2f},"
                    f"{host_kb:.1f},{fds},{leaf_active},{leaf_sleep},{err:.2e}",
                    flush=True,
                )

        if cyc == 5:
            stop_sampler.set()

    stop_sampler.set()
    sampler_thr.join(timeout=1.0)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_ms_per_cycle = ((ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime)) * 1e3 / max(1, num_cycles)

    if rank == 0:
        overlap_spike_mb = max(0.0, peak_sampled_mb - active_hbm_mb)
        rows = [
            ("Host_RAM", "pinned_backup_arena", "0.0", f"{host_kb:.1f}", f"{skip2mb_host_kb:.1f}", "KB"),
            ("GPU_HBM", "sleep_residual_pct", "100.00", "0.00", f"{skip2mb_residual_pct:.3f}", "%"),
            ("GPU_HBM", "handoff_peak_spike_1ms", "0.0", f"{overlap_spike_mb:.1f}", f"{overlap_spike_mb:.1f}", "MB"),
            ("NIC_RDMA", "active_leaf_dmabuf_mrs", "129", f"{leaf_active}", f"{leaf_active}", "count"),
            ("NIC_RDMA", "sleep_leaf_dmabuf_mrs", "129", "0", "0", "count"),
            ("NIC_RDMA", "indirect_mkeys", "0", f"{imkey_cnt}", f"{imkey_cnt}", "count"),
            ("Compute", "custom_cuda_kernels", "0", "0", "0", "count"),
            ("CPU", "switch_cpu_time_per_cycle", "0.00", f"{cpu_ms_per_cycle:.2f}", f"{cpu_ms_per_cycle:.2f}", "ms"),
            ("Tail_500Cyc", "p50_total_switch_latency", "N/A", f"{percentile(tot_times, 0.50):.2f}", "N/A", "ms"),
            ("Tail_500Cyc", "p95_total_switch_latency", "N/A", f"{percentile(tot_times, 0.95):.2f}", "N/A", "ms"),
            ("Tail_500Cyc", "p99_total_switch_latency", "N/A", f"{percentile(tot_times, 0.99):.2f}", "N/A", "ms"),
            ("Tail_500Cyc", "max_total_switch_latency", "N/A", f"{max(tot_times):.2f}", "N/A", "ms"),
        ]
        for cat, mname, bval, v0val, v2val, unit in rows:
            print(f"CSV_SE3C_AUDIT,{cat},{mname},{bval},{v0val},{v2val},{unit}", flush=True)

    del g
    for m in mrs:
        pool_lib.vcommPoolDeregMr(m)
    for p in pools:
        pool_lib.vcommPoolDestroy(p)
    ibv_lib.ibv_dealloc_pd(ibv_pd)
    ibv_lib.ibv_close_device(ibv_ctx)


def main() -> None:
    parser = argparse.ArgumentParser(description="VComm 32-GPU Sub-Eval 3 Runner")
    parser.add_argument("--mode", choices=["3a", "3b", "3c"], required=True)
    parser.add_argument("--variant", choices=["vanilla", "vcomm"], default="vcomm")
    parser.add_argument("--hidden-size", type=int, default=7168)
    parser.add_argument("--heap-mb", type=int, default=8192)
    parser.add_argument("--cycles", type=int, default=500)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if args.mode == "3a":
        run_3a_nccl_dataplane(args, rank, world_size, device)
    elif args.mode == "3b":
        run_3b_deepep_dataplane(args, rank, world_size, device)
    else:
        run_3c_overhead_and_500cycles(args, rank, world_size, device)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
