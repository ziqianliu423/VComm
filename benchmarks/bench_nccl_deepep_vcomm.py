#!/usr/bin/env python3
"""
Focused Benchmark: Native NCCL & DeepEP vs VComm+NCCL & VComm+DeepEP.

Measures a compact, representative set of data points (runs in < 1 min):
  1. NCCL AllReduce across 5 message sizes (default: 1, 8, 32, 128, 512 MB, BF16)
     -> Avg Latency (ms), AlgBW (GB/s), BusBW (GB/s)
  2. Real DeepEP V1 (`deep_ep.Buffer`) Dispatch + Combine across 3 token counts
     (default: 512, 2048, 4096 tokens/rank, H=4096, E=64, Top-4, BF16)
     -> Dispatch ms, Combine ms, Total ms, Effective BW (GB/s)
     Automatically uses NVLink IPC on 1-node (8 GPUs) and Hybrid NVLink + RDMA on 2+ nodes (16+ GPUs).
  3. In `--mode vcomm`: runs steady-state measurements, executes a full VComm Offload -> Onload cycle
     (reporting NCCL/DeepEP Offload/Onload latency + reclaimed HBM), then re-measures post-resume
     NCCL AllReduce and DeepEP performance to verify 0 post-resume degradation.

Run via `scripts/h20_32gpu/run_bench_nccl_deepep.sh` or directly with `torchrun`.
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import gc
import json
import os
import signal
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def detect_loaded_libs() -> Dict[str, Any]:
    """Inspect /proc/self/maps to verify which libnccl / vcomm libraries are actually loaded."""
    nccl_paths: List[str] = []
    vcomm_paths: List[str] = []
    try:
        with open("/proc/self/maps", "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 6:
                    continue
                path = parts[-1]
                if "libnccl" in path and path not in nccl_paths:
                    nccl_paths.append(path)
                if ("libvcomm" in path) and path not in vcomm_paths:
                    vcomm_paths.append(path)
    except Exception:
        pass
    return {
        "nccl_libs": nccl_paths,
        "vcomm_libs": vcomm_paths,
        "ld_preload": os.environ.get("LD_PRELOAD", ""),
        "vcomm_autoload": os.environ.get("VCOMM_AUTOLOAD", ""),
        "vcomm_enable_offload": os.environ.get("VCOMM_ENABLE_OFFLOAD", ""),
        "nccl_profiler_plugin": os.environ.get("NCCL_PROFILER_PLUGIN", ""),
        "nccl_cumem_enable": os.environ.get("NCCL_CUMEM_ENABLE", ""),
    }


def gpu_used_mb() -> float:
    import torch

    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def bench_nccl_allreduce(
    sizes_mb: List[float],
    warmup: int,
    iters: int,
    trials: int,
    device: Any,
    local_rank: int,
    world_size: int,
    rank: int,
) -> List[Dict[str, Any]]:
    import torch
    import torch.distributed as dist

    results: List[Dict[str, Any]] = []
    bus_factor = 2.0 * (world_size - 1) / float(world_size) if world_size > 1 else 1.0
    num_trials = max(1, int(trials))

    # Global pre-warmup across small + medium message sizes so NCCL Tree/NVLS/Ring channels,
    # RoCE QPs, and PyTorch allocator caches are fully hot before measuring the first point.
    for pre_mb in (1.0, 32.0):
        pre_numel = max(1, int(round(pre_mb * 1024 * 1024)) // 2)
        pre_buf = torch.zeros((pre_numel,), dtype=torch.bfloat16, device=device)
        pre_works = [dist.all_reduce(pre_buf, op=dist.ReduceOp.SUM, async_op=True) for _ in range(10)]
        pre_works[-1].wait()
        torch.cuda.synchronize(device)
        for w in pre_works[:-1]:
            w.wait()
        del pre_works, pre_buf
    dist.barrier(device_ids=[local_rank])
    torch.cuda.synchronize(device)

    for mb in sizes_mb:
        msg_bytes = int(round(mb * 1024 * 1024))
        numel = max(1, msg_bytes // 2)  # bfloat16 = 2 bytes
        actual_bytes = numel * 2
        buf = torch.zeros((numel,), dtype=torch.bfloat16, device=device)

        # Adaptive warmup & iters so small/medium messages span >= 10 ms per trial (immune to micro-jitter)
        eff_warmup = max(warmup, 20 if mb <= 32.0 else 10)
        if mb <= 8.0:
            eff_iters = max(iters, 80)
        elif mb <= 32.0:
            eff_iters = max(iters, 40)
        else:
            eff_iters = max(iters, 20)

        w_works = [dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True) for _ in range(eff_warmup)]
        w_works[-1].wait()
        torch.cuda.synchronize(device)
        for w in w_works[:-1]:
            w.wait()
        del w_works

        trial_ms_list: List[float] = []
        gc.collect()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for _ in range(num_trials):
                dist.barrier(device_ids=[local_rank])
                torch.cuda.synchronize(device)

                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                works = [dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True) for _ in range(eff_iters)]
                works[-1].wait()
                end_ev.record()
                torch.cuda.synchronize(device)
                for w in works[:-1]:
                    w.wait()
                del works

                local_ms = float(start_ev.elapsed_time(end_ev)) / float(eff_iters)
                t_tensor = torch.tensor([local_ms], dtype=torch.float64, device=device)
                dist.all_reduce(t_tensor, op=dist.ReduceOp.MAX)
                trial_ms_list.append(float(t_tensor.item()))
        finally:
            if was_gc:
                gc.enable()

        avg_ms = float(statistics.median(trial_ms_list))
        algbw = (actual_bytes / (avg_ms * 1e-3)) / 1e9 if avg_ms > 0 else 0.0
        busbw = algbw * bus_factor
        results.append(
            {
                "size_mb": float(mb),
                "bytes": float(actual_bytes),
                "avg_ms": round(avg_ms, 4),
                "min_ms": round(min(trial_ms_list), 4),
                "max_ms": round(max(trial_ms_list), 4),
                "trials_ms": [round(v, 4) for v in trial_ms_list],
                "eff_iters": int(eff_iters),
                "algbw_gbps": round(algbw, 2),
                "busbw_gbps": round(busbw, 2),
            }
        )
        del buf
    torch.cuda.empty_cache()
    return results


def bench_deepep(
    ep_buf: Any,
    token_counts: List[int],
    hidden_size: int,
    num_experts: int,
    num_topk: int,
    warmup: int,
    iters: int,
    trials: int,
    device: Any,
    local_rank: int,
    world_size: int,
    rank: int,
    topk_dtype: Any,
    is_elastic: bool = False,
) -> List[Dict[str, Any]]:
    import torch
    import torch.distributed as dist

    results: List[Dict[str, Any]] = []
    experts_per_rank = max(1, num_experts // world_size)
    num_trials = max(1, int(trials))

    for num_tokens in token_counts:
        x = torch.randn((num_tokens, hidden_size), dtype=torch.bfloat16, device=device)
        # Balanced deterministic routing across all ranks/experts (each token hits `num_topk` distinct ranks)
        base = torch.arange(num_tokens, device=device, dtype=torch.int64).unsqueeze(1)
        offsets = torch.arange(num_topk, device=device, dtype=torch.int64).unsqueeze(0)
        target_ranks = (base + offsets + rank) % world_size
        local_e = ((base // max(1, world_size)) + (offsets // max(1, world_size))) % experts_per_rank
        topk_idx = (target_ranks * experts_per_rank + local_e).to(topk_dtype).contiguous()
        topk_w = torch.full((num_tokens, num_topk), 1.0 / float(num_topk), dtype=torch.float32, device=device)

        if is_elastic:
            recv_x, recv_idx, recv_w, handle, _ = ep_buf.dispatch(
                x, topk_idx=topk_idx, topk_weights=topk_w, num_experts=num_experts, num_sms=16
            )
            comb_x, _, _ = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w, num_sms=16)
        else:
            n_rank, n_rdma, n_exp, in_rank, _ = ep_buf.get_dispatch_layout(topk_idx, num_experts)
            recv_x, recv_idx, recv_w, _, handle, _ = ep_buf.dispatch(
                x,
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=n_rank,
                num_tokens_per_rdma_rank=n_rdma,
                is_token_in_rank=in_rank,
                num_tokens_per_expert=n_exp,
            )
            comb_x, _, _ = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w)
        torch.cuda.synchronize(device)
        assert torch.isfinite(comb_x).all(), f"DeepEP combine produced non-finite values for tokens={num_tokens}"

        eff_warmup = max(warmup, 10)
        eff_iters = max(iters, 20) if num_tokens <= 512 else max(min(iters, 20), 10)

        # Warmup data-plane dispatch & combine
        for _ in range(eff_warmup):
            if is_elastic:
                rx, _, _, _, _ = ep_buf.dispatch(
                    x, topk_idx=None, topk_weights=None, handle=handle, num_sms=16, do_cpu_sync=False
                )
                _cx, _, _ = ep_buf.combine(rx, handle=handle, topk_weights=recv_w, num_sms=16)
            else:
                rx, _, _, _, _, _ = ep_buf.dispatch(x, handle=handle)
                _cx, _, _ = ep_buf.combine(rx, handle=handle, topk_weights=recv_w)
        torch.cuda.synchronize(device)

        disp_trials: List[float] = []
        comb_trials: List[float] = []
        last_rx = recv_x

        gc.collect()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for _ in range(num_trials):
                dist.barrier(device_ids=[local_rank])
                torch.cuda.synchronize(device)

                # Time Dispatch
                ev_d0 = torch.cuda.Event(enable_timing=True)
                ev_d1 = torch.cuda.Event(enable_timing=True)
                ev_d0.record()
                for _ in range(eff_iters):
                    if is_elastic:
                        last_rx, _, _, _, _ = ep_buf.dispatch(
                            x, topk_idx=None, topk_weights=None, handle=handle, num_sms=16, do_cpu_sync=False
                        )
                    else:
                        last_rx, _, _, _, _, _ = ep_buf.dispatch(x, handle=handle)
                ev_d1.record()
                torch.cuda.synchronize(device)
                d_local_ms = float(ev_d0.elapsed_time(ev_d1)) / float(eff_iters)

                dist.barrier(device_ids=[local_rank])
                torch.cuda.synchronize(device)

                # Time Combine
                ev_c0 = torch.cuda.Event(enable_timing=True)
                ev_c1 = torch.cuda.Event(enable_timing=True)
                ev_c0.record()
                for _ in range(eff_iters):
                    if is_elastic:
                        _cx, _, _ = ep_buf.combine(last_rx, handle=handle, topk_weights=recv_w, num_sms=16)
                    else:
                        _cx, _, _ = ep_buf.combine(last_rx, handle=handle, topk_weights=recv_w)
                ev_c1.record()
                torch.cuda.synchronize(device)
                c_local_ms = float(ev_c0.elapsed_time(ev_c1)) / float(eff_iters)

                t_vec = torch.tensor([d_local_ms, c_local_ms], dtype=torch.float64, device=device)
                dist.all_reduce(t_vec, op=dist.ReduceOp.MAX)
                disp_trials.append(float(t_vec[0].item()))
                comb_trials.append(float(t_vec[1].item()))
        finally:
            if was_gc:
                gc.enable()

        disp_ms = float(statistics.median(disp_trials))
        comb_ms = float(statistics.median(comb_trials))
        tot_ms = disp_ms + comb_ms

        # Effective bytes sent per rank on dispatch (each token sent to min(num_topk, world_size) distinct ranks)
        distinct_dests = min(num_topk, world_size)
        disp_bytes = float(num_tokens * distinct_dests * hidden_size * 2)
        disp_bw = (disp_bytes / (disp_ms * 1e-3)) / 1e9 if disp_ms > 0 else 0.0
        comb_bw = (disp_bytes / (comb_ms * 1e-3)) / 1e9 if comb_ms > 0 else 0.0
        tot_bw = ((2.0 * disp_bytes) / (tot_ms * 1e-3)) / 1e9 if tot_ms > 0 else 0.0

        results.append(
            {
                "tokens": int(num_tokens),
                "hidden": int(hidden_size),
                "topk": int(num_topk),
                "payload_mb": round(disp_bytes / (1024.0 * 1024.0), 2),
                "dispatch_ms": round(disp_ms, 4),
                "combine_ms": round(comb_ms, 4),
                "total_ms": round(tot_ms, 4),
                "disp_trials_ms": [round(v, 4) for v in disp_trials],
                "comb_trials_ms": [round(v, 4) for v in comb_trials],
                "eff_iters": int(eff_iters),
                "dispatch_bw_gbps": round(disp_bw, 2),
                "combine_bw_gbps": round(comb_bw, 2),
                "total_bw_gbps": round(tot_bw, 2),
            }
        )
        del x, topk_idx, topk_w, recv_x, recv_idx, recv_w, handle, comb_x, last_rx
    torch.cuda.empty_cache()
    return results


def print_single_report(data: Dict[str, Any]) -> None:
    mode = data["mode"].upper()
    ws = data["world_size"]
    nodes = data["num_nodes"]
    lws = data["local_world_size"]
    print(f"\n{'=' * 92}", flush=True)
    print(
        f"=== [{mode}] world_size={ws} ({nodes}x{lws}) | GPU={data['gpu_name']} | "
        f"DeepEP={data.get('deepep_mode', 'skipped')} ===",
        flush=True,
    )
    print(f"  Loaded NCCL Libs  : {data['env']['nccl_libs']}", flush=True)
    print(f"  Loaded VComm Libs : {data['env']['vcomm_libs']}", flush=True)
    print(f"{'-' * 92}", flush=True)
    print("  [NCCL AllReduce (BF16, WORLD)]", flush=True)
    print(f"  {'MsgSize':>10} | {'Avg(ms)':>10} | {'AlgBW(GB/s)':>12} | {'BusBW(GB/s)':>12}", flush=True)
    for r in data["nccl_allreduce"]:
        print(
            f"  {r['size_mb']:>7.1f} MB | {r['avg_ms']:>10.4f} | {r['algbw_gbps']:>12.2f} | {r['busbw_gbps']:>12.2f}",
            flush=True,
        )
    if data.get("deepep"):
        print(f"{'-' * 92}", flush=True)
        print(
            f"  [DeepEP V1 Dispatch+Combine (BF16, H={data['deepep'][0]['hidden']}, "
            f"Top-{data['deepep'][0]['topk']}, mode={data['deepep_mode']})]",
            flush=True,
        )
        print(
            f"  {'Tokens':>8} | {'Payload':>9} | {'Disp(ms)':>9} | {'Comb(ms)':>9} | "
            f"{'Tot(ms)':>9} | {'DispBW':>9} | {'CombBW':>9}",
            flush=True,
        )
        for r in data["deepep"]:
            print(
                f"  {r['tokens']:>8d} | {r['payload_mb']:>6.1f} MB | {r['dispatch_ms']:>9.4f} | "
                f"{r['combine_ms']:>9.4f} | {r['total_ms']:>9.4f} | "
                f"{r['dispatch_bw_gbps']:>6.2f} GB | {r['combine_bw_gbps']:>6.2f} GB",
                flush=True,
            )
    if data.get("vcomm_offload"):
        vo = data["vcomm_offload"]
        print(f"{'-' * 92}", flush=True)
        print(
            f"  [VComm Offload->Onload Cycle] "
            f"Offload={vo['total_offload_ms']:.2f} ms (NCCL {vo['nccl_offload_ms']:.2f} + EP {vo['ep_offload_ms']:.2f}) | "
            f"Onload={vo['total_onload_ms']:.2f} ms (NCCL {vo['nccl_onload_ms']:.2f} + EP {vo['ep_onload_ms']:.2f}) | "
            f"HBM {vo['hbm_before_mb']:.0f}->{vo['hbm_sleep_mb']:.0f} MB (-{vo['reclaimed_mb']:.0f} MB)",
            flush=True,
        )
    print(f"{'=' * 92}\n", flush=True)


def compare_reports(native_path: str, vcomm_path: str, out_csv: Optional[str] = None) -> None:
    nat = json.loads(Path(native_path).read_text(encoding="utf-8"))
    vc = json.loads(Path(vcomm_path).read_text(encoding="utf-8"))

    ws = vc["world_size"]
    nodes = vc["num_nodes"]
    lws = vc["local_world_size"]
    print(f"\n{'=' * 116}")
    print(
        f"=== [SUMMARY] Native vs VComm Performance Comparison | world_size={ws} ({nodes}x{lws}) | "
        f"GPU={vc['gpu_name']} ==="
    )
    print(f"  Native NCCL Lib : {nat['env']['nccl_libs']}")
    print(f"  VComm  NCCL Lib : {vc['env']['nccl_libs']}")
    print(f"{'-' * 116}")
    print("  1) NCCL AllReduce (BF16, WORLD)")
    print(
        f"  {'MsgSize':>9} | {'Native(ms)':>10} | {'Nat BusBW':>10} | "
        f"{'VComm(ms)':>10} | {'VC BusBW':>10} | {'Delta':>8} | "
        f"{'PostRes(ms)':>11} | {'PR BusBW':>10} | {'PR Delta':>8}"
    )

    csv_rows: List[str] = [
        "category,point,native_ms,native_bw_gbps,vcomm_ms,vcomm_bw_gbps,vcomm_overhead_pct,"
        "vcomm_post_resume_ms,vcomm_post_resume_bw_gbps,post_resume_overhead_pct"
    ]

    vc_post_nccl = {r["size_mb"]: r for r in vc.get("nccl_allreduce_post_resume", [])}
    vc_nccl = {r["size_mb"]: r for r in vc["nccl_allreduce"]}
    for nr in nat["nccl_allreduce"]:
        sz = nr["size_mb"]
        vr = vc_nccl.get(sz)
        pr = vc_post_nccl.get(sz)
        if not vr:
            continue
        delta = (vr["avg_ms"] - nr["avg_ms"]) / nr["avg_ms"] * 100.0 if nr["avg_ms"] > 0 else 0.0
        if pr:
            pr_delta = (pr["avg_ms"] - nr["avg_ms"]) / nr["avg_ms"] * 100.0 if nr["avg_ms"] > 0 else 0.0
            pr_ms_s = f"{pr['avg_ms']:>11.4f}"
            pr_bw_s = f"{pr['busbw_gbps']:>7.2f} GB"
            pr_d_s = f"{pr_delta:>+7.2f}%"
            csv_rows.append(
                f"nccl_allreduce,{sz}MB,{nr['avg_ms']:.4f},{nr['busbw_gbps']:.2f},"
                f"{vr['avg_ms']:.4f},{vr['busbw_gbps']:.2f},{delta:.2f},"
                f"{pr['avg_ms']:.4f},{pr['busbw_gbps']:.2f},{pr_delta:.2f}"
            )
        else:
            pr_ms_s = f"{'N/A':>11}"
            pr_bw_s = f"{'N/A':>10}"
            pr_d_s = f"{'N/A':>8}"
            csv_rows.append(
                f"nccl_allreduce,{sz}MB,{nr['avg_ms']:.4f},{nr['busbw_gbps']:.2f},"
                f"{vr['avg_ms']:.4f},{vr['busbw_gbps']:.2f},{delta:.2f},,,"
            )
        print(
            f"  {sz:>6.1f} MB | {nr['avg_ms']:>10.4f} | {nr['busbw_gbps']:>7.2f} GB | "
            f"{vr['avg_ms']:>10.4f} | {vr['busbw_gbps']:>7.2f} GB | {delta:>+7.2f}% | "
            f"{pr_ms_s} | {pr_bw_s} | {pr_d_s}"
        )

    if nat.get("deepep") and vc.get("deepep"):
        print(f"{'-' * 116}")
        print(f"  2) DeepEP V1 Dispatch+Combine (BF16, mode={vc.get('deepep_mode', 'n/a')})")
        print(
            f"  {'Tokens':>9} | {'Native(ms)':>10} | {'Nat TotBW':>10} | "
            f"{'VComm(ms)':>10} | {'VC TotBW':>10} | {'Delta':>8} | "
            f"{'PostRes(ms)':>11} | {'PR TotBW':>10} | {'PR Delta':>8}"
        )
        vc_ep = {r["tokens"]: r for r in vc["deepep"]}
        vc_post_ep = {r["tokens"]: r for r in vc.get("deepep_post_resume", [])}
        for nr in nat["deepep"]:
            tok = nr["tokens"]
            vr = vc_ep.get(tok)
            pr = vc_post_ep.get(tok)
            if not vr:
                continue
            delta = (vr["total_ms"] - nr["total_ms"]) / nr["total_ms"] * 100.0 if nr["total_ms"] > 0 else 0.0
            if pr:
                pr_delta = (pr["total_ms"] - nr["total_ms"]) / nr["total_ms"] * 100.0 if nr["total_ms"] > 0 else 0.0
                pr_ms_s = f"{pr['total_ms']:>11.4f}"
                pr_bw_s = f"{pr['total_bw_gbps']:>7.2f} GB"
                pr_d_s = f"{pr_delta:>+7.2f}%"
                csv_rows.append(
                    f"deepep_disp_comb,{tok}tok,{nr['total_ms']:.4f},{nr['total_bw_gbps']:.2f},"
                    f"{vr['total_ms']:.4f},{vr['total_bw_gbps']:.2f},{delta:.2f},"
                    f"{pr['total_ms']:.4f},{pr['total_bw_gbps']:.2f},{pr_delta:.2f}"
                )
            else:
                pr_ms_s = f"{'N/A':>11}"
                pr_bw_s = f"{'N/A':>10}"
                pr_d_s = f"{'N/A':>8}"
                csv_rows.append(
                    f"deepep_disp_comb,{tok}tok,{nr['total_ms']:.4f},{nr['total_bw_gbps']:.2f},"
                    f"{vr['total_ms']:.4f},{vr['total_bw_gbps']:.2f},{delta:.2f},,,"
                )
            print(
                f"  {tok:>5d} tok | {nr['total_ms']:>10.4f} | {nr['total_bw_gbps']:>7.2f} GB | "
                f"{vr['total_ms']:>10.4f} | {vr['total_bw_gbps']:>7.2f} GB | {delta:>+7.2f}% | "
                f"{pr_ms_s} | {pr_bw_s} | {pr_d_s}"
            )

    if vc.get("vcomm_offload"):
        vo = vc["vcomm_offload"]
        print(f"{'-' * 116}")
        print(
            f"  3) VComm Offload/Onload & HBM Reclamation:\n"
            f"     Offload: {vo['total_offload_ms']:.2f} ms (NCCL {vo['nccl_offload_ms']:.2f} ms + DeepEP {vo['ep_offload_ms']:.2f} ms) | "
            f"Onload: {vo['total_onload_ms']:.2f} ms (NCCL {vo['nccl_onload_ms']:.2f} ms + DeepEP {vo['ep_onload_ms']:.2f} ms)\n"
            f"     HBM: {vo['hbm_before_mb']:.1f} MB -> {vo['hbm_sleep_mb']:.1f} MB "
            f"(Reclaimed {vo['reclaimed_mb']:.1f} MB/GPU) | "
            f"RKeyInvariant={vo['rkey_invariant']} | VAInvariant={vo['va_invariant']}"
        )
    print(f"{'=' * 116}\n")

    if out_csv:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
        print(f"[Saved CSV] {p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Native vs VComm for NCCL AllReduce & DeepEP")
    parser.add_argument("--mode", choices=["native", "vcomm"], default="native")
    parser.add_argument("--sizes-mb", type=str, default="1,8,32,128,512", help="Comma-separated NCCL AllReduce sizes in MB")
    parser.add_argument("--ep-tokens", type=str, default="512,2048,4096", help="Comma-separated DeepEP token counts per rank")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--nvl-mb", type=int, default=256)
    parser.add_argument("--rdma-mb", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trials", type=int, default=5, help="Number of independent trials per point (median reported)")
    parser.add_argument("--skip-deepep", action="store_true")
    parser.add_argument("--no-offload-cycle", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--compare-json", nargs=2, metavar=("NATIVE_JSON", "VCOMM_JSON"), default=None)
    parser.add_argument("--out-csv", type=str, default="")
    args = parser.parse_args()

    if args.compare_json:
        compare_reports(args.compare_json[0], args.compare_json[1], args.out_csv or None)
        return

    sizes_mb = [float(x.strip()) for x in args.sizes_mb.split(",") if x.strip()]
    ep_tokens = [int(x.strip()) for x in args.ep_tokens.split(",") if x.strip()]

    # Install DeepEP hook BEFORE importing deep_ep ONLY in vcomm mode
    if args.mode == "vcomm":
        repo_py = str(Path(__file__).resolve().parents[1] / "python")
        if repo_py not in sys.path:
            sys.path.insert(0, repo_py)
        from vcomm.deepep_hook import enable_deepep_hook

        enable_deepep_hook()

    import torch
    import torch.distributed as dist

    raw_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_rank = raw_local_rank % max(1, torch.cuda.device_count())
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    faulthandler.enable()
    try:
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:
        pass

    def _stage(msg: str, timeout_s: int = 60) -> float:
        faulthandler.cancel_dump_traceback_later()
        if timeout_s > 0:
            faulthandler.dump_traceback_later(timeout_s, repeat=False)
        if rank == 0:
            print(f"[{args.mode.upper()}] {msg}", flush=True)
        return time.perf_counter()

    # Materialize WORLD NCCL communicator
    probe = torch.ones((1024,), dtype=torch.bfloat16, device=device)
    dist.all_reduce(probe)
    torch.cuda.synchronize(device)
    del probe

    # 1. Steady-state NCCL AllReduce
    t_s = _stage("Stage 1/5: NCCL AllReduce steady-state ...")
    nccl_res = bench_nccl_allreduce(
        sizes_mb, args.warmup, args.iters, args.trials, device, local_rank, world_size, rank
    )
    if rank == 0:
        print(f"[{args.mode.upper()}] Stage 1/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

    # 2. Steady-state DeepEP (auto V1 NVLink for 1-node, V1 Hybrid for N*8 GPUs, V2 Elastic for <8 GPUs/node multi-node)
    ep_buf = None
    ep_res: List[Dict[str, Any]] = []
    deepep_mode = "skipped"
    is_elastic = False
    num_experts = max(args.experts, world_size * 2)
    if num_experts % world_size != 0:
        num_experts = ((num_experts + world_size - 1) // world_size) * world_size
    topk_dtype = torch.int64

    if not args.skip_deepep:
        import deep_ep

        topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)
        align_b = 2 * 1024 * 1024
        num_nvl_bytes = ((args.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
        smem_optin = int(getattr(torch.cuda.get_device_properties(device), "shared_memory_per_block_optin", 0))
        v1_ok = smem_optin >= 196608 and (
            num_nodes == 1 or (world_size > 8 and local_world_size == 8 and world_size % 8 == 0)
        )

        if not v1_ok and hasattr(deep_ep, "ElasticBuffer"):
            is_elastic = True
            deepep_mode = "v2_elastic_rdma"
            max_tok = max(ep_tokens)
            hint_b = deep_ep.ElasticBuffer.get_buffer_size_hint(
                dist.group.WORLD,
                num_max_tokens_per_rank=max_tok,
                hidden=args.hidden,
                num_topk=args.topk,
                allow_hybrid_mode=True,
            )
            sym_bytes = max(
                ((args.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b,
                ((hint_b + align_b - 1) // align_b) * align_b,
            )
            t_s = _stage(
                f"Stage 2/5: DeepEP V2 ElasticBuffer init (mode={deepep_mode}, sym={sym_bytes // (1024 * 1024)}MB) ...",
                timeout_s=90,
            )
            ep_buf = deep_ep.ElasticBuffer(
                dist.group.WORLD,
                num_bytes=sym_bytes,
                num_max_tokens_per_rank=max_tok,
                hidden=args.hidden,
                num_topk=args.topk,
                deterministic=True,
                allow_hybrid_mode=True,
                explicitly_destroy=True,
            )
        else:
            if num_nodes > 1:
                num_rdma_bytes = ((args.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
                deepep_mode = "v1_hybrid_nvl_rdma"
            else:
                num_rdma_bytes = 0
                deepep_mode = "v1_nvl"

            t_s = _stage(
                f"Stage 2/5: DeepEP V1 Buffer init (mode={deepep_mode}, nvl={args.nvl_mb}MB, rdma={num_rdma_bytes // (1024 * 1024)}MB) ...",
                timeout_s=90,
            )
            ep_buf = deep_ep.Buffer(
                dist.group.WORLD,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=False,
                explicitly_destroy=True,
            )
        if args.mode == "vcomm":
            assert hasattr(ep_buf, "_vcomm_adapter"), "VComm mode expected hooked DeepEP buffer!"
            if rank == 0:
                print(
                    f"[{args.mode.upper()}] Stage 2/5 done ({time.perf_counter() - t_s:.2f}s) | "
                    f"ep_stats={ep_buf.vcomm_stats()}",
                    flush=True,
                )
        else:
            assert not hasattr(ep_buf, "_vcomm_adapter"), (
                "Native mode accidentally loaded VComm DeepEP hook! Ensure VCOMM_AUTOLOAD=0."
            )
            if rank == 0:
                print(f"[{args.mode.upper()}] Stage 2/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

        t_s = _stage(f"Stage 3/5: DeepEP ({deepep_mode}) Dispatch+Combine steady-state ...")
        ep_res = bench_deepep(
            ep_buf,
            ep_tokens,
            args.hidden,
            num_experts,
            args.topk,
            args.warmup,
            args.iters,
            args.trials,
            device,
            local_rank,
            world_size,
            rank,
            topk_dtype,
            is_elastic=is_elastic,
        )
        if rank == 0:
            print(f"[{args.mode.upper()}] Stage 3/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

    # 3. In VComm mode: execute 1 full Offload -> Onload cycle and re-verify steady-state performance
    vcomm_offload_info: Optional[Dict[str, Any]] = None
    nccl_post_res: List[Dict[str, Any]] = []
    ep_post_res: List[Dict[str, Any]] = []

    if args.mode == "vcomm" and not args.no_offload_cycle:
        from vcomm.rl_lifecycle import VCommColocatedManager

        vcomm_mgr = VCommColocatedManager(world_group=dist.group.WORLD, use_world_barrier=True)
        torch.cuda.synchronize(device)
        dist.barrier(device_ids=[local_rank])
        torch.cuda.synchronize(device)
        hbm_before = gpu_used_mb()

        t_s = _stage("Stage 4a/5: VComm offload_actor ...")
        off_res = vcomm_mgr.offload_actor(empty_cache=True)
        torch.cuda.synchronize(device)
        hbm_sleep = gpu_used_mb()
        if rank == 0:
            print(
                f"[{args.mode.upper()}] Stage 4a/5 done ({time.perf_counter() - t_s:.2f}s) | "
                f"HBM {hbm_before:.0f}->{hbm_sleep:.0f} MB",
                flush=True,
            )

        t_s = _stage("Stage 4b/5: VComm onload_actor ...")
        on_res = vcomm_mgr.onload_actor()
        torch.cuda.synchronize(device)
        if rank == 0:
            print(f"[{args.mode.upper()}] Stage 4b/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

        vcomm_offload_info = {
            "hbm_before_mb": round(float(off_res.get("hbm_used_before_mb", hbm_before)), 1),
            "hbm_sleep_mb": round(float(off_res.get("hbm_used_after_mb", hbm_sleep)), 1),
            "reclaimed_mb": round(float(off_res.get("hbm_reclaimed_mb", max(0.0, hbm_before - hbm_sleep))), 1),
            "total_offload_ms": round(float(off_res.get("total_ms", 0.0)), 2),
            "nccl_offload_ms": round(float(off_res.get("nccl_ms", 0.0)), 2),
            "ep_offload_ms": round(float(off_res.get("ep_ms", 0.0)), 2),
            "total_onload_ms": round(float(on_res.get("total_ms", 0.0)), 2),
            "nccl_onload_ms": round(float(on_res.get("nccl_ms", 0.0)), 2),
            "ep_onload_ms": round(float(on_res.get("ep_ms", 0.0)), 2),
            "rkey_invariant": bool(on_res.get("all_rkeys_invariant", True)),
            "va_invariant": bool(on_res.get("all_vas_invariant", True)),
        }

        t_s = _stage("Stage 5a/5: Post-Resume NCCL AllReduce ...")
        nccl_post_res = bench_nccl_allreduce(
            sizes_mb, args.warmup, args.iters, args.trials, device, local_rank, world_size, rank
        )
        if rank == 0:
            print(f"[{args.mode.upper()}] Stage 5a/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)
        if ep_buf is not None:
            t_s = _stage(f"Stage 5b/5: Post-Resume DeepEP ({deepep_mode}) Dispatch+Combine ...")
            ep_post_res = bench_deepep(
                ep_buf,
                ep_tokens,
                args.hidden,
                num_experts,
                args.topk,
                args.warmup,
                args.iters,
                args.trials,
                device,
                local_rank,
                world_size,
                rank,
                topk_dtype,
                is_elastic=is_elastic,
            )
            if rank == 0:
                print(f"[{args.mode.upper()}] Stage 5b/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

    faulthandler.cancel_dump_traceback_later()

    payload: Dict[str, Any] = {
        "mode": args.mode,
        "world_size": world_size,
        "local_world_size": local_world_size,
        "num_nodes": num_nodes,
        "gpu_name": torch.cuda.get_device_name(device),
        "deepep_mode": deepep_mode,
        "env": detect_loaded_libs(),
        "nccl_allreduce": nccl_res,
        "deepep": ep_res,
        "vcomm_offload": vcomm_offload_info,
        "nccl_allreduce_post_resume": nccl_post_res,
        "deepep_post_resume": ep_post_res,
    }

    if rank == 0:
        print_single_report(payload)
        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[Saved JSON] {out_p}", flush=True)

    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier(device_ids=[local_rank])
    torch.cuda.synchronize(device)

    # Avoid NVSHMEM IBGDA destructor hang on multi-node DeepEP teardown, while ensuring
    # all ranks finish GPU barrier and worker ranks exit before rank 0 closes TCPStore.
    if ep_buf is not None and not is_elastic and num_nodes > 1 and os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") != "1":
        try:
            store = getattr(dist.distributed_c10d, "_get_default_store", lambda: None)()
            if store is not None and world_size > 1:
                cnt = store.add("vcomm_bench_exit_ready", 1)
                if cnt == world_size:
                    store.set("vcomm_bench_exit_go", "1")
                else:
                    store.wait(["vcomm_bench_exit_go"])
                if rank != 0:
                    store.add("vcomm_bench_exit_ack", 1)
                else:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if store.add("vcomm_bench_exit_ack", 0) >= world_size - 1:
                            break
                        time.sleep(0.02)
                    time.sleep(0.1)
            elif rank == 0 and world_size > 1:
                time.sleep(0.5)
        except Exception:
            if rank == 0:
                time.sleep(0.5)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    if ep_buf is not None:
        ep_buf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
