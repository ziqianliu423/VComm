#!/usr/bin/env python3
"""
Focused Benchmark: Native NCCL & DeepEP (V1 & V2) vs VComm+NCCL & VComm+DeepEP (V1 & V2).

Measures a compact, representative set of data points:
  1. NCCL AllReduce across 5 message sizes (default: 1, 8, 32, 128, 512 MB, BF16)
     -> Avg Latency (ms), AlgBW (GB/s), BusBW (GB/s)
  2. Real DeepEP V1 (`deep_ep.Buffer`, NVSHMEM/IBGDA + NVLink IPC) AND/OR
     Real DeepEP V2 (`deep_ep.ElasticBuffer` / `EPBuffer`, NCCL GIN + Symmetric Windows)
     Dispatch + Combine across 3 token counts (default: 512, 2048, 4096 tokens/rank, H=4096, E=64, Top-4, BF16)
     -> Dispatch ms, Combine ms, Total ms, Effective BW (GB/s)
  3. In `--mode vcomm`: runs steady-state measurements, executes a full VComm Offload -> Onload cycle
     (reporting NCCL/DeepEP Offload/Onload latency + reclaimed HBM), then re-measures post-resume
     NCCL AllReduce and DeepEP performance to verify 0 post-resume degradation.

Run via `scripts/h20_32gpu/run_bench_nccl_deepep.sh`, `run_32gpu_all.sh master dataplane[_v2]`, or `torchrun`.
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
                if ("libvcomm" in path) and ("hostname_shim" not in path) and path not in vcomm_paths:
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

    # Sustained pre-warmup from large -> small sizes (~200 ms total) so GPU P0 boost clocks,
    # RoCEv2 DCQCN rate windows (especially on cold Pass 1 Native & post-idle PostRes),
    # and LL/LL128 small-message channels are equally hot right before `1.0 MB` Trial 0.
    max_req_mb = max(sizes_mb) if sizes_mb else 512.0
    pre_sizes = [p for p in (512.0, 128.0, 32.0, 8.0, 1.0) if p <= max_req_mb] or [max_req_mb]
    for pre_mb in pre_sizes:
        pre_numel = max(1, int(round(pre_mb * 1024 * 1024)) // 2)
        pre_buf = torch.zeros((pre_numel,), dtype=torch.bfloat16, device=device)
        if pre_mb >= 128.0:
            pre_iters = 28
        elif pre_mb >= 32.0:
            pre_iters = 40
        else:
            pre_iters = 120
        pre_works = [dist.all_reduce(pre_buf, op=dist.ReduceOp.SUM, async_op=True) for _ in range(pre_iters)]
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

        # Adaptive warmup & iters so small/medium messages span >= 15-20 ms per trial (immune to clock ramp & jitter)
        if mb <= 1.0:
            eff_warmup = max(warmup, 120)
            eff_iters = max(iters, 160)
        elif mb <= 8.0:
            eff_warmup = max(warmup, 60)
            eff_iters = max(iters, 100)
        elif mb <= 32.0:
            eff_warmup = max(warmup, 64)
            eff_iters = max(iters, 80)
        else:
            eff_warmup = max(warmup, 20)
            eff_iters = max(iters, 20)

        # Run GC BEFORE per-size warmup so warmup flows directly into Trial 0 with zero pause
        trial_ms_list: List[float] = []
        gc.collect()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            w_works = [dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True) for _ in range(eff_warmup)]
            w_works[-1].wait()
            torch.cuda.synchronize(device)
            for w in w_works[:-1]:
                w.wait()
            del w_works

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
        min_ms = float(min(trial_ms_list))
        algbw = (actual_bytes / (avg_ms * 1e-3)) / 1e9 if avg_ms > 0 else 0.0
        busbw = algbw * bus_factor
        min_busbw = ((actual_bytes / (min_ms * 1e-3)) / 1e9) * bus_factor if min_ms > 0 else 0.0
        results.append(
            {
                "size_mb": float(mb),
                "bytes": float(actual_bytes),
                "avg_ms": round(avg_ms, 4),
                "min_ms": round(min_ms, 4),
                "max_ms": round(max(trial_ms_list), 4),
                "trials_ms": [round(v, 4) for v in trial_ms_list],
                "eff_iters": int(eff_iters),
                "algbw_gbps": round(algbw, 2),
                "busbw_gbps": round(busbw, 2),
                "min_busbw_gbps": round(min_busbw, 2),
            }
        )
        del buf
    torch.cuda.empty_cache()
    return results


def _v2_dispatch_first(
    ep_buf: Any,
    x: Any,
    topk_idx: Any,
    topk_w: Any,
    num_experts: int,
    num_sms: int,
) -> Tuple[Any, Any, Any]:
    """Run initial DeepEP V2 (`ElasticBuffer` or V2.5+ `EPBuffer`) dispatch with layout discovery."""
    try:
        ret = ep_buf.dispatch(
            x, topk_idx=topk_idx, topk_weights=topk_w, num_experts=num_experts, num_sms=num_sms
        )
    except TypeError:
        ret = ep_buf.dispatch(x, topk_idx=topk_idx, topk_weights=topk_w, num_experts=num_experts)
    # ElasticBuffer returns 5-tuple: (recv_x, recv_topk_idx, recv_topk_weights, handle, event)
    if len(ret) == 5:
        recv_x, _recv_idx, recv_w, handle, _ = ret
    else:
        recv_x, _recv_idx, recv_w = ret[0], ret[1], ret[2]
        handle = ret[-2]
    return recv_x, recv_w, handle


def _v2_dispatch_cached(ep_buf: Any, x: Any, handle: Any, num_sms: int) -> Any:
    """Run cached-handle DeepEP V2 (`ElasticBuffer` or `EPBuffer`) dispatch in timed loops."""
    try:
        ret = ep_buf.dispatch(
            x, topk_idx=None, topk_weights=None, handle=handle, num_sms=num_sms, do_cpu_sync=False
        )
    except TypeError:
        ret = ep_buf.dispatch(x, handle=handle)
    return ret[0]


def _v2_combine_cached(ep_buf: Any, recv_x: Any, handle: Any, recv_w: Any, num_sms: int) -> Any:
    """Run cached-handle DeepEP V2 (`ElasticBuffer` or `EPBuffer`) combine in timed loops."""
    try:
        ret = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w, num_sms=num_sms)
    except TypeError:
        ret = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w)
    return ret[0]


def _v1_dispatch_cached(ep_buf: Any, x: Any, handle: Any, disp_cfg: Any = None) -> Any:
    """Run cached-handle DeepEP V1 (`Buffer`) dispatch with explicit multi-SM config."""
    if disp_cfg is not None:
        try:
            ret = ep_buf.dispatch(x, handle=handle, config=disp_cfg)
            return ret[0]
        except TypeError:
            pass
    ret = ep_buf.dispatch(x, handle=handle)
    return ret[0]


def _v1_combine_cached(ep_buf: Any, recv_x: Any, handle: Any, recv_w: Any, comb_cfg: Any = None) -> Any:
    """Run cached-handle DeepEP V1 (`Buffer`) combine with explicit multi-SM config."""
    if comb_cfg is not None:
        try:
            ret = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w, config=comb_cfg)
            return ret[0]
        except TypeError:
            pass
    ret = ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w)
    return ret[0]


def _natural_hca_sort_key(name: str) -> Tuple[Any, ...]:
    import re

    parts = re.split(r"(\d+)", name)
    return tuple(int(p) if p.isdigit() else p for p in parts)


def _query_gpu_pci_bdf(dev_idx: int) -> Optional[str]:
    import torch

    for soname in ("libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
        try:
            cudart = ctypes.CDLL(soname)
            buf = ctypes.create_string_buffer(32)
            if int(cudart.cudaDeviceGetPCIBusId(buf, 32, int(dev_idx))) == 0:
                raw = buf.value.decode("ascii", errors="ignore").strip().lower()
                if raw:
                    segs = raw.split(":")
                    if len(segs) == 3 and len(segs[0]) > 4:
                        raw = f"{int(segs[0], 16):04x}:{segs[1]}:{segs[2]}"
                    return raw
        except Exception:
            pass
    try:
        props = torch.cuda.get_device_properties(dev_idx)
        dom = int(getattr(props, "pci_domain_id", 0))
        bus = int(getattr(props, "pci_bus_id", 0))
        dev = int(getattr(props, "pci_device_id", 0))
        return f"{dom:04x}:{bus:02x}:{dev:02x}.0"
    except Exception:
        return None


def _read_sysfs_numa(sysfs_dev_path: str) -> int:
    try:
        val = int(Path(sysfs_dev_path, "numa_node").read_text(encoding="utf-8").strip())
        return val if val >= 0 else -1
    except Exception:
        return -1


def _configure_deepep_v1_rail_and_qps(
    local_rank: int,
    local_world_size: int,
    num_nodes: int,
    rank: int,
    world_size: int,
    req_v1_sms: int,
    num_experts: int,
    device: Any,
) -> Tuple[int, int, str]:
    """Bind each local GPU 1-to-1 to its PCIe-affinitized RoCEv2 NIC & multi-QP settings for DeepEP V1."""
    import torch
    import torch.distributed as dist

    sm_cnt = int(getattr(torch.cuda.get_device_properties(device), "multi_processor_count", 78))
    v1_sms = max(4, min(int(req_v1_sms), sm_cnt))
    if v1_sms % 2 != 0:
        v1_sms -= 1
    default_qps = max(v1_sms, max(1, num_experts // max(1, world_size)), 24)
    v1_qps = int(os.environ.get("EP_V1_QPS_PER_RANK", str(default_qps)))
    if v1_qps < v1_sms:
        v1_qps = v1_sms

    if num_nodes <= 1:
        return v1_sms, v1_qps, "intra-nvl"

    os.environ["NVSHMEM_IBGDA_NUM_RC_PER_PE"] = str(v1_qps)
    os.environ.setdefault("NVSHMEM_IBGDA_NIC_HANDLER", "gpu")
    os.environ.setdefault("NVSHMEM_QP_DEPTH", "1024")

    if os.environ.get("VCOMM_V1_PER_RANK_NIC", "1").strip().lower() in {"0", "false", "no", "off"}:
        return v1_sms, v1_qps, os.environ.get("NVSHMEM_HCA_LIST", "default")

    ib_root = Path("/sys/class/infiniband")
    avail_ib = {p.name for p in ib_root.iterdir()} if ib_root.is_dir() else set()

    hca_entries: List[Tuple[str, str]] = []
    seen_hcas = set()
    raw_nv_hca = os.environ.get("NVSHMEM_HCA_LIST", "").strip()
    if raw_nv_hca:
        for tok in raw_nv_hca.split(","):
            tok = tok.strip().lstrip("=^")
            if not tok:
                continue
            parts = tok.split(":")
            dev_name = parts[0].strip()
            port_s = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "1"
            if dev_name and dev_name != "mlx5_bond_0" and (not avail_ib or dev_name in avail_ib) and dev_name not in seen_hcas:
                seen_hcas.add(dev_name)
                hca_entries.append((dev_name, port_s))

    if not hca_entries:
        raw_nccl_hca = os.environ.get("NCCL_IB_HCA", "").strip()
        for tok in raw_nccl_hca.split(","):
            tok = tok.strip().lstrip("=^")
            if not tok:
                continue
            parts = tok.split(":")
            dev_name = parts[0].strip()
            port_s = parts[1].strip() if len(parts) > 1 and parts[1].strip() else "1"
            if dev_name and dev_name != "mlx5_bond_0" and (not avail_ib or dev_name in avail_ib) and dev_name not in seen_hcas:
                seen_hcas.add(dev_name)
                hca_entries.append((dev_name, port_s))

    if not hca_entries and avail_ib:
        bonds = sorted([d for d in avail_ib if d.startswith("mlx5_bond_") and d != "mlx5_bond_0"], key=_natural_hca_sort_key)
        cands = bonds if bonds else sorted([d for d in avail_ib if d != "mlx5_bond_0"], key=_natural_hca_sort_key)
        hca_entries = [(d, "1") for d in cands]

    if len(hca_entries) <= 1:
        cur_spec = f"{hca_entries[0][0]}:{hca_entries[0][1]}" if hca_entries else os.environ.get("NVSHMEM_HCA_LIST", "auto")
        return v1_sms, v1_qps, cur_spec

    nic_mode = os.environ.get("VCOMM_V1_NIC_MODE", "auto").strip().lower()
    chosen_idx = local_rank % len(hca_entries)
    topo_tag = "IDX"

    if nic_mode != "index" and len(hca_entries) >= local_world_size and local_world_size <= 16:
        gpu_realpaths: List[Optional[str]] = []
        gpu_numas: List[int] = []
        for g in range(local_world_size):
            bdf = _query_gpu_pci_bdf(g)
            sys_p = Path(f"/sys/bus/pci/devices/{bdf}") if bdf else None
            if sys_p is not None and sys_p.exists():
                rp = os.path.realpath(str(sys_p))
                gpu_realpaths.append(rp)
                gpu_numas.append(_read_sysfs_numa(rp))
            else:
                gpu_realpaths.append(None)
                gpu_numas.append(-1)

        nic_realpaths: List[Optional[str]] = []
        nic_numas: List[int] = []
        for h_name, _ in hca_entries:
            ndev = Path(f"/sys/class/infiniband/{h_name}/device")
            if ndev.exists():
                rp = os.path.realpath(str(ndev))
                nic_realpaths.append(rp)
                nic_numas.append(_read_sysfs_numa(rp))
            else:
                nic_realpaths.append(None)
                nic_numas.append(-1)

        if all(p is not None for p in gpu_realpaths) and all(p is not None for p in nic_realpaths):
            n_gpus = local_world_size
            n_nics = len(hca_entries)
            scores = [[0] * n_nics for _ in range(n_gpus)]
            tags = [["SYS"] * n_nics for _ in range(n_gpus)]
            for g in range(n_gpus):
                g_segs = (gpu_realpaths[g] or "").split("/")
                for n in range(n_nics):
                    n_segs = (nic_realpaths[n] or "").split("/")
                    lcp = 0
                    for a, b in zip(g_segs, n_segs):
                        if a == b:
                            lcp += 1
                        else:
                            break
                    same_numa = gpu_numas[g] >= 0 and gpu_numas[g] == nic_numas[n]
                    # ['', 'sys', 'devices', 'pci0000:XX', ...] -> lcp >= 5 means shared PCIe switch (PIX/PXB);
                    # lcp == 4 means shared PCIe Root Complex (PHB).
                    if lcp >= 5:
                        sc = 1000 * lcp + (50 if same_numa else 0)
                        tg = "PIX"
                    elif lcp == 4:
                        sc = 4000 + (50 if same_numa else 0)
                        tg = "PHB"
                    elif same_numa:
                        sc = 500
                        tg = "NODE"
                    else:
                        sc = 0
                        tg = "SYS"
                    scores[g][n] = sc - abs(g - n)
                    tags[g][n] = tg

            # Exact max-weight 1-to-1 bipartite assignment via DP over NIC bitmask (n_nics <= 16)
            if n_nics <= 16:
                dp = [-10**9] * (1 << n_nics)
                parent_nic = [-1] * (1 << n_nics)
                parent_mask = [-1] * (1 << n_nics)
                dp[0] = 0
                active_masks = [0]
                for g in range(n_gpus):
                    next_masks: List[int] = []
                    seen_m = set()
                    for mask in active_masks:
                        base_val = dp[mask]
                        for n in range(n_nics):
                            if not (mask & (1 << n)):
                                nm = mask | (1 << n)
                                cand_val = base_val + scores[g][n]
                                if cand_val > dp[nm]:
                                    dp[nm] = cand_val
                                    parent_nic[nm] = n
                                    parent_mask[nm] = mask
                                if nm not in seen_m:
                                    seen_m.add(nm)
                                    next_masks.append(nm)
                    active_masks = next_masks
                best_m = max(active_masks, key=lambda m: dp[m])
                assign = [0] * n_gpus
                cur_m = best_m
                for g in range(n_gpus - 1, -1, -1):
                    assign[g] = parent_nic[cur_m]
                    cur_m = parent_mask[cur_m]
                chosen_idx = assign[local_rank]
                topo_tag = tags[local_rank][chosen_idx]

    chosen_hca, chosen_port = hca_entries[chosen_idx]
    hca_spec = f"{chosen_hca}:{chosen_port}"
    os.environ["NVSHMEM_HCA_LIST"] = hca_spec
    os.environ["NVSHMEM_IB_HCA"] = hca_spec
    os.environ["NVSHMEM_ENABLE_NIC_PE_MAPPING"] = "0"

    try:
        gathered: List[Any] = [None] * world_size
        node_idx = rank // max(1, local_world_size)
        dist.all_gather_object(gathered, (node_idx, local_rank, chosen_hca, topo_tag))
        if rank == 0:
            node0_map = [
                f"G{lr}->{h}({tg})"
                for (ni, lr, h, tg) in sorted(x for x in gathered if isinstance(x, tuple) and x[0] == 0)
            ]
            print(
                f"  [DeepEP-V1 8-Rail] Node0 NIC map: {', '.join(node0_map)} | "
                f"num_sms={v1_sms}, num_qps_per_rank={v1_qps}",
                flush=True,
            )
    except Exception:
        pass

    return v1_sms, v1_qps, f"{hca_spec}({topo_tag})"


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
    num_sms: int = 16,
    v1_disp_cfg: Any = None,
    v1_comb_cfg: Any = None,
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
            recv_x, recv_w, handle = _v2_dispatch_first(
                ep_buf, x, topk_idx=topk_idx, topk_w=topk_w, num_experts=num_experts, num_sms=num_sms
            )
            comb_x = _v2_combine_cached(ep_buf, recv_x, handle=handle, recv_w=recv_w, num_sms=num_sms)
        else:
            n_rank, n_rdma, n_exp, in_rank, _ = ep_buf.get_dispatch_layout(topk_idx, num_experts)
            disp_kw: Dict[str, Any] = {
                "topk_idx": topk_idx,
                "topk_weights": topk_w,
                "num_tokens_per_rank": n_rank,
                "num_tokens_per_rdma_rank": n_rdma,
                "is_token_in_rank": in_rank,
                "num_tokens_per_expert": n_exp,
            }
            if v1_disp_cfg is not None:
                disp_kw["config"] = v1_disp_cfg
            try:
                recv_x, _recv_idx, recv_w, _, handle, _ = ep_buf.dispatch(x, **disp_kw)
            except TypeError:
                disp_kw.pop("config", None)
                recv_x, _recv_idx, recv_w, _, handle, _ = ep_buf.dispatch(x, **disp_kw)
            comb_x = _v1_combine_cached(ep_buf, recv_x, handle=handle, recv_w=recv_w, comb_cfg=v1_comb_cfg)
        torch.cuda.synchronize(device)
        assert torch.isfinite(comb_x).all(), f"DeepEP combine produced non-finite values for tokens={num_tokens}"

        eff_warmup = max(warmup, 10)
        eff_iters = max(iters, 20) if num_tokens <= 512 else max(min(iters, 20), 10)

        disp_trials: List[float] = []
        comb_trials: List[float] = []
        last_rx = recv_x

        # Run GC BEFORE per-token warmup so warmup flows directly into Trial 0 with zero pause
        gc.collect()
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for _ in range(eff_warmup):
                if is_elastic:
                    rx = _v2_dispatch_cached(ep_buf, x, handle=handle, num_sms=num_sms)
                    _cx = _v2_combine_cached(ep_buf, rx, handle=handle, recv_w=recv_w, num_sms=num_sms)
                else:
                    rx = _v1_dispatch_cached(ep_buf, x, handle=handle, disp_cfg=v1_disp_cfg)
                    _cx = _v1_combine_cached(ep_buf, rx, handle=handle, recv_w=recv_w, comb_cfg=v1_comb_cfg)
            torch.cuda.synchronize(device)

            for _ in range(num_trials):
                dist.barrier(device_ids=[local_rank])
                torch.cuda.synchronize(device)

                # Time Dispatch
                ev_d0 = torch.cuda.Event(enable_timing=True)
                ev_d1 = torch.cuda.Event(enable_timing=True)
                ev_d0.record()
                for _ in range(eff_iters):
                    if is_elastic:
                        last_rx = _v2_dispatch_cached(ep_buf, x, handle=handle, num_sms=num_sms)
                    else:
                        last_rx = _v1_dispatch_cached(ep_buf, x, handle=handle, disp_cfg=v1_disp_cfg)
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
                        _cx = _v2_combine_cached(ep_buf, last_rx, handle=handle, recv_w=recv_w, num_sms=num_sms)
                    else:
                        _cx = _v1_combine_cached(ep_buf, last_rx, handle=handle, recv_w=recv_w, comb_cfg=v1_comb_cfg)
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
        min_disp_ms = float(min(disp_trials))
        min_comb_ms = float(min(comb_trials))
        min_tot_ms = min_disp_ms + min_comb_ms

        # Effective bytes sent per rank on dispatch (each token sent to min(num_topk, world_size) distinct ranks)
        distinct_dests = min(num_topk, world_size)
        disp_bytes = float(num_tokens * distinct_dests * hidden_size * 2)
        disp_bw = (disp_bytes / (disp_ms * 1e-3)) / 1e9 if disp_ms > 0 else 0.0
        comb_bw = (disp_bytes / (comb_ms * 1e-3)) / 1e9 if comb_ms > 0 else 0.0
        tot_bw = ((2.0 * disp_bytes) / (tot_ms * 1e-3)) / 1e9 if tot_ms > 0 else 0.0
        min_tot_bw = ((2.0 * disp_bytes) / (min_tot_ms * 1e-3)) / 1e9 if min_tot_ms > 0 else 0.0

        results.append(
            {
                "tokens": int(num_tokens),
                "hidden": int(hidden_size),
                "topk": int(num_topk),
                "payload_mb": round(disp_bytes / (1024.0 * 1024.0), 2),
                "dispatch_ms": round(disp_ms, 4),
                "combine_ms": round(comb_ms, 4),
                "total_ms": round(tot_ms, 4),
                "min_dispatch_ms": round(min_disp_ms, 4),
                "min_combine_ms": round(min_comb_ms, 4),
                "min_total_ms": round(min_tot_ms, 4),
                "disp_trials_ms": [round(v, 4) for v in disp_trials],
                "comb_trials_ms": [round(v, 4) for v in comb_trials],
                "eff_iters": int(eff_iters),
                "dispatch_bw_gbps": round(disp_bw, 2),
                "combine_bw_gbps": round(comb_bw, 2),
                "total_bw_gbps": round(tot_bw, 2),
                "min_total_bw_gbps": round(min_tot_bw, 2),
            }
        )
        del x, topk_idx, topk_w, recv_x, recv_w, handle, comb_x, last_rx
    torch.cuda.empty_cache()
    return results


def _is_v2_mode(mode_str: Optional[str]) -> bool:
    return str(mode_str or "").startswith("v2_")


def _normalize_backend_arg(raw: str) -> str:
    s = (raw or "auto").strip().lower()
    if s in {"v2", "elastic", "epbuffer", "v2_elastic", "v2_nccl_gin", "gin"}:
        return "v2"
    if s in {"v1", "v1_hybrid", "v1_nvl", "v1_nvshmem", "buffer"}:
        return "v1"
    return "auto"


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
    if data.get("nccl_allreduce"):
        print(f"{'-' * 92}", flush=True)
        print("  [NCCL AllReduce (BF16, WORLD)]", flush=True)
        print(f"  {'MsgSize':>10} | {'Avg(ms)':>10} | {'AlgBW(GB/s)':>12} | {'BusBW(GB/s)':>12}", flush=True)
        for r in data["nccl_allreduce"]:
            print(
                f"  {r['size_mb']:>7.1f} MB | {r['avg_ms']:>10.4f} | {r['algbw_gbps']:>12.2f} | {r['busbw_gbps']:>12.2f}",
                flush=True,
            )
    if data.get("deepep"):
        ep_ver = "V2" if _is_v2_mode(data.get("deepep_mode")) else "V1"
        print(f"{'-' * 92}", flush=True)
        print(
            f"  [DeepEP {ep_ver} Dispatch+Combine (BF16, H={data['deepep'][0]['hidden']}, "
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


def compare_reports(
    native_path: str,
    vcomm_path: str,
    out_csv: Optional[str] = None,
    out_trials_json: Optional[str] = None,
    native_v2_path: Optional[str] = None,
    vcomm_v2_path: Optional[str] = None,
    out_v2_csv: Optional[str] = None,
) -> None:
    nat = json.loads(Path(native_path).read_text(encoding="utf-8"))
    vc = json.loads(Path(vcomm_path).read_text(encoding="utf-8"))
    nat_v2: Optional[Dict[str, Any]] = None
    vc_v2: Optional[Dict[str, Any]] = None
    if native_v2_path and vcomm_v2_path and Path(native_v2_path).is_file() and Path(vcomm_v2_path).is_file():
        nat_v2 = json.loads(Path(native_v2_path).read_text(encoding="utf-8"))
        vc_v2 = json.loads(Path(vcomm_v2_path).read_text(encoding="utf-8"))

    ws = vc["world_size"]
    nodes = vc["num_nodes"]
    lws = vc["local_world_size"]
    bus_factor = 2.0 * (ws - 1) / float(ws) if ws > 1 else 1.0

    def _nccl_min_ms(r: Dict[str, Any]) -> float:
        ts = r.get("trials_ms")
        if ts:
            return float(min(ts))
        return float(r.get("min_ms", r["avg_ms"]))

    def _nccl_min_bw(r: Dict[str, Any]) -> float:
        ms = _nccl_min_ms(r)
        b = float(r.get("bytes", r["size_mb"] * 1024.0 * 1024.0))
        return ((b / (ms * 1e-3)) / 1e9) * bus_factor if ms > 0 else 0.0

    def _ep_min_tot_ms(r: Dict[str, Any]) -> float:
        dt = r.get("disp_trials_ms")
        ct = r.get("comb_trials_ms")
        if dt and ct:
            return float(min(dt)) + float(min(ct))
        return float(r.get("min_total_ms", r["total_ms"]))

    def _ep_min_tot_bw(r: Dict[str, Any]) -> float:
        ms = _ep_min_tot_ms(r)
        disp_bytes = float(r["payload_mb"]) * 1024.0 * 1024.0
        return ((2.0 * disp_bytes) / (ms * 1e-3)) / 1e9 if ms > 0 else 0.0

    num_trials_detected = 1
    if nat.get("nccl_allreduce") and nat["nccl_allreduce"][0].get("trials_ms"):
        num_trials_detected = len(nat["nccl_allreduce"][0]["trials_ms"])
    elif nat.get("deepep") and nat["deepep"][0].get("disp_trials_ms"):
        num_trials_detected = len(nat["deepep"][0]["disp_trials_ms"])
    elif nat_v2 and nat_v2.get("deepep") and nat_v2["deepep"][0].get("disp_trials_ms"):
        num_trials_detected = len(nat_v2["deepep"][0]["disp_trials_ms"])

    csv_header = (
        "category,point,native_ms,native_bw_gbps,vcomm_ms,vcomm_bw_gbps,vcomm_overhead_pct,"
        "vcomm_post_resume_ms,vcomm_post_resume_bw_gbps,post_resume_overhead_pct,"
        "native_min_ms,native_min_bw_gbps,vcomm_min_ms,vcomm_min_bw_gbps,vcomm_min_overhead_pct,"
        "post_resume_min_ms,post_resume_min_bw_gbps,post_resume_min_overhead_pct"
    )
    csv_rows: List[str] = [csv_header]
    v2_only_csv_rows: List[str] = [csv_header]
    latex_nccl_rows: List[str] = []
    latex_v1_rows: List[str] = []
    latex_v2_rows: List[str] = []

    def _emit_ep_median_and_collect(
        sec_idx: int,
        ep_ver_lbl: str,
        csv_cat: str,
        nat_doc: Dict[str, Any],
        vc_doc: Dict[str, Any],
        extra_csv_sink: Optional[List[str]] = None,
        latex_sink: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        out_trials: List[Dict[str, Any]] = []
        if not (nat_doc.get("deepep") and vc_doc.get("deepep")):
            return out_trials
        print(f"{'-' * 116}")
        print(
            f"  {sec_idx}) DeepEP {ep_ver_lbl} Dispatch+Combine "
            f"(BF16, mode={vc_doc.get('deepep_mode', 'n/a')}) — Median"
        )
        print(
            f"  {'Tokens':>9} | {'Native(ms)':>10} | {'Nat TotBW':>10} | "
            f"{'VComm(ms)':>10} | {'VC TotBW':>10} | {'Delta':>8} | "
            f"{'PostRes(ms)':>11} | {'PR TotBW':>10} | {'PR Delta':>8}"
        )
        vc_ep = {r["tokens"]: r for r in vc_doc["deepep"]}
        vc_post_ep = {r["tokens"]: r for r in vc_doc.get("deepep_post_resume", [])}
        for nr in nat_doc["deepep"]:
            tok = nr["tokens"]
            vr = vc_ep.get(tok)
            pr = vc_post_ep.get(tok)
            if not vr:
                continue
            delta = (vr["total_ms"] - nr["total_ms"]) / nr["total_ms"] * 100.0 if nr["total_ms"] > 0 else 0.0
            n_min, n_min_bw = _ep_min_tot_ms(nr), _ep_min_tot_bw(nr)
            v_min, v_min_bw = _ep_min_tot_ms(vr), _ep_min_tot_bw(vr)
            v_min_d = (v_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
            out_trials.append(
                {
                    "tokens": int(tok),
                    "payload_mb": int(round(nr["payload_mb"])),
                    "native_disp_trials_ms": nr.get("disp_trials_ms", [nr["dispatch_ms"]]),
                    "native_comb_trials_ms": nr.get("comb_trials_ms", [nr["combine_ms"]]),
                    "vcomm_steady_disp_trials_ms": vr.get("disp_trials_ms", [vr["dispatch_ms"]]),
                    "vcomm_steady_comb_trials_ms": vr.get("comb_trials_ms", [vr["combine_ms"]]),
                    "vcomm_post_resume_disp_trials_ms": pr.get("disp_trials_ms", [pr["dispatch_ms"]]) if pr else [],
                    "vcomm_post_resume_comb_trials_ms": pr.get("comb_trials_ms", [pr["combine_ms"]]) if pr else [],
                }
            )
            if pr:
                pr_delta = (pr["total_ms"] - nr["total_ms"]) / nr["total_ms"] * 100.0 if nr["total_ms"] > 0 else 0.0
                p_min, p_min_bw = _ep_min_tot_ms(pr), _ep_min_tot_bw(pr)
                p_min_d = (p_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
                pr_ms_s = f"{pr['total_ms']:>11.4f}"
                pr_bw_s = f"{pr['total_bw_gbps']:>7.2f} GB"
                pr_d_s = f"{pr_delta:>+7.2f}%"
                row_s = (
                    f"{csv_cat},{tok}tok,{nr['total_ms']:.4f},{nr['total_bw_gbps']:.2f},"
                    f"{vr['total_ms']:.4f},{vr['total_bw_gbps']:.2f},{delta:.2f},"
                    f"{pr['total_ms']:.4f},{pr['total_bw_gbps']:.2f},{pr_delta:.2f},"
                    f"{n_min:.4f},{n_min_bw:.2f},{v_min:.4f},{v_min_bw:.2f},{v_min_d:.2f},"
                    f"{p_min:.4f},{p_min_bw:.2f},{p_min_d:.2f}"
                )
                if latex_sink is not None:
                    vs_sign = "$+$" if v_min_d >= 0 else "$-$"
                    pr_sign = "$+$" if p_min_d >= 0 else "$-$"
                    latex_sink.append(
                        f"    {tok}\\,tok/rank & {n_min:.2f} & "
                        f"{v_min:.2f} {{\\scriptsize ({vs_sign}{abs(v_min_d):.1f}\\%)}} & "
                        f"{p_min:.2f} {{\\scriptsize ({pr_sign}{abs(p_min_d):.1f}\\%)}} \\\\"
                    )
            else:
                pr_ms_s = f"{'N/A':>11}"
                pr_bw_s = f"{'N/A':>10}"
                pr_d_s = f"{'N/A':>8}"
                row_s = (
                    f"{csv_cat},{tok}tok,{nr['total_ms']:.4f},{nr['total_bw_gbps']:.2f},"
                    f"{vr['total_ms']:.4f},{vr['total_bw_gbps']:.2f},{delta:.2f},,,,"
                    f"{n_min:.4f},{n_min_bw:.2f},{v_min:.4f},{v_min_bw:.2f},{v_min_d:.2f},,,"
                )
            csv_rows.append(row_s)
            if extra_csv_sink is not None:
                extra_csv_sink.append(row_s)
            print(
                f"  {tok:>5d} tok | {nr['total_ms']:>10.4f} | {nr['total_bw_gbps']:>7.2f} GB | "
                f"{vr['total_ms']:>10.4f} | {vr['total_bw_gbps']:>7.2f} GB | {delta:>+7.2f}% | "
                f"{pr_ms_s} | {pr_bw_s} | {pr_d_s}"
            )
        return out_trials

    def _emit_ep_best_floor(sec_idx: int, ep_ver_lbl: str, nat_doc: Dict[str, Any], vc_doc: Dict[str, Any]) -> None:
        if not (nat_doc.get("deepep") and vc_doc.get("deepep")):
            return
        print(f"{'-' * 116}")
        print(
            f"  {sec_idx}) DeepEP {ep_ver_lbl} Dispatch+Combine "
            f"(BF16, mode={vc_doc.get('deepep_mode', 'n/a')}) — Best-of-N Uncongested"
        )
        print(
            f"  {'Tokens':>9} | {'Native(ms)':>10} | {'Nat TotBW':>10} | "
            f"{'VComm(ms)':>10} | {'VC TotBW':>10} | {'Delta':>8} | "
            f"{'PostRes(ms)':>11} | {'PR TotBW':>10} | {'PR Delta':>8}"
        )
        vc_ep = {r["tokens"]: r for r in vc_doc["deepep"]}
        vc_post_ep = {r["tokens"]: r for r in vc_doc.get("deepep_post_resume", [])}
        for nr in nat_doc["deepep"]:
            tok = nr["tokens"]
            vr = vc_ep.get(tok)
            pr = vc_post_ep.get(tok)
            if not vr:
                continue
            n_min, n_bw = _ep_min_tot_ms(nr), _ep_min_tot_bw(nr)
            v_min, v_bw = _ep_min_tot_ms(vr), _ep_min_tot_bw(vr)
            vd = (v_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
            if pr:
                p_min, p_bw = _ep_min_tot_ms(pr), _ep_min_tot_bw(pr)
                pd = (p_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
                p_ms_s, p_bw_s, p_d_s = f"{p_min:>11.4f}", f"{p_bw:>7.2f} GB", f"{pd:>+7.2f}%"
            else:
                p_ms_s, p_bw_s, p_d_s = f"{'N/A':>11}", f"{'N/A':>10}", f"{'N/A':>8}"
            print(
                f"  {tok:>5d} tok | {n_min:>10.4f} | {n_bw:>7.2f} GB | "
                f"{v_min:>10.4f} | {v_bw:>7.2f} GB | {vd:>+7.2f}% | "
                f"{p_ms_s} | {p_bw_s} | {p_d_s}"
            )

    def _print_offload_summary(title: str, vo: Dict[str, Any]) -> None:
        ep_bd = ""
        if vo.get("ep_onload_local_ms", 0.0) > 0.0 or vo.get("ep_onload_peers_ms", 0.0) > 0.0:
            ep_bd = (
                f" [local {vo.get('ep_onload_local_ms', 0.0):.1f} + "
                f"b1 {vo.get('ep_onload_barrier1_ms', 0.0):.1f} + "
                f"peers {vo.get('ep_onload_peers_ms', 0.0):.1f} ms]"
            )
        print(
            f"  {title}:\n"
            f"     Offload: {vo['total_offload_ms']:.2f} ms (NCCL {vo['nccl_offload_ms']:.2f} ms + DeepEP {vo['ep_offload_ms']:.2f} ms) | "
            f"Onload: {vo['total_onload_ms']:.2f} ms (NCCL {vo['nccl_onload_ms']:.2f} ms + DeepEP {vo['ep_onload_ms']:.2f} ms{ep_bd})\n"
            f"     HBM: {vo['hbm_before_mb']:.1f} MB -> {vo['hbm_sleep_mb']:.1f} MB "
            f"(Reclaimed {vo['reclaimed_mb']:.1f} MB/GPU) | "
            f"RKeyInvariant={vo['rkey_invariant']} | VAInvariant={vo['va_invariant']}"
        )

    print(f"\n{'=' * 116}")
    print(
        f"=== [SUMMARY - MEDIAN ({num_trials_detected} trials)] Native vs VComm | world_size={ws} ({nodes}x{lws}) | "
        f"GPU={vc['gpu_name']} ==="
    )
    print(f"  Native NCCL Lib : {nat['env']['nccl_libs']}")
    print(f"  VComm  NCCL Lib : {vc['env']['nccl_libs']}")

    vc_post_nccl = {r["size_mb"]: r for r in vc.get("nccl_allreduce_post_resume", [])}
    vc_nccl = {r["size_mb"]: r for r in vc.get("nccl_allreduce", [])}
    trials_nccl_out: List[Dict[str, Any]] = []
    sec_num = 1

    if nat.get("nccl_allreduce") and vc.get("nccl_allreduce"):
        print(f"{'-' * 116}")
        print(f"  {sec_num}) NCCL AllReduce (BF16, WORLD) — Median")
        sec_num += 1
        print(
            f"  {'MsgSize':>9} | {'Native(ms)':>10} | {'Nat BusBW':>10} | "
            f"{'VComm(ms)':>10} | {'VC BusBW':>10} | {'Delta':>8} | "
            f"{'PostRes(ms)':>11} | {'PR BusBW':>10} | {'PR Delta':>8}"
        )
        for nr in nat["nccl_allreduce"]:
            sz = nr["size_mb"]
            vr = vc_nccl.get(sz)
            pr = vc_post_nccl.get(sz)
            if not vr:
                continue
            delta = (vr["avg_ms"] - nr["avg_ms"]) / nr["avg_ms"] * 100.0 if nr["avg_ms"] > 0 else 0.0
            n_min, n_min_bw = _nccl_min_ms(nr), _nccl_min_bw(nr)
            v_min, v_min_bw = _nccl_min_ms(vr), _nccl_min_bw(vr)
            v_min_d = (v_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
            trials_nccl_out.append(
                {
                    "size_mb": float(sz),
                    "native_trials_ms": nr.get("trials_ms", [nr["avg_ms"]]),
                    "vcomm_steady_trials_ms": vr.get("trials_ms", [vr["avg_ms"]]),
                    "vcomm_post_resume_trials_ms": pr.get("trials_ms", [pr["avg_ms"]]) if pr else [],
                }
            )
            if pr:
                pr_delta = (pr["avg_ms"] - nr["avg_ms"]) / nr["avg_ms"] * 100.0 if nr["avg_ms"] > 0 else 0.0
                p_min, p_min_bw = _nccl_min_ms(pr), _nccl_min_bw(pr)
                p_min_d = (p_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
                pr_ms_s = f"{pr['avg_ms']:>11.4f}"
                pr_bw_s = f"{pr['busbw_gbps']:>7.2f} GB"
                pr_d_s = f"{pr_delta:>+7.2f}%"
                csv_rows.append(
                    f"nccl_allreduce,{sz}MB,{nr['avg_ms']:.4f},{nr['busbw_gbps']:.2f},"
                    f"{vr['avg_ms']:.4f},{vr['busbw_gbps']:.2f},{delta:.2f},"
                    f"{pr['avg_ms']:.4f},{pr['busbw_gbps']:.2f},{pr_delta:.2f},"
                    f"{n_min:.4f},{n_min_bw:.2f},{v_min:.4f},{v_min_bw:.2f},{v_min_d:.2f},"
                    f"{p_min:.4f},{p_min_bw:.2f},{p_min_d:.2f}"
                )
                bw_vs_pct = (v_min_bw - n_min_bw) / n_min_bw * 100.0 if n_min_bw > 0 else 0.0
                bw_pr_pct = (p_min_bw - n_min_bw) / n_min_bw * 100.0 if n_min_bw > 0 else 0.0
                vs_s = "$+$" if bw_vs_pct >= 0 else "$-$"
                pr_s = "$+$" if bw_pr_pct >= 0 else "$-$"
                sz_lbl = f"{int(sz)}" if float(sz).is_integer() else f"{sz}"
                latex_nccl_rows.append(
                    f"    {sz_lbl}\\,MB & {n_min_bw:.2f} & "
                    f"{v_min_bw:.2f} {{\\scriptsize ({vs_s}{abs(bw_vs_pct):.1f}\\%)}} & "
                    f"{p_min_bw:.2f} {{\\scriptsize ({pr_s}{abs(bw_pr_pct):.1f}\\%)}} \\\\"
                )
            else:
                pr_ms_s = f"{'N/A':>11}"
                pr_bw_s = f"{'N/A':>10}"
                pr_d_s = f"{'N/A':>8}"
                csv_rows.append(
                    f"nccl_allreduce,{sz}MB,{nr['avg_ms']:.4f},{nr['busbw_gbps']:.2f},"
                    f"{vr['avg_ms']:.4f},{vr['busbw_gbps']:.2f},{delta:.2f},,,,"
                    f"{n_min:.4f},{n_min_bw:.2f},{v_min:.4f},{v_min_bw:.2f},{v_min_d:.2f},,,"
                )
            print(
                f"  {sz:>6.1f} MB | {nr['avg_ms']:>10.4f} | {nr['busbw_gbps']:>7.2f} GB | "
                f"{vr['avg_ms']:>10.4f} | {vr['busbw_gbps']:>7.2f} GB | {delta:>+7.2f}% | "
                f"{pr_ms_s} | {pr_bw_s} | {pr_d_s}"
            )

    primary_is_v2 = _is_v2_mode(vc.get("deepep_mode"))
    primary_lbl = "V2" if primary_is_v2 else "V1"
    primary_cat = "deepep_v2_disp_comb" if primary_is_v2 else "deepep_disp_comb"
    trials_ep_out = _emit_ep_median_and_collect(
        sec_num,
        primary_lbl,
        primary_cat,
        nat,
        vc,
        extra_csv_sink=v2_only_csv_rows if primary_is_v2 else None,
        latex_sink=latex_v2_rows if primary_is_v2 else latex_v1_rows,
    )
    if trials_ep_out:
        sec_num += 1

    trials_ep_v2_out: List[Dict[str, Any]] = []
    if nat_v2 is not None and vc_v2 is not None and not primary_is_v2:
        trials_ep_v2_out = _emit_ep_median_and_collect(
            sec_num,
            "V2",
            "deepep_v2_disp_comb",
            nat_v2,
            vc_v2,
            extra_csv_sink=v2_only_csv_rows,
            latex_sink=latex_v2_rows,
        )
        if trials_ep_v2_out:
            sec_num += 1

    # Also print Symmetric Best-of-N (Uncongested Fabric Floor) table for multi-tenant RoCEv2 clarity
    print(f"{'=' * 116}")
    print(
        f"=== [SUMMARY - BEST-OF-{num_trials_detected} UNCONGESTED FLOOR (Symmetric)] "
        f"world_size={ws} ({nodes}x{lws}) | GPU={vc['gpu_name']} ==="
    )
    b_sec = 1
    if nat.get("nccl_allreduce") and vc.get("nccl_allreduce"):
        print(f"  {b_sec}) NCCL AllReduce (BF16, WORLD) — Best-of-N Uncongested")
        b_sec += 1
        print(
            f"  {'MsgSize':>9} | {'Native(ms)':>10} | {'Nat BusBW':>10} | "
            f"{'VComm(ms)':>10} | {'VC BusBW':>10} | {'Delta':>8} | "
            f"{'PostRes(ms)':>11} | {'PR BusBW':>10} | {'PR Delta':>8}"
        )
        for nr in nat["nccl_allreduce"]:
            sz = nr["size_mb"]
            vr = vc_nccl.get(sz)
            pr = vc_post_nccl.get(sz)
            if not vr:
                continue
            n_min, n_bw = _nccl_min_ms(nr), _nccl_min_bw(nr)
            v_min, v_bw = _nccl_min_ms(vr), _nccl_min_bw(vr)
            vd = (v_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
            if pr:
                p_min, p_bw = _nccl_min_ms(pr), _nccl_min_bw(pr)
                pd = (p_min - n_min) / n_min * 100.0 if n_min > 0 else 0.0
                p_ms_s, p_bw_s, p_d_s = f"{p_min:>11.4f}", f"{p_bw:>7.2f} GB", f"{pd:>+7.2f}%"
            else:
                p_ms_s, p_bw_s, p_d_s = f"{'N/A':>11}", f"{'N/A':>10}", f"{'N/A':>8}"
            print(
                f"  {sz:>6.1f} MB | {n_min:>10.4f} | {n_bw:>7.2f} GB | "
                f"{v_min:>10.4f} | {v_bw:>7.2f} GB | {vd:>+7.2f}% | "
                f"{p_ms_s} | {p_bw_s} | {p_d_s}"
            )

    if nat.get("deepep") and vc.get("deepep"):
        _emit_ep_best_floor(b_sec, primary_lbl, nat, vc)
        b_sec += 1

    if nat_v2 is not None and vc_v2 is not None and not primary_is_v2 and nat_v2.get("deepep") and vc_v2.get("deepep"):
        _emit_ep_best_floor(b_sec, "V2", nat_v2, vc_v2)
        b_sec += 1

    if vc.get("vcomm_offload"):
        print(f"{'-' * 116}")
        _print_offload_summary(
            f"{b_sec}) VComm Offload/Onload & HBM Reclamation ({'DeepEP V2 + NCCL' if primary_is_v2 else 'DeepEP V1 + NCCL'})",
            vc["vcomm_offload"],
        )
        b_sec += 1

    if vc_v2 is not None and vc_v2.get("vcomm_offload") and not primary_is_v2:
        print(f"{'-' * 116}")
        _print_offload_summary(
            f"{b_sec}) VComm Offload/Onload & HBM Reclamation (DeepEP V2 / NCCL GIN)",
            vc_v2["vcomm_offload"],
        )
        b_sec += 1

    print(f"{'=' * 116}\n")

    if latex_nccl_rows:
        print("  [LaTeX Rows for Table 1 (Best-of-N Uncongested, NCCL AllReduce)]")
        print("    \\midrule")
        print("    \\multicolumn{4}{@{}l@{}}{\\textit{NCCL AllReduce BusBW (GB/s) $\\uparrow$}} \\\\")
        for lr in latex_nccl_rows:
            print(lr)
        print("")

    if latex_v1_rows:
        print("  [LaTeX Rows for Table 1 (Best-of-N Uncongested, DeepEP V1)]")
        print("    \\midrule")
        print("    \\multicolumn{4}{@{}l@{}}{\\textit{DeepEP V1 Dispatch+Combine Latency (ms) $\\downarrow$}} \\\\")
        for lr in latex_v1_rows:
            print(lr)
        print("")

    if latex_v2_rows:
        print("  [LaTeX Rows for Table 1 (Best-of-N Uncongested, DeepEP V2)]")
        print("    \\midrule")
        print("    \\multicolumn{4}{@{}l@{}}{\\textit{DeepEP V2 Dispatch+Combine Latency (ms) $\\downarrow$}} \\\\")
        for lr in latex_v2_rows:
            print(lr)
        print("")

    if out_csv:
        p = Path(out_csv)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(csv_rows) + "\n", encoding="utf-8")
        print(f"[Saved CSV] {p}")

    if out_v2_csv and len(v2_only_csv_rows) > 1:
        p2 = Path(out_v2_csv)
        p2.parent.mkdir(parents=True, exist_ok=True)
        p2.write_text("\n".join(v2_only_csv_rows) + "\n", encoding="utf-8")
        print(f"[Saved DeepEP V2 CSV] {p2}")

    if out_trials_json:
        vo = vc.get("vcomm_offload") or {}
        all_trials_payload: Dict[str, Any] = {
            "metadata": {
                "world_size": ws,
                "num_nodes": nodes,
                "local_world_size": lws,
                "gpu_name": vc.get("gpu_name", ""),
                "native_nccl_libs": nat.get("env", {}).get("nccl_libs", []),
                "vcomm_nccl_libs": vc.get("env", {}).get("nccl_libs", []),
                "deepep_mode": vc.get("deepep_mode", ""),
                "deepep_v2_mode": vc_v2.get("deepep_mode", "") if vc_v2 else (vc.get("deepep_mode", "") if primary_is_v2 else ""),
                "num_trials": num_trials_detected,
                "offload_ms": vo.get("total_offload_ms", 0.0),
                "onload_ms": vo.get("total_onload_ms", 0.0),
                "hbm_before_mb": vo.get("hbm_before_mb", 0.0),
                "hbm_after_mb": vo.get("hbm_sleep_mb", 0.0),
                "hbm_reclaimed_mb": vo.get("reclaimed_mb", 0.0),
                "rkey_invariant": vo.get("rkey_invariant", True),
                "va_invariant": vo.get("va_invariant", True),
            },
            "nccl_allreduce": trials_nccl_out,
            "deepep_disp_comb": [] if primary_is_v2 else trials_ep_out,
            "deepep_v2_disp_comb": trials_ep_out if primary_is_v2 else trials_ep_v2_out,
        }
        if vc_v2 is not None and vc_v2.get("vcomm_offload"):
            all_trials_payload["metadata"]["vcomm_offload_v2"] = vc_v2["vcomm_offload"]
        tp = Path(out_trials_json)
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(json.dumps(all_trials_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Saved All-Trials JSON] {tp}")


def _init_deepep_v2_buffer(
    deep_ep_mod: Any,
    group: Any,
    ep_tokens: List[int],
    hidden: int,
    num_experts: int,
    topk: int,
    rdma_mb: int,
    align_b: int,
    stage_fn: Any,
) -> Tuple[Any, str, float]:
    """Initialize DeepEP V2 (`ElasticBuffer` on V2.0-V2.4, or `EPBuffer` on V2.5+)."""
    import inspect

    max_tok = max(ep_tokens)
    req_bytes = ((rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b

    if hasattr(deep_ep_mod, "ElasticBuffer"):
        deepep_mode = "v2_elastic_gin"
        hint_b = deep_ep_mod.ElasticBuffer.get_buffer_size_hint(
            group,
            num_max_tokens_per_rank=max_tok,
            hidden=hidden,
            num_topk=topk,
            allow_hybrid_mode=True,
        )
        sym_bytes = max(req_bytes, ((int(hint_b) + align_b - 1) // align_b) * align_b)
        t_s = stage_fn(
            f"Stage 2/5: DeepEP V2 ElasticBuffer init (mode={deepep_mode}, sym={sym_bytes // (1024 * 1024)}MB) ...",
            timeout_s=120,
        )
        ep_buf = deep_ep_mod.ElasticBuffer(
            group,
            num_bytes=sym_bytes,
            num_max_tokens_per_rank=max_tok,
            hidden=hidden,
            num_topk=topk,
            deterministic=True,
            allow_hybrid_mode=True,
            explicitly_destroy=True,
        )
        return ep_buf, deepep_mode, t_s

    if hasattr(deep_ep_mod, "EPBuffer"):
        deepep_mode = "v2_epbuffer_gin"
        ep_cls = deep_ep_mod.EPBuffer
        hint_b = req_bytes
        if hasattr(ep_cls, "get_buffer_size_hint"):
            try:
                hint_b = int(
                    ep_cls.get_buffer_size_hint(
                        group,
                        num_max_tokens_per_rank=max_tok,
                        hidden=hidden,
                        num_topk=topk,
                        allow_hybrid_mode=True,
                    )
                )
            except TypeError:
                hint_b = req_bytes
        sym_bytes = max(req_bytes, ((hint_b + align_b - 1) // align_b) * align_b)
        t_s = stage_fn(
            f"Stage 2/5: DeepEP V2.5 EPBuffer init (mode={deepep_mode}, sym={sym_bytes // (1024 * 1024)}MB) ...",
            timeout_s=120,
        )
        sig = inspect.signature(ep_cls.__init__)
        cand_kw: Dict[str, Any] = {
            "num_bytes": sym_bytes,
            "num_max_tokens_per_rank": max_tok,
            "hidden": hidden,
            "num_experts": num_experts,
            "num_topk": topk,
            "deterministic": True,
            "allow_hybrid_mode": True,
            "explicitly_destroy": True,
        }
        valid_kw = {k: v for k, v in cand_kw.items() if k in sig.parameters}
        ep_buf = ep_cls(group, **valid_kw)
        return ep_buf, deepep_mode, t_s

    exported = [n for n in dir(deep_ep_mod) if "Buffer" in n]
    raise RuntimeError(
        f"Requested DeepEP V2 (`--deepep-backend v2`), but `{getattr(deep_ep_mod, '__file__', 'deep_ep')}` "
        f"exports only {exported} (no `ElasticBuffer` or `EPBuffer`)."
    )


def _pool_nccl_trial_rows(
    prev_rows: List[Dict[str, Any]],
    new_rows: List[Dict[str, Any]],
    world_size: int,
) -> List[Dict[str, Any]]:
    """Pool per-size trials across interleaved macro-rounds and recompute median & best-of-N."""
    prev_map = {float(r["size_mb"]): r for r in prev_rows}
    bus_factor = 2.0 * (world_size - 1) / float(world_size) if world_size > 1 else 1.0
    out: List[Dict[str, Any]] = []
    for nr in new_rows:
        sz = float(nr["size_mb"])
        pr = prev_map.get(sz)
        if not pr:
            out.append(nr)
            continue
        t_list = list(pr.get("trials_ms", [pr["avg_ms"]])) + list(nr.get("trials_ms", [nr["avg_ms"]]))
        actual_bytes = float(nr["bytes"])
        avg_ms = float(statistics.median(t_list))
        min_ms = float(min(t_list))
        algbw = (actual_bytes / (avg_ms * 1e-3)) / 1e9 if avg_ms > 0 else 0.0
        busbw = algbw * bus_factor
        min_busbw = ((actual_bytes / (min_ms * 1e-3)) / 1e9) * bus_factor if min_ms > 0 else 0.0
        merged = dict(nr)
        merged.update(
            {
                "avg_ms": round(avg_ms, 4),
                "min_ms": round(min_ms, 4),
                "max_ms": round(max(t_list), 4),
                "trials_ms": [round(float(v), 4) for v in t_list],
                "algbw_gbps": round(algbw, 2),
                "busbw_gbps": round(busbw, 2),
                "min_busbw_gbps": round(min_busbw, 2),
            }
        )
        out.append(merged)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Native vs VComm for NCCL AllReduce & DeepEP (V1 & V2)")
    parser.add_argument("--mode", choices=["native", "vcomm"], default="native")
    parser.add_argument(
        "--deepep-backend",
        type=str,
        default=os.environ.get("BENCH_DEEPEP_BACKEND", "auto"),
        help="DeepEP backend to benchmark: 'auto' (default), 'v1' (Buffer/NVSHMEM), or 'v2' (ElasticBuffer/EPBuffer over NCCL GIN)",
    )
    parser.add_argument("--ep-num-sms", type=int, default=int(os.environ.get("EP_NUM_SMS", "16")))
    parser.add_argument(
        "--ep-v1-num-sms",
        type=int,
        default=int(os.environ.get("EP_V1_NUM_SMS", "24")),
        help="SM count for DeepEP V1 high-throughput dispatch/combine kernels (default: 24 -> 12 channels)",
    )
    parser.add_argument("--sizes-mb", type=str, default="1,8,32,128,512", help="Comma-separated NCCL AllReduce sizes in MB")
    parser.add_argument("--ep-tokens", type=str, default="512,2048,4096", help="Comma-separated DeepEP token counts per rank")
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--topk", type=int, default=4)
    parser.add_argument("--nvl-mb", type=int, default=256)
    parser.add_argument("--rdma-mb", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=20)
    parser.add_argument("--trials", type=int, default=7, help="Number of independent trials per point (median + best-of-N reported)")
    parser.add_argument("--skip-nccl", action="store_true", help="Skip NCCL AllReduce stages (e.g. when running standalone DeepEP V2 pass)")
    parser.add_argument("--skip-deepep", action="store_true")
    parser.add_argument(
        "--append-trials",
        action="store_true",
        help="Append new trials onto existing --out-json trials across interleaved multi-round runs",
    )
    parser.add_argument("--allow-missing-v2", action="store_true", help="Exit 0 cleanly if --deepep-backend=v2 is requested on a V1-only build")
    parser.add_argument("--no-offload-cycle", action="store_true")
    parser.add_argument("--out-json", type=str, default="")
    parser.add_argument("--compare-json", nargs=2, metavar=("NATIVE_JSON", "VCOMM_JSON"), default=None)
    parser.add_argument("--compare-v2-json", nargs=2, metavar=("NATIVE_V2_JSON", "VCOMM_V2_JSON"), default=None)
    parser.add_argument("--out-csv", type=str, default="")
    parser.add_argument("--out-v2-csv", type=str, default="")
    parser.add_argument("--out-trials-json", type=str, default="")
    args = parser.parse_args()

    if args.compare_json:
        compare_reports(
            args.compare_json[0],
            args.compare_json[1],
            args.out_csv or None,
            args.out_trials_json or None,
            native_v2_path=args.compare_v2_json[0] if args.compare_v2_json else None,
            vcomm_v2_path=args.compare_v2_json[1] if args.compare_v2_json else None,
            out_v2_csv=args.out_v2_csv or None,
        )
        return

    req_backend = _normalize_backend_arg(args.deepep_backend)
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

    def _stage(msg: str, timeout_s: int = 120) -> float:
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
    nccl_res: List[Dict[str, Any]] = []
    if not args.skip_nccl:
        t_s = _stage("Stage 1/5: NCCL AllReduce steady-state ...")
        nccl_res = bench_nccl_allreduce(
            sizes_mb, args.warmup, args.iters, args.trials, device, local_rank, world_size, rank
        )
        if rank == 0:
            print(f"[{args.mode.upper()}] Stage 1/5 done ({time.perf_counter() - t_s:.2f}s)", flush=True)

    # 2. Steady-state DeepEP (supports explicit `--deepep-backend v1` or `--deepep-backend v2`, plus `auto`)
    ep_buf = None
    ep_res: List[Dict[str, Any]] = []
    deepep_mode = "skipped"
    is_elastic = False
    use_v2 = False
    v1_disp_cfg: Any = None
    v1_comb_cfg: Any = None
    num_experts = max(args.experts, world_size * 2)
    if num_experts % world_size != 0:
        num_experts = ((num_experts + world_size - 1) // world_size) * world_size
    topk_dtype = torch.int64

    if not args.skip_deepep:
        smem_optin = int(getattr(torch.cuda.get_device_properties(device), "shared_memory_per_block_optin", 0))
        v1_topo_ok = smem_optin >= 196608 and (
            num_nodes == 1 or (world_size > 8 and local_world_size == 8 and world_size % 8 == 0)
        )
        v1_sms, v1_qps, v1_hca_desc = args.ep_v1_num_sms, max(24, args.ep_v1_num_sms), "n/a"
        if req_backend == "v1" or (req_backend == "auto" and v1_topo_ok):
            v1_sms, v1_qps, v1_hca_desc = _configure_deepep_v1_rail_and_qps(
                local_rank=local_rank,
                local_world_size=local_world_size,
                num_nodes=num_nodes,
                rank=rank,
                world_size=world_size,
                req_v1_sms=args.ep_v1_num_sms,
                num_experts=num_experts,
                device=device,
            )

        import deep_ep

        topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)
        align_b = 2 * 1024 * 1024
        num_nvl_bytes = ((args.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
        has_v2 = hasattr(deep_ep, "ElasticBuffer") or hasattr(deep_ep, "EPBuffer")
        has_v1 = hasattr(deep_ep, "Buffer")
        v1_ok = has_v1 and v1_topo_ok

        if req_backend == "v2" and not has_v2 and args.allow_missing_v2:
            if rank == 0:
                print(
                    f"[{args.mode.upper()}] [SKIP] `deep_ep` ({getattr(deep_ep, '__file__', '')}) "
                    "has no `ElasticBuffer`/`EPBuffer`; skipping DeepEP V2 pass.",
                    flush=True,
                )
            faulthandler.cancel_dump_traceback_later()
            dist.barrier(device_ids=[local_rank])
            dist.destroy_process_group()
            return

        use_v2 = (req_backend == "v2") or (req_backend == "auto" and not v1_ok and has_v2)

        if use_v2:
            is_elastic = True
            ep_buf, deepep_mode, t_s = _init_deepep_v2_buffer(
                deep_ep,
                dist.group.WORLD,
                ep_tokens,
                args.hidden,
                num_experts,
                args.topk,
                args.rdma_mb,
                align_b,
                _stage,
            )
        else:
            if not has_v1:
                raise RuntimeError("Requested DeepEP V1 (`Buffer`), but `deep_ep.Buffer` is not available.")
            if hasattr(deep_ep.Buffer, "set_num_sms"):
                deep_ep.Buffer.set_num_sms(v1_sms)
            hint_nvl = 0
            hint_rdma = 0
            for fn_name in ("get_dispatch_config", "get_combine_config"):
                fn = getattr(deep_ep.Buffer, fn_name, None)
                if callable(fn):
                    try:
                        cfg = fn(world_size)
                        if fn_name == "get_dispatch_config":
                            v1_disp_cfg = cfg
                        else:
                            v1_comb_cfg = cfg
                        if hasattr(cfg, "get_nvl_buffer_size_hint"):
                            hint_nvl = max(hint_nvl, int(cfg.get_nvl_buffer_size_hint(args.hidden * 2, world_size)))
                        if num_nodes > 1 and hasattr(cfg, "get_rdma_buffer_size_hint"):
                            hint_rdma = max(hint_rdma, int(cfg.get_rdma_buffer_size_hint(args.hidden * 2, world_size)))
                    except Exception:
                        pass
            if hint_nvl > num_nvl_bytes:
                num_nvl_bytes = ((hint_nvl + align_b - 1) // align_b) * align_b
            if num_nodes > 1:
                req_rdma = ((args.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
                num_rdma_bytes = max(req_rdma, ((hint_rdma + align_b - 1) // align_b) * align_b)
                deepep_mode = "v1_hybrid_nvl_rdma_8rail"
            else:
                num_rdma_bytes = 0
                deepep_mode = "v1_nvl"

            t_s = _stage(
                f"Stage 2/5: DeepEP V1 Buffer init (mode={deepep_mode}, nvl={num_nvl_bytes // (1024 * 1024)}MB, "
                f"rdma={num_rdma_bytes // (1024 * 1024)}MB, sms={v1_sms}, qps={v1_qps}, r0_nic={v1_hca_desc}) ...",
                timeout_s=180,
            )
            if num_nodes > 1:
                os.environ["NVSHMEM_IBGDA_NUM_RC_PER_PE"] = str(v1_qps)
            try:
                ep_buf = deep_ep.Buffer(
                    dist.group.WORLD,
                    num_nvl_bytes=num_nvl_bytes,
                    num_rdma_bytes=num_rdma_bytes,
                    low_latency_mode=False,
                    num_qps_per_rank=v1_qps if num_nodes > 1 else 1,
                    explicitly_destroy=True,
                )
            except TypeError:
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
            num_sms=args.ep_num_sms,
            v1_disp_cfg=v1_disp_cfg,
            v1_comb_cfg=v1_comb_cfg,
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
            "ep_onload_local_ms": round(float(on_res.get("ep_local_ms", 0.0)), 2),
            "ep_onload_barrier1_ms": round(float(on_res.get("ep_barrier1_ms", 0.0)), 2),
            "ep_onload_peers_ms": round(float(on_res.get("ep_peers_ms", 0.0)), 2),
            "ep_onload_barrier2_ms": round(float(on_res.get("ep_barrier2_ms", 0.0)), 2),
            "rkey_invariant": bool(on_res.get("all_rkeys_invariant", True)),
            "va_invariant": bool(on_res.get("all_vas_invariant", True)),
        }

        if not args.skip_nccl:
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
                num_sms=args.ep_num_sms,
                v1_disp_cfg=v1_disp_cfg,
                v1_comb_cfg=v1_comb_cfg,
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
        if (args.skip_nccl or args.skip_deepep or args.append_trials) and args.out_json and not use_v2:
            prev_p = Path(args.out_json)
            if prev_p.is_file():
                try:
                    prev_doc = json.loads(prev_p.read_text(encoding="utf-8"))
                    if prev_doc.get("mode") == args.mode and int(prev_doc.get("world_size", -1)) == world_size:
                        if args.skip_nccl and prev_doc.get("nccl_allreduce"):
                            payload["nccl_allreduce"] = prev_doc["nccl_allreduce"]
                            if prev_doc.get("nccl_allreduce_post_resume"):
                                payload["nccl_allreduce_post_resume"] = prev_doc["nccl_allreduce_post_resume"]
                            print(
                                f"  [Merge] Preserved {len(payload['nccl_allreduce'])} existing NCCL AllReduce rows from {prev_p.name}",
                                flush=True,
                            )
                        elif args.append_trials and prev_doc.get("nccl_allreduce") and payload.get("nccl_allreduce"):
                            payload["nccl_allreduce"] = _pool_nccl_trial_rows(
                                prev_doc["nccl_allreduce"], payload["nccl_allreduce"], world_size
                            )
                            if prev_doc.get("nccl_allreduce_post_resume") and payload.get("nccl_allreduce_post_resume"):
                                payload["nccl_allreduce_post_resume"] = _pool_nccl_trial_rows(
                                    prev_doc["nccl_allreduce_post_resume"],
                                    payload["nccl_allreduce_post_resume"],
                                    world_size,
                                )
                            n_pooled = len(payload["nccl_allreduce"][0].get("trials_ms", []))
                            print(
                                f"  [Multi-Round Pool] Pooled {n_pooled} total trials/point into {prev_p.name}",
                                flush=True,
                            )
                        if args.skip_deepep and prev_doc.get("deepep"):
                            payload["deepep"] = prev_doc["deepep"]
                            if prev_doc.get("deepep_post_resume"):
                                payload["deepep_post_resume"] = prev_doc["deepep_post_resume"]
                            if prev_doc.get("deepep_mode") and prev_doc.get("deepep_mode") != "skipped":
                                payload["deepep_mode"] = prev_doc["deepep_mode"]
                            print(
                                f"  [Merge] Preserved {len(payload['deepep'])} existing DeepEP rows from {prev_p.name}",
                                flush=True,
                            )
                except Exception:
                    pass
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
                    deadline = time.monotonic() + 15.0
                    while time.monotonic() < deadline:
                        if store.add("vcomm_bench_exit_ack", 0) >= world_size - 1:
                            break
                        time.sleep(0.02)
                    time.sleep(0.15)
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
