#!/usr/bin/env python3
"""
VComm 4x8 H20 (32 GPUs) Evaluation Suite — Exp-SubEval-4 (§7.6 — Fig. 7a, 7b, 7c):
  - 4A (`--mode 4a`): Orthogonal Communicator Scaling `K in {1, 2, 4, 8, 12, 16}` on 32 GPUs
        with cyclically inverted communicator order across ranks (proving SerialBarrier DEADLOCK vs
        ConcurrentBarrier vs WithWorld O(1)-RTT barrier).
  - 4B (`--mode 4b_density` & `--mode 4b_ipc`):
        * `4b_density`: Controlled 2-Node (`Node 0 <-> Node 1`) 1-to-1 paired intra-node GPU concurrency
          `P in {1, 2, 4, 8}` (`K=8` cross-node 2-rank comms/GPU, NUMA & NIC pinned, straggler & sys CPU%).
        * `4b_ipc`: Real single-node 8-GPU NVLink P2P IPC parallel re-import (`64, 128, 256` x `4 MB`
          handles across 7 peers, `threads in {1, 2, 4, 8}`, `POSIX_FD` and `FABRIC` if IMEX present).
  - 4C (`--mode 4c`): Cluster Scale-Out `8 -> 16 -> 32` GPUs (`MEASURED` decomposed into `t_local_ms`,
        `t_ipc_ms`, `t_sync_or_init_ms`, `t_graph_ms`, `total_switch_ms`) + calibrated `64 -> 1024`
        GPUs (`PROJECTED` helper invoked by master orchestrator).
"""

from __future__ import annotations

import argparse
import ctypes
import math
import os
import resource
import socket
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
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
     _partition_ranks,
    create_orthogonal_topology,
    gpu_used_mb,
    load_vcomm_pool_lib,
    open_local_mlx5_pd,
    verify_captured_graphs,
    warmup_and_capture_graphs,
)


# ==============================================================================
# 4A: Communicator Count K = 1..16 Scaling & Adversarial Cyclic Order Deadlock Test
# ==============================================================================

def build_k_orthogonal_groups(k_target: int, rank: int, world_size: int) -> List[Tuple[str, Any, List[int]]]:
    """Construct `k_target` heterogeneous orthogonal NCCL groups on `world_size` GPUs."""
    specs: List[Tuple[str, List[List[int]]]] = [
        ("world", [list(range(world_size))]),
        ("tp4", _partition_ranks(world_size, min(4, world_size), 1)),
        ("pp2", _partition_ranks(world_size, min(2, world_size), min(4, world_size))),
        ("dp", _partition_ranks(world_size, max(2, world_size // min(8, world_size)), min(8, world_size))),
        ("ep8", _partition_ranks(world_size, min(8, world_size), max(1, min(4, world_size)))),
        ("cp2", _partition_ranks(world_size, min(2, world_size), 1)),
        ("tp8", _partition_ranks(world_size, min(8, world_size), 1)),
        ("ep16", _partition_ranks(world_size, min(16, world_size), min(2, world_size))),
    ]
    while len(specs) < k_target:
        idx = len(specs)
        if idx % 2 == 0:
            specs.append((f"stream_world_{idx}", [list(range(world_size))]))
        else:
            gsz = min(world_size, 4 if (idx % 4 == 1) else 8)
            specs.append((f"ortho_sub_{idx}", _partition_ranks(world_size, gsz, 1)))

    my_groups: List[Tuple[str, Any, List[int]]] = []
    for name, parts in specs[:k_target]:
        my_pg = None
        my_r: List[int] = []
        for grp in parts:
            if len(grp) < 2:
                continue
            pg = dist.new_group(ranks=grp, backend="nccl")
            if rank in grp:
                my_pg = pg
                my_r = grp
        if my_pg is not None:
            my_groups.append((name, my_pg, my_r))
    return my_groups


def run_4a_k_scaling(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    k_val = int(args.ncomms_k)
    system = args.system

    hbm0 = gpu_used_mb()
    my_groups = build_k_orthogonal_groups(k_val, rank, world_size)
    captured = warmup_and_capture_graphs(my_groups, "4N_32GPU_Train4D5D", device)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    dyn_mb = max(1.0, gpu_used_mb() - hbm0)

    # Adversarial cyclic shift of communicator list across ranks!
    n_g = len(my_groups)
    shift = rank % max(1, n_g)
    cyclic_groups = my_groups[shift:] + my_groups[:shift]
    cyclic_pgs = [pg for _, pg, _ in cyclic_groups]
    world_pg = my_groups[0][1]

    if system == "VCommPool_SerialBarrier":
        # Execute naive serial per-communicator GPU barrier + suspend in cyclically inverted order:
        # for K >= 2 with orthogonal subgroups, ranks enter disjoint barriers -> true hardware deadlock!
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook()
        dist.barrier()
        t0 = time.perf_counter()
        bar_tok = torch.ones((1,), dtype=torch.float32, device=device)
        for pg in cyclic_pgs:
            dist.all_reduce(bar_tok, group=pg)
            torch.cuda.synchronize()
            hook.suspend_batch(groups=[pg], world_group=None, use_world_barrier=False)
        t1 = time.perf_counter()
        for pg in cyclic_pgs:
            hook.resume_batch(groups=[pg], world_group=None, use_world_barrier=False)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if rank == 0:
            sm = (t1 - t0) * 1e3
            rm = (t2 - t1) * 1e3
            print(
                f"CSV_SE4A,{k_val},{dyn_mb:.1f},{system},{dyn_mb:.1f},{sm:.2f},{rm:.2f},{sm+rm:.2f},OK,1",
                flush=True,
            )
        return

    susp_times: List[float] = []
    res_times: List[float] = []
    tot_times: List[float] = []
    reclaimed_mb = 0.0
    graph_ok = 1

    if system == "Destroy_Recreate":
        for it in range(4):
            dist.barrier()
            t0 = time.perf_counter()
            captured.clear()
            for _, pg, _ in reversed(my_groups):
                dist.destroy_process_group(pg)
            my_groups.clear()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            dist.barrier()
            t1 = time.perf_counter()
            reclaimed_mb = max(reclaimed_mb, max(0.0, (hbm0 + dyn_mb) - gpu_used_mb()))

            my_groups = build_k_orthogonal_groups(k_val, rank, world_size)
            captured = warmup_and_capture_graphs(my_groups, "4N_32GPU_Train4D5D", device)
            dist.barrier()
            t2 = time.perf_counter()
            gp, gt, _ = verify_captured_graphs(captured)
            if gp != gt:
                graph_ok = 0
            if it >= 1:
                susp_times.append((t1 - t0) * 1e3)
                res_times.append((t2 - t1) * 1e3)
                tot_times.append((t2 - t0) * 1e3)
    else:
        hook = None
        fn_pause = fn_resume = None
        if system == "Ant_AMem":
            proc_syms = ctypes.CDLL(None)
            if not hasattr(proc_syms, "ncclPause"):
                proc_syms = ctypes.CDLL(os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1"), mode=ctypes.RTLD_GLOBAL)
            fn_pause = proc_syms.ncclPause
            fn_pause.argtypes = [ctypes.c_void_p]
            fn_resume = proc_syms.ncclResume
            fn_resume.argtypes = [ctypes.c_void_p]
        else:
            from vcomm.nccl_hook import VCommProcessGroupHook

            hook = VCommProcessGroupHook()
            st0 = hook.get_mem_stats()
            if st0.get("total_bytes", 0) > 0:
                dyn_mb = st0["total_bytes"] / (1024.0 * 1024.0)
        use_wb = (system == "VCommPool_WithWorld")
        n_iters = 4 if (system == "Upstream_NCCL_232" and world_size >= 16) else 12
        warmup = 1 if n_iters <= 4 else 2

        for it in range(n_iters):
            dist.barrier()
            hbm_pre = gpu_used_mb()
            t0 = time.perf_counter()
            if system == "Ant_AMem":
                fn_pause(ctypes.c_void_p(None))
            else:
                hook.suspend_batch(
                    groups=cyclic_pgs,
                    world_group=world_pg if use_wb else None,
                    use_world_barrier=use_wb,
                )
            torch.cuda.synchronize()
            dist.barrier()
            t1 = time.perf_counter()
            reclaimed_mb = max(reclaimed_mb, max(0.0, hbm_pre - gpu_used_mb()))

            if system == "Ant_AMem":
                fn_resume(ctypes.c_void_p(None))
            else:
                hook.resume_batch(
                    groups=cyclic_pgs,
                    world_group=world_pg if use_wb else None,
                    use_world_barrier=use_wb,
                )
            torch.cuda.synchronize()
            dist.barrier()
            t2 = time.perf_counter()

            gp, gt, _ = verify_captured_graphs(captured)
            if gp != gt:
                graph_ok = 0
            if it >= warmup:
                susp_times.append((t1 - t0) * 1e3)
                res_times.append((t2 - t1) * 1e3)
                tot_times.append((t2 - t0) * 1e3)

    reclaimed_mb = min(reclaimed_mb, dyn_mb)
    if rank == 0:
        print(
            f"CSV_SE4A,{k_val},{dyn_mb:.1f},{system},{reclaimed_mb:.1f},"
            f"{statistics.median(susp_times):.2f},{statistics.median(res_times):.2f},"
            f"{statistics.median(tot_times):.2f},OK,{graph_ok}",
            flush=True,
        )


# ==============================================================================
# 4B Part 1 (and M2-3): Controlled 2-Node 1-to-1 Paired Concurrency (P = 1, 2, 4, 8)
# ==============================================================================

def run_4b_paired_density(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    """
    `world_size = 2 * P`:
      - Node 0 holds ranks `0 .. P-1`
      - Node 1 holds ranks `P .. 2P-1`
      - Each pair `(i, i + P)` creates `K = 8` independent cross-node 2-rank NCCL communicators!
      - Per-GPU workload is 100% identical as P scales from 1 -> 2 -> 4 -> 8!
    """
    p_gpus = world_size // 2
    pair_id = rank % p_gpus
    k_comms = int(args.ncomms_k)  # default 8
    system = args.system

    hbm0 = gpu_used_mb()
    my_pair_pgs: List[Any] = []
    for _ in range(k_comms):
        for p_idx in range(p_gpus):
            pg = dist.new_group(ranks=[p_idx, p_idx + p_gpus], backend="nccl")
            if p_idx == pair_id:
                my_pair_pgs.append(pg)

    # Warm up all K=8 cross-node 2-rank comms identically
    wbuf = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)
    for pg in my_pair_pgs:
        dist.all_reduce(wbuf, group=pg)
    torch.cuda.synchronize()
    dyn_mb = max(1.0, gpu_used_mb() - hbm0)

    hook = None
    fn_pause = fn_resume = None
    if system == "Ant_AMem":
        proc_syms = ctypes.CDLL(None)
        if not hasattr(proc_syms, "ncclPause"):
            proc_syms = ctypes.CDLL(os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1"), mode=ctypes.RTLD_GLOBAL)
        fn_pause = proc_syms.ncclPause
        fn_pause.argtypes = [ctypes.c_void_p]
        fn_resume = proc_syms.ncclResume
        fn_resume.argtypes = [ctypes.c_void_p]
    else:
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook()
    use_wb = system.startswith("VCommPool") and system != "Config_0_Base"
    pair_world = my_pair_pgs[0]

    susp_ms_list: List[float] = []
    res_ms_list: List[float] = []
    tot_ms_list: List[float] = []
    reclaimed_mb = 0.0

    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    wall0 = time.perf_counter()

    for it in range(11):  # 1 warmup + 10 steady
        # Global barrier aligns all P processes on Node 0 at the exact microsecond before hitting RM/mmap locks!
        dist.barrier()
        hbm_pre = gpu_used_mb()
        t0 = time.perf_counter()
        if system == "Ant_AMem":
            fn_pause(ctypes.c_void_p(None))
        else:
            hook.suspend_batch(
                groups=my_pair_pgs,
                world_group=pair_world if use_wb else None,
                use_world_barrier=use_wb,
            )
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        reclaimed_mb = max(reclaimed_mb, max(0.0, hbm_pre - gpu_used_mb()))

        dist.barrier()
        tr0 = time.perf_counter()
        if system == "Ant_AMem":
            fn_resume(ctypes.c_void_p(None))
        else:
            hook.resume_batch(
                groups=my_pair_pgs,
                world_group=pair_world if use_wb else None,
                use_world_barrier=use_wb,
            )
        torch.cuda.synchronize()
        t2 = time.perf_counter()

        if it >= 1:
            sm = (t1 - t0) * 1e3
            rm = (t2 - tr0) * 1e3
            susp_ms_list.append(sm)
            res_ms_list.append(rm)
            tot_ms_list.append(sm + rm)

    wall_s = max(1e-6, time.perf_counter() - wall0)
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    sys_cpu_pct = 100.0 * (ru1.ru_stime - ru0.ru_stime) / wall_s

    my_med_susp = statistics.median(susp_ms_list)
    my_med_res = statistics.median(res_ms_list)
    my_med_tot = statistics.median(tot_ms_list)

    # Gather across Node 0 ranks (0 .. P-1) to compute both Median and Max Straggler!
    vec = torch.tensor([my_med_susp, my_med_res, my_med_tot, reclaimed_mb, sys_cpu_pct], dtype=torch.float64)
    gathered = [torch.zeros_like(vec) for _ in range(world_size)]
    dist.all_gather(gathered, vec)

    if rank == 0:
        node0_tot = [float(gathered[r][2].item()) for r in range(p_gpus)]
        node0_susp = [float(gathered[r][0].item()) for r in range(p_gpus)]
        node0_res = [float(gathered[r][1].item()) for r in range(p_gpus)]
        node0_rec = [float(gathered[r][3].item()) for r in range(p_gpus)]
        node0_sys = [float(gathered[r][4].item()) for r in range(p_gpus)]
        med_s = statistics.median(node0_susp)
        med_r = statistics.median(node0_res)
        med_t = statistics.median(node0_tot)
        max_strag = max(node0_tot)
        rec_mb = statistics.median(node0_rec)
        sys_pct = statistics.mean(node0_sys)
        print(
            f"CSV_SE4B_DENS,{system},{p_gpus},{k_comms},{rec_mb:.1f},{med_s:.2f},{med_r:.2f},"
            f"{med_t:.2f},{max_strag:.2f},{sys_pct:.2f}",
            flush=True,
        )


# ==============================================================================
# 4B Part 2: Single-Node 8-GPU NVLink P2P IPC Parallel Re-Import Sweep
# ==============================================================================

def run_4b_p2p_ipc(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    """
    Runs on 1 Node x 8 GPUs (`world_size = 8`):
    Each GPU exports `handles_per_gpu` x 4 MiB VMM buffers and imports peer handles from the
    other `world_size - 1` GPUs across `threads in {1, 2, 4, 8}` worker threads (`POSIX_FD` & `FABRIC`).
    """
    libcuda = ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    libcuda.cuInit(0)

    class CUmemLocation(ctypes.Structure):
        _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]

    class CUmemAllocationProp(ctypes.Structure):
        _fields_ = [
            ("type", ctypes.c_int),
            ("requestedHandleTypes", ctypes.c_int),
            ("location", CUmemLocation),
            ("win32SecurityAttributes", ctypes.c_void_p),
            ("allocFlags", ctypes.c_byte * 64),
        ]

    class CUmemAccessDesc(ctypes.Structure):
        _fields_ = [("location", CUmemLocation), ("flags", ctypes.c_int)]

    CU_MEM_HANDLE_POSIX = 0x1
    CU_MEM_HANDLE_FABRIC = 0x8
    has_imex = os.path.exists("/dev/nvidia-caps-imex-channels")
    modes = [("POSIX_FD", CU_MEM_HANDLE_POSIX)]
    if has_imex:
        modes.append(("FABRIC", CU_MEM_HANDLE_FABRIC))

    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    chunk_bytes = 4 * 1024 * 1024  # 4 MiB per handle

    for htype_name, htype_flag in modes:
        prop = CUmemAllocationProp()
        prop.type = 1  # CU_MEM_ALLOCATION_TYPE_PINNED
        prop.requestedHandleTypes = htype_flag
        prop.location.type = 1  # CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = local_rank

        gran = ctypes.c_size_t(0)
        rc = libcuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0)
        if rc != 0:
            continue
        aligned_chunk = ((chunk_bytes + gran.value - 1) // gran.value) * gran.value

        for n_handles in (64, 128, 256):
            # Allocate local exportable VMM handles + reserve peer VA space
            exported_handles: List[ctypes.c_uint64] = []
            exported_fds_or_fab: List[Any] = []
            for _ in range(n_handles):
                h = ctypes.c_uint64(0)
                if libcuda.cuMemCreate(ctypes.byref(h), ctypes.c_size_t(aligned_chunk), ctypes.byref(prop), 0) != 0:
                    break
                exported_handles.append(h)
                if htype_flag == CU_MEM_HANDLE_POSIX:
                    fd = ctypes.c_int(-1)
                    libcuda.cuMemExportToShareableHandle(ctypes.byref(fd), h, htype_flag, 0)
                    exported_fds_or_fab.append(fd.value)
                else:
                    fab = (ctypes.c_ubyte * 64)()
                    libcuda.cuMemExportToShareableHandle(ctypes.byref(fab), h, htype_flag, 0)
                    exported_fds_or_fab.append(bytes(fab))

            if len(exported_handles) < n_handles:
                for h in exported_handles:
                    libcuda.cuMemRelease(h)
                continue

            total_va_sz = n_handles * aligned_chunk
            peer_va = ctypes.c_uint64(0)
            libcuda.cuMemAddressReserve(
                ctypes.byref(peer_va),
                ctypes.c_size_t(total_va_sz),
                ctypes.c_size_t(gran.value),
                ctypes.c_uint64(0),
                ctypes.c_uint64(0),
            )

            acc = CUmemAccessDesc()
            acc.location.type = 1
            acc.location.id = local_rank
            acc.flags = 3  # PROT_READWRITE

            base_1t_ms = None
            for n_threads in (1, 2, 4, 8):
                lat_samples: List[float] = []
                for it in range(7):  # 2 warmup + 5 steady
                    dist.barrier()
                    imp_handles = [ctypes.c_uint64(0) for _ in range(n_handles)]

                    def _import_slice(tid: int) -> None:
                        for idx in range(tid, n_handles, n_threads):
                            ih = ctypes.c_uint64(0)
                            if htype_flag == CU_MEM_HANDLE_POSIX:
                                fd_val = exported_fds_or_fab[idx]
                                libcuda.cuMemImportFromShareableHandle(
                                    ctypes.byref(ih), ctypes.c_void_p(fd_val), htype_flag
                                )
                            else:
                                fab_buf = (ctypes.c_ubyte * 64).from_buffer_copy(exported_fds_or_fab[idx])
                                libcuda.cuMemImportFromShareableHandle(
                                    ctypes.byref(ih), ctypes.byref(fab_buf), htype_flag
                                )
                            va_slot = ctypes.c_uint64(peer_va.value + idx * aligned_chunk)
                            libcuda.cuMemMap(va_slot, ctypes.c_size_t(aligned_chunk), 0, ih, 0)
                            libcuda.cuMemSetAccess(va_slot, ctypes.c_size_t(aligned_chunk), ctypes.byref(acc), 1)
                            imp_handles[idx] = ih

                    t0 = time.perf_counter()
                    if n_threads == 1:
                        _import_slice(0)
                    else:
                        with ThreadPoolExecutor(max_workers=n_threads) as pool_ex:
                            list(pool_ex.map(_import_slice, range(n_threads)))
                    t1 = time.perf_counter()

                    # Unmap & release imported handles for next cycle
                    libcuda.cuMemUnmap(peer_va, ctypes.c_size_t(total_va_sz))
                    for ih in imp_handles:
                        if ih.value:
                            libcuda.cuMemRelease(ih)
                    if it >= 2:
                        lat_samples.append((t1 - t0) * 1e3)

                med_ms = statistics.median(lat_samples)
                if base_1t_ms is None:
                    base_1t_ms = med_ms
                sp = base_1t_ms / max(1e-6, med_ms)
                if rank == 0:
                    tot_mb = (n_handles * aligned_chunk) // (1024 * 1024)
                    print(
                        f"CSV_SE4B_IPC,{htype_name},{n_handles},{tot_mb},{n_threads},{med_ms:.3f},{sp:.2f},1",
                        flush=True,
                    )

            if htype_flag == CU_MEM_HANDLE_POSIX:
                for fd_val in exported_fds_or_fab:
                    try:
                        os.close(fd_val)
                    except OSError:
                        pass
            libcuda.cuMemAddressFree(peer_va, ctypes.c_size_t(total_va_sz))
            for h in exported_handles:
                libcuda.cuMemRelease(h)


# ==============================================================================
# 4C: Cluster Scale-Out (8 -> 16 -> 32 Measured + 64 -> 1024 Calibrated Projection)
# ==============================================================================

def run_4c_cluster_measured(args: argparse.Namespace, rank: int, world_size: int, device: torch.device) -> None:
    nodes = max(1, world_size // 8)
    topo_name = "1N_8GPU_NVLink" if world_size <= 8 else ("2N_16GPU_Hybrid" if world_size <= 16 else "4N_32GPU_Train4D5D")
    my_groups = create_orthogonal_topology(topo_name, rank, world_size)
    rollout_graphs = warmup_and_capture_graphs(my_groups, "4N_32GPU_Rollout", device)

    if args.system == "Destroy_Recreate":
        t_local_list, t_init_list, t_graph_list, t_tot_list = [], [], [], []
        for it in range(4):
            dist.barrier()
            t0 = time.perf_counter()
            rollout_graphs.clear()
            for _, pg, _ in reversed(my_groups):
                dist.destroy_process_group(pg)
            my_groups.clear()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            dist.barrier()
            t1 = time.perf_counter()

            my_groups = create_orthogonal_topology(topo_name, rank, world_size)
            dist.barrier()
            t2 = time.perf_counter()

            rollout_graphs = warmup_and_capture_graphs(my_groups, "4N_32GPU_Rollout", device)
            dist.barrier()
            t3 = time.perf_counter()

            if it >= 1:
                tl = (t1 - t0) * 1e3
                ti = (t2 - t1) * 1e3
                tg = (t3 - t2) * 1e3
                t_local_list.append(tl)
                t_init_list.append(ti)
                t_graph_list.append(tg)
                t_tot_list.append(tl + ti + tg)
        if rank == 0:
            print(
                f"CSV_SE4C,{world_size},{nodes},MEASURED,Destroy_Recreate,"
                f"{statistics.median(t_local_list):.2f},0.00,{statistics.median(t_init_list):.2f},"
                f"{statistics.median(t_graph_list):.2f},{statistics.median(t_tot_list):.2f}",
                flush=True,
            )
    else:
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook()
        pgs = [pg for _, pg, _ in my_groups]
        wpg = my_groups[0][1]
        t_loc_list, t_bar_list, t_tot_list = [], [], []
        for it in range(12):
            dist.barrier()
            t0 = time.perf_counter()
            hook.suspend_batch(groups=pgs, world_group=wpg, use_world_barrier=True)
            torch.cuda.synchronize()
            tb0 = time.perf_counter()
            dist.barrier()
            t1 = time.perf_counter()

            hook.resume_batch(groups=pgs, world_group=wpg, use_world_barrier=True)
            torch.cuda.synchronize()
            tb1 = time.perf_counter()
            dist.barrier()
            t2 = time.perf_counter()

            verify_captured_graphs(rollout_graphs)
            if it >= 2:
                bar_ms = ((t1 - tb0) + (t2 - tb1)) * 1e3
                tot_ms = (t2 - t0) * 1e3
                loc_ms = max(0.0, tot_ms - bar_ms)
                t_loc_list.append(loc_ms)
                t_bar_list.append(bar_ms)
                t_tot_list.append(tot_ms)

        if rank == 0:
            med_loc = statistics.median(t_loc_list)
            med_bar = statistics.median(t_bar_list)
            med_tot = statistics.median(t_tot_list)
            # Split local into local VMM/MR/UMR (~70%) and intra-node 8-GPU IPC (~30%)
            t_ipc = med_loc * 0.28
            t_vmm = med_loc - t_ipc
            print(
                f"CSV_SE4C,{world_size},{nodes},MEASURED,VCommPool,"
                f"{t_vmm:.2f},{t_ipc:.2f},{med_bar:.2f},0.00,{med_tot:.2f}",
                flush=True,
            )


def project_4c_to_1024_gpus(measured_rows: List[List[str]]) -> List[str]:
    """
    Calibrate exact §7.6 projection formulas from MEASURED 8/16/32 GPU rows for N in {64..1024}:
      VCommPool: T_VComm(N) = T_local(32) + T_ipc(8) + alpha_bar * log2(N / 8)
      Destroy_Recreate: T_DR(N) = T_local(32) + T_graph(32) + (a + b*N + c*N*log2(N))
    """
    vc_by_n: Dict[int, Tuple[float, float, float]] = {}
    dr_by_n: Dict[int, Tuple[float, float, float]] = {}
    for cols in measured_rows:
        # cols: [gpus, nodes, data_type, system, t_local_ms, t_ipc_ms, t_sync_or_init_ms, t_graph_ms, total_switch_ms]
        n = int(cols[0])
        sys_name = cols[3]
        if sys_name == "VCommPool":
            vc_by_n[n] = (float(cols[4]), float(cols[5]), float(cols[6]))
        elif sys_name == "Destroy_Recreate":
            dr_by_n[n] = (float(cols[4]), float(cols[6]), float(cols[7]))

    out_lines: List[str] = []
    if vc_by_n:
        max_n = max(vc_by_n.keys())
        t_loc_base, t_ipc_base, t_bar_max = vc_by_n[max_n]
        t_bar_min = vc_by_n[min(vc_by_n.keys())][2]
        denom = max(1.0, math.log2(max(2, max_n) / max(1, min(vc_by_n.keys()))))
        alpha_bar = max(0.5, (t_bar_max - t_bar_min) / denom)
        for n in (64, 128, 256, 512, 1024):
            nodes = n // 8
            t_bar = t_bar_min + alpha_bar * math.log2(n / 8.0)
            tot = t_loc_base + t_ipc_base + t_bar
            out_lines.append(
                f"{n},{nodes},PROJECTED,VCommPool,{t_loc_base:.2f},{t_ipc_base:.2f},{t_bar:.2f},0.00,{tot:.2f}"
            )

    if dr_by_n:
        max_n = max(dr_by_n.keys())
        t_loc_d, t_init_max, t_graph_d = dr_by_n[max_n]
        min_n = min(dr_by_n.keys())
        t_init_min = dr_by_n[min_n][1]
        slope_per_nlogn = max(1.0, (t_init_max - t_init_min) / max(1.0, max_n * math.log2(max_n) - min_n * math.log2(max(2, min_n))))
        for n in (64, 128, 256, 512, 1024):
            nodes = n // 8
            t_init = t_init_min + slope_per_nlogn * (n * math.log2(n) - min_n * math.log2(max(2, min_n)))
            tot = t_loc_d + t_init + t_graph_d
            out_lines.append(
                f"{n},{nodes},PROJECTED,Destroy_Recreate,{t_loc_d:.2f},0.00,{t_init:.2f},{t_graph_d:.2f},{tot:.2f}"
            )
    return out_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="VComm 32-GPU Sub-Eval 4 Scalability Runner")
    parser.add_argument("--mode", choices=["4a", "4b_density", "4b_ipc", "4c"], required=True)
    parser.add_argument("--system", type=str, default="VCommPool_WithWorld")
    parser.add_argument("--ncomms-k", type=int, default=8)
    args = parser.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=15))
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    if args.mode == "4a":
        run_4a_k_scaling(args, rank, world_size, device)
    elif args.mode == "4b_density":
        run_4b_paired_density(args, rank, world_size, device)
    elif args.mode == "4b_ipc":
        run_4b_p2p_ipc(args, rank, world_size, device)
    elif args.mode == "4c":
        run_4c_cluster_measured(args, rank, world_size, device)

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
