#!/usr/bin/env python3
"""
VComm Layer-1 -> Layer-2 Step-by-Step Ablation Study Worker (`vcomm-base` -> `vcomm-fast`).

Runs ONE representative mixed multi-buffer MoE RL communication setting containing ALL buffer types
simultaneously in a single process per GPU:
  1. Intra-Node NVLink P2P + Control Plane (`TP` + intra-node portion of `WORLD` / `DP` / `EP`)
  2. Cross-Node GPUDirect RDMA (`PP` + cross-node portion of `WORLD` / `DP` / `EP`, 8-Rail RoCEv2 / IB)
  3. DeepEP Hybrid NVLink IPC + One-Sided RDMA Symmetric Buffer:
       - Default (`--deepep-backend auto` / `v1_hybrid`): Real `deep_ep.Buffer` (V1 NVLink IPC + NVSHMEM IBGDA RDMA)
         transparently virtualized via `libvcomm_pg_hook.so` + ConnectX Indirect MKey.
       - Fallback / explicit (`--deepep-backend symmep`): `libvcomm_pool.so` `INVARIANT_MKEY` symmetric EP heap.

Progressive 5-Config Ablation Matrix (4 orthogonal Layer-2 optimizations):
  - `vcomm-base` : (Opt1=0, Opt2=0, Opt3=0, Opt4=0) Pure Layer-1 offloading mechanism (serial per-comm)
  - `vcomm-opt1` : (Opt1=1, Opt2=0, Opt3=0, Opt4=0) + Opt 1: Packed STATEFUL Slab & P2P 4KB Header-Only Backup
  - `vcomm-opt2` : (Opt1=1, Opt2=1, Opt3=0, Opt4=0) + Opt 2: Contiguous VA SuperSlab VMM + IPC SuperSlab Coalescing
  - `vcomm-opt3` : (Opt1=1, Opt2=1, Opt3=1, Opt4=0) + Opt 3: Single Umbrella DMA-BUF MR + GPU/CPU Stream Overlap
  - `vcomm-fast` : (Opt1=1, Opt2=1, Opt3=1, Opt4=1) + Opt 4: Unified Multi-Pool Batch + WithWorld Barrier + Parallel UDS

Designed to be invoked either by `scripts/h20_32gpu/run_vcomm_ablation.py` (Zero-SSH) or directly via `torchrun`.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


# Exact 5-step ablation matrix: (config_id, display_name, opt1, opt2, opt3, opt4)
ABLATION_MATRIX: Dict[str, Tuple[str, int, int, int, int]] = {
    "vcomm-base": ("vcomm-base (Mechanism Only)",          0, 0, 0, 0),
    "vcomm-opt1": ("+Opt1 CtrlCompact & P2P Header-Only",  1, 0, 0, 0),
    "vcomm-opt2": ("+Opt2 SuperSlab VMM & IPC Coalesce",   1, 1, 0, 0),
    "vcomm-opt3": ("+Opt3 Umbrella DMA-BUF MR & Overlap",  1, 1, 1, 0),
    "vcomm-fast": ("vcomm-fast (+Opt4 Batch & WorldBar)",  1, 1, 1, 1),
}

CSV_HEADER = (
    "config,label,opt1_compact,opt2_superslab,opt3_umbrella,opt4_batch,"
    "world_size,num_nodes,nccl_groups,deepep_backend,nvl_mb,rdma_mb,"
    "active_hbm_mb,nccl_hbm_mb,deepep_hbm_mb,reclaimed_mb,reclaim_pct,residual_mb,"
    "host_backup_kb,nccl_susp_ms,nccl_res_ms,deepep_susp_ms,deepep_res_ms,"
    "suspend_ms,resume_ms,total_ms,p99_total_ms,eff_bw_gibs,"
    "graph_pass,nccl_ok,deepep_ok,va_invariant,rkey_invariant,status"
)


def gpu_used_mb() -> float:
    import torch

    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def percentile(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))
    return s[idx]


def _partition_ranks(world_size: int, group_size: int, stride: int = 1) -> List[List[int]]:
    if group_size >= world_size:
        return [list(range(world_size))]
    groups: List[List[int]] = []
    visited = set()
    for base in range(world_size):
        if base in visited:
            continue
        grp: List[int] = []
        for k in range(group_size):
            r = base + k * stride
            if r < world_size and r not in visited:
                grp.append(r)
        if len(grp) == group_size:
            for r in grp:
                visited.add(r)
            groups.append(grp)
    return groups


def build_single_mixed_setting_groups(
    rank: int,
    world_size: int,
    local_world_size: int,
    num_nodes: int,
) -> List[Tuple[str, Any, List[int]]]:
    """Build ONE realistic MoE RL orthogonal topology covering pure P2P, pure RDMA, and hybrid P2P+RDMA.

    Every rank creates & materializes groups in the exact same deterministic order so serial per-comm
    suspend/resume (Opt4=0) is 100% deadlock-free across all orthogonal dimensions.
    """
    import torch.distributed as dist

    tp_size = min(4, local_world_size) if local_world_size >= 4 else max(2, local_world_size)
    specs: List[Tuple[str, List[List[int]]]] = [
        # 1. WORLD: full cluster (cross-node RDMA + intra-node NVLink P2P + NVLS)
        ("world", [list(range(world_size))]),
    ]
    # 2. TP: pure intra-node NVLink P2P + NVLS
    if tp_size >= 2 and tp_size <= world_size:
        specs.append(("tp", _partition_ranks(world_size, tp_size, stride=1)))

    if num_nodes >= 2:
        # 3. PP: pure cross-node GPUDirect RDMA (0 intra-node peers!)
        specs.append(("pp", _partition_ranks(world_size, num_nodes, stride=local_world_size)))
        # 4. DP: cross-node RDMA + intra-node P2P orthogonal to TP
        dp_size = max(2, world_size // max(1, tp_size))
        specs.append(("dp", _partition_ranks(world_size, dp_size, stride=tp_size)))
        # 5. EP_NCCL: cross-node MoE auxiliary/aux-loss group orthogonal to DP (RDMA + P2P)
        ep_size = min(16, world_size) if world_size >= 32 else min(8, world_size)
        ep_stride = max(1, world_size // ep_size)
        specs.append(("ep_nccl", _partition_ranks(world_size, ep_size, stride=ep_stride)))
    else:
        # Single-node fallback (still exercises multiple orthogonal P2P groups)
        if world_size >= 4:
            specs.append(("dp", _partition_ranks(world_size, max(2, world_size // tp_size), stride=tp_size)))
        specs.append(("ep_nccl", [list(range(world_size))]))

    my_groups: List[Tuple[str, Any, List[int]]] = []
    for name, partitions in specs:
        my_pg = None
        my_ranks: List[int] = []
        for grp_ranks in partitions:
            if len(grp_ranks) < 2:
                continue
            pg = dist.new_group(ranks=grp_ranks, backend="nccl")
            if rank in grp_ranks:
                my_pg = pg
                my_ranks = grp_ranks
        if my_pg is not None:
            my_groups.append((name, my_pg, my_ranks))
    return my_groups


def warmup_nccl_groups(
    my_groups: List[Tuple[str, Any, List[int]]],
    rank: int,
    device: Any,
) -> Dict[str, Any]:
    """Materialize NCCL communicators in identical global order and activate LL/LL128/SIMPLE + Ring/Tree/P2P."""
    import torch
    import torch.distributed as dist

    buf_ll = torch.ones((1024,), dtype=torch.float32, device=device)               # 4 KB -> LL
    buf_ll128 = torch.ones((32768,), dtype=torch.float32, device=device)           # 128 KB -> LL128
    buf_simple = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)  # 16 MB -> SIMPLE
    p2p_send = torch.full((256 * 1024,), float(rank + 1), dtype=torch.float32, device=device)
    p2p_recv = torch.empty_like(p2p_send)

    for _, pg, grp_ranks in my_groups:
        # Synchronize group creation order across cluster so hook seq matches everywhere
        dist.all_reduce(buf_ll, group=pg)
        dist.all_reduce(buf_ll128, group=pg)
        dist.all_reduce(buf_simple, group=pg)

        # Ring-shift P2P send/recv to activate direct P2P & RDMA send/recv channels
        gsz = len(grp_ranks)
        pos = grp_ranks.index(rank)
        dst_global = grp_ranks[(pos + 1) % gsz]
        src_global = grp_ranks[(pos - 1) % gsz]
        ops = [
            dist.P2POp(dist.isend, p2p_send, dst_global, group=pg),
            dist.P2POp(dist.irecv, p2p_recv, src_global, group=pg),
        ]
        reqs = dist.batch_isend_irecv(ops)
        for req in reqs:
            req.wait()
        torch.cuda.synchronize(device)
        dist.barrier()

    del buf_ll, buf_ll128, buf_simple, p2p_send, p2p_recv
    torch.cuda.empty_cache()
    return {}


class DeepEPWrapper:
    """Unified wrapper over Real DeepEP V1 (`deep_ep.Buffer`) or `vcommPool` SymmEP fallback."""

    def __init__(
        self,
        backend_req: str,
        world_nccl_pg: Any,
        rank: int,
        world_size: int,
        num_nodes: int,
        local_rank: int,
        nvl_mb: int,
        rdma_mb: int,
        device: Any,
    ) -> None:
        self.backend = "none"
        self.ep_buf: Any = None
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.num_nodes = num_nodes
        self.nvl_mb = nvl_mb
        self.rdma_mb = rdma_mb if num_nodes > 1 else 0

        # Real DeepEP V1 test tensors
        self.num_experts = max(64, world_size * 2)
        if self.num_experts % world_size != 0:
            self.num_experts = ((self.num_experts + world_size - 1) // world_size) * world_size
        self.hidden_size = 2048
        self.num_topk = min(4, world_size)
        self.num_tokens = 256
        self.topk_dtype: Any = None
        self.orig_nvl_va: int = 0
        self.orig_rdma_va: int = 0

        # SymmEP fallback handles
        self.pool_lib: Any = None
        self.ibv_lib: Any = None
        self.ibv_ctx: Any = None
        self.ibv_pd: Any = None
        self.ep_pool: Any = None
        self.ep_ptr: Any = None
        self.ep_mr: Any = None
        self.init_rkey: int = 0

        use_real_deepep = False
        local_ws = max(1, world_size // max(1, num_nodes))
        import torch as _t_chk
        smem_optin = int(getattr(_t_chk.cuda.get_device_properties(device), "shared_memory_per_block_optin", 0))
        v1_topo_ok = smem_optin >= 196608 and ((num_nodes == 1) or (world_size > 8 and local_ws == 8 and world_size % 8 == 0))
        if backend_req in ("auto", "v1_hybrid"):
            try:
                import deep_ep  # noqa: F401

                if v1_topo_ok:
                    use_real_deepep = True
                elif backend_req == "v1_hybrid":
                    raise RuntimeError(
                        f"DeepEP V1 normal mode requires 1-node (<=8 GPUs) or multi-node N*8 GPUs (>=16 GPUs), "
                        f"got {num_nodes}x{local_ws}={world_size}."
                    )
            except Exception as exc:
                if backend_req == "v1_hybrid":
                    raise RuntimeError(f"Requested --deepep-backend v1_hybrid but DeepEP init unavailable: {exc}")
                use_real_deepep = False

        if use_real_deepep:
            self._init_real_deepep_v1(world_nccl_pg)
        else:
            self._init_symmep_fallback(local_rank, rdma_mb)

    def _init_real_deepep_v1(self, world_nccl_pg: Any) -> None:
        import deep_ep
        import torch

        align_b = 2 * 1024 * 1024
        num_nvl_bytes = ((self.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b if self.nvl_mb > 0 else 0
        num_rdma_bytes = ((self.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b if self.rdma_mb > 0 else 0
        self.backend = "deepep_v1_hybrid" if num_rdma_bytes > 0 else "deepep_v1_nvl"
        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)

        self.ep_buf = deep_ep.Buffer(
            world_nccl_pg,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            explicitly_destroy=True,
        )
        assert hasattr(self.ep_buf, "_vcomm_adapter"), (
            "Real deep_ep.Buffer was NOT hooked by VComm! Ensure enable_deepep_hook() ran before importing deep_ep."
        )
        rt = getattr(self.ep_buf, "runtime", None)
        if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
            if num_nvl_bytes > 0:
                self.orig_nvl_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, False).data_ptr())
            if num_rdma_bytes > 0:
                self.orig_rdma_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, True).data_ptr())

        # Warmup real DeepEP dispatch + combine to materialize NVLink + NVSHMEM RDMA paths
        ok = self.verify_traffic()
        assert ok, "Initial DeepEP V1 dispatch+combine warmup failed!"

    def _init_symmep_fallback(self, local_rank: int, rdma_mb: int) -> None:
        from eval_subeval1_and_2 import (
            VCommPoolConfigC,
            VCommStableMrC,
            load_vcomm_pool_lib,
            open_local_mlx5_pd,
        )

        self.backend = "vcomm_symmep_pool"
        self.pool_lib = load_vcomm_pool_lib()
        self.ibv_lib, self.ibv_ctx, self.ibv_pd = open_local_mlx5_pd()
        gid_idx = int(os.environ.get("NCCL_IB_GID_INDEX", "3"))
        ib_port = int(os.environ.get("VCOMM_IB_PORT", "1"))
        self.pool_lib.vcommPoolConfigureNicPd(self.ibv_pd, ib_port, gid_idx)

        ep_bytes = max(256, rdma_mb) * 1024 * 1024
        self.rdma_mb = max(256, rdma_mb)
        cfg = VCommPoolConfigC()
        self.pool_lib.vcommPoolDefaultConfig(ctypes.byref(cfg), local_rank)
        cfg.va_slab_cap_bytes = max(ep_bytes + (64 << 20), 2 << 30)
        cfg.max_superslab_bytes = max(ep_bytes, 2 << 30)
        cfg.enable_offload = 1

        self.ep_pool = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolCreate(ctypes.byref(cfg), ctypes.byref(self.ep_pool))
        if rc != 0:
            raise RuntimeError(f"vcommPoolCreate(symmep) failed rc={rc}")
        self.ep_ptr = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolAlloc(self.ep_pool, ep_bytes, 0x04, ctypes.byref(self.ep_ptr), None, None)
        if rc != 0:
            raise RuntimeError(f"vcommPoolAlloc(symmep) failed rc={rc}")
        self.ep_mr = ctypes.POINTER(VCommStableMrC)()
        rc = self.pool_lib.vcommPoolRegMr(self.ep_pool, self.ibv_pd, self.ep_ptr, ep_bytes, 1 | 2 | 4, 2, ctypes.byref(self.ep_mr))
        if rc != 0:
            raise RuntimeError(f"vcommPoolRegMr(symmep) failed rc={rc}")
        self.orig_rdma_va = int(self.ep_ptr.value)
        self.init_rkey = int(self.ep_mr.contents.pub.rkey)

    def get_graph_view_ptr(self) -> int:
        if self.orig_rdma_va:
            return self.orig_rdma_va
        return self.orig_nvl_va

    def pause(self) -> float:
        t0 = time.perf_counter()
        if self.ep_buf is not None:
            self.ep_buf.vcomm_pause()
        elif self.ep_pool is not None:
            rc = int(self.pool_lib.vcommPoolSuspend(self.ep_pool))
            if rc != 0:
                raise RuntimeError(f"vcommPoolSuspend(symmep) failed rc={rc}")
        return (time.perf_counter() - t0) * 1e3

    def resume(self) -> Tuple[float, bool, bool]:
        t0 = time.perf_counter()
        va_ok = True
        rkey_ok = True
        if self.ep_buf is not None:
            res = self.ep_buf.vcomm_resume()
            va_ok = bool(res.get("va_invariant", True))
            rkey_ok = bool(res.get("rkey_invariant", True))
        elif self.ep_pool is not None:
            rc = int(self.pool_lib.vcommPoolResume(self.ep_pool))
            if rc != 0:
                raise RuntimeError(f"vcommPoolResume(symmep) failed rc={rc}")
            va_ok = int(self.ep_ptr.value) == self.orig_rdma_va
            rkey_ok = int(self.ep_mr.contents.pub.rkey) == self.init_rkey
        return (time.perf_counter() - t0) * 1e3, va_ok, rkey_ok

    def verify_traffic(self) -> bool:
        import torch

        if self.ep_buf is None:
            return True
        experts_per_rank = max(1, self.num_experts // self.world_size)
        x = torch.randn((self.num_tokens, self.hidden_size), dtype=torch.bfloat16, device=self.device)
        base = torch.arange(self.num_tokens, device=self.device, dtype=torch.int64).unsqueeze(1)
        offsets = torch.arange(self.num_topk, device=self.device, dtype=torch.int64).unsqueeze(0)
        target_ranks = (base + offsets + self.rank) % self.world_size
        local_e = ((base // max(1, self.world_size)) + (offsets // max(1, self.world_size))) % experts_per_rank
        topk_idx = (target_ranks * experts_per_rank + local_e).to(self.topk_dtype).contiguous()
        topk_w = torch.full((self.num_tokens, self.num_topk), 1.0 / float(self.num_topk), dtype=torch.float32, device=self.device)

        n_rank, n_rdma, n_exp, in_rank, _ = self.ep_buf.get_dispatch_layout(topk_idx, self.num_experts)
        recv_x, _, recv_w, _, handle, _ = self.ep_buf.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_w,
            num_tokens_per_rank=n_rank,
            num_tokens_per_rdma_rank=n_rdma,
            is_token_in_rank=in_rank,
            num_tokens_per_expert=n_exp,
        )
        comb_x, _, _ = self.ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w)
        torch.cuda.synchronize(self.device)
        ok = bool(torch.isfinite(comb_x).all().item())
        del x, topk_idx, topk_w, recv_x, recv_w, handle, comb_x
        return ok

    def destroy(self) -> None:
        if self.ep_buf is not None:
            # Avoid NVSHMEM IBGDA destructor hang on multi-node teardown
            if self.num_nodes <= 1 or os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") == "1":
                self.ep_buf.destroy()
        elif self.ep_pool is not None:
            self.pool_lib.vcommPoolDeregMr(self.ep_mr)
            self.pool_lib.vcommPoolDestroy(self.ep_pool)
            self.ibv_lib.ibv_dealloc_pd(self.ibv_pd)
            self.ibv_lib.ibv_close_device(self.ibv_ctx)


def sum_nccl_host_backup_kb(comm_handles: List[int], hook: Any) -> float:
    """Sum pinned host backup staging bytes across ALL tracked NCCL pools (ncclStatHostArenaPoolBytes=5)."""
    try:
        proc = ctypes.CDLL(None)
        if hasattr(proc, "ncclCommMemStats"):
            fn = proc.ncclCommMemStats
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)]
            fn.restype = ctypes.c_int
            total_b = 0
            for h in comm_handles:
                val = ctypes.c_uint64(0)
                if int(fn(ctypes.c_void_p(h), 5, ctypes.byref(val))) == 0:
                    total_b += int(val.value)
            if total_b > 0:
                return float(total_b) / 1024.0
    except Exception:
        pass
    st = hook.get_mem_stats()
    return float(st.get("host_arena_bytes", 0)) / 1024.0


def suspend_nccl(hook: Any, comm_handles: List[int], opt4_batch: int) -> float:
    from vcomm.nccl_hook import NCCL_SUSPEND_MEM

    t0 = time.perf_counter()
    if opt4_batch:
        # Opt 4 ON: unified multi-pool batch + WithWorld single barrier + fused slab exchange
        hook.suspend_batch(use_world_barrier=True)
    else:
        # Opt 4 OFF: per-communicator serial suspend (1 pool & 1 subgroup barrier at a time)
        for h in comm_handles:
            arr = (ctypes.c_uint64 * 1)(h)
            rc = int(hook._lib.vcomm_pg_suspend_handles(arr, 1, ctypes.c_uint64(0), NCCL_SUSPEND_MEM))
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_suspend_handles(serial, handle={hex(h)}) failed rc={rc}")
    return (time.perf_counter() - t0) * 1e3


def resume_nccl(hook: Any, comm_handles: List[int], opt4_batch: int) -> float:
    t0 = time.perf_counter()
    if opt4_batch:
        # Opt 4 ON: unified multi-pool batch + WithWorld single barrier + parallel UDS GetFd
        hook.resume_batch(use_world_barrier=True)
    else:
        # Opt 4 OFF: per-communicator serial resume (1 pool, 1 AllGather, serial UDS, 1 barrier each)
        for h in comm_handles:
            arr = (ctypes.c_uint64 * 1)(h)
            rc = int(hook._lib.vcomm_pg_resume_handles(arr, 1, ctypes.c_uint64(0)))
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_resume_handles(serial, handle={hex(h)}) failed rc={rc}")
    return (time.perf_counter() - t0) * 1e3


def capture_verification_graph(
    my_groups: List[Tuple[str, Any, List[int]]],
    ep_view_ptr: int,
    device: Any,
) -> Tuple[Any, Any, Any, float]:
    """Capture a lightweight CUDA Graph exercising WORLD (RDMA+P2P), TP (P2P), and DeepEP buffer VA."""
    import torch
    import torch.distributed as dist

    world_pg = my_groups[0][1]
    world_sz = len(my_groups[0][2])
    tp_pg = my_groups[1][1] if len(my_groups) > 1 else None
    tp_sz = len(my_groups[1][2]) if len(my_groups) > 1 else 1

    inp = torch.ones((16384,), dtype=torch.float32, device=device)
    out = torch.zeros_like(inp)
    expected = float(world_sz * tp_sz)

    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))

    def _body() -> None:
        out.copy_(inp)
        dist.all_reduce(out, group=world_pg)
        if tp_pg is not None:
            dist.all_reduce(out, group=tp_pg)
        if ep_view_ptr:
            # Touch invariant DeepEP heap VA inside the captured CUDA Graph
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(ep_view_ptr),
                ctypes.c_void_p(out.data_ptr()),
                4096,
                3,  # cudaMemcpyDeviceToDevice
                ctypes.c_void_p(s.cuda_stream),
            )
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(ep_view_ptr),
                4096,
                3,
                ctypes.c_void_p(s.cuda_stream),
            )

    with torch.cuda.stream(s):
        for _ in range(2):
            _body()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        _body()
    torch.cuda.synchronize(device)
    return g, inp, out, expected


def main() -> None:
    ap = argparse.ArgumentParser(description="VComm Base->Fast 4-Opt Ablation Worker (P2P + RDMA + DeepEP)")
    ap.add_argument("--config", required=True, choices=list(ABLATION_MATRIX.keys()))
    ap.add_argument("--iters", type=int, default=5, help="Total cycles (iter 0 = cold warmup, iters 1..N-1 = steady)")
    ap.add_argument("--nvl-mb", type=int, default=256, help="DeepEP intra-node NVLink buffer size (MB)")
    ap.add_argument("--rdma-mb", type=int, default=1024, help="DeepEP cross-node RDMA buffer size (MB)")
    ap.add_argument("--deepep-backend", choices=["auto", "v1_hybrid", "symmep"], default="auto")
    ap.add_argument("--sleep-alloc-mb", type=int, default=128, help="Transient KV-like tensor alloc during sleep (MB)")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    label, opt1, opt2, opt3, opt4 = ABLATION_MATRIX[args.config]

    # Enforce the exact Layer-2 env switches BEFORE initializing CUDA/NCCL/DeepEP!
    os.environ["VCOMM_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_POOL_OPT_CTRL_COMPACT"] = str(opt1)
    os.environ["VCOMM_POOL_OPT_SUPERSLAB"] = str(opt2)
    os.environ["VCOMM_POOL_OPT_UMBRELLA"] = str(opt3)
    os.environ["VCOMM_POOL_OPT_BATCH"] = str(opt4)
    os.environ.setdefault("VCOMM_POOL_STATEFUL_RESIDENT_MB", "0")

    # Install DeepEP hook BEFORE importing deep_ep
    from vcomm.deepep_hook import enable_deepep_hook
    from vcomm.nccl_hook import VCommProcessGroupHook

    enable_deepep_hook()

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    phys_dev = local_rank % max(1, torch.cuda.device_count())
    torch.cuda.set_device(phys_dev)
    device = torch.device(f"cuda:{phys_dev}")

    # Pure CPU Gloo default group so cluster barriers never touch suspended NCCL communicators
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    # Only global Rank 0 emits [VCOMM_RESUME_PROF] lines so both Zero-SSH and torchrun logs parse cleanly
    if rank != 0:
        os.environ["VCOMM_RESUME_PROF"] = "0"

    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    hbm_base = gpu_used_mb()

    # 1. Create & warmup ONE fixed orthogonal NCCL setting (P2P + RDMA + NVLS + Control Plane)
    nccl_groups = build_single_mixed_setting_groups(rank, world_size, local_world_size, num_nodes)
    warmup_nccl_groups(nccl_groups, rank, device)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_nccl = gpu_used_mb()
    nccl_hbm_mb = max(0.0, hbm_after_nccl - hbm_base)

    # 2. Allocate & warmup DeepEP buffer (NVLink IPC + Cross-Node RDMA Symmetric Heap)
    world_nccl_pg = nccl_groups[0][1]
    ep_wrap = DeepEPWrapper(
        backend_req=args.deepep_backend,
        world_nccl_pg=world_nccl_pg,
        rank=rank,
        world_size=world_size,
        num_nodes=num_nodes,
        local_rank=phys_dev,
        nvl_mb=args.nvl_mb,
        rdma_mb=args.rdma_mb,
        device=device,
    )

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_ep = gpu_used_mb()
    deepep_hbm_mb = max(0.0, hbm_after_ep - hbm_after_nccl)
    active_hbm_mb = max(1.0, hbm_after_ep - hbm_base)

    # 3. Pre-capture verification CUDA Graph (RDMA WORLD + P2P TP + DeepEP buffer VA)
    # Keep graph_inp alive so `_` in later loops does not release the static CUDA Graph input tensor!
    cap_graph, graph_inp, graph_out, graph_expected = capture_verification_graph(
        nccl_groups, ep_wrap.get_graph_view_ptr(), device
    )
    assert graph_inp is not None
    verify_buf = torch.ones((4096,), dtype=torch.float32, device=device)

    hook = VCommProcessGroupHook(device_id=phys_dev)
    tracked_comms = hook.list_comms()
    comm_handles = [c.handle for c in tracked_comms]
    if not comm_handles:
        raise RuntimeError("No NCCL communicators tracked by libvcomm_pg_hook.so! Check LD_PRELOAD.")

    # Measure steady-state suspend/resume cycles (iter 0 = cold coalescing, iters 1..N-1 = steady)
    n_iters = max(2, int(args.iters))
    nccl_susp_list: List[float] = []
    nccl_res_list: List[float] = []
    ep_susp_list: List[float] = []
    ep_res_list: List[float] = []
    susp_list: List[float] = []
    res_list: List[float] = []
    tot_list: List[float] = []

    reclaimed_mb = 0.0
    host_backup_kb = 0.0
    graph_pass = 1
    nccl_ok = 1
    deepep_ok = 1
    va_inv_ok = 1
    rkey_inv_ok = 1

    if rank == 0:
        print(
            f"\n=== [{args.config}] {label} | opts=({opt1},{opt2},{opt3},{opt4}) | "
            f"{num_nodes}x{local_world_size}={world_size} GPUs | NCCL groups={[n for n, _, _ in nccl_groups]} "
            f"(tracked={len(comm_handles)}) | DeepEP={ep_wrap.backend} ===",
            flush=True,
        )

    for it in range(n_iters):
        torch.cuda.synchronize(device)
        dist.barrier()
        hbm_pre = gpu_used_mb()

        # --- SUSPEND (DeepEP -> NCCL) ---
        t_s0 = time.perf_counter()
        ep_s_ms = ep_wrap.pause()
        nccl_s_ms = suspend_nccl(hook, comm_handles, opt4_batch=opt4)
        torch.cuda.synchronize(device)
        dist.barrier()
        t_s1 = time.perf_counter()
        total_s_ms = (t_s1 - t_s0) * 1e3

        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        hbm_sleep = gpu_used_mb()
        reclaimed_mb = max(reclaimed_mb, max(0.0, hbm_pre - hbm_sleep))

        if it == 1 or (it == 0 and n_iters == 1):
            host_backup_kb = sum_nccl_host_backup_kb(comm_handles, hook)

        # Prove reclaimed HBM is genuinely usable during sleep (Rollout KV allocation sanity test)
        if args.sleep_alloc_mb > 0:
            kv_probe = torch.empty((args.sleep_alloc_mb * 1024 * 1024 // 2,), dtype=torch.bfloat16, device=device)
            kv_probe.fill_(1.0)
            torch.cuda.synchronize(device)
            del kv_probe
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

        dist.barrier()

        # --- RESUME (NCCL -> DeepEP) ---
        t_r0 = time.perf_counter()
        nccl_r_ms = resume_nccl(hook, comm_handles, opt4_batch=opt4)
        ep_r_ms, va_ok, rkey_ok = ep_wrap.resume()
        torch.cuda.synchronize(device)
        dist.barrier()
        t_r1 = time.perf_counter()
        total_r_ms = (t_r1 - t_r0) * 1e3

        if not va_ok:
            va_inv_ok = 0
        if not rkey_ok:
            rkey_inv_ok = 0

        # Post-resume verification 1: Pre-captured CUDA Graph replay (0 re-capture)
        graph_out.zero_()
        cap_graph.replay()
        torch.cuda.synchronize(device)
        g_err = float((graph_out - graph_expected).abs().max().item())
        if g_err > 1e-3:
            graph_pass = 0

        # Post-resume verification 2: Live AllReduce across ALL 5 NCCL groups
        for _, pg, grp_ranks in nccl_groups:
            verify_buf.fill_(1.0)
            dist.all_reduce(verify_buf, group=pg)
            torch.cuda.synchronize(device)
            if abs(float(verify_buf[0].item()) - float(len(grp_ranks))) > 1e-3:
                nccl_ok = 0

        # Post-resume verification 3: Live DeepEP dispatch + combine
        if not ep_wrap.verify_traffic():
            deepep_ok = 0

        if it >= 1:
            nccl_susp_list.append(nccl_s_ms)
            nccl_res_list.append(nccl_r_ms)
            ep_susp_list.append(ep_s_ms)
            ep_res_list.append(ep_r_ms)
            susp_list.append(total_s_ms)
            res_list.append(total_r_ms)
            tot_list.append(total_s_ms + total_r_ms)

        if rank == 0:
            tag = "COLD" if it == 0 else f"STEADY#{it}"
            print(
                f"  [{tag:8s}] Susp={total_s_ms:8.2f} ms (NCCL {nccl_s_ms:7.2f} + EP {ep_s_ms:6.2f}) | "
                f"Res={total_r_ms:8.2f} ms (NCCL {nccl_r_ms:7.2f} + EP {ep_r_ms:6.2f}) | "
                f"Tot={total_s_ms + total_r_ms:8.2f} ms | "
                f"HBM {hbm_pre:.0f}->{hbm_sleep:.0f} MB (-{max(0.0, hbm_pre - hbm_sleep):.0f} MB) | "
                f"GraphErr={g_err:.1e}",
                flush=True,
            )

    reclaimed_mb = min(reclaimed_mb, active_hbm_mb)
    residual_mb = max(0.0, active_hbm_mb - reclaimed_mb)
    reclaim_pct = 100.0 * reclaimed_mb / max(1e-6, active_hbm_mb)

    med_nccl_s = statistics.median(nccl_susp_list)
    med_nccl_r = statistics.median(nccl_res_list)
    med_ep_s = statistics.median(ep_susp_list)
    med_ep_r = statistics.median(ep_res_list)
    med_s = statistics.median(susp_list)
    med_r = statistics.median(res_list)
    med_tot = statistics.median(tot_list)
    p99_tot = percentile(tot_list, 0.99)
    eff_bw = (reclaimed_mb / 1024.0) / max(1e-6, med_tot / 1e3)

    all_ok = bool(graph_pass and nccl_ok and deepep_ok and va_inv_ok and rkey_inv_ok)
    status = "PASS" if all_ok else "FAIL"

    csv_row = (
        f"{args.config},{label},{opt1},{opt2},{opt3},{opt4},"
        f"{world_size},{num_nodes},{len(nccl_groups)},{ep_wrap.backend},{args.nvl_mb},{ep_wrap.rdma_mb},"
        f"{active_hbm_mb:.1f},{nccl_hbm_mb:.1f},{deepep_hbm_mb:.1f},{reclaimed_mb:.1f},{reclaim_pct:.2f},{residual_mb:.1f},"
        f"{host_backup_kb:.1f},{med_nccl_s:.2f},{med_nccl_r:.2f},{med_ep_s:.2f},{med_ep_r:.2f},"
        f"{med_s:.2f},{med_r:.2f},{med_tot:.2f},{p99_tot:.2f},{eff_bw:.2f},"
        f"{graph_pass},{nccl_ok},{deepep_ok},{va_inv_ok},{rkey_inv_ok},{status}"
    )

    if rank == 0:
        print(f"CSV_ABL,{csv_row}", flush=True)
        if args.out_json:
            payload = {
                "config": args.config,
                "label": label,
                "opt1_compact": opt1,
                "opt2_superslab": opt2,
                "opt3_umbrella": opt3,
                "opt4_batch": opt4,
                "opts": {"opt1": opt1, "opt2": opt2, "opt3": opt3, "opt4": opt4},
                "world_size": world_size,
                "num_nodes": num_nodes,
                "local_world_size": local_world_size,
                "nccl_groups": len(nccl_groups),
                "nccl_group_names": [n for n, _, _ in nccl_groups],
                "tracked_comms": len(comm_handles),
                "deepep_backend": ep_wrap.backend,
                "nvl_mb": args.nvl_mb,
                "rdma_mb": ep_wrap.rdma_mb,
                "active_hbm_mb": round(active_hbm_mb, 1),
                "nccl_hbm_mb": round(nccl_hbm_mb, 1),
                "deepep_hbm_mb": round(deepep_hbm_mb, 1),
                "reclaimed_mb": round(reclaimed_mb, 1),
                "reclaim_pct": round(reclaim_pct, 2),
                "residual_mb": round(residual_mb, 1),
                "host_backup_kb": round(host_backup_kb, 1),
                "nccl_susp_ms": round(med_nccl_s, 2),
                "nccl_res_ms": round(med_nccl_r, 2),
                "deepep_susp_ms": round(med_ep_s, 2),
                "deepep_res_ms": round(med_ep_r, 2),
                "suspend_ms": round(med_s, 2),
                "resume_ms": round(med_r, 2),
                "total_ms": round(med_tot, 2),
                "p99_total_ms": round(p99_tot, 2),
                "eff_bw_gibs": round(eff_bw, 2),
                "graph_pass": graph_pass,
                "nccl_ok": nccl_ok,
                "deepep_ok": deepep_ok,
                "va_invariant": va_inv_ok,
                "rkey_invariant": rkey_inv_ok,
                "status": status,
                "csv_row": csv_row,
            }
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier()
    torch.cuda.synchronize(device)

    # Avoid NVSHMEM IBGDA destructor hang on multi-node DeepEP teardown, while ensuring
    # all worker ranks finish cleanly before Rank 0 closes the default TCPStore.
    if ep_wrap.ep_buf is not None and num_nodes > 1 and os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") != "1":
        try:
            store = getattr(dist.distributed_c10d, "_get_default_store", lambda: None)()
            if store is not None and world_size > 1:
                cnt = store.add("vcomm_abl_exit_ready", 1)
                if cnt == world_size:
                    store.set("vcomm_abl_exit_go", "1")
                else:
                    store.wait(["vcomm_abl_exit_go"])
                if rank != 0:
                    store.add("vcomm_abl_exit_ack", 1)
                else:
                    deadline = time.monotonic() + 5.0
                    while time.monotonic() < deadline:
                        if store.add("vcomm_abl_exit_ack", 0) >= world_size - 1:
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
        os._exit(0 if all_ok else 1)

    # Release captured CUDA Graph BEFORE destroying NCCL communicators & EP pools:
    # NCCL 2.27+ ncclCommDestroy blocks on comm->usingCudaGraph until cudaGraphExecDestroy runs!
    cap_graph.reset()
    del cap_graph, graph_inp, graph_out
    import gc
    gc.collect()
    torch.cuda.synchronize(device)
    dist.barrier()

    ep_wrap.destroy()
    for _, pg, _ in reversed(nccl_groups):
        dist.destroy_process_group(pg)
    dist.destroy_process_group()
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
