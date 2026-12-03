#!/usr/bin/env python3
"""
4x8 H20 (32 GPUs) Multi-Memory-Type Reclamation Benchmark: Ant_AMem vs VComm
(with optional Upstream_NCCL_232 & Destroy_Recreate baselines).

Evaluates GPU HBM reclamation size & Suspend/Resume latency across 4 distinct
communication memory categories on ALL 32 GPUs simultaneously:

  1. `G1_P2P`         : Pure Intra-Node NVLink P2P Memory (0 cross-node peers, 0 B RDMA)
                        5 intra-node P2P groups/node across all 4x8=32 GPUs:
                        `tp_intra8_0`, `tp_intra8_1`, `tp_intra4`, `cp_intra2`, `etp_intra2`.
  2. `G2_RDMA_Buffer` : Pure Cross-Node GPUDirect RDMA Buffer Memory (0 intra-node peers, 0 B P2P)
                        6 cross-node RoCEv2 RDMA groups/GPU across all 4x8=32 GPUs:
                        3 rail-aligned PP/DP groups + 3 staggered cross-rail PXN groups.
  3. `G3_DeepEP`      : Pure Real DeepEP (`deep_ep.Buffer` V1 Hybrid) Memory (0 live NCCL comms)
                        Intra-node NVLink CUDA IPC + Cross-node NVSHMEM IBGDA Symmetric RDMA Heap,
                        verified with real MoE `dispatch` + `combine` before & after every cycle.
  4. `G4_All_Mix`     : Full-Stack Mix of ALL Memory Types (`P2P + RDMA Buffer + Hybrid NCCL + DeepEP`)
                        10 orthogonal 5D-Parallel + Colocated RL NCCL groups + Real `deep_ep.Buffer`,
                        verified with pre-captured CUDA Graph replay + AllReduce + DeepEP traffic.
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import os
import signal
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

faulthandler.enable(all_threads=True)
try:
    faulthandler.register(signal.SIGUSR1, all_threads=True)
except Exception:
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), str(Path(__file__).resolve().parent)):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


GROUP_ALIASES: Dict[str, str] = {
    "p2p": "G1_P2P",
    "G1_P2P": "G1_P2P",
    "G1_1N8G_P2P": "G1_P2P",
    "rdma": "G2_RDMA_Buffer",
    "rdma_buffer": "G2_RDMA_Buffer",
    "G2_RDMA_Buffer": "G2_RDMA_Buffer",
    "G2_4N32G_NCCL_RDMA": "G2_RDMA_Buffer",
    "deepep": "G3_DeepEP",
    "G3_DeepEP": "G3_DeepEP",
    "G3_4N32G_SymmEP_4GB": "G3_DeepEP",
    "deepep_v2": "G5_DeepEP_V2",
    "deepepv2": "G5_DeepEP_V2",
    "G5_DeepEP_V2": "G5_DeepEP_V2",
    "G5_4N32G_DeepEP_V2": "G5_DeepEP_V2",
    "mix": "G4_All_Mix",
    "all_mix": "G4_All_Mix",
    "G4_All_Mix": "G4_All_Mix",
    "G4_4N32G_Full_MoE": "G4_All_Mix",
}

CSV_CMP_HEADER = (
    "group_id,memory_type,transports,num_gpus,system,"
    "active_hbm_mb,nccl_hbm_mb,deepep_hbm_mb,"
    "reclaimed_mb,cluster_reclaimed_gib,reclaim_pct,leaked_mb,"
    "suspend_ms,resume_ms,total_ms,p99_total_ms,"
    "nccl_susp_ms,deepep_susp_ms,nccl_res_ms,deepep_res_ms,"
    "eff_bw_gibs,va_invariant,rkey_invariant,status"
)


@dataclass
class CommGroupSpec:
    name: str
    role: str      # "pure_p2p" | "pure_rdma" | "hybrid_rdma_p2p"
    pattern: str   # collective warmup pattern
    pg: Any
    ranks: List[int]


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


def _staggered_cross_node_partitions(num_nodes: int, local_world_size: int, shift_step: int = 1) -> List[List[int]]:
    """Exact cross-node partitions where every rank has ZERO intra-node peers:
    r(n, g) = n * L + ((g + shift_step * n) % L).
    """
    groups: List[List[int]] = []
    for g in range(local_world_size):
        grp = [n * local_world_size + ((g + shift_step * n) % local_world_size) for n in range(num_nodes)]
        groups.append(grp)
    return groups


def build_nccl_groups_for_category(
    canon_gid: str,
    rank: int,
    world_size: int,
    local_world_size: int,
    num_nodes: int,
    rdma_groups_cnt: int = 6,
) -> List[CommGroupSpec]:
    import torch.distributed as dist

    specs: List[Tuple[str, str, str, List[List[int]]]] = []

    if canon_gid == "G1_P2P":
        # 100% Pure Intra-Node NVLink P2P across all nodes simultaneously (0 cross-node peers!)
        if local_world_size >= 2:
            specs.append(("tp_intra_full_0", "pure_p2p", "p2p_nvl_multihop", _partition_ranks(world_size, local_world_size, stride=1)))
            specs.append(("tp_intra_full_1", "pure_p2p", "p2p_tp_a2a", _partition_ranks(world_size, local_world_size, stride=1)))
        tp4 = min(4, local_world_size)
        if tp4 >= 2:
            specs.append(("tp_intra4", "pure_p2p", "p2p_tp_a2a", _partition_ranks(world_size, tp4, stride=1)))
        if local_world_size >= 2:
            specs.append(("cp_intra2_p2p", "pure_p2p", "p2p_pair_ag", _partition_ranks(world_size, 2, stride=1)))
        if local_world_size >= 4:
            specs.append(("etp_intra2_p2p", "pure_p2p", "p2p_pair_ar", _partition_ranks(world_size, 2, stride=2)))

    elif canon_gid == "G2_RDMA_Buffer":
        # 100% Pure Cross-Node GPUDirect RDMA across all nodes (0 intra-node peers -> 0 B P2P / 0 B NVLS!)
        if num_nodes >= 2:
            n_rail = max(1, rdma_groups_cnt // 2)
            n_xrail = max(1, rdma_groups_cnt - n_rail)
            for k in range(n_rail):
                specs.append((
                    f"pp_rdma_rail_{k}",
                    "pure_rdma",
                    "rdma_pp_a2a",
                    _partition_ranks(world_size, num_nodes, stride=local_world_size),
                ))
            for k in range(n_xrail):
                step = (k % max(1, local_world_size - 1)) + 1 if local_world_size > 1 else 0
                specs.append((
                    f"edp_rdma_xrail_{k}",
                    "pure_rdma",
                    "rdma_pp_a2a",
                    _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=step),
                ))
        else:
            # Single-node fallback for local dry-run testing
            stride = max(1, local_world_size // 2)
            for k in range(rdma_groups_cnt):
                specs.append((f"rdma_fallback_{k}", "pure_rdma", "rdma_pp_a2a", _partition_ranks(world_size, 2, stride=stride)))

    elif canon_gid == "G4_All_Mix":
        # Full 10-Group 5D-Parallel + Colocated RL Stack: Pure P2P + Pure RDMA + Hybrid RDMA/P2P
        tp4 = min(4, local_world_size) if local_world_size >= 4 else max(2, local_world_size)
        specs.append(("world_global", "hybrid_rdma_p2p", "allreduce_ring_p2p", [list(range(world_size))]))
        if tp4 >= 2 and tp4 <= world_size:
            specs.append(("tp_intra4", "pure_p2p", "p2p_tp_a2a", _partition_ranks(world_size, tp4, stride=1)))
        if local_world_size >= 8 and local_world_size <= world_size:
            specs.append(("tp_intra8_nvl", "pure_p2p", "p2p_nvl_multihop", _partition_ranks(world_size, local_world_size, stride=1)))
        if local_world_size >= 2:
            specs.append(("cp_intra2_p2p", "pure_p2p", "p2p_pair_ag", _partition_ranks(world_size, 2, stride=1)))
        if local_world_size >= 4:
            specs.append(("etp_intra2_p2p", "pure_p2p", "p2p_pair_ar", _partition_ranks(world_size, 2, stride=2)))
        if num_nodes >= 2:
            specs.append(("pp_rdma_rail", "pure_rdma", "rdma_pp_a2a", _partition_ranks(world_size, num_nodes, stride=local_world_size)))
            if local_world_size >= 2:
                specs.append(("edp_rdma_xrail", "pure_rdma", "rdma_pp_a2a", _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=1)))
            dp_size = max(2, world_size // max(1, tp4))
            specs.append(("dp_attn_rdma", "hybrid_rdma_p2p", "fsdp_rs_ag_ar", _partition_ranks(world_size, dp_size, stride=tp4)))
            if num_nodes >= 4 and local_world_size >= 8 and (local_world_size % 2 == 0):
                # 8-GPU Hybrid (2 intra-node NVLink peers x 4 nodes) across all 4 nodes:
                # orthogonal to dp_attn_rdma & tp_intra4, avoids >128 concurrent TCP SYN backlog overflow
                ep_parts: List[List[int]] = []
                half_l = local_world_size // 2
                for n_base in range(0, num_nodes, 4):
                    n_chunk = list(range(n_base, min(num_nodes, n_base + 4)))
                    for b in (0, half_l):
                        for off in range(0, half_l, 2):
                            pair = (b + off, b + off + 1) if (b + off + 2 > half_l) else (b + off, b + off + 2)
                            if half_l == 4:
                                pair = (b + (0 if off == 0 else 1), b + (2 if off == 0 else 3))
                            ep_parts.append([nd * local_world_size + g for nd in n_chunk for g in pair])
            else:
                ep_size = min(8, world_size)
                ep_stride = max(1, world_size // ep_size)
                ep_parts = _partition_ranks(world_size, ep_size, stride=ep_stride)
            specs.append(("ep_moe_hybrid", "hybrid_rdma_p2p", "moe_alltoall_ar", ep_parts))
            specs.append(("rl_wsync_bcast", "hybrid_rdma_p2p", "wsync_bcast_ar", [list(range(world_size))]))
        else:
            if world_size >= 4:
                specs.append(("dp_intra", "pure_p2p", "fsdp_rs_ag_ar", _partition_ranks(world_size, max(2, world_size // tp4), stride=tp4)))
            specs.append(("ep_moe_nvl", "pure_p2p", "moe_alltoall_ar", [list(range(world_size))]))
            specs.append(("rl_wsync_bcast", "pure_p2p", "wsync_bcast_ar", [list(range(world_size))]))

    my_groups: List[CommGroupSpec] = []
    for name, role, pattern, partitions in specs:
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
            my_groups.append(CommGroupSpec(name=name, role=role, pattern=pattern, pg=my_pg, ranks=my_ranks))
    return my_groups


def warmup_nccl_groups(my_groups: List[CommGroupSpec], rank: int, device: Any) -> None:
    """Materialize every NCCL protocol (LL/LL128/SIMPLE) and transport channel (NVLink P2P / RoCEv2 RDMA)."""
    os.environ.setdefault("NCCL_PXN_DISABLE", "1")

    import torch
    import torch.distributed as dist

    if not my_groups:
        return

    buf_ll = torch.ones((1024,), dtype=torch.float32, device=device)
    buf_ll128 = torch.ones((32768,), dtype=torch.float32, device=device)
    buf_simple = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)
    p2p_send = torch.full((256 * 1024,), float(rank + 1), dtype=torch.float32, device=device)
    p2p_recv = torch.empty_like(p2p_send)

    for g in my_groups:
        pg = g.pg
        grp_ranks = g.ranks
        gsz = len(grp_ranks)
        pos = grp_ranks.index(rank)

        dist.all_reduce(buf_ll, group=pg)
        dist.all_reduce(buf_ll128, group=pg)
        dist.all_reduce(buf_simple, group=pg)

        dst_next = grp_ranks[(pos + 1) % gsz]
        src_prev = grp_ranks[(pos - 1) % gsz]
        reqs = dist.batch_isend_irecv(
            [
                dist.P2POp(dist.isend, p2p_send, dst_next, group=pg),
                dist.P2POp(dist.irecv, p2p_recv, src_prev, group=pg),
            ]
        )
        for req in reqs:
            req.wait()

        if g.pattern == "p2p_nvl_multihop" and gsz >= 4:
            dst2 = grp_ranks[(pos + 2) % gsz]
            src2 = grp_ranks[(pos - 2) % gsz]
            reqs2 = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, p2p_send, dst2, group=pg),
                    dist.P2POp(dist.irecv, p2p_recv, src2, group=pg),
                ]
            )
            for req in reqs2:
                req.wait()

        if g.pattern == "rdma_pp_a2a" and gsz >= 2:
            reqs_rev = dist.batch_isend_irecv(
                [
                    dist.P2POp(dist.isend, p2p_send, src_prev, group=pg),
                    dist.P2POp(dist.irecv, p2p_recv, dst_next, group=pg),
                ]
            )
            for req in reqs_rev:
                req.wait()
            a2a_in = torch.ones((gsz * 65536,), dtype=torch.float32, device=device)
            a2a_out = torch.empty_like(a2a_in)
            dist.all_to_all_single(a2a_out, a2a_in, group=pg)
            del a2a_in, a2a_out

        if g.pattern in ("p2p_tp_a2a", "p2p_nvl_multihop", "fsdp_rs_ag_ar"):
            shard_elems = 65536
            rs_in = torch.ones((gsz * shard_elems,), dtype=torch.float32, device=device)
            rs_out = torch.empty((shard_elems,), dtype=torch.float32, device=device)
            ag_out = torch.empty_like(rs_in)
            dist.reduce_scatter_tensor(rs_out, rs_in, group=pg)
            dist.all_gather_into_tensor(ag_out, rs_out, group=pg)
            del rs_in, rs_out, ag_out

        if g.pattern == "p2p_pair_ag":
            shard_elems = 65536
            ag_in = torch.ones((shard_elems,), dtype=torch.float32, device=device)
            ag_out = torch.empty((gsz * shard_elems,), dtype=torch.float32, device=device)
            dist.all_gather_into_tensor(ag_out, ag_in, group=pg)
            del ag_in, ag_out

        if g.pattern in ("p2p_tp_a2a", "moe_alltoall_ar"):
            for step in range(1, gsz):
                d_r = grp_ranks[(pos + step) % gsz]
                s_r = grp_ranks[(pos - step) % gsz]
                reqs_s = dist.batch_isend_irecv(
                    [
                        dist.P2POp(dist.isend, p2p_send, d_r, group=pg),
                        dist.P2POp(dist.irecv, p2p_recv, s_r, group=pg),
                    ]
                )
                for rq in reqs_s:
                    rq.wait()
            a2a_in = torch.ones((gsz * 32768,), dtype=torch.float32, device=device)
            a2a_out = torch.empty_like(a2a_in)
            dist.all_to_all_single(a2a_out, a2a_in, group=pg)
            del a2a_in, a2a_out

        if g.pattern == "wsync_bcast_ar":
            bcast_buf = torch.full((1024 * 1024,), 1.0, dtype=torch.bfloat16, device=device)
            dist.broadcast(bcast_buf, src=grp_ranks[0], group=pg)
            del bcast_buf

        torch.cuda.synchronize(device)
        dist.barrier()

    del buf_ll, buf_ll128, buf_simple, p2p_send, p2p_recv
    torch.cuda.empty_cache()


class RealOrSymmDeepEPController:
    """Manages Real `deep_ep.Buffer` (V1 Hybrid) or `deep_ep.ElasticBuffer` (V2 NCCL GIN) across VComm & baselines."""

    def __init__(
        self,
        system_name: str,
        backend_req: str,
        bootstrap_pg: Any,
        gloo_world_pg: Any,
        rank: int,
        world_size: int,
        num_nodes: int,
        local_rank: int,
        nvl_mb: int,
        rdma_mb: int,
        device: Any,
        ep_version: str = "v1",
    ) -> None:
        self.system_name = system_name
        self.ep_version = ep_version
        self.backend = "none"
        self.ep_buf: Any = None
        self._v2_nccl_pg: Any = None
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.num_nodes = num_nodes
        self.nvl_mb = nvl_mb
        self.rdma_mb = rdma_mb if num_nodes > 1 else 0

        self.num_experts = max(64, world_size * 2)
        if self.num_experts % world_size != 0:
            self.num_experts = ((self.num_experts + world_size - 1) // world_size) * world_size
        self.hidden_size = 2048
        self.num_topk = min(4, world_size)
        self.num_tokens = 256
        self.topk_dtype: Any = None
        self.orig_nvl_va: int = 0
        self.orig_rdma_va: int = 0

        self.pool_lib: Any = None
        self.ibv_lib: Any = None
        self.ibv_ctx: Any = None
        self.ibv_pd: Any = None
        self.ep_pool: Any = None
        self.ep_ptr: Any = None
        self.ep_mr: Any = None
        self.init_rkey: int = 0

        if self.ep_version == "v2":
            self._init_real_deepep_v2()
            return

        use_real = False
        if backend_req in ("auto", "v1_hybrid"):
            try:
                import deep_ep  # noqa: F401

                use_real = True
            except Exception as exc:
                if backend_req == "v1_hybrid":
                    raise RuntimeError(f"Requested --deepep-backend=v1_hybrid but `import deep_ep` failed: {exc}")
                use_real = False

        if use_real:
            self._init_real_deepep(bootstrap_pg, gloo_world_pg)
        else:
            self._init_symmep_fallback(local_rank, max(256, rdma_mb))

    def _init_real_deepep(self, bootstrap_pg: Any, gloo_world_pg: Any) -> None:
        import deep_ep
        import torch
        import torch.distributed as dist

        # DeepEP V1 Normal mode (`low_latency_mode=False`) asserts `num_nvl_bytes/num_rdma_bytes <= INT_MAX` (2047 MiB)
        align_b = 2 * 1024 * 1024
        max_v1_normal_b = 2040 * 1024 * 1024
        num_nvl_bytes = min(max_v1_normal_b, ((self.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b) if self.nvl_mb > 0 else 0
        num_rdma_bytes = min(max_v1_normal_b, ((self.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b) if self.rdma_mb > 0 else 0

        for fn_name in ("get_dispatch_config", "get_combine_config"):
            fn = getattr(deep_ep.Buffer, fn_name, None)
            if callable(fn):
                try:
                    cfg = fn(self.world_size)
                    if num_nvl_bytes > 0 and hasattr(cfg, "get_nvl_buffer_size_hint"):
                        h_nvl = int(cfg.get_nvl_buffer_size_hint(self.hidden_size * 2, self.world_size))
                        num_nvl_bytes = min(max_v1_normal_b, max(num_nvl_bytes, ((h_nvl + align_b - 1) // align_b) * align_b))
                    if num_rdma_bytes > 0 and hasattr(cfg, "get_rdma_buffer_size_hint"):
                        h_rdma = int(cfg.get_rdma_buffer_size_hint(self.hidden_size * 2, self.world_size))
                        num_rdma_bytes = min(max_v1_normal_b, max(num_rdma_bytes, ((h_rdma + align_b - 1) // align_b) * align_b))
                except Exception:
                    pass

        self.nvl_mb = num_nvl_bytes // (1024 * 1024)
        self.rdma_mb = num_rdma_bytes // (1024 * 1024)
        self.backend = "deepep_v1_hybrid" if num_rdma_bytes > 0 else "deepep_v1_nvl"
        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)

        temp_boot_pg = None
        target_pg = bootstrap_pg
        if target_pg is None:
            needs_nccl_boot = False
            try:
                import inspect

                ep_file = Path(inspect.getfile(deep_ep))
                buf_py = ep_file.with_name("buffer.py")
                src_txt = buf_py.read_text(encoding="utf-8", errors="ignore") if buf_py.is_file() else ep_file.read_text(encoding="utf-8", errors="ignore")
                if ("dist.all_gather(" in src_txt or "dist.broadcast(" in src_txt or ".allgather(" in src_txt):
                    needs_nccl_boot = True
            except Exception:
                needs_nccl_boot = True

            if needs_nccl_boot:
                temp_boot_pg = dist.new_group(ranks=list(range(self.world_size)), backend="nccl")
                target_pg = temp_boot_pg
            else:
                target_pg = gloo_world_pg

        self.ep_buf = deep_ep.Buffer(
            target_pg,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=False,
            explicitly_destroy=True,
        )

        if temp_boot_pg is not None:
            try:
                self.ep_buf.group = gloo_world_pg
            except Exception:
                pass
            ad = getattr(self.ep_buf, "_vcomm_adapter", None)
            if ad is not None:
                ad.group = gloo_world_pg
            dist.destroy_process_group(temp_boot_pg)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(self.device)

        if self.system_name == "VComm":
            assert hasattr(self.ep_buf, "_vcomm_adapter"), (
                "VComm mode expected hooked deep_ep.Buffer! Ensure enable_deepep_hook() ran before importing deep_ep."
            )
        else:
            assert not hasattr(self.ep_buf, "_vcomm_adapter"), (
                f"{self.system_name} baseline accidentally loaded VComm DeepEP hook!"
            )

        rt = getattr(self.ep_buf, "runtime", None)
        if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
            if num_nvl_bytes > 0:
                self.orig_nvl_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, False).data_ptr())
            if num_rdma_bytes > 0:
                self.orig_rdma_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, True).data_ptr())

        assert self.verify_traffic(), "Initial DeepEP dispatch+combine warmup failed!"

    def _init_real_deepep_v2(self) -> None:
        import inspect
        import deep_ep
        import torch
        import torch.distributed as dist

        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)
        self._v2_nccl_pg = dist.new_group(ranks=list(range(self.world_size)), backend="nccl")

        align_b = 2 * 1024 * 1024
        req_mb = (self.nvl_mb + self.rdma_mb) if (self.nvl_mb > 0 and self.rdma_mb > 0) else max(self.nvl_mb, self.rdma_mb)
        req_bytes = ((max(256, req_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b

        if hasattr(deep_ep, "ElasticBuffer"):
            hint_b = int(
                deep_ep.ElasticBuffer.get_buffer_size_hint(
                    self._v2_nccl_pg,
                    num_max_tokens_per_rank=self.num_tokens,
                    hidden=self.hidden_size,
                    num_topk=self.num_topk,
                    allow_hybrid_mode=True,
                )
            )
            sym_bytes = max(req_bytes, ((hint_b + align_b - 1) // align_b) * align_b)
            self.ep_buf = deep_ep.ElasticBuffer(
                self._v2_nccl_pg,
                num_bytes=sym_bytes,
                num_max_tokens_per_rank=self.num_tokens,
                hidden=self.hidden_size,
                num_topk=self.num_topk,
                deterministic=True,
                allow_hybrid_mode=True,
                explicitly_destroy=True,
            )
            self.backend = "deepep_v2_elastic_gin"
        elif hasattr(deep_ep, "EPBuffer"):
            ep_cls = deep_ep.EPBuffer
            hint_b = req_bytes
            if hasattr(ep_cls, "get_buffer_size_hint"):
                try:
                    hint_b = int(
                        ep_cls.get_buffer_size_hint(
                            self._v2_nccl_pg,
                            num_max_tokens_per_rank=self.num_tokens,
                            hidden=self.hidden_size,
                            num_topk=self.num_topk,
                            allow_hybrid_mode=True,
                        )
                    )
                except TypeError:
                    hint_b = req_bytes
            sym_bytes = max(req_bytes, ((hint_b + align_b - 1) // align_b) * align_b)
            sig = inspect.signature(ep_cls.__init__)
            cand_kw: Dict[str, Any] = {
                "num_bytes": sym_bytes,
                "num_max_tokens_per_rank": self.num_tokens,
                "hidden": self.hidden_size,
                "num_experts": self.num_experts,
                "num_topk": self.num_topk,
                "deterministic": True,
                "allow_hybrid_mode": True,
                "explicitly_destroy": True,
            }
            valid_kw = {k: v for k, v in cand_kw.items() if k in sig.parameters}
            self.ep_buf = ep_cls(self._v2_nccl_pg, **valid_kw)
            self.backend = "deepep_v2_epbuffer_gin"
        else:
            raise RuntimeError("DeepEP V2 (`ElasticBuffer` or `EPBuffer`) is not available in installed `deep_ep`!")

        self.nvl_mb = 0
        self.rdma_mb = sym_bytes // (1024 * 1024)
        if self.system_name == "VComm":
            assert hasattr(self.ep_buf, "_vcomm_adapter"), (
                "VComm mode expected hooked deep_ep.ElasticBuffer! Ensure enable_deepep_hook() ran before importing deep_ep."
            )
        else:
            assert not hasattr(self.ep_buf, "_vcomm_adapter"), (
                f"{self.system_name} baseline accidentally loaded VComm DeepEP hook!"
            )

        torch.cuda.synchronize(self.device)
        assert self.verify_traffic(), "Initial DeepEP V2 dispatch+combine warmup failed!"

    def _init_symmep_fallback(self, local_rank: int, rdma_mb: int) -> None:
        from eval_subeval1_and_2 import (
            VCommPoolConfigC,
            VCommStableMrC,
            load_vcomm_pool_lib,
            open_local_mlx5_pd,
        )

        self.backend = "symmep_pool_fallback"
        self.pool_lib = load_vcomm_pool_lib()
        self.ibv_lib, self.ibv_ctx, self.ibv_pd = open_local_mlx5_pd()
        gid_idx = int(os.environ.get("NCCL_IB_GID_INDEX", "3"))
        ib_port = int(os.environ.get("VCOMM_IB_PORT", "1"))
        self.pool_lib.vcommPoolConfigureNicPd(self.ibv_pd, ib_port, gid_idx)

        ep_bytes = rdma_mb * 1024 * 1024
        self.nvl_mb = 0
        self.rdma_mb = rdma_mb
        cfg = VCommPoolConfigC()
        self.pool_lib.vcommPoolDefaultConfig(ctypes.byref(cfg), local_rank)
        cfg.va_slab_cap_bytes = max(ep_bytes + (64 << 20), 2 << 30)
        cfg.max_superslab_bytes = max(ep_bytes, 2 << 30)
        cfg.enable_offload = 1 if self.system_name == "VComm" else 0

        self.ep_pool = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolCreate(ctypes.byref(cfg), ctypes.byref(self.ep_pool))
        if rc != 0:
            raise RuntimeError(f"vcommPoolCreate(symmep) failed rc={rc}")
        self.ep_ptr = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolAlloc(self.ep_pool, ep_bytes, 0x04, ctypes.byref(self.ep_ptr), None, None)
        if rc != 0:
            raise RuntimeError(f"vcommPoolAlloc(symmep) failed rc={rc}")
        self.ep_mr = ctypes.POINTER(VCommStableMrC)()
        mr_mode = 2 if self.system_name == "VComm" else 1
        rc = self.pool_lib.vcommPoolRegMr(
            self.ep_pool, self.ibv_pd, self.ep_ptr, ep_bytes, 1 | 2 | 4, mr_mode, ctypes.byref(self.ep_mr)
        )
        if rc != 0:
            raise RuntimeError(f"vcommPoolRegMr(symmep) failed rc={rc}")
        self.orig_rdma_va = int(self.ep_ptr.value)
        self.init_rkey = int(self.ep_mr.contents.pub.rkey)

    @property
    def uses_nvshmem_multinode(self) -> bool:
        return self.ep_buf is not None and self.num_nodes > 1

    def pause(self) -> float:
        if self.system_name != "VComm":
            return 0.0
        t0 = time.perf_counter()
        if self.ep_buf is not None:
            self.ep_buf.vcomm_pause()
        elif self.ep_pool is not None:
            rc = int(self.pool_lib.vcommPoolSuspend(self.ep_pool))
            if rc != 0:
                raise RuntimeError(f"vcommPoolSuspend(symmep) failed rc={rc}")
        return (time.perf_counter() - t0) * 1e3

    def resume(self) -> Tuple[float, bool, bool]:
        import torch

        if self.system_name != "VComm":
            return 0.0, True, True
        t0 = time.perf_counter()
        va_ok = True
        rkey_ok = True
        if self.ep_buf is not None:
            res = self.ep_buf.vcomm_resume()
            va_ok = bool(res.get("va_invariant", True))
            rkey_ok = bool(res.get("rkey_invariant", True))
            rt = getattr(self.ep_buf, "runtime", None)
            if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
                if self.orig_nvl_va:
                    if int(rt.get_local_buffer_tensor(torch.uint8, 0, False).data_ptr()) != self.orig_nvl_va:
                        va_ok = False
                if self.orig_rdma_va:
                    if int(rt.get_local_buffer_tensor(torch.uint8, 0, True).data_ptr()) != self.orig_rdma_va:
                        va_ok = False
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
        local_e = (base // max(1, self.world_size)) % experts_per_rank
        topk_idx = (target_ranks * experts_per_rank + local_e).to(self.topk_dtype).contiguous()
        topk_w = torch.full((self.num_tokens, self.num_topk), 1.0 / float(self.num_topk), dtype=torch.float32, device=self.device)

        if self.ep_version == "v2":
            try:
                ret = self.ep_buf.dispatch(
                    x,
                    topk_idx=topk_idx,
                    topk_weights=topk_w,
                    num_experts=self.num_experts,
                    num_sms=16,
                )
            except TypeError:
                ret = self.ep_buf.dispatch(
                    x,
                    topk_idx=topk_idx,
                    topk_weights=topk_w,
                    num_experts=self.num_experts,
                )
            if len(ret) == 5:
                recv_x, _recv_idx, recv_w, handle, _ = ret
            else:
                recv_x, _recv_idx, recv_w = ret[0], ret[1], ret[2]
                handle = ret[-2]
            try:
                comb_ret = self.ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w, num_sms=16)
            except TypeError:
                comb_ret = self.ep_buf.combine(recv_x, handle=handle, topk_weights=recv_w)
            comb_x = comb_ret[0]
        else:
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
            if self.ep_version == "v2":
                self.ep_buf.destroy()
            elif self.num_nodes <= 1 or os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") == "1":
                self.ep_buf.destroy()
        elif self.ep_pool is not None:
            self.pool_lib.vcommPoolDeregMr(self.ep_mr)
            self.pool_lib.vcommPoolDestroy(self.ep_pool)
            self.ibv_lib.ibv_dealloc_pd(self.ibv_pd)
            self.ibv_lib.ibv_close_device(self.ibv_ctx)


def capture_nccl_graph(
    nccl_groups: List[CommGroupSpec],
    device: Any,
) -> Tuple[Optional[Any], Optional[Any], Optional[Any], float]:
    os.environ.setdefault("NCCL_PXN_DISABLE", "1")

    import torch
    import torch.distributed as dist

    if not nccl_groups:
        return None, None, None, 0.0

    by_name = {g.name: g for g in nccl_groups}
    chosen: List[CommGroupSpec] = []
    for cand in ("world_global", "tp_intra4", "tp_intra_full_0", "pp_rdma_rail", "pp_rdma_rail_0"):
        if cand in by_name and by_name[cand] not in chosen:
            chosen.append(by_name[cand])
        if len(chosen) >= 3:
            break
    if not chosen:
        chosen = [nccl_groups[0]]

    inp = torch.ones((16384,), dtype=torch.float32, device=device)
    out = torch.zeros_like(inp)
    expected = 1.0
    for g in chosen:
        expected *= float(len(g.ranks))

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        for _ in range(2):
            out.copy_(inp)
            for g in chosen:
                dist.all_reduce(out, group=g.pg)
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=s):
        out.copy_(inp)
        for g in chosen:
            dist.all_reduce(out, group=g.pg)
    torch.cuda.synchronize(device)
    return graph, inp, out, expected


def main() -> None:
    ap = argparse.ArgumentParser(description="4x8 H20 Multi-Memory-Type Reclamation Benchmark: Ant_AMem vs VComm")
    ap.add_argument("--group-id", required=True, choices=list(GROUP_ALIASES.keys()))
    ap.add_argument("--display-id", default="")
    ap.add_argument("--system", required=True, choices=["Ant_AMem", "Upstream_NCCL_232", "VComm"])
    ap.add_argument("--iters", type=int, default=5, help="1 warmup + (iters-1) steady-state cycles")
    ap.add_argument("--nvl-mb", type=int, default=1024, help="DeepEP intra-node NVLink IPC buffer size per GPU (MB)")
    ap.add_argument("--rdma-mb", type=int, default=2040, help="DeepEP cross-node NVSHMEM RDMA heap size per GPU (MB, <=2040 for V1 Normal)")
    ap.add_argument("--ep-mb", type=int, default=0, help="Legacy alias overriding --rdma-mb if > 0")
    ap.add_argument("--rdma-groups", type=int, default=6, help="Number of pure cross-node RDMA groups in G2_RDMA_Buffer")
    ap.add_argument("--deepep-backend", choices=["auto", "v1_hybrid", "symmep"], default="auto")
    ap.add_argument("--sleep-alloc-mb", type=int, default=256, help="Transient KV-like tensor alloc during sleep (MB)")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    canon_gid = GROUP_ALIASES[args.group_id]
    if args.ep_mb > 0:
        args.rdma_mb = args.ep_mb

    # Enforce per-system hook & allocator hygiene BEFORE importing torch / deep_ep!
    if args.system == "VComm":
        os.environ["VCOMM_ENABLE_OFFLOAD"] = "1"
        os.environ["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
        os.environ.setdefault("VCOMM_POOL_OPT_CTRL_COMPACT", "1")
        os.environ.setdefault("VCOMM_POOL_OPT_SUPERSLAB", "1")
        os.environ.setdefault("VCOMM_POOL_OPT_UMBRELLA", "1")
        os.environ.setdefault("VCOMM_POOL_OPT_BATCH", "1")
        os.environ.setdefault("VCOMM_POOL_STATEFUL_RESIDENT_MB", "0")
        from vcomm.deepep_hook import enable_deepep_hook

        enable_deepep_hook()
    else:
        os.environ["VCOMM_AUTOLOAD"] = "0"
        os.environ["VCOMM_ENABLE_OFFLOAD"] = "0"
        os.environ["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
        if args.system == "Ant_AMem":
            # Prevent PyTorch expandable_segments from calling cuMemCreate and colliding with AMem!
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
            os.environ.pop("PYTORCH_HIP_ALLOC_CONF", None)

    os.environ.setdefault("NCCL_PXN_DISABLE", "1")

    import torch
    import torch.distributed as dist

    raw_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_rank = raw_local_rank % max(1, torch.cuda.device_count())
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=10))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    meta_map: Dict[str, Tuple[str, str, bool, bool]] = {
        "G1_P2P": ("P2P", "IntraNode_NVLink_P2P_Only", True, False),
        "G2_RDMA_Buffer": ("RDMA_Buffer", "CrossNode_RoCEv2_RDMA_Only", True, False),
        "G3_DeepEP": ("DeepEP", "DeepEP_Hybrid_NVLink+NVSHMEM_RDMA", False, True),
        "G5_DeepEP_V2": ("DeepEP_V2", "DeepEP_V2_NCCL_GIN+SymmetricWindow", False, True),
        "G4_All_Mix": ("All_Mix", "Mixed_P2P+RDMA_Buffer+DeepEP", True, True),
    }
    mem_type, transports_desc, has_nccl, has_ep = meta_map[canon_gid]
    disp_id = args.display_id or f"{canon_gid}_{num_nodes}N{world_size}G"

    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    hbm_base = gpu_used_mb()

    # 1. Materialize NCCL groups (if applicable for this memory category)
    nccl_groups: List[CommGroupSpec] = []
    if has_nccl:
        nccl_groups = build_nccl_groups_for_category(
            canon_gid, rank, world_size, local_world_size, num_nodes, rdma_groups_cnt=args.rdma_groups
        )
        warmup_nccl_groups(nccl_groups, rank, device)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_nccl = gpu_used_mb()
    nccl_hbm_local = max(0.0, hbm_after_nccl - hbm_base) if has_nccl else 0.0

    # 2. Materialize Real DeepEP Buffer (if applicable for this memory category)
    ep_ctrl: Optional[RealOrSymmDeepEPController] = None
    if has_ep:
        boot_pg = nccl_groups[0].pg if (nccl_groups and len(nccl_groups[0].ranks) == world_size) else None
        ep_ctrl = RealOrSymmDeepEPController(
            system_name=args.system,
            backend_req=args.deepep_backend,
            bootstrap_pg=boot_pg,
            gloo_world_pg=dist.group.WORLD,
            rank=rank,
            world_size=world_size,
            num_nodes=num_nodes,
            local_rank=local_rank,
            nvl_mb=args.nvl_mb,
            rdma_mb=args.rdma_mb,
            device=device,
            ep_version="v2" if canon_gid == "G5_DeepEP_V2" else "v1",
        )
        if ep_ctrl.backend not in ("deepep_v1_hybrid", "deepep_v2_elastic_gin", "deepep_v2_epbuffer_gin"):
            transports_desc = f"{transports_desc}({ep_ctrl.backend})"

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_ep = gpu_used_mb()
    deepep_hbm_local = max(0.0, hbm_after_ep - hbm_after_nccl) if has_ep else 0.0
    active_hbm_local = max(1.0, hbm_after_ep - hbm_base)

    # 3. Pre-capture verification CUDA Graph & bind Suspend/Resume APIs
    cap_graph, graph_in, graph_out, graph_expected = capture_nccl_graph(nccl_groups, device)
    _keep_refs = (graph_in, graph_out)
    verify_buf = torch.ones((4096,), dtype=torch.float32, device=device) if has_nccl else None

    hook = None
    fn_pause = fn_resume = None
    if args.system == "Ant_AMem":
        proc = ctypes.CDLL(None)
        if not hasattr(proc, "ncclPause"):
            amem_path = os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1")
            proc = ctypes.CDLL(amem_path, mode=ctypes.RTLD_GLOBAL)
        fn_pause = proc.ncclPause
        fn_pause.argtypes = [ctypes.c_void_p]
        fn_pause.restype = ctypes.c_int
        fn_resume = proc.ncclResume
        fn_resume.argtypes = [ctypes.c_void_p]
        fn_resume.restype = ctypes.c_int
    elif has_nccl:
        from vcomm.nccl_hook import VCommProcessGroupHook

        hook = VCommProcessGroupHook(device_id=local_rank)

    pg_objs = [g.pg for g in nccl_groups]
    world_nccl_pg = nccl_groups[0].pg if (nccl_groups and len(nccl_groups[0].ranks) == world_size) else None

    n_iters = max(2, int(args.iters))
    susp_ms_list: List[float] = []
    res_ms_list: List[float] = []
    tot_ms_list: List[float] = []
    nccl_susp_list: List[float] = []
    ep_susp_list: List[float] = []
    nccl_res_list: List[float] = []
    ep_res_list: List[float] = []

    reclaimed_local = 0.0
    comm_ok = True
    va_inv_ok = True
    rkey_inv_ok = True

    if rank == 0:
        grp_info = ", ".join(f"{g.name}({len(g.ranks)}g:{g.role})" for g in nccl_groups) if nccl_groups else "none"
        ep_info = f"{ep_ctrl.backend}(NVL={ep_ctrl.nvl_mb}MB,RDMA={ep_ctrl.rdma_mb}MB)" if ep_ctrl else "none"
        print(
            f"\n=== [{disp_id} | {mem_type} | {args.system} | {num_nodes}x{local_world_size}={world_size} GPUs] ===\n"
            f"  NCCL Groups ({len(nccl_groups)}) : {grp_info}\n"
            f"  DeepEP Buffer    : {ep_info}\n"
            f"  Rank-0 Active HBM: {active_hbm_local:.1f} MB (NCCL={nccl_hbm_local:.1f} MB + DeepEP={deepep_hbm_local:.1f} MB)",
            flush=True,
        )

    for it in range(n_iters):
        torch.cuda.synchronize(device)
        dist.barrier()
        hbm_pre = gpu_used_mb()

        # ---------------- SUSPEND ----------------
        t_s0 = time.perf_counter()
        ep_s_ms = 0.0
        nccl_s_ms = 0.0

        if args.system == "Ant_AMem":
            t_ns0 = time.perf_counter()
            rc_p = int(fn_pause(ctypes.c_void_p(None)))
            if rc_p != 0 and has_nccl:
                comm_ok = False
            nccl_s_ms = (time.perf_counter() - t_ns0) * 1e3
        else:
            if ep_ctrl is not None:
                ep_s_ms = ep_ctrl.pause()
            if has_nccl and hook is not None:
                t_ns0 = time.perf_counter()
                hook.suspend_batch(
                    groups=pg_objs,
                    world_group=world_nccl_pg,
                    use_world_barrier=(world_nccl_pg is not None),
                )
                nccl_s_ms = (time.perf_counter() - t_ns0) * 1e3

        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        dist.barrier()
        t_s1 = time.perf_counter()
        cur_susp_ms = (t_s1 - t_s0) * 1e3

        hbm_sleep = gpu_used_mb()
        reclaimed_local = max(reclaimed_local, max(0.0, hbm_pre - hbm_sleep))

        # Allocate & touch transient buffer during sleep to verify physical pages are genuinely usable
        if args.sleep_alloc_mb > 0 and reclaimed_local >= args.sleep_alloc_mb:
            probe = torch.empty((args.sleep_alloc_mb * 1024 * 1024 // 2,), dtype=torch.bfloat16, device=device)
            probe.fill_(1.0)
            torch.cuda.synchronize(device)
            del probe
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

        dist.barrier()

        # ---------------- RESUME ----------------
        t_r0 = time.perf_counter()
        nccl_r_ms = 0.0
        ep_r_ms = 0.0

        if args.system == "Ant_AMem":
            t_nr0 = time.perf_counter()
            rc_r = int(fn_resume(ctypes.c_void_p(None)))
            if rc_r != 0 and has_nccl:
                comm_ok = False
            nccl_r_ms = (time.perf_counter() - t_nr0) * 1e3
        else:
            if has_nccl and hook is not None:
                t_nr0 = time.perf_counter()
                hook.resume_batch(
                    groups=pg_objs,
                    world_group=world_nccl_pg,
                    use_world_barrier=(world_nccl_pg is not None),
                )
                nccl_r_ms = (time.perf_counter() - t_nr0) * 1e3
            if ep_ctrl is not None:
                ep_r_ms, va_ok, rkey_ok = ep_ctrl.resume()
                if not va_ok:
                    va_inv_ok = False
                if not rkey_ok:
                    rkey_inv_ok = False

        torch.cuda.synchronize(device)
        dist.barrier()
        t_r1 = time.perf_counter()
        cur_res_ms = (t_r1 - t_r0) * 1e3

        # Post-resume verification: 1) Pre-captured CUDA Graph (0 re-capture), 2) Live NCCL, 3) Live DeepEP
        if cap_graph is not None and graph_out is not None:
            graph_out.zero_()
            cap_graph.replay()
            torch.cuda.synchronize(device)
            if abs(float(graph_out[0].item()) - graph_expected) > 1e-2:
                comm_ok = False

        if has_nccl and verify_buf is not None:
            chk_g = nccl_groups[0]
            verify_buf.fill_(1.0)
            dist.all_reduce(verify_buf, group=chk_g.pg)
            torch.cuda.synchronize(device)
            if abs(float(verify_buf[0].item()) - float(len(chk_g.ranks))) > 1e-3:
                comm_ok = False

        if ep_ctrl is not None:
            if not ep_ctrl.verify_traffic():
                comm_ok = False

        if it >= 1 or n_iters == 1:
            susp_ms_list.append(cur_susp_ms)
            res_ms_list.append(cur_res_ms)
            tot_ms_list.append(cur_susp_ms + cur_res_ms)
            nccl_susp_list.append(nccl_s_ms)
            ep_susp_list.append(ep_s_ms)
            nccl_res_list.append(nccl_r_ms)
            ep_res_list.append(ep_r_ms)

        if rank == 0:
            tag = "WARMUP" if (it == 0 and n_iters > 1) else f"STEADY {it}/{n_iters - 1}"
            print(
                f"  [{tag}] Suspend={cur_susp_ms:.2f} ms (NCCL={nccl_s_ms:.2f}, EP={ep_s_ms:.2f}) | "
                f"Resume={cur_res_ms:.2f} ms (NCCL={nccl_r_ms:.2f}, EP={ep_r_ms:.2f}) | "
                f"Reclaimed={reclaimed_local:.1f}/{active_hbm_local:.1f} MB | ok={comm_ok}",
                flush=True,
            )

    reclaimed_local = min(reclaimed_local, active_hbm_local)

    # Aggregate exact per-GPU & 32-GPU cluster-wide memory and correctness across all ranks
    gathered_metrics: List[Any] = [None] * world_size
    dist.all_gather_object(
        gathered_metrics,
        {
            "active_mb": active_hbm_local,
            "nccl_mb": nccl_hbm_local,
            "deepep_mb": deepep_hbm_local,
            "reclaimed_mb": reclaimed_local,
            "comm_ok": comm_ok,
            "va_ok": va_inv_ok,
            "rkey_ok": rkey_inv_ok,
        },
    )

    if rank == 0:
        avg_active_mb = sum(float(m["active_mb"]) for m in gathered_metrics) / world_size
        avg_nccl_mb = sum(float(m["nccl_mb"]) for m in gathered_metrics) / world_size
        avg_ep_mb = sum(float(m["deepep_mb"]) for m in gathered_metrics) / world_size
        avg_reclaimed_mb = min(avg_active_mb, sum(float(m["reclaimed_mb"]) for m in gathered_metrics) / world_size)
        cluster_reclaimed_gib = sum(float(m["reclaimed_mb"]) for m in gathered_metrics) / 1024.0
        leaked_mb = max(0.0, avg_active_mb - avg_reclaimed_mb)
        reclaim_pct = 100.0 * avg_reclaimed_mb / max(1e-6, avg_active_mb)

        med_susp = statistics.median(susp_ms_list)
        med_res = statistics.median(res_ms_list)
        med_tot = statistics.median(tot_ms_list)
        p99_tot = percentile(tot_ms_list, 0.99)
        med_nccl_s = statistics.median(nccl_susp_list)
        med_ep_s = statistics.median(ep_susp_list)
        med_nccl_r = statistics.median(nccl_res_list)
        med_ep_r = statistics.median(ep_res_list)
        eff_bw_gibs = (avg_reclaimed_mb / 1024.0) / max(1e-6, med_tot / 1000.0)

        all_ok = all(bool(m["comm_ok"]) for m in gathered_metrics)
        all_va = all(bool(m["va_ok"]) for m in gathered_metrics)
        all_rk = all(bool(m["rkey_ok"]) for m in gathered_metrics)
        status_str = "PASS" if (all_ok and all_va and all_rk) else "FAIL"

        csv_row = (
            f"{disp_id},{mem_type},{transports_desc},{world_size},{args.system},"
            f"{avg_active_mb:.1f},{avg_nccl_mb:.1f},{avg_ep_mb:.1f},"
            f"{avg_reclaimed_mb:.1f},{cluster_reclaimed_gib:.2f},{reclaim_pct:.2f},{leaked_mb:.1f},"
            f"{med_susp:.2f},{med_res:.2f},{med_tot:.2f},{p99_tot:.2f},"
            f"{med_nccl_s:.2f},{med_ep_s:.2f},{med_nccl_r:.2f},{med_ep_r:.2f},"
            f"{eff_bw_gibs:.3f},{int(all_va)},{int(all_rk)},{status_str}"
        )
        print(f"CSV_CMP,{csv_row}", flush=True)

        if args.out_json:
            payload = {
                "group_id": disp_id,
                "canonical_group_id": canon_gid,
                "memory_type": mem_type,
                "transports": transports_desc,
                "num_gpus": world_size,
                "num_nodes": num_nodes,
                "local_world_size": local_world_size,
                "system": args.system,
                "active_hbm_mb": round(avg_active_mb, 2),
                "nccl_hbm_mb": round(avg_nccl_mb, 2),
                "deepep_hbm_mb": round(avg_ep_mb, 2),
                "reclaimed_mb": round(avg_reclaimed_mb, 2),
                "cluster_reclaimed_gib": round(cluster_reclaimed_gib, 3),
                "reclaim_pct": round(reclaim_pct, 2),
                "leaked_mb": round(leaked_mb, 2),
                "suspend_ms": round(med_susp, 2),
                "resume_ms": round(med_res, 2),
                "total_ms": round(med_tot, 2),
                "p99_total_ms": round(p99_tot, 2),
                "nccl_susp_ms": round(med_nccl_s, 2),
                "deepep_susp_ms": round(med_ep_s, 2),
                "nccl_res_ms": round(med_nccl_r, 2),
                "deepep_res_ms": round(med_ep_r, 2),
                "eff_bw_gibs": round(eff_bw_gibs, 3),
                "va_invariant": bool(all_va),
                "rkey_invariant": bool(all_rk),
                "status": status_str,
                "steady_suspend_trials_ms": [round(v, 2) for v in susp_ms_list],
                "steady_resume_trials_ms": [round(v, 2) for v in res_ms_list],
                "steady_total_trials_ms": [round(v, 2) for v in tot_ms_list],
                "csv_row": csv_row,
            }
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if cap_graph is not None:
        cap_graph.reset()
        del cap_graph

    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier()

    # Safe fast exit when multi-node NVSHMEM IBGDA is active to avoid destructor hang
    if ep_ctrl is not None and ep_ctrl.uses_nvshmem_multinode and os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") != "1":
        try:
            store = getattr(dist.distributed_c10d, "_get_default_store", lambda: None)()
            if store is not None and world_size > 1:
                cnt = store.add("vcomm_memtype_exit_ready", 1)
                if cnt == world_size:
                    store.set("vcomm_memtype_exit_go", "1")
                else:
                    store.wait(["vcomm_memtype_exit_go"])
                if rank != 0:
                    store.add("vcomm_memtype_exit_ack", 1)
                else:
                    deadline = time.monotonic() + 10.0
                    while time.monotonic() < deadline:
                        if store.add("vcomm_memtype_exit_ack", 0) >= world_size - 1:
                            break
                        time.sleep(0.02)
                    time.sleep(0.1)
        except Exception:
            if rank == 0:
                time.sleep(0.3)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)

    if ep_ctrl is not None:
        ep_ctrl.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
