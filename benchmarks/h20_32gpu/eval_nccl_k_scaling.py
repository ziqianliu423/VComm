#!/usr/bin/env python3
"""
VComm Pure-NCCL Communicator-Count Scalability Benchmark (K = 1, 2, 4, 8, 16).

Evaluates VComm's memory reclamation capacity, Suspend/Resume latency, per-communicator
amortized switching cost, effective offload bandwidth, and 5-stage microsecond Resume
breakdown as the number of heterogeneous 5D-Parallel + Multi-Stream + Colocated-RL
orthogonal NCCL ProcessGroups scales across K in {1, 2, 4, 8, 16} (PURE NCCL buffers,
0 DeepEP / 0 NVSHMEM).

Progressive 16-Group 5D-Parallel Heterogeneous Topology (4x8 = 32 GPUs default;
gracefully adapts to 2x8 = 16 or 1x8 = 8 GPUs with exact K groups on every rank):
  - K = 1 : #1  world_global      (32G Hybrid Cross-Node RDMA + Intra-Node NVLink P2P)
  - K = 2 : #2  tp_intra8_nvl     ( 8G Pure Intra-Node Full NVLink TP + Multi-Hop P2P)
  - K = 4 : #3  pp_rdma_rail      ( 4G Pure Cross-Node Rail-Aligned PP RDMA, 0 local peers)
            #4  dp_attn_rdma      ( 8G Hybrid Cross-Node Attention-DP / FSDP RS+AG+AR)
  - K = 8 : #5  tp_intra4         ( 4G Pure Intra-Node TP / SP Full-Mesh NVLink AlltoAll)
            #6  cp_intra2_p2p     ( 2G Pure Intra-Node Context-Parallel Ring-Attn P2P)
            #7  edp_rdma_xrail    ( 4G Pure Cross-Node Staggered Cross-Rail Expert-DP RDMA)
            #8  ep_moe_hybrid     ( 8G Hybrid Cross-Node MoE EP Full-Mesh AlltoAll)
  - K = 16: #9  rl_wsync_bcast    (32G Hybrid Colocated RL Full-Cluster Weight-Sync Bcast)
            #10 rollout_tp4_nvl   ( 4G Pure Intra-Node Colocated Rollout Engine TP=4)
            #11 etp_intra2_p2p    ( 2G Pure Intra-Node Orthogonal Stride-2 Expert-TP P2P)
            #12 pp_rdma_vpp       ( 4G Pure Cross-Node Interleaved Virtual-PP / DualPipe RDMA)
            #13 dp_grad_overlap   ( 8G Hybrid Secondary Bucketed FSDP/DDP Overlap Stream)
            #14 edp_rdma_xrail2   ( 4G Pure Cross-Node Secondary Cross-Rail RDMA shift=2)
            #15 tp_intra8_overlap ( 8G Pure Intra-Node Secondary NVLink TP Overlap Stream)
            #16 ep16_moe_hybrid   (16G Hybrid Wide 4-Node x 4-GPU MoE EP AlltoAll + AR)

Modes:
  1. Distributed Worker (invoked per K via `torchrun` in `run_nccl_k_scaling.sh`):
       torchrun ... benchmarks/h20_32gpu/eval_nccl_k_scaling.py --k-groups 8 --out-json ...
  2. Summarizer / Exporter (merges per-K JSONs + Rank-0 [VCOMM_RESUME_PROF] logs -> CSV + Table):
       python3 benchmarks/h20_32gpu/eval_nccl_k_scaling.py --summarize-json-dir <dir> --out-dir <out>
  3. Topology Dry-Run Self-Check (no GPUs / no torchrun required):
       python3 benchmarks/h20_32gpu/eval_nccl_k_scaling.py --dry-run --num-nodes 4 --gpus-per-node 8
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import faulthandler
import json
import os
import re
import signal
import socket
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


VARIANT_SPECS: Dict[str, Tuple[str, int, int, int, int, int]] = {
    # variant_id -> (display_label, opt1_compact, opt2_superslab, opt3_umbrella, opt4_batch, use_world_barrier)
    "vcomm":            ("VComm (WithWorld Batch)",      1, 1, 1, 1, 1),
    "vcomm-concurrent": ("VComm (Concurrent Subgroup)",  1, 1, 1, 1, 0),
    "vcomm-nobatch":    ("VComm (Per-Comm Serial)",      1, 1, 1, 0, 0),
    "vcomm-base":       ("VComm-Base (Layer-1 Only)",    0, 0, 0, 0, 0),
}

CSV_COLUMNS: List[str] = [
    "variant",
    "label",
    "world_size",
    "num_nodes",
    "gpus_per_node",
    "k_groups",
    "p2p_groups",
    "rdma_groups",
    "hybrid_groups",
    "init_ms",
    "active_hbm_mb",
    "cluster_active_gib",
    "reclaimed_mb",
    "cluster_reclaimed_gib",
    "reclaim_pct",
    "residual_mb",
    "residual_per_comm_mb",
    "host_backup_kb",
    "ctrl_payload_kb",
    "superslabs",
    "leaf_mrs",
    "ipc_exp_chunks",
    "ipc_imp_slabs",
    "r4b_cnt",
    "nccl_susp_ms",
    "nccl_res_ms",
    "nccl_total_ms",
    "suspend_ms",
    "resume_ms",
    "total_ms",
    "p99_total_ms",
    "ms_per_comm",
    "scale_vs_k1",
    "eff_bw_gibs",
    "cluster_eff_bw_gibs",
    "r1_ms",
    "r2_3_ms",
    "r4a_ms",
    "r4b_ms",
    "r5_ms",
    "pool_vmm_ms",
    "pool_mr_ms",
    "graph_pass",
    "comm_ok",
    "va_invariant",
    "status",
]

PROF_KV_RE = re.compile(r"([A-Za-z0-9_]+)=([-+]?\d+(?:\.\d+)?)")


@dataclass
class CommGroupSpec:
    name: str
    role: str      # "hybrid_rdma_p2p" | "pure_p2p" | "pure_rdma"
    pattern: str   # collective warmup & post-resume verification pattern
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


def _ensure_per_node_hostname_env() -> None:
    if os.environ.get("VCOMM_UNIQUE_HOSTNAME", "1") == "0":
        return
    if os.environ.get("VCOMM_HOSTNAME_OVERRIDE", "").strip():
        return
    node_rank_s = os.environ.get("NODE_RANK", "").strip()
    if not node_rank_s and os.environ.get("RANK") and os.environ.get("LOCAL_WORLD_SIZE"):
        try:
            node_rank_s = str(int(os.environ["RANK"]) // max(1, int(os.environ["LOCAL_WORLD_SIZE"])))
        except ValueError:
            node_rank_s = ""
    if node_rank_s != "":
        raw_host = socket.gethostname().split(".")[0] or "node"
        os.environ["VCOMM_HOSTNAME_OVERRIDE"] = f"{raw_host}-node{node_rank_s}"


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
    """Exact cross-node partitions with 0 intra-node peers: r(n, g) = n * L + ((g + shift_step * n) % L)."""
    groups: List[List[int]] = []
    for g in range(local_world_size):
        grp = [n * local_world_size + ((g + shift_step * n) % local_world_size) for n in range(num_nodes)]
        groups.append(grp)
    return groups


def _moe_ep8_hybrid_partitions(num_nodes: int, local_world_size: int, world_size: int) -> List[List[int]]:
    """4-Node x 2-GPU (8G) hybrid MoE EP partitions when >=4 nodes & >=8 GPUs/node, else clean stride partition."""
    if num_nodes >= 4 and local_world_size >= 8 and (local_world_size % 2 == 0) and (num_nodes % 4 == 0):
        ep_parts: List[List[int]] = []
        half_l = local_world_size // 2
        for n_base in range(0, num_nodes, 4):
            n_chunk = list(range(n_base, min(num_nodes, n_base + 4)))
            for b in (0, half_l):
                for off in range(0, half_l, 2):
                    pair = (b + off, b + off + 1)
                    if half_l == 4:
                        pair = (b + (0 if off == 0 else 1), b + (2 if off == 0 else 3))
                    ep_parts.append([nd * local_world_size + g for nd in n_chunk for g in pair])
        return ep_parts
    ep_size = min(8, world_size)
    ep_stride = max(1, world_size // ep_size)
    return _partition_ranks(world_size, ep_size, stride=ep_stride)


def get_16group_5d_topology_plan(
    world_size: int,
    local_world_size: int,
    num_nodes: int,
) -> List[Tuple[str, str, str, List[List[int]]]]:
    """Return an ordered 16-slot 5D-Parallel + Colocated-RL NCCL partition plan.

    Every slot is guaranteed to form an exact full cover of `0 .. world_size-1` with subgroup
    size >= 2 so every GPU participates in EXACTLY `K` ProcessGroups for any K in 1..16.
    """
    if world_size < 2:
        raise ValueError(f"world_size must be >= 2, got {world_size}")

    tp8 = min(8, local_world_size) if local_world_size >= 2 else min(8, world_size)
    tp4 = min(4, local_world_size) if local_world_size >= 4 else max(2, min(4, world_size))
    cp2 = 2
    etp2_stride = 2 if local_world_size >= 4 else 1

    if num_nodes >= 2:
        pp_parts = _partition_ranks(world_size, num_nodes, stride=local_world_size)
        dp_size = max(2, world_size // max(1, tp4))
        dp_parts = _partition_ranks(world_size, dp_size, stride=tp4)
        xrail1_step = 1 if local_world_size > 1 else 0
        xrail2_step = (2 % max(1, local_world_size - 1)) + 1 if local_world_size > 2 else xrail1_step
        xrail1_parts = _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=xrail1_step)
        xrail2_parts = _staggered_cross_node_partitions(num_nodes, local_world_size, shift_step=xrail2_step)
        ep8_parts = _moe_ep8_hybrid_partitions(num_nodes, local_world_size, world_size)
        ep16_size = min(16, world_size)
        ep16_stride = max(1, world_size // ep16_size)
        ep16_parts = _partition_ranks(world_size, ep16_size, stride=ep16_stride)

        plan: List[Tuple[str, str, str, List[List[int]]]] = [
            # --- K = 1 ---
            ("world_global",      "hybrid_rdma_p2p", "allreduce_ring_p2p", [list(range(world_size))]),
            # --- K = 2 ---
            ("tp_intra8_nvl",     "pure_p2p",        "p2p_nvl_multihop",   _partition_ranks(world_size, tp8, stride=1)),
            # --- K = 4 ---
            ("pp_rdma_rail",      "pure_rdma",       "rdma_pp_a2a",        pp_parts),
            ("dp_attn_rdma",      "hybrid_rdma_p2p", "fsdp_rs_ag_ar",      dp_parts),
            # --- K = 8 ---
            ("tp_intra4",         "pure_p2p",        "p2p_tp_a2a",         _partition_ranks(world_size, tp4, stride=1)),
            ("cp_intra2_p2p",     "pure_p2p",        "p2p_pair_ag",        _partition_ranks(world_size, cp2, stride=1)),
            ("edp_rdma_xrail",    "pure_rdma",       "rdma_pp_a2a",        xrail1_parts),
            ("ep_moe_hybrid",     "hybrid_rdma_p2p", "moe_alltoall_ar",    ep8_parts),
            # --- K = 16 ---
            ("rl_wsync_bcast",    "hybrid_rdma_p2p", "wsync_bcast_ar",     [list(range(world_size))]),
            ("rollout_tp4_nvl",   "pure_p2p",        "p2p_tp_a2a",         _partition_ranks(world_size, tp4, stride=1)),
            ("etp_intra2_p2p",    "pure_p2p",        "p2p_pair_ar",        _partition_ranks(world_size, cp2, stride=etp2_stride)),
            ("pp_rdma_vpp",       "pure_rdma",       "rdma_pp_a2a",        pp_parts),
            ("dp_grad_overlap",   "hybrid_rdma_p2p", "fsdp_rs_ag_ar",      dp_parts),
            ("edp_rdma_xrail2",   "pure_rdma",       "rdma_pp_a2a",        xrail2_parts),
            ("tp_intra8_overlap", "pure_p2p",        "p2p_nvl_multihop",   _partition_ranks(world_size, tp8, stride=1)),
            ("ep16_moe_hybrid",   "hybrid_rdma_p2p", "moe_alltoall_ar",    ep16_parts),
        ]
    else:
        # Single-node fallback (1x8 = 8 GPUs): all 16 slots remain valid exact partitions
        s_dp = max(2, world_size // max(1, tp4))
        s_stride = max(1, tp4) if s_dp * tp4 <= world_size else 1
        plan = [
            ("world_global",      "pure_p2p", "allreduce_ring_p2p", [list(range(world_size))]),
            ("tp_intra8_nvl",     "pure_p2p", "p2p_nvl_multihop",   _partition_ranks(world_size, tp8, stride=1)),
            ("pp_intra_stage",    "pure_p2p", "p2p_tp_a2a",         _partition_ranks(world_size, cp2, stride=max(1, world_size // 2))),
            ("dp_attn_intra",     "pure_p2p", "fsdp_rs_ag_ar",      _partition_ranks(world_size, s_dp, stride=s_stride)),
            ("tp_intra4",         "pure_p2p", "p2p_tp_a2a",         _partition_ranks(world_size, tp4, stride=1)),
            ("cp_intra2_p2p",     "pure_p2p", "p2p_pair_ag",        _partition_ranks(world_size, cp2, stride=1)),
            ("edp_intra_xrail",   "pure_p2p", "p2p_pair_ar",        _partition_ranks(world_size, cp2, stride=etp2_stride)),
            ("ep_moe_nvl",        "pure_p2p", "moe_alltoall_ar",    [list(range(world_size))]),
            ("rl_wsync_bcast",    "pure_p2p", "wsync_bcast_ar",     [list(range(world_size))]),
            ("rollout_tp4_nvl",   "pure_p2p", "p2p_tp_a2a",         _partition_ranks(world_size, tp4, stride=1)),
            ("etp_intra2_p2p",    "pure_p2p", "p2p_pair_ar",        _partition_ranks(world_size, cp2, stride=etp2_stride)),
            ("pp_intra_vpp",      "pure_p2p", "p2p_tp_a2a",         _partition_ranks(world_size, cp2, stride=max(1, world_size // 2))),
            ("dp_grad_overlap",   "pure_p2p", "fsdp_rs_ag_ar",      _partition_ranks(world_size, s_dp, stride=s_stride)),
            ("edp_intra_xrail2",  "pure_p2p", "p2p_pair_ag",        _partition_ranks(world_size, cp2, stride=1)),
            ("tp_intra8_overlap", "pure_p2p", "p2p_nvl_multihop",   _partition_ranks(world_size, tp8, stride=1)),
            ("ep_wide_nvl",       "pure_p2p", "moe_alltoall_ar",    [list(range(world_size))]),
        ]

    # Extend cleanly if someone ever requests K > 16 (e.g. K=24 or 32)
    return plan


def build_k_hetero_nccl_groups(
    k_target: int,
    rank: int,
    world_size: int,
    local_world_size: int,
    num_nodes: int,
) -> List[CommGroupSpec]:
    """Instantiate exact `k_target` heterogeneous 5D-Parallel NCCL ProcessGroups in lockstep across all ranks."""
    import torch.distributed as dist

    base_plan = get_16group_5d_topology_plan(world_size, local_world_size, num_nodes)
    specs: List[Tuple[str, str, str, List[List[int]]]] = []
    while len(specs) < k_target:
        round_idx = len(specs) // len(base_plan)
        slot_idx = len(specs) % len(base_plan)
        b_name, b_role, b_pat, b_parts = base_plan[slot_idx]
        name = b_name if round_idx == 0 else f"{b_name}_r{round_idx}"
        specs.append((name, b_role, b_pat, b_parts))

    my_groups: List[CommGroupSpec] = []
    for name, role, pattern, partitions in specs[:k_target]:
        # Validate exact partition cover so no rank ever misses a group or deadlocks
        flat = [r for grp in partitions for r in grp]
        if len(flat) != world_size or len(set(flat)) != world_size:
            raise RuntimeError(f"Invalid partition in group '{name}': covered {len(set(flat))}/{world_size} ranks")
        my_pg = None
        my_ranks: List[int] = []
        for grp_ranks in partitions:
            pg = dist.new_group(ranks=grp_ranks, backend="nccl")
            if rank in grp_ranks:
                my_pg = pg
                my_ranks = grp_ranks
        if my_pg is None:
            raise RuntimeError(f"Rank {rank} did not join group '{name}'")
        my_groups.append(CommGroupSpec(name=name, role=role, pattern=pattern, pg=my_pg, ranks=my_ranks))

    if len(my_groups) != k_target:
        raise RuntimeError(f"Rank {rank}: expected {k_target} NCCL groups, built {len(my_groups)}")
    return my_groups


def warmup_hetero_nccl_groups(
    my_groups: List[CommGroupSpec],
    rank: int,
    device: Any,
) -> None:
    """Materialize all K NCCL communicators in identical global order and allocate every channel/protocol buffer:
    - LL (4 KB), LL128 (128 KB), SIMPLE (16 MB) AllReduce
    - Ring-shift & multi-hop NVLink P2P / Cross-Node RDMA Send+Recv
    - ReduceScatter + AllGather (TP / FSDP channels)
    - Full-mesh AlltoAll (TP / PP / MoE EP channels)
    - Broadcast (RL Weight-Sync channels)
    """
    import torch
    import torch.distributed as dist

    buf_ll = torch.ones((1024,), dtype=torch.float32, device=device)                 # 4 KB -> LL
    buf_ll128 = torch.ones((32768,), dtype=torch.float32, device=device)             # 128 KB -> LL128
    buf_simple = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)  # 16 MB -> SIMPLE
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
            a2a_in = torch.ones((gsz * 32768,), dtype=torch.float32, device=device)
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
            a2a_in = torch.ones((gsz * 16384,), dtype=torch.float32, device=device)
            a2a_out = torch.empty_like(a2a_in)
            dist.all_to_all_single(a2a_out, a2a_in, group=pg)
            del a2a_in, a2a_out

        if g.pattern == "wsync_bcast_ar":
            bcast_buf = torch.full((1024 * 1024,), 1.0, dtype=torch.bfloat16, device=device)
            dist.broadcast(bcast_buf, src=grp_ranks[0], group=pg)
            del bcast_buf

        # Deterministic lockstep barrier guarantees identical ncclComm_t sequence IDs across all ranks
        torch.cuda.synchronize(device)
        dist.barrier()

    del buf_ll, buf_ll128, buf_simple, p2p_send, p2p_recv
    torch.cuda.empty_cache()


def capture_representative_nccl_graph(
    my_groups: List[CommGroupSpec],
    device: Any,
) -> Tuple[Any, Any, Any, float]:
    """Capture a CUDA Graph spanning up to 3 representative transport classes:
    Hybrid RDMA+P2P (`world_global`), Pure NVLink P2P (`tp_intra8_nvl`/`tp_intra4`),
    and Pure Cross-Node RDMA (`pp_rdma_rail`).
    """
    import torch
    import torch.distributed as dist

    chosen: List[CommGroupSpec] = []
    seen_roles = set()
    for g in my_groups:
        if g.role not in seen_roles:
            chosen.append(g)
            seen_roles.add(g.role)
        if len(chosen) >= 3:
            break
    if not chosen:
        chosen = [my_groups[0]]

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

    g_obj = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_obj, stream=s):
        out.copy_(inp)
        for g in chosen:
            dist.all_reduce(out, group=g.pg)
    torch.cuda.synchronize(device)
    return g_obj, inp, out, expected


def sum_nccl_host_backup_kb(comm_handles: List[int], hook: Any) -> float:
    """Sum pinned host backup staging bytes across all tracked NCCL pools."""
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


def suspend_nccl_groups(hook: Any, comm_handles: List[int], opt4_batch: int, use_world_barrier: int) -> float:
    from vcomm.nccl_hook import NCCL_SUSPEND_MEM

    t0 = time.perf_counter()
    if opt4_batch:
        hook.suspend_batch(use_world_barrier=bool(use_world_barrier))
    else:
        for h in comm_handles:
            arr = (ctypes.c_uint64 * 1)(h)
            rc = int(hook._lib.vcomm_pg_suspend_handles(arr, 1, ctypes.c_uint64(0), NCCL_SUSPEND_MEM))
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_suspend_handles(serial, handle={hex(h)}) failed rc={rc}")
    return (time.perf_counter() - t0) * 1e3


def resume_nccl_groups(hook: Any, comm_handles: List[int], opt4_batch: int, use_world_barrier: int) -> float:
    t0 = time.perf_counter()
    if opt4_batch:
        hook.resume_batch(use_world_barrier=bool(use_world_barrier))
    else:
        for h in comm_handles:
            arr = (ctypes.c_uint64 * 1)(h)
            rc = int(hook._lib.vcomm_pg_resume_handles(arr, 1, ctypes.c_uint64(0)))
            if rc != 0:
                raise RuntimeError(f"vcomm_pg_resume_handles(serial, handle={hex(h)}) failed rc={rc}")
    return (time.perf_counter() - t0) * 1e3


# ==============================================================================
# Log Parsing & Multi-K Summarizer (`--summarize-json-dir`)
# ==============================================================================

def parse_prof_samples_from_log(log_path: Path, k_groups: int = 1) -> Dict[str, float]:
    """Extract steady-state median [VCOMM_RESUME_PROF] 5-stage breakdown & pool counters from Rank-0 log."""
    if not log_path.is_file():
        return {}
    samples: List[Dict[str, float]] = []
    for ln in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if "[VCOMM_RESUME_PROF]" not in ln:
            continue
        row: Dict[str, float] = {}
        for k, v in PROF_KV_RE.findall(ln):
            row[k] = float(v)
        if "R_TOT_ms" in row:
            samples.append(row)
    if not samples:
        return {}

    max_ncomms = int(round(max(s.get("nComms", 1.0) for s in samples)))
    if max_ncomms == 1 and k_groups > 1 and len(samples) >= k_groups:
        # Serial per-comm mode emits `k_groups` lines per Resume cycle -> sum per cycle
        cyc_samples: List[Dict[str, float]] = []
        n_full = len(samples) // k_groups
        sum_keys = (
            "R1_ms", "R2_3_ms", "R4a_ms", "R4b_ms", "R4b_cnt", "R5_ms", "R_TOT_ms",
            "pool_vmm_ms", "pool_mr_ms", "superslabs", "leaf_mrs",
            "ipc_exp_chunks", "ipc_imp_slabs", "ctrl_payload_kb",
        )
        for c_idx in range(n_full):
            chunk = samples[c_idx * k_groups : (c_idx + 1) * k_groups]
            agg = {sk: sum(item.get(sk, 0.0) for item in chunk) for sk in sum_keys}
            cyc_samples.append(agg)
        samples = cyc_samples

    steady = samples[1:] if len(samples) >= 2 else samples
    steady_sorted = sorted(steady, key=lambda x: x["R_TOT_ms"])
    med = steady_sorted[len(steady_sorted) // 2]
    return {
        "r1_ms": round(med.get("R1_ms", 0.0), 3),
        "r2_3_ms": round(med.get("R2_3_ms", 0.0), 3),
        "r4a_ms": round(med.get("R4a_ms", 0.0), 3),
        "r4b_ms": round(med.get("R4b_ms", 0.0), 3),
        "r4b_cnt": int(round(med.get("R4b_cnt", 0.0))),
        "r5_ms": round(med.get("R5_ms", 0.0), 3),
        "pool_vmm_ms": round(med.get("pool_vmm_ms", 0.0), 3),
        "pool_mr_ms": round(med.get("pool_mr_ms", 0.0), 3),
        "superslabs": int(round(med.get("superslabs", 0.0))),
        "leaf_mrs": int(round(med.get("leaf_mrs", 0.0))),
        "ipc_exp_chunks": int(round(med.get("ipc_exp_chunks", 0.0))),
        "ipc_imp_slabs": int(round(med.get("ipc_imp_slabs", 0.0))),
        "ctrl_payload_kb": round(med.get("ctrl_payload_kb", 0.0), 2),
    }


def summarize_json_dir(json_dir: Path, out_dir: Path, num_nodes: int, gpus_per_node: int) -> int:
    world_size = num_nodes * gpus_per_node
    json_files = sorted(json_dir.glob("*.json"))
    if not json_files:
        print(f"[WARN] No JSON result files found in {json_dir}", flush=True)
        return 1

    records: List[Dict[str, Any]] = []
    for jf in json_files:
        try:
            obj = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[WARN] Skipping malformed JSON {jf}: {exc}", flush=True)
            continue
        log_file = jf.with_suffix(".log")
        prof = parse_prof_samples_from_log(log_file, k_groups=int(obj.get("k_groups", 1)))
        for pk, pv in prof.items():
            if obj.get(pk, 0) in (0, 0.0, None):
                obj[pk] = pv
        records.append(obj)

    variant_order = {v: idx for idx, v in enumerate(VARIANT_SPECS.keys())}
    records.sort(key=lambda r: (variant_order.get(r.get("variant", "vcomm"), 99), int(r.get("k_groups", 0))))

    # Compute scale_vs_k1 per variant
    k1_tot_by_var: Dict[str, float] = {}
    for r in records:
        if int(r.get("k_groups", 0)) == 1:
            k1_tot_by_var[r["variant"]] = float(r.get("total_ms", 0.0))
    for r in records:
        base_t = k1_tot_by_var.get(r["variant"], 0.0)
        r["scale_vs_k1"] = round(float(r["total_ms"]) / base_t, 2) if base_t > 1e-6 else 1.0

    res_dir = out_dir / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{num_nodes}n{world_size}g"
    csv_path = res_dir / f"vcomm_nccl_k_scaling_{tag}.csv"
    json_path = res_dir / f"vcomm_nccl_k_scaling_{tag}.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for r in records:
            w.writerow({col: r.get(col, "") for col in CSV_COLUMNS})

    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Also mirror CSV/JSON into repo `results/h20_32gpu/` if writable for direct git/local plotting convenience
    if os.environ.get("VCOMM_NO_REPO_MIRROR", "0") != "1":
        repo_res_dir = REPO_ROOT / "results" / "h20_32gpu"
        try:
            repo_res_dir.mkdir(parents=True, exist_ok=True)
            (repo_res_dir / csv_path.name).write_text(csv_path.read_text(encoding="utf-8"), encoding="utf-8")
            (repo_res_dir / json_path.name).write_text(json_path.read_text(encoding="utf-8"), encoding="utf-8")
        except Exception:
            pass

    # Print clean publication-ready console tables
    print("\n" + "=" * 144)
    print(
        f"  VComm Pure-NCCL Communicator Scalability Summary ({num_nodes}x{gpus_per_node} = {world_size} H20 GPUs | "
        f"5D Heterogeneous Orthogonal PGs)"
    )
    print("=" * 144)
    print(
        f"{'Variant':<16} | {'K':>2} | {'Topo(P/R/H)':>11} | {'Active/GPU':>10} | {'Reclaim/GPU':>11} | "
        f"{'Cluster GiB':>11} | {'Recl%':>6} | {'Resid':>7} | {'Susp(ms)':>8} | {'Res(ms)':>8} | "
        f"{'Total(ms)':>9} | {'ms/Comm':>7} | {'vs K=1':>6} | {'BW(GiB/s)':>9} | {'Status':>6}"
    )
    print("-" * 144)
    for r in records:
        topo = f"{r['p2p_groups']}/{r['rdma_groups']}/{r['hybrid_groups']}"
        print(
            f"{r['variant']:<16} | {int(r['k_groups']):>2d} | {topo:>11} | "
            f"{r['active_hbm_mb']:>7.1f} MB | {r['reclaimed_mb']:>8.1f} MB | "
            f"{r['cluster_reclaimed_gib']:>8.2f} GB | {r['reclaim_pct']:>5.1f}% | "
            f"{r['residual_mb']:>5.1f}MB | {r['suspend_ms']:>8.2f} | {r['resume_ms']:>8.2f} | "
            f"{r['total_ms']:>9.2f} | {r['ms_per_comm']:>7.2f} | {r['scale_vs_k1']:>5.2f}x | "
            f"{r['eff_bw_gibs']:>9.2f} | {r['status']:>6}"
        )
    print("=" * 144)

    if any(float(r.get("r1_ms", 0.0)) > 0.0 or float(r.get("r4b_ms", 0.0)) > 0.0 for r in records):
        print(
            f"\n  [5-Stage Resume Micro-Breakdown & Coalescing Counters (Rank-0 Steady Median)]\n"
            f"  {'Variant':<16} | {'K':>2} | {'SuperSlabs':>10} | {'LeafMRs':>7} | {'PeerImp':>7} | {'CtrlKB':>8} | "
            f"{'R1_Loc(ms)':>10} | {'R23_Meta':>8} | {'R4a_UDS':>8} | {'R4b_P2P':>8} | {'R5_Bar':>8}"
        )
        print("  " + "-" * 126)
        for r in records:
            print(
                f"  {r['variant']:<16} | {int(r['k_groups']):>2d} | {int(r.get('superslabs', 0)):>10d} | "
                f"{int(r.get('leaf_mrs', 0)):>7d} | {int(r.get('r4b_cnt', 0)):>7d} | "
                f"{float(r.get('ctrl_payload_kb', 0.0)):>7.1f}K | "
                f"{float(r.get('r1_ms', 0.0)):>10.2f} | {float(r.get('r2_3_ms', 0.0)):>8.2f} | "
                f"{float(r.get('r4a_ms', 0.0)):>8.2f} | {float(r.get('r4b_ms', 0.0)):>8.2f} | "
                f"{float(r.get('r5_ms', 0.0)):>8.2f}"
            )
        print("  " + "=" * 126)

    print(f"\n[SAVED] CSV : {csv_path}")
    print(f"[SAVED] JSON: {json_path}\n", flush=True)
    return 0


def run_dry_run_check(num_nodes: int, gpus_per_node: int, k_list: List[int]) -> int:
    world_size = num_nodes * gpus_per_node
    plan = get_16group_5d_topology_plan(world_size, gpus_per_node, num_nodes)
    print(f"=== [DRY-RUN] {num_nodes}x{gpus_per_node} = {world_size} GPUs | K={k_list} Pure-NCCL 5D Topology Check ===")
    for k in k_list:
        sub = plan[:k] if k <= len(plan) else (plan * ((k // len(plan)) + 1))[:k]
        for idx, (name, role, pat, parts) in enumerate(sub):
            flat = [r for grp in parts for r in grp]
            assert len(flat) == world_size and len(set(flat)) == world_size, f"Broken cover in {name}"
            assert all(len(grp) >= 2 for grp in parts), f"Subgroup < 2 in {name}"
        p2p_c = sum(1 for _, rl, _, _ in sub if rl == "pure_p2p")
        rdma_c = sum(1 for _, rl, _, _ in sub if rl == "pure_rdma")
        hyb_c = sum(1 for _, rl, _, _ in sub if rl == "hybrid_rdma_p2p")
        names = ", ".join(f"{nm}({len(pts[0])}g)" for nm, _, _, pts in sub)
        print(f"  [K={k:>2d}] PASS | P2P={p2p_c}, RDMA={rdma_c}, Hybrid={hyb_c} | {names}")
    return 0


# ==============================================================================
# Distributed Worker Main (`torchrun`)
# ==============================================================================

def main() -> None:
    _ensure_per_node_hostname_env()

    ap = argparse.ArgumentParser(description="VComm Pure-NCCL K=1,2,4,8,16 Scalability Benchmark")
    ap.add_argument("--k-groups", type=int, default=8, help="Number of heterogeneous NCCL ProcessGroups per GPU")
    ap.add_argument("--variant", default="vcomm", choices=list(VARIANT_SPECS.keys()))
    ap.add_argument("--iters", type=int, default=6, help="Total cycles (iter 0 = cold warmup, iters 1..N-1 = steady)")
    ap.add_argument("--sleep-alloc-mb", type=int, default=256, help="Transient HBM allocation during sleep (MB)")
    ap.add_argument("--out-json", type=str, default="", help="Output JSON path for this (variant, K) run")
    ap.add_argument("--summarize-json-dir", type=str, default="", help="Summarize completed JSONs into CSV + Table")
    ap.add_argument("--out-dir", type=str, default=str(REPO_ROOT.parent / "vcomm_eval_out"))
    ap.add_argument("--num-nodes", type=int, default=int(os.environ.get("NUM_NODES", "4")))
    ap.add_argument("--gpus-per-node", type=int, default=int(os.environ.get("GPUS_PER_NODE", "8")))
    ap.add_argument("--dry-run", action="store_true", help="Validate K=1,2,4,8,16 partitions locally without GPUs")
    ap.add_argument("--k-list", default="1,2,4,8,16", help="K list for --dry-run")
    args = ap.parse_args()

    if args.dry_run:
        ks = [int(x.strip()) for x in args.k_list.split(",") if x.strip()]
        sys.exit(run_dry_run_check(args.num_nodes, args.gpus_per_node, ks))

    if args.summarize_json_dir:
        sys.exit(
            summarize_json_dir(
                Path(args.summarize_json_dir),
                Path(args.out_dir),
                args.num_nodes,
                args.gpus_per_node,
            )
        )

    label, opt1, opt2, opt3, opt4, use_wb = VARIANT_SPECS[args.variant]
    k_target = int(args.k_groups)

    # Set exact VComm optimization flags BEFORE importing torch / initializing NCCL pools
    os.environ["VCOMM_AUTOLOAD"] = "1"
    os.environ["VCOMM_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_POOL_OPT_CTRL_COMPACT"] = str(opt1)
    os.environ["VCOMM_POOL_OPT_SUPERSLAB"] = str(opt2)
    os.environ["VCOMM_POOL_OPT_UMBRELLA"] = str(opt3)
    os.environ["VCOMM_POOL_OPT_BATCH"] = str(opt4)
    os.environ["VCOMM_USE_BATCH_SUSPEND"] = str(opt4)
    os.environ["VCOMM_POOL_STATEFUL_RESIDENT_MB"] = "0"
    os.environ.setdefault("NCCL_PXN_DISABLE", "1")

    # Only global Rank 0 emits [VCOMM_RESUME_PROF] lines so torchrun logs stay clean & zero-overhead
    if int(os.environ.get("RANK", "0")) == 0:
        os.environ.setdefault("VCOMM_RESUME_PROF", "1")
    else:
        os.environ["VCOMM_RESUME_PROF"] = "0"

    import torch
    import torch.distributed as dist
    from vcomm.nccl_hook import VCommProcessGroupHook

    raw_local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_rank = raw_local_rank % max(1, torch.cuda.device_count())
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Warm up CUDA primary context before baseline HBM snapshot
    _warm = torch.zeros((1,), dtype=torch.float32, device=device)
    torch.cuda.synchronize(device)
    del _warm
    torch.cuda.empty_cache()

    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=15))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    hbm_base = gpu_used_mb()

    # 1. Build & materialize K heterogeneous 5D-Parallel NCCL ProcessGroups (0 DeepEP!)
    t_init0 = time.perf_counter()
    nccl_groups = build_k_hetero_nccl_groups(k_target, rank, world_size, local_world_size, num_nodes)
    warmup_hetero_nccl_groups(nccl_groups, rank, device)
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    init_ms = (time.perf_counter() - t_init0) * 1e3

    hbm_after_nccl = gpu_used_mb()
    active_hbm_local = max(1.0, hbm_after_nccl - hbm_base)

    # 2. Pre-capture verification CUDA Graph across representative transport groups
    cap_graph, graph_in, graph_out, graph_expected = capture_representative_nccl_graph(nccl_groups, device)
    _keep_refs = (graph_in, graph_out)
    verify_buf = torch.ones((4096,), dtype=torch.float32, device=device)
    in_ptr_orig = int(graph_in.data_ptr())
    out_ptr_orig = int(graph_out.data_ptr())

    hook = VCommProcessGroupHook(device_id=local_rank)
    tracked_comms = hook.list_comms()
    comm_handles = [c.handle for c in tracked_comms]
    if len(comm_handles) < k_target:
        raise RuntimeError(
            f"Rank {rank}: expected >= {k_target} tracked NCCL comms in libvcomm_pg_hook.so, got {len(comm_handles)}. "
            f"Ensure LD_PRELOAD includes /opt/vcomm/lib/libvcomm_pg_hook.so:/opt/vcomm/lib/libnccl.so.2.32.7."
        )

    p2p_cnt = sum(1 for g in nccl_groups if g.role == "pure_p2p")
    rdma_cnt = sum(1 for g in nccl_groups if g.role == "pure_rdma")
    hyb_cnt = sum(1 for g in nccl_groups if g.role == "hybrid_rdma_p2p")

    if rank == 0:
        grp_summary = ", ".join(f"{g.name}({len(g.ranks)}g:{g.role})" for g in nccl_groups)
        print(
            f"\n=== [NCCL K-Scaling | K={k_target} | {label} | {num_nodes}x{local_world_size}={world_size} GPUs] ===\n"
            f"  Groups ({k_target}: {p2p_cnt} P2P + {rdma_cnt} RDMA + {hyb_cnt} Hybrid | init={init_ms:.1f} ms):\n"
            f"    {grp_summary}\n"
            f"  Rank-0 Active NCCL HBM: {active_hbm_local:.1f} MB",
            flush=True,
        )

    n_iters = max(2, int(args.iters))
    nccl_susp_list: List[float] = []
    nccl_res_list: List[float] = []
    susp_list: List[float] = []
    res_list: List[float] = []
    tot_list: List[float] = []

    reclaimed_local = 0.0
    host_backup_kb = 0.0
    graph_pass = 1
    comm_ok = 1
    va_inv_ok = 1

    for it in range(n_iters):
        torch.cuda.synchronize(device)
        dist.barrier()
        hbm_pre = gpu_used_mb()

        # --- SUSPEND ---
        t_s0 = time.perf_counter()
        nccl_s_ms = suspend_nccl_groups(hook, comm_handles, opt4_batch=opt4, use_world_barrier=use_wb)
        torch.cuda.synchronize(device)
        dist.barrier()
        t_s1 = time.perf_counter()
        cur_susp_ms = (t_s1 - t_s0) * 1e3

        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        hbm_sleep = gpu_used_mb()
        reclaimed_local = max(reclaimed_local, max(0.0, hbm_pre - hbm_sleep))

        if it == 1 or (it == 0 and n_iters == 1):
            host_backup_kb = sum_nccl_host_backup_kb(comm_handles, hook)

        # Verify physical HBM pages are genuinely allocatable during sleep
        if args.sleep_alloc_mb > 0 and reclaimed_local >= args.sleep_alloc_mb:
            probe = torch.empty((args.sleep_alloc_mb * 1024 * 1024 // 2,), dtype=torch.bfloat16, device=device)
            probe.fill_(1.0)
            torch.cuda.synchronize(device)
            del probe
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)

        dist.barrier()

        # --- RESUME ---
        t_r0 = time.perf_counter()
        nccl_r_ms = resume_nccl_groups(hook, comm_handles, opt4_batch=opt4, use_world_barrier=use_wb)
        torch.cuda.synchronize(device)
        dist.barrier()
        t_r1 = time.perf_counter()
        cur_res_ms = (t_r1 - t_r0) * 1e3

        if int(graph_in.data_ptr()) != in_ptr_orig or int(graph_out.data_ptr()) != out_ptr_orig:
            va_inv_ok = 0

        # Verification 1: Replay pre-captured multi-transport CUDA Graph (0 re-capture!)
        graph_out.zero_()
        cap_graph.replay()
        torch.cuda.synchronize(device)
        g_err = float((graph_out - graph_expected).abs().max().item())
        if g_err > 1e-3:
            graph_pass = 0

        # Verification 2: Live collectives across ALL K ProcessGroups
        for g in nccl_groups:
            verify_buf.fill_(1.0)
            dist.all_reduce(verify_buf, group=g.pg)
            torch.cuda.synchronize(device)
            if abs(float(verify_buf[0].item()) - float(len(g.ranks))) > 1e-3:
                comm_ok = 0

        if it >= 1 or n_iters == 1:
            nccl_susp_list.append(nccl_s_ms)
            nccl_res_list.append(nccl_r_ms)
            susp_list.append(cur_susp_ms)
            res_list.append(cur_res_ms)
            tot_list.append(cur_susp_ms + cur_res_ms)

        if rank == 0:
            tag = "COLD" if (it == 0 and n_iters > 1) else f"STEADY#{it}"
            print(
                f"  [{tag:8s}] Susp={cur_susp_ms:7.2f} ms (API {nccl_s_ms:6.2f}) | "
                f"Res={cur_res_ms:7.2f} ms (API {nccl_r_ms:6.2f}) | "
                f"Tot={cur_susp_ms + cur_res_ms:7.2f} ms ({(cur_susp_ms + cur_res_ms) / k_target:5.2f} ms/comm) | "
                f"HBM {hbm_pre:.0f}->{hbm_sleep:.0f} MB (-{max(0.0, hbm_pre - hbm_sleep):.0f} MB) | "
                f"GraphErr={g_err:.1e}",
                flush=True,
            )

    # Crucial: release pre-captured CUDA Graph BEFORE teardown! Otherwise `ncclCommDestroy` /
    # driver teardown blocks indefinitely at 0% GPU util waiting on `comm->localPersistentRefs`.
    try:
        cap_graph.reset()
        del cap_graph, graph_in, graph_out, _keep_refs, verify_buf
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    except Exception:
        pass

    reclaimed_local = min(reclaimed_local, active_hbm_local)
    residual_local = max(0.0, active_hbm_local - reclaimed_local)

    # Gather exact per-rank HBM & correctness across all GPUs in the cluster
    rank_report = {
        "rank": rank,
        "active_mb": active_hbm_local,
        "reclaimed_mb": reclaimed_local,
        "residual_mb": residual_local,
        "host_backup_kb": host_backup_kb,
        "graph_pass": graph_pass,
        "comm_ok": comm_ok,
        "va_inv_ok": va_inv_ok,
    }
    all_reports: List[Optional[Dict[str, Any]]] = [None] * world_size
    dist.all_gather_object(all_reports, rank_report)

    valid_reps = [r for r in all_reports if r is not None]
    all_graph_ok = int(all(int(r["graph_pass"]) == 1 for r in valid_reps))
    all_comm_ok = int(all(int(r["comm_ok"]) == 1 for r in valid_reps))
    all_va_ok = int(all(int(r["va_inv_ok"]) == 1 for r in valid_reps))
    all_ok = bool(all_graph_ok and all_comm_ok and all_va_ok)

    if rank == 0:
        mean_active_mb = statistics.mean(float(r["active_mb"]) for r in valid_reps)
        mean_reclaimed_mb = statistics.mean(float(r["reclaimed_mb"]) for r in valid_reps)
        mean_residual_mb = max(0.0, mean_active_mb - mean_reclaimed_mb)
        cluster_active_gib = sum(float(r["active_mb"]) for r in valid_reps) / 1024.0
        cluster_reclaimed_gib = sum(float(r["reclaimed_mb"]) for r in valid_reps) / 1024.0
        reclaim_pct = 100.0 * mean_reclaimed_mb / max(1e-6, mean_active_mb)
        mean_host_kb = statistics.mean(float(r["host_backup_kb"]) for r in valid_reps)
        status = "PASS" if all_ok else "FAIL"

        med_nccl_s = statistics.median(nccl_susp_list)
        med_nccl_r = statistics.median(nccl_res_list)
        med_nccl_tot = med_nccl_s + med_nccl_r
        med_s = statistics.median(susp_list)
        med_r = statistics.median(res_list)
        med_tot = statistics.median(tot_list)
        p99_tot = percentile(tot_list, 0.99)
        ms_per_comm = med_tot / float(k_target)
        eff_bw = (mean_reclaimed_mb / 1024.0) / max(1e-6, med_tot / 1e3)
        cluster_eff_bw = cluster_reclaimed_gib / max(1e-6, med_tot / 1e3)

        payload: Dict[str, Any] = {
            "variant": args.variant,
            "label": label,
            "world_size": world_size,
            "num_nodes": num_nodes,
            "gpus_per_node": local_world_size,
            "k_groups": k_target,
            "p2p_groups": p2p_cnt,
            "rdma_groups": rdma_cnt,
            "hybrid_groups": hyb_cnt,
            "group_specs": [
                {"name": g.name, "role": g.role, "pattern": g.pattern, "size": len(g.ranks)}
                for g in nccl_groups
            ],
            "init_ms": round(init_ms, 2),
            "active_hbm_mb": round(mean_active_mb, 1),
            "rank0_active_hbm_mb": round(active_hbm_local, 1),
            "cluster_active_gib": round(cluster_active_gib, 2),
            "reclaimed_mb": round(mean_reclaimed_mb, 1),
            "rank0_reclaimed_mb": round(reclaimed_local, 1),
            "cluster_reclaimed_gib": round(cluster_reclaimed_gib, 2),
            "reclaim_pct": round(reclaim_pct, 2),
            "residual_mb": round(mean_residual_mb, 1),
            "residual_per_comm_mb": round(mean_residual_mb / float(k_target), 2),
            "host_backup_kb": round(mean_host_kb, 1),
            "ctrl_payload_kb": 0.0,
            "superslabs": 0,
            "leaf_mrs": 0,
            "ipc_exp_chunks": 0,
            "ipc_imp_slabs": 0,
            "r4b_cnt": 0,
            "nccl_susp_ms": round(med_nccl_s, 2),
            "nccl_res_ms": round(med_nccl_r, 2),
            "nccl_total_ms": round(med_nccl_tot, 2),
            "suspend_ms": round(med_s, 2),
            "resume_ms": round(med_r, 2),
            "total_ms": round(med_tot, 2),
            "p99_total_ms": round(p99_tot, 2),
            "ms_per_comm": round(ms_per_comm, 2),
            "scale_vs_k1": 1.0,
            "eff_bw_gibs": round(eff_bw, 2),
            "cluster_eff_bw_gibs": round(cluster_eff_bw, 2),
            "r1_ms": 0.0,
            "r2_3_ms": 0.0,
            "r4a_ms": 0.0,
            "r4b_ms": 0.0,
            "r5_ms": 0.0,
            "pool_vmm_ms": 0.0,
            "pool_mr_ms": 0.0,
            "graph_pass": all_graph_ok,
            "comm_ok": all_comm_ok,
            "va_invariant": all_va_ok,
            "status": status,
            "steady_cycles_ms": {
                "suspend": [round(x, 3) for x in susp_list],
                "resume": [round(x, 3) for x in res_list],
                "total": [round(x, 3) for x in tot_list],
            },
        }

        print(
            f"  [SUMMARY K={k_target:>2d}] Active={mean_active_mb:.1f} MB/GPU ({cluster_active_gib:.2f} GiB) | "
            f"Reclaimed={mean_reclaimed_mb:.1f} MB/GPU ({cluster_reclaimed_gib:.2f} GiB, {reclaim_pct:.2f}%) | "
            f"Suspend={med_s:.2f} ms | Resume={med_r:.2f} ms | Total={med_tot:.2f} ms ({ms_per_comm:.2f} ms/comm) | "
            f"EffBW={eff_bw:.2f} GiB/s/GPU ({cluster_eff_bw:.1f} GiB/s cluster) | {status}",
            flush=True,
        )

        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    sys.stdout.flush()
    sys.stderr.flush()
    torch.cuda.synchronize(device)
    dist.barrier()

    try:
        pool_so = "/opt/vcomm/lib/libvcomm_pool.so"
        pool_lib = ctypes.CDLL(pool_so if os.path.isfile(pool_so) else "libvcomm_pool.so", mode=ctypes.RTLD_GLOBAL)
        if hasattr(pool_lib, "vcommPoolTrimAllHostArenas"):
            pool_lib.vcommPoolTrimAllHostArenas()
    except Exception:
        pass

    # Fast, deadlock-free multi-node exit handshake (avoids C10d/NCCL multi-PG destructor hangs at 0% GPU util)
    try:
        store = getattr(dist.distributed_c10d, "_get_default_store", lambda: None)()
        if store is not None and world_size > 1:
            cnt = store.add("vcomm_nk_exit_ready", 1)
            if cnt == world_size:
                store.set("vcomm_nk_exit_go", "1")
            else:
                store.wait(["vcomm_nk_exit_go"])
            if rank != 0:
                store.add("vcomm_nk_exit_ack", 1)
            else:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    if store.add("vcomm_nk_exit_ack", 0) >= world_size - 1:
                        break
                    time.sleep(0.02)
                time.sleep(0.08)
        elif rank == 0 and world_size > 1:
            time.sleep(0.3)
    except Exception:
        if rank == 0:
            time.sleep(0.3)

    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
