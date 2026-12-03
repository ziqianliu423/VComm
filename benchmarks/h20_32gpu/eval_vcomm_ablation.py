#!/usr/bin/env python3
"""
VComm 3-Group Ablation Study Worker (`VComm-Base` -> `+Opt1+2+3` -> `+Opt1+2+3+4 / VComm-Fast`).

Runs ONE fixed, production-representative 5D-Parallel + Colocated MoE RL communication setting
exercising EVERY communication buffer type and transport path simultaneously on each GPU:

  A. 10 Orthogonal NCCL ProcessGroups (2+ nodes; 8 groups on 1-node fallback):
     [Pure Intra-Node NVLink P2P]
       1. `tp_intra4`      : 4-GPU intra-node Tensor Parallel (AllReduce + RS/AG + full-mesh AlltoAll P2P)
       2. `tp_intra8_nvl`  : 8-GPU full-node NVLink P2P (AllReduce + RS/AG + multi-hop ±1/±2 P2P)
       3. `cp_intra2_p2p`  : 2-GPU intra-node Context Parallel Ring-Attention (bidirectional P2P Send/Recv + AG)
       4. `etp_intra2_p2p` : 2-GPU orthogonal intra-node Expert-TP (stride-2 NVLink P2P Send/Recv + AllReduce)
     [Pure Cross-Node GPUDirect RDMA (0 intra-node peers)]
       5. `pp_rdma_rail`   : Cross-node rail-aligned Pipeline Parallel (stride=L, RDMA Send/Recv + AlltoAll + AR)
       6. `edp_rdma_xrail` : Cross-node cross-rail Expert-DP (staggered cross-rail RDMA/PXN Send/Recv + AlltoAll + AR)
     [Hybrid Cross-Node RDMA + Intra-Node P2P]
       7. `world_global`   : Full-cluster global communicator (LL/LL128/SIMPLE AllReduce + Ring P2P)
       8. `dp_attn_rdma`   : Cross-node Attention-DP / FSDP (ReduceScatter + AllGather + AllReduce + Ring P2P)
       9. `ep_moe_hybrid`  : Cross-node MoE EP full-mesh AlltoAll (hybrid NVLink P2P + RoCEv2 RDMA AlltoAll)
      10. `rl_wsync_bcast` : Colocated RL Weight-Sync group (Broadcast + AllReduce + Ring P2P)

  B. 1 Real DeepEP V1 Hybrid Buffer (`deep_ep.Buffer`):
      11. Real `deep_ep.Buffer` V1 Hybrid (intra-node NVLink CUDA IPC + cross-node NVSHMEM IBGDA RDMA + 32 MB
          workspace, clamped <= 2040 MiB per DeepEP INT_MAX limit) transparently virtualized via
          `libvcomm_pg_hook.so` + ConnectX-7 VA-based Indirect MKey, verified with real `dispatch + combine`.

4-Group Progressive Ablation Matrix (Bilateral-Only -> +One-Sided -> +Opt1+2+3 Coalescing -> +Opt4 Batching):
  0. `vcomm-base-bilateral` (0,0,0,0, ep_offload=0) :
                                  VComm-Base supporting ONLY bilateral communication libraries (NCCL RDMA buffers +
                                  intra-node NVLink P2P); one-sided DeepEP V1 is NOT virtualized/offloaded and stays
                                  pinned in HBM during sleep.
  1. `vcomm-base`           (0,0,0,0, ep_offload=1) :
                                  Full Layer-1 mechanism (+One-Sided DeepEP V1 Indirect MKey + UMR + VMM/IPC; ~89%+
                                  HBM reclaim, 0 Graph re-capture; serial per-comm, no STATEFUL packing, no SuperSlab,
                                  no Umbrella MR, no GPU/CPU overlap, serial DeepEP peer UDS + Barrier #2).
  2. `vcomm-opt123`         (1,1,1,0, ep_offload=1) :
                                  + Opt 1+2+3 (`VComm-Base +opt1` Intra-Pool Memory & Metadata Coalescing):
                                  - Opt 1: Whole-pool 256B packed STATEFUL slab + P2P <=4 KiB header-only backup
                                  - Opt 2: Contiguous VA SuperSlab VMM + IPC SuperSlab coalescing
                                  - Opt 3: Single Umbrella DMA-BUF MR + async GPU scrub/H2D overlapped with CPU MR/UMR
                                           (+ DeepEP batched cuMemSetAccess & async rStream overlap)
                                  - Opt 4 OFF: NCCL groups still suspended/resumed serially + DeepEP serial UDS & Barrier #2.
  3. `vcomm-fast`           (1,1,1,1, ep_offload=1) :
                                  + Opt 1+2+3+4 (`VComm-Fast` Cross-Pool Batching, WithWorld Barrier & Parallel UDS):
                                  - Opt 4: Unified multi-pool batch VMM/MR + single WithWorld barrier + fused
                                           GatherDomainSlabs AllGather + parallel per-peer-PID UDS GetFd
                                           (+ DeepEP parallel multi-thread UDS FD prefetch & skip redundant Barrier #2).
"""

from __future__ import annotations

import argparse
import ctypes
import faulthandler
import json
import os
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


# Ablation matrix:
#   config_id -> (display_label, opt1_compact, opt2_superslab, opt3_umbrella, opt4_batch, ep_final_barrier, deepep_offload)
ABLATION_MATRIX: Dict[str, Tuple[str, int, int, int, int, int, int]] = {
    # Four progressive configurations on ONE fixed mixed setting (10 NCCL PG + 1 DeepEP V1 Hybrid):
    #   0. vcomm-base-bilateral : VComm-Base with bilateral NCCL (RDMA + P2P) ONLY; one-sided DeepEP stays pinned
    #   1. vcomm-base           : + One-sided DeepEP virtualization (full Layer-1 VComm-Base)
    #   2. vcomm-opt123         : + Intra-pool SuperSlab & Umbrella MR coalescing (`VComm-Base +opt1`)
    #   3. vcomm-fast           : + Cross-pool batching & scheduling (`VComm-Fast`)
    "vcomm-base-bilateral": ("VComm-Base (Bilateral Only)",       0, 0, 0, 0, 1, 0),
    "vcomm-base":           ("VComm-Base (Full Layer-1)",         0, 0, 0, 0, 1, 1),
    "vcomm-opt123":         ("+Opt1+2+3 (Intra-Pool Coalesce)",   1, 1, 1, 0, 1, 1),
    "vcomm-fast":           ("+Opt1+2+3+4 (VComm-Fast Batch)",    1, 1, 1, 1, 0, 1),
}

CONFIG_ALIASES: Dict[str, str] = {
    "bilateral": "vcomm-base-bilateral",
    "base-bilateral": "vcomm-base-bilateral",
    "vcomm-bilateral": "vcomm-base-bilateral",
    "vcomm-base-bilateral": "vcomm-base-bilateral",
    "vcomm-base-nccl": "vcomm-base-bilateral",
    "base": "vcomm-base",
    "vcomm-base": "vcomm-base",
    "opt1": "vcomm-opt123",
    "vcomm-base+opt1": "vcomm-opt123",
    "opt123": "vcomm-opt123",
    "vcomm-opt123": "vcomm-opt123",
    "opt1234": "vcomm-fast",
    "vcomm-opt1234": "vcomm-fast",
    "fast": "vcomm-fast",
    "vcomm-fast": "vcomm-fast",
}

CSV_HEADER = (
    "config,label,opt1_compact,opt2_superslab,opt3_umbrella,opt4_batch,"
    "world_size,num_nodes,nccl_groups,deepep_backend,nvl_mb,rdma_mb,"
    "active_hbm_mb,nccl_hbm_mb,deepep_hbm_mb,reclaimed_mb,reclaim_pct,residual_mb,"
    "host_backup_kb,nccl_susp_ms,nccl_res_ms,deepep_susp_ms,deepep_res_ms,"
    "ep_local_ms,ep_barrier1_ms,ep_peers_ms,ep_barrier2_ms,"
    "suspend_ms,resume_ms,total_ms,p99_total_ms,eff_bw_gibs,"
    "graph_pass,nccl_ok,deepep_ok,va_invariant,rkey_invariant,status,"
    # --- Mechanism flags (appended; old 37/38-column logs still parse) ---
    "ep_final_barrier,deepep_offload"
)


@dataclass
class CommGroupSpec:
    name: str
    role: str      # "hybrid_rdma_p2p" | "pure_p2p" | "pure_rdma"
    pattern: str   # warmup collective pattern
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
    """When libvcomm_hostname_shim.so is preloaded, ensure VCOMM_HOSTNAME_OVERRIDE is unique per node
    BEFORE importing torch/deep_ep/nvshmem so identical-hostname H20 containers never collide in NVSHMEM.
    """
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
        raw_host = socket.gethostname()
        os.environ["VCOMM_HOSTNAME_OVERRIDE"] = f"{raw_host}-node{node_rank_s}"


def _verify_unique_node_hostnames(rank: int, local_world_size: int, num_nodes: int) -> None:
    """Fail fast if multi-node containers still report identical hostnames to NVSHMEM."""
    import torch.distributed as dist

    if num_nodes <= 1:
        return
    my_node = rank // max(1, local_world_size)
    my_host = socket.gethostname()
    gathered: List[Optional[Tuple[int, str]]] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, (my_node, my_host))

    node_to_hosts: Dict[int, set] = {}
    host_to_nodes: Dict[str, set] = {}
    for item in gathered:
        if item is None:
            continue
        nd, hn = item
        node_to_hosts.setdefault(nd, set()).add(hn)
        host_to_nodes.setdefault(hn, set()).add(nd)

    dup_hosts = {h: sorted(nds) for h, nds in host_to_nodes.items() if len(nds) > 1}
    if dup_hosts:
        raise RuntimeError(
            f"Multi-node NVSHMEM/DeepEP V1 requires distinct hostnames per node, but duplicate hostnames "
            f"were observed across nodes: {dup_hosts}. Ensure libvcomm_hostname_shim.so is in LD_PRELOAD "
            f"and VCOMM_HOSTNAME_OVERRIDE is set per node (run via run_vcomm_ablation.sh/.py)."
        )
    split_nodes = {nd: sorted(hs) for nd, hs in node_to_hosts.items() if len(hs) > 1}
    if split_nodes:
        raise RuntimeError(
            f"Ranks on the same node reported different hostnames: {split_nodes}. "
            f"All GPUs on one node must share the exact same hostname for NVLink IPC."
        )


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


def _staggered_cross_node_partitions(num_nodes: int, local_world_size: int) -> List[List[int]]:
    """Build exact cross-rail staggered cross-node partitions: r(n, g) = n * L + ((g + n) % L).

    Every rank belongs to exactly ONE group, has 0 intra-node peers, and communicates over
    cross-rail RoCEv2 RDMA / PXN with completely different peer pairings than rail-aligned PP.
    """
    groups: List[List[int]] = []
    for g in range(local_world_size):
        grp = [n * local_world_size + ((g + n) % local_world_size) for n in range(num_nodes)]
        groups.append(grp)
    return groups


def build_complex_mixed_setting_groups(
    rank: int,
    world_size: int,
    local_world_size: int,
    num_nodes: int,
) -> List[CommGroupSpec]:
    """Build ONE complex 5D-Parallel + Colocated RL topology spanning P2P, RDMA, and Hybrid AlltoAll.

    Every group forms a mathematically exact partition of all ranks and is created/materialized
    in identical deterministic order on every rank so serial per-comm suspend/resume (Opt4=0)
    is 100% deadlock-free across all orthogonal dimensions.
    """
    import torch.distributed as dist

    tp4 = min(4, local_world_size) if local_world_size >= 4 else max(2, local_world_size)
    specs: List[Tuple[str, str, str, List[List[int]]]] = [
        # 1. Global WORLD (Cross-Node RDMA + Intra-Node P2P)
        ("world_global", "hybrid_rdma_p2p", "allreduce_ring_p2p", [list(range(world_size))]),
    ]

    # 2. Intra-Node 4-GPU Tensor Parallel (Pure NVLink P2P + Full-Mesh AlltoAll + RS/AG)
    if tp4 >= 2 and tp4 <= world_size:
        specs.append(("tp_intra4", "pure_p2p", "p2p_tp_a2a", _partition_ranks(world_size, tp4, stride=1)))

    # 3. Full-Node 8-GPU NVLink P2P Group (Multi-hop ±1/±2 NVLink P2P + RS/AG)
    if local_world_size >= 8 and local_world_size <= world_size:
        specs.append(("tp_intra8_nvl", "pure_p2p", "p2p_nvl_multihop", _partition_ranks(world_size, local_world_size, stride=1)))

    # 4. Intra-Node 2-GPU Context Parallel Ring-Attention (Pure NVLink P2P Send/Recv + AG)
    if local_world_size >= 2:
        specs.append(("cp_intra2_p2p", "pure_p2p", "p2p_pair_ag", _partition_ranks(world_size, 2, stride=1)))

    # 5. Orthogonal Intra-Node 2-GPU Expert-TP (Stride-2 NVLink P2P Send/Recv + AllReduce)
    if local_world_size >= 4:
        specs.append(("etp_intra2_p2p", "pure_p2p", "p2p_pair_ar", _partition_ranks(world_size, 2, stride=2)))

    if num_nodes >= 2:
        # 6. Cross-Node Rail-Aligned Pipeline Parallel (Pure RoCEv2 RDMA, 0 intra-node peers!)
        specs.append(("pp_rdma_rail", "pure_rdma", "rdma_pp_a2a", _partition_ranks(world_size, num_nodes, stride=local_world_size)))

        # 7. Cross-Node Cross-Rail Expert-DP (Staggered Cross-Rail RoCEv2 RDMA / PXN, 0 intra-node peers!)
        if local_world_size >= 2:
            specs.append(("edp_rdma_xrail", "pure_rdma", "rdma_pp_a2a", _staggered_cross_node_partitions(num_nodes, local_world_size)))

        # 8. Cross-Node Attention-DP / FSDP (Hybrid RDMA + P2P: ReduceScatter + AllGather + AllReduce)
        dp_size = max(2, world_size // max(1, tp4))
        specs.append(("dp_attn_rdma", "hybrid_rdma_p2p", "fsdp_rs_ag_ar", _partition_ranks(world_size, dp_size, stride=tp4)))

        # 9. Cross-Node MoE Expert Parallel Full-Mesh AlltoAll (Hybrid RDMA + P2P AlltoAll!)
        if num_nodes >= 4 and local_world_size >= 8 and (local_world_size % 2 == 0):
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
        else:
            ep_size = min(8, world_size)
            ep_stride = max(1, world_size // ep_size)
            ep_parts = _partition_ranks(world_size, ep_size, stride=ep_stride)
        specs.append(("ep_moe_hybrid", "hybrid_rdma_p2p", "moe_alltoall_ar", ep_parts))

        # 10. Colocated RL Weight-Sync Communicator (Full-Cluster Broadcast + AllReduce + Ring P2P)
        specs.append(("rl_wsync_bcast", "hybrid_rdma_p2p", "wsync_bcast_ar", [list(range(world_size))]))
    else:
        # Single-node fallback (still exercises 8 diverse intra-node P2P + AlltoAll + Broadcast groups)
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


def warmup_complex_nccl_groups(
    my_groups: List[CommGroupSpec],
    rank: int,
    device: Any,
) -> None:
    """Materialize all NCCL communicators in identical global order and exercise EVERY transport buffer:
    - LL (4 KB), LL128 (128 KB), SIMPLE (16 MB) AllReduce (Ring + Tree)
    - ReduceScatter / AllGather (FSDP / TP sequence-parallel channels)
    - Broadcast (RL weight-sync channels)
    - Single-hop & multi-hop P2P Send/Recv (NVLink P2P + Cross-Node RDMA PP/PXN channels)
    - Full-mesh AlltoAll (TP intra-node P2P, pure cross-node RDMA, & MoE hybrid RDMA+P2P channels)
    """
    import torch
    import torch.distributed as dist

    buf_ll = torch.ones((1024,), dtype=torch.float32, device=device)               # 4 KB -> LL
    buf_ll128 = torch.ones((32768,), dtype=torch.float32, device=device)           # 128 KB -> LL128
    buf_simple = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)  # 16 MB -> SIMPLE
    p2p_send = torch.full((256 * 1024,), float(rank + 1), dtype=torch.float32, device=device)
    p2p_recv = torch.empty_like(p2p_send)

    for g in my_groups:
        pg = g.pg
        grp_ranks = g.ranks
        gsz = len(grp_ranks)
        pos = grp_ranks.index(rank)

        # Always trigger LL, LL128, and SIMPLE protocol buffers & RDMA MR registrations
        dist.all_reduce(buf_ll, group=pg)
        dist.all_reduce(buf_ll128, group=pg)
        dist.all_reduce(buf_simple, group=pg)

        # Ring-shift P2P Send/Recv (activates direct NVLink P2P or Cross-Node RDMA send/recv buffers)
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
            # Bidirectional cross-node PP activation/grad Send/Recv + full cross-node RDMA AlltoAll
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

        # Barrier per group guarantees identical NCCL comm seq ordering across all ranks
        torch.cuda.synchronize(device)
        dist.barrier()

    del buf_ll, buf_ll128, buf_simple, p2p_send, p2p_recv
    torch.cuda.empty_cache()


class DeepEPWrapper:
    """Unified wrapper over 1 Real DeepEP V1 Hybrid (`deep_ep.Buffer`) or optional `vcommPool` SymmEP fallback."""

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
        enable_offload: bool = True,
    ) -> None:
        self.backend = "none"
        self.ep_buf: Any = None
        self.device = device
        self.rank = rank
        self.world_size = world_size
        self.num_nodes = num_nodes
        self.enable_offload = bool(enable_offload)
        # Clamp <= 2040 MiB to respect DeepEP V1 Normal INT_MAX signed 32-bit byte-count limit
        self.nvl_mb = min(int(nvl_mb), 2040)
        self.rdma_mb = min(int(rdma_mb), 2040) if num_nodes > 1 else 0

        # Real DeepEP V1 MoE traffic parameters
        self.num_experts = max(64, world_size * 2)
        if self.num_experts % world_size != 0:
            self.num_experts = ((self.num_experts + world_size - 1) // world_size) * world_size
        self.hidden_size = 2048
        self.num_topk = min(4, world_size)
        self.num_tokens = 256
        self.topk_dtype: Any = None
        self.orig_nvl_va: int = 0
        self.orig_rdma_va: int = 0

        # Optional SymmEP fallback handles
        self.pool_lib: Any = None
        self.ibv_lib: Any = None
        self.ibv_ctx: Any = None
        self.ibv_pd: Any = None
        self.ep_pool: Any = None
        self.ep_ptr: Any = None
        self.ep_mr: Any = None
        self.init_rkey: int = 0

        if backend_req == "none":
            self.nvl_mb = 0
            self.rdma_mb = 0
            return

        use_real_deepep = False
        if backend_req in ("auto", "v1_hybrid"):
            try:
                import deep_ep  # noqa: F401

                use_real_deepep = True
            except Exception as exc:
                if backend_req == "v1_hybrid":
                    raise RuntimeError(
                        f"Requested --deepep-backend v1_hybrid (1 Real DeepEP V1 Hybrid Buffer) "
                        f"but `import deep_ep` failed: {exc}"
                    )
                use_real_deepep = False

        if use_real_deepep:
            self._init_real_deepep_v1(world_nccl_pg)
        else:
            self._init_symmep_fallback(local_rank, rdma_mb)

    def _init_real_deepep_v1(self, world_nccl_pg: Any) -> None:
        from contextlib import nullcontext
        import deep_ep
        import torch
        from vcomm.nccl_hook import exclude_new_comms_scope

        align_b = 2 * 1024 * 1024
        num_nvl_bytes = ((self.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b if self.nvl_mb > 0 else 0
        num_rdma_bytes = ((self.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b if self.rdma_mb > 0 else 0
        self.backend = "deepep_v1_hybrid" if num_rdma_bytes > 0 else "deepep_v1_nvl"
        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)

        init_ctx = nullcontext() if self.enable_offload else exclude_new_comms_scope(max_nchannels=None)
        with init_ctx:
            self.ep_buf = deep_ep.Buffer(
                world_nccl_pg,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=False,
                explicitly_destroy=True,
            )
        if self.enable_offload:
            assert hasattr(self.ep_buf, "_vcomm_adapter"), (
                "Real deep_ep.Buffer was NOT hooked by VComm! Ensure enable_deepep_hook() ran before importing deep_ep."
            )
        else:
            assert not hasattr(self.ep_buf, "_vcomm_adapter"), (
                "Bilateral-only mode expected unhooked native deep_ep.Buffer! Check VCOMM_ENABLE_DEEPEP_OFFLOAD=0."
            )
        rt = getattr(self.ep_buf, "runtime", None)
        if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
            if num_nvl_bytes > 0:
                self.orig_nvl_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, False).data_ptr())
            if num_rdma_bytes > 0:
                self.orig_rdma_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, True).data_ptr())

        # Warmup real DeepEP dispatch + combine to materialize NVLink IPC + NVSHMEM IBGDA RDMA paths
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
        cfg.enable_offload = 1 if self.enable_offload else 0

        self.ep_pool = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolCreate(ctypes.byref(cfg), ctypes.byref(self.ep_pool))
        if rc != 0:
            raise RuntimeError(f"vcommPoolCreate(symmep) failed rc={rc}")
        self.ep_ptr = ctypes.c_void_p()
        rc = self.pool_lib.vcommPoolAlloc(self.ep_pool, ep_bytes, 0x04, ctypes.byref(self.ep_ptr), None, None)
        if rc != 0:
            raise RuntimeError(f"vcommPoolAlloc(symmep) failed rc={rc}")
        self.ep_mr = ctypes.POINTER(VCommStableMrC)()
        mr_mode = 2 if self.enable_offload else 1
        rc = self.pool_lib.vcommPoolRegMr(
            self.ep_pool, self.ibv_pd, self.ep_ptr, ep_bytes, 1 | 2 | 4, mr_mode, ctypes.byref(self.ep_mr)
        )
        if rc != 0:
            raise RuntimeError(f"vcommPoolRegMr(symmep) failed rc={rc}")
        self.orig_rdma_va = int(self.ep_ptr.value)
        self.init_rkey = int(self.ep_mr.contents.pub.rkey)

    def get_graph_view_ptr(self) -> int:
        if self.orig_rdma_va:
            return self.orig_rdma_va
        return self.orig_nvl_va

    def pause(self) -> float:
        if not self.enable_offload:
            return 0.0
        t0 = time.perf_counter()
        if self.ep_buf is not None:
            self.ep_buf.vcomm_pause()
        elif self.ep_pool is not None:
            rc = int(self.pool_lib.vcommPoolSuspend(self.ep_pool))
            if rc != 0:
                raise RuntimeError(f"vcommPoolSuspend(symmep) failed rc={rc}")
        return (time.perf_counter() - t0) * 1e3

    def resume(self) -> Tuple[float, bool, bool, Dict[str, float]]:
        import torch

        detail: Dict[str, float] = {
            "local_resume_ms": 0.0,
            "barrier1_ms": 0.0,
            "peers_ms": 0.0,
            "barrier2_ms": 0.0,
        }
        if not self.enable_offload:
            return 0.0, True, True, detail
        t0 = time.perf_counter()
        va_ok = True
        rkey_ok = True
        if self.ep_buf is not None:
            res = self.ep_buf.vcomm_resume()
            va_ok = bool(res.get("va_invariant", True))
            rkey_ok = bool(res.get("rkey_invariant", True))
            detail["local_resume_ms"] = float(res.get("local_resume_ms", res.get("local_resume_us", 0.0) / 1e3))
            detail["barrier1_ms"] = float(res.get("barrier1_ms", 0.0))
            detail["peers_ms"] = float(res.get("peers_ms", 0.0))
            detail["barrier2_ms"] = float(res.get("barrier2_ms", 0.0))
            rt = getattr(self.ep_buf, "runtime", None)
            if rt is not None and hasattr(rt, "get_local_buffer_tensor"):
                if self.orig_nvl_va:
                    cur_nvl_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, False).data_ptr())
                    if cur_nvl_va != self.orig_nvl_va:
                        va_ok = False
                if self.orig_rdma_va:
                    cur_rdma_va = int(rt.get_local_buffer_tensor(torch.uint8, 0, True).data_ptr())
                    if cur_rdma_va != self.orig_rdma_va:
                        va_ok = False
        elif self.ep_pool is not None:
            rc = int(self.pool_lib.vcommPoolResume(self.ep_pool))
            if rc != 0:
                raise RuntimeError(f"vcommPoolResume(symmep) failed rc={rc}")
            va_ok = int(self.ep_ptr.value) == self.orig_rdma_va
            rkey_ok = int(self.ep_mr.contents.pub.rkey) == self.init_rkey
            detail["local_resume_ms"] = (time.perf_counter() - t0) * 1e3
        return (time.perf_counter() - t0) * 1e3, va_ok, rkey_ok, detail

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
    my_groups: List[CommGroupSpec],
    ep_view_ptr: int,
    device: Any,
) -> Tuple[Any, Any, Any, Any, float]:
    """Capture a CUDA Graph touching ALL three transport classes simultaneously:
      - Hybrid RDMA+P2P (`world_global`)
      - Pure Intra-Node NVLink P2P (`tp_intra4`)
      - Pure Cross-Node RoCEv2 RDMA (`pp_rdma_rail`, when multi-node)
      - Invariant DeepEP heap VA (`cudaMemcpyAsync` save -> D2D round-trip -> restore)
    """
    import torch
    import torch.distributed as dist

    by_name = {g.name: g for g in my_groups}
    graph_groups: List[CommGroupSpec] = []
    for cand in ("world_global", "tp_intra4", "pp_rdma_rail"):
        if cand in by_name:
            graph_groups.append(by_name[cand])
    if not graph_groups:
        graph_groups.append(my_groups[0])

    inp = torch.ones((16384,), dtype=torch.float32, device=device)
    out = torch.zeros_like(inp)
    saved_ep_4k = torch.empty((4096,), dtype=torch.uint8, device=device)
    expected = 1.0
    for g in graph_groups:
        expected *= float(len(g.ranks))

    cudart = ctypes.CDLL("libcudart.so")
    cudart.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]

    s = torch.cuda.Stream(device=device)
    s.wait_stream(torch.cuda.current_stream(device))

    def _body() -> None:
        out.copy_(inp)
        for g in graph_groups:
            dist.all_reduce(out, group=g.pg)
        if ep_view_ptr:
            # Save original 4 KiB at ep_view_ptr, round-trip `out` through the invariant DeepEP VA,
            # then restore original bytes so DeepEP V1 internode head/tail/sync slots remain untouched.
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(saved_ep_4k.data_ptr()),
                ctypes.c_void_p(ep_view_ptr),
                4096,
                3,  # cudaMemcpyDeviceToDevice
                ctypes.c_void_p(s.cuda_stream),
            )
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(ep_view_ptr),
                ctypes.c_void_p(out.data_ptr()),
                4096,
                3,
                ctypes.c_void_p(s.cuda_stream),
            )
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(out.data_ptr()),
                ctypes.c_void_p(ep_view_ptr),
                4096,
                3,
                ctypes.c_void_p(s.cuda_stream),
            )
            cudart.cudaMemcpyAsync(
                ctypes.c_void_p(ep_view_ptr),
                ctypes.c_void_p(saved_ep_4k.data_ptr()),
                4096,
                3,
                ctypes.c_void_p(s.cuda_stream),
            )

    with torch.cuda.stream(s):
        for _ in range(2):
            _body()
    torch.cuda.current_stream(device).wait_stream(s)
    torch.cuda.synchronize(device)

    g_obj = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_obj, stream=s):
        _body()
    torch.cuda.synchronize(device)
    return g_obj, inp, out, saved_ep_4k, expected


def main() -> None:
    _ensure_per_node_hostname_env()

    ap = argparse.ArgumentParser(
        description="VComm 4-Group Ablation Worker: Bilateral-Only -> VComm-Base -> +Opt1+2+3 -> VComm-Fast (10 NCCL + 1 Real DeepEP V1 Hybrid)"
    )
    ap.add_argument("--config", default="", help="Config id (see ABLATION_MATRIX); omit when using --opt-spec")
    ap.add_argument(
        "--opt-spec",
        default="",
        help="Arbitrary config as 'label:opt1:opt2:opt3:opt4:ep_final_barrier[:ep_offload]'",
    )
    ap.add_argument("--iters", type=int, default=5, help="Total cycles (iter 0 = cold warmup, iters 1..N-1 = steady)")
    ap.add_argument("--nvl-mb", type=int, default=512, help="DeepEP V1 intra-node NVLink IPC buffer size (MB, <=2040)")
    ap.add_argument("--rdma-mb", type=int, default=1024, help="DeepEP V1 cross-node RDMA symmetric heap size (MB, <=2040)")
    ap.add_argument(
        "--deepep-backend",
        choices=["v1_hybrid", "auto", "symmep", "none"],
        default="v1_hybrid",
        help="Default v1_hybrid enforces 1 real deep_ep.Buffer V1 Hybrid instance",
    )
    ap.add_argument("--sleep-alloc-mb", type=int, default=256, help="Transient KV-like tensor alloc during sleep (MB)")
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if args.opt_spec:
        parts = args.opt_spec.split(":")
        if len(parts) not in (6, 7):
            raise SystemExit(f"--opt-spec expects label:o1:o2:o3:o4:ep_bar2[:ep_offload], got {args.opt_spec!r}")
        canon_cfg = parts[0].strip()
        label = canon_cfg
        opt1, opt2, opt3, opt4, ep_final_bar = (int(p) for p in parts[1:6])
        ep_offload = int(parts[6]) if len(parts) == 7 else 1
    else:
        if not args.config:
            raise SystemExit("one of --config / --opt-spec is required")
        canon_cfg = CONFIG_ALIASES[args.config]
        label, opt1, opt2, opt3, opt4, ep_final_bar, ep_offload = ABLATION_MATRIX[canon_cfg]

    # Enforce the exact Layer-1/2 env switches BEFORE initializing CUDA/NCCL/DeepEP!
    os.environ["VCOMM_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_POOL_ENABLE_OFFLOAD"] = "1"
    os.environ["VCOMM_ENABLE_DEEPEP_OFFLOAD"] = str(ep_offload)
    os.environ["VCOMM_POOL_OPT_CTRL_COMPACT"] = str(opt1)
    os.environ["VCOMM_POOL_OPT_SUPERSLAB"] = str(opt2)
    os.environ["VCOMM_POOL_OPT_UMBRELLA"] = str(opt3)
    os.environ["VCOMM_POOL_OPT_BATCH"] = str(opt4)
    os.environ["VCOMM_DEEPEP_RESUME_FINAL_BARRIER"] = str(ep_final_bar)
    os.environ.setdefault("VCOMM_POOL_STATEFUL_RESIDENT_MB", "0")
    os.environ.setdefault("EP_SUPPRESS_NCCL_CHECK", "1")
    os.environ.setdefault("NCCL_PXN_DISABLE", "1")

    # Install DeepEP hook BEFORE importing deep_ep ONLY when one-sided DeepEP offload is enabled
    from vcomm.deepep_hook import enable_deepep_hook
    from vcomm.nccl_hook import VCommProcessGroupHook

    if ep_offload:
        enable_deepep_hook()

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # Pure CPU Gloo default group so cluster barriers never touch suspended NCCL communicators
    dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", str(torch.cuda.device_count())))
    num_nodes = max(1, world_size // max(1, local_world_size))

    # Fail-fast check: multi-node NVSHMEM/DeepEP V1 requires distinct hostnames per node
    _verify_unique_node_hostnames(rank, local_world_size, num_nodes)

    # Only global Rank 0 emits [VCOMM_RESUME_PROF] lines so both Zero-SSH and torchrun logs parse cleanly
    if rank != 0:
        os.environ["VCOMM_RESUME_PROF"] = "0"

    dist.barrier()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    hbm_base = gpu_used_mb()

    # 1. Create & warmup ONE complex 10-group 5D-Parallel + RL NCCL topology (P2P + RDMA + Hybrid)
    nccl_groups = build_complex_mixed_setting_groups(rank, world_size, local_world_size, num_nodes)
    warmup_complex_nccl_groups(nccl_groups, rank, device)

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_nccl = gpu_used_mb()
    nccl_hbm_mb = max(0.0, hbm_after_nccl - hbm_base)

    # 2. Allocate & warmup 1 Real DeepEP V1 Hybrid Buffer (NVLink IPC + Cross-Node NVSHMEM IBGDA RDMA)
    world_nccl_pg = nccl_groups[0].pg
    ep_wrap = DeepEPWrapper(
        backend_req=args.deepep_backend,
        world_nccl_pg=world_nccl_pg,
        rank=rank,
        world_size=world_size,
        num_nodes=num_nodes,
        local_rank=local_rank,
        nvl_mb=args.nvl_mb,
        rdma_mb=args.rdma_mb,
        device=device,
        enable_offload=bool(ep_offload),
    )

    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    dist.barrier()
    hbm_after_ep = gpu_used_mb()
    deepep_hbm_mb = max(0.0, hbm_after_ep - hbm_after_nccl)
    active_hbm_mb = max(1.0, hbm_after_ep - hbm_base)

    # 3. Pre-capture verification CUDA Graph (Hybrid WORLD + Pure P2P TP + Pure RDMA PP + DeepEP VA)
    cap_graph, graph_in, graph_out, graph_ep_bak, graph_expected = capture_verification_graph(
        nccl_groups, ep_wrap.get_graph_view_ptr(), device
    )
    _keep_graph_refs = (graph_in, graph_ep_bak)
    verify_buf = torch.ones((4096,), dtype=torch.float32, device=device)

    hook = VCommProcessGroupHook(device_id=local_rank)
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
    ep_loc_list: List[float] = []
    ep_b1_list: List[float] = []
    ep_peers_list: List[float] = []
    ep_b2_list: List[float] = []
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
        p2p_cnt = sum(1 for g in nccl_groups if g.role == "pure_p2p")
        rdma_cnt = sum(1 for g in nccl_groups if g.role == "pure_rdma")
        hyb_cnt = sum(1 for g in nccl_groups if g.role == "hybrid_rdma_p2p")
        grp_summary = ", ".join(f"{g.name}({len(g.ranks)}g:{g.role})" for g in nccl_groups)
        ep_mode_str = "VComm-Offloaded" if ep_offload else "Pinned-Native (Bilateral-Only Mode)"
        print(
            f"\n=== [{canon_cfg}] {label} | opts=({opt1},{opt2},{opt3},{opt4}) ep_bar2={ep_final_bar} ep_offload={ep_offload} | "
            f"{num_nodes}x{local_world_size}={world_size} GPUs ===\n"
            f"  Complex Topology ({len(nccl_groups)} NCCL groups: {p2p_cnt} P2P + {rdma_cnt} RDMA + {hyb_cnt} Hybrid, tracked={len(comm_handles)}):\n"
            f"    {grp_summary}\n"
            f"  DeepEP Buffer    : 1x {ep_wrap.backend} [{ep_mode_str}] (NVL={ep_wrap.nvl_mb} MB, RDMA={ep_wrap.rdma_mb} MB)\n"
            f"  Active Comm HBM  : {active_hbm_mb:.1f} MB/GPU (NCCL={nccl_hbm_mb:.1f} MB + DeepEP={deepep_hbm_mb:.1f} MB)",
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
        ep_r_ms, va_ok, rkey_ok, ep_det = ep_wrap.resume()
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

        # Post-resume verification 2: Live collectives across ALL 10 NCCL groups (AllReduce + AlltoAll)
        for g in nccl_groups:
            verify_buf.fill_(1.0)
            dist.all_reduce(verify_buf, group=g.pg)
            torch.cuda.synchronize(device)
            if abs(float(verify_buf[0].item()) - float(len(g.ranks))) > 1e-3:
                nccl_ok = 0
            if g.pattern in ("p2p_tp_a2a", "moe_alltoall_ar", "rdma_pp_a2a"):
                gsz = len(g.ranks)
                a_in = torch.full((gsz * 1024,), 2.0, dtype=torch.float32, device=device)
                a_out = torch.zeros_like(a_in)
                dist.all_to_all_single(a_out, a_in, group=g.pg)
                torch.cuda.synchronize(device)
                if abs(float(a_out[0].item()) - 2.0) > 1e-3:
                    nccl_ok = 0
                del a_in, a_out

        # Post-resume verification 3: Live DeepEP V1 dispatch + combine
        if not ep_wrap.verify_traffic():
            deepep_ok = 0

        if it >= 1:
            nccl_susp_list.append(nccl_s_ms)
            nccl_res_list.append(nccl_r_ms)
            ep_susp_list.append(ep_s_ms)
            ep_res_list.append(ep_r_ms)
            ep_loc_list.append(ep_det["local_resume_ms"])
            ep_b1_list.append(ep_det["barrier1_ms"])
            ep_peers_list.append(ep_det["peers_ms"])
            ep_b2_list.append(ep_det["barrier2_ms"])
            susp_list.append(total_s_ms)
            res_list.append(total_r_ms)
            tot_list.append(total_s_ms + total_r_ms)

        if rank == 0:
            tag = "COLD" if it == 0 else f"STEADY#{it}"
            print(
                f"  [{tag:8s}] Susp={total_s_ms:8.2f} ms (NCCL {nccl_s_ms:7.2f} + EP {ep_s_ms:6.2f}) | "
                f"Res={total_r_ms:8.2f} ms (NCCL {nccl_r_ms:7.2f} + EP {ep_r_ms:6.2f} "
                f"[loc={ep_det['local_resume_ms']:.1f} b1={ep_det['barrier1_ms']:.1f} "
                f"peers={ep_det['peers_ms']:.1f} b2={ep_det['barrier2_ms']:.1f}]) | "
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
    med_ep_loc = statistics.median(ep_loc_list)
    med_ep_b1 = statistics.median(ep_b1_list)
    med_ep_peers = statistics.median(ep_peers_list)
    med_ep_b2 = statistics.median(ep_b2_list)
    med_s = statistics.median(susp_list)
    med_r = statistics.median(res_list)
    med_tot = statistics.median(tot_list)
    p99_tot = percentile(tot_list, 0.99)
    eff_bw = (reclaimed_mb / 1024.0) / max(1e-6, med_tot / 1e3)

    all_ok = bool(graph_pass and nccl_ok and deepep_ok and va_inv_ok and rkey_inv_ok)
    status = "PASS" if all_ok else "FAIL"

    csv_row = (
        f"{canon_cfg},{label},{opt1},{opt2},{opt3},{opt4},"
        f"{world_size},{num_nodes},{len(nccl_groups)},{ep_wrap.backend},{ep_wrap.nvl_mb},{ep_wrap.rdma_mb},"
        f"{active_hbm_mb:.1f},{nccl_hbm_mb:.1f},{deepep_hbm_mb:.1f},{reclaimed_mb:.1f},{reclaim_pct:.2f},{residual_mb:.1f},"
        f"{host_backup_kb:.1f},{med_nccl_s:.2f},{med_nccl_r:.2f},{med_ep_s:.2f},{med_ep_r:.2f},"
        f"{med_ep_loc:.2f},{med_ep_b1:.2f},{med_ep_peers:.2f},{med_ep_b2:.2f},"
        f"{med_s:.2f},{med_r:.2f},{med_tot:.2f},{p99_tot:.2f},{eff_bw:.2f},"
        f"{graph_pass},{nccl_ok},{deepep_ok},{va_inv_ok},{rkey_inv_ok},{status},"
        f"{ep_final_bar},{ep_offload}"
    )

    if rank == 0:
        print(f"CSV_ABL,{csv_row}", flush=True)
        if args.out_json:
            payload = {
                "config": canon_cfg,
                "label": label,
                "opt1_compact": opt1,
                "opt2_superslab": opt2,
                "opt3_umbrella": opt3,
                "opt4_batch": opt4,
                "ep_final_barrier": ep_final_bar,
                "deepep_offload": ep_offload,
                "opts": {"opt1": opt1, "opt2": opt2, "opt3": opt3, "opt4": opt4},
                "world_size": world_size,
                "num_nodes": num_nodes,
                "local_world_size": local_world_size,
                "nccl_groups": len(nccl_groups),
                "nccl_group_specs": [
                    {"name": g.name, "role": g.role, "pattern": g.pattern, "size": len(g.ranks)}
                    for g in nccl_groups
                ],
                "tracked_comms": len(comm_handles),
                "deepep_backend": ep_wrap.backend,
                "nvl_mb": ep_wrap.nvl_mb,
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
                "ep_local_ms": round(med_ep_loc, 2),
                "ep_barrier1_ms": round(med_ep_b1, 2),
                "ep_peers_ms": round(med_ep_peers, 2),
                "ep_barrier2_ms": round(med_ep_b2, 2),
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

    # Synchronously release CUDA Graph + pinned host backup arenas BEFORE os._exit(0)
    # so container cgroups immediately reclaim 100% of cudaHostAlloc RAM prior to the next run.
    try:
        cap_graph.reset()
        del cap_graph, graph_in, graph_out, graph_ep_bak, _keep_graph_refs, verify_buf
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
    except Exception:
        pass
    try:
        pool_so = "/opt/vcomm/lib/libvcomm_pool.so"
        pool_lib = ctypes.CDLL(pool_so if os.path.isfile(pool_so) else "libvcomm_pool.so", mode=ctypes.RTLD_GLOBAL)
        if hasattr(pool_lib, "vcommPoolTrimAllHostArenas"):
            pool_lib.vcommPoolTrimAllHostArenas()
    except Exception:
        pass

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

    ep_wrap.destroy()
    dist.destroy_process_group()
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
