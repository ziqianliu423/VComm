#!/usr/bin/env python3
"""End-to-End Multi-Node PyTorch + DeepEP + veRL/slime VComm Integration Test.

Verifies all 3 production hooks live on GPU hardware:
  1. PyTorch ProcessGroupNCCL (`LD_PRELOAD=libvcomm_pg_hook.so:libnccl.so.2.32.7`)
     with heterogeneous orthogonal ProcessGroups (`world`, `pair_01`, `pair_12`, `pair_02`)
     suspended/resumed in 1 RTT via `ncclCommSuspendBatchWithWorld` / `ncclCommResumeBatchWithWorld`.
  2. `VCommDeepEPBuffer` (real ConnectX-7 mlx5dv Indirect MKey + Local_Inv Fencing + UMR + CUDA VMM)
     exposed as a zero-copy PyTorch CUDA Tensor at invariant `symBase` & `rkey`.
  3. `VCommColocatedManager.offload_actor()` -> temporary Rollout KV-cache HBM allocation ->
     `VCommColocatedManager.onload_actor()` -> real one-sided RDMA WRITE with pre-pause RKey ->
     pre-captured `torch.cuda.CUDAGraph.replay()` with ZERO graph re-capture & bit-exact output!
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

# Add repo `python/` directory to import path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

from vcomm import (  # noqa: E402
    VCommColocatedManager,
    VCommDeepEPBuffer,
    monkey_patch_torch_distributed,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, default=int(os.environ.get("RANK", "0")))
    parser.add_argument("--world-size", type=int, default=int(os.environ.get("WORLD_SIZE", "3")))
    parser.add_argument("--master-addr", type=str, default=os.environ.get("MASTER_ADDR", "192.168.2.5"))
    parser.add_argument("--master-port", type=int, default=int(os.environ.get("MASTER_PORT", "29940")))
    parser.add_argument("--ep-port", type=int, default=29945)
    parser.add_argument("--ep-mb", type=int, default=128)
    parser.add_argument("--kv-mb", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--gid-index", type=int, default=3)
    args = parser.parse_args()

    os.environ["MASTER_ADDR"] = args.master_addr
    os.environ["MASTER_PORT"] = str(args.master_port)
    os.environ["RANK"] = str(args.rank)
    os.environ["WORLD_SIZE"] = str(args.world_size)

    torch.cuda.set_device(0)
    dist.init_process_group(backend="nccl", rank=args.rank, world_size=args.world_size)
    world_pg = dist.group.WORLD

    # Install PyTorch ProcessGroupNCCL VComm hook (`dist.suspend_batch` / `dist.resume_batch`)
    pg_hook = monkey_patch_torch_distributed()

    # Build heterogeneous orthogonal PyTorch ProcessGroups
    subgroups = [("world", world_pg, list(range(args.world_size)))]
    created_sub_pgs = []
    if args.world_size == 3:
        for name, ranks in [("pair_01", [0, 1]), ("pair_12", [1, 2]), ("pair_02", [0, 2])]:
            pg = dist.new_group(ranks=ranks, backend="nccl")
            created_sub_pgs.append(pg)
            if args.rank in ranks:
                subgroups.append((name, pg, ranks))
    elif args.world_size >= 2:
        pg = dist.new_group(ranks=list(range(args.world_size)), backend="nccl")
        created_sub_pgs.append(pg)
        subgroups.append(("dp_replica", pg, list(range(args.world_size))))

    # Warmup every PyTorch ProcessGroup so NCCL allocates full RDMA channels
    pg_tensors = {}
    for name, pg, members in subgroups:
        t = torch.full((1024 * 256,), float(args.rank + 1), dtype=torch.float32, device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.SUM, group=pg)
        pg_tensors[name] = t
    torch.cuda.synchronize()
    dist.barrier()

    # Initialize real ConnectX-7 VCommDeepEPBuffer (Indirect MKey + CUDA VMM)
    ep_bytes = args.ep_mb * 1024 * 1024
    ep_buf = VCommDeepEPBuffer(
        rank=args.rank,
        world_size=args.world_size,
        num_rdma_bytes=ep_bytes,
        master_ip=args.master_addr,
        port=args.ep_port,
        device_id=0,
        gid_index=args.gid_index,
    )
    init_rkey = ep_buf.rkey
    init_base = ep_buf.base_ptr

    # Zero-copy PyTorch CUDA Tensor views directly on invariant `symBase`!
    chunk_elems = 1024 * 256  # 1 MB FP32
    chunk_bytes = chunk_elems * 4
    ep_send = ep_buf.as_tensor((chunk_elems,), dtype=torch.float32, byte_offset=0)
    ep_recv = ep_buf.as_tensor((chunk_elems,), dtype=torch.float32, byte_offset=chunk_bytes)
    ep_out = ep_buf.as_tensor((chunk_elems,), dtype=torch.float32, byte_offset=chunk_bytes * 2)
    assert ep_send.data_ptr() == init_base, "Zero-copy view pointer mismatch!"

    # Capture a real PyTorch CUDA Graph operating on BOTH ProcessGroupNCCL and VCommDeepEPBuffer!
    world_buf = torch.full((chunk_elems,), float(args.rank + 1), dtype=torch.float32, device="cuda")
    graph_stream = torch.cuda.Stream()
    graph_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(graph_stream):
        # Warmup before capture
        ep_out.copy_(ep_recv * 2.0 + 1.0)
        dist.all_reduce(world_buf, op=dist.ReduceOp.SUM, group=world_pg)
    torch.cuda.current_stream().wait_stream(graph_stream)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=graph_stream):
        ep_out.copy_(ep_recv * 2.0 + 1.0)
        dist.all_reduce(world_buf, op=dist.ReduceOp.SUM, group=world_pg)
    torch.cuda.synchronize()
    dist.barrier()

    # Bind into veRL / slime VCommColocatedManager
    manager = VCommColocatedManager(
        nccl_hook=pg_hook,
        ep_buffers=[ep_buf],
        world_group=world_pg,
        use_world_barrier=True,
    )

    tracked = pg_hook.list_comms()
    if args.rank == 0:
        print(
            f"=== VComm PyTorch + DeepEP + veRL/slime E2E Verification "
            f"(world_size={args.world_size}, tracked_nccl_comms={len(tracked)}, ep_mb={args.ep_mb}) ===",
            flush=True,
        )
        for c in tracked:
            print(
                f"  Tracked ncclComm handle=0x{c.handle:x} nRanks={c.n_ranks} rank={c.rank} "
                f"total={c.mem_total/1e6:.1f}MB suspendable={c.mem_suspend/1e6:.1f}MB",
                flush=True,
            )

    offload_ms_list = []
    onload_ms_list = []
    reclaimed_mb_list = []
    max_err = 0.0

    next_peer = (args.rank + 1) % args.world_size
    prev_peer = (args.rank - 1 + args.world_size) % args.world_size

    for it in range(1, args.iters + 1):
        ep_buf.barrier()
        off_res = manager.offload_actor(empty_cache=True)

        # Simulate Rollout Phase allocating temporary KV-Cache in reclaimed HBM
        kv_cache = torch.empty((args.kv_mb * 1024 * 256,), dtype=torch.float32, device="cuda")
        kv_cache.fill_(float(it))
        torch.cuda.synchronize()
        del kv_cache
        torch.cuda.empty_cache()

        # Pure CPU barrier while NCCL comms are suspended (never call GPU NCCL barrier while suspended!)
        ep_buf.barrier()
        on_res = manager.onload_actor()

        assert on_res["all_rkeys_invariant"], "Invariant RKey check FAILED!"
        assert on_res["all_vas_invariant"], "Invariant VA check FAILED!"
        assert ep_buf.rkey == init_rkey, "RKey changed across pause/resume!"
        assert ep_buf.base_ptr == init_base, "VA changed across pause/resume!"

        # 1. Real ConnectX-7 one-sided RDMA WRITE into peer's resumed symmetric heap using UNCHANGED pre-pause RKey!
        send_val = float(it * 10 + args.rank + 1)
        ep_send.fill_(send_val)
        ep_recv.zero_()
        ep_out.zero_()
        torch.cuda.synchronize()
        ep_buf.barrier()
        ep_buf.rdma_write(next_peer, local_offset=0, remote_offset=chunk_bytes, nbytes=chunk_bytes)
        ep_buf.barrier()

        # 2. Replay pre-captured PyTorch CUDA Graph (ZERO re-capture!) covering BOTH DeepEP & NCCL!
        world_buf.fill_(float(it + args.rank + 1))
        torch.cuda.synchronize()
        g.replay()
        torch.cuda.synchronize()

        expected_ep = float(it * 10 + prev_peer + 1) * 2.0 + 1.0
        expected_nccl = sum(float(it + r + 1) for r in range(args.world_size))
        ep_err = float((ep_out - expected_ep).abs().max().item())
        nccl_err = float((world_buf - expected_nccl).abs().max().item())

        # 3. Also verify orthogonal subgroups survived suspend/resume
        sub_err = 0.0
        for name, pg, members in subgroups:
            if name == "world":
                continue
            t = pg_tensors[name]
            t.fill_(float(it * 5 + args.rank + 1))
            dist.all_reduce(t, op=dist.ReduceOp.SUM, group=pg)
            torch.cuda.synchronize()
            exp_sub = sum(float(it * 5 + r + 1) for r in members)
            sub_err = max(sub_err, float((t - exp_sub).abs().max().item()))

        iter_err = max(ep_err, nccl_err, sub_err)
        max_err = max(max_err, iter_err)
        assert iter_err < 1e-4, f"Verification error too large: ep={ep_err}, nccl={nccl_err}, sub={sub_err}"

        offload_ms_list.append(off_res["total_ms"])
        onload_ms_list.append(on_res["total_ms"])
        reclaimed_mb_list.append(off_res["hbm_reclaimed_mb"])

        if args.rank == 0:
            ep_p = off_res["ep_details"][0]
            ep_r = on_res["ep_details"][0]
            print(
                f"  [Iter {it}] offload={off_res['total_ms']:.2f}ms "
                f"(nccl={off_res['nccl_ms']:.2f}ms, ep_fence={ep_p['fence_us']:.2f}us, ep_unmap={ep_p['unmap_us']/1e3:.2f}ms) | "
                f"onload={on_res['total_ms']:.2f}ms "
                f"(nccl={on_res['nccl_ms']:.2f}ms, ep_umr={ep_r['umr_us']:.2f}us, rkey_sync=0B) | "
                f"reclaimed={off_res['hbm_reclaimed_mb']:.1f}MB | err={iter_err:.1e}",
                flush=True,
            )

    if args.rank == 0:
        med_off = sorted(offload_ms_list)[len(offload_ms_list) // 2]
        med_on = sorted(onload_ms_list)[len(onload_ms_list) // 2]
        med_rec = sorted(reclaimed_mb_list)[len(reclaimed_mb_list) // 2]
        print(
            f"RESULT,PyTorch_DeepEP_veRL_E2E,world_size={args.world_size},"
            f"tracked_nccl_comms={len(tracked)},ep_mb={args.ep_mb},"
            f"offload_ms={med_off:.2f},onload_ms={med_on:.2f},switch_ms={med_off+med_on:.2f},"
            f"reclaimed_mb={med_rec:.1f},rkey_invariant=TRUE,graph_recapture=0,"
            f"max_err={max_err:.6g},status=PASS",
            flush=True,
        )

    # Clean teardown: release CUDA Graph & synchronize before destroying ProcessGroups in canonical order
    del g
    del ep_send, ep_recv, ep_out
    torch.cuda.synchronize()
    ep_buf.barrier()
    for pg in reversed(created_sub_pgs):
        dist.destroy_process_group(pg)
    dist.destroy_process_group()
    ep_buf.close()


if __name__ == "__main__":
    main()
