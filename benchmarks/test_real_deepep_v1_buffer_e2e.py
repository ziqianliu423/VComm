#!/usr/bin/env python3
"""
End-to-End Hardware Verification: Real DeepEP V1 (`deep_ep.Buffer`: NVLink CUDA IPC + NVSHMEM IBGDA) + VComm.

Exercises on 2-node RoCE v2 RDMA (`--mode rdma`) and multi-rank intra-node IPC (`--mode nvl`):
  1. Real `deep_ep.Buffer` (`zhuzilin/DeepEP`) transparently virtualized by `libvcomm_pg_hook.so`:
     - NVLink `cudaMalloc` + `cudaIpcGetMemHandle`/`cudaIpcOpenMemHandle` -> CUDA VMM + `SCM_RIGHTS` UDS FD server
       + 160 B device pointer table trailer backup.
     - NVSHMEM symmetric GPU heap -> ConnectX-7 VA-based Indirect MKey (`vcommSymmMrReg(..., iova=va)`)
       + `pSync` prefix preservation + zero-copy `num_rdma_bytes` scratch reclamation.
  2. Pre-captured `torch.cuda.CUDAGraph` spanning BOTH `deep_ep.Buffer.runtime.get_local_buffer_tensor(...)`
     AND `ProcessGroupNCCL` `all_reduce`, replayed across 4 `VCommColocatedManager` sleep/wake cycles
     with ZERO graph re-capture (`max_err == 0.0`), invariant GPU VAs, and invariant RDMA RKeys.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import vcomm
from vcomm import VCommColocatedManager, enable_deepep_hook

enable_deepep_hook()

import torch
import torch.distributed as dist
import deep_ep


def gpu_used_mb() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real DeepEP V1 Buffer + VComm Hardware E2E")
    parser.add_argument("--mode", choices=["rdma", "nvl"], default="rdma")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--nvl-mb", type=int, default=512)
    parser.add_argument("--rdma-mb", type=int, default=512)
    parser.add_argument("--rollout-kv-mb", type=int, default=512)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda_dev = local_rank % torch.cuda.device_count()
    torch.cuda.set_device(cuda_dev)
    device = torch.device(f"cuda:{cuda_dev}")

    baseline_hbm_mb = gpu_used_mb()

    dp_group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    ep_group = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    warm = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=device)
    for g in (dist.group.WORLD, dp_group, ep_group):
        dist.all_reduce(warm, group=g)
    del warm
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    after_nccl_hbm_mb = gpu_used_mb()

    align_b = 2 * 1024 * 1024
    if args.mode == "rdma":
        num_nvl_bytes = 0
        num_rdma_bytes = ((args.rdma_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
        ep_buf = deep_ep.Buffer(
            ep_group,
            num_nvl_bytes=0,
            num_rdma_bytes=num_rdma_bytes,
            low_latency_mode=True,
            num_qps_per_rank=4,
            allow_nvlink_for_low_latency_mode=False,
            explicitly_destroy=True,
        )
        use_rdma_tensor = True
    else:
        num_nvl_bytes = ((args.nvl_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b
        num_rdma_bytes = 0
        ep_buf = deep_ep.Buffer(
            ep_group,
            num_nvl_bytes=num_nvl_bytes,
            num_rdma_bytes=0,
            low_latency_mode=False,
            explicitly_destroy=True,
        )
        use_rdma_tensor = False

    assert hasattr(ep_buf, "_vcomm_adapter"), "Real deep_ep.Buffer was NOT hooked by VComm!"
    ep_stats0 = ep_buf.vcomm_stats()
    assert ep_stats0["total_managed_bytes"] >= max(num_nvl_bytes, num_rdma_bytes), (
        f"Expected VComm to manage >= {max(num_nvl_bytes, num_rdma_bytes)} B, got {ep_stats0}"
    )

    # Zero-copy tensor view directly inside real `deep_ep.Buffer` NVSHMEM / NVLink heap!
    buf_u8 = ep_buf.runtime.get_local_buffer_tensor(torch.uint8, 0, use_rdma_tensor)
    orig_va = int(buf_u8.data_ptr())
    slice_elems = 1024 * 1024  # 4 MiB float32 window inside DeepEP heap
    ep_view_f32 = buf_u8[: slice_elems * 4].view(torch.float32)

    static_in = torch.randn((slice_elems,), dtype=torch.float32, device=device)
    static_out = torch.empty((slice_elems,), dtype=torch.float32, device=device)

    cap_stream = torch.cuda.Stream(device=device)
    cap_stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(cap_stream):
        for _ in range(3):
            ep_view_f32.copy_(static_in * 1.5)
            dist.all_reduce(ep_view_f32, op=dist.ReduceOp.AVG, group=dp_group)
            static_out.copy_(ep_view_f32)
    torch.cuda.current_stream(device).wait_stream(cap_stream)
    torch.cuda.synchronize()

    ep_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ep_graph, stream=cap_stream):
        ep_view_f32.copy_(static_in * 1.5)
        dist.all_reduce(ep_view_f32, op=dist.ReduceOp.AVG, group=dp_group)
        static_out.copy_(ep_view_f32)
    torch.cuda.synchronize()

    after_ep_hbm_mb = gpu_used_mb()
    vcomm_mgr = VCommColocatedManager(world_group=dist.group.WORLD, use_world_barrier=True)

    if rank == 0:
        print(
            f"\n=== [VComm Real DeepEP V1 Buffer ({args.mode}) E2E] world_size={world_size} ==="
            f"\n  HBM Baseline: {baseline_hbm_mb:.1f} MB | +NCCL PGs: {after_nccl_hbm_mb:.1f} MB"
            f" | +DeepEP V1 Buffer: {after_ep_hbm_mb:.1f} MB"
            f"\n  DeepEP V1 Stats: {json.dumps(ep_stats0)}\n",
            flush=True,
        )

    records: List[Dict[str, float]] = []
    for cyc in range(1, args.cycles + 1):
        off_res = vcomm_mgr.offload_actor(empty_cache=True)
        sleep_hbm_mb = gpu_used_mb()
        assert ep_buf.vcomm_stats()["is_paused"], "DeepEP V1 Buffer should be paused during sleep!"

        kv = torch.zeros(((args.rollout_kv_mb * 1024 * 1024) // 2,), dtype=torch.bfloat16, device=device)
        del kv
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        on_res = vcomm_mgr.onload_actor()
        assert on_res["all_rkeys_invariant"], "RDMA RKey changed across sleep/wake!"
        assert on_res["all_vas_invariant"], "DeepEP V1 VA changed across sleep/wake!"
        new_va = int(ep_buf.runtime.get_local_buffer_tensor(torch.uint8, 0, use_rdma_tensor).data_ptr())
        assert new_va == orig_va, f"DeepEP V1 Buffer VA changed: {hex(orig_va)} -> {hex(new_va)}!"

        new_in = torch.randn_like(static_in)
        static_in.copy_(new_in)
        static_out.zero_()
        torch.cuda.synchronize()

        ep_graph.replay()
        torch.cuda.synchronize()
        graph_res = static_out.clone()

        ref = (static_in * 1.5).clone()
        dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=dp_group)
        torch.cuda.synchronize()
        max_err = float((graph_res - ref).abs().max().item())
        assert max_err == 0.0, f"Cycle {cyc}: DeepEP V1 CUDAGraph mismatch={max_err}!"
        del new_in, graph_res, ref

        rec = {
            "cycle": cyc,
            "off_nccl_ms": off_res["nccl_ms"],
            "off_ep_ms": off_res["ep_ms"],
            "on_nccl_ms": on_res["nccl_ms"],
            "on_ep_ms": on_res["ep_ms"],
            "hbm_before_mb": off_res["hbm_used_before_mb"],
            "hbm_sleep_mb": sleep_hbm_mb,
            "reclaimed_mb": off_res["hbm_reclaimed_mb"],
            "max_err": max_err,
        }
        records.append(rec)
        if rank == 0:
            print(
                f"  [Cycle {cyc}/{args.cycles}] "
                f"Offload: NCCL {rec['off_nccl_ms']:.2f} ms + DeepEP-V1 {rec['off_ep_ms']:.2f} ms | "
                f"Sleep HBM: {rec['hbm_before_mb']:.0f} -> {rec['hbm_sleep_mb']:.0f} MB (-{rec['reclaimed_mb']:.0f} MB) | "
                f"Onload: NCCL {rec['on_nccl_ms']:.2f} ms + DeepEP-V1 {rec['on_ep_ms']:.2f} ms | "
                f"GraphErr={rec['max_err']:.2e}",
                flush=True,
            )

    ep_graph.reset()
    del ep_graph, ep_view_f32, buf_u8
    torch.cuda.synchronize()
    dist.barrier(device_ids=[cuda_dev])
    if rank == 0:
        print(
            f"\n=== [PASS] REAL DEEPEP V1 BUFFER ({args.mode}) + VCOMM E2E VERIFIED ==="
            f"\n  Avg DeepEP-V1 Offload+Onload : {sum(r['off_ep_ms'] + r['on_ep_ms'] for r in records) / len(records):.2f} ms"
            f"\n  Peak Reclaimed HBM per GPU   : {max(r['reclaimed_mb'] for r in records):.1f} MB"
            f"\n  CUDA Graph Max Error (all)   : {max(r['max_err'] for r in records):.2e}\n",
            flush=True,
        )

    if args.mode == "nvl" or os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") == "1":
        ep_buf.destroy()
        dist.destroy_process_group()
    else:
        # On unprivileged hosts without NVreg_RegistryDwords="PeerMappingOverride=1"
        # (cudaHostRegisterIoMemory error=800), nvshmem_finalize()'s GPU-doorbell barrier
        # spins on the unmapped doorbell; tear down PyTorch PG cleanly and exit immediately.
        dist.destroy_process_group()
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
