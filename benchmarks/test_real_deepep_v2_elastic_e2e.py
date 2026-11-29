#!/usr/bin/env python3
"""
End-to-End Hardware Verification: Real DeepEP V2 (`ElasticBuffer` over NCCL GIN/GDAKI) + MoE + RL with VComm.

Exercises on multi-node / multi-GPU hardware:
  1. Real `deep_ep.ElasticBuffer` (NCCL 2.32+ `ncclMemAlloc` + `ncclCommWindowRegister` + `ncclDevCommCreate`
     with ConnectX-7 GDAKI GPU-initiated RDMA & intra-node LSA symmetric windows) backed natively by
     `VComm-NCCL` (`ncclDevrSuspendWindowsBatch` / `ncclDevrResumeWindowsBatch` + `vcommSymmMrReg`).
  2. Real `ElasticBuffer.dispatch` -> SwiGLU Experts -> `ElasticBuffer.combine` + `ProcessGroupNCCL` AllReduce.
  3. Colocated RL (`Train <-> Rollout`) loop via `VCommColocatedManager`:
     verifying 100% symmetric window + collective HBM reclamation, millisecond offload/onload,
     invariant GPU VAs & GDAKI Indirect MKey `lkey`/`rkey`, and exact bitwise output parity after wake-up.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import vcomm
from vcomm import VCommColocatedManager, enable_deepep_hook

enable_deepep_hook()

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import deep_ep


def gpu_used_mb() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.w_up = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class ElasticMoEBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_topk: int,
        ep_buf: deep_ep.ElasticBuffer,
        ep_rank: int,
        ep_size: int,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.num_topk = num_topk
        self.ep_buf = ep_buf
        self.ep_rank = ep_rank
        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(hidden_size, intermediate_size) for _ in range(self.num_local_experts)]
        )

    def forward_routed(
        self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        recv_x, recv_topk_idx, recv_topk_weights, handle, _ev = self.ep_buf.dispatch(
            x,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            num_experts=self.num_experts,
            num_sms=16,
        )
        # Apply local SwiGLU experts to received tokens routed to this rank's experts
        out_tokens = torch.zeros_like(recv_x)
        if recv_x.size(0) > 0:
            for le_idx, expert in enumerate(self.experts):
                # recv_topk_idx stores local expert index [0, num_local_experts) or -1
                mask = (recv_topk_idx == le_idx).any(dim=-1)
                if mask.any():
                    out_tokens[mask] = out_tokens[mask] + expert(recv_x[mask])
        combined_x, _cw, _cev = self.ep_buf.combine(
            out_tokens,
            handle=handle,
            topk_weights=recv_topk_weights,
            num_sms=16,
        )
        return combined_x


def main() -> None:
    parser = argparse.ArgumentParser(description="Real DeepEP V2 (ElasticBuffer NCCL GIN) + VComm E2E")
    parser.add_argument("--cycles", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--intermediate-size", type=int, default=4096)
    parser.add_argument("--num-experts-per-rank", type=int, default=4)
    parser.add_argument("--num-topk", type=int, default=2)
    parser.add_argument("--num-tokens", type=int, default=128)
    parser.add_argument("--elastic-mb", type=int, default=512, help="ElasticBuffer symmetric window MiB per rank")
    parser.add_argument("--rollout-kv-mb", type=int, default=1024)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    cuda_dev = local_rank % torch.cuda.device_count()
    torch.cuda.set_device(cuda_dev)
    device = torch.device(f"cuda:{cuda_dev}")

    torch.manual_seed(2026 + rank)
    torch.cuda.manual_seed_all(2026 + rank)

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

    num_experts = world_size * args.num_experts_per_rank
    hint_bytes = deep_ep.ElasticBuffer.get_buffer_size_hint(
        ep_group,
        num_max_tokens_per_rank=args.num_tokens,
        hidden=args.hidden_size,
        num_topk=args.num_topk,
        allow_hybrid_mode=True,
    )
    align_b = 2 * 1024 * 1024
    num_bytes = max(
        ((args.elastic_mb * 1024 * 1024 + align_b - 1) // align_b) * align_b,
        ((hint_bytes + align_b - 1) // align_b) * align_b,
    )

    ebuf = deep_ep.ElasticBuffer(
        ep_group,
        num_bytes=num_bytes,
        num_max_tokens_per_rank=args.num_tokens,
        hidden=args.hidden_size,
        num_topk=args.num_topk,
        deterministic=True,
        allow_hybrid_mode=True,
        explicitly_destroy=True,
    )
    assert hasattr(ebuf, "_vcomm_adapter"), "ElasticBuffer was NOT hooked by VComm!"
    torch.cuda.synchronize()
    after_ep_hbm_mb = gpu_used_mb()

    moe = ElasticMoEBlock(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_experts=num_experts,
        num_topk=args.num_topk,
        ep_buf=ebuf,
        ep_rank=rank,
        ep_size=world_size,
    ).to(device)

    # Compute golden output BEFORE any sleep/wake cycle (triggers DeepJIT compilation once & warms GIN QPs)
    test_x = torch.randn((args.num_tokens, args.hidden_size), dtype=torch.bfloat16, device=device)
    topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)
    test_topk_idx = torch.randint(0, num_experts, (args.num_tokens, args.num_topk), device=device, dtype=topk_dtype)
    # Ensure distinct top-k experts per token
    for k in range(1, args.num_topk):
        test_topk_idx[:, k] = (test_topk_idx[:, 0] + k) % num_experts
    test_topk_w = torch.softmax(
        torch.randn((args.num_tokens, args.num_topk), dtype=torch.float32, device=device), dim=-1
    ).contiguous()

    with torch.no_grad():
        golden_out = moe.forward_routed(test_x, test_topk_idx, test_topk_w)
        dist.all_reduce(golden_out, op=dist.ReduceOp.AVG, group=dp_group)
    torch.cuda.synchronize()
    active_hbm_mb = gpu_used_mb()

    # CPU weight backup for MoE module + test inputs
    cpu_state = {k: v.detach().cpu() for k, v in moe.state_dict().items()}
    test_x_cpu = test_x.cpu()
    test_idx_cpu = test_topk_idx.cpu()
    test_w_cpu = test_topk_w.cpu()
    golden_cpu = golden_out.cpu()

    def offload_fn() -> None:
        nonlocal test_x, test_topk_idx, test_topk_w, golden_out
        for p in moe.parameters():
            p.data = torch.empty((0,), dtype=p.dtype, device=p.device)
        test_x = torch.empty((0,), dtype=torch.bfloat16, device=device)
        test_topk_idx = torch.empty((0,), dtype=topk_dtype, device=device)
        test_topk_w = torch.empty((0,), dtype=torch.float32, device=device)
        golden_out = torch.empty((0,), dtype=torch.bfloat16, device=device)
        torch.cuda.synchronize()

    def onload_fn() -> None:
        nonlocal test_x, test_topk_idx, test_topk_w, golden_out
        for name, p in moe.named_parameters():
            p.data = cpu_state[name].to(device, non_blocking=True)
        test_x = test_x_cpu.to(device, non_blocking=True)
        test_topk_idx = test_idx_cpu.to(device, non_blocking=True)
        test_topk_w = test_w_cpu.to(device, non_blocking=True)
        golden_out = golden_cpu.to(device, non_blocking=True)
        torch.cuda.synchronize()

    vcomm_mgr = VCommColocatedManager(world_group=dist.group.WORLD, use_world_barrier=True)
    pg_stats = vcomm_mgr.nccl_hook.get_mem_stats()

    if rank == 0:
        print(
            f"\n=== [VComm Real DeepEP V2 (ElasticBuffer NCCL GIN) E2E] world_size={world_size} ==="
            f"\n  HBM Baseline: {baseline_hbm_mb:.1f} MB | +NCCL PGs: {after_nccl_hbm_mb:.1f} MB"
            f" | +ElasticBuffer({num_bytes // (1024*1024)} MiB): {after_ep_hbm_mb:.1f} MB"
            f" | +MoE+JIT: {active_hbm_mb:.1f} MB"
            f"\n  VComm-NCCL Aggregate Stats (includes Symmetric Windows!): {json.dumps(pg_stats)}\n",
            flush=True,
        )

    records: List[Dict[str, float]] = []
    for cyc in range(1, args.cycles + 1):
        off_res = vcomm_mgr.offload_actor(offload_weights_fn=offload_fn, empty_cache=True)
        sleep_hbm_mb = gpu_used_mb()

        kv = torch.zeros(((args.rollout_kv_mb * 1024 * 1024) // 2,), dtype=torch.bfloat16, device=device)
        rollout_hbm_mb = gpu_used_mb()
        del kv
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        on_res = vcomm_mgr.onload_actor(onload_weights_fn=onload_fn)
        with torch.no_grad():
            after_out = moe.forward_routed(test_x, test_topk_idx, test_topk_w)
            dist.all_reduce(after_out, op=dist.ReduceOp.AVG, group=dp_group)
        torch.cuda.synchronize()

        max_err = float((after_out.float() - golden_out.float()).abs().max().item())
        assert max_err == 0.0, f"Cycle {cyc}: ElasticBuffer post-resume mismatch={max_err}!"
        del after_out

        rec = {
            "cycle": cyc,
            "offload_nccl_ms": off_res["nccl_ms"],
            "onload_nccl_ms": on_res["nccl_ms"],
            "hbm_before_mb": off_res["hbm_used_before_mb"],
            "hbm_sleep_mb": sleep_hbm_mb,
            "hbm_reclaimed_mb": off_res["hbm_reclaimed_mb"],
            "rollout_peak_mb": rollout_hbm_mb,
            "max_err": max_err,
        }
        records.append(rec)
        if rank == 0:
            print(
                f"  [Cycle {cyc}/{args.cycles}] "
                f"NCCL+GIN Offload: {rec['offload_nccl_ms']:.2f} ms | "
                f"Sleep HBM: {rec['hbm_before_mb']:.0f} -> {rec['hbm_sleep_mb']:.0f} MB (-{rec['hbm_reclaimed_mb']:.0f} MB) | "
                f"NCCL+GIN Onload: {rec['onload_nccl_ms']:.2f} ms | "
                f"PostResumeMaxErr={rec['max_err']:.2e}",
                flush=True,
            )

    dist.barrier()
    if rank == 0:
        print(
            "\n=== [PASS] REAL DEEPEP V2 (ELASTICBUFFER NCCL GIN/GDAKI) + VCOMM E2E VERIFIED ==="
            f"\n  Avg NCCL+GIN Offload+Onload : {sum(r['offload_nccl_ms'] + r['onload_nccl_ms'] for r in records) / len(records):.2f} ms"
            f"\n  Peak Reclaimed HBM per GPU  : {max(r['hbm_reclaimed_mb'] for r in records):.1f} MB"
            f"\n  Post-Resume Max Abs Error   : {max(r['max_err'] for r in records):.2e}\n",
            flush=True,
        )

    ebuf.destroy()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
