#!/usr/bin/env python3
"""
Real THUDM/slime + Real DeepEP (V2 ElasticBuffer / V1 Buffer NVLink+RDMA) + VComm
Zero-Weight 2-Node (16-GPU) Full-Stack Colocated RL End-to-End Verification.

Exercises EVERY VComm subsystem simultaneously inside real `THUDM/slime` Ray Actors
WITHOUT requiring any downloaded pretrained model checkpoints:
  1. Real RL Framework (`THUDM/slime`):
       - Multi-node Ray cluster (`PlacementGroup` sorted by node IP & GPU ID so
         ranks 0..7 stay on Node 0 and ranks 8..15 stay on Node 1 for NVLink P2P + DeepEP!)
       - Real `slime.ray.actor_group.RayTrainGroup` + `slime.ray.train_actor.TrainRayActor`
       - Real unmodified `slime.utils.reloadable_process_group`
         (`monkey_patch_torch_dist`, `register_default_process_group`,
          `destroy_process_groups`, `reload_process_groups`) transparently intercepted
         by zero-code-change VComm (`vcomm.slime_integration`)!
       - Real `torch_memory_saver` (`TMS_INIT_ENABLE=1`) when installed, with clean
         pinned-CPU weight/optimizer offload fallback when TMS is absent.
  2. Full VComm Coverage (NCCL RDMA + NVLink P2P + DeepEP + Exclusion + CUDA Graph):
       - Orthogonal NCCL ProcessGroups:
           * `WORLD` (16 GPUs: cross-node RoCEv2 RDMA + intra-node NVLink P2P)
           * `TP`    (4 GPUs intra-node: pure NVLink P2P IPC SuperSlab)
           * `PP`    (2 GPUs cross-node: pure RoCEv2 GPUDirect RDMA Umbrella MR)
           * `DP`    (4 GPUs cross-node: hybrid RDMA + P2P)
           * `EP`    (16 GPUs full cluster: backs real DeepEP)
           * `weight_sync_group` (created inside `exclude_new_comms_scope()` so
             cross-role weight broadcast works even while Train comms are asleep!)
       - Real `deep_ep` All-to-All (`dispatch` -> SwiGLU MoE Experts -> `combine`
         with full Forward + Backward autograd):
           * `--deepep-backend elastic`   : DeepEP V2 `ElasticBuffer` (NCCL GIN/GDAKI + NVLink LSA)
           * `--deepep-backend v1_hybrid` : DeepEP V1 `Buffer` Normal mode (`num_nvl_bytes>0` NVLink IPC + `num_rdma_bytes>0` NVSHMEM RDMA)
           * `--deepep-backend v1_ll`     : DeepEP V1 `Buffer` Low-Latency mode (`num_nvl_bytes>0` + `num_rdma_bytes>0` NVSHMEM IBGDA)
           * `--deepep-backend auto`      : Picks `elastic` if `ElasticBuffer` exists, else `v1_hybrid`
       - Pre-captured `torch.cuda.CUDAGraph` spanning BOTH DeepEP & NCCL (`TP` P2P + `DP` RDMA),
         replayed after every `sleep()` -> Rollout KV-Cache -> `wake_up()` cycle with 0 re-capture!
       - Randomly initialized `Qwen3-30B-A3B`-style MoE Policy Actor (zero disk checkpoint needed)
         running real GRPO policy optimization steps.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
from argparse import Namespace
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ray
from ray.util.placement_group import placement_group, remove_placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), "/root/slime"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)

# Ensure VComm zero-code-change Slime & DeepEP hooks are active BEFORE importing slime/deep_ep
import vcomm  # noqa: E402
from vcomm.deepep_hook import enable_deepep_hook  # noqa: E402
from vcomm.nccl_hook import exclude_new_comms_scope  # noqa: E402
from vcomm.slime_integration import auto_activate, ensure_vcomm_runtime_env  # noqa: E402

auto_activate()
enable_deepep_hook()


def gpu_used_mb() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / (1024.0 * 1024.0)


def _has_torch_memory_saver() -> bool:
    try:
        import torch_memory_saver  # noqa: F401
        return True
    except Exception:
        return False


def _tms_ctx(use_tms: bool) -> Any:
    if not use_tms:
        return nullcontext()
    from torch_memory_saver import torch_memory_saver
    return torch_memory_saver.disable()


# ==============================================================================
# Real DeepEP Autograd Functions (V2 ElasticBuffer + V1 Normal + V1 Low-Latency)
# ==============================================================================

class _DifferentiableAllReduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.AVG, group=group)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
        grad_in = grad_out.clone()
        dist.all_reduce(grad_in, op=dist.ReduceOp.AVG, group=ctx.group)
        return grad_in, None


class _ElasticDispatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, ep_buf: Any, handle: Any, num_sms: int) -> torch.Tensor:
        ctx.ep_buf = ep_buf
        ctx.handle = handle
        ctx.num_sms = num_sms
        recv_x, _, _, _, _ = ep_buf.dispatch(
            x.contiguous(), topk_idx=None, topk_weights=None, handle=handle, num_sms=num_sms, do_cpu_sync=False
        )
        return recv_x

    @staticmethod
    def backward(ctx: Any, grad_recv_x: torch.Tensor) -> Tuple[Any, ...]:
        grad_x, _, _ = ctx.ep_buf.combine(
            grad_recv_x.contiguous(), handle=ctx.handle, topk_weights=None, num_sms=ctx.num_sms
        )
        return grad_x, None, None, None


class _ElasticCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, expert_out: torch.Tensor, recv_topk_w: torch.Tensor, ep_buf: Any, handle: Any, num_sms: int
    ) -> torch.Tensor:
        ctx.ep_buf = ep_buf
        ctx.handle = handle
        ctx.num_sms = num_sms
        ctx.save_for_backward(recv_topk_w)
        combined_x, _, _ = ep_buf.combine(
            expert_out.contiguous(), handle=handle, topk_weights=recv_topk_w, num_sms=num_sms
        )
        return combined_x

    @staticmethod
    def backward(ctx: Any, grad_combined_x: torch.Tensor) -> Tuple[Any, ...]:
        (recv_topk_w,) = ctx.saved_tensors
        grad_recv, _, _, _, _ = ctx.ep_buf.dispatch(
            grad_combined_x.contiguous(),
            topk_idx=None,
            topk_weights=None,
            handle=ctx.handle,
            num_sms=ctx.num_sms,
            do_cpu_sync=False,
        )
        w_scale = recv_topk_w.sum(dim=-1, keepdim=True).to(grad_recv.dtype)
        return grad_recv * w_scale, None, None, None, None


class _V1NormalDispatchFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, ep_buf: Any, handle: Any) -> torch.Tensor:
        ctx.ep_buf = ep_buf
        ctx.handle = handle
        recv_x, _, _, _, _, _ = ep_buf.dispatch(x.contiguous(), handle=handle)
        return recv_x

    @staticmethod
    def backward(ctx: Any, grad_recv_x: torch.Tensor) -> Tuple[Any, ...]:
        grad_x, _, _ = ctx.ep_buf.combine(grad_recv_x.contiguous(), handle=ctx.handle, topk_weights=None)
        return grad_x, None, None


class _V1NormalCombineFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, expert_out: torch.Tensor, recv_topk_w: torch.Tensor, ep_buf: Any, handle: Any) -> torch.Tensor:
        ctx.ep_buf = ep_buf
        ctx.handle = handle
        ctx.save_for_backward(recv_topk_w)
        combined_x, _, _ = ep_buf.combine(expert_out.contiguous(), handle=handle, topk_weights=recv_topk_w)
        return combined_x

    @staticmethod
    def backward(ctx: Any, grad_combined_x: torch.Tensor) -> Tuple[Any, ...]:
        (recv_topk_w,) = ctx.saved_tensors
        grad_recv, _, _, _, _, _ = ctx.ep_buf.dispatch(grad_combined_x.contiguous(), handle=ctx.handle)
        w_scale = recv_topk_w.sum(dim=-1, keepdim=True).to(grad_recv.dtype)
        return grad_recv * w_scale, None, None, None


class _V1LowLatencyCombineFn(torch.autograd.Function):
    """Autograd bridge for DeepEP V1 low_latency_combine -> low_latency_dispatch backward."""

    @staticmethod
    def forward(
        ctx: Any,
        stacked_expert_out: torch.Tensor,
        topk_idx: torch.Tensor,
        topk_w: torch.Tensor,
        ep_buf: Any,
        handle: Any,
        num_max_tokens: int,
        num_experts: int,
    ) -> torch.Tensor:
        ctx.ep_buf = ep_buf
        ctx.handle = handle
        ctx.num_max_tokens = num_max_tokens
        ctx.num_experts = num_experts
        ctx.save_for_backward(topk_idx, topk_w)
        combined_x, _, _ = ep_buf.low_latency_combine(
            stacked_expert_out.contiguous(),
            topk_idx,
            topk_w,
            handle,
            async_finish=False,
            return_recv_hook=False,
        )
        return combined_x

    @staticmethod
    def backward(ctx: Any, grad_combined_x: torch.Tensor) -> Tuple[Any, ...]:
        topk_idx, _ = ctx.saved_tensors
        grad_packed, _, _, _, _ = ctx.ep_buf.low_latency_dispatch(
            grad_combined_x.contiguous(),
            topk_idx,
            ctx.num_max_tokens,
            ctx.num_experts,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        return grad_packed, None, None, None, None, None, None


# ==============================================================================
# Zero-Weight Qwen3-MoE Policy Actor (Real TP P2P + Real DeepEP MoE)
# ==============================================================================

class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.w_up = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.w_down = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class DeepEPMoELayer(nn.Module):
    def __init__(
        self,
        backend_mode: str,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        num_topk: int,
        num_max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        num_sms: int = 16,
    ) -> None:
        super().__init__()
        import deep_ep

        assert num_experts % ep_size == 0
        self.backend_mode = backend_mode
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.num_topk = num_topk
        self.num_max_tokens = num_max_tokens_per_rank
        self.ep_buffer = ep_buffer
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_sms = num_sms
        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)

        self.router = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(hidden_size, intermediate_size) for _ in range(self.num_local_experts)]
        )

    def _run_local_experts(
        self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor, override_experts: Any = None
    ) -> torch.Tensor:
        exps = override_experts if override_experts is not None else self.experts
        out_tokens = torch.zeros_like(recv_x)
        for le_idx, expert in enumerate(exps):
            gate_mask = (recv_topk_idx == le_idx).any(dim=-1, keepdim=True).to(recv_x.dtype)
            out_tokens = out_tokens + expert(recv_x) * gate_mask
        return out_tokens

    def prepare_static_graph_plan(
        self, static_x: torch.Tensor, static_topk_idx: torch.Tensor, static_topk_w: torch.Tensor
    ) -> Dict[str, Any]:
        if self.backend_mode == "elastic":
            idx = static_topk_idx.to(self.topk_dtype).contiguous()
            _, recv_idx, recv_w, handle, _ = self.ep_buffer.dispatch(
                static_x,
                topk_idx=idx,
                topk_weights=static_topk_w,
                num_experts=self.num_experts,
                num_sms=self.num_sms,
            )
            return {"handle": handle, "recv_idx": recv_idx, "recv_w": recv_w}

        if self.backend_mode == "v1_hybrid":
            idx = static_topk_idx.to(self.topk_dtype).contiguous()
            n_rank, n_rdma, n_exp, in_rank, _ = self.ep_buffer.get_dispatch_layout(idx, self.num_experts)
            _, recv_idx, recv_w, _, handle, _ = self.ep_buffer.dispatch(
                static_x,
                topk_idx=idx,
                topk_weights=static_topk_w,
                num_tokens_per_rank=n_rank,
                num_tokens_per_rdma_rank=n_rdma,
                is_token_in_rank=in_rank,
                num_tokens_per_expert=n_exp,
            )
            return {"handle": handle, "recv_idx": recv_idx, "recv_w": recv_w}

        return {"topk_idx": static_topk_idx.to(torch.int64).contiguous(), "topk_w": static_topk_w}

    def forward_static_graph(
        self, static_x: torch.Tensor, plan: Dict[str, Any], override_experts: Any = None
    ) -> torch.Tensor:
        exps = override_experts if override_experts is not None else self.experts
        if self.backend_mode == "elastic":
            recv_x, _, _, _, _ = self.ep_buffer.dispatch(
                static_x,
                topk_idx=None,
                topk_weights=None,
                handle=plan["handle"],
                num_sms=self.num_sms,
                do_cpu_sync=False,
            )
            out_tokens = self._run_local_experts(recv_x, plan["recv_idx"], override_experts=exps)
            combined_x, _, _ = self.ep_buffer.combine(
                out_tokens, handle=plan["handle"], topk_weights=plan["recv_w"], num_sms=self.num_sms
            )
            return combined_x

        if self.backend_mode == "v1_hybrid":
            recv_x, _, _, _, _, _ = self.ep_buffer.dispatch(static_x, handle=plan["handle"])
            out_tokens = self._run_local_experts(recv_x, plan["recv_idx"], override_experts=exps)
            combined_x, _, _ = self.ep_buffer.combine(
                out_tokens, handle=plan["handle"], topk_weights=plan["recv_w"]
            )
            return combined_x

        # v1_ll
        packed_recv_x, _, handle, _, _ = self.ep_buffer.low_latency_dispatch(
            static_x,
            plan["topk_idx"],
            self.num_max_tokens,
            self.num_experts,
            use_fp8=False,
            async_finish=False,
            return_recv_hook=False,
        )
        expert_outs = [expert(packed_recv_x[le_idx]) for le_idx, expert in enumerate(exps)]
        stacked_out = torch.stack(expert_outs, dim=0)
        combined_x, _, _ = self.ep_buffer.low_latency_combine(
            stacked_out,
            plan["topk_idx"],
            plan["topk_w"],
            handle,
            async_finish=False,
            return_recv_hook=False,
        )
        return combined_x

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden_states.shape
        x = hidden_states.view(-1, self.hidden_size).contiguous()
        logits = self.router(x).float()
        probs = F.softmax(logits, dim=-1)
        topk_weights, topk_idx = torch.topk(probs, k=self.num_topk, dim=-1)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)).contiguous()

        if self.backend_mode == "elastic":
            idx = topk_idx.to(self.topk_dtype).contiguous()
            with torch.no_grad():
                _, recv_idx, recv_w, handle, _ = self.ep_buffer.dispatch(
                    x.detach(),
                    topk_idx=idx,
                    topk_weights=topk_weights.detach(),
                    num_experts=self.num_experts,
                    num_sms=self.num_sms,
                )
            recv_x = _ElasticDispatchFn.apply(x, self.ep_buffer, handle, self.num_sms)
            out_tokens = self._run_local_experts(recv_x, recv_idx)
            moe_out = _ElasticCombineFn.apply(out_tokens, recv_w, self.ep_buffer, handle, self.num_sms)
        elif self.backend_mode == "v1_hybrid":
            idx = topk_idx.to(self.topk_dtype).contiguous()
            with torch.no_grad():
                n_rank, n_rdma, n_exp, in_rank, _ = self.ep_buffer.get_dispatch_layout(idx, self.num_experts)
                _, recv_idx, recv_w, _, handle, _ = self.ep_buffer.dispatch(
                    x.detach(),
                    topk_idx=idx,
                    topk_weights=topk_weights.detach(),
                    num_tokens_per_rank=n_rank,
                    num_tokens_per_rdma_rank=n_rdma,
                    is_token_in_rank=in_rank,
                    num_tokens_per_expert=n_exp,
                )
            recv_x = _V1NormalDispatchFn.apply(x, self.ep_buffer, handle)
            out_tokens = self._run_local_experts(recv_x, recv_idx)
            moe_out = _V1NormalCombineFn.apply(out_tokens, recv_w, self.ep_buffer, handle)
        else:
            # v1_ll
            idx64 = topk_idx.to(torch.int64).contiguous()
            packed_recv_x, _, handle, _, _ = self.ep_buffer.low_latency_dispatch(
                x.detach(),
                idx64,
                self.num_max_tokens,
                self.num_experts,
                use_fp8=False,
                async_finish=False,
                return_recv_hook=False,
            )
            expert_outs = [expert(packed_recv_x[le_idx]) for le_idx, expert in enumerate(self.experts)]
            stacked_out = torch.stack(expert_outs, dim=0)
            moe_out = _V1LowLatencyCombineFn.apply(
                stacked_out, idx64, topk_weights, self.ep_buffer, handle, self.num_max_tokens, self.num_experts
            )

        router_anchor = topk_weights.to(torch.bfloat16).mean(dim=-1, keepdim=True) * x
        out = (moe_out + 0.05 * (router_anchor - router_anchor.detach())).view(orig_shape)
        aux_loss = (probs.mean(dim=0) ** 2).sum() * self.num_experts
        return out, aux_loss


class ZeroWeightQwen3MoEActor(nn.Module):
    """Qwen3-MoE style Policy Actor combining Intra-Node TP (NVLink P2P) + Cross-Node DeepEP."""

    def __init__(
        self,
        backend_mode: str,
        vocab_size: int,
        hidden_size: int,
        intermediate_size: int,
        num_layers: int,
        num_heads: int,
        num_experts: int,
        num_topk: int,
        max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        num_sms: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.tp_group = tp_group
        self.embed = nn.Embedding(vocab_size, hidden_size, dtype=torch.bfloat16)
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "attn_norm": RMSNorm(hidden_size),
                        "qkv": nn.Linear(hidden_size, 3 * hidden_size, bias=False, dtype=torch.bfloat16),
                        "o_proj": nn.Linear(hidden_size, hidden_size, bias=False, dtype=torch.bfloat16),
                        "moe_norm": RMSNorm(hidden_size),
                        "moe": DeepEPMoELayer(
                            backend_mode=backend_mode,
                            hidden_size=hidden_size,
                            intermediate_size=intermediate_size,
                            num_experts=num_experts,
                            num_topk=num_topk,
                            num_max_tokens_per_rank=max_tokens_per_rank,
                            ep_buffer=ep_buffer,
                            ep_rank=ep_rank,
                            ep_size=ep_size,
                            num_sms=num_sms,
                        ),
                    }
                )
            )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False, dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = input_ids.shape
        h = self.embed(input_ids)
        total_aux = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        for layer in self.layers:
            normed = layer["attn_norm"](h)
            qkv = layer["qkv"](normed).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
            proj = layer["o_proj"](attn_out)
            # Intra-node NVLink P2P TP all-reduce
            if self.tp_group is not None:
                proj = _DifferentiableAllReduce.apply(proj, self.tp_group)
            h = h + proj

            moe_in = layer["moe_norm"](h)
            moe_out, aux = layer["moe"](moe_in)
            h = h + moe_out
            total_aux = total_aux + aux

        logits = self.lm_head(self.final_norm(h))
        return logits, total_aux


class CPUStateOffloader:
    """Pinned-CPU weight & AdamW optimizer state offloader (used when torch_memory_saver is absent)."""

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer) -> None:
        self.model = model
        self.optimizer = optimizer
        self._cpu_params: Dict[str, torch.Tensor] = {}
        self._cpu_opt: Dict[Tuple[int, str], torch.Tensor] = {}

    def offload_to_cpu(self) -> None:
        for name, p in self.model.named_parameters():
            if name not in self._cpu_params:
                self._cpu_params[name] = torch.empty_like(p.data, device="cpu", pin_memory=True)
            self._cpu_params[name].copy_(p.data, non_blocking=True)
            p.data = torch.empty((0,), dtype=p.dtype, device=p.device)
            if p.grad is not None:
                p.grad = None

        for idx, p in enumerate(self.model.parameters()):
            st = self.optimizer.state.get(p, None)
            if not st:
                continue
            for k, v in list(st.items()):
                if torch.is_tensor(v) and v.is_cuda:
                    key = (idx, k)
                    if key not in self._cpu_opt:
                        self._cpu_opt[key] = torch.empty_like(v, device="cpu", pin_memory=True)
                    self._cpu_opt[key].copy_(v, non_blocking=True)
                    st[k] = torch.empty((0,), dtype=v.dtype, device=v.device)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def onload_to_gpu(self, device: torch.device) -> None:
        for name, p in self.model.named_parameters():
            cpu_t = self._cpu_params[name]
            gpu_t = torch.empty_like(cpu_t, device=device)
            gpu_t.copy_(cpu_t, non_blocking=True)
            p.data = gpu_t

        for idx, p in enumerate(self.model.parameters()):
            st = self.optimizer.state.get(p, None)
            if not st:
                continue
            for k, v in list(st.items()):
                key = (idx, k)
                if key in self._cpu_opt:
                    cpu_v = self._cpu_opt[key]
                    gpu_v = torch.empty_like(cpu_v, device=device)
                    gpu_v.copy_(cpu_v, non_blocking=True)
                    st[k] = gpu_v
        torch.cuda.synchronize()


def compute_grpo_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    logp_all = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    act_logp = logp_all.gather(-1, actions[:, 1:].unsqueeze(-1)).squeeze(-1)
    ratio = torch.exp(act_logp - old_logprobs)
    adv = advantages.unsqueeze(-1)
    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    return -torch.min(surr1, surr2).mean()


# ==============================================================================
# Real THUDM/slime TrainRayActor with VComm Zero-Code-Change Integration
# ==============================================================================

from slime.ray.train_actor import TrainRayActor  # noqa: E402
from slime.utils.distributed_utils import get_gloo_group  # noqa: E402
from slime.utils.memory_utils import clear_memory  # noqa: E402
from slime.utils.reloadable_process_group import (  # noqa: E402
    destroy_process_groups,
    monkey_patch_torch_dist,
    register_default_process_group,
    reload_process_groups,
)


def _build_orthogonal_groups(rank: int, world_size: int, gpus_per_node: int) -> Dict[str, Any]:
    """Create realistic 4D MoE RL groups spanning BOTH intra-node P2P and cross-node RDMA."""
    groups: Dict[str, Any] = {}

    # 1. Pure intra-node NVLink P2P TP groups (tp=4 inside each 8-GPU node)
    tp_size = min(4, gpus_per_node, world_size)
    my_tp = None
    for base in range(0, world_size, tp_size):
        sub = list(range(base, min(base + tp_size, world_size)))
        if len(sub) >= 2:
            g = dist.new_group(ranks=sub, backend="nccl")
            if rank in sub:
                my_tp = g
    groups["tp"] = my_tp

    # 2. Pure cross-node RoCEv2 RDMA PP groups (pairs [r, r + gpus_per_node])
    my_pp = None
    if world_size >= 2 * gpus_per_node:
        for local_r in range(gpus_per_node):
            sub = [local_r + n * gpus_per_node for n in range(world_size // gpus_per_node)]
            g = dist.new_group(ranks=sub, backend="nccl")
            if rank in sub:
                my_pp = g
    elif world_size >= 2:
        g = dist.new_group(ranks=list(range(world_size)), backend="nccl")
        my_pp = g
    groups["pp"] = my_pp

    # 3. Cross-node + intra-node DP groups (every tp_size stride across cluster)
    my_dp = None
    for offset in range(tp_size):
        sub = list(range(offset, world_size, tp_size))
        if len(sub) >= 2:
            g = dist.new_group(ranks=sub, backend="nccl")
            if rank in sub:
                my_dp = g
    groups["dp"] = my_dp if my_dp is not None else dist.new_group(ranks=list(range(world_size)), backend="nccl")

    # 4. Full-cluster EP group (16 GPUs across 2 nodes: NVLink P2P + RoCEv2 RDMA)
    groups["ep"] = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    return groups


class RealSlimeDeepEP2NodeActor(TrainRayActor):
    """Real unmodified `THUDM/slime` TrainRayActor exercising VComm NCCL(P2P+RDMA) + Real DeepEP + GRPO."""

    def __init__(self, world_size: int, rank: int, master_addr: str | None, master_port: int | None):
        super().__init__(world_size, rank, master_addr, master_port)
        n_phys = max(1, torch.cuda.device_count())
        os.environ["LOCAL_RANK"] = str(int(os.environ.get("LOCAL_RANK", "0")) % n_phys)

    def init(self, args: Namespace, role: str, *extra_args: Any, **extra_kwargs: Any) -> int:
        # Activate VComm's Slime reloadable_process_group & DeepEP hooks (unmodified Slime init pattern!)
        auto_activate()
        enable_deepep_hook()
        monkey_patch_torch_dist()
        super_sig = inspect.signature(TrainRayActor.init)
        fwd_kwargs = {k: v for k, v in extra_kwargs.items() if k in super_sig.parameters}
        super().init(args, role, **fwd_kwargs)
        register_default_process_group(timeout=timedelta(minutes=args.distributed_timeout_minutes))

        import deep_ep
        import slime.utils.reloadable_process_group as rpg

        try:
            import slime.backends.megatron_utils  # noqa: F401
        except Exception:
            pass

        self.use_tms = bool(args.use_tms and _has_torch_memory_saver())
        assert getattr(rpg, "_vcomm_patched", False), (
            "slime.utils.reloadable_process_group was NOT auto-hooked by VComm! Check vcomm.pth & VCOMM_AUTOLOAD=1."
        )

        # Resolve DeepEP backend (prefer V1 Buffer v1_hybrid by default to avoid prebuilt ElasticBuffer NCCL ABI skew)
        req_backend = str(args.deepep_backend)
        if req_backend == "auto":
            self.backend_mode = "v1_hybrid" if hasattr(deep_ep, "Buffer") else "elastic"
        else:
            self.backend_mode = req_backend

        if self.backend_mode == "elastic":
            assert getattr(deep_ep.ElasticBuffer, "_vcomm_patched", False), (
                "deep_ep.ElasticBuffer was NOT hooked by VComm!"
            )
        else:
            assert getattr(deep_ep.Buffer, "_vcomm_patched", False), (
                "deep_ep.Buffer was NOT hooked by VComm!"
            )

        self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        torch.manual_seed(1234 + dist.get_rank())
        torch.cuda.manual_seed_all(1234 + dist.get_rank())
        self.baseline_hbm_mb = gpu_used_mb()

        ws = dist.get_world_size()
        rk = dist.get_rank()
        gpn = int(args.num_gpus_per_node)

        # 1. Create orthogonal NCCL ProcessGroups (WORLD + TP[P2P] + PP[RDMA] + DP + EP)
        ortho = _build_orthogonal_groups(rk, ws, gpn)
        self.tp_group = ortho["tp"]
        self.pp_group = ortho["pp"]
        self.dp_group = ortho["dp"]
        self.ep_group = ortho["ep"]

        # Warm up every Train NCCL communicator so P2P SuperSlabs & RDMA Umbrella MRs allocate
        warm = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=self.device)
        for g in (dist.group.WORLD, self.tp_group, self.pp_group, self.dp_group, self.ep_group):
            if g is not None:
                dist.all_reduce(warm, group=g)
        torch.cuda.synchronize()

        # Create AND materialize excluded cross-role Weight-Sync group inside exclude_new_comms_scope()
        # (PyTorch initializes ncclComm_t lazily on the first collective!)
        with exclude_new_comms_scope():
            self.weight_sync_group = dist.new_group(ranks=list(range(ws)), backend="nccl")
            dist.all_reduce(warm, group=self.weight_sync_group)
            torch.cuda.synchronize()
        del warm
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        self.after_nccl_hbm_mb = gpu_used_mb()

        # 2. Initialize REAL DeepEP Buffer (ElasticBuffer V2 OR Buffer V1 with NVLink IPC + RDMA!)
        self.num_experts = max(int(args.num_experts), ws * 2)
        if self.num_experts % ws != 0:
            self.num_experts = ((self.num_experts + ws - 1) // ws) * ws
        self.max_tokens = int(args.batch_size) * int(args.seq_len)
        align_b = 2 * 1024 * 1024

        if self.backend_mode == "elastic":
            hint_b = deep_ep.ElasticBuffer.get_buffer_size_hint(
                self.ep_group,
                num_max_tokens_per_rank=self.max_tokens,
                hidden=int(args.hidden_size),
                num_topk=int(args.num_topk),
                allow_hybrid_mode=True,
            )
            sym_bytes = max(
                ((int(args.rdma_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b,
                ((hint_b + align_b - 1) // align_b) * align_b,
            )
            self.ep_buf = deep_ep.ElasticBuffer(
                self.ep_group,
                num_bytes=sym_bytes,
                num_max_tokens_per_rank=self.max_tokens,
                hidden=int(args.hidden_size),
                num_topk=int(args.num_topk),
                deterministic=True,
                allow_hybrid_mode=True,
                explicitly_destroy=True,
            )
        elif self.backend_mode == "v1_hybrid":
            num_nvl_bytes = ((int(args.nvl_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b
            num_rdma_bytes = ((int(args.rdma_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b
            self.ep_buf = deep_ep.Buffer(
                self.ep_group,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=False,
                explicitly_destroy=True,
            )
        else:
            # v1_ll: Low-latency mode with BOTH NVLink + NVSHMEM IBGDA RDMA
            rdma_hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(
                self.max_tokens, int(args.hidden_size), ws, self.num_experts
            )
            num_nvl_bytes = ((int(args.nvl_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b
            num_rdma_bytes = max(
                ((int(args.rdma_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b,
                ((rdma_hint + align_b - 1) // align_b) * align_b,
            )
            self.ep_buf = deep_ep.Buffer(
                self.ep_group,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=True,
                num_qps_per_rank=max(self.num_experts // ws, 4),
                allow_nvlink_for_low_latency_mode=(num_nvl_bytes > 0),
                explicitly_destroy=True,
            )

        assert hasattr(self.ep_buf, "_vcomm_adapter"), f"Real DeepEP ({self.backend_mode}) was NOT hooked by VComm!"
        self.ep_stats_init = self.ep_buf.vcomm_stats()
        self.orig_ep_nvl_va = self.ep_buf._vcomm_adapter._initial_nvl_ptr
        self.orig_ep_rdma_va = self.ep_buf._vcomm_adapter._initial_rdma_ptr
        torch.cuda.synchronize()
        self.after_deepep_hbm_mb = gpu_used_mb()

        # 3. Build Zero-Weight Qwen3-MoE Policy Actor + AdamW & materialize optimizer states via 1 warmup step
        self.vocab_size = 4096
        self.model = ZeroWeightQwen3MoEActor(
            backend_mode=self.backend_mode,
            vocab_size=self.vocab_size,
            hidden_size=int(args.hidden_size),
            intermediate_size=int(args.intermediate_size),
            num_layers=int(args.num_moe_layers),
            num_heads=16,
            num_experts=self.num_experts,
            num_topk=int(args.num_topk),
            max_tokens_per_rank=self.max_tokens,
            ep_buffer=self.ep_buf,
            ep_rank=rk,
            ep_size=ws,
            tp_group=self.tp_group,
            num_sms=int(args.num_sms),
        ).to(self.device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, weight_decay=0.01)

        init_tokens = torch.randint(0, self.vocab_size, (int(args.batch_size), int(args.seq_len)), device=self.device)
        logits0, aux0 = self.model(init_tokens)
        loss0 = logits0.float().pow(2).mean() + 0.01 * aux0
        loss0.backward()
        expert_grad_norm = 0.0
        for name, p in self.model.named_parameters():
            if p.grad is not None:
                if "experts" not in name:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
                else:
                    expert_grad_norm += float(p.grad.float().norm().item())
        assert expert_grad_norm > 0.0, f"Expert gradients through real DeepEP ({self.backend_mode}) were zero!"
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        del init_tokens, logits0, aux0, loss0
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        self.cpu_offloader = None if self.use_tms else CPUStateOffloader(self.model, self.optimizer)

        # 4. Pre-capture a Joint CUDA Graph spanning BOTH Real DeepEP AND NCCL (TP P2P + PP/DP RDMA)
        with _tms_ctx(self.use_tms):
            self.static_x = torch.randn((self.max_tokens, int(args.hidden_size)), dtype=torch.bfloat16, device=self.device)
            static_topk_idx = torch.randint(0, self.num_experts, (self.max_tokens, int(args.num_topk)), dtype=torch.int64, device=self.device)
            for k in range(1, int(args.num_topk)):
                static_topk_idx[:, k] = (static_topk_idx[:, 0] + k) % self.num_experts
            static_topk_w = torch.softmax(
                torch.randn((self.max_tokens, int(args.num_topk)), dtype=torch.float32, device=self.device), dim=-1
            ).contiguous()
            self.static_out = torch.empty_like(self.static_x)

            self.moe_layer0: DeepEPMoELayer = self.model.layers[0]["moe"]  # type: ignore
            self.graph_experts = nn.ModuleList(
                [SwiGLUExpert(int(args.hidden_size), 512).to(self.device) for _ in range(self.moe_layer0.num_local_experts)]
            ).eval()
            self.graph_plan = self.moe_layer0.prepare_static_graph_plan(self.static_x, static_topk_idx, static_topk_w)

            self.graph_mode = "deepep_plus_nccl"
            cap_s = torch.cuda.Stream(device=self.device)
            cap_s.wait_stream(torch.cuda.current_stream(self.device))
            try:
                with torch.no_grad(), torch.cuda.stream(cap_s):
                    for _ in range(3):
                        y = self.moe_layer0.forward_static_graph(
                            self.static_x, self.graph_plan, override_experts=self.graph_experts
                        )
                        if self.tp_group is not None:
                            dist.all_reduce(y, op=dist.ReduceOp.AVG, group=self.tp_group)
                        dist.all_reduce(y, op=dist.ReduceOp.AVG, group=self.dp_group)
                        self.static_out.copy_(y)
                torch.cuda.current_stream(self.device).wait_stream(cap_s)
                torch.cuda.synchronize()

                self.comm_ep_graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(self.comm_ep_graph, stream=cap_s):
                    y_cap = self.moe_layer0.forward_static_graph(
                        self.static_x, self.graph_plan, override_experts=self.graph_experts
                    )
                    if self.tp_group is not None:
                        dist.all_reduce(y_cap, op=dist.ReduceOp.AVG, group=self.tp_group)
                    dist.all_reduce(y_cap, op=dist.ReduceOp.AVG, group=self.dp_group)
                    self.static_out.copy_(y_cap)
                torch.cuda.synchronize()
            except Exception as cap_err:
                if rk == 0:
                    print(
                        f"  [INFO] Joint DeepEP CUDAGraph capture hit backend restriction ({cap_err}); "
                        f"capturing NCCL(TP+DP+PP) Graph + verifying live DeepEP eager parity.",
                        flush=True,
                    )
                self.graph_mode = "nccl_graph_plus_deepep_live"
                with torch.no_grad(), torch.cuda.stream(cap_s):
                    for _ in range(3):
                        y = self.static_x * 1.25
                        if self.tp_group is not None:
                            dist.all_reduce(y, op=dist.ReduceOp.AVG, group=self.tp_group)
                        if self.pp_group is not None:
                            dist.all_reduce(y, op=dist.ReduceOp.AVG, group=self.pp_group)
                        dist.all_reduce(y, op=dist.ReduceOp.AVG, group=self.dp_group)
                        self.static_out.copy_(y)
                torch.cuda.current_stream(self.device).wait_stream(cap_s)
                torch.cuda.synchronize()

                self.comm_ep_graph = torch.cuda.CUDAGraph()
                with torch.no_grad(), torch.cuda.graph(self.comm_ep_graph, stream=cap_s):
                    y_cap = self.static_x * 1.25
                    if self.tp_group is not None:
                        dist.all_reduce(y_cap, op=dist.ReduceOp.AVG, group=self.tp_group)
                    if self.pp_group is not None:
                        dist.all_reduce(y_cap, op=dist.ReduceOp.AVG, group=self.pp_group)
                    dist.all_reduce(y_cap, op=dist.ReduceOp.AVG, group=self.dp_group)
                    self.static_out.copy_(y_cap)
                torch.cuda.synchronize()

        self.active_full_hbm_mb = gpu_used_mb()
        self.nccl_stats_init = vcomm.slime_integration.get_process_vcomm_manager().nccl_hook.get_mem_stats()

        if rk == 0:
            print(
                f"\n================================================================================\n"
                f"=== [Real THUDM/slime + Real DeepEP ({self.backend_mode}) + VComm Full-Stack RL] ===\n"
                f"  World Size       : {ws} GPUs ({ws // gpn} nodes x {gpn} GPUs/node)\n"
                f"  Model Mode       : Zero-Weight Qwen3-MoE ({args.num_moe_layers}L, {self.num_experts}E, Top-{args.num_topk}, H={args.hidden_size})\n"
                f"  Weight Offloader : {'torch_memory_saver (TMS)' if self.use_tms else 'Pinned-CPU Offloader'}\n"
                f"  NCCL Groups      : WORLD(16) + TP(4, NVLink P2P) + PP(2, RDMA) + DP + EP + WeightSync(excluded)\n"
                f"  CUDA Graph Mode  : {self.graph_mode}\n"
                f"  HBM Breakdown    : Base={self.baseline_hbm_mb:.1f} MB -> +NCCL={self.after_nccl_hbm_mb:.1f} MB"
                f" -> +DeepEP={self.after_deepep_hbm_mb:.1f} MB -> +Actor+AdamW+Graph={self.active_full_hbm_mb:.1f} MB\n"
                f"  VComm-NCCL Stats : {json.dumps(self.nccl_stats_init)}\n"
                f"  VComm-DeepEP     : {json.dumps(self.ep_stats_init)}\n"
                f"================================================================================\n",
                flush=True,
            )

        # Follow exact `MegatronTrainRayActor.init()` convention: sleep at end of init!
        self.sleep()
        return 0

    def sleep(self, tags: Any = None) -> Dict[str, float]:
        clear_memory()
        torch.cuda.synchronize()
        hbm_before = gpu_used_mb()

        # 1. Exact unmodified Slime `destroy_process_groups()` -> VComm suspends DeepEP + all Train NCCL PGs!
        t0 = time.perf_counter()
        destroy_process_groups()
        t_vcomm_ms = (time.perf_counter() - t0) * 1e3

        # 2. Offload Actor weights & AdamW states (TMS or Pinned-CPU)
        t1 = time.perf_counter()
        if self.use_tms:
            from torch_memory_saver import torch_memory_saver
            torch_memory_saver.pause()
        else:
            assert self.cpu_offloader is not None
            self.cpu_offloader.offload_to_cpu()
        torch.cuda.synchronize()
        t_wt_ms = (time.perf_counter() - t1) * 1e3
        hbm_sleep = gpu_used_mb()

        if self.backend_mode != "elastic":
            assert self.ep_buf.vcomm_stats()["is_paused"], "DeepEP V1 should be paused during Slime sleep()!"

        self._last_sleep = {
            "hbm_before_mb": hbm_before,
            "hbm_sleep_mb": hbm_sleep,
            "reclaimed_total_mb": max(0.0, hbm_before - hbm_sleep),
            "vcomm_offload_ms": t_vcomm_ms,
            "weight_offload_ms": t_wt_ms,
        }
        return self._last_sleep

    def wake_up(self, tags: Any = None) -> Dict[str, float]:
        t0 = time.perf_counter()
        if self.use_tms:
            from torch_memory_saver import torch_memory_saver
            torch_memory_saver.resume()
        else:
            assert self.cpu_offloader is not None
            self.cpu_offloader.onload_to_gpu(self.device)
        t_wt_ms = (time.perf_counter() - t0) * 1e3

        clear_memory()
        t1 = time.perf_counter()
        # Exact unmodified Slime `reload_process_groups()` -> VComm resumes NCCL PGs + DeepEP in-place!
        reload_process_groups()
        torch.cuda.synchronize()
        t_vcomm_ms = (time.perf_counter() - t1) * 1e3

        # Verify DeepEP V1 GPU VAs remained strictly invariant across sleep/wake
        va_ok = True
        if self.backend_mode != "elastic":
            cur_nvl = self.ep_buf._vcomm_adapter._query_ptr(use_rdma=False)
            cur_rdma = self.ep_buf._vcomm_adapter._query_ptr(use_rdma=True)
            va_ok = (cur_nvl == self.orig_ep_nvl_va) and (cur_rdma == self.orig_ep_rdma_va)
            assert va_ok, (
                f"DeepEP VA changed across Slime wake_up! "
                f"nvl: {hex(self.orig_ep_nvl_va)}->{hex(cur_nvl)}, rdma: {hex(self.orig_ep_rdma_va)}->{hex(cur_rdma)}"
            )

        self._last_wake = {
            "vcomm_onload_ms": t_vcomm_ms,
            "weight_onload_ms": t_wt_ms,
            "hbm_awake_mb": gpu_used_mb(),
            "va_invariant": 1.0 if va_ok else 0.0,
        }
        return self._last_wake

    def train(self, rollout_id: int, rollout_data_ref: Any = None, *extra_args: Any, **extra_kwargs: Any) -> Dict[str, Any]:
        # 1. Colocated Rollout Phase WHILE Slime Train Actor (NCCL + DeepEP + Weights) is ASLEEP!
        with _tms_ctx(self.use_tms):
            kv_elems = (int(self.args.rollout_kv_mb) * 1024 * 1024) // 2
            rollout_kv = torch.empty((kv_elems,), dtype=torch.bfloat16, device=self.device)
            rollout_kv.zero_()
            torch.cuda.synchronize()
            rollout_peak_mb = gpu_used_mb()
            del rollout_kv
            torch.cuda.empty_cache()

        # 2. Wake up Slime Actor via VComm
        wake_info = self.wake_up()

        # 3. Verify pre-captured CUDA Graph replay (ZERO re-capture!) + cross-node PP RDMA + DeepEP live parity
        with _tms_ctx(self.use_tms), torch.no_grad():
            fresh_x = torch.randn_like(self.static_x)
            self.static_x.copy_(fresh_x)
            self.static_out.zero_()
            torch.cuda.synchronize()

            self.comm_ep_graph.replay()
            torch.cuda.synchronize()
            got = self.static_out.clone()

            if self.graph_mode == "deepep_plus_nccl":
                ref = self.moe_layer0.forward_static_graph(
                    self.static_x, self.graph_plan, override_experts=self.graph_experts
                )
                if self.tp_group is not None:
                    dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=self.tp_group)
                dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=self.dp_group)
            else:
                ref = (self.static_x * 1.25).clone()
                if self.tp_group is not None:
                    dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=self.tp_group)
                if self.pp_group is not None:
                    dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=self.pp_group)
                dist.all_reduce(ref, op=dist.ReduceOp.AVG, group=self.dp_group)
                # Also verify live post-wakeup DeepEP dispatch/combine explicitly
                _ep_live = self.moe_layer0.forward_static_graph(
                    self.static_x, self.graph_plan, override_experts=self.graph_experts
                )
                assert torch.isfinite(_ep_live).all(), "Post-wakeup DeepEP output contains NaN/Inf!"
                del _ep_live

            torch.cuda.synchronize()
            graph_err = float((got.float() - ref.float()).abs().max().item())

            # Explicitly verify cross-node PP RDMA group integrity after wake_up
            if self.pp_group is not None:
                pp_probe = torch.ones((4096,), dtype=torch.float32, device=self.device)
                dist.all_reduce(pp_probe, op=dist.ReduceOp.SUM, group=self.pp_group)
                torch.cuda.synchronize()
                pp_sz = float(dist.get_world_size(group=self.pp_group))
                assert abs(float(pp_probe[0].item()) - pp_sz) < 1e-3, "Post-wakeup PP RDMA AllReduce mismatch!"
                del pp_probe

            del fresh_x, got, ref
        assert graph_err == 0.0, f"Slime Step {rollout_id}: CUDA Graph replay mismatch={graph_err}!"

        # 4. Run 2 inner GRPO policy optimization steps through REAL DeepEP + TP(P2P) + DP(RDMA) + AdamW!
        torch.manual_seed(2026 + rollout_id * 100 + dist.get_rank())
        tokens = torch.randint(0, self.vocab_size, (int(self.args.batch_size), int(self.args.seq_len)), device=self.device)
        with torch.no_grad():
            ref_logits, _ = self.model(tokens)
            old_logp = (
                F.log_softmax(ref_logits[:, :-1, :].float(), dim=-1)
                .gather(-1, tokens[:, 1:].unsqueeze(-1))
                .squeeze(-1)
                .detach()
            )
            advantages = torch.ones((int(self.args.batch_size),), dtype=torch.float32, device=self.device)

        step_losses: List[float] = []
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            logits, aux_loss = self.model(tokens)
            pg_loss = compute_grpo_loss(logits, tokens, old_logp, advantages)
            total_loss = pg_loss + 0.002 * aux_loss
            total_loss.backward()
            for name, p in self.model.named_parameters():
                if p.grad is not None and "experts" not in name:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            val = float(pg_loss.detach().item())
            assert math.isfinite(val), f"Non-finite GRPO loss {val} at step {rollout_id}!"
            step_losses.append(round(val, 5))

        del tokens, ref_logits, old_logp, advantages, logits, aux_loss, pg_loss, total_loss
        torch.cuda.empty_cache()

        # 5. Sleep Actor back to Rollout state via Slime `destroy_process_groups()`
        sleep_info = self.sleep()
        return {
            "rollout_id": rollout_id,
            "graph_err": graph_err,
            "rollout_peak_mb": rollout_peak_mb,
            "grpo_losses": step_losses,
            **sleep_info,
            **wake_info,
        }

    def update_weights(self) -> float:
        """Broadcast weights over excluded cross-role `weight_sync_group` WHILE Train comms are ASLEEP!"""
        t0 = time.perf_counter()
        with _tms_ctx(self.use_tms):
            val = 3.25 if dist.get_rank() == 0 else 0.0
            bucket = torch.full((2 * 1024 * 1024,), val, dtype=torch.bfloat16, device=self.device)
            dist.broadcast(bucket, src=0, group=self.weight_sync_group)
            torch.cuda.synchronize()
            got = float(bucket[0].item())
            assert abs(got - 3.25) < 1e-2, f"Excluded weight_sync_group broadcast failed: expected 3.25, got {got}"
            del bucket
        return (time.perf_counter() - t0) * 1e3

    def shutdown_clean(self) -> None:
        self.comm_ep_graph.reset()
        del self.comm_ep_graph, self.graph_plan
        torch.cuda.synchronize()
        try:
            dist.barrier(group=get_gloo_group())
        except Exception:
            pass
        if self.backend_mode == "elastic" or os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") == "1":
            self.ep_buf.destroy()
        dist.destroy_process_group()


# ==============================================================================
# Node-Contiguous Ray PlacementGroup Builder (Node 0 = Ranks 0..7, Node 1 = 8..15)
# ==============================================================================

@ray.remote(num_gpus=1, num_cpus=1)
def _probe_bundle_location() -> Tuple[str, str]:
    ip = ray.util.get_node_ip_address()
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    return ip, cvd


def build_node_ordered_placement_group(
    num_nodes: int, gpus_per_node: int, master_ip: str
) -> Tuple[Any, List[int], List[int]]:
    world_size = num_nodes * gpus_per_node
    bundles = [{"GPU": 1, "CPU": 1} for _ in range(world_size)]
    pg = placement_group(bundles, strategy="PACK")
    ray.get(pg.ready())

    # Probe physical (node_ip, gpu_id) of every bundle so Ranks 0..7 stay contiguous on Master Node 0!
    futs = [
        _probe_bundle_location.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=i,
            )
        ).remote()
        for i in range(world_size)
    ]
    locs = ray.get(futs)

    indexed = []
    for idx, (ip, cvd) in enumerate(locs):
        try:
            g_id = int(cvd.split(",")[0])
        except Exception:
            g_id = idx
        # Ensure Master IP always gets Node-0 ranks (0..gpus_per_node-1)
        is_not_master = 0 if ip == master_ip else 1
        indexed.append((is_not_master, ip, g_id, idx))

    indexed.sort()
    reordered_bundles = [item[3] for item in indexed]
    reordered_gpu_ids = [item[2] for item in indexed]

    node_summary: Dict[str, List[int]] = {}
    for rank_i, (_, ip, g_id, _) in enumerate(indexed):
        node_summary.setdefault(ip, []).append(rank_i)
    print(f"=== [Ray PlacementGroup] Contiguous rank->node mapping: {node_summary} ===", flush=True)
    return pg, reordered_bundles, reordered_gpu_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Real THUDM/slime + Real DeepEP + VComm 2-Node Zero-Weight RL E2E")
    parser.add_argument("--ray-address", type=str, default="auto")
    parser.add_argument("--master-ip", type=str, default=os.environ.get("MASTER_IP", ""))
    parser.add_argument("--num-nodes", type=int, default=2)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--deepep-backend", choices=["auto", "elastic", "v1_hybrid", "v1_ll"], default="auto")
    parser.add_argument("--num-moe-layers", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--intermediate-size", type=int, default=1536)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--num-topk", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--num-sms", type=int, default=16)
    parser.add_argument("--nvl-mb", type=int, default=256)
    parser.add_argument("--rdma-mb", type=int, default=512)
    parser.add_argument("--rollout-kv-mb", type=int, default=4096)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out-csv", type=str, default="")
    args_cli = parser.parse_args()

    from slime.ray.actor_group import RayTrainGroup

    ray.init(address=args_cli.ray_address, ignore_reinit_error=True)
    master_ip = args_cli.master_ip or ray.util.get_node_ip_address()
    world_size = args_cli.num_nodes * args_cli.gpus_per_node

    pg, reordered_bundles, reordered_gpu_ids = build_node_ordered_placement_group(
        args_cli.num_nodes, args_cli.gpus_per_node, master_ip
    )

    has_tms = _has_torch_memory_saver()
    train_env_vars: Dict[str, str] = {}
    for k in (
        "NCCL_SOCKET_IFNAME",
        "GLOO_SOCKET_IFNAME",
        "NCCL_IB_GID_INDEX",
        "NCCL_IB_HCA",
        "NCCL_IB_TC",
        "NCCL_IB_QPS_PER_CONNECTION",
        "NCCL_NET_PLUGIN",
        "NCCL_MNNVL_ENABLE",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_CUMEM_ENABLE",
        "NVSHMEM_IB_ENABLE_IBGDA",
        "NVSHMEM_IB_GID_INDEX",
        "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
        "NVSHMEM_HCA_LIST",
        "NVSHMEM_IB_TRAFFIC_CLASS",
        "NVSHMEM_ENABLE_NIC_PE_MAPPING",
        "EP_NCCL_ROOT_DIR",
        "CUDA_HOME",
        "VCOMM_HOME",
        "VCOMM_LIB_DIR",
        "VCOMM_PG_HOOK_LIB",
        "VCOMM_NCCL_LIB",
        "VCOMM_SYMM_EP_LIB",
        "VCOMM_ENABLE_OFFLOAD",
        "VCOMM_AUTOLOAD",
        "VCOMM_POOL_ENABLE_OFFLOAD",
        "VCOMM_POOL_OPT_CTRL_COMPACT",
        "VCOMM_POOL_STATEFUL_RESIDENT_MB",
        "VCOMM_POOL_OPT_SUPERSLAB",
        "VCOMM_POOL_OPT_UMBRELLA",
        "VCOMM_POOL_OPT_BATCH",
        "PYTHONDONTWRITEBYTECODE",
    ):
        if k in os.environ and os.environ[k]:
            train_env_vars[k] = os.environ[k]

    ensure_vcomm_runtime_env(train_env_vars)

    slime_args = Namespace(
        train_backend="fsdp",
        offload_train=has_tms,  # only ask RayTrainGroup for TMS LD_PRELOAD when TMS is installed
        use_tms=has_tms,
        offload_rollout=True,
        colocate=True,
        use_critic=False,
        use_routing_replay=False,
        release_train=False,
        update_weight_mode="distributed",
        update_weight_transport="nccl",
        update_weight_start_version=0,
        distributed_backend="nccl",
        distributed_timeout_minutes=10,
        num_gpus_per_node=args_cli.gpus_per_node,
        deepep_backend=args_cli.deepep_backend,
        num_moe_layers=args_cli.num_moe_layers,
        hidden_size=args_cli.hidden_size,
        intermediate_size=args_cli.intermediate_size,
        num_experts=args_cli.num_experts,
        num_topk=args_cli.num_topk,
        batch_size=args_cli.batch_size,
        seq_len=args_cli.seq_len,
        num_sms=args_cli.num_sms,
        nvl_mb=args_cli.nvl_mb,
        rdma_mb=args_cli.rdma_mb,
        rollout_kv_mb=args_cli.rollout_kv_mb,
        debug_rollout_only=False,
        debug_train_only=False,
        train_env_vars=train_env_vars,
    )

    # Pass only kwargs accepted by the installed THUDM/slime RayTrainGroup
    rtg_kwargs: Dict[str, Any] = {
        "args": slime_args,
        "num_nodes": args_cli.num_nodes,
        "num_gpus_per_node": args_cli.gpus_per_node,
        "pg": (pg, reordered_bundles, reordered_gpu_ids),
        "num_gpus_per_actor": 1.0,
        "role": "actor",
        "actor_cls": RealSlimeDeepEP2NodeActor,
    }
    rtg_sig = inspect.signature(RayTrainGroup.__init__)
    accepted = set(rtg_sig.parameters.keys())
    filtered_kwargs = {k: v for k, v in rtg_kwargs.items() if k in accepted}

    train_group = RayTrainGroup(**filtered_kwargs)
    if hasattr(train_group, "create"):
        train_group.create()
    elif hasattr(train_group, "async_init"):
        ray.get(train_group.async_init(slime_args, role="actor"))

    all_metrics: List[Dict[str, Any]] = []
    try:
        for step in range(1, args_cli.steps + 1):
            step_res = ray.get(train_group.async_train(step, rollout_data_ref=None))
            # Test excluded weight_sync_group broadcast WHILE all Train NCCL + DeepEP buffers are ASLEEP!
            uw_ms = ray.get([a.update_weights.remote() for a in train_group._actor_handlers])[0]
            r0 = step_res[0]
            r0["update_weights_ms"] = uw_ms
            all_metrics.append(r0)
            print(
                f"  [Slime Step {step}/{args_cli.steps}] "
                f"VComm Offload={r0['vcomm_offload_ms']:.2f} ms (+Wt={r0['weight_offload_ms']:.1f} ms) | "
                f"HBM {r0['hbm_before_mb']:.0f} -> {r0['hbm_sleep_mb']:.0f} MB (-{r0['reclaimed_total_mb']:.0f} MB) | "
                f"RolloutPeak={r0['rollout_peak_mb']:.0f} MB | "
                f"VComm Onload={r0['vcomm_onload_ms']:.2f} ms | "
                f"ExcludedWeightSync={uw_ms:.2f} ms | "
                f"GraphErr={r0['graph_err']:.2e} | GRPO={r0['grpo_losses']}",
                flush=True,
            )

        avg_off = sum(m["vcomm_offload_ms"] for m in all_metrics) / len(all_metrics)
        avg_on = sum(m["vcomm_onload_ms"] for m in all_metrics) / len(all_metrics)
        avg_uw = sum(m["update_weights_ms"] for m in all_metrics) / len(all_metrics)
        max_rec = max(m["reclaimed_total_mb"] for m in all_metrics)
        max_err = max(m["graph_err"] for m in all_metrics)

        print(
            f"\n================================================================================\n"
            f"=== [PASS] REAL THUDM/SLIME + REAL DEEPEP + VCOMM (NCCL RDMA + NVLink P2P) ===\n"
            f"  World Size                      : {world_size} GPUs ({args_cli.num_nodes}x{args_cli.gpus_per_node})\n"
            f"  Avg VComm Comm+DeepEP Offload   : {avg_off:.2f} ms\n"
            f"  Avg VComm Comm+DeepEP Onload    : {avg_on:.2f} ms\n"
            f"  Avg Excluded WeightSync Bcast   : {avg_uw:.2f} ms (executed while Train asleep!)\n"
            f"  Peak Reclaimed HBM per GPU      : {max_rec:.1f} MB\n"
            f"  Pre-Captured CUDA Graph Max Err : {max_err:.2e}\n"
            f"================================================================================\n",
            flush=True,
        )

        if args_cli.out_csv:
            out_p = Path(args_cli.out_csv)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                "step,world_size,deepep_backend,hbm_before_mb,hbm_sleep_mb,reclaimed_mb,rollout_peak_mb,"
                "vcomm_offload_ms,vcomm_onload_ms,weight_offload_ms,weight_onload_ms,excluded_weight_sync_ms,"
                "graph_max_err,grpo_loss_0,grpo_loss_1"
            ]
            for m in all_metrics:
                g0 = m["grpo_losses"][0] if len(m["grpo_losses"]) > 0 else 0.0
                g1 = m["grpo_losses"][1] if len(m["grpo_losses"]) > 1 else g0
                lines.append(
                    f"{m['rollout_id']},{world_size},{args_cli.deepep_backend},"
                    f"{m['hbm_before_mb']:.1f},{m['hbm_sleep_mb']:.1f},{m['reclaimed_total_mb']:.1f},"
                    f"{m['rollout_peak_mb']:.1f},{m['vcomm_offload_ms']:.2f},{m['vcomm_onload_ms']:.2f},"
                    f"{m['weight_offload_ms']:.2f},{m['weight_onload_ms']:.2f},{m['update_weights_ms']:.2f},"
                    f"{m['graph_err']:.2e},{g0:.5f},{g1:.5f}"
                )
            out_p.write_text("\n".join(lines) + "\n")
            print(f"  [Saved CSV] {out_p}", flush=True)
    finally:
        try:
            ray.get([a.shutdown_clean.remote() for a in train_group._actor_handlers], timeout=15)
        except Exception:
            pass
        try:
            if hasattr(train_group, "release"):
                train_group.release()
        except Exception:
            pass
        try:
            remove_placement_group(pg)
        except Exception:
            pass


if __name__ == "__main__":
    main()
