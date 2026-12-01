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
import threading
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
        from torch_memory_saver.hook_mode_preload import get_binary_path
        p = get_binary_path()
        return bool(p and os.path.exists(p))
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

class _CopyToModelParallelRegion(torch.autograd.Function):
    """Megatron-LM `f` operator: identity in forward, SUM AllReduce across TP in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, group: Any) -> torch.Tensor:
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
        if ctx.group is None:
            return grad_out, None
        grad_in = grad_out.clone()
        dist.all_reduce(grad_in, op=dist.ReduceOp.SUM, group=ctx.group)
        return grad_in, None


class _ReduceFromModelParallelRegion(torch.autograd.Function):
    """Megatron-LM `g` operator: SUM AllReduce across TP in forward, identity in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, group: Any) -> torch.Tensor:
        if group is None:
            return x
        out = x.clone()
        dist.all_reduce(out, op=dist.ReduceOp.SUM, group=group)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
        return grad_out, None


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
# Exact Official `Qwen/Qwen3-30B-A3B` (`qwen3_moe`) Policy Actor (Zero-Weight)
#   - 48 MoE Decoder Layers (`mlp_only_layers=[]`), hidden_size=2048
#   - GQA Attention: 32 Q heads, 4 KV heads, head_dim=128 (32*128=4096 != H),
#     QK-RMSNorm (q_norm/k_norm), RoPE (theta=1_000_000.0), attention_bias=False
#   - Sparse MoE: 128 SwiGLU experts, Top-8 (`norm_topk_prob=True`),
#     moe_intermediate_size=768, no shared expert, backed by Real DeepEP (EP)
#   - Untied VocabParallel Embedding & LM Head: vocab_size=151936, rms_norm_eps=1e-6
#   - Exact Total Params = 30,532,122,624 (30.53B) | Active = 3,353,032,704 (3.35B)
# ==============================================================================

QWEN3_30B_A3B_EXACT_TOTAL_PARAMS = 30_532_122_624
QWEN3_30B_A3B_EXACT_ACTIVE_PARAMS = 3_353_032_704


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Qwen3RotaryEmbedding(nn.Module):
    """Exact Qwen3 RoPE (head_dim=128, rope_theta=1_000_000.0)."""

    def __init__(self, head_dim: int = 128, rope_theta: float = 1_000_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / float(head_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, head_dim)
        cos = emb.cos().to(dtype=dtype)[None, None, :, :]
        sin = emb.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class VocabParallelEmbedding(nn.Module):
    """Exact Megatron VocabParallel Embedding for vocab_size=151936 across TP."""

    def __init__(
        self, vocab_size: int, hidden_size: int, tp_group: Any, tp_rank: int, tp_size: int
    ) -> None:
        super().__init__()
        assert vocab_size % tp_size == 0, f"vocab_size={vocab_size} not divisible by tp_size={tp_size}"
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.per_partition_vocab = vocab_size // tp_size
        self.vocab_start = tp_rank * self.per_partition_vocab
        self.vocab_end = self.vocab_start + self.per_partition_vocab
        self.weight = nn.Parameter(torch.empty((self.per_partition_vocab, hidden_size), dtype=torch.bfloat16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size == 1 or self.tp_group is None:
            return F.embedding(input_ids, self.weight)
        mask = (input_ids < self.vocab_start) | (input_ids >= self.vocab_end)
        masked_ids = (input_ids - self.vocab_start).masked_fill(mask, 0)
        out = F.embedding(masked_ids, self.weight).masked_fill(mask.unsqueeze(-1), 0.0)
        return _ReduceFromModelParallelRegion.apply(out, self.tp_group)


class VocabParallelLMHead(nn.Module):
    """Exact Megatron Column-Parallel untied LM Head for vocab_size=151936 across TP."""

    def __init__(
        self, hidden_size: int, vocab_size: int, tp_group: Any, tp_rank: int, tp_size: int
    ) -> None:
        super().__init__()
        assert vocab_size % tp_size == 0, f"vocab_size={vocab_size} not divisible by tp_size={tp_size}"
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.per_partition_vocab = vocab_size // tp_size
        self.vocab_start = tp_rank * self.per_partition_vocab
        self.vocab_end = self.vocab_start + self.per_partition_vocab
        self.weight = nn.Parameter(torch.empty((self.per_partition_vocab, hidden_size), dtype=torch.bfloat16))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h_tp = _CopyToModelParallelRegion.apply(hidden_states, self.tp_group) if self.tp_size > 1 else hidden_states
        return F.linear(h_tp, self.weight)


class Qwen3MoeAttention(nn.Module):
    """Exact Qwen3-30B-A3B GQA Attention (32Q / 4KV, head_dim=128, QK-Norm, RoPE, TP-sharded)."""

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        rms_norm_eps: float,
        tp_group: Any,
        tp_size: int,
    ) -> None:
        super().__init__()
        assert num_attention_heads % tp_size == 0
        assert num_key_value_heads % tp_size == 0
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.local_num_heads = num_attention_heads // tp_size
        self.local_num_kv_heads = num_key_value_heads // tp_size
        self.num_kv_groups = self.local_num_heads // self.local_num_kv_heads

        self.q_proj = nn.Linear(hidden_size, self.local_num_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden_size, self.local_num_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden_size, self.local_num_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.local_num_heads * head_dim, hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        x_tp = _CopyToModelParallelRegion.apply(hidden_states, self.tp_group) if self.tp_size > 1 else hidden_states

        q = self.q_norm(self.q_proj(x_tp).view(bsz, seqlen, self.local_num_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x_tp).view(bsz, seqlen, self.local_num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x_tp).view(bsz, seqlen, self.local_num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = k[:, :, None, :, :].expand(bsz, self.local_num_kv_heads, self.num_kv_groups, seqlen, self.head_dim)
            k = k.reshape(bsz, self.local_num_heads, seqlen, self.head_dim)
            v = v[:, :, None, :, :].expand(bsz, self.local_num_kv_heads, self.num_kv_groups, seqlen, self.head_dim)
            v = v.reshape(bsz, self.local_num_heads, seqlen, self.head_dim)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.local_num_heads * self.head_dim)
        proj = self.o_proj(attn_out)
        if self.tp_size > 1 and self.tp_group is not None:
            proj = _ReduceFromModelParallelRegion.apply(proj, self.tp_group)
        return proj


class Qwen3MoeMLP(nn.Module):
    """Exact Qwen3-30B-A3B SwiGLU Expert (`gate_proj`, `up_proj`, `down_proj`, intermediate=768)."""

    def __init__(self, hidden_size: int, moe_intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(moe_intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3MoeSparseMoeBlock(nn.Module):
    """Exact Qwen3-30B-A3B Sparse MoE Block (128 experts, Top-8, norm_topk_prob=True) backed by Real DeepEP."""

    def __init__(
        self,
        backend_mode: str,
        hidden_size: int,
        moe_intermediate_size: int,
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

        assert num_experts % ep_size == 0, f"num_experts={num_experts} not divisible by ep_size={ep_size}"
        self.backend_mode = backend_mode
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.num_topk = num_topk
        self.num_max_tokens = num_max_tokens_per_rank
        self.ep_buffer = ep_buffer
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_sms = num_sms
        self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)

        self.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.experts = nn.ModuleList(
            [Qwen3MoeMLP(hidden_size, moe_intermediate_size) for _ in range(self.num_local_experts)]
        )

    def _run_local_experts_static(
        self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor, override_experts: Any = None
    ) -> torch.Tensor:
        """Branchless static-shape local expert execution for CUDA Graph capture."""
        exps = override_experts if override_experts is not None else self.experts
        out_tokens = torch.zeros_like(recv_x)
        for le_idx, expert in enumerate(exps):
            gate_mask = (recv_topk_idx == le_idx).any(dim=-1, keepdim=True).to(recv_x.dtype)
            out_tokens = out_tokens + expert(recv_x) * gate_mask
        return out_tokens

    def _run_local_experts_sparse(self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor) -> torch.Tensor:
        """Exact sparse per-expert dispatch for fast 48-layer Qwen3-30B-A3B forward/backward."""
        # IMPORTANT: seed the accumulator FROM `recv_x` (not `zeros_like`) so the autograd edge
        # to `_V1NormalDispatchFn` / `_ElasticDispatchFn` always exists. With random-init weights
        # the router often collapses onto a few experts, so whole EP ranks receive ZERO tokens;
        # with `zeros_like` their recv_x had no differentiable consumer, autograd pruned the
        # dispatch node and those ranks SKIPPED the collective DeepEP combine in backward while
        # every other rank waited in it -> "DeepEP timeout check failed" -> unspecified launch failure.
        out_tokens = recv_x * 0
        for le_idx, expert in enumerate(self.experts):
            tok_idx = (recv_topk_idx == le_idx).any(dim=-1).nonzero(as_tuple=True)[0]
            if tok_idx.numel() > 0:
                exp_out = expert(recv_x.index_select(0, tok_idx))
                out_tokens = out_tokens.index_add(0, tok_idx, exp_out)
            else:
                zero_touch = (expert.gate_proj.weight.sum() + expert.up_proj.weight.sum() + expert.down_proj.weight.sum()) * 0.0
                out_tokens = out_tokens + zero_touch.to(out_tokens.dtype)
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
            out_tokens = self._run_local_experts_static(recv_x, plan["recv_idx"], override_experts=exps)
            combined_x, _, _ = self.ep_buffer.combine(
                out_tokens, handle=plan["handle"], topk_weights=plan["recv_w"], num_sms=self.num_sms
            )
            return combined_x

        if self.backend_mode == "v1_hybrid":
            recv_x, _, _, _, _, _ = self.ep_buffer.dispatch(static_x, handle=plan["handle"])
            out_tokens = self._run_local_experts_static(recv_x, plan["recv_idx"], override_experts=exps)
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
        router_logits = self.gate(x).float()
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_idx = torch.topk(routing_weights, k=self.num_topk, dim=-1)
        # Qwen3-30B-A3B `norm_topk_prob=true`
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
            out_tokens = self._run_local_experts_sparse(recv_x, recv_idx)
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
            out_tokens = self._run_local_experts_sparse(recv_x, recv_idx)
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
        aux_loss = (routing_weights.mean(dim=0) ** 2).sum() * self.num_experts
        return out, aux_loss


class Qwen3MoeDecoderLayer(nn.Module):
    """Exact Qwen3-30B-A3B Decoder Layer (`input_layernorm`, `self_attn`, `post_attention_layernorm`, `mlp`)."""

    def __init__(
        self,
        backend_mode: str,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        moe_intermediate_size: int,
        num_experts: int,
        num_topk: int,
        rms_norm_eps: float,
        max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        tp_size: int,
        num_sms: int = 16,
    ) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.self_attn = Qwen3MoeAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
            head_dim=head_dim,
            rms_norm_eps=rms_norm_eps,
            tp_group=tp_group,
            tp_size=tp_size,
        )
        self.post_attention_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = Qwen3MoeSparseMoeBlock(
            backend_mode=backend_mode,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_experts=num_experts,
            num_topk=num_topk,
            num_max_tokens_per_rank=max_tokens_per_rank,
            ep_buffer=ep_buffer,
            ep_rank=ep_rank,
            ep_size=ep_size,
            num_sms=num_sms,
        )

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        hidden_states = residual + self.self_attn(self.input_layernorm(hidden_states), cos, sin)
        residual = hidden_states
        moe_out, aux = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + moe_out
        return hidden_states, aux


class Qwen3Moe30BA3BActor(nn.Module):
    """Exact Official `Qwen/Qwen3-30B-A3B` (`qwen3_moe`) Policy Actor (TP=4 NVLink + EP=16 DeepEP)."""

    def __init__(
        self,
        backend_mode: str,
        vocab_size: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_layers: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        head_dim: int,
        num_experts: int,
        num_topk: int,
        max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        tp_rank: int,
        tp_size: int,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 1_000_000.0,
        num_sms: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_layers = num_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.num_experts = num_experts
        self.num_topk = num_topk
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.ep_size = ep_size

        self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size, tp_group, tp_rank, tp_size)
        self.rotary_emb = Qwen3RotaryEmbedding(head_dim=head_dim, rope_theta=rope_theta)
        self.layers = nn.ModuleList(
            [
                Qwen3MoeDecoderLayer(
                    backend_mode=backend_mode,
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    head_dim=head_dim,
                    moe_intermediate_size=moe_intermediate_size,
                    num_experts=num_experts,
                    num_topk=num_topk,
                    rms_norm_eps=rms_norm_eps,
                    max_tokens_per_rank=max_tokens_per_rank,
                    ep_buffer=ep_buffer,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    tp_group=tp_group,
                    tp_size=tp_size,
                    num_sms=num_sms,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = RMSNorm(hidden_size, eps=rms_norm_eps)
        self.lm_head = VocabParallelLMHead(hidden_size, vocab_size, tp_group, tp_rank, tp_size)

    @torch.no_grad()
    def init_weights_fast_gpu(self, rank_seed: int) -> None:
        """Fast direct-on-GPU weight initialization (avoids 35 GB CPU RAM spikes across 8 ranks)."""
        # Shared deterministic seed for TP-replicated norms & gates so TP ranks stay synchronized
        g_shared = torch.Generator(device=self.norm.weight.device)
        g_shared.manual_seed(20260001)
        g_shard = torch.Generator(device=self.norm.weight.device)
        g_shard.manual_seed(20260001 + rank_seed * 997)

        self.embed_tokens.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
        self.lm_head.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
        self.norm.weight.fill_(1.0)
        for layer in self.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            layer.self_attn.q_norm.weight.fill_(1.0)
            layer.self_attn.k_norm.weight.fill_(1.0)
            layer.self_attn.q_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
            layer.self_attn.k_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
            layer.self_attn.v_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
            layer.self_attn.o_proj.weight.normal_(mean=0.0, std=0.02 / math.sqrt(2.0 * self.num_layers), generator=g_shard)
            layer.mlp.gate.weight.normal_(mean=0.0, std=0.02, generator=g_shared)
            for exp in layer.mlp.experts:
                exp.gate_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                exp.up_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                exp.down_proj.weight.normal_(mean=0.0, std=0.02 / math.sqrt(2.0 * self.num_layers), generator=g_shard)

    def count_exact_global_params(self) -> Tuple[int, int, int]:
        """Return (local_params_per_gpu, exact_global_total_params, exact_global_active_params)."""
        local_total = sum(p.numel() for p in self.parameters())
        tp_sharded = 0
        ep_sharded = 0
        replicated = 0
        for name, p in self.named_parameters():
            n = p.numel()
            if ".mlp.experts." in name:
                ep_sharded += n
            elif any(k in name for k in ("embed_tokens.weight", "lm_head.weight", ".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")):
                tp_sharded += n
            else:
                replicated += n
        global_total = replicated + tp_sharded * self.tp_size + ep_sharded * self.ep_size
        per_expert_global = (ep_sharded * self.ep_size) // self.num_experts
        global_active = replicated + tp_sharded * self.tp_size + per_expert_global * self.num_topk
        return local_total, global_total, global_active

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        _, seqlen = input_ids.shape
        h = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(seqlen, h.device, h.dtype)
        total_aux = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        for layer in self.layers:
            h, aux = layer(h, cos, sin)
            total_aux = total_aux + aux
        local_logits = self.lm_head(self.norm(h))
        return local_logits, total_aux


class MixedPrecisionFP32AdamW:
    """Real Megatron/Slime mixed-precision optimizer: BF16 weights + FP32 master weights + FP32 AdamW (m, v)."""

    def __init__(self, params: Any, lr: float = 2e-4, weight_decay: float = 0.01) -> None:
        self.bf16_params: List[nn.Parameter] = [p for p in params if p.requires_grad]
        self.master_params: List[nn.Parameter] = [
            nn.Parameter(p.detach().float().clone()) for p in self.bf16_params
        ]
        self.opt = torch.optim.AdamW(self.master_params, lr=lr, weight_decay=weight_decay, foreach=False)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.bf16_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()
        self.opt.zero_grad(set_to_none=set_to_none)

    def step(self, max_grad_norm: float = 1.0) -> None:
        for p, mp in zip(self.bf16_params, self.master_params):
            if p.grad is not None:
                mp.grad = p.grad.float()
                p.grad = None  # release BF16 grad immediately to minimize peak HBM
        if max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(self.master_params, max_grad_norm)
        self.opt.step()
        with torch.no_grad():
            for p, mp in zip(self.bf16_params, self.master_params):
                p.copy_(mp)
        self.opt.zero_grad(set_to_none=True)


def run_tp1_rollout_kv_benchmark(
    device: torch.device,
    global_total_params: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    hidden_size: int,
    moe_inter: int,
    num_experts: int,
    num_topk: int,
    rollout_gpu_util: float,
    rollout_runtime_mb: int,
    ctx_len: int,
    vcomm_reclaimed_mb: float,
    trajectories_per_gpu: int = 32,
    mem_accounting: str = "sglang",
    oom_swap_penalty: float = 1.80,
    capacity_waves: int = 4,
) -> Dict[str, Any]:
    """Allocate REAL Qwen3-30B-A3B TP=1 weights (56.9 GiB) + runtime + 32K KV-Cache & measure live decode + c_wave + OOM sweep."""
    _, total_b = torch.cuda.mem_get_info(device)
    total_mb = total_b / (1024.0 * 1024.0)
    gpu_cap_mb = total_mb * rollout_gpu_util

    # 1. Allocate exact TP=1 Qwen3-30B-A3B BF16 weights (30.53B * 2B = 58,235 MiB = 56.87 GiB)
    #    plus realistic vLLM/SGLang CUDA Graph + MoE workspace runtime buffer
    tp1_wt_mb = (global_total_params * 2.0) / (1024.0 * 1024.0)
    kv_bytes_per_tok = num_layers * num_kv_heads * head_dim * 2 * 2
    eff_ctx_len = int(ctx_len)
    seq_kv_mb = (eff_ctx_len * kv_bytes_per_tok) / (1024.0 * 1024.0)

    free_init_b, _ = torch.cuda.mem_get_info(device)
    free_init_mb = free_init_b / (1024.0 * 1024.0)
    # Clamp runtime workspace on <=84 GiB GPUs so TP=1 weights + runtime + KV-cache fit cleanly without OOM
    max_safe_rt_mb = max(512, int(min(gpu_cap_mb - tp1_wt_mb, free_init_mb - tp1_wt_mb) - max(2.0 * seq_kv_mb, 3072.0)))
    eff_runtime_mb = min(int(rollout_runtime_mb), max_safe_rt_mb) if total_mb < 92000.0 else int(rollout_runtime_mb)

    rollout_tp1_wt = torch.empty((global_total_params,), dtype=torch.bfloat16, device=device)
    rollout_tp1_wt.fill_(0.01)  # physically commit & initialize clean finite BF16 (~14 ms at 4 TB/s H20 HBM3)
    torch.cuda.synchronize(device)
    used_wt_mb = gpu_used_mb()  # residual train-side HBM (after VComm/TMS sleep) + TP=1 weights

    # Two runtime-workspace accountings (both reported, `mem_accounting` picks the headline):
    #  - legacy: runtime workspace is charged INSIDE util*HBM together with weights+KV (old behaviour).
    #  - sglang: like SGLang `mem_fraction_static`, weights+KV <= util*HBM and the runtime workspace
    #    (CUDA graphs, activations, MoE scratch) lives in the remaining (1-util)*HBM slice.
    legacy_rt_mb = float(eff_runtime_mb)
    sglang_rt_mb = float(max(512.0, min(float(rollout_runtime_mb), total_mb * (1.0 - rollout_gpu_util) - 1024.0)))
    acct = "legacy" if str(mem_accounting).lower() == "legacy" else "sglang"
    phys_rt_mb = min(legacy_rt_mb, sglang_rt_mb)
    rt_elems = max(1, int(phys_rt_mb * 1024 * 1024) // 2)
    rollout_rt_buf = torch.empty((rt_elems,), dtype=torch.bfloat16, device=device)
    rollout_rt_buf[::524288].zero_()
    torch.cuda.synchronize(device)

    free_after_base_b, _ = torch.cuda.mem_get_info(device)
    free_after_base_mb = free_after_base_b / (1024.0 * 1024.0)

    def _kv_with_mb_for(u_val: float, rt_mb: float, rt_inside_cap: bool) -> float:
        cap_term = (total_mb * u_val) - used_wt_mb - (rt_mb if rt_inside_cap else 0.0)
        phys_term = free_after_base_mb - (rt_mb - phys_rt_mb) - 2048.0
        return max(0.0, min(cap_term, phys_term))

    kv_with_by = {
        "legacy": _kv_with_mb_for(rollout_gpu_util, legacy_rt_mb, True),
        "sglang": _kv_with_mb_for(rollout_gpu_util, sglang_rt_mb, False),
    }
    kv_no_by = {k: max(0.0, v - vcomm_reclaimed_mb) for k, v in kv_with_by.items()}
    rt_by = {"legacy": legacy_rt_mb, "sglang": sglang_rt_mb}
    eff_runtime_mb = int(rt_by[acct])
    hbm_rollout_base_mb = used_wt_mb + rt_by[acct]
    kv_with_vcomm_mb = kv_with_by[acct]
    kv_no_vcomm_mb = kv_no_by[acct]

    if kv_with_vcomm_mb < seq_kv_mb and eff_ctx_len > 1024:
        while eff_ctx_len > 1024 and (eff_ctx_len * kv_bytes_per_tok) / (1024.0 * 1024.0) > max(256.0, free_after_base_mb - 1536.0):
            eff_ctx_len //= 2
        seq_kv_mb = (eff_ctx_len * kv_bytes_per_tok) / (1024.0 * 1024.0)

    def _seq_stats(kv_with: float, kv_no: float) -> Dict[str, float]:
        s_with = max(1, int(kv_with // seq_kv_mb))
        raw_no = int(kv_no // seq_kv_mb)
        return {
            "seqs_with": float(s_with),
            "raw_seqs_no": float(raw_no),
            "seqs_no": float(max(1, raw_no)),
            "oom_no": 1.0 if raw_no < 1 else 0.0,
            "kv_gain_pct": ((kv_with - kv_no) / kv_no * 100.0) if kv_no > 1.0 else 999.0,
        }

    st_by = {k: _seq_stats(kv_with_by[k], kv_no_by[k]) for k in ("legacy", "sglang")}
    seqs_with_vcomm = int(st_by[acct]["seqs_with"])
    raw_seqs_no_vcomm = int(st_by[acct]["raw_seqs_no"])
    no_vcomm_oom = st_by[acct]["oom_no"]
    seqs_no_vcomm = int(st_by[acct]["seqs_no"])
    kv_gain_pct = st_by[acct]["kv_gain_pct"]

    # Pre-compute the 5-point colocated utilization sweep (0.70..0.90) so we know the max KV slots needed
    sweep_utils = (0.70, 0.75, 0.80, 0.85, 0.90)
    sweep_meta: List[Tuple[float, float, float, float, Dict[str, float]]] = []
    max_sweep_seqs = 1
    for u_sw in sweep_utils:
        rt_sw = float(max(512.0, min(float(rollout_runtime_mb), total_mb * (1.0 - u_sw) - 1024.0)))
        kvw_sw = _kv_with_mb_for(u_sw, rt_sw, False)
        kvn_sw = max(0.0, kvw_sw - vcomm_reclaimed_mb)
        st_sw = _seq_stats(kvw_sw, kvn_sw)
        max_sweep_seqs = max(max_sweep_seqs, int(st_sw["seqs_with"]))
        sweep_meta.append((u_sw, rt_sw, kvw_sw, kvn_sw, st_sw))

    # 2. Physically allocate headline PagedAttention KV-Cache to record exact headline `rollout_peak_mb` & `kv_alloc_mb`
    max_phys_seqs_head = max(1, int(max(0.0, free_after_base_mb - 1536.0) // seq_kv_mb))
    alloc_seqs_head = min(max_phys_seqs_head, max(int(st_by["legacy"]["seqs_with"]), int(st_by["sglang"]["seqs_with"])))
    kv_cache = torch.empty(
        (num_layers, 2, alloc_seqs_head, num_kv_heads, eff_ctx_len, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache.fill_(0.01)
    torch.cuda.synchronize(device)
    rollout_peak_mb = gpu_used_mb()
    kv_alloc_mb = (kv_cache.numel() * kv_cache.element_size()) / (1024.0 * 1024.0)
    alloc_seqs = alloc_seqs_head

    # Expand benchmark KV pool if needed (using util=0.90 runtime headroom) so 2/4/6-wave c_wave (bs<=6)
    # and all 0.70..0.90 sweep concurrencies run against 100% live GPU KV-Cache without clamping.
    target_bench_seqs = max(alloc_seqs_head, max_sweep_seqs, 6)
    if target_bench_seqs > alloc_seqs_head:
        min_sw_rt_mb = float(max(512.0, min(phys_rt_mb, total_mb * (1.0 - max(sweep_utils)) - 1024.0)))
        del kv_cache, rollout_rt_buf
        torch.cuda.empty_cache()
        rt_sw_elems = max(1, int(min_sw_rt_mb * 1024 * 1024) // 2)
        rollout_rt_buf = torch.empty((rt_sw_elems,), dtype=torch.bfloat16, device=device)
        rollout_rt_buf[::524288].zero_()
        torch.cuda.synchronize(device)
        free_sw_b, _ = torch.cuda.mem_get_info(device)
        free_sw_mb = free_sw_b / (1024.0 * 1024.0)
        max_bench_phys = max(1, int(max(0.0, free_sw_mb - 2048.0) // seq_kv_mb))
        alloc_seqs = max(alloc_seqs_head, min(max_bench_phys, target_bench_seqs))
        kv_cache = torch.empty(
            (num_layers, 2, alloc_seqs, num_kv_heads, eff_ctx_len, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        kv_cache.fill_(0.01)
        torch.cuda.synchronize(device)

    # Measure live PCIe Gen5 KV-swap bandwidth (D2H + H2D on pinned slab) for OOM swap diagnostics
    swap_bytes = min(64 * 1024 * 1024, kv_cache.numel() * 2)
    swap_elems = max(1, swap_bytes // 2)
    cpu_pin_kv = torch.empty((swap_elems,), dtype=torch.bfloat16, pin_memory=True)
    gpu_kv_flat = kv_cache.reshape(-1)[:swap_elems]
    cpu_pin_kv.copy_(gpu_kv_flat, non_blocking=True)
    torch.cuda.synchronize(device)
    t_sw0 = time.perf_counter()
    cpu_pin_kv.copy_(gpu_kv_flat, non_blocking=True)
    gpu_kv_flat.copy_(cpu_pin_kv, non_blocking=True)
    torch.cuda.synchronize(device)
    pcie_swap_gbps = (2.0 * swap_bytes / 1e9) / max(1e-6, time.perf_counter() - t_sw0)
    gpu_kv_flat.fill_(0.01)
    del cpu_pin_kv, gpu_kv_flat

    # 3. Live H20 Decode + 2/4/6-Wave `c_wave` Calibration
    attn_cols = (num_heads + 2 * num_kv_heads + num_heads) * head_dim  # (32+4+4+32)*128 = 9216
    attn_elems = attn_cols * hidden_size  # 18,874,368
    per_exp_cols = 3 * moe_inter  # 3 * 768 = 2304
    layer_stride = attn_elems + num_experts * per_exp_cols * hidden_size  # 622,854,144

    # 3a. Live 2 / 4 / 6-wave fixed-work calibration to isolate per-wave overhead `c_wave_s`:
    #     Holds total prompt work N_cal * prompt_len (and total GroupedGEMM routed tokens) strictly constant
    #     across W waves; OLS slope dT/dW measures pure per-wave overhead (KV page reset + 56.9 GiB prefill
    #     weight reload + kernel launch + wave drain barrier) with ZERO double-counting of token work.
    prompt_len = min(512, max(64, eff_ctx_len // 32))
    if alloc_seqs >= 6:
        n_cal, w_cal_list = 12, (2, 4, 6)
    elif alloc_seqs >= 3:
        n_cal, w_cal_list = 6, (2, 3, 6)
    elif alloc_seqs >= 2:
        n_cal, w_cal_list = 4, (2, 4)
    else:
        n_cal, w_cal_list = 0, ()

    def _run_prefill_waves(n_waves: int, w_bs: int, p_len: int) -> float:
        tok_w = w_bs * p_len
        h_p = torch.randn((tok_w, hidden_size), dtype=torch.bfloat16, device=device)
        q_p = torch.randn((w_bs, num_heads, p_len, head_dim), dtype=torch.bfloat16, device=device)
        e_act_p = max(
            num_topk,
            min(num_experts, int(round(num_experts * (1.0 - (1.0 - float(num_topk) / num_experts) ** tok_w)))),
        )
        m_exp_p = max(1, min(tok_w, int(round(float(tok_w * num_topk) / float(e_act_p)))))
        h_exp_p = h_p[:m_exp_p]
        gu_rows_p = e_act_p * (2 * moe_inter)
        gu_elems_p = gu_rows_p * hidden_size
        dn_rows_p = e_act_p * moe_inter
        dn_elems_p = dn_rows_p * hidden_size

        def _exec_all_waves() -> None:
            for _ in range(n_waves):
                # Wave KV page reset + RadixCache slot clear
                kv_cache[:, :, :w_bs, :, :p_len, :].zero_()
                for l_idx in range(num_layers):
                    base = l_idx * layer_stride
                    w_attn = rollout_tp1_wt[base : base + attn_elems].view(attn_cols, hidden_size)
                    _ = F.linear(h_p, w_attn)
                    k_p = kv_cache[l_idx, 0, :w_bs, :, :p_len, :]
                    v_p = kv_cache[l_idx, 1, :w_bs, :, :p_len, :]
                    try:
                        _ = F.scaled_dot_product_attention(q_p, k_p, v_p, is_causal=True, enable_gqa=True)
                    except TypeError:
                        grp = num_heads // num_kv_heads
                        k_pe = k_p[:, :, None, :, :].expand(w_bs, num_kv_heads, grp, p_len, head_dim).reshape(
                            w_bs, num_heads, p_len, head_dim
                        )
                        v_pe = v_p[:, :, None, :, :].expand(w_bs, num_kv_heads, grp, p_len, head_dim).reshape(
                            w_bs, num_heads, p_len, head_dim
                        )
                        _ = F.scaled_dot_product_attention(q_p, k_pe, v_pe, is_causal=True)
                    e_base = base + attn_elems
                    w_gu = rollout_tp1_wt[e_base : e_base + gu_elems_p].view(gu_rows_p, hidden_size)
                    _ = F.linear(h_exp_p, w_gu)
                    w_dn = rollout_tp1_wt[e_base + gu_elems_p : e_base + gu_elems_p + dn_elems_p].view(
                        dn_rows_p, hidden_size
                    )
                    _ = F.linear(h_exp_p, w_dn)
                # Wave drain barrier before scheduling next wave
                torch.cuda.synchronize(device)

        torch.cuda.synchronize(device)
        t0_w = time.perf_counter()
        _exec_all_waves()
        elapsed_s = time.perf_counter() - t0_w
        del h_p, q_p
        return elapsed_s

    c_wave_times_s: Dict[int, float] = {}
    if w_cal_list:
        _ = _run_prefill_waves(1, max(1, n_cal // w_cal_list[0]), prompt_len)
        for w_cnt in w_cal_list:
            c_wave_times_s[w_cnt] = _run_prefill_waves(w_cnt, n_cal // w_cnt, prompt_len)
        kv_cache[:, :, : min(alloc_seqs, n_cal // w_cal_list[0]), :, :prompt_len, :].fill_(0.01)
        torch.cuda.synchronize(device)
        w_vals = [float(w) for w in w_cal_list]
        t_vals = [c_wave_times_s[w] for w in w_cal_list]
        mean_w = sum(w_vals) / len(w_vals)
        mean_t = sum(t_vals) / len(t_vals)
        var_w = sum((w - mean_w) ** 2 for w in w_vals)
        cov_wt = sum((w - mean_w) * (t - mean_t) for w, t in zip(w_vals, t_vals))
        c_wave_s = max(0.0, cov_wt / max(1e-9, var_w))
        prefill_per_seq_s = max(0.0, mean_t - c_wave_s * mean_w) / float(n_cal)
    else:
        t_one = _run_prefill_waves(1, 1, prompt_len // 2)
        t_two = _run_prefill_waves(2, 1, prompt_len // 4)
        kv_cache[:, :, :1, :, :prompt_len, :].fill_(0.01)
        torch.cuda.synchronize(device)
        c_wave_s = max(0.0, t_two - t_one)
        prefill_per_seq_s = max(0.0, t_one - c_wave_s)

    bsz_tps_cache: Dict[int, float] = {}

    def _bench_decode_bsz(bsz: int) -> float:
        bsz = max(1, min(int(bsz), alloc_seqs))
        if bsz in bsz_tps_cache:
            return bsz_tps_cache[bsz]
        q_dec = torch.randn((bsz, num_heads, 1, head_dim), dtype=torch.bfloat16, device=device)
        h_dec = torch.randn((bsz, hidden_size), dtype=torch.bfloat16, device=device)
        # Expected distinct active experts per layer at batch size `bsz` (128 experts, Top-8)
        e_act = max(num_topk, min(num_experts, int(round(num_experts * (1.0 - (1.0 - float(num_topk) / num_experts) ** bsz)))))
        # Exact GroupedGEMM token count per active expert (`bsz * top_k` routed pairs across `e_act` experts,
        # avoiding artificial `bsz * e_act` dense FLOPs hitting H20's 148 TFLOPS compute wall + launch steps)
        m_exp = max(1, min(bsz, int(round(float(bsz * num_topk) / float(e_act)))))
        h_exp = h_dec[:m_exp]
        gu_rows = e_act * (2 * moe_inter)
        gu_elems = gu_rows * hidden_size
        dn_rows = e_act * moe_inter
        dn_elems = dn_rows * hidden_size

        def _one_decode_step() -> None:
            for l_idx in range(num_layers):
                base = l_idx * layer_stride
                w_attn = rollout_tp1_wt[base : base + attn_elems].view(attn_cols, hidden_size)
                _ = F.linear(h_dec, w_attn)
                k_l = kv_cache[l_idx, 0, :bsz]
                v_l = kv_cache[l_idx, 1, :bsz]
                try:
                    _ = F.scaled_dot_product_attention(q_dec, k_l, v_l, enable_gqa=True)
                except TypeError:
                    grp = num_heads // num_kv_heads
                    k_e = k_l[:, :, None, :, :].expand(bsz, num_kv_heads, grp, eff_ctx_len, head_dim).reshape(bsz, num_heads, eff_ctx_len, head_dim)
                    v_e = v_l[:, :, None, :, :].expand(bsz, num_kv_heads, grp, eff_ctx_len, head_dim).reshape(bsz, num_heads, eff_ctx_len, head_dim)
                    _ = F.scaled_dot_product_attention(q_dec, k_e, v_e)
                e_base = base + attn_elems
                # Two fused GroupedGEMM-equivalent launches (`gate_up` + `down`) reading 100% of `e_act` expert weights
                w_gu = rollout_tp1_wt[e_base : e_base + gu_elems].view(gu_rows, hidden_size)
                _ = F.linear(h_exp, w_gu)
                w_dn = rollout_tp1_wt[e_base + gu_elems : e_base + gu_elems + dn_elems].view(dn_rows, hidden_size)
                _ = F.linear(h_exp, w_dn)

        for _ in range(1):
            _one_decode_step()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        n_steps = 4
        ev0.record()
        for _ in range(n_steps):
            _one_decode_step()
        ev1.record()
        torch.cuda.synchronize(device)
        step_ms = float(ev0.elapsed_time(ev1)) / float(n_steps)
        del q_dec, h_dec
        tps_val = (bsz / (step_ms * 1e-3)) if step_ms > 0.0 else 0.0
        bsz_tps_cache[bsz] = tps_val
        return tps_val

    tps_no_vcomm = _bench_decode_bsz(seqs_no_vcomm)
    tps_with_vcomm = _bench_decode_bsz(seqs_with_vcomm) if seqs_with_vcomm != seqs_no_vcomm else tps_no_vcomm
    tps_gain_pct = ((tps_with_vcomm - tps_no_vcomm) / tps_no_vcomm * 100.0) if tps_no_vcomm > 0.0 else 0.0

    # 4. Multi-wave Long-CoT Rollout time including hardware-measured `c_wave_s` + prompt prefill + OOM swap penalty
    n_traj = max(1, int(trajectories_per_gpu))
    gen_len = max(512, eff_ctx_len // 2)
    w_cap = max(1, int(capacity_waves))
    eff_swap_pen = max(1.0, float(oom_swap_penalty))

    def _compute_wave_time_s(
        max_conc: int,
        oom_penalty: bool,
        n_traj_arg: Optional[int] = None,
    ) -> Tuple[int, float]:
        nt = max(1, int(n_traj if n_traj_arg is None else n_traj_arg))
        mc = max(1, int(max_conc))
        waves = int(math.ceil(nt / float(mc)))
        rem = nt
        tot_s = float(nt) * prefill_per_seq_s
        while rem > 0:
            cur_bs = min(mc, rem)
            cur_tps = max(1e-3, _bench_decode_bsz(cur_bs))
            # Time for wave = decode tokens `(cur_bs * gen_len) / cur_tps` + measured per-wave fixed overhead `c_wave_s`
            tot_s += (cur_bs * gen_len) / cur_tps + c_wave_s
            rem -= cur_bs
        if oom_penalty:
            # If <1 full sequence fits in KV-Cache without VComm, SGLang must swap/recompute KV chunks
            tot_s *= eff_swap_pen
        return waves, tot_s

    waves_no_vcomm, roll_s_no_vcomm = _compute_wave_time_s(seqs_no_vcomm, bool(no_vcomm_oom), n_traj)
    waves_with_vcomm, roll_s_with_vcomm = _compute_wave_time_s(seqs_with_vcomm, False, n_traj)
    roll_wave_speedup_x = (roll_s_no_vcomm / roll_s_with_vcomm) if roll_s_with_vcomm > 0.0 else 1.0

    # Capacity-matched rollout batch (`n_traj_side = w_cap * max_conc`): lets larger KV capacity run full waves
    cap_nt_no = w_cap * seqs_no_vcomm
    cap_nt_with = w_cap * seqs_with_vcomm
    _, cap_roll_s_no = _compute_wave_time_s(seqs_no_vcomm, bool(no_vcomm_oom), cap_nt_no)
    _, cap_roll_s_with = _compute_wave_time_s(seqs_with_vcomm, False, cap_nt_with)

    # Secondary accounting (always reported next to the headline one)
    acct_extra: Dict[str, float] = {}
    for a_name in ("legacy", "sglang"):
        st = st_by[a_name]
        s_no, s_with = int(st["seqs_no"]), int(st["seqs_with"])
        t_no = _bench_decode_bsz(s_no)
        t_with = _bench_decode_bsz(s_with) if s_with != s_no else t_no
        w_no, r_no = _compute_wave_time_s(s_no, bool(st["oom_no"]), n_traj)
        w_with, r_with = _compute_wave_time_s(s_with, False, n_traj)
        cnt_no = w_cap * s_no
        cnt_with = w_cap * s_with
        _, cr_no = _compute_wave_time_s(s_no, bool(st["oom_no"]), cnt_no)
        _, cr_with = _compute_wave_time_s(s_with, False, cnt_with)
        acct_extra.update({
            f"rollout_runtime_mb_{a_name}": rt_by[a_name],
            f"rollout_kv_no_vcomm_mb_{a_name}": kv_no_by[a_name],
            f"rollout_kv_with_vcomm_mb_{a_name}": kv_with_by[a_name],
            f"rollout_kv_gain_pct_{a_name}": st["kv_gain_pct"],
            f"rollout_seqs_no_vcomm_{a_name}": st["raw_seqs_no"],
            f"rollout_seqs_with_vcomm_{a_name}": st["seqs_with"],
            f"rollout_oom_no_vcomm_{a_name}": st["oom_no"],
            f"rollout_tps_no_vcomm_{a_name}": t_no,
            f"rollout_tps_with_vcomm_{a_name}": t_with,
            f"rollout_tps_gain_pct_{a_name}": ((t_with - t_no) / t_no * 100.0) if t_no > 0.0 else 0.0,
            f"rollout_waves_no_vcomm_{a_name}": float(w_no),
            f"rollout_waves_with_vcomm_{a_name}": float(w_with),
            f"rollout_wave_s_no_vcomm_{a_name}": r_no,
            f"rollout_wave_s_with_vcomm_{a_name}": r_with,
            f"rollout_wave_speedup_x_{a_name}": (r_no / r_with) if r_with > 0.0 else 1.0,
            f"rollout_cap_n_traj_no_vcomm_{a_name}": float(cnt_no),
            f"rollout_cap_n_traj_with_vcomm_{a_name}": float(cnt_with),
            f"rollout_cap_wave_s_no_vcomm_{a_name}": cr_no,
            f"rollout_cap_wave_s_with_vcomm_{a_name}": cr_with,
        })

    # 5-point colocated `rollout_gpu_util` sweep (0.70..0.90, SGLang accounting) using live GPU TPS & `c_wave_s`
    util_sweep_rows: List[Dict[str, float]] = []
    for u_sw, rt_sw, kvw_sw, kvn_sw, st_sw in sweep_meta:
        s_no_sw, s_with_sw = int(st_sw["seqs_no"]), int(st_sw["seqs_with"])
        oom_sw = bool(st_sw["oom_no"])
        t_no_sw = _bench_decode_bsz(s_no_sw)
        t_with_sw = _bench_decode_bsz(s_with_sw) if s_with_sw != s_no_sw else t_no_sw
        w_no_sw, r_no_sw = _compute_wave_time_s(s_no_sw, oom_sw, n_traj)
        w_with_sw, r_with_sw = _compute_wave_time_s(s_with_sw, False, n_traj)
        cnt_no_sw = w_cap * s_no_sw
        cnt_with_sw = w_cap * s_with_sw
        _, cr_no_sw = _compute_wave_time_s(s_no_sw, oom_sw, cnt_no_sw)
        _, cr_with_sw = _compute_wave_time_s(s_with_sw, False, cnt_with_sw)
        util_sweep_rows.append({
            "util": float(u_sw),
            "runtime_mb": rt_sw,
            "kv_no_mb": kvn_sw,
            "kv_with_mb": kvw_sw,
            "raw_seqs_no": st_sw["raw_seqs_no"],
            "seqs_no": float(s_no_sw),
            "seqs_with": float(s_with_sw),
            "oom_no": st_sw["oom_no"],
            "tps_no": t_no_sw,
            "tps_with": t_with_sw,
            "waves_no": float(w_no_sw),
            "waves_with": float(w_with_sw),
            "wave_s_no": r_no_sw,
            "wave_s_with": r_with_sw,
            "cap_n_traj_no": float(cnt_no_sw),
            "cap_n_traj_with": float(cnt_with_sw),
            "cap_wave_s_no": cr_no_sw,
            "cap_wave_s_with": cr_with_sw,
        })

    del kv_cache, rollout_rt_buf, rollout_tp1_wt
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    return {
        "rollout_base_mb": hbm_rollout_base_mb,
        "rollout_runtime_eff_mb": float(eff_runtime_mb),
        "rollout_kv_alloc_mb": kv_alloc_mb,
        "rollout_ssm_alloc_mb": 0.0,
        "rollout_peak_mb": rollout_peak_mb,
        "rollout_tp1_wt_mb": (global_total_params * 2) / (1024.0 * 1024.0),
        "rollout_kv_no_vcomm_mb": kv_no_vcomm_mb,
        "rollout_kv_with_vcomm_mb": kv_with_vcomm_mb,
        "rollout_kv_gain_pct": kv_gain_pct,
        "rollout_seqs_no_vcomm": float(raw_seqs_no_vcomm),
        "rollout_seqs_with_vcomm": float(seqs_with_vcomm),
        "rollout_tps_no_vcomm": tps_no_vcomm,
        "rollout_tps_with_vcomm": tps_with_vcomm,
        "rollout_tps_gain_pct": tps_gain_pct,
        "rollout_waves_no_vcomm": float(waves_no_vcomm),
        "rollout_waves_with_vcomm": float(waves_with_vcomm),
        "rollout_wave_s_no_vcomm": roll_s_no_vcomm,
        "rollout_wave_s_with_vcomm": roll_s_with_vcomm,
        "rollout_wave_speedup_x": roll_wave_speedup_x,
        "rollout_no_vcomm_oom": no_vcomm_oom,
        "rollout_oom_swap_penalty": eff_swap_pen,
        "rollout_pcie_swap_gbps": pcie_swap_gbps,
        "rollout_c_wave_ms": c_wave_s * 1e3,
        "rollout_c_wave_w2_ms": c_wave_times_s.get(2, 0.0) * 1e3,
        "rollout_c_wave_w4_ms": c_wave_times_s.get(4, c_wave_times_s.get(3, 0.0)) * 1e3,
        "rollout_c_wave_w6_ms": c_wave_times_s.get(6, 0.0) * 1e3,
        "rollout_prefill_per_seq_ms": prefill_per_seq_s * 1e3,
        "rollout_cap_waves": float(w_cap),
        "rollout_cap_n_traj_no_vcomm": float(cap_nt_no),
        "rollout_cap_n_traj_with_vcomm": float(cap_nt_with),
        "rollout_cap_wave_s_no_vcomm": cap_roll_s_no,
        "rollout_cap_wave_s_with_vcomm": cap_roll_s_with,
        "rollout_gen_len": float(gen_len),
        "rollout_mem_accounting_sglang": 1.0 if acct == "sglang" else 0.0,
        "rollout_util_sweep": util_sweep_rows,
        **acct_extra,
    }


class CPUStateOffloader:
    """Contiguous single-slab pinned-CPU weight & optimizer offloader (used when TMS is absent).

    Packs all model parameters + optimizer state tensors into ONE 256B-aligned pinned-CPU buffer
    and restores them into ONE contiguous GPU buffer on a dedicated non-blocking stream, turning
    3,000+ small H2D/D2H launches + allocator calls into a single PCIe Gen5 DMA that overlaps
    cleanly with VComm's NCCL + DeepEP resume.
    """

    _ALIGN = 256

    def __init__(self, model: nn.Module, optimizer: Any) -> None:
        self.model = model
        self.optimizer = optimizer
        self._flat_cpu: Optional[torch.Tensor] = None
        self._flat_gpu: Optional[torch.Tensor] = None
        self._total_bytes: int = 0
        # Each slot spec: (kind, target_obj, key_or_none, shape, dtype, off, nbytes)
        self._slots: List[Tuple[str, Any, Any, Tuple[int, ...], torch.dtype, int, int]] = []

    def _collect_live_slots(self) -> List[Tuple[str, Any, Any, torch.Tensor]]:
        items: List[Tuple[str, Any, Any, torch.Tensor]] = []
        for p in self.model.parameters():
            if p.data.numel() > 0:
                items.append(("param", p, None, p.data))
        if hasattr(self.optimizer, "entries"):
            for e in self.optimizer.entries:
                for k in ("master", "exp_avg", "exp_avg_sq"):
                    t = e.get(k, None)
                    if torch.is_tensor(t) and t.is_cuda and t.numel() > 0:
                        items.append(("dict", e, k, t))
        elif hasattr(self.optimizer, "state"):
            for p in self.model.parameters():
                st = self.optimizer.state.get(p, None)
                if not st:
                    continue
                for k, v in st.items():
                    if torch.is_tensor(v) and v.is_cuda and v.numel() > 0:
                        items.append(("dict", st, k, v))
        return items

    @staticmethod
    def _set_slot(kind: str, obj: Any, key: Any, tensor: torch.Tensor) -> None:
        if kind == "param":
            obj.data = tensor
        else:
            obj[key] = tensor

    def offload_to_cpu(self) -> None:
        live = self._collect_live_slots()
        need_rebuild = len(live) != len(self._slots)
        if not need_rebuild:
            for (_, _, _, t), (_, _, _, shp, dt, _, _) in zip(live, self._slots):
                if tuple(t.shape) != shp or t.dtype != dt:
                    need_rebuild = True
                    break

        if need_rebuild or self._flat_cpu is None:
            off = 0
            new_slots: List[Tuple[str, Any, Any, Tuple[int, ...], torch.dtype, int, int]] = []
            for kind, obj, key, t in live:
                nb = int(t.numel()) * int(t.element_size())
                off = ((off + self._ALIGN - 1) // self._ALIGN) * self._ALIGN
                new_slots.append((kind, obj, key, tuple(t.shape), t.dtype, off, nb))
                off += nb
            self._slots = new_slots
            self._total_bytes = max(self._ALIGN, off)
            self._flat_cpu = torch.empty((self._total_bytes,), dtype=torch.uint8, device="cpu", pin_memory=True)

        assert self._flat_cpu is not None
        can_single_dma = self._flat_gpu is not None and len(live) == len(self._slots)
        if can_single_dma:
            base_ptr = int(self._flat_gpu.data_ptr())
            for (_, _, _, t), (_, _, _, _, _, off, _) in zip(live, self._slots):
                if not t.is_contiguous() or int(t.data_ptr()) != base_ptr + off:
                    can_single_dma = False
                    break

        if can_single_dma and self._flat_gpu is not None:
            self._flat_cpu.copy_(self._flat_gpu, non_blocking=True)
        else:
            for (_, _, _, t), (_, _, _, _, dt, off, nb) in zip(live, self._slots):
                src = t if t.is_contiguous() else t.contiguous()
                self._flat_cpu[off : off + nb].view(dt).copy_(src.view(-1), non_blocking=True)

        for p in self.model.parameters():
            if p.grad is not None:
                p.grad = None

        # Wait for D2H DMA to complete BEFORE dropping GPU references & freeing slab!
        torch.cuda.synchronize()
        empty_by_dt: Dict[Tuple[torch.dtype, torch.device], torch.Tensor] = {}
        t: Any = None
        for i in range(len(live)):
            kind, obj, key, t = live[i]
            ek = (t.dtype, t.device)
            if ek not in empty_by_dt:
                empty_by_dt[ek] = torch.empty((0,), dtype=t.dtype, device=t.device)
            self._set_slot(kind, obj, key, empty_by_dt[ek])
            live[i] = ("", None, None, empty_by_dt[ek])  # drop strong ref to view of _flat_gpu!
        del live, t
        self._flat_gpu = None
        torch.cuda.empty_cache()

    def begin_onload_async(
        self, device: torch.device, stream: torch.cuda.Stream
    ) -> Tuple[torch.cuda.Event, torch.cuda.Event]:
        assert self._flat_cpu is not None, "begin_onload_async called before offload_to_cpu!"
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(stream):
            ev0.record(stream)
            flat_gpu = torch.empty((self._total_bytes,), dtype=torch.uint8, device=device)
            flat_gpu.copy_(self._flat_cpu, non_blocking=True)
            ev1.record(stream)
        self._flat_gpu = flat_gpu
        for kind, obj, key, shp, dt, off, nb in self._slots:
            view_t = flat_gpu[off : off + nb].view(dt).view(shp)
            self._set_slot(kind, obj, key, view_t)
        return ev0, ev1

    def finish_onload(
        self,
        device: torch.device,
        stream: torch.cuda.Stream,
        events: Tuple[torch.cuda.Event, torch.cuda.Event],
    ) -> float:
        stream.synchronize()
        torch.cuda.current_stream(device).wait_stream(stream)
        return float(events[0].elapsed_time(events[1]))

    def onload_to_gpu(self, device: torch.device) -> None:
        s = torch.cuda.Stream(device=device)
        evs = self.begin_onload_async(device, s)
        self.finish_onload(device, s, evs)


def vocab_parallel_action_logprobs(
    local_logits: torch.Tensor,
    actions: torch.Tensor,
    tp_group: Any,
    vocab_start: int,
    vocab_end: int,
) -> torch.Tensor:
    """Exact full-151936-vocab log_softmax + action gather across TP shards (4x lower logit HBM)."""
    logits_f32 = local_logits[:, :-1, :].float()
    targets = actions[:, 1:]

    max_l = logits_f32.max(dim=-1, keepdim=True).values
    if tp_group is not None:
        max_l = max_l.clone()
        dist.all_reduce(max_l, op=dist.ReduceOp.MAX, group=tp_group)
    shifted = logits_f32 - max_l.detach()

    local_sum_exp = shifted.exp().sum(dim=-1, keepdim=True)
    global_sum_exp = (
        _ReduceFromModelParallelRegion.apply(local_sum_exp, tp_group) if tp_group is not None else local_sum_exp
    )
    log_denom = global_sum_exp.log().squeeze(-1)

    in_shard = (targets >= vocab_start) & (targets < vocab_end)
    local_idx = (targets - vocab_start).masked_fill(~in_shard, 0)
    local_target = shifted.gather(-1, local_idx.unsqueeze(-1)).squeeze(-1) * in_shard.to(shifted.dtype)
    target_shifted = (
        _ReduceFromModelParallelRegion.apply(local_target, tp_group) if tp_group is not None else local_target
    )
    return target_shifted - log_denom


def compute_grpo_loss(
    local_logits: torch.Tensor,
    actions: torch.Tensor,
    old_logprobs: torch.Tensor,
    advantages: torch.Tensor,
    tp_group: Any,
    vocab_start: int,
    vocab_end: int,
    clip_eps: float = 0.2,
) -> torch.Tensor:
    act_logp = vocab_parallel_action_logprobs(local_logits, actions, tp_group, vocab_start, vocab_end)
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


def _build_orthogonal_groups(
    rank: int, world_size: int, gpus_per_node: int, tp_size_override: int = 0
) -> Dict[str, Any]:
    """Create realistic 4D MoE RL groups spanning BOTH intra-node P2P and cross-node RDMA."""
    groups: Dict[str, Any] = {}

    # 1. Pure intra-node NVLink P2P TP groups (tp=4 for Qwen3-30B-A3B, tp=2 for Qwen3.5-122B-A10B)
    req_tp = tp_size_override if tp_size_override > 0 else 4
    tp_size = min(req_tp, gpus_per_node, world_size)
    my_tp = None
    for base in range(0, world_size, tp_size):
        sub = list(range(base, min(base + tp_size, world_size)))
        if len(sub) >= 2:
            g = dist.new_group(ranks=sub, backend="nccl")
            if rank in sub:
                my_tp = g
    groups["tp"] = my_tp

    # 2. Pure cross-node RoCEv2 RDMA PP groups (across all nodes at identical local GPU index)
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

    # 4. Full-cluster EP group (16/32 GPUs across 2/4 nodes: NVLink P2P + RoCEv2 RDMA)
    groups["ep"] = dist.new_group(ranks=list(range(world_size)), backend="nccl")
    return groups


def _sanitize_local_network_env(rank: int = -1) -> None:
    """Validate inherited socket IF & RDMA HCA env vars against THIS node's real hardware (prevents heterogeneous 4-node hangs)."""
    import subprocess

    # 1. Verify socket interface exists locally; if not, match local Ray node IP -> real interface
    cur_if = os.environ.get("NCCL_SOCKET_IFNAME", "")
    if cur_if and not os.path.isdir(f"/sys/class/net/{cur_if}"):
        local_if = ""
        try:
            my_ip = ray.util.get_node_ip_address()
            out = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True, stderr=subprocess.DEVNULL)
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[3].split("/")[0] == my_ip:
                    local_if = parts[1]
                    break
        except Exception:
            pass
        if not local_if:
            for cand in ("bond1", "bond0", "eth0", "eth1", "eno1"):
                if os.path.isdir(f"/sys/class/net/{cand}"):
                    local_if = cand
                    break
        if local_if:
            os.environ["NCCL_SOCKET_IFNAME"] = local_if
            os.environ["GLOO_SOCKET_IFNAME"] = local_if
            os.environ["NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME"] = local_if
            if rank % 8 == 0:
                print(f"  [NetFix Rank {rank}] Overrode missing IF '{cur_if}' -> local '{local_if}'", flush=True)

    # 2. Verify RDMA HCAs exist locally on /sys/class/infiniband
    ib_root = Path("/sys/class/infiniband")
    if ib_root.is_dir():
        local_devs = sorted(p.name for p in ib_root.iterdir() if p.name != "mlx5_bond_0")
        cur_hca = os.environ.get("NCCL_IB_HCA", "")
        hca_names = [x.split(":")[0].lstrip("=^") for x in cur_hca.split(",") if x.strip()]
        missing = [h for h in hca_names if h and h not in local_devs]
        if (not cur_hca or missing) and local_devs:
            bonds = [d for d in local_devs if d.startswith("mlx5_bond_")]
            chosen = bonds if bonds else local_devs
            os.environ["NCCL_IB_HCA"] = "=" + ",".join(chosen)
            os.environ["NVSHMEM_HCA_LIST"] = ",".join(f"{d}:1" for d in chosen)
            if rank % 8 == 0:
                print(
                    f"  [NetFix Rank {rank}] Overrode HCA '{cur_hca}' -> local '{os.environ['NCCL_IB_HCA']}'",
                    flush=True,
                )


class RealSlimeDeepEP2NodeActor(TrainRayActor):
    """Real unmodified `THUDM/slime` TrainRayActor exercising VComm NCCL(P2P+RDMA) + Real DeepEP + GRPO."""

    def __init__(self, world_size: int, rank: int, master_addr: str | None, master_port: int | None):
        _sanitize_local_network_env(rank)
        os.environ.setdefault("NCCL_MULTI_RANK_GPU_ENABLE", "1")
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
        if int(os.environ.get("RANK", "0")) == 0:
            print(
                f"  [Init 1/6] Registering default PG (IF={os.environ.get('NCCL_SOCKET_IFNAME')}, "
                f"HCA={os.environ.get('NCCL_IB_HCA')}, GID={os.environ.get('NCCL_IB_GID_INDEX')}) ...",
                flush=True,
            )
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

        ws = dist.get_world_size()
        rk = dist.get_rank()
        gpn = int(args.num_gpus_per_node)
        num_nodes = max(1, ws // max(1, gpn))

        # Resolve DeepEP backend:
        # DeepEP V1 Normal mode (`v1_hybrid`) asserts `num_ranks > 8` and `gpn == 8` when `num_rdma_bytes > 0`.
        # On 2x8 H20 (`ws=16, gpn=8`), `auto` selects `v1_hybrid`; on `<8` GPUs/node multi-node setups, `auto` selects `elastic`!
        req_backend = str(args.deepep_backend)
        if req_backend == "auto":
            smem_optin = int(
                getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "shared_memory_per_block_optin", 0)
            )
            v1_hybrid_valid = (
                hasattr(deep_ep, "Buffer")
                and smem_optin >= 196608
                and (num_nodes == 1 or (ws > 8 and gpn == 8 and ws % 8 == 0))
            )
            if v1_hybrid_valid:
                self.backend_mode = "v1_hybrid"
            elif hasattr(deep_ep, "ElasticBuffer"):
                self.backend_mode = "elastic"
            else:
                self.backend_mode = "v1_ll"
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
        self.model_arch = str(getattr(args, "model_arch", "qwen3_30b_a3b"))
        self.rollout_tp = int(getattr(args, "rollout_tp", 4 if self.model_arch == "qwen3_5_122b_a10b" else 1))

        # 1. Create orthogonal NCCL ProcessGroups (WORLD + TP[P2P] + PP[RDMA] + DP + EP)
        req_train_tp = int(getattr(args, "train_tp", 0))
        if req_train_tp <= 0:
            req_train_tp = 2 if self.model_arch == "qwen3_5_122b_a10b" else 4
        if rk == 0:
            print(f"  [Init 2/6] Building & warming up 6 orthogonal NCCL groups (ws={ws}, TP={req_train_tp}) ...", flush=True)
        ortho = _build_orthogonal_groups(rk, ws, gpn, tp_size_override=req_train_tp)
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
        if rk == 0:
            print(
                f"  [Init 3/6] Initializing DeepEP ({self.backend_mode}, NVL={args.nvl_mb}MB, RDMA={args.rdma_mb}MB) ...",
                flush=True,
            )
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
            # DeepEP V1 Normal mode (`low_latency_mode=False`) asserts `num_nvl_bytes/num_rdma_bytes <= INT_MAX` (2047 MiB)
            max_v1_normal_b = 2040 * 1024 * 1024
            num_nvl_bytes = min(max_v1_normal_b, ((int(args.nvl_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b)
            num_rdma_bytes = (
                min(max_v1_normal_b, ((int(args.rdma_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b)
                if num_nodes > 1
                else 0
            )
            self.ep_buf = deep_ep.Buffer(
                self.ep_group,
                num_nvl_bytes=num_nvl_bytes,
                num_rdma_bytes=num_rdma_bytes,
                low_latency_mode=False,
                explicitly_destroy=True,
            )
        else:
            # v1_ll: Low-latency mode with NVSHMEM IBGDA RDMA (+ NVLink when gpn == 8 or single-node)
            os.environ.setdefault("NVSHMEM_QP_DEPTH", str(max(1024, (self.max_tokens + 1) * 4)))
            rdma_hint = deep_ep.Buffer.get_low_latency_rdma_size_hint(
                self.max_tokens, int(args.hidden_size), ws, self.num_experts
            )
            allow_nvl = (num_nodes == 1) or (gpn == 8 and ws % 8 == 0)
            num_nvl_bytes = (
                ((int(args.nvl_mb) * 1024 * 1024 + align_b - 1) // align_b) * align_b if allow_nvl else 0
            )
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

        # Prime cuBLAS/cuBLASLt, cuDNN depthwise conv1d, batched TRSM & SDPA workspaces OUTSIDE
        # torch_memory_saver so Rollout GEMMs/DeltaNet kernels never dereference a TMS-paused workspace!
        with _tms_ctx(self.use_tms), torch.no_grad():
            _pa = torch.ones((16, int(args.hidden_size)), dtype=torch.bfloat16, device=self.device)
            _pb = torch.ones((16384, int(args.hidden_size)), dtype=torch.bfloat16, device=self.device)
            _pc = F.linear(_pa, _pb)
            _pq = torch.ones((1, 4, 1, int(args.head_dim)), dtype=torch.bfloat16, device=self.device)
            _pk = torch.ones((1, 4, 64, int(args.head_dim)), dtype=torch.bfloat16, device=self.device)
            _po = F.scaled_dot_product_attention(_pq, _pk, _pk)
            _cx = torch.ones((1, 64, 64), dtype=torch.bfloat16, device=self.device)
            _cw = torch.ones((64, 1, 4), dtype=torch.bfloat16, device=self.device)
            _co = F.conv1d(_cx, _cw, padding=3, groups=64)
            _te = torch.eye(64, dtype=torch.float32, device=self.device).unsqueeze(0).expand(4, 64, 64).contiguous()
            _to = torch.linalg.solve_triangular(_te, _te, upper=False, unitriangular=True)
            _mf = torch.matmul(
                torch.ones((2, 4, 1, 128), dtype=torch.float32, device=self.device),
                torch.ones((2, 4, 128, 128), dtype=torch.float32, device=self.device),
            )
            torch.cuda.synchronize(self.device)
            del _pa, _pb, _pc, _pq, _pk, _po, _cx, _cw, _co, _te, _to, _mf
            torch.cuda.empty_cache()

        # 3. Build Exact Official Zero-Weight Policy Actor directly on GPU (0 GB CPU RAM spike!)
        if rk == 0:
            print(f"  [Init 4/6] Building {self.model_arch} + Optimizer directly on GPU ...", flush=True)
        self.tp_size = dist.get_world_size(group=self.tp_group) if self.tp_group is not None else 1
        self.tp_rank = dist.get_rank(group=self.tp_group) if self.tp_group is not None else 0
        self.dp_size = dist.get_world_size(group=self.dp_group) if self.dp_group is not None else 1
        self.dp_rank = rk // max(1, self.tp_size)
        self.vocab_size = int(args.vocab_size)
        self.qwen3_5_cfg: Optional[Dict[str, Any]] = None
        self.use_dist_fp32_opt = False

        if self.model_arch == "qwen3_5_122b_a10b":
            for _mp in (str(REPO_ROOT / "benchmarks" / "h20_32gpu"), "/opt/vcomm/benchmarks/h20_32gpu"):
                if os.path.isdir(_mp) and _mp not in sys.path:
                    sys.path.insert(0, _mp)
            from qwen3_5_122b_a10b import (
                DistributedMixedPrecisionFP32AdamW,
                QWEN3_5_122B_A10B_CONFIG,
                QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS,
                QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS,
                Qwen3_5Moe122BA10BActor,
            )

            self.qwen3_5_cfg = dict(QWEN3_5_122B_A10B_CONFIG)
            self.qwen3_5_cfg["num_experts"] = self.num_experts
            self.qwen3_5_cfg["num_hidden_layers"] = int(args.num_moe_layers)
            self.qwen3_5_cfg["hidden_size"] = int(args.hidden_size)
            self.qwen3_5_cfg["num_attention_heads"] = int(args.num_attention_heads)
            self.qwen3_5_cfg["num_key_value_heads"] = int(args.num_key_value_heads)
            self.qwen3_5_cfg["head_dim"] = int(args.head_dim)
            self.qwen3_5_cfg["moe_intermediate_size"] = int(args.intermediate_size)
            self.qwen3_5_cfg["shared_expert_intermediate_size"] = int(args.intermediate_size)
            self.qwen3_5_cfg["num_experts_per_tok"] = int(args.num_topk)
            self.qwen3_5_cfg["vocab_size"] = self.vocab_size

            with torch.device(self.device):
                self.model = Qwen3_5Moe122BA10BActor(
                    backend_mode=self.backend_mode,
                    max_tokens_per_rank=self.max_tokens,
                    ep_buffer=self.ep_buf,
                    ep_rank=rk,
                    ep_size=ws,
                    tp_group=self.tp_group,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    num_sms=int(args.num_sms),
                    cfg=self.qwen3_5_cfg,
                    selective_recompute=bool(getattr(args, "selective_recompute", True)),
                )
                self.model.init_weights_fast_gpu(rk)

            self.local_params, self.global_total_params, self.global_active_params = self.model.count_exact_global_params()
            is_exact_122b = (
                int(args.num_moe_layers) == 48
                and int(args.hidden_size) == 3072
                and int(args.intermediate_size) == 1024
                and self.num_experts == 256
                and int(args.num_topk) == 8
                and int(args.num_attention_heads) == 32
                and int(args.num_key_value_heads) == 2
                and int(args.head_dim) == 256
                and self.vocab_size == 248320
            )
            if is_exact_122b:
                assert self.global_total_params == QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS, (
                    f"Qwen3.5-122B-A10B total param mismatch: got {self.global_total_params}, "
                    f"expected {QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS}"
                )
                assert self.global_active_params == QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS, (
                    f"Qwen3.5-122B-A10B active param mismatch: got {self.global_active_params}, "
                    f"expected {QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS}"
                )

            _, total_hbm_b = torch.cuda.mem_get_info(self.device)
            self.total_gpu_hbm_mb = total_hbm_b / (1024.0 * 1024.0)
            torch.cuda.synchronize(self.device)
            self.after_model_hbm_mb = gpu_used_mb()
            total_hbm_gib = total_hbm_b / float(1024 ** 3)
            # Estimate Megatron Distributed FP32 Optimizer HBM (`experts` local + `non-experts` / DP)
            est_exp_params = sum(p.numel() for n, p in self.model.named_parameters() if ".mlp.experts." in n)
            est_nonexp_params = self.local_params - est_exp_params
            est_opt_params = est_exp_params + (est_nonexp_params // max(1, self.dp_size))
            est_wt_gib = (self.local_params * 2.0) / float(1024 ** 3)
            est_dist_fp32_gib = (est_opt_params * 12.0) / float(1024 ** 3)
            cur_comm_gib = self.after_deepep_hbm_mb / 1024.0
            # Require safe peak headroom (weights + grads + dist FP32 opt + comm + 8 GiB margin < total HBM)
            can_fit_dist_fp32 = (cur_comm_gib + est_wt_gib * 2.0 + est_dist_fp32_gib + 8.0) < total_hbm_gib

            self.use_fp32_opt = bool(getattr(args, "mixed_precision_fp32", True) and can_fit_dist_fp32)
            if self.use_fp32_opt:
                self.use_dist_fp32_opt = True
                # Keep GPU Ref Policy when HBM >= 120 GiB (H20-141GB); on H20-96GB use Slime `--offload-ref` style
                if (cur_comm_gib + est_wt_gib * 3.0 + est_dist_fp32_gib + 10.0) < total_hbm_gib:
                    self.ref_policy_weights = torch.empty((self.local_params,), dtype=torch.bfloat16, device=self.device)
                    self.ref_policy_weights.fill_(0.01)
                else:
                    self.ref_policy_weights = None
                self.optimizer = DistributedMixedPrecisionFP32AdamW(
                    self.model.named_parameters(),
                    dp_group=self.dp_group,
                    tp_group=self.tp_group,
                    lr=2e-4,
                    weight_decay=0.01,
                )
            else:
                if rk == 0:
                    print(
                        f"  [INFO] Qwen3.5-122B-A10B on {ws} GPUs ({total_hbm_gib:.1f} GiB/GPU): "
                        f"est Dist-FP32 peak={cur_comm_gib + est_wt_gib * 2.0 + est_dist_fp32_gib:.1f} GiB; "
                        f"using BF16 AdamW so 16-GPU runs fit cleanly (32 GPUs uses full Dist-FP32 Master+AdamW).",
                        flush=True,
                    )
                self.ref_policy_weights = None
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, weight_decay=0.01, foreach=False)
        else:
            with torch.device(self.device):
                self.model = Qwen3Moe30BA3BActor(
                    backend_mode=self.backend_mode,
                    vocab_size=self.vocab_size,
                    hidden_size=int(args.hidden_size),
                    moe_intermediate_size=int(args.intermediate_size),
                    num_layers=int(args.num_moe_layers),
                    num_attention_heads=int(args.num_attention_heads),
                    num_key_value_heads=int(args.num_key_value_heads),
                    head_dim=int(args.head_dim),
                    num_experts=self.num_experts,
                    num_topk=int(args.num_topk),
                    max_tokens_per_rank=self.max_tokens,
                    ep_buffer=self.ep_buf,
                    ep_rank=rk,
                    ep_size=ws,
                    tp_group=self.tp_group,
                    tp_rank=self.tp_rank,
                    tp_size=self.tp_size,
                    rms_norm_eps=1e-6,
                    rope_theta=1_000_000.0,
                    num_sms=int(args.num_sms),
                )
                self.model.init_weights_fast_gpu(rk)

            self.local_params, self.global_total_params, self.global_active_params = self.model.count_exact_global_params()
            is_exact_30b_a3b = (
                int(args.num_moe_layers) == 48
                and int(args.hidden_size) == 2048
                and int(args.intermediate_size) == 768
                and self.num_experts == 128
                and int(args.num_topk) == 8
                and int(args.num_attention_heads) == 32
                and int(args.num_key_value_heads) == 4
                and int(args.head_dim) == 128
                and self.vocab_size == 151936
            )
            if is_exact_30b_a3b:
                assert self.global_total_params == QWEN3_30B_A3B_EXACT_TOTAL_PARAMS, (
                    f"Qwen3-30B-A3B total param mismatch: got {self.global_total_params}, "
                    f"expected {QWEN3_30B_A3B_EXACT_TOTAL_PARAMS}"
                )
                assert self.global_active_params == QWEN3_30B_A3B_EXACT_ACTIVE_PARAMS, (
                    f"Qwen3-30B-A3B active param mismatch: got {self.global_active_params}, "
                    f"expected {QWEN3_30B_A3B_EXACT_ACTIVE_PARAMS}"
                )

            _, total_hbm_b = torch.cuda.mem_get_info(self.device)
            self.total_gpu_hbm_mb = total_hbm_b / (1024.0 * 1024.0)
            torch.cuda.synchronize(self.device)
            self.after_model_hbm_mb = gpu_used_mb()
            self.use_fp32_opt = bool(getattr(args, "mixed_precision_fp32", True) and self.use_tms)
            if self.use_fp32_opt:
                # Real Megatron/Slime GRPO training memory: BF16 Ref Policy (4.11 GiB) + FP32 Master (8.22 GiB) + FP32 AdamW (16.44 GiB)
                self.ref_policy_weights = torch.empty((self.local_params,), dtype=torch.bfloat16, device=self.device)
                self.ref_policy_weights.fill_(0.01)
                self.optimizer = MixedPrecisionFP32AdamW(self.model.parameters(), lr=2e-4, weight_decay=0.01)
            else:
                self.ref_policy_weights = None
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, weight_decay=0.01, foreach=False)

        torch.cuda.synchronize(self.device)
        self.after_opt_hbm_mb = gpu_used_mb()

        # Synchronized seed per DP group so all TP ranks process identical input sequences!
        if rk == 0:
            print(f"  [Init 5/6] Running warmup Forward+Backward+Opt step (HBM={self.after_opt_hbm_mb/1024:.1f} GiB) ...", flush=True)
        g_tok = torch.Generator(device=self.device)
        g_tok.manual_seed(12345 + self.dp_rank)
        init_tokens = torch.randint(
            0, self.vocab_size, (int(args.batch_size), int(args.seq_len)), generator=g_tok, device=self.device
        )
        logits0, aux0 = self.model(init_tokens)
        loss0 = logits0.float().pow(2).mean() + 0.01 * aux0
        loss0.backward()
        del init_tokens, logits0, aux0, loss0
        torch.cuda.empty_cache()
        if self.use_dist_fp32_opt:
            expert_grad_norm = float(self.optimizer.step(max_grad_norm=1.0))
            assert expert_grad_norm > 0.0, f"Expert gradients through real DeepEP ({self.backend_mode}) were zero!"
        else:
            expert_grad_norm = 0.0
            for name, p in self.model.named_parameters():
                if p.grad is not None:
                    if ".mlp.experts." not in name:
                        if self.tp_group is not None and any(
                            k in name for k in (".q_norm.", ".k_norm.", ".linear_attn.norm.")
                        ):
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.tp_group)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
                    else:
                        expert_grad_norm += float(p.grad.float().norm().item())
            assert expert_grad_norm > 0.0, f"Expert gradients through real DeepEP ({self.backend_mode}) were zero!"
            if self.use_fp32_opt:
                self.optimizer.step(max_grad_norm=1.0)
            else:
                self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # Re-record after first optimizer.step() so lazy AdamW exp_avg/exp_avg_sq states are attributed
        # to `optimizer_and_ref_mb` instead of inflating `cuda_graph_static_mb`.
        self.after_opt_hbm_mb = gpu_used_mb()

        self.cpu_offloader = None if self.use_tms else CPUStateOffloader(self.model, self.optimizer)

        # 4. Pre-capture a Joint CUDA Graph spanning BOTH Real DeepEP AND NCCL (TP P2P + PP/DP RDMA)
        if rk == 0:
            print("  [Init 6/6] Capturing Joint DeepEP + NCCL CUDA Graph ...", flush=True)
        with _tms_ctx(self.use_tms):
            self.static_x = torch.randn((self.max_tokens, int(args.hidden_size)), dtype=torch.bfloat16, device=self.device)
            static_topk_idx = torch.randint(0, self.num_experts, (self.max_tokens, int(args.num_topk)), dtype=torch.int64, device=self.device)
            stride_e = max(1, self.num_experts // int(args.num_topk))
            for k in range(1, int(args.num_topk)):
                static_topk_idx[:, k] = (static_topk_idx[:, 0] + k * stride_e) % self.num_experts
            static_topk_w = torch.softmax(
                torch.randn((self.max_tokens, int(args.num_topk)), dtype=torch.float32, device=self.device), dim=-1
            ).contiguous()
            self.static_out = torch.empty_like(self.static_x)

            self.moe_layer0: Any = self.model.layers[0].mlp
            self.graph_experts = nn.ModuleList(
                [
                    Qwen3MoeMLP(int(args.hidden_size), int(args.intermediate_size)).to(self.device)
                    for _ in range(self.moe_layer0.num_local_experts)
                ]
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
            if self.model_arch == "qwen3_5_122b_a10b":
                arch_desc = (
                    f"Exact Qwen3.5-122B-A10B (48L Hybrid 3:1 = 36x GatedDeltaNet[16QK/64V d=128 k=4] + "
                    f"12x GatedAttn[{args.num_attention_heads}Q/{args.num_key_value_heads}KV hd={args.head_dim} "
                    f"QK-Norm+PartialRoPE0.25], H={args.hidden_size}, "
                    f"{self.num_experts}E Top-{args.num_topk}+1Shared inter={args.intermediate_size}, V={self.vocab_size} untied)"
                )
                opt_desc = (
                    f"Dist-FP32 Master+AdamW (DP{self.dp_size} sharded"
                    f"{'+Ref' if self.ref_policy_weights is not None else ', Ref-CPU-Offload'})"
                    if self.use_dist_fp32_opt
                    else "BF16 AdamW"
                )
            else:
                arch_desc = (
                    f"Exact Qwen3-30B-A3B ({args.num_moe_layers}L, H={args.hidden_size}, "
                    f"{args.num_attention_heads}Q/{args.num_key_value_heads}KV hd={args.head_dim} QK-Norm+RoPE(1e6), "
                    f"{self.num_experts}E Top-{args.num_topk} moe_inter={args.intermediate_size}, V={self.vocab_size} untied)"
                )
                opt_desc = "FP32 Master+AdamW+Ref" if self.use_fp32_opt else "BF16 AdamW"
            pp_sz_lbl = dist.get_world_size(group=self.pp_group) if self.pp_group is not None else 1
            roll_wt_gib = (self.global_total_params * 2.0 / float(max(1, self.rollout_tp))) / float(1024 ** 3)
            print(
                f"\n================================================================================\n"
                f"=== [Real THUDM/slime + Real DeepEP ({self.backend_mode}) + VComm Full-Stack RL] ===\n"
                f"  World Size       : {ws} GPUs ({ws // gpn} nodes x {gpn} GPUs/node)\n"
                f"  Model Arch       : {arch_desc}\n"
                f"  Exact Param Count: Total={self.global_total_params / 1e9:.2f}B ({self.global_total_params:,}) | "
                f"Active={self.global_active_params / 1e9:.2f}B/tok ({self.global_active_params:,}) | "
                f"Local/GPU={self.local_params / 1e9:.2f}B\n"
                f"  Asymmetric Setup : Train TP={self.tp_size}+EP={ws}+DP={self.dp_size} ({opt_desc}) <-> "
                f"Rollout TP={self.rollout_tp} ({roll_wt_gib:.2f} GiB wt/GPU, util={args.rollout_gpu_util:.2f}, ctx={args.rollout_ctx_len})\n"
                f"  Weight Offloader : {'torch_memory_saver (TMS)' if self.use_tms else 'Pinned-CPU Offloader'}\n"
                f"  NCCL Groups      : WORLD({ws}) + TP({self.tp_size}, NVLink P2P) + PP({pp_sz_lbl}, RDMA) + DP({self.dp_size}) + EP({ws}) + WeightSync(excluded)\n"
                f"  CUDA Graph Mode  : {self.graph_mode}\n"
                f"  HBM Breakdown    : Base={self.baseline_hbm_mb:.1f} MB -> +NCCL={self.after_nccl_hbm_mb:.1f} MB"
                f" -> +DeepEP={self.after_deepep_hbm_mb:.1f} MB -> +Weights={self.after_model_hbm_mb:.1f} MB"
                f" -> +Opt/Ref={self.after_opt_hbm_mb:.1f} MB -> +Graph={self.active_full_hbm_mb:.1f} MB\n"
                f"  VComm-NCCL Stats : {json.dumps(self.nccl_stats_init)}\n"
                f"  VComm-DeepEP     : {json.dumps(self.ep_stats_init)}\n"
                f"================================================================================\n",
                flush=True,
            )

        # Follow exact `MegatronTrainRayActor.init()` convention: sleep at end of init!
        self.sleep()
        return 0

    def get_init_summary(self) -> Dict[str, Any]:
        """Return complete initialization HBM waterfall, exact param counts, and VComm stats."""
        nccl_mb = max(0.0, self.after_nccl_hbm_mb - self.baseline_hbm_mb)
        deepep_mb = max(0.0, self.after_deepep_hbm_mb - self.after_nccl_hbm_mb)
        model_wt_mb = max(0.0, self.after_model_hbm_mb - self.after_deepep_hbm_mb)
        opt_ref_mb = max(0.0, self.after_opt_hbm_mb - self.after_model_hbm_mb)
        graph_mb = max(0.0, self.active_full_hbm_mb - self.after_opt_hbm_mb)
        return {
            "gpu_name": torch.cuda.get_device_name(self.device),
            "total_gpu_hbm_mb": self.total_gpu_hbm_mb,
            "model_arch": self.model_arch,
            "backend_mode": self.backend_mode,
            "graph_mode": self.graph_mode,
            "use_tms": self.use_tms,
            "use_fp32_opt": self.use_fp32_opt,
            "use_dist_fp32_opt": self.use_dist_fp32_opt,
            "has_gpu_ref_policy": self.ref_policy_weights is not None,
            "tp_size": self.tp_size,
            "dp_size": self.dp_size,
            "ep_size": dist.get_world_size(),
            "pp_size": dist.get_world_size(group=self.pp_group) if self.pp_group is not None else 1,
            "rollout_tp": self.rollout_tp,
            "global_total_params": self.global_total_params,
            "global_active_params": self.global_active_params,
            "local_params_per_gpu": self.local_params,
            "hbm_waterfall_mb": {
                "base_cuda_mb": round(self.baseline_hbm_mb, 2),
                "nccl_comms_mb": round(nccl_mb, 2),
                "deepep_buffers_mb": round(deepep_mb, 2),
                "model_weights_bf16_mb": round(model_wt_mb, 2),
                "optimizer_and_ref_mb": round(opt_ref_mb, 2),
                "cuda_graph_static_mb": round(graph_mb, 2),
                "train_resident_total_mb": round(self.active_full_hbm_mb, 2),
                "cumulative_after_nccl_mb": round(self.after_nccl_hbm_mb, 2),
                "cumulative_after_deepep_mb": round(self.after_deepep_hbm_mb, 2),
                "cumulative_after_model_mb": round(self.after_model_hbm_mb, 2),
                "cumulative_after_opt_mb": round(self.after_opt_hbm_mb, 2),
            },
            "vcomm_nccl_stats": self.nccl_stats_init,
            "vcomm_deepep_stats": self.ep_stats_init,
        }

    def sleep(self, tags: Any = None) -> Dict[str, float]:
        clear_memory()
        torch.cuda.synchronize()
        hbm_before = gpu_used_mb()

        # 1. Exact unmodified Slime `destroy_process_groups()` -> VComm suspends DeepEP + all Train NCCL PGs!
        t0 = time.perf_counter()
        destroy_process_groups()
        torch.cuda.synchronize()
        t_vcomm_ms = (time.perf_counter() - t0) * 1e3
        hbm_after_vcomm = gpu_used_mb()

        # 2. Offload Actor weights, Ref Policy & FP32 Master/AdamW states (TMS or Pinned-CPU)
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
            "hbm_after_vcomm_mb": hbm_after_vcomm,
            "hbm_sleep_mb": hbm_sleep,
            "vcomm_reclaimed_mb": max(0.0, hbm_before - hbm_after_vcomm),
            "weight_reclaimed_mb": max(0.0, hbm_after_vcomm - hbm_sleep),
            "reclaimed_total_mb": max(0.0, hbm_before - hbm_sleep),
            "vcomm_offload_ms": t_vcomm_ms,
            "weight_offload_ms": t_wt_ms,
        }
        return self._last_sleep

    def _onload_weights(self) -> None:
        if self.use_tms:
            from torch_memory_saver import torch_memory_saver
            torch_memory_saver.resume()
        else:
            assert self.cpu_offloader is not None
            self.cpu_offloader.onload_to_gpu(self.device)

    def wake_up(self, tags: Any = None) -> Dict[str, float]:
        # Overlapped onload (default):
        #  - CPU-offloader path: enqueue ONE contiguous H2D DMA on a dedicated non-blocking stream
        #    (`_wt_stream`, ~10 ms CPU, zero cross-rank skew), immediately run `reload_process_groups()`
        #    (NCCL + DeepEP VMM remap, NIC UMR, parallel UDS FD import, 1 TCPStore barrier) concurrently
        #    while the PCIe Copy Engine transfers weights, then sync `_wt_stream`.
        #  - TMS path: run `reload_process_groups()` on a helper thread concurrently with `tms.resume()`.
        # Disable with VCOMM_OVERLAP_ONLOAD=0.
        overlap = os.environ.get("VCOMM_OVERLAP_ONLOAD", "1") == "1"
        clear_memory()
        t_wall0 = time.perf_counter()

        if not hasattr(self, "_wt_onload_stream") or self._wt_onload_stream is None:
            self._wt_onload_stream = torch.cuda.Stream(device=self.device)

        if overlap and not self.use_tms:
            assert self.cpu_offloader is not None
            wt_evs = self.cpu_offloader.begin_onload_async(self.device, self._wt_onload_stream)
            tc0 = time.perf_counter()
            reload_process_groups()
            t_vcomm_ms = (time.perf_counter() - tc0) * 1e3
            t_wt_ms = self.cpu_offloader.finish_onload(self.device, self._wt_onload_stream, wt_evs)
            torch.cuda.synchronize(self.device)
        elif overlap and self.use_tms:
            comm_box: Dict[str, Any] = {}

            def _comm_resume() -> None:
                tc0 = time.perf_counter()
                try:
                    torch.cuda.set_device(self.device)
                    reload_process_groups()
                except BaseException as exc:
                    comm_box["err"] = exc
                comm_box["ms"] = (time.perf_counter() - tc0) * 1e3

            th = threading.Thread(target=_comm_resume, name="vcomm-onload", daemon=True)
            th.start()
            tw0 = time.perf_counter()
            self._onload_weights()
            torch.cuda.synchronize(self.device)
            t_wt_ms = (time.perf_counter() - tw0) * 1e3
            th.join()
            if "err" in comm_box:
                raise comm_box["err"]
            t_vcomm_ms = float(comm_box.get("ms", 0.0))
        else:
            tw0 = time.perf_counter()
            self._onload_weights()
            torch.cuda.synchronize(self.device)
            t_wt_ms = (time.perf_counter() - tw0) * 1e3
            tc0 = time.perf_counter()
            reload_process_groups()
            torch.cuda.synchronize(self.device)
            t_vcomm_ms = (time.perf_counter() - tc0) * 1e3
        t_wall_ms = (time.perf_counter() - t_wall0) * 1e3

        # Per-phase breakdown of the VComm resume (NCCL batch resume, DeepEP local remap / barrier / peer import)
        brk: Dict[str, float] = {}
        try:
            last = vcomm.slime_integration.get_last_comm_lifecycle().get("resume") or {}
            for k in ("nccl_ms", "ep_ms", "ep_local_ms", "ep_barrier1_ms", "ep_peers_ms", "ep_barrier2_ms"):
                brk[f"onload_{k}"] = float(last.get(k, 0.0))
        except Exception:
            pass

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
            "wake_wall_ms": t_wall_ms,
            "onload_overlap_saved_ms": max(0.0, t_vcomm_ms + t_wt_ms - t_wall_ms),
            "onload_overlap": 1.0 if overlap else 0.0,
            **brk,
            "hbm_awake_mb": gpu_used_mb(),
            "va_invariant": 1.0 if va_ok else 0.0,
        }
        return self._last_wake

    def train(self, rollout_id: int, rollout_data_ref: Any = None, *extra_args: Any, **extra_kwargs: Any) -> Dict[str, Any]:
        torch.cuda.synchronize(self.device)
        t_step_start = time.perf_counter()

        # 1. Asymmetric Colocated Rollout Phase WHILE Train Actor is ASLEEP!
        t_roll0 = time.perf_counter()
        with _tms_ctx(self.use_tms), torch.no_grad():
            if self.model_arch == "qwen3_5_122b_a10b":
                from qwen3_5_122b_a10b import run_qwen3_5_122b_rollout_kv_benchmark

                assert self.qwen3_5_cfg is not None
                rollout_info = run_qwen3_5_122b_rollout_kv_benchmark(
                    device=self.device,
                    global_total_params=self.global_total_params,
                    cfg=self.qwen3_5_cfg,
                    rollout_tp=self.rollout_tp,
                    rollout_gpu_util=float(self.args.rollout_gpu_util),
                    rollout_runtime_mb=int(self.args.rollout_runtime_mb),
                    ctx_len=int(self.args.rollout_ctx_len),
                    vcomm_reclaimed_mb=float(self._last_sleep.get("vcomm_reclaimed_mb", 0.0)),
                    trajectories_per_gpu=int(getattr(self.args, "trajectories_per_gpu", 32)),
                    mem_accounting=str(getattr(self.args, "rollout_mem_accounting", "sglang")),
                    oom_swap_penalty=float(getattr(self.args, "oom_swap_penalty", 1.80)),
                    capacity_waves=int(getattr(self.args, "capacity_waves", 4)),
                )
            else:
                rollout_info = run_tp1_rollout_kv_benchmark(
                    device=self.device,
                    global_total_params=self.global_total_params,
                    num_layers=int(self.args.num_moe_layers),
                    num_heads=int(self.args.num_attention_heads),
                    num_kv_heads=int(self.args.num_key_value_heads),
                    head_dim=int(self.args.head_dim),
                    hidden_size=int(self.args.hidden_size),
                    moe_inter=int(self.args.intermediate_size),
                    num_experts=self.num_experts,
                    num_topk=int(self.args.num_topk),
                    rollout_gpu_util=float(self.args.rollout_gpu_util),
                    rollout_runtime_mb=int(self.args.rollout_runtime_mb),
                    ctx_len=int(self.args.rollout_ctx_len),
                    vcomm_reclaimed_mb=float(self._last_sleep.get("vcomm_reclaimed_mb", 0.0)),
                    trajectories_per_gpu=int(getattr(self.args, "trajectories_per_gpu", 32)),
                    mem_accounting=str(getattr(self.args, "rollout_mem_accounting", "sglang")),
                    oom_swap_penalty=float(getattr(self.args, "oom_swap_penalty", 1.80)),
                    capacity_waves=int(getattr(self.args, "capacity_waves", 4)),
                )
        torch.cuda.synchronize(self.device)
        t_rollout_bench_ms = (time.perf_counter() - t_roll0) * 1e3
        # Align all ranks on CPU (0 B GPU HBM) after the standalone per-GPU rollout benchmark, matching
        # real Slime where `ray.get(rollout)` completes before `wake_up()` is issued across actors;
        # otherwise 500-900 ms of rollout-bench variance across ranks gets billed to `onload_nccl_ms`.
        try:
            dist.barrier(group=get_gloo_group())
        except Exception:
            pass

        # 2. Wake up Slime Actor via VComm
        wake_info = self.wake_up()

        # 3. Verify pre-captured CUDA Graph replay (ZERO re-capture!) + cross-node PP RDMA + DeepEP live parity
        t_gv0 = time.perf_counter()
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
        torch.cuda.synchronize(self.device)
        t_graph_verify_ms = (time.perf_counter() - t_gv0) * 1e3
        assert graph_err == 0.0, f"Slime Step {rollout_id}: CUDA Graph replay mismatch={graph_err}!"

        # 4. Run 2 inner GRPO policy optimization steps through EXACT Policy Actor (DeepEP + TP + DP + AdamW)!
        g_tok = torch.Generator(device=self.device)
        g_tok.manual_seed(2026 + rollout_id * 100 + self.dp_rank)
        tokens = torch.randint(
            0, self.vocab_size, (int(self.args.batch_size), int(self.args.seq_len)), generator=g_tok, device=self.device
        )
        v_start = self.model.lm_head.vocab_start
        v_end = self.model.lm_head.vocab_end
        t_ref0 = time.perf_counter()
        with torch.no_grad():
            ref_logits, _ = self.model(tokens)
            old_logp = vocab_parallel_action_logprobs(ref_logits, tokens, self.tp_group, v_start, v_end).detach()
            del ref_logits
            advantages = torch.ones((int(self.args.batch_size),), dtype=torch.float32, device=self.device)
        torch.cuda.synchronize(self.device)
        t_ref_logp_ms = (time.perf_counter() - t_ref0) * 1e3

        step_losses: List[float] = []
        t_train_fwd_ms = 0.0
        t_train_bwd_ms = 0.0
        t_train_opt_ms = 0.0
        train_peak_hbm_mb = gpu_used_mb()
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize(self.device)
            tf0 = time.perf_counter()
            logits, aux_loss = self.model(tokens)
            pg_loss = compute_grpo_loss(logits, tokens, old_logp, advantages, self.tp_group, v_start, v_end)
            val = float(pg_loss.detach().item())
            total_loss = pg_loss + 0.002 * aux_loss
            torch.cuda.synchronize(self.device)
            t_train_fwd_ms += (time.perf_counter() - tf0) * 1e3

            tb0 = time.perf_counter()
            total_loss.backward()
            torch.cuda.synchronize(self.device)
            t_train_bwd_ms += (time.perf_counter() - tb0) * 1e3
            train_peak_hbm_mb = max(train_peak_hbm_mb, gpu_used_mb())
            del logits, aux_loss, pg_loss, total_loss

            to0 = time.perf_counter()
            if self.use_dist_fp32_opt:
                self.optimizer.step(max_grad_norm=1.0)
            else:
                for name, p in self.model.named_parameters():
                    if p.grad is not None and ".mlp.experts." not in name:
                        if self.tp_group is not None and any(
                            k in name for k in (".q_norm.", ".k_norm.", ".linear_attn.norm.")
                        ):
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.tp_group)
                        dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
                if self.use_fp32_opt:
                    self.optimizer.step(max_grad_norm=1.0)
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
            torch.cuda.synchronize(self.device)
            t_train_opt_ms += (time.perf_counter() - to0) * 1e3
            train_peak_hbm_mb = max(train_peak_hbm_mb, gpu_used_mb())
            assert math.isfinite(val), f"Non-finite GRPO loss {val} at step {rollout_id}!"
            step_losses.append(round(val, 5))

        t_train_total_ms = t_ref_logp_ms + t_train_fwd_ms + t_train_bwd_ms + t_train_opt_ms
        del tokens, old_logp, advantages
        torch.cuda.empty_cache()

        # 5. Sleep Actor back to Rollout state via Slime `destroy_process_groups()`
        sleep_info = self.sleep()
        t_step_wall_ms = (time.perf_counter() - t_step_start) * 1e3
        return {
            "rollout_id": rollout_id,
            "graph_err": graph_err,
            "grpo_losses": step_losses,
            "train_peak_hbm_mb": train_peak_hbm_mb,
            "t_rollout_bench_ms": t_rollout_bench_ms,
            "t_graph_verify_ms": t_graph_verify_ms,
            "t_ref_logp_ms": t_ref_logp_ms,
            "t_train_fwd_ms": t_train_fwd_ms,
            "t_train_bwd_ms": t_train_bwd_ms,
            "t_train_opt_ms": t_train_opt_ms,
            "t_train_total_ms": t_train_total_ms,
            "t_step_wall_ms": t_step_wall_ms,
            **rollout_info,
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
    _check_unique_hostnames(pg, world_size)
    return pg, reordered_bundles, reordered_gpu_ids


@ray.remote(num_gpus=1, num_cpus=1)
def _probe_bundle_hostname() -> Tuple[str, str]:
    import socket as _socket

    return ray.util.get_node_ip_address(), _socket.gethostname()


def _check_unique_hostnames(pg: Any, world_size: int) -> None:
    """NVSHMEM (DeepEP V1) groups PEs into nodes purely by gethostname().

    Identical container hostnames on different machines (e.g. all `TENCENT64`)
    make NVSHMEM exchange CUDA VMM handles over local UNIX sockets with remote
    PEs -> `exchange_heap_memory_handle: Fatal IPC Failure`. Fail fast here.
    """
    futs = [
        _probe_bundle_hostname.options(
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=i,
            )
        ).remote()
        for i in range(world_size)
    ]
    host_by_ip: Dict[str, str] = dict(ray.get(futs))
    print(f"=== [Hostname Check] ip->hostname seen by Ray workers: {host_by_ip} ===", flush=True)
    if len(set(host_by_ip.values())) < len(host_by_ip):
        raise RuntimeError(
            "Different nodes report the SAME hostname to Ray workers: "
            f"{host_by_ip}. NVSHMEM/DeepEP V1 would treat them as one node and die with "
            "'exchange_heap_memory_handle: Fatal IPC Failure'. Restart every node via "
            "`bash scripts/h20_32gpu/h20_oneclick.sh master|worker ...` (it LD_PRELOADs "
            "libvcomm_hostname_shim.so with VCOMM_HOSTNAME_OVERRIDE=<host>-<ip>) or give each "
            "container a unique hostname."
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real THUDM/slime + Real DeepEP + VComm Multi-Node Zero-Weight RL E2E")
    parser.add_argument("--ray-address", type=str, default="auto")
    parser.add_argument("--master-ip", type=str, default=os.environ.get("MASTER_IP", ""))
    parser.add_argument("--num-nodes", type=int, default=2)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--deepep-backend", choices=["auto", "elastic", "v1_hybrid", "v1_ll"], default="auto")
    parser.add_argument(
        "--model-arch",
        choices=["qwen3_30b_a3b", "qwen3_5_122b_a10b"],
        default="qwen3_30b_a3b",
        help="Exact zero-weight model architecture: qwen3_30b_a3b (2x8 H20) or qwen3_5_122b_a10b (4x8 H20)",
    )
    parser.add_argument(
        "--profile",
        choices=["auto", "standard", "h20_high_gain"],
        default="auto",
        help="RL workload profile: h20_high_gain uses realistic multi-node H20 DeepEP buffers + Long-CoT GRPO waves",
    )
    # 0 = auto-resolved to exact official HuggingFace dimensions for the selected `--model-arch`
    parser.add_argument("--vocab-size", type=int, default=0)
    parser.add_argument("--num-moe-layers", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=0)
    parser.add_argument("--num-attention-heads", type=int, default=0)
    parser.add_argument("--num-key-value-heads", type=int, default=0)
    parser.add_argument("--head-dim", type=int, default=0)
    parser.add_argument("--intermediate-size", type=int, default=0)
    parser.add_argument("--num-experts", type=int, default=0)
    parser.add_argument("--num-topk", type=int, default=0)
    parser.add_argument("--train-tp", type=int, default=0, help="0 = auto (4 for 30B-A3B, 2 for 122B-A10B)")
    parser.add_argument("--rollout-tp", type=int, default=0, help="0 = auto (1 for 30B-A3B, 4 for 122B-A10B)")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-sms", type=int, default=16)
    parser.add_argument("--nvl-mb", type=int, default=0, help="0 = profile auto (1536 MB on >=16 GPUs, 256 MB otherwise)")
    parser.add_argument("--rdma-mb", type=int, default=0, help="0 = profile auto (3072 MB on >=16 GPUs, 512 MB otherwise)")
    parser.add_argument("--rollout-kv-mb", type=int, default=8192)
    parser.add_argument(
        "--rollout-gpu-util",
        type=float,
        default=0.70,
        help=(
            "Colocated SGLang static memory fraction (weights+KV <= util*HBM, leaving (1-util)*HBM for the 15.9 GB "
            "CUDA-graph/MoE runtime workspace). Default 0.70 enters the 32K OOM boundary without VComm while also "
            "reporting a 5-point sweep across 0.70..0.90."
        ),
    )
    parser.add_argument("--rollout-runtime-mb", type=int, default=0, help="0 = profile auto (15872 MB on >=16 GPUs, 14336 MB otherwise)")
    parser.add_argument(
        "--rollout-mem-accounting",
        choices=["sglang", "legacy"],
        default=os.environ.get("VCOMM_ROLLOUT_MEM_ACCOUNTING", "sglang"),
        help=(
            "Headline rollout KV accounting. sglang (default): like SGLang mem_fraction_static, weights+KV <= "
            "util*HBM and the runtime workspace (CUDA graphs/activations) lives in the remaining (1-util) slice. "
            "legacy: runtime is ALSO charged inside util*HBM (old numbers). Both are always reported."
        ),
    )
    parser.add_argument("--rollout-ctx-len", type=int, default=0, help="0 = auto (32768 for both 30B-A3B and 122B-A10B)")
    parser.add_argument("--trajectories-per-gpu", type=int, default=0, help="0 = auto (32 trajectories/GPU)")
    parser.add_argument("--oom-swap-penalty", type=float, default=1.80, help="KV chunk swap/recompute slowdown factor when <1 full sequence fits")
    parser.add_argument("--capacity-waves", type=int, default=4, help="Full waves per iteration in capacity-matched regime (n_traj = W * max_conc)")
    parser.add_argument("--target-trajectories", type=int, default=1536, help="Fixed target trajectories/GPU N for work-normalized wall-clock T(N)")
    parser.add_argument("--no-mixed-precision-fp32", action="store_true")
    parser.add_argument("--no-selective-recompute", action="store_true")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--out-csv", type=str, default="")
    args_cli = parser.parse_args()

    # Resolve exact official architecture defaults for selected `--model-arch`
    if args_cli.model_arch == "qwen3_5_122b_a10b":
        arch_defaults = {
            "vocab_size": 248320,
            "num_moe_layers": 48,
            "hidden_size": 3072,
            "num_attention_heads": 32,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "intermediate_size": 1024,
            "num_experts": 256,
            "num_topk": 8,
            "train_tp": 2,
            "rollout_tp": 4,
            "rollout_ctx_len": 32768,
            "trajectories_per_gpu": 32,
        }
        model_display = "Qwen3.5-122B-A10B"
    else:
        arch_defaults = {
            "vocab_size": 151936,
            "num_moe_layers": 48,
            "hidden_size": 2048,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 768,
            "num_experts": 128,
            "num_topk": 8,
            "train_tp": 4,
            "rollout_tp": 1,
            "rollout_ctx_len": 32768,
            "trajectories_per_gpu": 32,
        }
        model_display = "Qwen3-30B-A3B"
    for k, dv in arch_defaults.items():
        if getattr(args_cli, k) <= 0:
            setattr(args_cli, k, dv)

    from slime.ray.actor_group import RayTrainGroup

    ray.init(address=args_cli.ray_address, ignore_reinit_error=True)
    master_ip = args_cli.master_ip or ray.util.get_node_ip_address()
    world_size = args_cli.num_nodes * args_cli.gpus_per_node

    eff_profile = args_cli.profile
    if eff_profile == "auto":
        eff_profile = "h20_high_gain" if world_size >= 16 else "standard"
    if eff_profile == "h20_high_gain":
        if args_cli.nvl_mb <= 0:
            args_cli.nvl_mb = 2040
        if args_cli.rdma_mb <= 0:
            args_cli.rdma_mb = 2040
        if args_cli.rollout_runtime_mb <= 0:
            args_cli.rollout_runtime_mb = 15872
    else:
        if args_cli.nvl_mb <= 0:
            args_cli.nvl_mb = 256
        if args_cli.rdma_mb <= 0:
            args_cli.rdma_mb = 512
        if args_cli.rollout_runtime_mb <= 0:
            args_cli.rollout_runtime_mb = 14336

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
        "NCCL_NVLS_ENABLE",
        "NCCL_P2P_DISABLE",
        "NCCL_P2P_LEVEL",
        "NCCL_SHM_DISABLE",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_CUMEM_ENABLE",
        "NCCL_DEBUG",
        "NCCL_DEBUG_SUBSYS",
        "NVSHMEM_IB_ENABLE_IBGDA",
        "NVSHMEM_IB_GID_INDEX",
        "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
        "NVSHMEM_HCA_LIST",
        "NVSHMEM_IB_TRAFFIC_CLASS",
        "NVSHMEM_ENABLE_NIC_PE_MAPPING",
        "NVSHMEM_QP_DEPTH",
        "NVSHMEM_DEBUG",
        "NVSHMEM_DEBUG_SUBSYS",
        "CUDA_LAUNCH_BLOCKING",
        "NCCL_MULTI_RANK_GPU_ENABLE",
        "EP_NCCL_ROOT_DIR",
        "EP_SUPPRESS_NCCL_CHECK",
        "NVCC_PREPEND_FLAGS",
        "PATH",
        "LD_LIBRARY_PATH",
        "SLIME_ENABLE_EXPANDABLE_SEGMENTS",
        "PYTORCH_CUDA_ALLOC_CONF",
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
        "VCOMM_OVERLAP_ONLOAD",
        "VCOMM_DEEPEP_RESUME_FINAL_BARRIER",
        "VCOMM_ROLLOUT_MEM_ACCOUNTING",
        "PYTHONDONTWRITEBYTECODE",
    ):
        if k in os.environ and os.environ[k]:
            train_env_vars[k] = os.environ[k]

    if not has_tms:
        train_env_vars.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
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
        model_arch=args_cli.model_arch,
        train_tp=args_cli.train_tp,
        rollout_tp=args_cli.rollout_tp,
        selective_recompute=(not args_cli.no_selective_recompute),
        vocab_size=args_cli.vocab_size,
        num_moe_layers=args_cli.num_moe_layers,
        hidden_size=args_cli.hidden_size,
        num_attention_heads=args_cli.num_attention_heads,
        num_key_value_heads=args_cli.num_key_value_heads,
        head_dim=args_cli.head_dim,
        intermediate_size=args_cli.intermediate_size,
        num_experts=args_cli.num_experts,
        num_topk=args_cli.num_topk,
        batch_size=args_cli.batch_size,
        seq_len=args_cli.seq_len,
        num_sms=args_cli.num_sms,
        nvl_mb=args_cli.nvl_mb,
        rdma_mb=args_cli.rdma_mb,
        rollout_kv_mb=args_cli.rollout_kv_mb,
        rollout_gpu_util=args_cli.rollout_gpu_util,
        rollout_runtime_mb=args_cli.rollout_runtime_mb,
        rollout_mem_accounting=args_cli.rollout_mem_accounting,
        rollout_ctx_len=args_cli.rollout_ctx_len,
        trajectories_per_gpu=args_cli.trajectories_per_gpu,
        oom_swap_penalty=args_cli.oom_swap_penalty,
        capacity_waves=args_cli.capacity_waves,
        mixed_precision_fp32=(not args_cli.no_mixed_precision_fp32),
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

    init_summary: Dict[str, Any] = ray.get(train_group._actor_handlers[0].get_init_summary.remote())
    ctx_k_lbl = f"{args_cli.rollout_ctx_len // 1024}K"
    all_metrics: List[Dict[str, Any]] = []
    try:
        for step in range(1, args_cli.steps + 1):
            step_res = ray.get(train_group.async_train(step, rollout_data_ref=None))
            # Test excluded weight_sync_group broadcast WHILE all Train NCCL + DeepEP buffers are ASLEEP!
            uw_ms = ray.get([a.update_weights.remote() for a in train_group._actor_handlers])[0]
            r0 = step_res[0]
            r0["update_weights_ms"] = uw_ms
            r0["t_step_total_with_sync_ms"] = r0["t_step_wall_ms"] + uw_ms
            all_metrics.append(r0)
            oom_lbl = "(OOM-swap)" if r0.get("rollout_no_vcomm_oom", 0.0) > 0.5 else ""
            print(
                f"  [Slime Step {step}/{args_cli.steps}] "
                f"Offload={r0['vcomm_offload_ms']:.1f}ms (+Wt={r0['weight_offload_ms']:.1f}ms) | "
                f"Onload={r0['vcomm_onload_ms']:.1f}ms (+Wt={r0['weight_onload_ms']:.1f}ms) | "
                f"Train={r0['t_train_total_ms']:.0f}ms (Ref={r0['t_ref_logp_ms']:.0f}/Fwd={r0['t_train_fwd_ms']:.0f}/"
                f"Bwd={r0['t_train_bwd_ms']:.0f}/Opt={r0['t_train_opt_ms']:.0f}) | "
                f"HBM TrainPeak={r0['train_peak_hbm_mb']/1024:.1f}GiB Sleep={r0['hbm_sleep_mb']/1024:.1f}GiB "
                f"(VComm -{r0['vcomm_reclaimed_mb']:.0f} + Wt -{r0['weight_reclaimed_mb']:.0f} MB) | "
                f"RolloutTP{args_cli.rollout_tp} Peak={r0['rollout_peak_mb']/1024:.1f}GiB | "
                f"KV {r0['rollout_kv_no_vcomm_mb']/1024:.2f}->{r0['rollout_kv_with_vcomm_mb']/1024:.2f} GiB "
                f"(+{r0['rollout_kv_gain_pct']:.1f}%, {ctx_k_lbl} seqs {int(r0['rollout_seqs_no_vcomm'])}{oom_lbl}->{int(r0['rollout_seqs_with_vcomm'])}, "
                f"Decode {r0['rollout_tps_no_vcomm']:.0f}->{r0['rollout_tps_with_vcomm']:.0f} tok/s +{r0['rollout_tps_gain_pct']:.1f}%, "
                f"c_wave={r0['rollout_c_wave_ms']:.1f}ms) | "
                f"ExclSync={uw_ms:.1f}ms | GraphErr={r0['graph_err']:.2e} | GRPO={r0['grpo_losses']}",
                flush=True,
            )

        def _avg(key: str) -> float:
            return sum(float(m[key]) for m in all_metrics) / float(len(all_metrics))

        avg_off = _avg("vcomm_offload_ms")
        avg_on = _avg("vcomm_onload_ms")
        avg_wt_off = _avg("weight_offload_ms")
        avg_wt_on = _avg("weight_onload_ms")
        avg_uw = _avg("update_weights_ms")
        avg_vcomm_rec = _avg("vcomm_reclaimed_mb")
        avg_wt_rec = _avg("weight_reclaimed_mb")
        max_rec = max(m["reclaimed_total_mb"] for m in all_metrics)
        max_train_peak_gib = max(m["train_peak_hbm_mb"] for m in all_metrics) / 1024.0
        avg_sleep_gib = _avg("hbm_sleep_mb") / 1024.0
        avg_roll_peak_gib = _avg("rollout_peak_mb") / 1024.0
        avg_kv_no = _avg("rollout_kv_no_vcomm_mb") / 1024.0
        avg_kv_yes = _avg("rollout_kv_with_vcomm_mb") / 1024.0
        avg_kv_gain = _avg("rollout_kv_gain_pct")
        avg_seq_no = _avg("rollout_seqs_no_vcomm")
        avg_seq_yes = _avg("rollout_seqs_with_vcomm")
        avg_oom_no = _avg("rollout_no_vcomm_oom")
        avg_tps_no = _avg("rollout_tps_no_vcomm")
        avg_tps_yes = _avg("rollout_tps_with_vcomm")
        avg_tps_gain = _avg("rollout_tps_gain_pct")
        avg_waves_no = _avg("rollout_waves_no_vcomm")
        avg_waves_yes = _avg("rollout_waves_with_vcomm")
        avg_wave_s_no = _avg("rollout_wave_s_no_vcomm")
        avg_wave_s_yes = _avg("rollout_wave_s_with_vcomm")
        avg_wave_sp = _avg("rollout_wave_speedup_x")
        avg_c_wave_ms = _avg("rollout_c_wave_ms")
        avg_c_wave_w2_ms = _avg("rollout_c_wave_w2_ms")
        avg_c_wave_w4_ms = _avg("rollout_c_wave_w4_ms")
        avg_c_wave_w6_ms = _avg("rollout_c_wave_w6_ms")
        avg_prefill_seq_ms = _avg("rollout_prefill_per_seq_ms")
        avg_pcie_swap_gbps = _avg("rollout_pcie_swap_gbps")
        avg_cap_nt_no = _avg("rollout_cap_n_traj_no_vcomm")
        avg_cap_nt_yes = _avg("rollout_cap_n_traj_with_vcomm")
        avg_cap_wave_s_no = _avg("rollout_cap_wave_s_no_vcomm")
        avg_cap_wave_s_yes = _avg("rollout_cap_wave_s_with_vcomm")
        gen_len = max(512, int(round(_avg("rollout_gen_len"))))
        avg_t_ref = _avg("t_ref_logp_ms")
        avg_t_fwd = _avg("t_train_fwd_ms")
        avg_t_bwd = _avg("t_train_bwd_ms")
        avg_t_opt = _avg("t_train_opt_ms")
        avg_t_train = _avg("t_train_total_ms")
        avg_t_gv = _avg("t_graph_verify_ms")
        avg_t_roll_bench = _avg("t_rollout_bench_ms")
        avg_t_wall = _avg("t_step_total_with_sync_ms")
        max_err = max(m["graph_err"] for m in all_metrics)

        def _avg_opt(key: str) -> Optional[float]:
            vals = [float(m[key]) for m in all_metrics if key in m]
            return (sum(vals) / len(vals)) if vals else None

        # Onload breakdown (rank 0): NCCL batch resume | DeepEP local remap | barrier | peer FD import
        onload_brk = {
            k: _avg_opt(k)
            for k in (
                "wake_wall_ms", "onload_overlap_saved_ms", "onload_nccl_ms", "onload_ep_ms",
                "onload_ep_local_ms", "onload_ep_barrier1_ms", "onload_ep_peers_ms", "onload_ep_barrier2_ms",
            )
        }
        avg_wake_wall = onload_brk["wake_wall_ms"] if onload_brk["wake_wall_ms"] is not None else (avg_on + avg_wt_on)

        # Work-scaled training model: `train(n_traj) = ceil(n_traj / mb) * per_mb_train_s`
        # Each measured `t_train_total_ms` executes RefLogp + 2 GRPO inner updates on `mb = args_cli.batch_size` trajectories.
        mb_traj = max(1, int(args_cli.batch_size))
        per_mb_train_s = avg_t_train / 1e3
        fixed_n_traj = float(max(1, int(args_cli.trajectories_per_gpu)))
        target_n_traj = float(max(1, int(args_cli.target_trajectories)))
        t_wt_switch_s = (avg_wt_off + avg_wt_on) / 1e3
        t_vcomm_switch_s = (avg_off + max(0.0, avg_wake_wall - avg_wt_on)) / 1e3

        def _train_scaled_s(nt: float) -> float:
            return float(math.ceil(max(1.0, float(nt)) / float(mb_traj))) * per_mb_train_s

        def _work_norm(
            n_no: Optional[float],
            n_yes: Optional[float],
            wave_no: Optional[float],
            wave_yes: Optional[float],
            regime_desc: str,
        ) -> Dict[str, Any]:
            if n_no is None or n_yes is None or wave_no is None or wave_yes is None:
                return {
                    "regime": regime_desc,
                    "traj_per_s_gpu_no_vcomm": None,
                    "traj_per_s_gpu_with_vcomm": None,
                    "traj_per_s_speedup_x": None,
                    "T_target_s_no_vcomm": None,
                    "T_target_s_with_vcomm": None,
                    "T_target_speedup_x": None,
                    "e2e_iter_s_no_vcomm": None,
                    "e2e_iter_s_with_vcomm": None,
                    "e2e_speedup_x": None,
                }
            tr_no = _train_scaled_s(n_no)
            tr_yes = _train_scaled_s(n_yes)
            iter_no = wave_no + tr_no + t_wt_switch_s
            iter_yes = wave_yes + tr_yes + t_wt_switch_s + t_vcomm_switch_s
            traj_s_no = (n_no / iter_no) if iter_no > 0.0 else 0.0
            traj_s_yes = (n_yes / iter_yes) if iter_yes > 0.0 else 0.0
            tok_s_no = traj_s_no * float(gen_len)
            tok_s_yes = traj_s_yes * float(gen_len)
            iters_no = math.ceil(target_n_traj / max(1.0, n_no))
            iters_yes = math.ceil(target_n_traj / max(1.0, n_yes))
            t_tot_no = float(iters_no) * iter_no
            t_tot_yes = float(iters_yes) * iter_yes
            return {
                "regime": regime_desc,
                "target_trajectories_per_gpu": target_n_traj,
                "n_traj_per_iter_no_vcomm": n_no,
                "n_traj_per_iter_with_vcomm": n_yes,
                "grad_accum_mbs_no_vcomm": float(math.ceil(max(1.0, n_no) / float(mb_traj))),
                "grad_accum_mbs_with_vcomm": float(math.ceil(max(1.0, n_yes) / float(mb_traj))),
                "train_scaled_s_no_vcomm": tr_no,
                "train_scaled_s_with_vcomm": tr_yes,
                "e2e_iter_s_no_vcomm": iter_no,
                "e2e_iter_s_with_vcomm": iter_yes,
                "e2e_speedup_x": (iter_no / iter_yes) if (abs(n_no - n_yes) < 1e-6 and iter_yes > 0.0) else None,
                "traj_per_s_gpu_no_vcomm": traj_s_no,
                "traj_per_s_gpu_with_vcomm": traj_s_yes,
                "traj_per_s_speedup_x": (traj_s_yes / traj_s_no) if traj_s_no > 0.0 else None,
                "gen_tok_per_s_gpu_no_vcomm": tok_s_no,
                "gen_tok_per_s_gpu_with_vcomm": tok_s_yes,
                "iters_to_target_no_vcomm": float(iters_no),
                "iters_to_target_with_vcomm": float(iters_yes),
                "T_target_s_no_vcomm": t_tot_no,
                "T_target_s_with_vcomm": t_tot_yes,
                "T_target_h_no_vcomm": t_tot_no / 3600.0,
                "T_target_h_with_vcomm": t_tot_yes / 3600.0,
                "T_target_speedup_x": (t_tot_no / t_tot_yes) if t_tot_yes > 0.0 else None,
                "vcomm_switch_share_pct": (t_vcomm_switch_s / iter_yes * 100.0) if iter_yes > 0.0 else None,
                "statistical_batch_variance_excluded": True,
            }

        fixed_desc = f"fixed rollout batch = {int(fixed_n_traj)} traj/GPU (work-normalized by construction)"
        cap_desc = f"capacity-matched ({int(args_cli.capacity_waves)} full waves * max_conc; train(n_traj) scaled proportionally)"
        wn_fixed_head = _work_norm(fixed_n_traj, fixed_n_traj, avg_wave_s_no, avg_wave_s_yes, fixed_desc)
        wn_cap_head = _work_norm(avg_cap_nt_no, avg_cap_nt_yes, avg_cap_wave_s_no, avg_cap_wave_s_yes, cap_desc)

        # Both rollout accountings (headline = --rollout-mem-accounting)
        acct_summary: Dict[str, Dict[str, Any]] = {}
        for a_name in ("sglang", "legacy"):
            s_dict: Dict[str, Any] = {
                k: _avg_opt(f"rollout_{k}_{a_name}")
                for k in (
                    "runtime_mb", "kv_no_vcomm_mb", "kv_with_vcomm_mb", "kv_gain_pct", "seqs_no_vcomm", "seqs_with_vcomm",
                    "oom_no_vcomm", "tps_no_vcomm", "tps_with_vcomm", "tps_gain_pct", "waves_no_vcomm", "waves_with_vcomm",
                    "wave_s_no_vcomm", "wave_s_with_vcomm", "wave_speedup_x",
                    "cap_n_traj_no_vcomm", "cap_n_traj_with_vcomm", "cap_wave_s_no_vcomm", "cap_wave_s_with_vcomm",
                )
            }
            wn_f_a = _work_norm(fixed_n_traj, fixed_n_traj, s_dict["wave_s_no_vcomm"], s_dict["wave_s_with_vcomm"], fixed_desc)
            wn_c_a = _work_norm(
                s_dict["cap_n_traj_no_vcomm"],
                s_dict["cap_n_traj_with_vcomm"],
                s_dict["cap_wave_s_no_vcomm"],
                s_dict["cap_wave_s_with_vcomm"],
                cap_desc,
            )
            s_dict["work_norm_fixed_batch"] = wn_f_a
            s_dict["work_norm_capacity_matched"] = wn_c_a
            s_dict["e2e_iter_s_no_vcomm"] = wn_f_a["e2e_iter_s_no_vcomm"]
            s_dict["e2e_iter_s_with_vcomm"] = wn_f_a["e2e_iter_s_with_vcomm"]
            s_dict["e2e_speedup_x"] = wn_f_a["traj_per_s_speedup_x"]
            acct_summary[a_name] = s_dict

        # Step-averaged 5-point colocated `rollout_gpu_util` sweep (0.70..0.90, SGLang accounting)
        util_sweep_summary: List[Dict[str, Any]] = []
        first_sw = all_metrics[0].get("rollout_util_sweep", [])
        for idx in range(len(first_sw)):
            row_keys = first_sw[idx].keys()
            avg_row: Dict[str, Any] = {
                rk: sum(float(m["rollout_util_sweep"][idx][rk]) for m in all_metrics) / float(len(all_metrics))
                for rk in row_keys
            }
            avg_row["fixed_batch"] = _work_norm(
                fixed_n_traj, fixed_n_traj, avg_row["wave_s_no"], avg_row["wave_s_with"], fixed_desc
            )
            avg_row["capacity_matched"] = _work_norm(
                avg_row["cap_n_traj_no"], avg_row["cap_n_traj_with"], avg_row["cap_wave_s_no"], avg_row["cap_wave_s_with"], cap_desc
            )
            util_sweep_summary.append(avg_row)

        head_acct = str(args_cli.rollout_mem_accounting)

        def _f(v: Optional[float], fmt: str = ".1f") -> str:
            return "n/a" if v is None else format(v, fmt)

        acct_lines = ""
        for a_name in ("sglang", "legacy"):
            s = acct_summary[a_name]
            if s["kv_with_vcomm_mb"] is None:
                continue
            wf_a = s["work_norm_fixed_batch"]
            wc_a = s["work_norm_capacity_matched"]
            oom_tag_a = "(OOM)" if (s.get("oom_no_vcomm") or 0.0) > 0.5 else ""
            acct_lines += (
                f"  Rollout Acct [{a_name:<6}]{'*' if a_name == head_acct else ' '}      : runtime={_f(s['runtime_mb'], '.0f')} MB | "
                f"KV {_f((s['kv_no_vcomm_mb'] or 0) / 1024, '.2f')}->{_f((s['kv_with_vcomm_mb'] or 0) / 1024, '.2f')} GiB | "
                f"seqs {_f(s['seqs_no_vcomm'], '.0f')}{oom_tag_a}->{_f(s['seqs_with_vcomm'], '.0f')} | "
                f"Fixed-{int(fixed_n_traj)} {_f(wf_a['traj_per_s_gpu_no_vcomm'], '.4f')}->{_f(wf_a['traj_per_s_gpu_with_vcomm'], '.4f')} traj/s "
                f"({_f(wf_a['traj_per_s_speedup_x'], '.3f')}x) | "
                f"Cap-{int(args_cli.capacity_waves)}W T(N) {_f(wc_a['T_target_speedup_x'], '.3f')}x\n"
            )

        sweep_lines = "  --- [Colocated SGLang Static-Fraction Sweep (0.70 = OOM Regime .. 0.90 = KV-Saturated)] ---\n"
        for sr in util_sweep_summary:
            wf_s = sr["fixed_batch"]
            wc_s = sr["capacity_matched"]
            u_star = "*" if abs(float(sr["util"]) - float(args_cli.rollout_gpu_util)) < 1e-4 and head_acct == "sglang" else " "
            oom_s = "OOM-swap" if sr["oom_no"] > 0.5 else "in-HBM  "
            sweep_lines += (
                f"  util={sr['util']:.2f}{u_star} (rt={sr['runtime_mb']:.0f}MB, {oom_s}) : "
                f"KV {sr['kv_no_mb']/1024:.2f}->{sr['kv_with_mb']/1024:.2f} GiB | "
                f"seqs {int(round(sr['raw_seqs_no']))}->{int(round(sr['seqs_with']))} | "
                f"Fixed-{int(fixed_n_traj)} {_f(wf_s['traj_per_s_gpu_no_vcomm'], '.4f')}->{_f(wf_s['traj_per_s_gpu_with_vcomm'], '.4f')} traj/s/GPU "
                f"({_f(wf_s['traj_per_s_speedup_x'], '.3f')}x) | "
                f"Cap-{int(args_cli.capacity_waves)}W T({int(target_n_traj)}) {_f(wc_s['T_target_h_no_vcomm'], '.2f')}h->{_f(wc_s['T_target_h_with_vcomm'], '.2f')}h "
                f"({_f(wc_s['T_target_speedup_x'], '.3f')}x)\n"
            )

        onload_line = (
            f"  VComm Onload Breakdown (rank0)  : NCCL={_f(onload_brk['onload_nccl_ms'])} | EP local={_f(onload_brk['onload_ep_local_ms'])} "
            f"+ barrier={_f(onload_brk['onload_ep_barrier1_ms'])} + peers={_f(onload_brk['onload_ep_peers_ms'])} "
            f"+ barrier2={_f(onload_brk['onload_ep_barrier2_ms'])} ms | wake wall={_f(avg_wake_wall)} ms "
            f"(overlap saved {_f(onload_brk['onload_overlap_saved_ms'])} ms)\n"
        )
        c_wave_line = (
            f"  Live Wave Overhead Calibration  : W=2/4/6 ({avg_c_wave_w2_ms:.0f}/{avg_c_wave_w4_ms:.0f}/{avg_c_wave_w6_ms:.0f} ms) "
            f"-> c_wave={avg_c_wave_ms:.2f} ms/wave | prefill={avg_prefill_seq_ms:.2f} ms/seq | PCIe KV-swap={avg_pcie_swap_gbps:.1f} GB/s\n"
        )
        headline_block = (
            f"  --- [HEADLINE: Work-Normalized Throughput & Wall-Clock T(N={int(target_n_traj)} traj/GPU)] ---\n"
            f"  1) Fixed Batch ({int(fixed_n_traj)} traj/GPU)  : "
            f"{_f(wn_fixed_head['traj_per_s_gpu_no_vcomm'], '.4f')} -> {_f(wn_fixed_head['traj_per_s_gpu_with_vcomm'], '.4f')} traj/s/GPU "
            f"({_f(wn_fixed_head['gen_tok_per_s_gpu_no_vcomm'], '.1f')} -> {_f(wn_fixed_head['gen_tok_per_s_gpu_with_vcomm'], '.1f')} gen tok/s/GPU) | "
            f"T(N={int(target_n_traj)})={_f(wn_fixed_head['T_target_h_no_vcomm'], '.2f')}h -> {_f(wn_fixed_head['T_target_h_with_vcomm'], '.2f')}h | "
            f"Speedup={_f(wn_fixed_head['traj_per_s_speedup_x'], '.3f')}x "
            f"[per-iter wall-clock {_f(wn_fixed_head['e2e_iter_s_no_vcomm'])}s -> {_f(wn_fixed_head['e2e_iter_s_with_vcomm'])}s @ fixed rollout batch={int(fixed_n_traj)} traj/GPU, "
            f"train({int(fixed_n_traj)})={_f(wn_fixed_head['train_scaled_s_with_vcomm'])}s, VComm switch={_f(wn_fixed_head['vcomm_switch_share_pct'], '.2f')}%]\n"
            f"  2) Capacity-Matched ({int(args_cli.capacity_waves)} waves) : "
            f"batch {avg_cap_nt_no:.0f} -> {avg_cap_nt_yes:.0f} traj/GPU (train scaled {_f(wn_cap_head['train_scaled_s_no_vcomm'])}s -> {_f(wn_cap_head['train_scaled_s_with_vcomm'])}s) | "
            f"{_f(wn_cap_head['traj_per_s_gpu_no_vcomm'], '.4f')} -> {_f(wn_cap_head['traj_per_s_gpu_with_vcomm'], '.4f')} traj/s/GPU | "
            f"T(N={int(target_n_traj)})={_f(wn_cap_head['T_target_h_no_vcomm'], '.2f')}h -> {_f(wn_cap_head['T_target_h_with_vcomm'], '.2f')}h | "
            f"Work-Norm Speedup={_f(wn_cap_head['T_target_speedup_x'], '.3f')}x\n"
            f"  Scope Note                      : Work-normalized by total trajectories N with train(n_traj)=ceil(n_traj/{mb_traj})*{per_mb_train_s:.2f}s; "
            f"statistical gradient-variance convergence gains from larger global batch are excluded in zero-weight benchmarks.\n"
        )

        wf = init_summary["hbm_waterfall_mb"]
        eff_tp = min(args_cli.train_tp, args_cli.gpus_per_node, world_size)
        eff_dp = max(1, world_size // max(1, eff_tp))
        opt_lbl = "Dist-FP32 Master+AdamW" if args_cli.model_arch == "qwen3_5_122b_a10b" else "FP32 Master+AdamW+Ref"
        oom_head_lbl = " [No-VComm OOM -> KV Swap]" if avg_oom_no > 0.5 else ""
        print(
            f"\n================================================================================\n"
            f"=== [PASS] REAL THUDM/SLIME + EXACT {model_display.upper()} + REAL DEEPEP + VCOMM ===\n"
            f"  World Size                      : {world_size} GPUs ({args_cli.num_nodes}x{args_cli.gpus_per_node}) | Profile={eff_profile} | util={args_cli.rollout_gpu_util:.2f}\n"
            f"  Asymmetric RL Layout            : Train TP{eff_tp}+EP{world_size}+DP{eff_dp} ({opt_lbl}) <-> Rollout TP{args_cli.rollout_tp} ({model_display})\n"
            f"{headline_block}"
            f"  --- [HBM Breakdown / GPU ({init_summary['total_gpu_hbm_mb']/1024:.1f} GiB Total)] ---\n"
            f"  Init Train Waterfall            : Base={wf['base_cuda_mb']/1024:.2f} + NCCL={wf['nccl_comms_mb']/1024:.2f} "
            f"+ DeepEP={wf['deepep_buffers_mb']/1024:.2f} + Weights={wf['model_weights_bf16_mb']/1024:.2f} "
            f"+ Opt/Ref={wf['optimizer_and_ref_mb']/1024:.2f} + Graph={wf['cuda_graph_static_mb']/1024:.2f} "
            f"= Resident {wf['train_resident_total_mb']/1024:.2f} GiB\n"
            f"  Train Peak / Sleep / Reclaimed  : TrainPeak={max_train_peak_gib:.2f} GiB -> Sleep={avg_sleep_gib:.2f} GiB "
            f"(VComm -{avg_vcomm_rec/1024:.2f} GiB + TMS Wt/Opt -{avg_wt_rec/1024:.2f} GiB = -{max_rec/1024:.2f} GiB)\n"
            f"  Rollout TP={args_cli.rollout_tp} HBM Breakdown      : Wt={_avg('rollout_tp1_wt_mb')/1024:.2f} + Runtime={_avg('rollout_runtime_eff_mb')/1024:.2f} "
            f"+ KV={_avg('rollout_kv_alloc_mb')/1024:.2f} + DeltaNetSSM={_avg('rollout_ssm_alloc_mb')/1024:.2f} "
            f"-> Peak={avg_roll_peak_gib:.2f} GiB\n"
            f"  Rollout TP={args_cli.rollout_tp} {ctx_k_lbl} Cache         : {avg_kv_no:.2f} -> {avg_kv_yes:.2f} GiB (+{avg_kv_gain:.1f}% | {avg_seq_no:.0f} -> {avg_seq_yes:.0f} seqs/replica){oom_head_lbl}\n"
            f"  --- [Stage Time Breakdown (Avg / Step)] ---\n"
            f"  VComm Switch (Offload / Onload) : {avg_off:.2f} ms / {avg_on:.2f} ms (Total Comm Switch={avg_off+avg_on:.2f} ms)\n"
            f"  TMS Weight+Opt (Off / Onload)   : {avg_wt_off:.2f} ms / {avg_wt_on:.2f} ms | Excl WeightSync={avg_uw:.2f} ms\n"
            f"  Train GRPO (1 mb={mb_traj} traj, 2 ep) : {avg_t_train:.1f} ms/mb (RefLogp={avg_t_ref:.1f} | Fwd={avg_t_fwd:.1f} | Bwd={avg_t_bwd:.1f} | Opt+Sync={avg_t_opt:.1f})\n"
            f"  Graph Verify / RollBench / Wall : GraphVerify={avg_t_gv:.1f} ms | RollBench={avg_t_roll_bench:.1f} ms | StepWall={avg_t_wall:.1f} ms\n"
            f"  Rollout TP={args_cli.rollout_tp} Live Decode Tput   : {avg_tps_no:.1f} -> {avg_tps_yes:.1f} tok/s/GPU (+{avg_tps_gain:.1f}%)\n"
            f"  Long-CoT Multi-Wave Rollout     : {avg_waves_no:.1f} -> {avg_waves_yes:.1f} waves ({avg_wave_s_no:.1f}s -> {avg_wave_s_yes:.1f}s, Rollout Speedup={avg_wave_sp:.3f}x)\n"
            f"{c_wave_line}"
            f"{onload_line}"
            f"{acct_lines}"
            f"{sweep_lines}"
            f"  Pre-Captured CUDA Graph Max Err : {max_err:.2e}\n"
            f"================================================================================\n",
            flush=True,
        )

        if args_cli.out_csv:
            out_p = Path(args_cli.out_csv)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            lines = [
                "step,world_size,model_arch,deepep_backend,"
                "hbm_base_mb,hbm_nccl_mb,hbm_deepep_mb,hbm_model_wt_mb,hbm_opt_ref_mb,hbm_graph_mb,hbm_train_resident_mb,"
                "hbm_train_peak_mb,hbm_before_mb,hbm_after_vcomm_mb,hbm_sleep_mb,hbm_awake_mb,"
                "vcomm_reclaimed_mb,weight_reclaimed_mb,reclaimed_total_mb,"
                "rollout_wt_mb,rollout_runtime_eff_mb,rollout_base_mb,rollout_kv_alloc_mb,rollout_ssm_alloc_mb,rollout_peak_mb,"
                "rollout_kv_no_vcomm_mb,rollout_kv_with_vcomm_mb,rollout_kv_gain_pct,"
                "rollout_seqs_no_vcomm,rollout_seqs_with_vcomm,rollout_no_vcomm_oom,"
                "rollout_tps_no_vcomm,rollout_tps_with_vcomm,rollout_tps_gain_pct,"
                "rollout_waves_no_vcomm,rollout_waves_with_vcomm,rollout_wave_s_no_vcomm,rollout_wave_s_with_vcomm,rollout_wave_speedup_x,"
                "vcomm_offload_ms,vcomm_onload_ms,weight_offload_ms,weight_onload_ms,excluded_weight_sync_ms,"
                "t_rollout_bench_ms,t_graph_verify_ms,t_ref_logp_ms,t_train_fwd_ms,t_train_bwd_ms,t_train_opt_ms,"
                "t_train_total_ms,t_step_wall_ms,t_step_total_with_sync_ms,"
                "va_invariant,graph_max_err,grpo_loss_0,grpo_loss_1,"
                "rollout_c_wave_ms,rollout_pcie_swap_gbps,"
                "traj_per_s_gpu_no_vcomm,traj_per_s_gpu_with_vcomm,traj_per_s_speedup_x,"
                "cap_traj_per_s_gpu_no_vcomm,cap_traj_per_s_gpu_with_vcomm,cap_t_target_speedup_x"
            ]
            for m in all_metrics:
                g0 = m["grpo_losses"][0] if len(m["grpo_losses"]) > 0 else 0.0
                g1 = m["grpo_losses"][1] if len(m["grpo_losses"]) > 1 else g0
                m_wf = _work_norm(fixed_n_traj, fixed_n_traj, float(m["rollout_wave_s_no_vcomm"]), float(m["rollout_wave_s_with_vcomm"]), fixed_desc)
                m_wc = _work_norm(
                    float(m["rollout_cap_n_traj_no_vcomm"]),
                    float(m["rollout_cap_n_traj_with_vcomm"]),
                    float(m["rollout_cap_wave_s_no_vcomm"]),
                    float(m["rollout_cap_wave_s_with_vcomm"]),
                    cap_desc,
                )
                lines.append(
                    f"{m['rollout_id']},{world_size},{args_cli.model_arch},{args_cli.deepep_backend},"
                    f"{wf['base_cuda_mb']:.1f},{wf['nccl_comms_mb']:.1f},{wf['deepep_buffers_mb']:.1f},"
                    f"{wf['model_weights_bf16_mb']:.1f},{wf['optimizer_and_ref_mb']:.1f},{wf['cuda_graph_static_mb']:.1f},"
                    f"{wf['train_resident_total_mb']:.1f},"
                    f"{m['train_peak_hbm_mb']:.1f},{m['hbm_before_mb']:.1f},{m['hbm_after_vcomm_mb']:.1f},"
                    f"{m['hbm_sleep_mb']:.1f},{m['hbm_awake_mb']:.1f},"
                    f"{m['vcomm_reclaimed_mb']:.1f},{m['weight_reclaimed_mb']:.1f},{m['reclaimed_total_mb']:.1f},"
                    f"{m['rollout_tp1_wt_mb']:.1f},{m['rollout_runtime_eff_mb']:.1f},{m['rollout_base_mb']:.1f},"
                    f"{m['rollout_kv_alloc_mb']:.1f},{m['rollout_ssm_alloc_mb']:.1f},{m['rollout_peak_mb']:.1f},"
                    f"{m['rollout_kv_no_vcomm_mb']:.1f},{m['rollout_kv_with_vcomm_mb']:.1f},{m['rollout_kv_gain_pct']:.2f},"
                    f"{int(m['rollout_seqs_no_vcomm'])},{int(m['rollout_seqs_with_vcomm'])},{int(m['rollout_no_vcomm_oom'])},"
                    f"{m['rollout_tps_no_vcomm']:.2f},{m['rollout_tps_with_vcomm']:.2f},{m['rollout_tps_gain_pct']:.2f},"
                    f"{int(m['rollout_waves_no_vcomm'])},{int(m['rollout_waves_with_vcomm'])},"
                    f"{m['rollout_wave_s_no_vcomm']:.2f},{m['rollout_wave_s_with_vcomm']:.2f},{m['rollout_wave_speedup_x']:.3f},"
                    f"{m['vcomm_offload_ms']:.2f},{m['vcomm_onload_ms']:.2f},"
                    f"{m['weight_offload_ms']:.2f},{m['weight_onload_ms']:.2f},{m['update_weights_ms']:.2f},"
                    f"{m['t_rollout_bench_ms']:.2f},{m['t_graph_verify_ms']:.2f},{m['t_ref_logp_ms']:.2f},"
                    f"{m['t_train_fwd_ms']:.2f},{m['t_train_bwd_ms']:.2f},{m['t_train_opt_ms']:.2f},"
                    f"{m['t_train_total_ms']:.2f},{m['t_step_wall_ms']:.2f},{m['t_step_total_with_sync_ms']:.2f},"
                    f"{int(m['va_invariant'])},{m['graph_err']:.2e},{g0:.5f},{g1:.5f},"
                    f"{m['rollout_c_wave_ms']:.2f},{m['rollout_pcie_swap_gbps']:.2f},"
                    f"{m_wf['traj_per_s_gpu_no_vcomm']:.5f},{m_wf['traj_per_s_gpu_with_vcomm']:.5f},{m_wf['traj_per_s_speedup_x'] or 1.0:.4f},"
                    f"{m_wc['traj_per_s_gpu_no_vcomm']:.5f},{m_wc['traj_per_s_gpu_with_vcomm']:.5f},{m_wc['T_target_speedup_x'] or 1.0:.4f}"
                )
            out_p.write_text("\n".join(lines) + "\n")

            json_p = out_p.with_suffix(".json")
            full_report = {
                "model_display": model_display,
                "world_size": world_size,
                "num_nodes": args_cli.num_nodes,
                "gpus_per_node": args_cli.gpus_per_node,
                "profile": eff_profile,
                "cli_args": vars(args_cli),
                "init_summary": init_summary,
                "summary": {
                    "headline_work_normalized_fixed_batch": wn_fixed_head,
                    "headline_work_normalized_capacity_matched": wn_cap_head,
                    "wave_overhead_calibration": {
                        "avg_c_wave_ms": avg_c_wave_ms,
                        "avg_c_wave_w2_ms": avg_c_wave_w2_ms,
                        "avg_c_wave_w4_ms": avg_c_wave_w4_ms,
                        "avg_c_wave_w6_ms": avg_c_wave_w6_ms,
                        "avg_prefill_per_seq_ms": avg_prefill_seq_ms,
                        "avg_pcie_kv_swap_gbps": avg_pcie_swap_gbps,
                        "oom_swap_penalty": float(args_cli.oom_swap_penalty),
                    },
                    "train_scaling_model": {
                        "microbatch_trajectories": mb_traj,
                        "per_microbatch_train_s": per_mb_train_s,
                        "formula": f"ceil(n_traj / {mb_traj}) * {per_mb_train_s:.4f}s",
                    },
                    "avg_vcomm_offload_ms": avg_off,
                    "avg_vcomm_onload_ms": avg_on,
                    "avg_weight_offload_ms": avg_wt_off,
                    "avg_weight_onload_ms": avg_wt_on,
                    "avg_excluded_weight_sync_ms": avg_uw,
                    "avg_vcomm_reclaimed_mb": avg_vcomm_rec,
                    "avg_weight_reclaimed_mb": avg_wt_rec,
                    "peak_total_reclaimed_mb": max_rec,
                    "max_train_peak_hbm_gib": max_train_peak_gib,
                    "avg_sleep_hbm_gib": avg_sleep_gib,
                    "avg_rollout_peak_hbm_gib": avg_roll_peak_gib,
                    "avg_rollout_kv_no_vcomm_gib": avg_kv_no,
                    "avg_rollout_kv_with_vcomm_gib": avg_kv_yes,
                    "avg_rollout_kv_gain_pct": avg_kv_gain,
                    "avg_rollout_seqs_no_vcomm": avg_seq_no,
                    "avg_rollout_seqs_with_vcomm": avg_seq_yes,
                    "avg_rollout_no_vcomm_oom": avg_oom_no,
                    "avg_rollout_tps_no_vcomm": avg_tps_no,
                    "avg_rollout_tps_with_vcomm": avg_tps_yes,
                    "avg_rollout_tps_gain_pct": avg_tps_gain,
                    "avg_rollout_waves_no_vcomm": avg_waves_no,
                    "avg_rollout_waves_with_vcomm": avg_waves_yes,
                    "avg_rollout_wave_s_no_vcomm": avg_wave_s_no,
                    "avg_rollout_wave_s_with_vcomm": avg_wave_s_yes,
                    "avg_rollout_wave_speedup_x": avg_wave_sp,
                    "avg_t_ref_logp_ms": avg_t_ref,
                    "avg_t_train_fwd_ms": avg_t_fwd,
                    "avg_t_train_bwd_ms": avg_t_bwd,
                    "avg_t_train_opt_ms": avg_t_opt,
                    "avg_t_train_total_ms": avg_t_train,
                    "avg_t_graph_verify_ms": avg_t_gv,
                    "avg_t_rollout_bench_ms": avg_t_roll_bench,
                    "avg_t_step_total_with_sync_ms": avg_t_wall,
                    "graph_max_err": max_err,
                    "rollout_mem_accounting": head_acct,
                    "avg_wake_wall_ms": avg_wake_wall,
                    "onload_breakdown_ms": onload_brk,
                    "e2e_modeled": wn_fixed_head,
                    "rollout_accounting": acct_summary,
                    "rollout_util_sweep_sglang": util_sweep_summary,
                },
                "steps": all_metrics,
            }
            json_p.write_text(json.dumps(full_report, indent=2) + "\n")
            print(f"  [Saved CSV ] {out_p}", flush=True)
            print(f"  [Saved JSON] {json_p}", flush=True)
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
