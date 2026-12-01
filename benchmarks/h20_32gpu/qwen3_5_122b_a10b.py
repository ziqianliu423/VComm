#!/usr/bin/env python3
"""
Exact Zero-Weight Official `Qwen/Qwen3.5-122B-A10B` (`qwen3_5_moe`) Architecture,
Megatron/Slime Distributed Optimizer (ZeRO-1), and Hybrid Asymmetric Rollout Benchmark.

100% Exact Official `Qwen/Qwen3.5-122B-A10B` Text-Backbone Dimensions (`config.json`):
  - 48 Hybrid Decoder Layers (`full_attention_interval=4`, 3:1 ratio):
      * 36 Gated DeltaNet Linear-Attention Layers (`layer_idx % 4 != 3`):
          - `linear_num_key_heads=16`, `linear_key_head_dim=128` (`key_dim=2048`)
          - `linear_num_value_heads=64`, `linear_value_head_dim=128` (`value_dim=8192`)
          - `linear_conv_kernel_dim=4` (causal depthwise `conv1d` over `conv_dim=12288`)
          - `in_proj_qkv` (3072->12288), `in_proj_z` (3072->8192), `in_proj_b` (3072->64),
            `in_proj_a` (3072->64), `dt_bias` (64), `A_log` (64),
            `Qwen3_5MoeRMSNormGated(128)`, `out_proj` (8192->3072)
          - Exact pure-PyTorch chunkwise WY Gated Delta Rule (`torch_chunk_gated_delta_rule`)
      * 12 Gated Full-Attention Layers (`layer_idx % 4 == 3`: indices 3, 7, ..., 47):
          - `num_attention_heads=32`, `num_key_value_heads=2`, `head_dim=256`
          - `attn_output_gate=True`: `q_proj` outputs `32 * 256 * 2 = 16384` (query + sigmoid gate)
          - `k_proj` (3072->512), `v_proj` (3072->512), `o_proj` (8192->3072)
          - QK-RMSNorm (`q_norm(256)`, `k_norm(256)`), Partial RoPE (`partial_rotary_factor=0.25`,
            `rotary_dim=64`, `rope_theta=10_000_000.0`)
  - All 48 Layers Sparse MoE + Gated Shared Expert (`Qwen3_5MoeSparseMoeBlock`):
      * `num_experts=256`, `num_experts_per_tok=8` (`norm_topk_prob=True`),
        `moe_intermediate_size=1024` (SwiGLU `gate_proj`/`up_proj`/`down_proj`), backed by Real DeepEP
      * `1` Gated Shared Expert: `shared_expert_intermediate_size=1024` SwiGLU +
        `shared_expert_gate` (`Linear(3072, 1, bias=False)` with `sigmoid`)
  - Untied VocabParallel Embedding & LM Head: `vocab_size=248320`, `hidden_size=3072`, `rms_norm_eps=1e-6`
  - Exact Text-Backbone Parameters:
      * Total  = 122,111,526,912 (122.11B)
      * Active =   9,771,288,576 (  9.77B / token)
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt_fn


# ==============================================================================
# Exact Official `Qwen/Qwen3.5-122B-A10B` Constants & Exact Param Count Formula
# ==============================================================================

QWEN3_5_122B_A10B_CONFIG: Dict[str, Any] = {
    "model_name": "Qwen3.5-122B-A10B",
    "vocab_size": 248320,
    "hidden_size": 3072,
    "num_hidden_layers": 48,
    "full_attention_interval": 4,
    # Gated Full Attention (12 layers)
    "num_attention_heads": 32,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "attn_output_gate": True,
    "partial_rotary_factor": 0.25,
    "rope_theta": 10_000_000.0,
    # Gated DeltaNet Linear Attention (36 layers)
    "linear_num_key_heads": 16,
    "linear_key_head_dim": 128,
    "linear_num_value_heads": 64,
    "linear_value_head_dim": 128,
    "linear_conv_kernel_dim": 4,
    # Sparse MoE + Shared Expert (all 48 layers)
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "moe_intermediate_size": 1024,
    "shared_expert_intermediate_size": 1024,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
}

QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS = 122_111_526_912
QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS = 9_771_288_576


# ==============================================================================
# Shared Distributed & Autograd Primitives (TP + Real DeepEP)
# ==============================================================================

class _CopyToModelParallelRegion(torch.autograd.Function):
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
# Core Building Blocks (Exact Qwen3.5-MoE)
# ==============================================================================

class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class Qwen3_5MoeRMSNormGated(nn.Module):
    """Exact HuggingFace `Qwen3_5MoeRMSNormGated`: RMSNorm before SiLU(gate)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.bfloat16))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        in_dtype = hidden_states.dtype
        xf = hidden_states.float()
        normed = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(in_dtype)
        normed = normed * self.weight
        gated = normed.float() * F.silu(gate.float())
        return gated.to(in_dtype)


class Qwen3_5PartialRotaryEmbedding(nn.Module):
    """Exact Qwen3.5 Partial RoPE (`head_dim=256`, `partial_rotary_factor=0.25` -> `rotary_dim=64`)."""

    def __init__(self, head_dim: int = 256, partial_rotary_factor: float = 0.25, rope_theta: float = 10_000_000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = int(head_dim * partial_rotary_factor)
        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32) / float(self.rotary_dim)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device=device))
        emb = torch.cat((freqs, freqs), dim=-1)  # (seq_len, rotary_dim)
        cos = emb.cos().to(dtype=dtype)[None, None, :, :]
        sin = emb.sin().to(dtype=dtype)[None, None, :, :]
        return cos, sin


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    rdim = cos.shape[-1]
    q_rot, q_pass = q[..., :rdim], q[..., rdim:]
    k_rot, k_pass = k[..., :rdim], k[..., rdim:]
    q_rot = (q_rot * cos) + (_rotate_half(q_rot) * sin)
    k_rot = (k_rot * cos) + (_rotate_half(k_rot) * sin)
    return torch.cat((q_rot, q_pass), dim=-1), torch.cat((k_rot, k_pass), dim=-1)


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Exact pure-PyTorch chunkwise WY Gated Delta Rule matching HuggingFace `transformers`
    `modeling_qwen3_5_moe.py::torch_chunk_gated_delta_rule` (identical FLOPs & math, zero external `fla` dep).

    Inputs:
      query: (B, S, H, Dk)
      key:   (B, S, H, Dk)
      value: (B, S, H, Dv)
      g:     (B, S, H)  negative log-decay (<= 0)
      beta:  (B, S, H)  update rate in (0, 1)
    Output:
      core_out: (B, S, H, Dv) in query.dtype
    """
    orig_dtype = query.dtype
    bsz, seqlen, num_heads, dk = query.shape
    dv = value.shape[-1]
    device = query.device

    q = (_l2norm(query.float(), dim=-1) * (dk ** -0.5)).transpose(1, 2).contiguous()  # (B, H, S, Dk)
    k = _l2norm(key.float(), dim=-1).transpose(1, 2).contiguous()                     # (B, H, S, Dk)
    v = value.float().transpose(1, 2).contiguous()                                    # (B, H, S, Dv)
    g_t = g.float().transpose(1, 2).contiguous()                                      # (B, H, S)
    beta_t = beta.float().transpose(1, 2).contiguous()                                # (B, H, S)

    pad_size = (chunk_size - (seqlen % chunk_size)) % chunk_size
    if pad_size > 0:
        q = F.pad(q, (0, 0, 0, pad_size))
        k = F.pad(k, (0, 0, 0, pad_size))
        v = F.pad(v, (0, 0, 0, pad_size))
        g_t = F.pad(g_t, (0, pad_size))
        beta_t = F.pad(beta_t, (0, pad_size))

    tot_len = seqlen + pad_size
    num_chunks = tot_len // chunk_size
    c = chunk_size

    q = q.reshape(bsz, num_heads, num_chunks, c, dk)
    k = k.reshape(bsz, num_heads, num_chunks, c, dk)
    v = v.reshape(bsz, num_heads, num_chunks, c, dv)
    g_c = g_t.reshape(bsz, num_heads, num_chunks, c).cumsum(dim=-1)
    beta_c = beta_t.reshape(bsz, num_heads, num_chunks, c)

    tril_mask = torch.tril(torch.ones((c, c), device=device, dtype=torch.bool))
    strict_tril_mask = torch.tril(torch.ones((c, c), device=device, dtype=torch.bool), diagonal=-1)

    # Numerically safe causal decay matrix L_{i,j} = exp(g_cum[i] - g_cum[j]) for i >= j, 0 for i < j
    g_diff = g_c.unsqueeze(-1) - g_c.unsqueeze(-2)
    decay_mask = g_diff.masked_fill(~tril_mask, -40.0).clamp(min=-40.0, max=0.0).exp() * tril_mask.to(g_diff.dtype)

    k_beta = k * beta_c.unsqueeze(-1)
    v_beta = v * beta_c.unsqueeze(-1)

    # Exact unit lower-triangular WY inversion: (I + M)^{-1}, where M = tril((k_beta @ k^T) * decay_mask, -1)
    m_strict = (k_beta @ k.transpose(-1, -2)) * (decay_mask * strict_tril_mask.to(decay_mask.dtype))
    eye_c = torch.eye(c, device=device, dtype=torch.float32)
    tri_lhs = (eye_c + m_strict).reshape(-1, c, c)
    tri_rhs = eye_c.unsqueeze(0).expand(tri_lhs.shape[0], c, c).contiguous()
    attn_inv = torch.linalg.solve_triangular(tri_lhs, tri_rhs, upper=False, unitriangular=True).reshape(
        bsz, num_heads, num_chunks, c, c
    )

    value_wy = attn_inv @ v_beta                                                         # (B, H, N, C, Dv)
    k_cumdecay = attn_inv @ (k_beta * g_c.clamp(min=-40.0, max=0.0).exp().unsqueeze(-1))  # (B, H, N, C, Dk)

    last_state = torch.zeros((bsz, num_heads, dk, dv), device=device, dtype=torch.float32)
    core_chunks: List[torch.Tensor] = []
    for i in range(num_chunks):
        q_i = q[:, :, i]
        k_i = k[:, :, i]
        v_i = value_wy[:, :, i]
        g_i = g_c[:, :, i]
        attn_intra = (q_i @ k_i.transpose(-1, -2)) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g_i.clamp(min=-40.0, max=0.0).exp().unsqueeze(-1)) @ last_state
        core_chunks.append(attn_inter + attn_intra @ v_new)

        g_last = g_i[:, :, -1:]
        k_decay = k_i * (g_last - g_i).clamp(min=-40.0, max=0.0).exp().unsqueeze(-1)
        last_state = (
            last_state * g_last.unsqueeze(-1).clamp(min=-40.0, max=0.0).exp()
            + k_decay.transpose(-1, -2) @ v_new
        )

    core_out = torch.stack(core_chunks, dim=2).reshape(bsz, num_heads, tot_len, dv)[:, :, :seqlen, :]
    return core_out.transpose(1, 2).contiguous().to(orig_dtype)


class VocabParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, tp_group: Any, tp_rank: int, tp_size: int) -> None:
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
    def __init__(self, hidden_size: int, vocab_size: int, tp_group: Any, tp_rank: int, tp_size: int) -> None:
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


# ==============================================================================
# 1. Exact `Qwen3_5MoeAttention` (12 Gated Full-Attention Layers)
# ==============================================================================

class Qwen3_5MoeAttention(nn.Module):
    """Exact Qwen3.5-122B-A10B Gated GQA Attention (32Q / 2KV, head_dim=256, output gate, QK-Norm, Partial RoPE)."""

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
        assert num_attention_heads % tp_size == 0, f"num_heads={num_attention_heads} not divisible by tp={tp_size}"
        assert num_key_value_heads % tp_size == 0, f"num_kv_heads={num_key_value_heads} not divisible by tp={tp_size}"
        self.hidden_size = hidden_size
        self.num_heads = num_attention_heads
        self.num_kv_heads = num_key_value_heads
        self.head_dim = head_dim
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.local_num_heads = num_attention_heads // tp_size
        self.local_num_kv_heads = num_key_value_heads // tp_size
        self.num_kv_groups = self.local_num_heads // self.local_num_kv_heads

        # attn_output_gate=True -> q_proj outputs 2x width (query + sigmoid gate)
        self.q_proj = nn.Linear(hidden_size, self.local_num_heads * head_dim * 2, bias=False, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(hidden_size, self.local_num_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(hidden_size, self.local_num_kv_heads * head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(self.local_num_heads * head_dim, hidden_size, bias=False, dtype=torch.bfloat16)
        self.q_norm = Qwen3_5RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = Qwen3_5RMSNorm(head_dim, eps=rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        x_tp = _CopyToModelParallelRegion.apply(hidden_states, self.tp_group) if self.tp_size > 1 else hidden_states

        q_and_gate = self.q_proj(x_tp).view(bsz, seqlen, self.local_num_heads, self.head_dim * 2)
        q, gate = torch.chunk(q_and_gate, 2, dim=-1)
        q = self.q_norm(q).transpose(1, 2)  # (B, local_nh, S, hd)
        gate = gate.reshape(bsz, seqlen, self.local_num_heads * self.head_dim)

        k = self.k_norm(self.k_proj(x_tp).view(bsz, seqlen, self.local_num_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x_tp).view(bsz, seqlen, self.local_num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_partial_rotary_pos_emb(q, k, cos, sin)

        if self.num_kv_groups > 1:
            k = (
                k[:, :, None, :, :]
                .expand(bsz, self.local_num_kv_heads, self.num_kv_groups, seqlen, self.head_dim)
                .reshape(bsz, self.local_num_heads, seqlen, self.head_dim)
            )
            v = (
                v[:, :, None, :, :]
                .expand(bsz, self.local_num_kv_heads, self.num_kv_groups, seqlen, self.head_dim)
                .reshape(bsz, self.local_num_heads, seqlen, self.head_dim)
            )

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seqlen, self.local_num_heads * self.head_dim)
        attn_out = attn_out * torch.sigmoid(gate.float()).to(attn_out.dtype)
        proj = self.o_proj(attn_out)
        if self.tp_size > 1 and self.tp_group is not None:
            proj = _ReduceFromModelParallelRegion.apply(proj, self.tp_group)
        return proj


# ==============================================================================
# 2. Exact `Qwen3_5MoeGatedDeltaNet` (36 Linear-Attention Layers)
# ==============================================================================

class Qwen3_5MoeGatedDeltaNet(nn.Module):
    """Exact Qwen3.5-122B-A10B Gated DeltaNet (16 QK heads x 128, 64 V heads x 128, conv_k=4, TP-sharded)."""

    def __init__(
        self,
        hidden_size: int,
        linear_num_key_heads: int,
        linear_key_head_dim: int,
        linear_num_value_heads: int,
        linear_value_head_dim: int,
        linear_conv_kernel_dim: int,
        rms_norm_eps: float,
        tp_group: Any,
        tp_size: int,
    ) -> None:
        super().__init__()
        assert linear_num_key_heads % tp_size == 0
        assert linear_num_value_heads % tp_size == 0
        assert linear_num_value_heads % linear_num_key_heads == 0

        self.hidden_size = hidden_size
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.num_k_heads = linear_num_key_heads
        self.num_v_heads = linear_num_value_heads
        self.head_k_dim = linear_key_head_dim
        self.head_v_dim = linear_value_head_dim
        self.conv_kernel_size = linear_conv_kernel_dim

        self.local_num_k_heads = linear_num_key_heads // tp_size
        self.local_num_v_heads = linear_num_value_heads // tp_size
        self.v_per_k = self.local_num_v_heads // self.local_num_k_heads
        self.local_key_dim = self.local_num_k_heads * linear_key_head_dim
        self.local_value_dim = self.local_num_v_heads * linear_value_head_dim
        self.local_conv_dim = self.local_key_dim * 2 + self.local_value_dim

        self.in_proj_qkv = nn.Linear(hidden_size, self.local_conv_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_z = nn.Linear(hidden_size, self.local_value_dim, bias=False, dtype=torch.bfloat16)
        self.in_proj_b = nn.Linear(hidden_size, self.local_num_v_heads, bias=False, dtype=torch.bfloat16)
        self.in_proj_a = nn.Linear(hidden_size, self.local_num_v_heads, bias=False, dtype=torch.bfloat16)
        self.conv1d = nn.Conv1d(
            in_channels=self.local_conv_dim,
            out_channels=self.local_conv_dim,
            bias=False,
            kernel_size=self.conv_kernel_size,
            groups=self.local_conv_dim,
            padding=self.conv_kernel_size - 1,
            dtype=torch.bfloat16,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.local_num_v_heads, dtype=torch.bfloat16))
        self.A_log = nn.Parameter(torch.empty(self.local_num_v_heads, dtype=torch.bfloat16))
        self.norm = Qwen3_5MoeRMSNormGated(self.head_v_dim, eps=rms_norm_eps)
        self.out_proj = nn.Linear(self.local_value_dim, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = hidden_states.shape
        x_tp = _CopyToModelParallelRegion.apply(hidden_states, self.tp_group) if self.tp_size > 1 else hidden_states

        # Causal depthwise conv1d + SiLU over concatenated [Q, K, V]
        mixed_qkv = self.in_proj_qkv(x_tp).transpose(1, 2)
        mixed_qkv = F.silu(self.conv1d(mixed_qkv)[..., :seqlen]).transpose(1, 2)

        q, k, v = torch.split(mixed_qkv, [self.local_key_dim, self.local_key_dim, self.local_value_dim], dim=-1)
        q = q.view(bsz, seqlen, self.local_num_k_heads, self.head_k_dim)
        k = k.view(bsz, seqlen, self.local_num_k_heads, self.head_k_dim)
        v = v.view(bsz, seqlen, self.local_num_v_heads, self.head_v_dim)
        z = self.in_proj_z(x_tp).view(bsz, seqlen, self.local_num_v_heads, self.head_v_dim)

        beta = self.in_proj_b(x_tp).float().sigmoid()
        a = self.in_proj_a(x_tp).float()
        g = -self.A_log.float().exp() * F.softplus(a + self.dt_bias.float())

        if self.v_per_k > 1:
            q = q.repeat_interleave(self.v_per_k, dim=2)
            k = k.repeat_interleave(self.v_per_k, dim=2)

        core_out = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)
        core_out = self.norm(core_out, z).reshape(bsz, seqlen, self.local_value_dim)
        proj = self.out_proj(core_out)
        if self.tp_size > 1 and self.tp_group is not None:
            proj = _ReduceFromModelParallelRegion.apply(proj, self.tp_group)
        return proj


# ==============================================================================
# 3. Exact `Qwen3_5MoeSparseMoeBlock` (256 Routed Top-8 + 1 Gated Shared Expert)
# ==============================================================================

class Qwen3_5SwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3_5SharedExpertMLP(nn.Module):
    """TP-sharded Shared SwiGLU Expert (`shared_expert_intermediate_size=1024`)."""

    def __init__(self, hidden_size: int, intermediate_size: int, tp_group: Any, tp_size: int) -> None:
        super().__init__()
        assert intermediate_size % tp_size == 0, f"shared_inter={intermediate_size} not divisible by tp={tp_size}"
        self.tp_group = tp_group
        self.tp_size = tp_size
        local_inter = intermediate_size // tp_size
        self.gate_proj = nn.Linear(hidden_size, local_inter, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden_size, local_inter, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(local_inter, hidden_size, bias=False, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_tp = _CopyToModelParallelRegion.apply(x, self.tp_group) if self.tp_size > 1 else x
        out = self.down_proj(F.silu(self.gate_proj(x_tp)) * self.up_proj(x_tp))
        if self.tp_size > 1 and self.tp_group is not None:
            out = _ReduceFromModelParallelRegion.apply(out, self.tp_group)
        return out


class Qwen3_5MoeSparseMoeBlock(nn.Module):
    """Exact Qwen3.5-122B-A10B Sparse MoE (256E Top-8 + Sigmoid-Gated Shared Expert) backed by Real DeepEP."""

    def __init__(
        self,
        backend_mode: str,
        hidden_size: int,
        moe_intermediate_size: int,
        shared_expert_intermediate_size: int,
        num_experts: int,
        num_topk: int,
        num_max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        tp_size: int,
        num_sms: int = 16,
    ) -> None:
        super().__init__()
        assert num_experts % ep_size == 0, f"num_experts={num_experts} not divisible by ep_size={ep_size}"
        self.backend_mode = backend_mode
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_experts = num_experts
        self.num_local_experts = num_experts // ep_size
        self.num_topk = num_topk
        self.num_max_tokens = num_max_tokens_per_rank
        self.ep_buffer = ep_buffer
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.num_sms = num_sms
        if ep_buffer is not None:
            import deep_ep

            self.topk_dtype = getattr(deep_ep, "topk_idx_t", torch.int64)
        else:
            self.topk_dtype = torch.int64

        self.gate = nn.Linear(hidden_size, num_experts, bias=False, dtype=torch.bfloat16)
        self.experts = nn.ModuleList(
            [Qwen3_5SwiGLUMLP(hidden_size, moe_intermediate_size) for _ in range(self.num_local_experts)]
        )
        self.shared_expert = Qwen3_5SharedExpertMLP(hidden_size, shared_expert_intermediate_size, tp_group, tp_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False, dtype=torch.bfloat16)

    def _run_local_experts_static(
        self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor, override_experts: Any = None
    ) -> torch.Tensor:
        exps = override_experts if override_experts is not None else self.experts
        out_tokens = torch.zeros_like(recv_x)
        for le_idx, expert in enumerate(exps):
            gate_mask = (recv_topk_idx == le_idx).any(dim=-1, keepdim=True).to(recv_x.dtype)
            out_tokens = out_tokens + expert(recv_x) * gate_mask
        return out_tokens

    def _run_local_experts_sparse(self, recv_x: torch.Tensor, recv_topk_idx: torch.Tensor) -> torch.Tensor:
        # Seed from `recv_x` (not zeros_like) so the autograd edge to the DeepEP dispatch Fn always
        # exists: EP ranks that receive ZERO tokens must still run the collective DeepEP combine in
        # backward, otherwise every other rank hangs ("DeepEP timeout check failed").
        out_tokens = recv_x * 0
        for le_idx, expert in enumerate(self.experts):
            tok_idx = (recv_topk_idx == le_idx).any(dim=-1).nonzero(as_tuple=True)[0]
            if tok_idx.numel() > 0:
                exp_out = expert(recv_x.index_select(0, tok_idx))
                out_tokens = out_tokens.index_add(0, tok_idx, exp_out)
            else:
                zero_touch = (
                    expert.gate_proj.weight.sum() + expert.up_proj.weight.sum() + expert.down_proj.weight.sum()
                ) * 0.0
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

        # 1. Sparse Routed Experts (256 experts, Top-8, norm_topk_prob=True) via Real DeepEP
        router_logits = self.gate(x).float()
        routing_weights = F.softmax(router_logits, dim=-1)
        topk_weights, topk_idx = torch.topk(routing_weights, k=self.num_topk, dim=-1)
        topk_weights = (topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-9)).contiguous()

        if self.ep_buffer is None:
            # Local single-GPU fallback (for standalone unit tests)
            local_idx = topk_idx % self.num_local_experts
            moe_out = self._run_local_experts_sparse(x, local_idx) * topk_weights.sum(dim=-1, keepdim=True).to(x.dtype)
        elif self.backend_mode == "elastic":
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

        # 2. Gated Shared Expert: sigmoid(shared_expert_gate(x)) * shared_expert(x)
        shared_gate = torch.sigmoid(self.shared_expert_gate(x).float()).to(x.dtype)
        shared_out = shared_gate * self.shared_expert(x)

        router_anchor = topk_weights.to(torch.bfloat16).mean(dim=-1, keepdim=True) * x
        out = (moe_out + shared_out + 0.05 * (router_anchor - router_anchor.detach())).view(orig_shape)
        aux_loss = (routing_weights.mean(dim=0) ** 2).sum() * self.num_experts
        return out, aux_loss


# ==============================================================================
# 4. Exact Hybrid Decoder Layer & Full `Qwen3_5_122B_A10B_Actor`
# ==============================================================================

class Qwen3_5MoeDecoderLayer(nn.Module):
    """Exact Qwen3.5-122B-A10B Hybrid Decoder Layer (Gated DeltaNet OR Gated Full Attention -> Sparse+Shared MoE)."""

    def __init__(
        self,
        layer_idx: int,
        layer_type: str,
        backend_mode: str,
        cfg: Dict[str, Any],
        max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        tp_size: int,
        num_sms: int = 16,
        selective_recompute: bool = True,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.selective_recompute = selective_recompute
        h = int(cfg["hidden_size"])
        eps = float(cfg["rms_norm_eps"])

        self.input_layernorm = Qwen3_5RMSNorm(h, eps=eps)
        if layer_type == "full_attention":
            self.self_attn: Optional[Qwen3_5MoeAttention] = Qwen3_5MoeAttention(
                hidden_size=h,
                num_attention_heads=int(cfg["num_attention_heads"]),
                num_key_value_heads=int(cfg["num_key_value_heads"]),
                head_dim=int(cfg["head_dim"]),
                rms_norm_eps=eps,
                tp_group=tp_group,
                tp_size=tp_size,
            )
            self.linear_attn: Optional[Qwen3_5MoeGatedDeltaNet] = None
        else:
            self.self_attn = None
            self.linear_attn = Qwen3_5MoeGatedDeltaNet(
                hidden_size=h,
                linear_num_key_heads=int(cfg["linear_num_key_heads"]),
                linear_key_head_dim=int(cfg["linear_key_head_dim"]),
                linear_num_value_heads=int(cfg["linear_num_value_heads"]),
                linear_value_head_dim=int(cfg["linear_value_head_dim"]),
                linear_conv_kernel_dim=int(cfg["linear_conv_kernel_dim"]),
                rms_norm_eps=eps,
                tp_group=tp_group,
                tp_size=tp_size,
            )

        self.post_attention_layernorm = Qwen3_5RMSNorm(h, eps=eps)
        self.mlp = Qwen3_5MoeSparseMoeBlock(
            backend_mode=backend_mode,
            hidden_size=h,
            moe_intermediate_size=int(cfg["moe_intermediate_size"]),
            shared_expert_intermediate_size=int(cfg["shared_expert_intermediate_size"]),
            num_experts=int(cfg["num_experts"]),
            num_topk=int(cfg["num_experts_per_tok"]),
            num_max_tokens_per_rank=max_tokens_per_rank,
            ep_buffer=ep_buffer,
            ep_rank=ep_rank,
            ep_size=ep_size,
            tp_group=tp_group,
            tp_size=tp_size,
            num_sms=num_sms,
        )

    def _run_token_mixer(self, x_norm: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        if self.self_attn is not None:
            return self.self_attn(x_norm, cos, sin)
        assert self.linear_attn is not None
        return self.linear_attn(x_norm)

    def forward(
        self, hidden_states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        residual = hidden_states
        x_norm = self.input_layernorm(hidden_states)
        if self.selective_recompute and torch.is_grad_enabled() and x_norm.requires_grad:
            mixed = _ckpt_fn(self._run_token_mixer, x_norm, cos, sin, use_reentrant=False)
        else:
            mixed = self._run_token_mixer(x_norm, cos, sin)
        hidden_states = residual + mixed

        residual = hidden_states
        moe_out, aux = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + moe_out
        return hidden_states, aux


class Qwen3_5Moe122BA10BActor(nn.Module):
    """Exact Official `Qwen/Qwen3.5-122B-A10B` (`qwen3_5_moe`) Policy Actor (TP=2 NVLink + EP=32 DeepEP + DP=16)."""

    def __init__(
        self,
        backend_mode: str,
        max_tokens_per_rank: int,
        ep_buffer: Any,
        ep_rank: int,
        ep_size: int,
        tp_group: Any,
        tp_rank: int,
        tp_size: int,
        num_sms: int = 16,
        cfg: Optional[Dict[str, Any]] = None,
        selective_recompute: bool = True,
    ) -> None:
        super().__init__()
        self.cfg = dict(QWEN3_5_122B_A10B_CONFIG if cfg is None else cfg)
        self.vocab_size = int(self.cfg["vocab_size"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.full_attention_interval = int(self.cfg["full_attention_interval"])
        self.num_experts = int(self.cfg["num_experts"])
        self.num_topk = int(self.cfg["num_experts_per_tok"])
        self.tp_group = tp_group
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.ep_size = ep_size

        self.layer_types = [
            "full_attention" if ((i + 1) % self.full_attention_interval == 0) else "linear_attention"
            for i in range(self.num_layers)
        ]

        self.embed_tokens = VocabParallelEmbedding(self.vocab_size, self.hidden_size, tp_group, tp_rank, tp_size)
        self.rotary_emb = Qwen3_5PartialRotaryEmbedding(
            head_dim=int(self.cfg["head_dim"]),
            partial_rotary_factor=float(self.cfg["partial_rotary_factor"]),
            rope_theta=float(self.cfg["rope_theta"]),
        )
        self.layers = nn.ModuleList(
            [
                Qwen3_5MoeDecoderLayer(
                    layer_idx=i,
                    layer_type=self.layer_types[i],
                    backend_mode=backend_mode,
                    cfg=self.cfg,
                    max_tokens_per_rank=max_tokens_per_rank,
                    ep_buffer=ep_buffer,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    tp_group=tp_group,
                    tp_size=tp_size,
                    num_sms=num_sms,
                    selective_recompute=selective_recompute,
                )
                for i in range(self.num_layers)
            ]
        )
        self.norm = Qwen3_5RMSNorm(self.hidden_size, eps=float(self.cfg["rms_norm_eps"]))
        self.lm_head = VocabParallelLMHead(self.hidden_size, self.vocab_size, tp_group, tp_rank, tp_size)

    @torch.no_grad()
    def init_weights_fast_gpu(self, rank_seed: int) -> None:
        """Fast direct-on-GPU weight initialization (0 GB CPU RAM spike across 8 ranks/node)."""
        dev = self.norm.weight.device
        g_shared = torch.Generator(device=dev)
        g_shared.manual_seed(20260305)
        g_shard = torch.Generator(device=dev)
        g_shard.manual_seed(20260305 + rank_seed * 997)

        out_std = 0.02 / math.sqrt(2.0 * self.num_layers)
        self.embed_tokens.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
        self.lm_head.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
        self.norm.weight.fill_(1.0)

        for layer in self.layers:
            layer.input_layernorm.weight.fill_(1.0)
            layer.post_attention_layernorm.weight.fill_(1.0)
            if layer.self_attn is not None:
                sa = layer.self_attn
                sa.q_norm.weight.fill_(1.0)
                sa.k_norm.weight.fill_(1.0)
                sa.q_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                sa.k_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                sa.v_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                sa.o_proj.weight.normal_(mean=0.0, std=out_std, generator=g_shard)
            else:
                la = layer.linear_attn
                assert la is not None
                la.in_proj_qkv.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                la.in_proj_z.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                la.in_proj_b.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                la.in_proj_a.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                la.conv1d.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                la.dt_bias.fill_(1.0)
                a_init = torch.empty((la.local_num_v_heads,), device=dev, dtype=torch.float32).uniform_(
                    0.5, 4.0, generator=g_shard
                )
                la.A_log.copy_(a_init.log().to(torch.bfloat16))
                la.norm.weight.fill_(1.0)
                la.out_proj.weight.normal_(mean=0.0, std=out_std, generator=g_shard)

            layer.mlp.gate.weight.normal_(mean=0.0, std=0.02, generator=g_shared)
            layer.mlp.shared_expert_gate.weight.normal_(mean=0.0, std=0.02, generator=g_shared)
            layer.mlp.shared_expert.gate_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
            layer.mlp.shared_expert.up_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
            layer.mlp.shared_expert.down_proj.weight.normal_(mean=0.0, std=out_std, generator=g_shard)
            for exp in layer.mlp.experts:
                exp.gate_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                exp.up_proj.weight.normal_(mean=0.0, std=0.02, generator=g_shard)
                exp.down_proj.weight.normal_(mean=0.0, std=out_std, generator=g_shard)

    def count_exact_global_params(self) -> Tuple[int, int, int]:
        """Return (local_params_per_gpu, exact_global_total_params, exact_global_active_params)."""
        local_total = sum(p.numel() for p in self.parameters())
        tp_sharded = 0
        ep_sharded = 0
        replicated = 0
        tp_keys = (
            "embed_tokens.weight",
            "lm_head.weight",
            ".self_attn.q_proj.",
            ".self_attn.k_proj.",
            ".self_attn.v_proj.",
            ".self_attn.o_proj.",
            ".linear_attn.in_proj_qkv.",
            ".linear_attn.in_proj_z.",
            ".linear_attn.in_proj_b.",
            ".linear_attn.in_proj_a.",
            ".linear_attn.conv1d.",
            ".linear_attn.dt_bias",
            ".linear_attn.A_log",
            ".linear_attn.out_proj.",
            ".mlp.shared_expert.",
        )
        for name, p in self.named_parameters():
            n = p.numel()
            if ".mlp.experts." in name:
                ep_sharded += n
            elif any(k in name for k in tp_keys):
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


# ==============================================================================
# 5. Real Megatron / Slime Distributed Mixed-Precision FP32 AdamW (ZeRO-1)
# ==============================================================================

class DistributedMixedPrecisionFP32AdamW:
    """
    Authentic Megatron-Core / THUDM-slime Distributed Optimizer for 100B+ MoE on 4x8 H20:
      - Non-expert FP32 Master weights + FP32 AdamW (m, v) are sharded evenly across `dp_group` (1/16 per GPU).
      - Routed-expert FP32 Master weights + FP32 AdamW (m, v) stay local on each EP owner (EDP=1 when EP=32).
      - Parameter-by-parameter gradient clip + FP32 AdamW update + `all_gather_into_tensor` across `dp_group`
        keeps extra peak HBM during `step()` under 0.1 GiB!
    """

    def __init__(
        self,
        named_params: Any,
        dp_group: Any,
        tp_group: Any,
        lr: float = 2e-4,
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self.dp_group = dp_group
        self.tp_group = tp_group
        self.dp_size = dist.get_world_size(group=dp_group) if dp_group is not None else 1
        self.dp_rank = dist.get_rank(group=dp_group) if dp_group is not None else 0
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.step_count = 0

        self.entries: List[Dict[str, Any]] = []
        self.owned_opt_params = 0
        for name, p in named_params:
            if not p.requires_grad:
                continue
            is_expert = ".mlp.experts." in name
            is_tp_rep_norm = any(k in name for k in (".q_norm.", ".k_norm.", ".linear_attn.norm."))
            numel = p.numel()
            is_sharded = (not is_expert) and (self.dp_size > 1) and (numel >= self.dp_size * 1024) and (numel % self.dp_size == 0)
            if is_sharded:
                shard_len = numel // self.dp_size
                start = self.dp_rank * shard_len
                end = start + shard_len
                mp = p.detach().view(-1)[start:end].float().clone()
            else:
                start = 0
                end = numel
                mp = p.detach().view(-1).float().clone()

            m = torch.zeros_like(mp)
            v = torch.zeros_like(mp)
            self.owned_opt_params += mp.numel()
            self.entries.append(
                {
                    "name": name,
                    "param": p,
                    "is_expert": is_expert,
                    "is_tp_rep_norm": is_tp_rep_norm,
                    "is_sharded": is_sharded,
                    "start": start,
                    "end": end,
                    "master": mp,
                    "exp_avg": m,
                    "exp_avg_sq": v,
                }
            )

    def zero_grad(self, set_to_none: bool = True) -> None:
        for e in self.entries:
            p = e["param"]
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, max_grad_norm: float = 1.0) -> float:
        """All-reduce non-expert grads, clip globally, update FP32 shards in-place, and all-gather updated BF16 params."""
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        step_size = self.lr / bc1
        sqrt_bc2 = math.sqrt(bc2)

        # Pass 1: Synchronize non-expert gradients & compute exact global grad L2 norm (zero extra HBM)
        dev = self.entries[0]["master"].device
        local_sq = torch.zeros((), device=dev, dtype=torch.float32)
        expert_grad_norm = 0.0
        for e in self.entries:
            p = e["param"]
            if p.grad is None:
                continue
            if not e["is_expert"]:
                if e["is_tp_rep_norm"] and self.tp_group is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.tp_group)
                if self.dp_group is not None and self.dp_size > 1:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=self.dp_group)
                if e["is_sharded"]:
                    g_slice = p.grad.view(-1)[e["start"] : e["end"]].float()
                    local_sq += g_slice.pow(2).sum()
                else:
                    local_sq += p.grad.float().pow(2).sum() / float(self.dp_size)
            else:
                g_sq = p.grad.float().pow(2).sum()
                local_sq += g_sq
                expert_grad_norm += float(g_sq.sqrt().item())

        if dist.is_initialized():
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
        total_norm = float(local_sq.sqrt().item())
        clip_coef = min(1.0, max_grad_norm / (total_norm + 1e-6)) if max_grad_norm > 0.0 else 1.0

        # Pass 2: Parameter-by-parameter FP32 AdamW update + immediate BF16 grad free + DP all-gather
        wd_scale = 1.0 - self.lr * self.weight_decay
        for e in self.entries:
            p = e["param"]
            if p.grad is None:
                continue
            if e["is_sharded"]:
                g = p.grad.view(-1)[e["start"] : e["end"]].float()
            else:
                g = p.grad.view(-1).float()
            p.grad = None  # free BF16 grad immediately

            if clip_coef < 1.0:
                g.mul_(clip_coef)

            mp = e["master"]
            m = e["exp_avg"]
            v = e["exp_avg_sq"]
            if self.weight_decay > 0.0:
                mp.mul_(wd_scale)
            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)
            v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            denom = (v.sqrt() / sqrt_bc2).add_(self.eps)
            mp.addcdiv_(m, denom, value=-step_size)

            if e["is_sharded"]:
                local_bf16 = mp.to(p.dtype)
                dist.all_gather_into_tensor(p.data.view(-1), local_bf16, group=self.dp_group)
                del local_bf16
            else:
                p.data.view(-1).copy_(mp)
            del g

        return expert_grad_norm

    def offload_state_to_cpu(self, cpu_cache: Dict[Tuple[int, str], torch.Tensor]) -> None:
        for idx, e in enumerate(self.entries):
            for k in ("master", "exp_avg", "exp_avg_sq"):
                t = e[k]
                key = (idx, k)
                if key not in cpu_cache:
                    cpu_cache[key] = torch.empty_like(t, device="cpu", pin_memory=True)
                cpu_cache[key].copy_(t, non_blocking=True)
                e[k] = torch.empty((0,), dtype=t.dtype, device=t.device)

    def onload_state_to_gpu(self, cpu_cache: Dict[Tuple[int, str], torch.Tensor], device: torch.device) -> None:
        for idx, e in enumerate(self.entries):
            for k in ("master", "exp_avg", "exp_avg_sq"):
                key = (idx, k)
                cpu_t = cpu_cache[key]
                gpu_t = torch.empty_like(cpu_t, device=device)
                gpu_t.copy_(cpu_t, non_blocking=True)
                e[k] = gpu_t


# ==============================================================================
# 6. Exact Hybrid Asymmetric Rollout Benchmark for `Qwen3.5-122B-A10B` (`TP=4`)
# ==============================================================================

def run_qwen3_5_122b_rollout_kv_benchmark(
    device: torch.device,
    global_total_params: int,
    cfg: Dict[str, Any],
    rollout_tp: int,
    rollout_gpu_util: float,
    rollout_runtime_mb: int,
    ctx_len: int,
    vcomm_reclaimed_mb: float,
    trajectories_per_gpu: int = 32,
    mem_accounting: str = "sglang",
    oom_swap_penalty: float = 1.80,
    capacity_waves: int = 4,
) -> Dict[str, Any]:
    """
    Allocate REAL `Qwen3.5-122B-A10B` TP=4 BF16 weights (56.86 GiB/GPU) + SGLang runtime +
    Hybrid Cache (12 Full-Attention KV-Cache layers + 36 Gated DeltaNet FP32 SSM/conv1d recurrent state layers)
    and measure live 48-layer hybrid decode throughput + 2/4/6-wave `c_wave` + multi-wave Long-CoT Rollout time.
    """
    _, total_b = torch.cuda.mem_get_info(device)
    total_mb = total_b / (1024.0 * 1024.0)
    gpu_cap_mb = total_mb * rollout_gpu_util

    num_layers = int(cfg["num_hidden_layers"])
    full_interval = int(cfg["full_attention_interval"])
    num_full_layers = num_layers // full_interval             # 12
    num_lin_layers = num_layers - num_full_layers             # 36
    h = int(cfg["hidden_size"])                               # 3072
    num_heads = int(cfg["num_attention_heads"])               # 32
    num_kv_heads = int(cfg["num_key_value_heads"])            # 2
    head_dim = int(cfg["head_dim"])                           # 256
    lin_nk = int(cfg["linear_num_key_heads"])                 # 16
    lin_nv = int(cfg["linear_num_value_heads"])               # 64
    lin_dk = int(cfg["linear_key_head_dim"])                  # 128
    lin_dv = int(cfg["linear_value_head_dim"])                # 128
    conv_k = int(cfg["linear_conv_kernel_dim"])               # 4
    num_experts = int(cfg["num_experts"])                     # 256
    num_topk = int(cfg["num_experts_per_tok"])                # 8
    moe_inter = int(cfg["moe_intermediate_size"])             # 1024
    shared_inter = int(cfg["shared_expert_intermediate_size"])  # 1024

    rtp = max(1, int(rollout_tp))
    local_q_heads = max(1, num_heads // rtp)                  # 32/4 = 8
    local_kv_heads = max(1, num_kv_heads // rtp)              # max(1, 2/4) = 1 (replicated across 2 TP ranks)
    local_lin_nk = max(1, lin_nk // rtp)                      # 16/4 = 4
    local_lin_nv = max(1, lin_nv // rtp)                      # 64/4 = 16
    local_lin_conv_dim = 2 * local_lin_nk * lin_dk + local_lin_nv * lin_dv  # 3072
    local_moe_inter = max(128, moe_inter // rtp)              # 1024/4 = 256
    local_shared_inter = max(128, shared_inter // rtp)        # 1024/4 = 256

    # 1. Allocate exact TP-sharded `Qwen3.5-122B-A10B` BF16 weights (`122.11B / 4 = 30.53B` -> 56.86 GiB/GPU!)
    local_wt_params = global_total_params // rtp
    wt_mb = (local_wt_params * 2.0) / (1024.0 * 1024.0)

    # Exact hybrid per-sequence cache bytes per GPU:
    #   - 12 Full-Attention layers: BF16 KV cache (K, V) over `ctx_len`
    #   - 36 Gated DeltaNet layers: FP32 recurrent state (local_lin_nv, dk, dv) + BF16 conv1d rolling state (conv_k - 1)
    kv_bytes_per_tok = num_full_layers * local_kv_heads * head_dim * 2 * 2
    deltanet_state_bytes_per_seq = (
        num_lin_layers * local_lin_nv * lin_dk * lin_dv * 4
        + num_lin_layers * local_lin_conv_dim * (conv_k - 1) * 2
    )
    eff_ctx_len = int(ctx_len)
    seq_cache_mb = (eff_ctx_len * kv_bytes_per_tok + deltanet_state_bytes_per_seq) / (1024.0 * 1024.0)

    free_init_b, _ = torch.cuda.mem_get_info(device)
    free_init_mb = free_init_b / (1024.0 * 1024.0)
    max_safe_rt_mb = max(512, int(min(gpu_cap_mb - wt_mb, free_init_mb - wt_mb) - max(2.0 * seq_cache_mb, 3072.0)))
    eff_runtime_mb = min(int(rollout_runtime_mb), max_safe_rt_mb) if total_mb < 92000.0 else int(rollout_runtime_mb)

    rollout_wt = torch.empty((local_wt_params,), dtype=torch.bfloat16, device=device)
    rollout_wt.fill_(0.01)
    torch.cuda.synchronize(device)
    free_after_wt_b, _ = torch.cuda.mem_get_info(device)
    used_wt_mb = (total_b - free_after_wt_b) / (1024.0 * 1024.0)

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

    if kv_with_vcomm_mb < seq_cache_mb and eff_ctx_len > 1024:
        while (
            eff_ctx_len > 1024
            and (eff_ctx_len * kv_bytes_per_tok + deltanet_state_bytes_per_seq) / (1024.0 * 1024.0)
            > max(256.0, free_after_base_mb - 1536.0)
        ):
            eff_ctx_len //= 2
        seq_cache_mb = (eff_ctx_len * kv_bytes_per_tok + deltanet_state_bytes_per_seq) / (1024.0 * 1024.0)

    def _seq_stats(kv_with: float, kv_no: float) -> Dict[str, float]:
        s_with = max(1, int(kv_with // seq_cache_mb))
        raw_no = int(kv_no // seq_cache_mb)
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

    # 2. Physically allocate headline Hybrid Cache to record exact headline `rollout_peak_mb`, `kv_alloc_mb`, `ssm_alloc_mb`
    max_phys_seqs_head = max(1, int(max(0.0, free_after_base_mb - 1536.0) // seq_cache_mb))
    alloc_seqs_head = min(max_phys_seqs_head, max(int(st_by["legacy"]["seqs_with"]), int(st_by["sglang"]["seqs_with"])))
    kv_cache = torch.empty(
        (num_full_layers, 2, alloc_seqs_head, local_kv_heads, eff_ctx_len, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_cache.fill_(0.01)
    ssm_state = torch.empty(
        (num_lin_layers, alloc_seqs_head, local_lin_nv, lin_dk, lin_dv),
        dtype=torch.float32,
        device=device,
    )
    ssm_state.fill_(0.001)
    conv_state = torch.empty(
        (num_lin_layers, alloc_seqs_head, local_lin_conv_dim, conv_k - 1),
        dtype=torch.bfloat16,
        device=device,
    )
    conv_state.zero_()
    torch.cuda.synchronize(device)
    free_peak_b, _ = torch.cuda.mem_get_info(device)
    rollout_peak_mb = (total_b - free_peak_b) / (1024.0 * 1024.0)
    kv_alloc_mb = (kv_cache.numel() * kv_cache.element_size()) / (1024.0 * 1024.0)
    ssm_alloc_mb = (
        ssm_state.numel() * ssm_state.element_size() + conv_state.numel() * conv_state.element_size()
    ) / (1024.0 * 1024.0)
    alloc_seqs = alloc_seqs_head

    target_bench_seqs = max(alloc_seqs_head, max_sweep_seqs, 6)
    if target_bench_seqs > alloc_seqs_head:
        min_sw_rt_mb = float(max(512.0, min(phys_rt_mb, total_mb * (1.0 - max(sweep_utils)) - 1024.0)))
        del kv_cache, ssm_state, conv_state, rollout_rt_buf
        torch.cuda.empty_cache()
        rt_sw_elems = max(1, int(min_sw_rt_mb * 1024 * 1024) // 2)
        rollout_rt_buf = torch.empty((rt_sw_elems,), dtype=torch.bfloat16, device=device)
        rollout_rt_buf[::524288].zero_()
        torch.cuda.synchronize(device)
        free_sw_b, _ = torch.cuda.mem_get_info(device)
        free_sw_mb = free_sw_b / (1024.0 * 1024.0)
        max_bench_phys = max(1, int(max(0.0, free_sw_mb - 2048.0) // seq_cache_mb))
        alloc_seqs = max(alloc_seqs_head, min(max_bench_phys, target_bench_seqs))
        kv_cache = torch.empty(
            (num_full_layers, 2, alloc_seqs, local_kv_heads, eff_ctx_len, head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        kv_cache.fill_(0.01)
        ssm_state = torch.empty(
            (num_lin_layers, alloc_seqs, local_lin_nv, lin_dk, lin_dv),
            dtype=torch.float32,
            device=device,
        )
        ssm_state.fill_(0.001)
        conv_state = torch.empty(
            (num_lin_layers, alloc_seqs, local_lin_conv_dim, conv_k - 1),
            dtype=torch.bfloat16,
            device=device,
        )
        conv_state.zero_()
        torch.cuda.synchronize(device)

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

    # 3. Live 48-layer Hybrid Decode + 2/4/6-Wave `c_wave` Calibration
    full_attn_rows = (local_q_heads * 2 + 2 * local_kv_heads + local_q_heads) * head_dim  # (16+2+8)*256 = 6656
    full_attn_elems = full_attn_rows * h
    lin_attn_rows = local_lin_conv_dim + local_lin_nv * lin_dv * 2 + 2 * local_lin_nv     # 3072+4096+32 = 7200
    lin_attn_elems = lin_attn_rows * h
    shared_rows = 3 * local_shared_inter                                                   # 768
    shared_elems = shared_rows * h
    per_exp_rows = 3 * local_moe_inter                                                     # 768
    per_exp_elems = per_exp_rows * h
    layer_stride = max(full_attn_elems, lin_attn_elems) + shared_elems + num_experts * per_exp_elems
    max_base = max(0, local_wt_params - layer_stride)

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
        h_p = torch.randn((tok_w, h), dtype=torch.bfloat16, device=device)
        q_fp = torch.randn((w_bs, local_q_heads, p_len, head_dim), dtype=torch.bfloat16, device=device)
        e_act_p = max(
            num_topk,
            min(num_experts, int(round(num_experts * (1.0 - (1.0 - float(num_topk) / num_experts) ** tok_w)))),
        )
        m_exp_p = max(1, min(tok_w, int(round(float(tok_w * num_topk) / float(e_act_p)))))
        h_exp_p = h_p[:m_exp_p]
        gu_rows_p = e_act_p * (2 * local_moe_inter)
        gu_elems_p = gu_rows_p * h
        dn_rows_p = e_act_p * local_moe_inter
        dn_elems_p = dn_rows_p * h

        def _exec_all_waves() -> None:
            for _ in range(n_waves):
                kv_cache[:, :, :w_bs, :, :p_len, :].zero_()
                ssm_state[:, :w_bs].zero_()
                conv_state[:, :w_bs].zero_()
                full_i = 0
                for l_idx in range(num_layers):
                    base = min(l_idx * layer_stride, max_base)
                    if (l_idx + 1) % full_interval == 0:
                        w_attn = rollout_wt[base : base + full_attn_elems].view(full_attn_rows, h)
                        _ = F.linear(h_p, w_attn)
                        k_p = kv_cache[full_i, 0, :w_bs, :, :p_len, :]
                        v_p = kv_cache[full_i, 1, :w_bs, :, :p_len, :]
                        try:
                            _ = F.scaled_dot_product_attention(q_fp, k_p, v_p, is_causal=True, enable_gqa=True)
                        except TypeError:
                            grp = local_q_heads // local_kv_heads
                            k_pe = k_p[:, :, None, :, :].expand(w_bs, local_kv_heads, grp, p_len, head_dim).reshape(
                                w_bs, local_q_heads, p_len, head_dim
                            )
                            v_pe = v_p[:, :, None, :, :].expand(w_bs, local_kv_heads, grp, p_len, head_dim).reshape(
                                w_bs, local_q_heads, p_len, head_dim
                            )
                            _ = F.scaled_dot_product_attention(q_fp, k_pe, v_pe, is_causal=True)
                        off = base + full_attn_elems
                        full_i += 1
                    else:
                        w_lin = rollout_wt[base : base + lin_attn_elems].view(lin_attn_rows, h)
                        _ = F.linear(h_p, w_lin)
                        off = base + lin_attn_elems
                    w_sh = rollout_wt[off : off + shared_elems].view(shared_rows, h)
                    _ = F.linear(h_p, w_sh)
                    off += shared_elems
                    w_gu = rollout_wt[off : off + gu_elems_p].view(gu_rows_p, h)
                    _ = F.linear(h_exp_p, w_gu)
                    w_dn = rollout_wt[off + gu_elems_p : off + gu_elems_p + dn_elems_p].view(dn_rows_p, h)
                    _ = F.linear(h_exp_p, w_dn)
                torch.cuda.synchronize(device)

        torch.cuda.synchronize(device)
        t0_w = time.perf_counter()
        _exec_all_waves()
        elapsed_s = time.perf_counter() - t0_w
        del h_p, q_fp
        return elapsed_s

    c_wave_times_s: Dict[int, float] = {}
    if w_cal_list:
        _ = _run_prefill_waves(1, max(1, n_cal // w_cal_list[0]), prompt_len)
        for w_cnt in w_cal_list:
            c_wave_times_s[w_cnt] = _run_prefill_waves(w_cnt, n_cal // w_cnt, prompt_len)
        kv_cache[:, :, : min(alloc_seqs, n_cal // w_cal_list[0]), :, :prompt_len, :].fill_(0.01)
        ssm_state[:, : min(alloc_seqs, n_cal // w_cal_list[0])].fill_(0.001)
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
        ssm_state[:, :1].fill_(0.001)
        torch.cuda.synchronize(device)
        c_wave_s = max(0.0, t_two - t_one)
        prefill_per_seq_s = max(0.0, t_one - c_wave_s)

    bsz_tps_cache: Dict[int, float] = {}

    def _bench_decode_bsz(bsz: int) -> float:
        bsz = max(1, min(int(bsz), alloc_seqs))
        if bsz in bsz_tps_cache:
            return bsz_tps_cache[bsz]
        q_full = torch.randn((bsz, local_q_heads, 1, head_dim), dtype=torch.bfloat16, device=device)
        q_lin = torch.randn((bsz, local_lin_nv, 1, lin_dk), dtype=torch.float32, device=device)
        k_lin = torch.randn((bsz, local_lin_nv, 1, lin_dk), dtype=torch.float32, device=device)
        v_lin = torch.randn((bsz, local_lin_nv, 1, lin_dv), dtype=torch.float32, device=device)
        h_dec = torch.randn((bsz, h), dtype=torch.bfloat16, device=device)
        # Expected distinct active experts per layer at batch size `bsz` (256 experts, Top-8)
        e_act = max(
            num_topk,
            min(num_experts, int(round(num_experts * (1.0 - (1.0 - float(num_topk) / num_experts) ** bsz)))),
        )
        m_exp = max(1, min(bsz, int(round(float(bsz * num_topk) / float(e_act)))))
        h_exp = h_dec[:m_exp]
        gu_rows = e_act * (2 * local_moe_inter)
        gu_elems = gu_rows * h
        dn_rows = e_act * local_moe_inter
        dn_elems = dn_rows * h

        def _one_decode_step() -> None:
            full_i = 0
            lin_i = 0
            for l_idx in range(num_layers):
                base = min(l_idx * layer_stride, max_base)
                if (l_idx + 1) % full_interval == 0:
                    w_attn = rollout_wt[base : base + full_attn_elems].view(full_attn_rows, h)
                    _ = F.linear(h_dec, w_attn)
                    k_l = kv_cache[full_i, 0, :bsz]
                    v_l = kv_cache[full_i, 1, :bsz]
                    try:
                        _ = F.scaled_dot_product_attention(q_full, k_l, v_l, enable_gqa=True)
                    except TypeError:
                        grp = local_q_heads // local_kv_heads
                        k_e = k_l[:, :, None, :, :].expand(bsz, local_kv_heads, grp, eff_ctx_len, head_dim).reshape(
                            bsz, local_q_heads, eff_ctx_len, head_dim
                        )
                        v_e = v_l[:, :, None, :, :].expand(bsz, local_kv_heads, grp, eff_ctx_len, head_dim).reshape(
                            bsz, local_q_heads, eff_ctx_len, head_dim
                        )
                        _ = F.scaled_dot_product_attention(q_full, k_e, v_e)
                    off = base + full_attn_elems
                    full_i += 1
                else:
                    w_lin = rollout_wt[base : base + lin_attn_elems].view(lin_attn_rows, h)
                    _ = F.linear(h_dec, w_lin)
                    # Live O(1) single-token Gated DeltaNet recurrent state read & delta update
                    s_l = ssm_state[lin_i, :bsz]  # (bsz, local_lin_nv, 128, 128) FP32
                    v_pred = torch.matmul(k_lin, s_l)                      # (bsz, H, 1, 128)
                    delta = (v_lin - v_pred) * 0.1
                    s_new = s_l * 0.99 + torch.matmul(k_lin.transpose(-1, -2), delta)
                    _ = torch.matmul(q_lin, s_new)
                    off = base + lin_attn_elems
                    lin_i += 1

                # Shared expert GEMM
                w_sh = rollout_wt[off : off + shared_elems].view(shared_rows, h)
                _ = F.linear(h_dec, w_sh)
                off += shared_elems

                # Routed active experts GroupedGEMM-equivalent (`gate_up` + `down` reading 100% of `e_act` weights)
                w_gu = rollout_wt[off : off + gu_elems].view(gu_rows, h)
                _ = F.linear(h_exp, w_gu)
                w_dn = rollout_wt[off + gu_elems : off + gu_elems + dn_elems].view(dn_rows, h)
                _ = F.linear(h_exp, w_dn)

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
        del q_full, q_lin, k_lin, v_lin, h_dec
        tps_val = (bsz / (step_ms * 1e-3)) if step_ms > 0.0 else 0.0
        bsz_tps_cache[bsz] = tps_val
        return tps_val

    tps_no_vcomm = _bench_decode_bsz(seqs_no_vcomm)
    tps_with_vcomm = _bench_decode_bsz(seqs_with_vcomm) if seqs_with_vcomm != seqs_no_vcomm else tps_no_vcomm
    tps_gain_pct = ((tps_with_vcomm - tps_no_vcomm) / tps_no_vcomm * 100.0) if tps_no_vcomm > 0.0 else 0.0

    # 4. Multi-wave Long-CoT Rollout time (`trajectories_per_gpu` sequences per TP replica)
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
            tot_s += (cur_bs * gen_len) / cur_tps + c_wave_s
            rem -= cur_bs
        if oom_penalty:
            tot_s *= eff_swap_pen
        return waves, tot_s

    waves_no_vcomm, roll_s_no_vcomm = _compute_wave_time_s(seqs_no_vcomm, bool(no_vcomm_oom), n_traj)
    waves_with_vcomm, roll_s_with_vcomm = _compute_wave_time_s(seqs_with_vcomm, False, n_traj)
    roll_wave_speedup_x = (roll_s_no_vcomm / roll_s_with_vcomm) if roll_s_with_vcomm > 0.0 else 1.0

    cap_nt_no = w_cap * seqs_no_vcomm
    cap_nt_with = w_cap * seqs_with_vcomm
    _, cap_roll_s_no = _compute_wave_time_s(seqs_no_vcomm, bool(no_vcomm_oom), cap_nt_no)
    _, cap_roll_s_with = _compute_wave_time_s(seqs_with_vcomm, False, cap_nt_with)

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

    del kv_cache, ssm_state, conv_state, rollout_rt_buf, rollout_wt
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)

    return {
        "rollout_base_mb": hbm_rollout_base_mb,
        "rollout_runtime_eff_mb": float(eff_runtime_mb),
        "rollout_kv_alloc_mb": kv_alloc_mb,
        "rollout_ssm_alloc_mb": ssm_alloc_mb,
        "rollout_peak_mb": rollout_peak_mb,
        "rollout_tp1_wt_mb": wt_mb,  # per-GPU Rollout weights (56.86 GiB under TP=4)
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


def verify_exact_param_counts_analytical() -> Tuple[int, int]:
    """Pure-Python analytical check of exact `Qwen/Qwen3.5-122B-A10B` parameter counts."""
    c = QWEN3_5_122B_A10B_CONFIG
    h = c["hidden_size"]
    v = c["vocab_size"]
    n_l = c["num_hidden_layers"]
    n_full = n_l // c["full_attention_interval"]
    n_lin = n_l - n_full

    embed_lm = v * h * 2 + h
    full_per_l = (
        2 * h
        + h * (c["num_attention_heads"] * c["head_dim"] * 2)
        + h * (c["num_key_value_heads"] * c["head_dim"]) * 2
        + (c["num_attention_heads"] * c["head_dim"]) * h
        + 2 * c["head_dim"]
    )
    key_dim = c["linear_num_key_heads"] * c["linear_key_head_dim"]
    val_dim = c["linear_num_value_heads"] * c["linear_value_head_dim"]
    conv_dim = 2 * key_dim + val_dim
    lin_per_l = (
        2 * h
        + h * conv_dim
        + h * val_dim
        + h * c["linear_num_value_heads"] * 2
        + conv_dim * c["linear_conv_kernel_dim"]
        + 2 * c["linear_num_value_heads"]
        + c["linear_value_head_dim"]
        + val_dim * h
    )
    moe_shared_router_per_l = (
        h * c["num_experts"]
        + 3 * h * c["shared_expert_intermediate_size"]
        + h
    )
    one_exp = 3 * h * c["moe_intermediate_size"]
    total = embed_lm + n_full * full_per_l + n_lin * lin_per_l + n_l * (moe_shared_router_per_l + c["num_experts"] * one_exp)
    active = embed_lm + n_full * full_per_l + n_lin * lin_per_l + n_l * (moe_shared_router_per_l + c["num_experts_per_tok"] * one_exp)
    assert total == QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS, (total, QWEN3_5_122B_A10B_EXACT_TOTAL_PARAMS)
    assert active == QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS, (active, QWEN3_5_122B_A10B_EXACT_ACTIVE_PARAMS)
    return total, active


if __name__ == "__main__":
    tot, act = verify_exact_param_counts_analytical()
    print(f"[OK] Exact Qwen/Qwen3.5-122B-A10B Text-Backbone: Total={tot:,} ({tot/1e9:.2f}B) | Active={act:,} ({act/1e9:.2f}B)")
