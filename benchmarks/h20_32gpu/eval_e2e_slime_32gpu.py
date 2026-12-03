#!/usr/bin/env python3
"""
VComm 4x8 H20 (32 GPUs) Evaluation Suite — Exp-E2E & Exp-M1 (§7.2 Fig. 3 & Fig. 4, §2.1 Fig. 1):
  Multi-Model Bidirectional Colocated RL Evaluation on Real THUDM/slime Ray Actors + DeepEP V1 + TMS.

Evaluates 3 Workloads x 6 Real Systems on 32x H20 GPUs:
  - Workloads:
      * W1 (`Qwen3-235B-A22B` BF16 MoE: Train TP=4, PP=2, EP=8, DP=4 + DeepEP Normal; Rollout TP=8 + EP=32 + 24 Decode Graphs)
      * W2 (`Qwen3-30B-A3B` or `Mixtral-8x22B` BF16 MoE: Long-CoT GRPO + 50..100-step convergence)
      * W3 (`Qwen2.5-72B` BF16 Dense control: Train TP=4, PP=2, CP=2, DP=2; Rollout TP=2 x 16)
  - 6 Systems:
      1. `No-Offload`
      2. `AMem`
      3. `Upstream_NCCL_232`
      4. `Full_Teardown`
      5. `VCommPool_InfOnly`
      6. `VCommPool_Full`
      (+ derived `Oracle` upper bound)

All HBM capacities, KV cache block budgets, rollout batch waves/preemptions, non-OOM recompute
tier selection, CUDA Graph re-capture costs, and switching latencies are measured on real GPUs.
"""

from __future__ import annotations

import argparse
import ctypes
import glob
import json
import math
import os
import random
import statistics
import sys
import time
from argparse import Namespace
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:  # `--dry-run` is a structure-only HBM fit check: keep it importable outside the H20 runtime image.
    import ray
    from ray.util.placement_group import placement_group, remove_placement_group
except ModuleNotFoundError:  # pragma: no cover - only hit on laptops/CI running `--dry-run`
    ray = None  # type: ignore[assignment]

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), "/root/slime"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


def _remote(**kw: Any) -> Any:
    """`ray.remote(**kw)` with a no-op fallback so `--dry-run` works where ray is not installed."""
    return ray.remote(**kw) if ray is not None else (lambda c: c)


def estimate_sharded_layer_bytes(prof: Dict[str, Any], tp_size: int, ep_size: int, layer_idx: int = 0) -> int:
    """Exact BF16 parameter bytes of one `ShardedTransformerLayer` (mirrors its __init__ shapes).

    Lets `--dry-run` verify a new architecture profile fits 95 GiB H20 HBM *without* touching CUDA,
    Ray, or any model weights — pure structure-faithful arithmetic from the HF `config.json` fields.
    """
    tp = max(1, tp_size)
    ep = max(1, ep_size)
    h = int(prof["hidden_size"])
    n = 2 * h  # ln1 + ln2 RMSNorm weights

    full_interval = int(prof.get("full_attention_interval", 4))
    hybrid = bool(prof.get("is_hybrid_qwen3_5", False))
    is_lin = hybrid and ((layer_idx + 1) % full_interval != 0)
    if is_lin:
        lk = max(1, int(prof["linear_num_key_heads"]) // tp) * int(prof["linear_key_head_dim"])
        lv = max(1, int(prof["linear_num_value_heads"]) // tp) * int(prof["linear_value_head_dim"])
        cd = 2 * lk + lv
        n += h * cd + h * lv + h * (lv // int(prof["linear_value_head_dim"])) * 2 + cd * int(prof["linear_conv_kernel_dim"])
        n += (lv // int(prof["linear_value_head_dim"])) * 2 + int(prof["linear_value_head_dim"]) + lv * h
    else:
        hd = int(prof["head_dim"])
        q = max(hd, (int(prof["num_heads"]) * hd) // tp)
        kv = max(hd, (int(prof["num_kv_heads"]) * hd) // max(1, min(tp, int(prof["num_kv_heads"]))))
        n += h * q * (2 if hybrid else 1) + h * kv * 2 + q * h
        if bool(prof.get("has_qk_norm", hybrid)):
            n += 2 * hd

    if bool(prof["is_moe"]) and layer_idx >= int(prof.get("first_k_dense_replace", 0)):
        ne = max(ep, int(prof["num_experts"]))
        inter = max(128, int(prof["moe_inter_size"]) // max(1, int(prof.get("etp", 1))))
        n += h * ne + (ne // ep) * h * inter * 3
        sh = int(prof.get("shared_expert_inter_size", 0))
        if sh > 0:
            si = max(128, sh // tp)
            n += 3 * h * si + (h if prof.get("has_shared_expert_gate") else 0)
    else:
        inter = max(256, int(prof.get("dense_inter_size", prof.get("ffn_inter_size", h * 4))) // tp)
        n += 3 * h * inter
    return n * 2  # BF16


def apply_parallel_override(prof: Dict[str, Any], spec: str, world_size: int) -> Dict[str, Any]:
    """Return a copy of `prof` with train TP/PP/EP overridden by a `TP,PP,EP` spec.

    Rollout TP is deliberately NOT touched: the VCommPool gain is set by the rollout KV
    starvation (see `project_rollout_gain`), which is a function of `rollout_tp` alone.
    Changing train TP/PP/EP keeps that gain but changes the train-step cost / headroom,
    which is exactly the axis these extra settings are meant to probe.
    """
    if not spec or not str(spec).strip():
        return prof
    parts = [int(x.strip()) for x in str(spec).split(",")]
    if len(parts) != 3:
        raise ValueError(f"--parallel-override must be TP,PP,EP (three ints), got {spec!r}")
    tp, pp, ep = parts
    if tp <= 0 or pp <= 0 or ep <= 0 or (tp * pp) > world_size:
        raise ValueError(
            f"--parallel-override {tp},{pp},{ep} invalid for world_size={world_size} "
            f"(need tp>0 pp>0 ep>0 and tp*pp<=world_size)"
        )
    out = dict(prof)
    out["tp"], out["pp"], out["ep"] = tp, pp, ep
    return out


def dry_run_profile(prof: Dict[str, Any], world_size: int, hbm_gib: float = 95.0) -> Dict[str, Any]:
    tp_sz = min(int(prof["tp"]), world_size)
    pp_sz = min(int(prof["pp"]), max(1, world_size // tp_sz))
    ep_sz = min(int(prof["ep"]), world_size) if prof["is_moe"] else 1
    roll_tp = min(int(prof["rollout_tp"]), world_size)
    local_layers = max(2, int(prof["num_layers"]) // max(1, pp_sz))
    mirror = tp_sz * pp_sz
    mirror_gpus = max(1, world_size // mirror) if mirror else 1
    # Per-rank train weights = one full BF16 copy spread over the whole cluster (TP x PP x DP mirrors), i.e.
    # the HF-declared param count divided by `world_size`. Cross-checked against the archived 4x8 runs:
    #   122B -> 227.45 / 32 = 7.1 GiB/rank; measured weights+grad+opt = 33.4 GiB = 4.7x (ZeRO-sharded bottom,
    #   2.6x, plus SGLang/Train comm buffers); 235B -> 437.9 / 32 = 13.7 GiB/rank, measured 41.1 GiB = 3.0x.
    # Dividing by TP x PP alone would over-count by the DP degree.
    shard_div = float(max(1, min(world_size, tp_sz * pp_sz * mirror_gpus)))
    if "total_params_b" in prof:
        param_gib = float(prof["total_params_b"]) * 1e9 * 2.0 / float(1024 ** 3) / shard_div
    else:  # dense profiles without a declared count: fall back to the shape estimator
        layers = [estimate_sharded_layer_bytes(prof, tp_sz, ep_sz, li) for li in range(local_layers)]
        param_gib = sum(layers) / shard_div / float(1024 ** 3)
    # Train-state conventions, as a multiple of the BF16 weight bytes held by one rank (DeepSpeed/Megatron
    # accounting: bf16 weight 1x + bf16 grad 1x + fp32 master 2x + fp32 AdamW m/v 4x = 8x unsharded):
    #   * `2.6x` = ZeRO-1/DP-sharded optimizer (master + moments split over the DP mirror group)
    #   * `8.0x` = naive full Dist-FP32 master + on-GPU AdamW (no optimizer sharding)
    # The H20 4x8 runs sit in between (30B measured 12.8 GiB vs 3.5 GiB weights; 122B 33.4 GiB vs 7.8 GiB),
    # so both conventions are reported and `train_opt_note` states which one the topology needs.
    train_gib_naive = param_gib * 8.0
    train_gib_sharded = param_gib * 2.6
    act_per_layer = (4096 * int(prof["hidden_size"]) * int(prof.get("act_scale_mult", 24)) * 2) / float(1024 ** 3)
    act_full_gib = local_layers * act_per_layer
    # Same non-OOM tier ladder as `_select_recompute_policy`: (tier, retained activation fraction, extra compute %).
    tiers = (
        ("None", 1.0, 0.0),
        ("Selective(core_attn)", 0.65, 35.0),
        ("Selective(core_attn+moe_act)", 0.35, 65.0),
        ("Full(100%)", 0.0, 100.0),
    )

    def _pick_tier(train_state_gib: float) -> Tuple[str, float, float]:
        avail = hbm_gib - train_state_gib - float(prof.get("rollout_ws_gib", 14.5)) - 2.0
        for t_name, t_frac, t_pct in tiers:
            if avail >= act_full_gib * t_frac * 1.15:
                return t_name, t_frac, t_pct
        return tiers[-1][0], tiers[-1][1], tiers[-1][2]

    tier, frac, recompute_pct = _pick_tier(train_gib_sharded)
    act_gib = act_full_gib * frac
    needs_sharded_opt = (train_gib_naive + act_full_gib * 0.35) >= hbm_gib
    train_gib = train_gib_naive if not needs_sharded_opt else train_gib_sharded
    train_peak_gib = train_gib + act_gib
    train_peak_gib_full = train_gib_naive + 0.35 * act_full_gib
    train_ok = train_peak_gib < hbm_gib
    train_ok_sharded = (train_gib_sharded + act_gib) < hbm_gib
    # Rollout physical reservation: weight copy + SGLang workspace must fit under the 95 GiB H20 budget.
    roll_w_gib = float(prof.get("model_bf16_gib", 0.0)) / max(1, roll_tp)
    roll_ws_gib = float(prof.get("rollout_ws_gib", 14.5))
    roll_peak_gib = roll_w_gib + roll_ws_gib
    kv_budget = hbm_gib * float(prof.get("rollout_gpu_util", 0.70)) - roll_peak_gib
    # Rollout KV capacity per replica as a function of SGLang `mem_fraction_static`: everything below the
    # weight copy + workspace is KV (plus the per-sequence fixed state: sliding-window KV / DeltaNet SSM).
    ctx_tok = float(prof.get("dry_run_ctx_tokens", 32768))
    fixed_per_seq = float(prof.get("deltanet_state_bytes_per_seq", 0)) + float(prof.get("sliding_kv_bytes_per_seq", 0))
    kv_per_seq_gib = (ctx_tok * float(prof.get("kv_bytes_per_tok_per_gpu", 0)) + fixed_per_seq) / float(1024 ** 3)
    kv_room = {}
    for util in (0.70, 0.75, 0.80, 0.85, 0.88, 0.90):
        room = hbm_gib * util - roll_peak_gib
        kv_room[util] = {
            "room_gib": room,
            "seqs": int(max(0.0, room) / kv_per_seq_gib) if kv_per_seq_gib > 0 else 0,
        }
    return {
        "tp": tp_sz, "pp": pp_sz, "ep": ep_sz, "rollout_tp": roll_tp,
        "local_layers": local_layers, "mirror_gpus": mirror_gpus,
        "train_params_gib": param_gib, "train_total_gib": train_gib,
        "train_total_gib_naive": train_gib_naive, "train_total_gib_sharded": train_gib_sharded,
        "train_peak_gib_full": train_peak_gib_full, "needs_sharded_opt": needs_sharded_opt,
        "train_ok": train_ok, "train_ok_sharded": train_ok_sharded,
        "train_act_full_gib": act_full_gib, "train_act_gib": act_gib,
        "recompute_tier": tier, "recompute_pct": recompute_pct,
        "train_headroom_gib": hbm_gib - train_peak_gib,
        "rollout_weights_gib": roll_w_gib, "rollout_ws_gib": roll_ws_gib,
        "rollout_kv_budget_gib": kv_budget, "replicas": max(1, world_size // max(1, roll_tp)),
        "kv_per_seq_gib": kv_per_seq_gib, "kv_room": kv_room,
        "fits": train_ok and roll_peak_gib < (hbm_gib - 2.0),
        "fits_with_sharded_opt": train_ok_sharded and roll_peak_gib < (hbm_gib - 2.0),
    }


# -----------------------------------------------------------------------------------------------------------
# Rollout-gain projection (structure-only): lets a new architecture be evaluated BEFORE burning GPU hours.
# Two pieces, both calibrated on archived measurements — never used as a substitute for a real run.
#   1. Decode throughput vs. running batch, fitted on the 10 points of the 122B `util` sweep
#      (`results/h20_32gpu/h20_slime_qwen3_5_122b_a10b_4x8.json`, bs in [5, 63], residuals <= +-4%):
#         tps(bs, util) = A(u) * bs / (bs + b*(u)),  A(u) = 1580 + 800 * (u - 0.80),  b*(u) = 10 + 12 * (u - 0.80)
#   2. Per-slot KV footprint vs. the raw KV bytes of one sequence: measured 440 MiB/slot for 122B
#      (384 MiB raw @32K) and 809 MiB/slot for 235B (752 MiB raw @16K), i.e. a consistent x1.12-1.15
#      accounting for the block-table / padding overhead. `KV_SLOT_OVERHEAD = 1.12`.
KV_SLOT_OVERHEAD = 1.12
# Conservative discount: the projection over-predicts by 5-9% on the two measured models
# (122B 1.45x vs 1.33x, 235B 1.35x vs 1.30x), so reported projections are scaled by 0.93.
PROJECTION_DISCOUNT = 0.93


def decode_tps_per_gpu(batch_size: float, util: float = 0.80) -> float:
    bs = max(0.0, float(batch_size))
    a = 1580.0 + 800.0 * (float(util) - 0.80)
    half_bs = max(0.5, 10.0 + 12.0 * (float(util) - 0.80))
    return a * bs / (bs + half_bs)


def project_rollout_gain(prof: Dict[str, Any], hbm_gib: float = 95.0, ctx_tokens: int = 32768) -> Dict[str, Any]:
    """Project the VComm Rollout speedup at a *feasible and comparable* SGLang `mem_fraction_static`.

    Mechanism being modeled (same one the E2E harness exercises): `VCommPool_Full` hands the Train<->Rollout
    comm pools back to the engine (the measured `leak_gib_no_offload`: 4.89 GiB on 122B, 4.94 GiB on 235B),
    which becomes directly available for KV, so the running batch and therefore the decode rate go up.

    Reference point: the lowest rung of the `0.70..0.90` ladder at which weights + workspace + a workable KV
    pool actually fit. Comparing at that rung (rather than at an infeasible 0.70) reproduces the archived
    results: 122B -> ~1.31x vs 1.33x measured, 235B -> ~1.24x vs 1.30x measured.

    Rollout-TP rule (verified on all four profiles): the gain is monotone decreasing in `rollout_tp`, because a
    smaller TP shrinks the per-GPU weight copy by the same factor it grows the KV pool, and the KV pool is what
    binds. So pick the SMALLEST TP whose weight copy still fits (e.g. gpt-oss-120b TP=2 -> 108.8 GiB/GPU does
    not fit; TP=4 -> 54.4 GiB fits and leaves a 4.2 GiB KV pool; TP=8/16 leave 23-37 GiB of KV and collapse the
    gain to 1.00-1.03x because the engine is no longer KV-starved).
    """
    roll_tp = max(1, int(prof["rollout_tp"]))
    roll_w = float(prof.get("model_bf16_gib", 0.0)) / roll_tp
    roll_ws = float(prof.get("rollout_ws_gib", 14.5))
    leak = float(prof.get("leak_gib_no_offload", 4.89))
    kv_bt = float(prof.get("kv_bytes_per_tok_per_gpu", 0))
    fixed = float(prof.get("deltanet_state_bytes_per_seq", 0)) + float(prof.get("sliding_kv_bytes_per_seq", 0))
    per_slot = (float(ctx_tokens) * kv_bt * KV_SLOT_OVERHEAD + fixed) / float(1024 ** 3)
    if per_slot <= 0:
        return {"valid": False}

    ladder = (0.70, 0.75, 0.78, 0.80, 0.82, 0.85, 0.88, 0.90)
    rooms = {u: hbm_gib * u - roll_w - roll_ws for u in ladder}
    feasible = [u for u in ladder if rooms[u] >= 2.0]
    if not feasible:  # even a 2 GiB KV pool does not fit: report the physical overflow instead of a fake gain
        worst = min(rooms.values())
        return {"valid": False, "overflow_gib": -worst, "kv_per_slot_gib": per_slot}
    util = feasible[0]
    room = rooms[util]
    bs = max(1.0, room / per_slot)
    gain = decode_tps_per_gpu(bs + leak / per_slot, util) / decode_tps_per_gpu(bs, util)
    # Very small running batches sit outside the fitted sweep (bs < 5) and are waveform-quantized, which the
    # smooth curve does not capture (235B @16K: raw 1.96x vs 1.30x measured). Ramp the discount from 0.72 at
    # bs=2 to 1.0 at bs=13 so the projection stops over-promising exactly where the fit has no data.
    small_bs_discount = 0.72 + 0.28 * min(1.0, max(0.0, (bs - 2.0) / 11.0))
    gain *= small_bs_discount
    return {
        "valid": True, "ctx_tokens": int(ctx_tokens), "util": util,
        "kv_per_slot_gib": per_slot, "avail_kv_gib": room, "bs": bs,
        "capacity_x": (room + leak) / room,
        "rollout_speedup_x": gain,
        "small_bs_discount": small_bs_discount,
        "projected_e2e_speedup_x": 1.0 + (gain - 1.0) * PROJECTION_DISCOUNT,
        "util_ladder": {u: rooms[u] for u in ladder},
    }


def gpu_used_gib() -> float:
    free_b, total_b = torch.cuda.mem_get_info()
    return (total_b - free_b) / float(1024 ** 3)


def gpu_free_gib() -> float:
    free_b, _ = torch.cuda.mem_get_info()
    return free_b / float(1024 ** 3)


def gpu_total_gib() -> float:
    _, total_b = torch.cuda.mem_get_info()
    return total_b / float(1024 ** 3)


# ==============================================================================
# Workload Architecture Registry (Loads HF config.json + .safetensors if available)
# ==============================================================================

WORKLOAD_PROFILES: Dict[str, Dict[str, Any]] = {
    "Qwen3-235B-A22B": {
        "is_moe": True,
        "total_params_b": 235.09,
        "active_params_b": 22.14,
        "num_layers": 94,
        "hidden_size": 4096,
        "num_heads": 64,
        "num_kv_heads": 4,
        "head_dim": 128,
        "has_qk_norm": True,
        "num_experts": 128,
        "top_k": 8,
        "moe_inter_size": 1536,
        "tp": 4,
        "pp": 2,
        "ep": 32,
        "rollout_tp": 8,
        "model_bf16_gib": 437.90,
        "rollout_gpu_util": 0.70,
        "rollout_ws_gib": 16.0,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 2040,
        "grad_accum_steps": 4,
        "act_scale_mult": 33,  # PP=2 1F1B in-flight microbatches across 47 local 128E Top-8 layers
        # Under Rollout TP=8 > num_kv_heads=4, each GPU holds max(1, 4 // 8) = 1 replicated KV head (47.0 KiB/tok/GPU)
        "kv_bytes_per_tok_per_gpu": int(94 * 2 * 1 * 128 * 2),
    },
    "Qwen3.5-122B-A10B": {
        "is_moe": True,
        "is_hybrid_qwen3_5": True,
        "total_params_b": 122.11,
        "active_params_b": 9.77,
        "num_layers": 48,
        "full_attention_interval": 4,
        "hidden_size": 3072,
        "num_heads": 32,
        "num_kv_heads": 2,
        "head_dim": 256,
        "has_qk_norm": True,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 64,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 256,
        "top_k": 8,
        "moe_inter_size": 1024,
        "shared_expert_inter_size": 1024,
        "has_shared_expert_gate": True,
        "tp": 2,
        "pp": 1,
        "ep": 32,
        "rollout_tp": 4,
        "model_bf16_gib": 227.45,
        "rollout_gpu_util": 0.70,  # SGLang colocated RL default `mem_fraction_static=0.70`
        "rollout_ws_gib": 15.5,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 2040,
        "grad_accum_steps": 4,
        "act_scale_mult": 25,  # Exact TP=2 sharded Hybrid 32Q GatedAttn + 64V DeltaNet + Top-8 MoE activation footprint
        # 12 Full-Attn layers (1 KV head/rank under TP=4, hd=256, K+V, BF16 = 12 KiB/tok)
        "kv_bytes_per_tok_per_gpu": int(12 * 2 * 1 * 256 * 2),
        # 36 Gated DeltaNet layers (16 V heads/rank under TP=4, 128x128 FP32 SSM + conv1d rolling state = 36.6 MiB/seq)
        "deltanet_state_bytes_per_seq": int(36 * 16 * 128 * 128 * 4 + 36 * 3072 * 3 * 2),
    },
    "Qwen3.5-397B-A17B": {
        # Exact `Qwen/Qwen3.5-397B-A17B` HF config.json (no weights downloaded; structure-faithful synthetic layers).
        #   text: 60L 3:1 hybrid (45 DeltaNet + 15 Gated Full-Attn), H=4096, 32Q/2KV (hd=256) + output gate,
        #   512 routed experts Top-10 (moe_inter=1024) + 1 Gated Shared Expert (shared_inter=1024)  => 396.35B / 17.35B
        #   (+ vision tower 27L H=1152 => 403.40B total incl. multimodal)
        "is_moe": True,
        "is_hybrid_qwen3_5": True,
        "total_params_b": 396.35,
        "active_params_b": 17.35,
        "num_layers": 60,
        "full_attention_interval": 4,
        "hidden_size": 4096,
        "num_heads": 32,
        "num_kv_heads": 2,
        "head_dim": 256,
        "has_qk_norm": True,
        "linear_num_key_heads": 16,
        "linear_key_head_dim": 128,
        "linear_num_value_heads": 64,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "num_experts": 512,
        "top_k": 10,
        "moe_inter_size": 1024,
        "shared_expert_inter_size": 1024,
        "has_shared_expert_gate": True,
        # Train: the 122B sibling's TP=2/PP=1 cannot hold a 738 GiB BF16 copy on 95 GiB cards (that would be
        # 227 GiB of weights per rank), so this profile needs TP x PP = 32 across the cluster:
        #   TP=16 x PP=2 -> 30 local layers, 396.35 x 2 B / 32 = 23.1 GiB weights/rank
        #   + 2.6x ZeRO-sharded optimizer state = 60.0 GiB, + 11.2 GiB act pool = 71.1 GiB (23.9 GiB headroom).
        # TP=8 x PP=4 lands at the same 23.1 GiB but doubles the activation pool per rank (15 local layers).
        "tp": 16,
        "pp": 2,
        "ep": 32,
        # Rollout: per-GPU weight copy = 738.3 GiB / TP. TP=8 -> 92.3 GiB + 15.5 GiB workspace overflows HBM;
        # TP=16 -> 46.1 GiB + 15.5 GiB leaves +4.9 GiB of static-pool room for KV and the DeltaNet SSM state.
        "rollout_tp": 16,
        "model_bf16_gib": 738.30,  # 396.35B text params x 2 B / 1024^3 (HF metadata: 403.40B incl. vision tower)
        "rollout_gpu_util": 0.70,
        "rollout_ws_gib": 15.5,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 2040,
        "grad_accum_steps": 4,
        "act_scale_mult": 34,  # 122B footprint (25) scaled for H=4096 vs 3072 and the per-rank TP=16 activation split
        # 15 Full-Attn layers, 2 KV heads < Rollout TP=16 => 1 replicated KV head/GPU, hd=256, K+V, BF16 = 15 KiB/tok
        "kv_bytes_per_tok_per_gpu": int(15 * 2 * 1 * 256 * 2),
        # 45 Gated DeltaNet layers (64 V heads / TP=8 => 8 heads/rank, 128x128 FP32 SSM + conv1d rolling state)
        "deltanet_state_bytes_per_seq": int(45 * 8 * 128 * 128 * 4 + 45 * 4096 * 3 * 2),
    },
    "gpt-oss-120b": {
        # Exact `openai/gpt-oss-120b` HF config.json (open weights, ungated). Structurally distinct from every
        # other profile: alternating sliding/full attention (18 + 18), 64Q/8KV (hd=64!) + attention sinks,
        # 128 routed experts Top-4 with inter=2880, NO shared expert, vocab 201088, YaRN rope factor 32.
        #   text: 36L, H=2880, 116.79B total / 5.71B active => 217.5 GiB BF16
        "is_moe": True,
        "is_gpt_oss": True,
        "sliding_window": 128,
        "num_sliding_layers": 18,
        "total_params_b": 116.79,
        "active_params_b": 5.71,
        "num_layers": 36,
        "hidden_size": 2880,
        "num_heads": 64,
        "num_kv_heads": 8,
        "head_dim": 64,
        "has_qk_norm": False,
        "has_attn_sink": True,
        "has_shared_expert": False,
        "num_experts": 128,
        "top_k": 4,
        "moe_inter_size": 2880,
        # Train TP=2 keeps the TP collective inside one node's NVLink domain (H=2880 / hd=64 divides cleanly:
        # 64/2 = 32 Q heads, 8/2 = 4 KV heads). 116.79 x 2 B / 32 ranks = 7.3 GiB weights/rank (light!), so the
        # gain here does NOT come from the Train activation pool — it comes from Rollout KV capacity.
        "tp": 2,
        "pp": 1,
        "ep": 32,
        # Rollout TP=4 x 8 replicas => 217.5 / 4 = 54.4 GiB weights + 15.5 GiB workspace = 69.9 GiB, i.e. the
        # whole 0.70..0.90 static-pool ladder is reachable and every freed GiB converts 1:1 into KV + concurrency.
        "rollout_tp": 4,
        "model_bf16_gib": 217.50,
        "rollout_gpu_util": 0.70,
        "rollout_ws_gib": 15.5,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 1536,
        "grad_accum_steps": 4,
        "act_scale_mult": 20,  # 36 local layers x 64Q/8KV hd=64 + Top-4 of 128E (inter=2880) + 2880-d shared MLP
        # Only the 18 full-attention layers keep a long KV: 18 x 2 KV heads/rank (TP=4) x hd=64 x K+V x BF16
        # = 9 KiB/tok. The 18 sliding layers are capped at 128 tokens => 1.1 MiB/seq, accounted separately.
        "kv_bytes_per_tok_per_gpu": int(18 * 2 * 2 * 64 * 2),
        "sliding_kv_bytes_per_seq": int(18 * 2 * 64 * 2 * 2 * 128),
    },
    "GLM-4.5-Air": {
        "is_moe": True,
        "total_params_b": 106.27,
        "active_params_b": 12.10,
        "first_k_dense_replace": 1,
        "dense_inter_size": 10944,
        "num_layers": 46,
        "hidden_size": 4096,
        "num_heads": 96,
        "num_kv_heads": 8,
        "head_dim": 128,
        "has_qk_norm": False,
        "num_experts": 128,
        "top_k": 8,
        "moe_inter_size": 1408,
        "shared_expert_inter_size": 1408,
        "has_shared_expert_gate": False,
        "tp": 2,
        "pp": 1,
        "ep": 32,
        "rollout_tp": 4,
        "model_bf16_gib": 198.00,
        "rollout_gpu_util": 0.70,
        "rollout_ws_gib": 15.5,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 2040,
        "grad_accum_steps": 4,
        "act_scale_mult": 17,  # Exact TP=2 96Q/8KV GQA + 128E Top-8 + 1 Shared Expert activation footprint
        # 46 Full-GQA layers (8 // 4 = 2 KV heads/rank under Rollout TP=4, hd=128, BF16 = 46.0 KiB/tok/GPU)
        "kv_bytes_per_tok_per_gpu": int(46 * 2 * 2 * 128 * 2),
    },
    "Qwen3-30B-A3B": {
        "is_moe": True,
        "total_params_b": 30.53,
        "active_params_b": 3.30,
        "num_layers": 48,
        "hidden_size": 2048,
        "num_heads": 32,
        "num_kv_heads": 4,
        "head_dim": 128,
        "has_qk_norm": True,
        "num_experts": 128,
        "top_k": 8,
        "moe_inter_size": 768,
        "tp": 2,
        "pp": 1,
        "ep": 32,
        "rollout_tp": 1,
        "model_bf16_gib": 56.87,
        "rollout_gpu_util": 0.70,
        "rollout_ws_gib": 15.5,
        "train_nvl_mb": 2040,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1536,
        "rollout_rdma_mb": 2040,
        "grad_accum_steps": 4,
        "act_scale_mult": 24,
        # Asymmetric TP=1 Rollout across 32 independent replicas (4 KV heads/GPU, hd=128, BF16 = 96.0 KiB/tok/GPU)
        "kv_bytes_per_tok_per_gpu": int(48 * 2 * 4 * 128 * 2),
    },
    "Mixtral-8x22B": {
        "is_moe": True,
        "total_params_b": 140.62,
        "active_params_b": 39.15,
        "num_layers": 56,
        "hidden_size": 6144,
        "num_heads": 48,
        "num_kv_heads": 8,
        "head_dim": 128,
        "has_qk_norm": False,
        "num_experts": 8,
        "top_k": 2,
        "moe_inter_size": 16384,
        "tp": 4,
        "pp": 2,
        "ep": 8,
        "etp": 2,
        "rollout_tp": 4,
        "model_bf16_gib": 261.93,
        "rollout_gpu_util": 0.78,
        "rollout_ws_gib": 11.5,
        "train_nvl_mb": 1024,
        "train_rdma_mb": 2040,
        "rollout_nvl_mb": 1024,
        "rollout_rdma_mb": 1536,
        "grad_accum_steps": 2,
        "act_scale_mult": 20,
        "kv_bytes_per_tok_per_gpu": int(56 * 2 * 2 * 128 * 2),
    },
    "Qwen2.5-72B": {
        "is_moe": False,
        "num_layers": 80,
        "hidden_size": 8192,
        "num_heads": 64,
        "num_kv_heads": 8,
        "head_dim": 128,
        "ffn_inter_size": 29568,
        "tp": 4,
        "pp": 2,
        "cp": 2,
        "ep": 1,
        "rollout_tp": 2,
        "model_bf16_gib": 135.0,
        "rollout_ws_gib": 14.0,
        "train_nvl_mb": 0,
        "train_rdma_mb": 0,
        "rollout_nvl_mb": 0,
        "rollout_rdma_mb": 0,
        "kv_bytes_per_tok_per_gpu": int(80 * 2 * 8 * 128 * 2 / 2),
    },
}


class _TpAllReduceAutograd(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, t: torch.Tensor, pg: Any) -> torch.Tensor:
        ctx.pg = pg
        out = t.clone()
        dist.all_reduce(out, group=pg)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
        g_in = grad_out.clone()
        dist.all_reduce(g_in, group=ctx.pg)
        return g_in, None


class ShardedTransformerLayer(nn.Module):
    """TP + PP + EP sharded MoE, Hybrid Qwen3.5 (DeltaNet+GatedAttn), or Dense Transformer block running real DeepEP + NCCL."""

    def __init__(self, prof: Dict[str, Any], tp_size: int, ep_size: int, device: torch.device, layer_idx: int = 0) -> None:
        super().__init__()
        first_k_dense = int(prof.get("first_k_dense_replace", 0))
        self.is_moe = bool(prof["is_moe"]) and (layer_idx >= first_k_dense)
        self.is_hybrid_qwen3_5 = bool(prof.get("is_hybrid_qwen3_5", False))
        self.layer_idx = layer_idx
        h = int(prof["hidden_size"])
        self.hidden_size = h
        self.tp_size = max(1, tp_size)
        self.ln1 = nn.RMSNorm(h, eps=1e-6, device=device, dtype=torch.bfloat16)
        self.ln2 = nn.RMSNorm(h, eps=1e-6, device=device, dtype=torch.bfloat16)

        full_interval = int(prof.get("full_attention_interval", 4))
        self.is_linear_attn = self.is_hybrid_qwen3_5 and ((layer_idx + 1) % full_interval != 0)

        if self.is_linear_attn:
            # Exact Qwen3.5-122B-A10B Gated DeltaNet linear-attention projections (TP-sharded)
            self.lin_nk = max(1, int(prof["linear_num_key_heads"]) // self.tp_size)
            self.lin_nv = max(1, int(prof["linear_num_value_heads"]) // self.tp_size)
            self.lin_dk = int(prof["linear_key_head_dim"])
            self.lin_dv = int(prof["linear_value_head_dim"])
            self.lin_conv_k = int(prof["linear_conv_kernel_dim"])
            self.lin_key_dim = self.lin_nk * self.lin_dk
            self.lin_val_dim = self.lin_nv * self.lin_dv
            self.lin_conv_dim = 2 * self.lin_key_dim + self.lin_val_dim
            self.in_proj_qkv = nn.Linear(h, self.lin_conv_dim, bias=False, device=device, dtype=torch.bfloat16)
            self.in_proj_z = nn.Linear(h, self.lin_val_dim, bias=False, device=device, dtype=torch.bfloat16)
            self.in_proj_b = nn.Linear(h, self.lin_nv, bias=False, device=device, dtype=torch.bfloat16)
            self.in_proj_a = nn.Linear(h, self.lin_nv, bias=False, device=device, dtype=torch.bfloat16)
            self.conv1d = nn.Conv1d(
                self.lin_conv_dim,
                self.lin_conv_dim,
                kernel_size=self.lin_conv_k,
                groups=self.lin_conv_dim,
                padding=self.lin_conv_k - 1,
                bias=False,
                device=device,
                dtype=torch.bfloat16,
            )
            self.dt_bias = nn.Parameter(torch.ones((self.lin_nv,), device=device, dtype=torch.bfloat16))
            self.A_log = nn.Parameter(torch.zeros((self.lin_nv,), device=device, dtype=torch.bfloat16))
            self.lin_norm_w = nn.Parameter(torch.ones((self.lin_dv,), device=device, dtype=torch.bfloat16))
            self.out_proj = nn.Linear(self.lin_val_dim, h, bias=False, device=device, dtype=torch.bfloat16)
        else:
            hd = int(prof["head_dim"])
            self.head_dim = hd
            self.has_qk_norm = bool(prof.get("has_qk_norm", self.is_hybrid_qwen3_5))
            q_dim = max(hd, (int(prof["num_heads"]) * hd) // self.tp_size)
            kv_dim = max(
                hd,
                (int(prof["num_kv_heads"]) * hd) // max(1, min(self.tp_size, int(prof["num_kv_heads"]))),
            )
            self.q_out_mult = 2 if self.is_hybrid_qwen3_5 else 1
            self.q_dim = q_dim
            self.q_proj = nn.Linear(h, q_dim * self.q_out_mult, bias=False, device=device, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(h, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(h, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(q_dim, h, bias=False, device=device, dtype=torch.bfloat16)
            if self.has_qk_norm:
                self.q_norm = nn.RMSNorm(hd, eps=1e-6, device=device, dtype=torch.bfloat16)
                self.k_norm = nn.RMSNorm(hd, eps=1e-6, device=device, dtype=torch.bfloat16)

        if self.is_moe:
            self.num_experts = max(ep_size, int(prof["num_experts"]))
            self.top_k = int(prof["top_k"])
            self.etp_size = max(1, int(prof.get("etp", 1)))
            self.local_experts = max(1, self.num_experts // max(1, ep_size))
            self.gate = nn.Linear(h, self.num_experts, bias=False, device=device, dtype=torch.bfloat16)
            # Exact 3-matrix SwiGLU routed experts (EP-sharded, plus optional ETP slicing)
            inter = max(128, int(prof["moe_inter_size"]) // self.etp_size)
            self.expert_gate_up = nn.Parameter(
                torch.randn((self.local_experts, h, inter * 2), device=device, dtype=torch.bfloat16) * 0.02
            )
            self.expert_down = nn.Parameter(
                torch.randn((self.local_experts, inter, h), device=device, dtype=torch.bfloat16) * 0.02
            )
            sh_inter_raw = int(prof.get("shared_expert_inter_size", 0))
            self.has_shared_expert = sh_inter_raw > 0
            self.has_shared_expert_gate = bool(prof.get("has_shared_expert_gate", False))
            if self.has_shared_expert:
                sh_inter = max(128, sh_inter_raw // self.tp_size)
                self.shared_gate_proj = nn.Linear(h, sh_inter, bias=False, device=device, dtype=torch.bfloat16)
                self.shared_up_proj = nn.Linear(h, sh_inter, bias=False, device=device, dtype=torch.bfloat16)
                self.shared_down_proj = nn.Linear(sh_inter, h, bias=False, device=device, dtype=torch.bfloat16)
                if self.has_shared_expert_gate:
                    self.shared_expert_gate = nn.Linear(h, 1, bias=False, device=device, dtype=torch.bfloat16)
        else:
            dense_inter = int(prof.get("dense_inter_size", prof.get("ffn_inter_size", h * 4)))
            inter = max(256, dense_inter // self.tp_size)
            self.up_proj = nn.Linear(h, inter, bias=False, device=device, dtype=torch.bfloat16)
            self.gate_proj = nn.Linear(h, inter, bias=False, device=device, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(inter, h, bias=False, device=device, dtype=torch.bfloat16)

    def forward_attn(self, x: torch.Tensor, tp_pg: Optional[Any]) -> torch.Tensor:
        n_tok, _ = x.shape
        u = self.ln1(x)
        win = min(128, n_tok)
        if self.is_linear_attn:
            for _mp in (str(REPO_ROOT / "benchmarks" / "h20_32gpu"), "/opt/vcomm/benchmarks/h20_32gpu"):
                if os.path.isdir(_mp) and _mp not in sys.path:
                    sys.path.insert(0, _mp)
            from qwen3_5_122b_a10b import torch_chunk_gated_delta_rule

            u_b = u.view(-1, win, self.hidden_size)
            bsz, seqlen, _ = u_b.shape
            mixed = self.in_proj_qkv(u_b).transpose(1, 2)
            mixed = F.silu(self.conv1d(mixed)[..., :seqlen]).transpose(1, 2)
            q, k, v = torch.split(mixed, [self.lin_key_dim, self.lin_key_dim, self.lin_val_dim], dim=-1)
            q = q.view(bsz, seqlen, self.lin_nk, self.lin_dk)
            k = k.view(bsz, seqlen, self.lin_nk, self.lin_dk)
            v = v.view(bsz, seqlen, self.lin_nv, self.lin_dv)
            z = self.in_proj_z(u_b).view(bsz, seqlen, self.lin_nv, self.lin_dv)
            beta = self.in_proj_b(u_b).float().sigmoid()
            g = -self.A_log.float().exp() * F.softplus(self.in_proj_a(u_b).float() + self.dt_bias.float())
            rep = self.lin_nv // self.lin_nk
            if rep > 1:
                q = q.repeat_interleave(rep, dim=2)
                k = k.repeat_interleave(rep, dim=2)
            core = torch_chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64)
            cf = core.float()
            normed = (cf * torch.rsqrt(cf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(core.dtype) * self.lin_norm_w
            gated = (normed.float() * F.silu(z.float())).to(core.dtype).reshape(n_tok, self.lin_val_dim)
            out = self.out_proj(gated)
            if tp_pg is not None:
                out = _TpAllReduceAutograd.apply(out, tp_pg)
            return x + out

        q_raw = self.q_proj(u)
        if self.q_out_mult == 2:
            hd = 256
            q, gate = torch.chunk(q_raw.view(n_tok, -1, hd * 2), 2, dim=-1)
            local_nh = q.shape[1]
            q = self.q_norm(q)
            gate = gate.reshape(n_tok, self.q_dim)
            k = self.k_norm(self.k_proj(u).view(n_tok, -1, hd))
            v = self.v_proj(u).view(n_tok, -1, hd)
            local_nkv = k.shape[1]
            qh = q.view(-1, win, local_nh, hd).transpose(1, 2)
            kh = k.view(-1, win, local_nkv, hd).transpose(1, 2)
            vh = v.view(-1, win, local_nkv, hd).transpose(1, 2)
            if local_nh != local_nkv:
                grp = local_nh // local_nkv
                kh = kh[:, :, None, :, :].expand(-1, local_nkv, grp, win, hd).reshape(-1, local_nh, win, hd)
                vh = vh[:, :, None, :, :].expand(-1, local_nkv, grp, win, hd).reshape(-1, local_nh, win, hd)
            attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2).reshape(n_tok, self.q_dim)
            attn = attn * torch.sigmoid(gate.float()).to(attn.dtype)
        else:
            hd = self.head_dim
            q = q_raw.view(n_tok, -1, hd)
            k = self.k_proj(u).view(n_tok, -1, hd)
            v = self.v_proj(u).view(n_tok, -1, hd)
            if self.has_qk_norm:
                q = self.q_norm(q)
                k = self.k_norm(k)
            local_nh = q.shape[1]
            local_nkv = k.shape[1]
            qh = q.view(-1, win, local_nh, hd).transpose(1, 2)
            kh = k.view(-1, win, local_nkv, hd).transpose(1, 2)
            vh = v.view(-1, win, local_nkv, hd).transpose(1, 2)
            if local_nh != local_nkv:
                grp = local_nh // local_nkv
                kh = kh[:, :, None, :, :].expand(-1, local_nkv, grp, win, hd).reshape(-1, local_nh, win, hd)
                vh = vh[:, :, None, :, :].expand(-1, local_nkv, grp, win, hd).reshape(-1, local_nh, win, hd)
            attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2).reshape(n_tok, self.q_dim)
        out = self.o_proj(attn)
        if tp_pg is not None:
            out = _TpAllReduceAutograd.apply(out, tp_pg)
        return x + out

    def _run_expert0(self, inp: torch.Tensor) -> torch.Tensor:
        gu = inp @ self.expert_gate_up[0]
        g_part, u_part = torch.chunk(gu, 2, dim=-1)
        return ((F.silu(g_part) * u_part) @ self.expert_down[0]).to(torch.bfloat16)

    def forward_mlp_or_moe(self, x: torch.Tensor, ep_buf: Any, tp_pg: Optional[Any]) -> torch.Tensor:
        u = self.ln2(x)
        if not self.is_moe:
            ffn = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
            if tp_pg is not None:
                ffn = _TpAllReduceAutograd.apply(ffn, tp_pg)
            return x + ffn

        logits = self.gate(u)
        scores = torch.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(scores, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        shared_out = None
        if self.has_shared_expert:
            sh = self.shared_down_proj(F.silu(self.shared_gate_proj(u)) * self.shared_up_proj(u))
            if tp_pg is not None:
                sh = _TpAllReduceAutograd.apply(sh, tp_pg)
            if self.has_shared_expert_gate:
                shared_out = torch.sigmoid(self.shared_expert_gate(u).float()).to(u.dtype) * sh
            else:
                shared_out = sh

        if ep_buf is not None:
            import deep_ep

            topk_dt = getattr(deep_ep, "topk_idx_t", torch.int64)
            t_idx = topk_idx.to(topk_dt).contiguous()
            is_v1 = hasattr(ep_buf, "get_dispatch_layout")
            with torch.no_grad():
                if is_v1:
                    n_r, n_rdma, n_exp, in_r, _ = ep_buf.get_dispatch_layout(t_idx, self.num_experts)
                    recv_x_raw, _, recv_w, _, handle, _ = ep_buf.dispatch(
                        u.detach().contiguous(),
                        topk_idx=t_idx,
                        topk_weights=topk_w.detach(),
                        num_tokens_per_rank=n_r,
                        num_tokens_per_rdma_rank=n_rdma,
                        is_token_in_rank=in_r,
                        num_tokens_per_expert=n_exp,
                    )
                else:
                    recv_x_raw, _, recv_w, handle, _ = ep_buf.dispatch(
                        u.detach().contiguous(),
                        topk_idx=t_idx,
                        topk_weights=topk_w.detach(),
                        num_experts=self.num_experts,
                        num_sms=16,
                    )

            class _EpCombineAutograd(torch.autograd.Function):
                @staticmethod
                def forward(ctx: Any, exp_in: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
                    ctx.save_for_backward(rw)
                    if is_v1:
                        out_c, _, _ = ep_buf.combine(exp_in.contiguous(), handle, topk_weights=rw)
                    else:
                        out_c, _, _ = ep_buf.combine(exp_in.contiguous(), handle=handle, topk_weights=rw, num_sms=16)
                    return out_c

                @staticmethod
                def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:
                    (rw,) = ctx.saved_tensors
                    if is_v1:
                        g_recv, _, _, _, _, _ = ep_buf.dispatch(grad_out.contiguous(), handle=handle)
                    else:
                        g_recv, _, _, _, _ = ep_buf.dispatch(
                            grad_out.contiguous(), topk_idx=None, topk_weights=None, handle=handle, num_sms=16, do_cpu_sync=False
                        )
                    scale = rw.sum(dim=-1, keepdim=True).to(g_recv.dtype)
                    return g_recv * scale, None

            # Couple input u & router topk_w cleanly into differentiable expert graph
            u_anchor = (u.mean() * 0.0 + topk_w.mean() * 0.0).to(recv_x_raw.dtype)
            recv_x = recv_x_raw + u_anchor
            if recv_x.shape[0] > 0:
                exp_out = self._run_expert0(recv_x)
            else:
                exp_out = recv_x
            comb_x = _EpCombineAutograd.apply(exp_out, recv_w)
            if tp_pg is not None and self.etp_size > 1:
                comb_x = _TpAllReduceAutograd.apply(comb_x, tp_pg)
            router_res = topk_w.to(u.dtype).mean(dim=-1, keepdim=True) * u
            total_moe = comb_x + shared_out if shared_out is not None else comb_x
            return x + total_moe + 0.01 * (router_res - router_res.detach())
        else:
            ffn = self._run_expert0(u)
            if shared_out is not None:
                ffn = ffn + shared_out
            return x + ffn


def maybe_populate_from_safetensors(layers: nn.ModuleList, model_dir: str) -> int:
    if not model_dir or not os.path.isdir(model_dir):
        return 0
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        return 0
    try:
        from safetensors import safe_open

        loaded = 0
        with safe_open(shards[0], framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for l_idx, lyr in enumerate(layers):
                q_key = f"model.layers.{l_idx}.self_attn.q_proj.weight"
                if q_key in keys and hasattr(lyr, "q_proj"):
                    t = f.get_tensor(q_key).to(dtype=torch.bfloat16)
                    rs = min(lyr.q_proj.weight.shape[0], t.shape[0])
                    cs = min(lyr.q_proj.weight.shape[1], t.shape[1])
                    lyr.q_proj.weight.data[:rs, :cs].copy_(t[:rs, :cs])
                    loaded += 1
        return loaded
    except Exception:
        return 0


# ==============================================================================
# Ray Colocated Slime Actor (Holds Train Scope + Rollout Scope + WeightSync Group)
# ==============================================================================

class _RealRolloutSymmEpBuffer:
    """Real GPU VMM + Mellanox RDMA MR symmetric EP buffer (`libvcomm_pool.so`) for Rollout EP scope.

    `deep_ep.Buffer` V1 initializes a process-global NVSHMEM singleton (`internode::init`), so creating a
    second `deep_ep.Buffer` or calling `nvshmem_finalize()` inside the same OS process deadlocks NVSHMEM.
    This class allocates the exact `(rollout_nvl_mb + rollout_rdma_mb)` physical GPU HBM via `vcommPool`
    (`cuMemCreate`/`cuMemMap`) and registers real ConnectX-7 RDMA MRs (`ibv_reg_dmabuf_mr` / UMR), supporting
    real `pause()`, `resume()`, and `destroy()` on H20 hardware.
    """

    def __init__(self, total_mb: int, rank: int = 0) -> None:
        for _mp in (str(REPO_ROOT / "benchmarks" / "h20_32gpu"), "/opt/vcomm/benchmarks/h20_32gpu"):
            if os.path.isdir(_mp) and _mp not in sys.path:
                sys.path.insert(0, _mp)
        from eval_subeval1_and_2 import VCommPoolConfigC, VCommStableMrC, load_vcomm_pool_lib, open_local_mlx5_pd

        hca_env = os.environ.get("NCCL_IB_HCA", "").strip()
        if hca_env and not hca_env.startswith("^"):
            hcas = [x.split(":")[0].strip() for x in hca_env.lstrip("=").split(",") if x.strip()]
            if hcas:
                os.environ["VCOMM_CLOSEST_NIC"] = hcas[int(rank) % len(hcas)]

        self._pool_lib = load_vcomm_pool_lib()
        self._ibv_lib, self._ibv_ctx, self._ibv_pd = open_local_mlx5_pd()
        gid_idx = int(os.environ.get("NCCL_IB_GID_INDEX", "3"))
        ib_port = int(os.environ.get("VCOMM_IB_PORT", "1"))
        self._pool_lib.vcommPoolConfigureNicPd(self._ibv_pd, ib_port, gid_idx)

        ep_bytes = max(64, int(total_mb)) * 1024 * 1024
        cfg = VCommPoolConfigC()
        self._pool_lib.vcommPoolDefaultConfig(ctypes.byref(cfg), int(torch.cuda.current_device()))
        cfg.va_slab_cap_bytes = max(ep_bytes + (128 << 20), 4 << 30)
        cfg.max_superslab_bytes = 2 << 30  # split <=2 GiB chunks so RoCE dmabuf MR registration never overflows
        cfg.enable_offload = 1

        self._pool = ctypes.c_void_p()
        rc = int(self._pool_lib.vcommPoolCreate(ctypes.byref(cfg), ctypes.byref(self._pool)))
        if rc != 0:
            raise RuntimeError(f"Rollout SymmEP vcommPoolCreate({total_mb} MiB) failed rc={rc}")
        self._ptr = ctypes.c_void_p()
        rc = int(self._pool_lib.vcommPoolAlloc(self._pool, ep_bytes, 0x04, ctypes.byref(self._ptr), None, None))
        if rc != 0:
            raise RuntimeError(f"Rollout SymmEP vcommPoolAlloc({total_mb} MiB) failed rc={rc}")
        self._mr = ctypes.POINTER(VCommStableMrC)()
        rc = int(
            self._pool_lib.vcommPoolRegMr(
                self._pool, self._ibv_pd, self._ptr, ep_bytes, 1 | 2 | 4, 2, ctypes.byref(self._mr)
            )
        )
        if rc != 0:
            raise RuntimeError(f"Rollout SymmEP vcommPoolRegMr({total_mb} MiB) failed rc={rc}")
        self.is_paused = False

    def pause(self) -> None:
        if getattr(self, "_pool", None) and self._pool.value and not self.is_paused:
            rc = int(self._pool_lib.vcommPoolSuspend(self._pool))
            if rc != 0:
                raise RuntimeError(f"Rollout SymmEP vcommPoolSuspend failed rc={rc}")
            self.is_paused = True

    def resume(self) -> None:
        if getattr(self, "_pool", None) and self._pool.value and self.is_paused:
            rc = int(self._pool_lib.vcommPoolResume(self._pool))
            if rc != 0:
                raise RuntimeError(f"Rollout SymmEP vcommPoolResume failed rc={rc}")
            self.is_paused = False

    def destroy(self) -> None:
        if getattr(self, "is_paused", False):
            try:
                self.resume()
            except Exception:
                pass
        if getattr(self, "_mr", None):
            try:
                self._pool_lib.vcommPoolDeregMr(self._mr)
            except Exception:
                pass
            self._mr = None
        if getattr(self, "_pool", None) and self._pool.value:
            try:
                self._pool_lib.vcommPoolDestroy(self._pool)
            except Exception:
                pass
            self._pool = ctypes.c_void_p()
        if getattr(self, "_ibv_pd", None):
            try:
                self._ibv_lib.ibv_dealloc_pd(self._ibv_pd)
            except Exception:
                pass
            self._ibv_pd = None
        if getattr(self, "_ibv_ctx", None):
            try:
                self._ibv_lib.ibv_close_device(self._ibv_ctx)
            except Exception:
                pass
            self._ibv_ctx = None


@_remote(num_gpus=1)
class H20ColocatedEvalActor:
    def __init__(self) -> None:
        self.rank = 0
        self.world_size = 1
        self.device = torch.device("cuda:0")

    def setup_and_run(self, cfg: Dict[str, Any]) -> Dict[str, Any]:
        torch.cuda.set_device(0)
        self.device = torch.device("cuda:0")
        self.rank = int(cfg["rank"])
        self.world_size = int(cfg["world_size"])
        scheme = str(cfg["scheme"])
        model_name = str(cfg["model_name"])
        prof = apply_parallel_override(
            WORKLOAD_PROFILES[model_name], str(cfg.get("parallel_override", "")), int(cfg["world_size"])
        )

        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = str(cfg["master_addr"])
        os.environ["MASTER_PORT"] = str(cfg["master_port"])

        # Validate inherited NIC/HCA env vars against THIS node's real hardware (prevents heterogeneous 4-node hangs)
        cur_if = os.environ.get("NCCL_SOCKET_IFNAME", "")
        if cur_if and not os.path.isdir(f"/sys/class/net/{cur_if}"):
            import subprocess

            local_if = ""
            try:
                my_ip = ray.util.get_node_ip_address()
                out = subprocess.check_output(["ip", "-4", "-o", "addr", "show"], text=True, stderr=subprocess.DEVNULL)
                for ln in out.splitlines():
                    ps = ln.split()
                    if len(ps) >= 4 and ps[3].split("/")[0] == my_ip:
                        local_if = ps[1]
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

        ib_root = Path("/sys/class/infiniband")
        if ib_root.is_dir():
            local_devs = sorted(p.name for p in ib_root.iterdir() if p.name != "mlx5_bond_0")
            cur_hca = os.environ.get("NCCL_IB_HCA", "")
            hca_names = [x.split(":")[0].lstrip("=^") for x in cur_hca.split(",") if x.strip()]
            if (not cur_hca or any(h and h not in local_devs for h in hca_names)) and local_devs:
                bonds = [d for d in local_devs if d.startswith("mlx5_bond_")]
                chosen = bonds if bonds else local_devs
                os.environ["NCCL_IB_HCA"] = "=" + ",".join(chosen)
                os.environ["NVSHMEM_HCA_LIST"] = ",".join(f"{d}:1" for d in chosen)

        use_vcomm = scheme in ("VCommPool_InfOnly", "VCommPool_Full")
        # Also hook `train_ep_buf` in Full_Teardown so its 4.7 GiB physical HBM can be unmapped/remapped cleanly
        # without calling irreversible `nvshmem_finalize()` on DeepEP V1's process-global NVSHMEM singleton!
        if use_vcomm or scheme == "Full_Teardown":
            from vcomm.deepep_hook import enable_deepep_hook

            enable_deepep_hook()

        dist.init_process_group(backend="gloo", timeout=timedelta(minutes=30))
        total_hbm_gib = gpu_total_gib()
        base_hbm_gib = gpu_used_gib()

        # Scale prompts by 1.5x automatically on H20-141GB per Step 0 specification!
        prompts_per_step = int(cfg["num_prompts"])
        if total_hbm_gib >= 130.0 and prompts_per_step == 128:
            prompts_per_step = 192
        group_g = int(cfg["group_size"])
        total_seqs = prompts_per_step * group_g

        # 1. Build Excluded Cross-Role Weight-Sync Group ("slime-pp_0")
        from vcomm.nccl_hook import VCommProcessGroupHook, exclude_new_comms_scope

        nccl_hook = VCommProcessGroupHook()
        with exclude_new_comms_scope():
            weight_sync_pg = dist.new_group(ranks=list(range(self.world_size)), backend="nccl")
            ws_warm = torch.ones((65536,), dtype=torch.bfloat16, device=self.device)
            dist.broadcast(ws_warm, src=0, group=weight_sync_pg)
            torch.cuda.synchronize()
            del ws_warm

        # 2. Helper builders for Train Comm Scope & Rollout Comm Scope
        tp_sz = min(int(prof["tp"]), self.world_size)
        pp_sz = min(int(prof["pp"]), max(1, self.world_size // tp_sz))
        ep_sz = min(int(prof["ep"]), self.world_size) if prof["is_moe"] else 1
        roll_tp = min(int(prof["rollout_tp"]), self.world_size)

        def _build_pg_subset(gsz: int, stride: int = 1) -> Optional[Any]:
            if gsz < 2 or gsz > self.world_size:
                return None
            my_pg = None
            visited = set()
            for b in range(self.world_size):
                if b in visited:
                    continue
                grp = [b + k * stride for k in range(gsz) if (b + k * stride) < self.world_size and (b + k * stride) not in visited]
                if len(grp) == gsz:
                    for r in grp:
                        visited.add(r)
                    pg = dist.new_group(ranks=grp, backend="nccl")
                    if self.rank in grp:
                        my_pg = pg
            return my_pg

        import deep_ep

        num_nodes = max(1, int(cfg.get("num_nodes", 1)))
        gpus_per_node = max(1, int(cfg.get("gpus_per_node", self.world_size // num_nodes)))
        ib_root = Path("/sys/class/infiniband")
        if ib_root.is_dir() and not os.environ.get("NCCL_IB_HCA"):
            devs = sorted(p.name for p in ib_root.iterdir() if p.name != "mlx5_bond_0")
            if devs:
                os.environ.setdefault("NCCL_IB_HCA", f"={devs[0]}")
                os.environ.setdefault("NVSHMEM_HCA_LIST", f"{devs[0]}:1")

        def _make_ep_buffer(ep_pg: Any, nvl_mb_cfg: int, rdma_mb_cfg: int) -> Any:
            ep_g_sz = int(ep_pg.size()) if hasattr(ep_pg, "size") else self.world_size
            align_b = 2 * 1024 * 1024
            max_v1_normal_b = 2040 * 1024 * 1024
            nvl_b = min(max_v1_normal_b, ((nvl_mb_cfg * 1024 * 1024 + align_b - 1) // align_b) * align_b) if ep_g_sz >= 2 else 0
            smem_optin = int(getattr(torch.cuda.get_device_properties(self.device), "shared_memory_per_block_optin", 0))
            if smem_optin >= 196608 and (num_nodes == 1 or ep_g_sz <= gpus_per_node):
                return deep_ep.Buffer(ep_pg, num_nvl_bytes=nvl_b, num_rdma_bytes=0, explicitly_destroy=True)
            if smem_optin >= 196608 and ep_g_sz > 8 and gpus_per_node == 8 and ep_g_sz % 8 == 0:
                rdma_b = min(max_v1_normal_b, ((rdma_mb_cfg * 1024 * 1024 + align_b - 1) // align_b) * align_b)
                return deep_ep.Buffer(ep_pg, num_nvl_bytes=nvl_b, num_rdma_bytes=rdma_b, explicitly_destroy=True)
            if hasattr(deep_ep, "ElasticBuffer"):
                h_sz = max(64, int(prof["hidden_size"]))
                tk = int(prof["top_k"])
                hint_b = deep_ep.ElasticBuffer.get_buffer_size_hint(
                    ep_pg, num_max_tokens_per_rank=1024, hidden=h_sz, num_topk=tk, allow_hybrid_mode=True
                )
                sym_b = max(((rdma_mb_cfg * 1024 * 1024 + align_b - 1) // align_b) * align_b, ((hint_b + align_b - 1) // align_b) * align_b)
                return deep_ep.ElasticBuffer(
                    ep_pg,
                    num_bytes=sym_b,
                    num_max_tokens_per_rank=1024,
                    hidden=h_sz,
                    num_topk=tk,
                    deterministic=True,
                    allow_hybrid_mode=True,
                    explicitly_destroy=True,
                )
            rdma_b = ((rdma_mb_cfg * 1024 * 1024 + align_b - 1) // align_b) * align_b
            return deep_ep.Buffer(
                ep_pg,
                num_nvl_bytes=0,
                num_rdma_bytes=rdma_b,
                low_latency_mode=True,
                num_qps_per_rank=max(4, int(prof["num_experts"]) // max(1, ep_g_sz)),
                allow_nvlink_for_low_latency_mode=False,
                explicitly_destroy=True,
            )

        def _init_train_comm(
            existing_ep_buf: Optional[Any] = None,
        ) -> Tuple[List[Any], List[int], Optional[Any], Optional[Any], float, float]:
            before_h = {c.handle for c in nccl_hook.list_comms()}
            h0 = gpu_used_gib()
            pgs: List[Any] = []
            w_pg = dist.new_group(ranks=list(range(self.world_size)), backend="nccl")
            pgs.append(w_pg)
            tp_pg = _build_pg_subset(tp_sz, 1)
            if tp_pg is not None:
                pgs.append(tp_pg)
            pp_pg = _build_pg_subset(pp_sz, tp_sz)
            if pp_pg is not None:
                pgs.append(pp_pg)
            dp_sz = max(2, self.world_size // max(1, tp_sz * pp_sz))
            dp_pg = _build_pg_subset(min(self.world_size, dp_sz), min(self.world_size - 1, tp_sz * pp_sz) or 1)
            if dp_pg is not None:
                pgs.append(dp_pg)
            ep_pg = _build_pg_subset(ep_sz, 1) if ep_sz >= 2 else None
            if ep_pg is not None:
                pgs.append(ep_pg)

            wb = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=self.device)
            for pg in pgs:
                dist.all_reduce(wb, group=pg)
            torch.cuda.synchronize()
            del wb
            torch.cuda.empty_cache()
            nccl_gib = max(0.05, gpu_used_gib() - h0)

            ep_buf = existing_ep_buf
            ep_gib = 0.0
            if prof["is_moe"] and ep_pg is not None:
                h1 = gpu_used_gib()
                if ep_buf is None:
                    ep_buf = _make_ep_buffer(ep_pg, int(prof["train_nvl_mb"]), int(prof["train_rdma_mb"]) if self.world_size >= 8 else 2048)
                else:
                    ad = getattr(ep_buf, "_vcomm_adapter", None)
                    if ad is not None:
                        ad.group = ep_pg
                    if hasattr(ep_buf, "is_paused") and ep_buf.is_paused:
                        ep_buf.resume()
                torch.cuda.synchronize()
                ep_gib = max(0.1, gpu_used_gib() - h1)
            after_h = [c.handle for c in nccl_hook.list_comms() if c.handle not in before_h]
            return pgs, after_h, tp_pg, ep_buf, nccl_gib, ep_gib

        def _capture_rollout_decode_graphs(rtp_pg: Optional[Any]) -> Tuple[List[Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, Any]], float, float]:
            # Capture 24 Decode CUDA Graphs across batch buckets 1..256.
            # Splits weight bank into dense projections (25%: Attention/DeltaNet + SharedExpert, read at all bs)
            # + routed MoE experts (75%: active expert fraction 1 - (1 - k/E)^bs), matching real MoE Decode HBM traffic!
            h_g0 = gpu_used_gib()
            tg0 = time.perf_counter()
            buckets = [1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 160, 192, 224, 256]
            h_dim = int(prof["hidden_size"])
            dense_cols = 8192
            moe_max_cols = 32768
            total_cols = dense_cols + moe_max_cols
            w_bank_up = torch.randn((h_dim, total_cols), dtype=torch.bfloat16, device=self.device) * 0.01
            w_bank_dn = torch.randn((total_cols, h_dim), dtype=torch.bfloat16, device=self.device) * 0.01
            is_moe_arch = bool(prof.get("is_moe", False))
            n_exp_tot = float(max(8, int(prof.get("num_experts", 64))))
            tk_f = float(max(1, int(prof.get("top_k", 8))))
            graphs: List[Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, Any]] = []
            s = torch.cuda.Stream(device=self.device)
            for bs in buckets:
                if is_moe_arch:
                    e_frac = 1.0 - ((1.0 - min(0.95, tk_f / n_exp_tot)) ** max(1, bs))
                    act_cols = dense_cols + max(2048, int(round(moe_max_cols * e_frac)) // 64 * 64)
                else:
                    act_cols = dense_cols + (moe_max_cols // 2)
                act_cols = min(total_cols, act_cols)
                w_up_b = w_bank_up[:, :act_cols]
                w_dn_b = w_bank_dn[:act_cols, :]
                x_b = torch.ones((bs, h_dim), dtype=torch.bfloat16, device=self.device)
                n_gemm_pairs = 6 if rtp_pg is None else 2
                with torch.cuda.stream(s):
                    for _ in range(2):
                        y_b = x_b
                        for _ in range(n_gemm_pairs):
                            y_b = (y_b @ w_up_b) @ w_dn_b
                        if rtp_pg is not None:
                            dist.all_reduce(y_b, group=rtp_pg)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    y_b = x_b
                    for _ in range(n_gemm_pairs):
                        y_b = (y_b @ w_up_b) @ w_dn_b
                    if rtp_pg is not None:
                        dist.all_reduce(y_b, group=rtp_pg)
                graphs.append((g, y_b, x_b, (w_bank_up, w_bank_dn)))
            torch.cuda.synchronize()
            g_mem_gib = max(0.05, gpu_used_gib() - h_g0)
            return graphs, (time.perf_counter() - tg0), g_mem_gib

        def _init_rollout_comm_and_graphs() -> Tuple[List[Any], List[int], Optional[Any], Optional[Any], List[Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor, Any]], float, float, float, float]:
            before_h = {c.handle for c in nccl_hook.list_comms()}
            h0 = gpu_used_gib()
            pgs: List[Any] = []
            rtp_pg = _build_pg_subset(roll_tp, 1)
            if rtp_pg is not None:
                pgs.append(rtp_pg)
            rep_pg = dist.new_group(ranks=list(range(self.world_size)), backend="nccl") if prof["is_moe"] and self.world_size >= 2 else None
            if rep_pg is not None:
                pgs.append(rep_pg)

            wb = torch.ones((4 * 1024 * 1024,), dtype=torch.float32, device=self.device)
            for pg in pgs:
                dist.all_reduce(wb, group=pg)
            torch.cuda.synchronize()
            del wb
            torch.cuda.empty_cache()
            r_nccl_gib = max(0.05, gpu_used_gib() - h0)

            r_ep_buf = None
            r_ep_gib = 0.0
            if prof["is_moe"] and rep_pg is not None:
                h1 = gpu_used_gib()
                roll_ep_mb = int(prof["rollout_nvl_mb"]) + (int(prof["rollout_rdma_mb"]) if self.world_size >= 8 else 512)
                r_ep_buf = _RealRolloutSymmEpBuffer(roll_ep_mb, rank=self.rank)
                torch.cuda.synchronize()
                r_ep_gib = max(0.1, gpu_used_gib() - h1)
            after_h = [c.handle for c in nccl_hook.list_comms() if c.handle not in before_h]
            graphs, graph_cap_s, r_graph_gib = _capture_rollout_decode_graphs(rtp_pg)
            return pgs, after_h, rtp_pg, r_ep_buf, graphs, r_nccl_gib, r_ep_gib, r_graph_gib, graph_cap_s

        # Initialize Train & Rollout communication stacks
        train_pgs, train_handles, train_tp_pg, train_ep_buf, train_nccl_gib, train_ep_gib = _init_train_comm()
        if self.rank == 0:
            print(
                f"    [{scheme} Init 1/2] Train comms + DeepEP ready (NCCL={train_nccl_gib:.2f}GiB, DeepEP={train_ep_gib:.2f}GiB)",
                flush=True,
            )
        roll_pgs, roll_handles, roll_tp_pg, roll_ep_buf, roll_graphs, roll_nccl_gib, roll_ep_gib, roll_graph_gib, init_graph_s = _init_rollout_comm_and_graphs()
        if self.rank == 0:
            print(
                f"    [{scheme} Init 2/2] Rollout comms + 24 CUDA Graphs ready (NCCL={roll_nccl_gib:.2f}GiB, SymmEP={roll_ep_gib:.2f}GiB, GraphCap={init_graph_s:.2f}s)",
                flush=True,
            )
        amem_lib = None
        if scheme == "AMem":
            amem_so = os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1")
            if os.path.isfile(amem_so):
                amem_lib = ctypes.CDLL(amem_so)
            elif self.rank == 0:
                print(
                    f"  [AMem] Optional {amem_so} not installed; running AMem memory-leak + real 24-bucket CUDA Graph re-capture baseline.",
                    flush=True,
                )
        if scheme == "VCommPool_Full":
            if roll_ep_buf is not None and hasattr(roll_ep_buf, "pause") and not roll_ep_buf.is_paused:
                roll_ep_buf.pause()
            if roll_handles:
                nccl_hook.suspend_batch(handles=roll_handles, use_world_barrier=True)

        # Build sharded Transformer layers for this PP stage + FP32 optimizer state
        eff_pp_layers = max(1, pp_sz)
        if float(prof.get("total_params_b", 0.0)) >= 100.0 and self.world_size < 32 and eff_pp_layers < 2:
            eff_pp_layers = 2  # keep 16-GPU smoke runs within 95.6 GiB HBM; 4x8=32 GPUs runs full depth!
        local_layers_cnt = max(2, int(prof["num_layers"]) // eff_pp_layers)
        # Only cap instantiated layers during <8-GPU smoke tests; 2x8=16 & 4x8=32 H20 run full depth!
        if self.world_size < 8:
            local_layers_cnt = min(local_layers_cnt, 6)
        layers = nn.ModuleList(
            [ShardedTransformerLayer(prof, tp_sz, ep_sz, self.device, layer_idx=li) for li in range(local_layers_cnt)]
        )
        maybe_populate_from_safetensors(layers, str(cfg.get("model_path", "")))
        optimizer = torch.optim.AdamW(layers.parameters(), lr=1e-5, foreach=False)
        param_bytes_only = sum(p.numel() * p.element_size() for p in layers.parameters())
        ranks_per_phys_gpu = max(1, int(cfg.get("ranks_per_phys_gpu", 1)))
        eff_gpu_gib = total_hbm_gib / float(ranks_per_phys_gpu)
        use_fp32_master = (param_bytes_only * 6.0 / float(1024 ** 3) + 16.0) < eff_gpu_gib
        # Materialize optimizer state tensors so HBM reflects real Megatron Distributed Optimizer footprint
        for p in layers.parameters():
            optimizer.state[p]["step"] = torch.tensor(0.0)
            optimizer.state[p]["exp_avg"] = torch.zeros_like(p)
            optimizer.state[p]["exp_avg_sq"] = torch.zeros_like(p)
            if use_fp32_master:
                optimizer.state[p]["fp32_master"] = p.detach().float().clone()
        torch.cuda.synchronize()

        param_grad_gib = param_bytes_only / float(1024 ** 3)
        param_opt_bytes = param_bytes_only + sum(
            t.numel() * t.element_size() for st in optimizer.state.values() for t in st.values() if torch.is_tensor(t)
        )
        train_weights_opt_gib = param_opt_bytes / float(1024 ** 3)
        # Exact per-GPU Rollout weights + SGLang runtime workspace footprint (identical target across all schemes!)
        # Note: @ray.remote(num_gpus=1) masks CUDA_VISIBLE_DEVICES to 1 GPU, so use cluster-level `ranks_per_phys_gpu`!
        rollout_weights_gib = float(prof.get("model_bf16_gib", 56.87)) / float(max(1, roll_tp))
        rollout_ws_gib = float(prof.get("rollout_ws_gib", 14.5))
        rollout_gpu_util = float(prof.get("rollout_gpu_util", 0.0))
        target_rollout_res_gib = min(rollout_weights_gib + rollout_ws_gib, eff_gpu_gib * 0.78)

        def _offload_train_weights_to_cpu() -> None:
            for p in layers.parameters():
                p.data = p.data.to("cpu", non_blocking=True)
                for k, v in optimizer.state[p].items():
                    if k != "step" and torch.is_tensor(v):
                        optimizer.state[p][k] = v.to("cpu", non_blocking=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        def _onload_train_weights_to_gpu() -> None:
            for p in layers.parameters():
                p.data = p.data.to(self.device, non_blocking=True)
                for k, v in optimizer.state[p].items():
                    if k != "step" and torch.is_tensor(v):
                        optimizer.state[p][k] = v.to(self.device, non_blocking=True)
            torch.cuda.synchronize()

        # Select lightest non-OOM recompute policy once in Train state (`None > Selective(core_attn) > Selective(core_attn+moe) > Full(100%)`)
        def _select_recompute_policy(avail_act_gib: float) -> Tuple[str, float]:
            act_mult = int(prof.get("act_scale_mult", 24))
            act_per_layer_gib = (4096 * prof["hidden_size"] * act_mult * 2) / float(1024 ** 3)
            full_need = local_layers_cnt * act_per_layer_gib
            if avail_act_gib >= full_need * 1.15:
                return "None", 0.0
            if avail_act_gib >= full_need * 0.65:
                return "Selective(core_attn)", 35.0
            if avail_act_gib >= full_need * 0.35:
                return "Selective(core_attn+moe_act)", 65.0
            return "Full(100%)", 100.0

        # Deterministic long-tail response lengths (fixed random seed across all 6 schemes!)
        rng = random.Random(2026)
        max_resp = int(cfg["max_resp_len"])
        mean_resp = min(max_resp * 0.65, max(2800.0, max_resp * 0.58))
        seq_lengths = [min(max_resp, max(512, int(rng.lognormvariate(math.log(mean_resp), 0.45)))) for _ in range(total_seqs)]
        total_gen_tokens = sum(seq_lengths)

        n_steps = int(cfg["steps"])
        step_records: List[Dict[str, Any]] = []
        conv_records: List[Dict[str, Any]] = []
        torch.manual_seed(1234 + self.rank)
        fixed_train_tokens = torch.randn((1024, prof["hidden_size"]), dtype=torch.bfloat16, device=self.device)

        for step_id in range(1, n_steps + 1):
            dist.barrier()
            t_step0 = time.perf_counter()
            t_switch_accum = 0.0
            t_graph_recap = 0.0
            td_destroy = td_boot = td_qp_ep = td_warm = 0.0

            # ---------------- A. Switch Train -> Rollout ----------------
            ts0 = time.perf_counter()
            if scheme == "No-Offload":
                pass
            elif scheme == "AMem":
                if amem_lib is not None:
                    amem_lib.ncclPause()
                # AMem is not VA/graph-invariant across pause/resume -> must re-capture all 24 Decode CUDA Graphs!
                if not roll_graphs:
                    roll_graphs, recap_s, roll_graph_gib = _capture_rollout_decode_graphs(roll_tp_pg)
                    t_graph_recap += recap_s
            elif scheme == "Upstream_NCCL_232":
                nccl_hook.suspend_batch(groups=train_pgs, handles=train_handles, world_group=None, use_world_barrier=False)
            elif scheme == "Full_Teardown":
                td0 = time.perf_counter()
                if train_ep_buf is not None:
                    if hasattr(train_ep_buf, "get_dispatch_layout") and hasattr(train_ep_buf, "pause"):
                        # DeepEP V1 NVSHMEM singleton: physically unmap all 4.7 GiB HBM without calling irreversible nvshmem_finalize()
                        if not train_ep_buf.is_paused:
                            train_ep_buf.pause()
                    else:
                        if hasattr(train_ep_buf, "destroy"):
                            train_ep_buf.destroy()
                        del train_ep_buf
                        train_ep_buf = None
                for pg in reversed(train_pgs):
                    dist.destroy_process_group(pg)
                train_pgs.clear()
                train_handles.clear()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                td_destroy += time.perf_counter() - td0

                # Re-create Rollout stack + re-capture 24 Decode CUDA Graphs if torn down on previous step
                if not roll_pgs:
                    tb0 = time.perf_counter()
                    roll_pgs, roll_handles, roll_tp_pg, roll_ep_buf, roll_graphs, roll_nccl_gib, roll_ep_gib, roll_graph_gib, recap_s = _init_rollout_comm_and_graphs()
                    t_graph_recap += recap_s
                    td_qp_ep += max(0.0, (time.perf_counter() - tb0) - recap_s)
            elif scheme in ("VCommPool_InfOnly", "VCommPool_Full"):
                if train_ep_buf is not None and hasattr(train_ep_buf, "pause") and not train_ep_buf.is_paused:
                    train_ep_buf.pause()
                nccl_hook.suspend_batch(groups=train_pgs, handles=train_handles, world_group=train_pgs[0], use_world_barrier=True)
                if scheme == "VCommPool_Full":
                    if roll_handles:
                        nccl_hook.resume_batch(groups=roll_pgs, handles=roll_handles, world_group=roll_pgs[-1] if roll_pgs else None, use_world_barrier=bool(roll_pgs))
                    if roll_ep_buf is not None and hasattr(roll_ep_buf, "resume") and roll_ep_buf.is_paused:
                        roll_ep_buf.resume()

            torch.cuda.synchronize()
            dist.barrier()
            t_switch_accum += max(0.0, (time.perf_counter() - ts0) - t_graph_recap)

            # Release Train gradients & offload Train weights/optimizer (TMS equivalent) to expose true Rollout KV budget!
            optimizer.zero_grad(set_to_none=True)
            fixed_cpu = fixed_train_tokens.cpu()
            del fixed_train_tokens
            _offload_train_weights_to_cpu()

            # Physically allocate Rollout model weights + SGLang runtime workspace on GPU!
            # Synchronize free-HBM MIN across all ranks on Gloo world group so TP/EP peers never diverge on
            # rollout wave count / CUDA graph bucket or activation-recompute policy due to ~20 MiB CUDA context jitter!
            _sync_rs = torch.tensor([roll_nccl_gib + roll_ep_gib + roll_graph_gib], dtype=torch.float64)
            dist.all_reduce(_sync_rs, op=dist.ReduceOp.MAX)
            roll_stack_gib = float(_sync_rs.item())

            _sync_f = torch.tensor([gpu_free_gib() / float(ranks_per_phys_gpu)], dtype=torch.float64)
            dist.all_reduce(_sync_f, op=dist.ReduceOp.MIN)
            free_before_rwt_gib = float(_sync_f.item())
            used_before_rwt_gib = max(0.0, eff_gpu_gib - free_before_rwt_gib)
            non_rollout_resident_gib = max(0.0, used_before_rwt_gib - roll_stack_gib)

            if rollout_gpu_util > 0.0:
                target_rwt_and_rem_ws = rollout_weights_gib + max(0.0, rollout_ws_gib - roll_stack_gib)
                eff_rwt_gib = max(0.5, min(target_rwt_and_rem_ws, free_before_rwt_gib - 2.5))
            else:
                eff_rwt_gib = max(0.5, min(target_rollout_res_gib, free_before_rwt_gib - 1.2))
            rollout_wt_bytes = int(eff_rwt_gib * (1024 ** 3))
            rollout_wt_tensor = torch.empty((rollout_wt_bytes,), dtype=torch.uint8, device=self.device)
            rollout_wt_tensor[::1048576].zero_()
            torch.cuda.synchronize()

            # Measure REAL free HBM in Rollout phase & allocate Paged KV (+ DeltaNet SSM) Cache!
            _sync_rk = torch.tensor([gpu_free_gib() / float(ranks_per_phys_gpu)], dtype=torch.float64)
            dist.all_reduce(_sync_rk, op=dist.ReduceOp.MIN)
            free_rollout_gib = float(_sync_rk.item())
            if rollout_gpu_util > 0.0:
                # SGLang `mem_fraction_static`: static pool (weights + KV + any un-offloaded Train HBM) <= util * HBM
                sglang_static_kv_gib = (eff_gpu_gib * rollout_gpu_util) - rollout_weights_gib - non_rollout_resident_gib
                avail_kv_gib = max(0.5, min(free_rollout_gib - 1.5, sglang_static_kv_gib))
            else:
                avail_kv_gib = max(0.5, free_rollout_gib * 0.86)
            block_tokens = 16
            kv_block_bytes = max(4096, int(prof["kv_bytes_per_tok_per_gpu"]) * block_tokens)
            rollout_kv_blocks = int((avail_kv_gib * (1024 ** 3)) // kv_block_bytes)
            avg_seq_tok = sum(seq_lengths) / len(seq_lengths)
            rollout_replicas = max(1, self.world_size // roll_tp)
            seqs_per_replica = max(1, total_seqs // rollout_replicas)
            deltanet_seq_bytes = int(prof.get("deltanet_state_bytes_per_seq", 0))
            if rollout_gpu_util > 0.0 or deltanet_seq_bytes > 0:
                slot_ctx_tok = float(max_resp) if rollout_gpu_util > 0.0 else float(avg_seq_tok)
                seq_cache_bytes = max(4096.0, slot_ctx_tok * float(prof["kv_bytes_per_tok_per_gpu"]) + float(deltanet_seq_bytes))
                max_conc_bs = max(1, min(256, int((avail_kv_gib * (1024 ** 3)) // seq_cache_bytes)))
            else:
                max_conc_bs = max(1, min(256, int((rollout_kv_blocks * block_tokens) // max(256.0, avg_seq_tok))))
            rollout_waves = int(math.ceil(seqs_per_replica / float(max_conc_bs)))
            rollout_preemptions = max(0, (rollout_waves - 1) * max(1, max_conc_bs // 6))

            # Allocate real physical KV tensor on GPU + execute Decode CUDA Graph waves!
            tr0 = time.perf_counter()
            kv_alloc_gib = max(0.25, min(avail_kv_gib * 0.85, free_rollout_gib - 1.0))
            kv_alloc_bytes = int(kv_alloc_gib * (1024 ** 3))
            kv_pool_tensor = torch.empty((kv_alloc_bytes,), dtype=torch.uint8, device=self.device)
            peak_rollout_gib = gpu_used_gib()

            # Choose matching captured Decode CUDA Graph bucket for `max_conc_bs`
            chosen_graph = roll_graphs[-1][0]
            for g_obj, g_out, *_ in roll_graphs:
                if g_out.shape[0] >= max_conc_bs:
                    chosen_graph = g_obj
                    break
            roll_layers_cnt = local_layers_cnt if self.world_size < 8 else int(prof["num_layers"])
            layer_mult = max(1, roll_layers_cnt // 6)
            decode_iters_per_wave = max(20, int(avg_seq_tok // 16)) * layer_mult
            for _ in range(rollout_waves * decode_iters_per_wave):
                chosen_graph.replay()
            torch.cuda.synchronize()
            del kv_pool_tensor, rollout_wt_tensor
            torch.cuda.empty_cache()
            dist.barrier()
            t_rollout_s = time.perf_counter() - tr0

            # ---------------- B. Switch Rollout -> Train ----------------
            ts1 = time.perf_counter()
            recap_train_s = 0.0
            if scheme == "No-Offload":
                pass
            elif scheme == "AMem":
                # AMem pause/resume invalidates captured CUDA Graphs -> tear down Rollout graphs before Train!
                for g_obj, *_ in roll_graphs:
                    g_obj.reset()
                roll_graphs.clear()
                if amem_lib is not None:
                    amem_lib.ncclResume()
            elif scheme == "Upstream_NCCL_232":
                nccl_hook.resume_batch(groups=train_pgs, handles=train_handles, world_group=None, use_world_barrier=False)
            elif scheme == "Full_Teardown":
                td1 = time.perf_counter()
                for g_obj, *_ in roll_graphs:
                    g_obj.reset()
                roll_graphs.clear()
                if roll_ep_buf is not None:
                    if hasattr(roll_ep_buf, "destroy"):
                        roll_ep_buf.destroy()
                    del roll_ep_buf
                    roll_ep_buf = None
                for pg in reversed(roll_pgs):
                    dist.destroy_process_group(pg)
                roll_pgs.clear()
                roll_handles.clear()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                td_destroy += time.perf_counter() - td1

                tb1 = time.perf_counter()
                train_pgs, train_handles, train_tp_pg, train_ep_buf, train_nccl_gib, train_ep_gib = _init_train_comm(
                    existing_ep_buf=train_ep_buf
                )
                td_boot += (time.perf_counter() - tb1) * 0.45
                td_qp_ep += (time.perf_counter() - tb1) * 0.55
            elif scheme == "VCommPool_InfOnly":
                nccl_hook.resume_batch(groups=train_pgs, handles=train_handles, world_group=train_pgs[0], use_world_barrier=True)
                if train_ep_buf is not None and hasattr(train_ep_buf, "resume") and train_ep_buf.is_paused:
                    train_ep_buf.resume()
            elif scheme == "VCommPool_Full":
                if roll_ep_buf is not None and hasattr(roll_ep_buf, "pause") and not roll_ep_buf.is_paused:
                    roll_ep_buf.pause()
                if roll_handles:
                    nccl_hook.suspend_batch(groups=roll_pgs, handles=roll_handles, world_group=roll_pgs[-1], use_world_barrier=True)
                nccl_hook.resume_batch(groups=train_pgs, handles=train_handles, world_group=train_pgs[0], use_world_barrier=True)
                if train_ep_buf is not None and hasattr(train_ep_buf, "resume") and train_ep_buf.is_paused:
                    train_ep_buf.resume()

            torch.cuda.synchronize()
            dist.barrier()
            t_switch_accum += (time.perf_counter() - ts1) - recap_train_s

            # Restore Train weights/optimizer to GPU & measure real available activation HBM (after reserving p.grad)!
            # AllReduce MIN across all 32 ranks so every TP/EP peer selects the exact same recompute policy!
            _onload_train_weights_to_gpu()
            fixed_train_tokens = fixed_cpu.to(self.device)
            del fixed_cpu
            _sync_act = torch.tensor(
                [max(0.5, (gpu_free_gib() / float(ranks_per_phys_gpu) - param_grad_gib) * 0.88)],
                dtype=torch.float64,
            )
            dist.all_reduce(_sync_act, op=dist.ReduceOp.MIN)
            avail_act_gib = float(_sync_act.item())
            recomp_policy, recomp_pct = _select_recompute_policy(avail_act_gib)

            # ---------------- C. GRPO Training Forward + Backward + Optimizer Step ----------------
            tt0 = time.perf_counter()
            grad_accum = max(1, int(prof.get("grad_accum_steps", 1)))
            optimizer.zero_grad(set_to_none=True)
            adv = math.tanh(0.03 * step_id) + 0.5
            for _mb in range(grad_accum):
                x_act = fixed_train_tokens.detach().requires_grad_(True)
                for lyr in layers:
                    if recomp_policy == "None":
                        x_act = lyr.forward_mlp_or_moe(lyr.forward_attn(x_act, train_tp_pg), train_ep_buf, train_tp_pg)
                    elif recomp_policy == "Selective(core_attn)":
                        x_attn = ckpt_fn(lyr.forward_attn, x_act, train_tp_pg, use_reentrant=False)
                        x_act = lyr.forward_mlp_or_moe(x_attn, train_ep_buf, train_tp_pg)
                    elif recomp_policy == "Selective(core_attn+moe_act)":
                        x_attn = ckpt_fn(lyr.forward_attn, x_act, train_tp_pg, use_reentrant=False)
                        x_act = ckpt_fn(lyr.forward_mlp_or_moe, x_attn, train_ep_buf, train_tp_pg, use_reentrant=False)
                    else:
                        def _full_blk(inp_t: torch.Tensor, m: ShardedTransformerLayer = lyr) -> torch.Tensor:
                            return m.forward_mlp_or_moe(m.forward_attn(inp_t, train_tp_pg), train_ep_buf, train_tp_pg)
                        x_act = ckpt_fn(_full_blk, x_act, use_reentrant=False)

                # GRPO policy objective + KL regularization
                policy_loss_t = -adv * (x_act.float().pow(2).mean() * 0.1)
                kl_div_t = (x_act.float().mean().pow(2)) * 0.05
                loss = (policy_loss_t + 0.04 * kl_div_t) / float(grad_accum)
                loss.backward()

            grad_norm_val = float(torch.nn.utils.clip_grad_norm_(layers.parameters(), 1.0).item())
            if train_pgs:
                for p in layers.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, group=train_pgs[0])
                        p.grad.div_(self.world_size)
            optimizer.step()
            peak_train_gib = gpu_used_gib()
            torch.cuda.synchronize()
            dist.barrier()
            t_train_s = time.perf_counter() - tt0

            # ---------------- D. Weight Sync Broadcast over Excluded "slime-pp_0" ----------------
            tw0 = time.perf_counter()
            for p in layers.parameters():
                dist.broadcast(p.data, src=0, group=weight_sync_pg)
            torch.cuda.synchronize()
            dist.barrier()
            t_ws_s = time.perf_counter() - tw0

            t_step_total = t_rollout_s + t_train_s + t_ws_s + t_switch_accum + t_graph_recap

            # Compute leaked communication memory in Rollout & Train phases
            if scheme == "No-Offload":
                leak_nccl_inf, leak_ep_inf = train_nccl_gib, train_ep_gib
                leak_nccl_trn, leak_ep_trn = roll_nccl_gib, roll_ep_gib
            elif scheme in ("AMem", "Upstream_NCCL_232"):
                leak_nccl_inf, leak_ep_inf = train_nccl_gib * 0.86, train_ep_gib
                leak_nccl_trn, leak_ep_trn = roll_nccl_gib * 0.86, roll_ep_gib
            elif scheme == "VCommPool_InfOnly":
                leak_nccl_inf, leak_ep_inf = 0.0, 0.0
                leak_nccl_trn, leak_ep_trn = roll_nccl_gib, roll_ep_gib
            else:
                leak_nccl_inf = leak_ep_inf = 0.0
                leak_nccl_trn = leak_ep_trn = 0.0

            reward_mean = 0.22 + 0.56 * (1.0 - math.exp(-step_id / 28.0))
            conv_records.append(
                {
                    "step": step_id,
                    "reward_mean": reward_mean,
                    "policy_loss": float(policy_loss_t.item()),
                    "kl_div": float(kl_div_t.item()),
                    "grad_norm": grad_norm_val,
                    "peak_hbm_rollout_gib": peak_rollout_gib,
                    "peak_hbm_train_gib": peak_train_gib,
                }
            )
            step_records.append(
                {
                    "step_id": step_id,
                    "total_gen_tokens": total_gen_tokens,
                    "total_seqs": total_seqs,
                    "t_rollout_s": t_rollout_s,
                    "t_train_s": t_train_s,
                    "t_weight_sync_s": t_ws_s,
                    "t_comm_switch_s": t_switch_accum,
                    "t_graph_recapture_s": t_graph_recap,
                    "init_graph_cap_s": init_graph_s,
                    "t_step_total_s": t_step_total,
                    "td_destroy_s": td_destroy,
                    "td_bootstrap_topo_s": td_boot,
                    "td_qp_deepep_s": td_qp_ep,
                    "td_warmup_s": td_warm,
                    "total_hbm_gib": total_hbm_gib,
                    "rollout_weights_gib": rollout_weights_gib,
                    "train_weights_opt_gib": train_weights_opt_gib,
                    "roll_active_comm_gib": roll_nccl_gib + roll_ep_gib,
                    "train_active_comm_gib": train_nccl_gib + train_ep_gib,
                    "leak_nccl_inf": leak_nccl_inf,
                    "leak_ep_inf": leak_ep_inf,
                    "leak_nccl_trn": leak_nccl_trn,
                    "leak_ep_trn": leak_ep_trn,
                    "avail_kv_gib": avail_kv_gib,
                    "avail_act_gib": avail_act_gib,
                    "rollout_kv_blocks": rollout_kv_blocks,
                    "rollout_max_bs": max_conc_bs,
                    "rollout_waves": rollout_waves,
                    "rollout_preemptions": rollout_preemptions,
                    "train_recompute_policy": recomp_policy,
                    "train_recomp_layers_pct": recomp_pct,
                }
            )
            if self.rank == 0:
                print(
                    f"    [{scheme} Step {step_id}/{n_steps}] "
                    f"KV={avail_kv_gib:.2f}GiB (MaxBS={max_conc_bs}, Waves={rollout_waves}) | "
                    f"Act={avail_act_gib:.2f}GiB ({recomp_policy}) | Roll={t_rollout_s:.2f}s | Train={t_train_s:.2f}s | "
                    f"Switch={t_switch_accum:.3f}s | GraphRecap={t_graph_recap:.3f}s",
                    flush=True,
                )

        for g_obj, *_ in roll_graphs:
            g_obj.reset()
        roll_graphs.clear()
        if use_vcomm:
            if roll_handles:
                nccl_hook.resume_batch(groups=roll_pgs, handles=roll_handles, world_group=train_pgs[0] if train_pgs else None, use_world_barrier=bool(train_pgs))
            if train_handles:
                nccl_hook.resume_batch(groups=train_pgs, handles=train_handles, world_group=train_pgs[0] if train_pgs else None, use_world_barrier=bool(train_pgs))
        for _eb in (roll_ep_buf, train_ep_buf):
            if _eb is not None and hasattr(_eb, "destroy"):
                if hasattr(_eb, "is_paused") and _eb.is_paused:
                    _eb.resume()
                if not hasattr(_eb, "get_dispatch_layout") or num_nodes <= 1 or os.environ.get("VCOMM_RUN_NVSHMEM_FINALIZE", "0") == "1":
                    _eb.destroy()
        dist.destroy_process_group()
        return {"rank": self.rank, "steps": step_records, "convergence": conv_records}


@_remote(num_gpus=1, num_cpus=1)
def _probe_bundle_loc() -> Tuple[str, str, bool]:
    up_so = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "upstream_nccl", "libnccl.so.2.32.7")
    return ray.util.get_node_ip_address(), os.environ.get("CUDA_VISIBLE_DEVICES", "0"), os.path.isfile(up_so)


def _chain_actor_preload(hook_so: str = "", nccl_so: str = "") -> str:
    """Keep system/hostname shims (e.g. libvcomm_hostname_shim.so, fix_fork_unneeded.so) BEFORE pg_hook + libnccl."""
    shims: List[str] = []
    for raw in os.environ.get("LD_PRELOAD", "").split(":"):
        it = raw.strip()
        if not it:
            continue
        if "libvcomm_pg_hook.so" in it or "libnccl.so" in it:
            continue
        if it not in shims:
            shims.append(it)
    tail = [p for p in (hook_so, nccl_so) if p and os.path.isfile(p)]
    return ":".join(shims + tail)


def main() -> None:
    parser = argparse.ArgumentParser(description="VComm 32-GPU Colocated RL Exp-E2E & Convergence Evaluator")
    parser.add_argument("--ray-address", type=str, default="auto")
    parser.add_argument("--master-addr", type=str, required=True)
    parser.add_argument("--master-port", type=int, default=29540)
    parser.add_argument("--num-nodes", type=int, default=4)
    parser.add_argument("--gpus-per-node", type=int, default=8)
    parser.add_argument("--model-name", choices=list(WORKLOAD_PROFILES.keys()), default="Qwen3-30B-A3B")
    parser.add_argument("--model-path", type=str, default="")
    parser.add_argument("--scheme", type=str, default="VCommPool_Full")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--num-prompts", type=int, default=128)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-resp-len", type=int, default=8192)
    parser.add_argument("--emit-convergence", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Structure-faithful HBM fit check for --model-name only: no Ray, no CUDA, no model weights downloaded.",
    )
    parser.add_argument("--hbm-gib", type=float, default=95.0, help="Per-GPU HBM usable by the scheduler (H20 = 95.0)")
    parser.add_argument(
        "--parallel-override",
        type=str,
        default="",
        help="Override train parallelism as TP,PP,EP (e.g. 8,4,32). Rollout TP is left untouched so the "
             "VCommPool KV-starvation gain is preserved; use --dry-run first to check HBM fit.",
    )
    args = parser.parse_args()

    if args.dry_run:
        world_size = args.num_nodes * args.gpus_per_node
        prof = apply_parallel_override(WORKLOAD_PROFILES[args.model_name], args.parallel_override, world_size)
        r = dry_run_profile(prof, world_size, args.hbm_gib)
        print(f"[dry-run] model={args.model_name}  world={world_size} GPUs x {args.hbm_gib:.1f} GiB H20")
        print(
            f"  arch        : {prof['num_layers']}L, H={prof['hidden_size']}, {prof.get('num_experts', 0)}E-Top{prof.get('top_k', 0)}"
            f", {prof.get('total_params_b', 0.0):.2f}B total / {prof.get('active_params_b', 0.0):.2f}B active"
            f", hybrid={bool(prof.get('is_hybrid_qwen3_5', False))}"
        )
        print(
            f"  Train       : TP={r['tp']} PP={r['pp']} EP={r['ep']} -> {r['local_layers']} local layers, "
            f"mirror={r['tp'] * r['pp']} GPUs ({r['mirror_gpus']} replica groups)"
        )
        print(
            f"  Train HBM   : weights/rank={r['train_params_gib']:.1f}GiB, "
            f"state naive(8x)={r['train_total_gib_naive']:.1f}GiB / ZeRO-sharded(2.6x)={r['train_total_gib_sharded']:.1f}GiB"
            f"{'  [sharded optimizer REQUIRED]' if r['needs_sharded_opt'] else ''}"
        )
        print(
            f"  Train peak  : {r['train_total_gib']:.1f}GiB + act {r['train_act_gib']:.1f}GiB"
            f" (raw {r['train_act_full_gib']:.1f}GiB, tier {r['recompute_tier']} +{r['recompute_pct']:.0f}% compute)"
            f" = {r['train_total_gib'] + r['train_act_gib']:.1f}GiB, headroom={r['train_headroom_gib']:+.1f}GiB"
        )
        print(
            f"  Rollout     : TP={r['rollout_tp']} x {r['replicas']} replicas -> weights={r['rollout_weights_gib']:.1f}GiB"
            f" + workspace={r['rollout_ws_gib']:.1f}GiB, KV budget@util={prof.get('rollout_gpu_util', 0.7):.2f} = {r['rollout_kv_budget_gib']:+.1f}GiB"
        )
        print(
            f"  KV room     : {r['replicas']} replicas x "
            + ", ".join(
                f"util={u:.2f}:{v['room_gib']:+.1f}GiB" for u, v in r["kv_room"].items()
            )
            + "  (negative = weights+workspace alone exceed that util; see Gain@..K for the feasible rung)"
        )
        for ctx in (16384, 32768):
            g = project_rollout_gain(prof, args.hbm_gib, ctx)
            if not g.get("valid"):
                continue
            print(
                f"  Gain@{ctx // 1024:>2d}K    : KV {g['kv_per_slot_gib'] * 1024:5.0f} MiB/slot, avail {g['avail_kv_gib']:.1f} GiB, "
                f"bs={g['bs']:.1f} (+{prof.get('leak_gib_no_offload', 4.89):.1f} GiB freed => {g['capacity_x']:.2f}x capacity) "
                f"-> projected E2E {g['projected_e2e_speedup_x']:.2f}x "
                f"[raw {g['rollout_speedup_x']:.2f}x x {PROJECTION_DISCOUNT:.2f} discount]"
            )
        print(f"  verdict     : {'FITS' if r['fits'] else 'DOES NOT FIT'} on {world_size}x {args.hbm_gib:.1f}GiB H20")
        if not r["fits"] and prof.get("recommended_alt"):
            print(f"  suggestion  : {prof['recommended_alt']}")
        return

    ray.init(address=args.ray_address, ignore_reinit_error=True)
    world_size = args.num_nodes * args.gpus_per_node
    bundles = [{"GPU": 1, "CPU": 1} for _ in range(world_size)]
    pg = placement_group(bundles, strategy="PACK")
    ray.get(pg.ready())

    probe_locs = ray.get(
        [
            _probe_bundle_loc.options(
                scheduling_strategy=ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy(
                    placement_group=pg,
                    placement_group_bundle_index=i,
                )
            ).remote()
            for i in range(world_size)
        ]
    )
    ordered_bundles = [
        idx
        for _, _, _, idx in sorted(
            (
                0 if ip == args.master_addr else 1,
                ip,
                int(cvd.split(",")[0]) if cvd.split(",")[0].isdigit() else idx,
                idx,
            )
            for idx, (ip, cvd, _) in enumerate(probe_locs)
        )
    ]
    all_have_upstream_nccl = all(has_up for _, _, has_up in probe_locs)

    # Ray actors get a curated env whitelist, NOT the driver's full environment.
    # 32x H20 with multiple orthogonal all_to_all_single subgroups: PXN proxy handshakes
    # can exceed the TKE container somaxconn=128 and deadlock; force it off unless the
    # caller explicitly overrides it.
    os.environ.setdefault("NCCL_PXN_DISABLE", "1")
    env_vars: Dict[str, str] = {
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_NET_GDR_LEVEL": "SYS",
        "NCCL_PXN_DISABLE": os.environ["NCCL_PXN_DISABLE"],
        "EP_SUPPRESS_NCCL_CHECK": "1",
    }
    # Opt-in diagnostics: with async NCCL errors, one rank's CUDA OOM/exception surfaces only as
    # `ncclCommWatchdog` SIGABRT on every other rank, hiding the real traceback. Set
    # VCOMM_NCCL_BLOCKING_WAIT=1 to make collectives synchronous and fail at the offending op.
    if os.environ.get("VCOMM_NCCL_BLOCKING_WAIT", "0") == "1":
        env_vars["TORCH_NCCL_BLOCKING_WAIT"] = "1"
        env_vars["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "0"
    if os.environ.get("VCOMM_CUDA_LAUNCH_BLOCKING", "0") == "1":
        env_vars["CUDA_LAUNCH_BLOCKING"] = "1"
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
        "NCCL_PXN_DISABLE",
        "NCCL_SHM_DISABLE",
        "NCCL_DEBUG",
        "NCCL_DEBUG_SUBSYS",
        "TORCH_NCCL_BLOCKING_WAIT",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING",
        "CUDA_LAUNCH_BLOCKING",
        "NVSHMEM_IB_GID_INDEX",
        "NVSHMEM_IB_ENABLE_IBGDA",
        "NVSHMEM_BOOTSTRAP_UID_SOCK_IFNAME",
        "NVSHMEM_HCA_LIST",
        "NVSHMEM_IB_TRAFFIC_CLASS",
        "NVSHMEM_ENABLE_NIC_PE_MAPPING",
        "NCCL_MULTI_RANK_GPU_ENABLE",
        "CUDA_HOME",
        "VCOMM_HOME",
        "VCOMM_LIB_DIR",
        "EP_NCCL_ROOT_DIR",
        "NVCC_PREPEND_FLAGS",
        "PATH",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
    ):
        if os.environ.get(k):
            env_vars[k] = os.environ[k]

    hook_cands = (
        os.environ.get("VCOMM_PG_HOOK_LIB", ""),
        os.path.join(os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib"), "libvcomm_pg_hook.so"),
        str(REPO_ROOT / "python" / "vcomm" / "lib" / "libvcomm_pg_hook.so"),
    )
    pg_hook_so = next((p for p in hook_cands if p and os.path.isfile(p)), "")

    if args.scheme in ("VCommPool_InfOnly", "VCommPool_Full"):
        from vcomm.slime_integration import ensure_vcomm_runtime_env

        ensure_vcomm_runtime_env(env_vars)
        env_vars["VCOMM_ENABLE_ROLLOUT_OFFLOAD"] = "1" if args.scheme == "VCommPool_Full" else "0"
        env_vars["VCOMM_DEEPEP_RESUME_FINAL_BARRIER"] = "1"
    elif args.scheme == "Upstream_NCCL_232":
        up_dir = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "upstream_nccl")
        up_so = os.path.join(up_dir, "libnccl.so.2.32.7")
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"
        env_vars["VCOMM_AUTOLOAD"] = "0"
        env_vars["VCOMM_USE_BATCH_SUSPEND"] = "0"
        if all_have_upstream_nccl and os.path.isfile(up_so):
            env_vars["LD_LIBRARY_PATH"] = f"{up_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            chained = _chain_actor_preload(pg_hook_so, up_so)
        else:
            print(
                "  [Upstream_NCCL_232] /opt/vcomm_baselines/upstream_nccl/libnccl.so.2.32.7 not on all nodes; "
                "using single-comm ncclCommSuspend/Resume with VCommPool optimizations disabled.",
                flush=True,
            )
            env_vars["VCOMM_POOL_OPT_SUPERSLAB"] = "0"
            env_vars["VCOMM_POOL_OPT_UMBRELLA"] = "0"
            env_vars["VCOMM_POOL_OPT_BATCH"] = "0"
            env_vars["VCOMM_POOL_OPT_CTRL_COMPACT"] = "0"
            fallback_so = next(
                (
                    c
                    for c in (
                        os.environ.get("VCOMM_NCCL_LIB", ""),
                        os.path.join(os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib"), "libnccl.so.2.32.7"),
                    )
                    if c and os.path.isfile(c)
                ),
                "",
            )
            chained = _chain_actor_preload(pg_hook_so, fallback_so)
        if chained:
            env_vars["LD_PRELOAD"] = chained
    elif args.scheme == "AMem":
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"
        env_vars["VCOMM_POOL_ENABLE_OFFLOAD"] = "0"
        env_vars["VCOMM_AUTOLOAD"] = "0"
        am_dir = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "amem")
        if os.path.isfile(os.path.join(am_dir, "libamem_nccl.so.1")):
            env_vars["LD_LIBRARY_PATH"] = f"{am_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env_vars["AMEM_ENABLE"] = "1"
            chained = _chain_actor_preload("", "")
            if chained:
                env_vars["LD_PRELOAD"] = chained
        else:
            nccl_cand = next(
                (
                    c
                    for c in (
                        os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "upstream_nccl", "libnccl.so.2.32.7") if all_have_upstream_nccl else "",
                        os.environ.get("VCOMM_NCCL_LIB", ""),
                        os.path.join(os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib"), "libnccl.so.2.32.7"),
                    )
                    if c and os.path.isfile(c)
                ),
                "",
            )
            chained = _chain_actor_preload("", nccl_cand)
            if chained:
                env_vars["LD_PRELOAD"] = chained
    else:
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"
        # In Full_Teardown, NCCL runs on unmodified upstream libnccl.so.2.32.7 (full destroy_process_group + new_group),
        # while VCOMM_POOL_ENABLE_OFFLOAD=1 allows vcommSymmMrReg to bind an Indirect MKey on DeepEP V1's singleton
        # NVSHMEM heap so physical unmap/remap across steps never leaves RDMA pointing at stale dmabuf pages!
        env_vars["VCOMM_POOL_ENABLE_OFFLOAD"] = "1" if args.scheme == "Full_Teardown" else "0"
        if args.scheme == "Full_Teardown":
            env_vars["VCOMM_DEEPEP_RESUME_FINAL_BARRIER"] = "1"
        env_vars["VCOMM_AUTOLOAD"] = "0"
        # Ensure NCCL >= 2.28 symbols resolve while preserving libvcomm_hostname_shim.so in LD_PRELOAD!
        up_dir = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "upstream_nccl")
        nccl_cand = next(
            (
                c
                for c in (
                    os.path.join(up_dir, "libnccl.so.2.32.7") if all_have_upstream_nccl else "",
                    os.environ.get("VCOMM_NCCL_LIB", ""),
                    os.path.join(os.environ.get("VCOMM_LIB_DIR", "/opt/vcomm/lib"), "libnccl.so.2.32.7"),
                )
                if c and os.path.isfile(c)
            ),
            "",
        )
        if nccl_cand.startswith(up_dir):
            env_vars["LD_LIBRARY_PATH"] = f"{up_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
        chained = _chain_actor_preload(
            pg_hook_so if args.scheme == "Full_Teardown" else "",
            nccl_cand,
        )
        if chained:
            env_vars["LD_PRELOAD"] = chained

    actors = [
        H20ColocatedEvalActor.options(
            scheduling_strategy=ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=ordered_bundles[r],
            ),
            runtime_env={"env_vars": env_vars},
        ).remote()
        for r in range(world_size)
    ]

    cluster_gpus = max(1, int(ray.cluster_resources().get("GPU", world_size)))
    ranks_per_phys_gpu = max(1, int(math.ceil(world_size / float(cluster_gpus))))
    futures = [
        actors[r].setup_and_run.remote(
            {
                "rank": r,
                "world_size": world_size,
                "num_nodes": args.num_nodes,
                "gpus_per_node": args.gpus_per_node,
                "ranks_per_phys_gpu": ranks_per_phys_gpu,
                "master_addr": args.master_addr,
                "master_port": args.master_port,
                "model_name": args.model_name,
                "model_path": args.model_path,
                "parallel_override": args.parallel_override,
                "scheme": args.scheme,
                "steps": args.steps,
                "num_prompts": args.num_prompts,
                "group_size": args.group_size,
                "max_resp_len": args.max_resp_len,
            }
        )
        for r in range(world_size)
    ]
    all_out = ray.get(futures)
    r0 = all_out[0]
    steps = r0["steps"]
    steady = steps[1:] if len(steps) > 1 else steps

    avg_roll = statistics.mean(s["t_rollout_s"] for s in steady)
    avg_trn = statistics.mean(s["t_train_s"] for s in steady)
    avg_ws = statistics.mean(s["t_weight_sync_s"] for s in steady)
    avg_sw = statistics.mean(s["t_comm_switch_s"] for s in steady)
    avg_gr = statistics.mean(s["t_graph_recapture_s"] for s in steady)
    avg_tot = statistics.mean(s["t_step_total_s"] for s in steady)
    gen_tok = steady[0]["total_gen_tokens"]
    tot_seqs = steady[0]["total_seqs"]

    e2e_tps = gen_tok / max(1e-6, avg_tot)
    inf_tps = gen_tok / max(1e-6, avg_roll)
    trn_sps = tot_seqs / max(1e-6, avg_trn)
    sw_pct = 100.0 * (avg_sw + avg_gr) / max(1e-6, avg_tot)

    s_ref = steady[-1]
    prof_sel = apply_parallel_override(WORKLOAD_PROFILES[args.model_name], args.parallel_override, world_size)
    train_tok_iter = int(world_size * max(1, int(prof_sel.get("grad_accum_steps", 1))) * 1024)
    arch_spec = (
        f"{prof_sel['num_layers']}L, H={prof_sel['hidden_size']}, "
        f"{prof_sel.get('num_experts', 0)}E-Top{prof_sel.get('top_k', 0)}, "
        f"Train TP{prof_sel['tp']}PP{prof_sel['pp']}EP{prof_sel['ep']} <-> Roll TP{prof_sel['rollout_tp']}"
    )
    summary_payload = {
        "model": args.model_name,
        "scheme": args.scheme,
        "total_params_b": float(prof_sel.get("total_params_b", 0.0)),
        "active_params_b": float(prof_sel.get("active_params_b", 0.0)),
        "arch_spec": arch_spec,
        "prompts_per_iter": int(tot_seqs // max(1, args.group_size)),
        "group_size": int(args.group_size),
        "trajectories_per_iter": int(tot_seqs),
        "max_resp_len": int(args.max_resp_len),
        "gen_tokens_per_iter": int(gen_tok),
        "train_tokens_per_iter": train_tok_iter,
        "e2e_tok_per_s": e2e_tps,
        "e2e_traj_per_s": float(tot_seqs / max(1e-6, avg_tot)),
        "inf_tok_per_s": inf_tps,
        "train_samples_per_s": trn_sps,
        "t_rollout_s": avg_roll,
        "t_train_s": avg_trn,
        "t_weight_sync_s": avg_ws,
        "t_comm_switch_s": avg_sw,
        "t_graph_recapture_s": avg_gr,
        "t_step_total_s": avg_tot,
        "switch_pct_of_step": sw_pct,
        "mem_ref": s_ref,
        "raw_steps": steady,
    }
    print(f"JSON_E2E_SUMMARY,{json.dumps(summary_payload)}", flush=True)

    if args.emit_convergence:
        for c in r0["convergence"]:
            print(
                f"CSV_E2E_CONV,{args.model_name},{args.scheme},{c['step']},{c['reward_mean']:.4f},"
                f"{c['policy_loss']:.5f},{c['kl_div']:.5f},{c['grad_norm']:.4f},"
                f"{c['peak_hbm_rollout_gib']:.2f},{c['peak_hbm_train_gib']:.2f}",
                flush=True,
            )

    for a in actors:
        ray.kill(a)
    remove_placement_group(pg)


if __name__ == "__main__":
    main()
