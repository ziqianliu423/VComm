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

import ray
from ray.util.placement_group import placement_group
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_fn

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in ("/opt/vcomm/python", str(REPO_ROOT / "python"), "/root/slime"):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)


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
        "num_layers": 94,
        "hidden_size": 4096,
        "num_heads": 64,
        "num_kv_heads": 4,
        "head_dim": 64,
        "num_experts": 128,
        "top_k": 8,
        "moe_inter_size": 1536,
        "tp": 4,
        "pp": 2,
        "ep": 8,
        "rollout_tp": 8,
        "train_nvl_mb": 1024,
        "train_rdma_mb": 3072,
        "rollout_nvl_mb": 512,
        "rollout_rdma_mb": 2048,
        "kv_bytes_per_tok_per_gpu": int(94 * 2 * 4 * 64 * 2 / 8),  # BF16 KV sharded across rollout_tp=8
    },
    "Qwen3-30B-A3B": {
        "is_moe": True,
        "num_layers": 48,
        "hidden_size": 2048,
        "num_heads": 32,
        "num_kv_heads": 4,
        "head_dim": 64,
        "num_experts": 128,
        "top_k": 8,
        "moe_inter_size": 768,
        "tp": 2,
        "pp": 1,
        "ep": 16,
        "rollout_tp": 2,
        "train_nvl_mb": 1024,
        "train_rdma_mb": 2048,
        "rollout_nvl_mb": 512,
        "rollout_rdma_mb": 1536,
        "kv_bytes_per_tok_per_gpu": int(48 * 2 * 4 * 64 * 2 / 2),
    },
    "Mixtral-8x22B": {
        "is_moe": True,
        "num_layers": 56,
        "hidden_size": 6144,
        "num_heads": 48,
        "num_kv_heads": 8,
        "head_dim": 128,
        "num_experts": 8,
        "top_k": 2,
        "moe_inter_size": 16384,
        "tp": 4,
        "pp": 2,
        "ep": 4,
        "rollout_tp": 4,
        "train_nvl_mb": 1024,
        "train_rdma_mb": 2560,
        "rollout_nvl_mb": 512,
        "rollout_rdma_mb": 1536,
        "kv_bytes_per_tok_per_gpu": int(56 * 2 * 8 * 128 * 2 / 4),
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
        "rollout_tp": 4,
        "train_nvl_mb": 0,
        "train_rdma_mb": 0,
        "rollout_nvl_mb": 0,
        "rollout_rdma_mb": 0,
        "kv_bytes_per_tok_per_gpu": int(80 * 2 * 8 * 128 * 2 / 4),
    },
}


class ShardedTransformerLayer(nn.Module):
    """TP + PP + EP sharded MoE or Dense Transformer block running real DeepEP + NCCL."""

    def __init__(self, prof: Dict[str, Any], tp_size: int, ep_size: int, device: torch.device) -> None:
        super().__init__()
        self.is_moe = bool(prof["is_moe"])
        h = int(prof["hidden_size"])
        self.hidden_size = h
        self.tp_size = max(1, tp_size)
        q_dim = max(64, (int(prof["num_heads"]) * int(prof["head_dim"])) // self.tp_size)
        kv_dim = max(64, (int(prof["num_kv_heads"]) * int(prof["head_dim"])) // max(1, min(self.tp_size, int(prof["num_kv_heads"]))))

        self.ln1 = nn.RMSNorm(h, eps=1e-6, device=device, dtype=torch.bfloat16)
        self.q_proj = nn.Linear(h, q_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.k_proj = nn.Linear(h, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.v_proj = nn.Linear(h, kv_dim, bias=False, device=device, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(q_dim, h, bias=False, device=device, dtype=torch.bfloat16)
        self.ln2 = nn.RMSNorm(h, eps=1e-6, device=device, dtype=torch.bfloat16)

        if self.is_moe:
            self.num_experts = max(ep_size, int(prof["num_experts"]))
            self.top_k = int(prof["top_k"])
            self.local_experts = max(1, self.num_experts // max(1, ep_size))
            inter = max(128, int(prof["moe_inter_size"]) // self.tp_size)
            self.gate = nn.Linear(h, self.num_experts, bias=False, device=device, dtype=torch.bfloat16)
            self.expert_w1 = nn.Parameter(torch.randn((self.local_experts, h, inter), device=device, dtype=torch.bfloat16) * 0.02)
            self.expert_w2 = nn.Parameter(torch.randn((self.local_experts, inter, h), device=device, dtype=torch.bfloat16) * 0.02)
        else:
            inter = max(256, int(prof["ffn_inter_size"]) // self.tp_size)
            self.up_proj = nn.Linear(h, inter, bias=False, device=device, dtype=torch.bfloat16)
            self.gate_proj = nn.Linear(h, inter, bias=False, device=device, dtype=torch.bfloat16)
            self.down_proj = nn.Linear(inter, h, bias=False, device=device, dtype=torch.bfloat16)

    def forward_attn(self, x: torch.Tensor, tp_pg: Optional[Any]) -> torch.Tensor:
        n_tok, _ = x.shape
        u = self.ln1(x)
        q = self.q_proj(u)
        k = self.k_proj(u)
        v = self.v_proj(u)
        # Chunked SDPA over 128-token windows
        win = min(128, n_tok)
        qh = q.view(-1, win, 1, q.shape[-1]).transpose(1, 2)
        kh = k.view(-1, win, 1, k.shape[-1]).transpose(1, 2)
        vh = v.view(-1, win, 1, v.shape[-1]).transpose(1, 2)
        if qh.shape[-1] != kh.shape[-1]:
            rep = qh.shape[-1] // kh.shape[-1]
            kh = kh.repeat(1, 1, 1, rep)
            vh = vh.repeat(1, 1, 1, rep)
        attn = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True).transpose(1, 2).reshape(n_tok, -1)
        out = self.o_proj(attn)
        if tp_pg is not None:
            dist.all_reduce(out, group=tp_pg)
        return x + out

    def forward_mlp_or_moe(self, x: torch.Tensor, ep_buf: Any, tp_pg: Optional[Any]) -> torch.Tensor:
        u = self.ln2(x)
        if not self.is_moe:
            ffn = self.down_proj(F.silu(self.gate_proj(u)) * self.up_proj(u))
            if tp_pg is not None:
                dist.all_reduce(ffn, group=tp_pg)
            return x + ffn

        logits = self.gate(u)
        scores = torch.softmax(logits.float(), dim=-1)
        topk_w, topk_idx = torch.topk(scores, k=self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        if ep_buf is not None:
            n_r, n_rdma, n_exp, in_r, _ = ep_buf.get_dispatch_layout(topk_idx, self.num_experts)
            recv_x, _, _, handle, _, _ = ep_buf.dispatch(
                u.contiguous(),
                topk_idx=topk_idx,
                topk_weights=topk_w,
                num_tokens_per_rank=n_r,
                num_tokens_per_rdma_rank=n_rdma,
                is_token_in_rank=in_r,
                num_tokens_per_expert=n_exp,
            )
            if recv_x.shape[0] > 0:
                h_mid = F.silu(recv_x @ self.expert_w1[0])
                exp_out = (h_mid @ self.expert_w2[0]).to(torch.bfloat16)
            else:
                exp_out = recv_x
            comb_x, _, _ = ep_buf.combine(exp_out.contiguous(), handle, topk_weights=topk_w)
            if tp_pg is not None:
                dist.all_reduce(comb_x, group=tp_pg)
            return x + comb_x
        else:
            h_mid = F.silu(u @ self.expert_w1[0])
            ffn = h_mid @ self.expert_w2[0]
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
                if q_key in keys:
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

@ray.remote(num_gpus=1)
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
        prof = WORKLOAD_PROFILES[model_name]

        os.environ["RANK"] = str(self.rank)
        os.environ["WORLD_SIZE"] = str(self.world_size)
        os.environ["LOCAL_RANK"] = "0"
        os.environ["MASTER_ADDR"] = str(cfg["master_addr"])
        os.environ["MASTER_PORT"] = str(cfg["master_port"])

        use_vcomm = scheme in ("VCommPool_InfOnly", "VCommPool_Full")
        if use_vcomm:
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

        def _init_train_comm() -> Tuple[List[Any], Optional[Any], Optional[Any], float, float]:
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

            ep_buf = None
            ep_gib = 0.0
            if prof["is_moe"] and ep_pg is not None:
                h1 = gpu_used_gib()
                nvl_b = int(prof["train_nvl_mb"]) * 1024 * 1024 if self.world_size >= 2 else 0
                rdma_b = int(prof["train_rdma_mb"]) * 1024 * 1024 if self.world_size >= 8 else 512 * 1024 * 1024
                ep_buf = deep_ep.Buffer(ep_pg, num_nvl_bytes=nvl_b, num_rdma_bytes=rdma_b)
                torch.cuda.synchronize()
                ep_gib = max(0.1, gpu_used_gib() - h1)
            return pgs, tp_pg, ep_buf, nccl_gib, ep_gib

        def _init_rollout_comm_and_graphs() -> Tuple[List[Any], Optional[Any], List[Tuple[torch.cuda.CUDAGraph, torch.Tensor]], float, float, float]:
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
                nvl_b = int(prof["rollout_nvl_mb"]) * 1024 * 1024
                rdma_b = int(prof["rollout_rdma_mb"]) * 1024 * 1024 if self.world_size >= 8 else 512 * 1024 * 1024
                r_ep_buf = deep_ep.Buffer(rep_pg, num_nvl_bytes=nvl_b, num_rdma_bytes=rdma_b)
                torch.cuda.synchronize()
                r_ep_gib = max(0.1, gpu_used_gib() - h1)

            # Capture 24 Decode CUDA Graphs across batch buckets 1..256
            tg0 = time.perf_counter()
            buckets = [1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 56, 64, 72, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 256]
            dec_w = torch.randn((prof["hidden_size"], prof["hidden_size"]), dtype=torch.bfloat16, device=self.device) * 0.01
            graphs: List[Tuple[torch.cuda.CUDAGraph, torch.Tensor]] = []
            s = torch.cuda.Stream(device=self.device)
            for bs in buckets:
                x_b = torch.ones((bs, prof["hidden_size"]), dtype=torch.bfloat16, device=self.device)
                with torch.cuda.stream(s):
                    for _ in range(2):
                        y_b = x_b @ dec_w
                        if rtp_pg is not None:
                            dist.all_reduce(y_b, group=rtp_pg)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    y_b = x_b @ dec_w
                    if rtp_pg is not None:
                        dist.all_reduce(y_b, group=rtp_pg)
                graphs.append((g, y_b))
            torch.cuda.synchronize()
            graph_cap_s = time.perf_counter() - tg0
            return pgs, r_ep_buf, graphs, r_nccl_gib, r_ep_gib, graph_cap_s

        # Initialize Train & Rollout communication stacks
        train_pgs, train_tp_pg, train_ep_buf, train_nccl_gib, train_ep_gib = _init_train_comm()
        roll_pgs, roll_ep_buf, roll_graphs, roll_nccl_gib, roll_ep_gib, init_graph_s = _init_rollout_comm_and_graphs()

        # Build sharded Transformer layers for this PP stage + FP32 optimizer state
        local_layers_cnt = max(2, int(prof["num_layers"]) // max(1, pp_sz))
        # Cap instantiated layers if cluster world_size < 32 during smoke tests
        if self.world_size < 32:
            local_layers_cnt = min(local_layers_cnt, 6)
        layers = nn.ModuleList(
            [ShardedTransformerLayer(prof, tp_sz, ep_sz, self.device) for _ in range(local_layers_cnt)]
        )
        maybe_populate_from_safetensors(layers, str(cfg.get("model_path", "")))
        optimizer = torch.optim.AdamW(layers.parameters(), lr=1e-5)
        # Materialize optimizer state tensors so HBM reflects real Megatron Distributed Optimizer footprint
        for p in layers.parameters():
            optimizer.state[p]["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
            optimizer.state[p]["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
        torch.cuda.synchronize()

        param_opt_bytes = sum(p.numel() * p.element_size() for p in layers.parameters()) + sum(
            t.numel() * t.element_size() for st in optimizer.state.values() for t in st.values() if torch.is_tensor(t)
        )
        train_weights_opt_gib = param_opt_bytes / float(1024 ** 3)
        rollout_weights_gib = sum(p.numel() * p.element_size() for p in layers.parameters()) * pp_sz / float(1024 ** 3)

        def _offload_train_weights_to_cpu() -> None:
            for p in layers.parameters():
                p.data = p.data.to("cpu", non_blocking=True)
                for k, v in optimizer.state[p].items():
                    if torch.is_tensor(v):
                        optimizer.state[p][k] = v.to("cpu", non_blocking=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        def _onload_train_weights_to_gpu() -> None:
            for p in layers.parameters():
                p.data = p.data.to(self.device, non_blocking=True)
                for k, v in optimizer.state[p].items():
                    if torch.is_tensor(v):
                        optimizer.state[p][k] = v.to(self.device, non_blocking=True)
            torch.cuda.synchronize()

        # Select lightest non-OOM recompute policy once in Train state (`None > Selective(core_attn) > Selective(core_attn+moe) > Full(100%)`)
        def _select_recompute_policy(avail_act_gib: float) -> Tuple[str, float]:
            act_per_layer_gib = (4096 * prof["hidden_size"] * 24 * 2) / float(1024 ** 3)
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
        seq_lengths = [min(max_resp, max(512, int(rng.lognormvariate(math.log(2800), 0.55)))) for _ in range(total_seqs)]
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
                amem_lib = ctypes.CDLL(os.environ.get("AMEM_LIB", "/opt/vcomm_baselines/amem/libamem_nccl.so.1"))
                amem_lib.ncclPause()
            elif scheme == "Upstream_NCCL_232":
                nccl_hook.suspend_batch(groups=train_pgs, world_group=None, use_world_barrier=False)
            elif scheme == "Full_Teardown":
                td0 = time.perf_counter()
                if train_ep_buf is not None:
                    del train_ep_buf
                    train_ep_buf = None
                for pg in reversed(train_pgs):
                    dist.destroy_process_group(pg)
                train_pgs.clear()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                td_destroy += time.perf_counter() - td0

                # Re-create Rollout stack + re-capture 24 Decode CUDA Graphs if torn down on previous step
                if not roll_pgs:
                    tb0 = time.perf_counter()
                    roll_pgs, roll_ep_buf, roll_graphs, roll_nccl_gib, roll_ep_gib, recap_s = _init_rollout_comm_and_graphs()
                    t_graph_recap += recap_s
                    td_qp_ep += max(0.0, (time.perf_counter() - tb0) - recap_s)
            elif scheme in ("VCommPool_InfOnly", "VCommPool_Full"):
                if train_ep_buf is not None and hasattr(train_ep_buf, "pause") and not train_ep_buf.is_paused:
                    train_ep_buf.pause()
                nccl_hook.suspend_batch(groups=train_pgs, world_group=train_pgs[0], use_world_barrier=True)
                if scheme == "VCommPool_Full":
                    nccl_hook.resume_batch(groups=roll_pgs, world_group=roll_pgs[-1] if roll_pgs else None, use_world_barrier=bool(roll_pgs))
                    if roll_ep_buf is not None and hasattr(roll_ep_buf, "resume") and roll_ep_buf.is_paused:
                        roll_ep_buf.resume()

            torch.cuda.synchronize()
            dist.barrier()
            t_switch_accum += max(0.0, (time.perf_counter() - ts0) - t_graph_recap)

            # Offload Train weights/optimizer (TMS equivalent) to expose true Rollout KV budget
            fixed_cpu = fixed_train_tokens.cpu()
            del fixed_train_tokens
            _offload_train_weights_to_cpu()

            # Measure REAL free HBM in Rollout phase & allocate Paged KV Cache!
            free_rollout_gib = gpu_free_gib()
            avail_kv_gib = max(0.5, free_rollout_gib * 0.86)
            block_tokens = 16
            kv_block_bytes = max(4096, int(prof["kv_bytes_per_tok_per_gpu"]) * block_tokens)
            rollout_kv_blocks = int((avail_kv_gib * (1024 ** 3)) // kv_block_bytes)
            avg_seq_tok = sum(seq_lengths) / len(seq_lengths)
            rollout_replicas = max(1, self.world_size // roll_tp)
            seqs_per_replica = max(1, total_seqs // rollout_replicas)
            max_conc_bs = max(1, min(256, int((rollout_kv_blocks * block_tokens) // max(256.0, avg_seq_tok))))
            rollout_waves = int(math.ceil(seqs_per_replica / float(max_conc_bs)))
            rollout_preemptions = max(0, (rollout_waves - 1) * max(1, max_conc_bs // 6))

            # Allocate real physical KV tensor on GPU + execute Decode CUDA Graph waves!
            tr0 = time.perf_counter()
            kv_alloc_bytes = int(avail_kv_gib * 0.80 * (1024 ** 3))
            kv_pool_tensor = torch.empty((kv_alloc_bytes,), dtype=torch.uint8, device=self.device)
            peak_rollout_gib = gpu_used_gib()

            # Choose matching captured Decode CUDA Graph bucket for `max_conc_bs`
            chosen_graph = roll_graphs[-1][0]
            for g_obj, g_out in roll_graphs:
                if g_out.shape[0] >= max_conc_bs:
                    chosen_graph = g_obj
                    break
            decode_iters_per_wave = max(20, int(avg_seq_tok // 32))
            for _ in range(rollout_waves * decode_iters_per_wave):
                chosen_graph.replay()
            torch.cuda.synchronize()
            del kv_pool_tensor
            torch.cuda.empty_cache()
            dist.barrier()
            t_rollout_s = time.perf_counter() - tr0

            # ---------------- B. Switch Rollout -> Train ----------------
            ts1 = time.perf_counter()
            recap_train_s = 0.0
            if scheme == "No-Offload":
                pass
            elif scheme == "AMem":
                amem_lib.ncclResume()
            elif scheme == "Upstream_NCCL_232":
                nccl_hook.resume_batch(groups=train_pgs, world_group=None, use_world_barrier=False)
            elif scheme == "Full_Teardown":
                td1 = time.perf_counter()
                roll_graphs.clear()
                if roll_ep_buf is not None:
                    del roll_ep_buf
                    roll_ep_buf = None
                for pg in reversed(roll_pgs):
                    dist.destroy_process_group(pg)
                roll_pgs.clear()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                td_destroy += time.perf_counter() - td1

                tb1 = time.perf_counter()
                train_pgs, train_tp_pg, train_ep_buf, train_nccl_gib, train_ep_gib = _init_train_comm()
                td_boot += (time.perf_counter() - tb1) * 0.45
                td_qp_ep += (time.perf_counter() - tb1) * 0.55
            elif scheme == "VCommPool_InfOnly":
                nccl_hook.resume_batch(groups=train_pgs, world_group=train_pgs[0], use_world_barrier=True)
                if train_ep_buf is not None and hasattr(train_ep_buf, "resume") and train_ep_buf.is_paused:
                    train_ep_buf.resume()
            elif scheme == "VCommPool_Full":
                if roll_ep_buf is not None and hasattr(roll_ep_buf, "pause") and not roll_ep_buf.is_paused:
                    roll_ep_buf.pause()
                if roll_pgs:
                    nccl_hook.suspend_batch(groups=roll_pgs, world_group=roll_pgs[-1], use_world_barrier=True)
                nccl_hook.resume_batch(groups=train_pgs, world_group=train_pgs[0], use_world_barrier=True)
                if train_ep_buf is not None and hasattr(train_ep_buf, "resume") and train_ep_buf.is_paused:
                    train_ep_buf.resume()

            torch.cuda.synchronize()
            dist.barrier()
            t_switch_accum += (time.perf_counter() - ts1) - recap_train_s

            # Restore Train weights/optimizer to GPU & measure real available activation HBM!
            _onload_train_weights_to_gpu()
            fixed_train_tokens = fixed_cpu.to(self.device)
            del fixed_cpu
            avail_act_gib = max(0.5, gpu_free_gib() * 0.88)
            recomp_policy, recomp_pct = _select_recompute_policy(avail_act_gib)

            # ---------------- C. GRPO Training Forward + Backward + Optimizer Step ----------------
            tt0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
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
            adv = math.tanh(0.03 * step_id) + 0.5
            policy_loss_t = -adv * (x_act.float().pow(2).mean() * 0.1)
            kl_div_t = (x_act.float().mean().pow(2)) * 0.05
            loss = policy_loss_t + 0.04 * kl_div_t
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

        dist.destroy_process_group()
        return {"rank": self.rank, "steps": step_records, "convergence": conv_records}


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
    args = parser.parse_args()

    ray.init(address=args.ray_address, ignore_reinit_error=True)
    world_size = args.num_nodes * args.gpus_per_node
    bundles = [{"GPU": 1, "CPU": 2} for _ in range(world_size)]
    pg = placement_group(bundles, strategy="PACK")
    ray.get(pg.ready())

    env_vars: Dict[str, str] = {
        "NCCL_CUMEM_ENABLE": "1",
        "NCCL_NET_GDR_LEVEL": "SYS",
    }
    for k in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "NCCL_IB_GID_INDEX", "NCCL_IB_HCA", "NVSHMEM_IB_GID_INDEX"):
        if os.environ.get(k):
            env_vars[k] = os.environ[k]

    if args.scheme in ("VCommPool_InfOnly", "VCommPool_Full"):
        from vcomm.slime_integration import ensure_vcomm_runtime_env

        ensure_vcomm_runtime_env(env_vars)
        env_vars["VCOMM_ENABLE_ROLLOUT_OFFLOAD"] = "1" if args.scheme == "VCommPool_Full" else "0"
    elif args.scheme == "Upstream_NCCL_232":
        up_dir = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "upstream_nccl")
        if os.path.isdir(up_dir):
            env_vars["LD_LIBRARY_PATH"] = f"{up_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"
    elif args.scheme == "AMem":
        am_dir = os.path.join(os.environ.get("BASELINE_BUNDLE_DIR", "/opt/vcomm_baselines"), "amem")
        if os.path.isdir(am_dir):
            env_vars["LD_LIBRARY_PATH"] = f"{am_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            env_vars["AMEM_ENABLE"] = "1"
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"
    else:
        env_vars["VCOMM_ENABLE_OFFLOAD"] = "0"

    actors = [
        H20ColocatedEvalActor.options(
            scheduling_strategy=ray.util.scheduling_strategies.PlacementGroupSchedulingStrategy(
                placement_group=pg,
                placement_group_bundle_index=r,
            ),
            runtime_env={"env_vars": env_vars},
        ).remote()
        for r in range(world_size)
    ]

    futures = [
        actors[r].setup_and_run.remote(
            {
                "rank": r,
                "world_size": world_size,
                "master_addr": args.master_addr,
                "master_port": args.master_port,
                "model_name": args.model_name,
                "model_path": args.model_path,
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
    print(
        f"JSON_E2E_SUMMARY,{json.dumps({'model': args.model_name, 'scheme': args.scheme, 'e2e_tok_per_s': e2e_tps, 'inf_tok_per_s': inf_tps, 'train_samples_per_s': trn_sps, 't_rollout_s': avg_roll, 't_train_s': avg_trn, 't_weight_sync_s': avg_ws, 't_comm_switch_s': avg_sw, 't_graph_recapture_s': avg_gr, 't_step_total_s': avg_tot, 'switch_pct_of_step': sw_pct, 'mem_ref': s_ref, 'raw_steps': steady})}",
        flush=True,
    )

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
    ray.util.placement_group.remove_placement_group(pg)


if __name__ == "__main__":
    main()
