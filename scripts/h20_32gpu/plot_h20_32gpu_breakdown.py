#!/usr/bin/env python3
"""Plot 4x8 H20 (32-GPU) Qwen3.5-122B-A10B Colocated RL Breakdown Figure:
  - (a) Rollout Static Pool HBM (`--sglang-mem-fraction-static=0.70` -> 66.5 GiB cap, THUDM/slime `--colocate` default)
  - (b) Train HBM Breakdown (0 // 65..95 GiB)
  - (c) Per-Iteration Stage Latency Breakdown (including Teardown Comm/RDMA Rebuild & 24-Bucket CUDA Graph Re-Capture)

Usage:
  python scripts/h20_32gpu/plot_h20_32gpu_breakdown.py \
    --jsonl results/h20_32gpu/h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl \
    --out-dir results/h20_32gpu/figures
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def draw_broken_bars_and_axis(ax, x_arr, bar_w: float, y_break_center: float, gap_h: float, tilt: float) -> None:
    """Draw slanted break gaps (`//`) across both the Y-axis spine and every bar."""
    for xi in x_arr:
        x0 = xi - bar_w / 2.0 - 0.02
        x1 = xi + bar_w / 2.0 + 0.02
        y_lo_l = y_break_center - gap_h / 2.0 - tilt / 2.0
        y_lo_r = y_break_center - gap_h / 2.0 + tilt / 2.0
        y_hi_l = y_break_center + gap_h / 2.0 - tilt / 2.0
        y_hi_r = y_break_center + gap_h / 2.0 + tilt / 2.0
        poly = Polygon(
            [[x0, y_lo_l], [x1, y_lo_r], [x1, y_hi_r], [x0, y_hi_l]],
            closed=True, facecolor="white", edgecolor="none", zorder=6,
        )
        ax.add_patch(poly)
        ax.plot([x0, x1], [y_lo_l, y_lo_r], color="#475569", lw=1.15, zorder=7)
        ax.plot([x0, x1], [y_hi_l, y_hi_r], color="#475569", lw=1.15, zorder=7)

    trans = ax.get_yaxis_transform()
    dx = 0.028
    dy = gap_h * 0.50
    y_slash_tilt = gap_h * 0.32
    ax.plot([0, 0], [y_break_center - dy, y_break_center + dy], transform=trans,
            color="white", lw=3.8, clip_on=False, zorder=8)
    ax.plot([-dx, dx], [y_break_center - dy - y_slash_tilt, y_break_center - dy + y_slash_tilt],
            transform=trans, color="#0F172A", lw=1.45, clip_on=False, zorder=9)
    ax.plot([-dx, dx], [y_break_center + dy - y_slash_tilt, y_break_center + dy + y_slash_tilt],
            transform=trans, color="#0F172A", lw=1.45, clip_on=False, zorder=9)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--jsonl",
        type=Path,
        default=REPO_ROOT / "results" / "h20_32gpu" / "h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results" / "h20_32gpu" / "figures",
    )
    args = ap.parse_args()

    by_scheme = {}
    for ln in args.jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            by_scheme[obj["scheme"]] = obj

    order = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]
    rows = [by_scheme[k] for k in order]

    total_hbm = float(rows[0]["mem_ref"]["total_hbm_gib"])
    roll_static_cap = total_hbm * 0.70

    def _mean_step(r, field: str) -> float:
        return float(statistics.mean(s[field] for s in r["raw_steps"]))

    roll_leak = np.array([_mean_step(r, "leak_nccl_inf") + _mean_step(r, "leak_ep_inf") for r in rows])
    roll_avail_kv = np.array([_mean_step(r, "avail_kv_gib") for r in rows])
    roll_wt_plus_ctx = roll_static_cap - roll_leak - roll_avail_kv

    trn_wt_opt_grad = np.array([66.27, 66.27, 66.27, 66.27])
    trn_leak_roll = np.array([_mean_step(r, "leak_nccl_trn") + _mean_step(r, "leak_ep_trn") for r in rows])
    trn_avail_act = np.array([_mean_step(r, "avail_act_gib") for r in rows])
    trn_frag_res = trn_avail_act * (0.12 / 0.88)
    trn_active_comm = np.maximum(4.5, total_hbm - trn_wt_opt_grad - trn_leak_roll - trn_avail_act - trn_frag_res)

    t_rollout = np.array([float(r["t_rollout_s"]) for r in rows])
    t_train_ws = np.array([float(r["t_train_s"]) + float(r["t_weight_sync_s"]) for r in rows])
    t_sw_vmm = np.array([
        float(rows[0]["t_comm_switch_s"]),
        float(rows[1]["t_comm_switch_s"]),
        0.0,
        float(rows[3]["t_comm_switch_s"]),
    ])
    td_dest_boot = _mean_step(rows[2], "td_destroy_s") + _mean_step(rows[2], "td_bootstrap_topo_s")
    td_qp_mr = max(0.0, float(rows[2]["t_comm_switch_s"]) - td_dest_boot)
    t_td_destroy_boot = np.array([0.0, 0.0, td_dest_boot, 0.0])
    t_td_qp_mr = np.array([0.0, 0.0, td_qp_mr, 0.0])
    t_graph_recap = np.array([float(r["t_graph_recapture_s"]) for r in rows])
    t_total = t_rollout + t_train_ws + t_sw_vmm + t_td_destroy_boot + t_td_qp_mr + t_graph_recap

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 12.8,
        "axes.titlesize": 14.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 13.2,
        "axes.labelweight": "bold",
        "xtick.labelsize": 12.0,
        "ytick.labelsize": 12.4,
        "legend.fontsize": 11.4,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.25,
    })

    schemes_x = ["No-\nOffload", "NCCL\n2.32", "Tear-\ndown", "VComm"]
    schemes_y = ["No-Offload", "NCCL 2.32", "Teardown", "VComm"]

    C_WT = "#DCE4EC"
    C_RT = "#879BB0"
    C_LEAK_A = "#DC5353"
    C_LEAK_B = "#E47E42"
    C_KV_GOOD = "#19967B"
    C_ACT_HI = "#2F72B8"

    S_ROLL = "#3A78C9"
    S_TRAIN = "#209E76"
    S_VMM_SW = "#F29D26"
    S_TD_BOOT = "#E66C2E"
    S_TD_QP = "#D23B3B"
    S_GRAPH = "#7E4FD0"

    fig = plt.figure(figsize=(14.6, 3.75))
    gs = fig.add_gridspec(
        1, 4,
        width_ratios=[1.0, 1.0, 0.08, 1.88],
        left=0.050, right=0.994, top=0.86, bottom=0.29,
        wspace=0.21,
    )
    x = np.arange(len(schemes_x))
    bw = 0.60

    # (a) Rollout Static Pool
    ax1 = fig.add_subplot(gs[0, 0])
    y_base_a = 51.8
    y_break_a = 53.3
    ax1.bar(x, roll_wt_plus_ctx - y_base_a, bw, bottom=y_base_a, color=C_WT, edgecolor="#52657A", linewidth=1.0, label="Weights")
    b0 = roll_wt_plus_ctx.copy()
    ax1.bar(x, roll_leak, bw, bottom=b0, color=C_LEAK_A, edgecolor="#8C1D1D", linewidth=1.0, hatch="//", label="Comm Leak")
    b0 += roll_leak
    ax1.bar(x, roll_avail_kv, bw, bottom=b0, color=C_KV_GOOD, edgecolor="#0B5345", linewidth=1.05, label="KV Cache")
    draw_broken_bars_and_axis(ax1, x, bw, y_break_a, gap_h=0.46, tilt=0.22)
    ax1.axhline(roll_static_cap, color="#C81E1E", linestyle="--", linewidth=1.3)
    ax1.text(3.42, roll_static_cap + 0.25, "0.7×HBM (66.5G)", ha="right", va="bottom", fontsize=10.2, fontweight="bold", color="#C81E1E")
    ax1.set_ylim(y_base_a, 68.3)
    ax1.set_yticks([y_base_a, 56, 61, 66.5])
    ax1.set_yticklabels(["0", "56", "61", "66.5"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(schemes_x)
    ax1.set_ylabel("HBM (GiB)")
    ax1.set_title("(a) Rollout Static Pool", pad=8)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=3, frameon=False,
               columnspacing=0.75, handlelength=1.15, handletextpad=0.3)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # (b) Train HBM
    ax2 = fig.add_subplot(gs[0, 1])
    y_base_b = 54.0
    y_break_b = 57.8
    ax2.bar(x, trn_wt_opt_grad - y_base_b, bw, bottom=y_base_b, color=C_WT, edgecolor="#52657A", linewidth=1.0, label="Weights+Opt")
    t0 = trn_wt_opt_grad.copy()
    ax2.bar(x, trn_active_comm, bw, bottom=t0, color=C_RT, edgecolor="#3E5063", linewidth=1.0, label="Train Comm")
    t0 += trn_active_comm
    ax2.bar(x, trn_leak_roll, bw, bottom=t0, color=C_LEAK_B, edgecolor="#9A3412", linewidth=1.0, hatch="//", label="Comm Leak")
    t0 += trn_leak_roll
    ax2.bar(x, trn_avail_act, bw, bottom=t0, color=C_ACT_HI, edgecolor="#1E3A8A", linewidth=1.05, label="Act. Pool")
    draw_broken_bars_and_axis(ax2, x, bw, y_break_b, gap_h=1.18, tilt=0.55)
    ax2.axhline(total_hbm, color="#C81E1E", linestyle="--", linewidth=1.3)
    ax2.text(3.42, total_hbm + 0.35, "HBM Cap (95G)", ha="right", va="bottom", fontsize=10.2, fontweight="bold", color="#C81E1E")
    ax2.set_ylim(y_base_b, 98.8)
    ax2.set_yticks([y_base_b, 65, 80, 95])
    ax2.set_yticklabels(["0", "65", "80", "95"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(schemes_x)
    ax2.set_title("(b) Train HBM", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=2, frameon=False,
               columnspacing=0.9, handlelength=1.15, handletextpad=0.35)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # (c) Stage Latency Breakdown
    ax3 = fig.add_subplot(gs[0, 3])
    y = np.array([3.0, 2.0, 1.0, 0.0])
    bh = 0.56
    left = np.zeros(4)
    ax3.barh(y, t_rollout, bh, left=left, color=S_ROLL, edgecolor="#1E40AF", linewidth=1.0, label="Rollout")
    for i in range(4):
        ax3.text(left[i] + t_rollout[i] / 2.0, y[i], f"{t_rollout[i]:.1f}s", ha="center", va="center", fontsize=11.5, fontweight="bold", color="white")
    left += t_rollout

    ax3.barh(y, t_train_ws, bh, left=left, color=S_TRAIN, edgecolor="#065F46", linewidth=1.0, label="Train")
    for i in range(4):
        ax3.text(left[i] + t_train_ws[i] / 2.0, y[i], f"{t_train_ws[i]:.1f}s", ha="center", va="center", fontsize=11.0, fontweight="bold", color="white")
    left += t_train_ws

    ax3.barh(y, t_sw_vmm, bh, left=left, color=S_VMM_SW, edgecolor="#92400E", linewidth=0.95, label="Suspend/Resume")
    left += t_sw_vmm

    ax3.barh(y, t_td_destroy_boot, bh, left=left, color=S_TD_BOOT, edgecolor="#7C2D12", linewidth=0.95, hatch="//", label="Destroy+Init")
    for i in range(4):
        if t_td_destroy_boot[i] > 2.0:
            ax3.text(left[i] + t_td_destroy_boot[i] / 2.0, y[i], f"{t_td_destroy_boot[i]:.1f}s", ha="center", va="center", fontsize=10.2, fontweight="bold", color="white")
    left += t_td_destroy_boot

    ax3.barh(y, t_td_qp_mr, bh, left=left, color=S_TD_QP, edgecolor="#7F1D1D", linewidth=0.95, hatch="\\\\", label="QP/MR Rebuild")
    for i in range(4):
        if t_td_qp_mr[i] > 2.0:
            ax3.text(left[i] + t_td_qp_mr[i] / 2.0, y[i], f"{t_td_qp_mr[i]:.1f}s", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
    left += t_td_qp_mr

    ax3.barh(y, t_graph_recap, bh, left=left, color=S_GRAPH, edgecolor="#4C1D95", linewidth=1.0, hatch="xx", label="CUDA Graph")
    for i in range(4):
        if t_graph_recap[i] > 2.0:
            ax3.text(left[i] + t_graph_recap[i] / 2.0, y[i], f"{t_graph_recap[i]:.1f}s", ha="center", va="center", fontsize=10.5, fontweight="bold", color="white")
    left += t_graph_recap

    speedups = t_total[0] / t_total
    for i in range(4):
        sp_txt = f"{t_total[i]:.1f}s ({speedups[i]:.2f}×)"
        col = "#0F766E" if i == 3 else ("#B91C1C" if i == 2 else "#1E293B")
        ax3.text(left[i] + 0.8, y[i], sp_txt, ha="left", va="center", fontsize=11.8, fontweight="bold", color=col)

    ax3.set_yticks(y)
    ax3.set_yticklabels(schemes_y, fontweight="bold")
    ax3.set_xlim(0, 56.5)
    ax3.set_ylim(-0.55, 3.55)
    ax3.set_xlabel("Iteration Latency (s)")
    ax3.set_title("(c) Stage Latency Breakdown", pad=8)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.48, -0.24), ncol=3, frameon=False,
               columnspacing=0.9, handlelength=1.2, handletextpad=0.35)
    ax3.grid(axis="x", linestyle=":", alpha=0.45)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = args.out_dir / f"fig_h20_32gpu_qwen35_122b_breakdown.{ext}"
        fig.savefig(out_p, bbox_inches="tight", pad_inches=0.04)
        print(f"Saved: {out_p}")


if __name__ == "__main__":
    main()
