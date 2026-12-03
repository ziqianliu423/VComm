#!/usr/bin/env python3
"""Split the 4x8 H20 (32-GPU) Qwen3.5-122B-A10B breakdown figure into TWO files:

  fig_h20_32gpu_qwen35_122b_breakdown_ab.{pdf,png}
      (a) Rollout Static Pool  +  (b) Train HBM, side by side
  fig_h20_32gpu_qwen35_122b_breakdown_c.{pdf,png}
      (c) Per-Iteration Stage Latency Breakdown

Both figures share the SAME font rcParams and the SAME physical figure WIDTH,
so inserting them in LaTeX with the same `width=` gives identical glyph sizes.

Usage:
  python scripts/h20_32gpu/plot_h20_32gpu_breakdown_split.py \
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

# ---------------------------------------------------------------------------
# Shared typography: applied identically to BOTH figures.
# ---------------------------------------------------------------------------
FONT_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 15.0,
    "axes.titlesize": 16.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 15.5,
    "axes.labelweight": "bold",
    "xtick.labelsize": 14.0,
    "ytick.labelsize": 14.5,
    "legend.fontsize": 15.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.25,
}

# Identical horizontal size for both figures is what keeps LaTeX-scaled
# font sizes equal when both are inserted with the same `width=`.
FIG_W = 8.5
FIG_H_AB = 3.45
FIG_H_C = 3.55


def draw_broken_bars_and_axis(ax, x_arr, bar_w: float, y_break_center: float,
                              gap_h: float, tilt: float) -> None:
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


def annotate_stack(ax, x, centers, values, heights, color, fmt="{:.1f}", min_h=1.2, fontsize=10.5):
    """Label stacked segments: centers/values/heights are per-bar arrays; skip tiny segments."""
    for xi, cy, val, h in zip(x, centers, values, heights):
        if h < min_h:
            continue
        ax.text(xi, cy, fmt.format(val), ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=color, zorder=10)


def load_data(jsonl: Path) -> dict:
    by_scheme = {}
    for ln in jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            by_scheme[obj["scheme"]] = obj

    order = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]
    rows = [by_scheme[k] for k in order]

    total_hbm = float(rows[0]["mem_ref"]["total_hbm_gib"])
    roll_static_cap = total_hbm * 0.70

    def _mean_step(r, field: str) -> float:
        return float(statistics.mean(s[field] for s in r["raw_steps"]))

    # (a) Rollout: use the REAL per-GPU weight copy recorded in mem_ref. The old code
    # back-computed "weights" as roll_static_cap - leak - kv, which silently folded the
    # communication leak and other resident state into the Weights segment (58.2 GiB vs
    # the measured 56.86 GiB).
    roll_weights = np.array([float(r["mem_ref"]["rollout_weights_gib"]) for r in rows])
    roll_active_comm = np.array([_mean_step(r, "roll_active_comm_gib") for r in rows])
    # "Pinned inactive comm" = the train-side NCCL+EP pool still resident during
    # rollout (leak_*_inf). VCommPool removes it -> 0; that is the whole gain.
    roll_pinned_comm = np.array([_mean_step(r, "leak_nccl_inf") + _mean_step(r, "leak_ep_inf") for r in rows])
    roll_avail_kv = np.array([_mean_step(r, "avail_kv_gib") for r in rows])
    # Rollout peak HBM is NOT recorded in the E2E JSONL. Use the measured peak from
    # the companion slime waterfall (h20_slime_qwen3_5_122b_a10b_4x8.json,
    # avg_rollout_peak_hbm_gib=81.77, same model but a different TP/PP topology).
    # The gap between that peak and the three measured components is labeled as
    # "Runtime (act/graph/etc.)" -- a reference-scale residual, not E2E-measured.
    ROLLOUT_PEAK_GIB = 81.77
    # Activation + KV cache absorbs both the metered KV quota and the runtime
    # residual (activations / CUDA Graph / real KV tensors). It is the only
    # bucket that is a residual: peak - weights - active comm - pinned comm.
    roll_act_kv = np.maximum(0.0, ROLLOUT_PEAK_GIB - roll_weights - roll_active_comm - roll_pinned_comm)
    roll_runtime = roll_act_kv  # kept as an alias for the return dict / other callers

    # (b) Train: every segment must come from the JSONL measurements. The old hardcoded
    # 66.27 GiB weight+optimizer and the 95-GiB-residual "train comm" (7.3 GiB) did not
    # match the measured 55.45 GiB / 4.89 GiB and inflated the whole stack by ~13 GiB.
    trn_wt_opt_grad = np.array([float(r["mem_ref"]["train_weights_opt_gib"]) for r in rows])
    trn_active_comm = np.array([float(r["mem_ref"]["train_active_comm_gib"]) for r in rows])
    trn_leak_roll = np.array([_mean_step(r, "leak_nccl_trn") + _mean_step(r, "leak_ep_trn") for r in rows])
    trn_avail_act = np.array([_mean_step(r, "avail_act_gib") for r in rows])
    trn_reserved = np.maximum(0.0, total_hbm - trn_wt_opt_grad - trn_active_comm - trn_leak_roll - trn_avail_act)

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

    return dict(
        total_hbm=total_hbm, roll_static_cap=roll_static_cap,
        roll_weights=roll_weights, roll_active_comm=roll_active_comm,
        roll_pinned_comm=roll_pinned_comm, roll_act_kv=roll_act_kv,
        roll_avail_kv=roll_avail_kv, roll_runtime=roll_runtime,
        rollout_peak_gib=ROLLOUT_PEAK_GIB,
        trn_wt_opt_grad=trn_wt_opt_grad, trn_avail_act=trn_avail_act,
        trn_leak_roll=trn_leak_roll, trn_active_comm=trn_active_comm, trn_reserved=trn_reserved,
        t_rollout=t_rollout, t_train_ws=t_train_ws, t_sw_vmm=t_sw_vmm,
        t_td_destroy_boot=t_td_destroy_boot, t_td_qp_mr=t_td_qp_mr,
        t_graph_recap=t_graph_recap, t_total=t_total,
    )


def plot_ab(d: dict) -> plt.Figure:
    """Figure 1: (a) Rollout Static Pool + (b) Train HBM, side by side."""
    schemes_x = ["No-\nOffload", "NCCL\n2.32", "Tear-\ndown", "VComm"]
    C_WT, C_RT = "#DCE4EC", "#879BB0"
    C_LEAK_A, C_LEAK_B = "#DC5353", "#E47E42"
    C_KV_GOOD, C_ACT_HI = "#19967B", "#2F72B8"
    C_ACTIVE_COMM = "#879BB0"  # rollout-side active NCCL+EP pool (needed during decode)
    C_ACTHI_KV = "#19967B"     # activations + KV cache (the working set that can grow)
    C_PINNED = "#DC5353"       # train-side comm pool pinned in rollout (wasted)
    C_RESID = "#B9C3CE"   # non-rollout resident state inside the 0.70 static pool
    C_FREE = "#E8EDF2"    # unallocated / reserved HBM below the 95 GiB cap

    fig = plt.figure(figsize=(FIG_W, FIG_H_AB), facecolor="white")
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.0, 1.0],
        left=0.110, right=0.985, top=0.86, bottom=0.46, wspace=0.13,
    )
    x = np.arange(4)
    bw = 0.60

    # ---- (a) Rollout HBM: four logical buckets up to the 81.77 GiB peak ----
    #   Weights              : rollout_weights_gib (measured)
    #   Active comm          : roll_active_comm_gib, NCCL+EP used by rollout (measured)
    #   Activation + KV cache: residual = peak - weights - active - pinned
    #   Pinned inactive comm : leak_*_inf, train comm pool pinned during rollout
    # VCommPool's gain is visible as the red pinned bucket disappearing (4.89->0)
    # and reappearing as green activation+KV headroom.
    ax1 = fig.add_subplot(gs[0, 0])
    y_base_a, y_break_a = 50.0, 51.2
    ax1.bar(x, d["roll_weights"] - y_base_a, bw, bottom=y_base_a,
            color=C_WT, edgecolor="#52657A", linewidth=1.0, label="Weights")
    b0 = d["roll_weights"].copy()
    ax1.bar(x, d["roll_active_comm"], bw, bottom=b0, color=C_ACTIVE_COMM,
            edgecolor="#3E5063", linewidth=1.0, label="Active comm")
    b0 = b0 + d["roll_active_comm"]
    ax1.bar(x, d["roll_act_kv"], bw, bottom=b0, color=C_ACTHI_KV,
            edgecolor="#0B5345", linewidth=1.05, label="Activation + KV cache")
    b0 = b0 + d["roll_act_kv"]
    ax1.bar(x, d["roll_pinned_comm"], bw, bottom=b0, color=C_PINNED,
            edgecolor="#8C1D1D", linewidth=1.0, hatch="//", label="Pinned inactive comm")
    # Two broken-axis marks on panel (a): one inside Weights (0 -> 50) and one
    # inside Activation+KV, mirroring the way the weight segment is compressed.
    y_break_akv = 70.0
    draw_broken_bars_and_axis(ax1, x, bw, y_break_a, gap_h=0.46, tilt=0.22)
    draw_broken_bars_and_axis(ax1, x, bw, y_break_akv, gap_h=0.46, tilt=0.22)
    annotate_stack(ax1, x, y_base_a + (d["roll_weights"] - y_base_a) / 2.0,
                   d["roll_weights"], d["roll_weights"] - y_base_a, "#334155", fontsize=12.0)
    annotate_stack(ax1, x, d["roll_weights"] + d["roll_active_comm"] / 2.0,
                   d["roll_active_comm"], d["roll_active_comm"], "#1F2937", fontsize=11.5,
                   fmt="{:.1f}")
    annotate_stack(ax1, x, d["roll_weights"] + d["roll_active_comm"] + d["roll_act_kv"] * 0.42,
                   d["roll_act_kv"], d["roll_act_kv"], "white", fontsize=13.0)
    annotate_stack(ax1, x, d["roll_weights"] + d["roll_active_comm"] + d["roll_act_kv"] + d["roll_pinned_comm"] / 2.0,
                   d["roll_pinned_comm"], d["roll_pinned_comm"], "white", fontsize=11.5,
                   fmt="{:.1f}")
    ax1.set_ylim(y_base_a, d["rollout_peak_gib"] + 2.7)
    ax1.set_yticks([y_base_a, 56, 65, d["rollout_peak_gib"]])
    ax1.set_yticklabels(["0", "56", "65", "81.8"])
    ax1.set_xticks(x)
    ax1.set_xticklabels(schemes_x)
    ax1.set_ylabel("HBM (GiB)")
    ax1.set_title("(a) Rollout HBM (81.8 GiB peak)", pad=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # ---- (b) Train HBM ----
    ax2 = fig.add_subplot(gs[0, 1])
    y_base_b, y_break_b = 45.0, 47.0  # break inside Weights+Opt (now measured 55.45 GiB)
    ax2.bar(x, d["trn_wt_opt_grad"] - y_base_b, bw, bottom=y_base_b,
            color=C_WT, edgecolor="#52657A", linewidth=1.0, label="Weights+Opt")
    t0 = d["trn_wt_opt_grad"].copy()
    ax2.bar(x, d["trn_active_comm"], bw, bottom=t0, color=C_RT,
            edgecolor="#3E5063", linewidth=1.0, label="Train comm pool (active)")
    t0 = t0 + d["trn_active_comm"]
    ax2.bar(x, d["trn_leak_roll"], bw, bottom=t0, color=C_LEAK_B,
            edgecolor="#9A3412", linewidth=1.0, hatch="//", label="Roll comm pool (leaked in train)")
    t0 = t0 + d["trn_leak_roll"]
    ax2.bar(x, d["trn_avail_act"], bw, bottom=t0, color=C_ACT_HI,
            edgecolor="#1E3A8A", linewidth=1.05, label="Act. Pool")
    t0 = t0 + d["trn_avail_act"]
    ax2.bar(x, d["trn_reserved"], bw, bottom=t0, color=C_FREE,
            edgecolor="#9AA7B4", linewidth=0.9, label="Reserved")
    draw_broken_bars_and_axis(ax2, x, bw, y_break_b, gap_h=0.45, tilt=0.22)
    # Weights+Opt is a short segment above the broken axis; place its label near the
    # top of the segment so the slanted break marker never covers the number.
    annotate_stack(ax2, x, (y_base_b + d["trn_wt_opt_grad"]) / 2.0 + 1.2,
                   d["trn_wt_opt_grad"], d["trn_wt_opt_grad"] - y_base_b, "#334155", fontsize=12.5)
    annotate_stack(ax2, x, d["trn_wt_opt_grad"] + d["trn_active_comm"] / 2.0,
                   d["trn_active_comm"], d["trn_active_comm"], "white", fontsize=12.0)
    annotate_stack(ax2, x, d["trn_wt_opt_grad"] + d["trn_active_comm"] + d["trn_leak_roll"] / 2.0,
                   d["trn_leak_roll"], d["trn_leak_roll"], "white", fontsize=12.0)
    annotate_stack(ax2, x, d["trn_wt_opt_grad"] + d["trn_active_comm"] + d["trn_leak_roll"] + d["trn_avail_act"] / 2.0,
                   d["trn_avail_act"], d["trn_avail_act"], "white", fontsize=12.0)
    annotate_stack(ax2, x, t0 + d["trn_reserved"] / 2.0,
                   d["trn_reserved"], d["trn_reserved"], "#475569", fontsize=10.5, min_h=2.0,
                   fmt="{:.1f}")
    ax2.axhline(d["total_hbm"], color="#C81E1E", linestyle="--", linewidth=1.3)
    ax2.text(3.42, d["total_hbm"] + 0.35, "HBM Cap (95G)",
             ha="right", va="bottom", fontsize=12.0, fontweight="bold", color="#C81E1E")
    ax2.set_ylim(y_base_b, 98.8)
    ax2.set_yticks([y_base_b, 65, 80, 95])
    ax2.set_yticklabels(["0", "65", "80", "95"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(schemes_x)
    ax2.set_title("(b) Train HBM", pad=8)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    # One shared legend across both panels (10 entries) in three rows.
    handles, labels = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    handles += h2
    labels += l2
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.50, 0.005), ncol=3,
               frameon=False, columnspacing=1.1, handlelength=1.05, handletextpad=0.4,
               fontsize=9.6)
    return fig


def plot_c(d: dict) -> plt.Figure:
    """Figure 2: (c) Per-Iteration Stage Latency Breakdown."""
    schemes_y = ["No-Offload", "NCCL 2.32", "Teardown", "VComm"]
    S_ROLL, S_TRAIN = "#3A78C9", "#209E76"
    S_VMM_SW, S_TD_BOOT = "#F29D26", "#E66C2E"
    S_TD_QP, S_GRAPH = "#D23B3B", "#7E4FD0"

    fig = plt.figure(figsize=(FIG_W, FIG_H_C), facecolor="white")
    ax3 = fig.add_axes([0.185, 0.17, 0.805, 0.59])

    y = np.array([3.0, 2.0, 1.0, 0.0])
    bh = 0.56
    left = np.zeros(4)

    ax3.barh(y, d["t_rollout"], bh, left=left, color=S_ROLL,
             edgecolor="#1E40AF", linewidth=1.0, label="Rollout")
    for i in range(4):
        ax3.text(left[i] + d["t_rollout"][i] / 2.0, y[i], f"{d['t_rollout'][i]:.1f}s",
                 ha="center", va="center", fontsize=13.5, fontweight="bold", color="white")
    left = left + d["t_rollout"]

    ax3.barh(y, d["t_train_ws"], bh, left=left, color=S_TRAIN,
             edgecolor="#065F46", linewidth=1.0, label="Train")
    for i in range(4):
        ax3.text(left[i] + d["t_train_ws"][i] / 2.0, y[i], f"{d['t_train_ws'][i]:.1f}s",
                 ha="center", va="center", fontsize=13.0, fontweight="bold", color="white")
    left = left + d["t_train_ws"]

    ax3.barh(y, d["t_sw_vmm"], bh, left=left, color=S_VMM_SW,
             edgecolor="#92400E", linewidth=0.95, label="Suspend/Resume")
    left = left + d["t_sw_vmm"]

    ax3.barh(y, d["t_td_destroy_boot"], bh, left=left, color=S_TD_BOOT,
             edgecolor="#7C2D12", linewidth=0.95, hatch="//", label="Destroy+Init")
    for i in range(4):
        if d["t_td_destroy_boot"][i] > 2.0:
            ax3.text(left[i] + d["t_td_destroy_boot"][i] / 2.0, y[i],
                     f"{d['t_td_destroy_boot'][i]:.1f}s",
                     ha="center", va="center", fontsize=12.0, fontweight="bold", color="white")
    left = left + d["t_td_destroy_boot"]

    ax3.barh(y, d["t_td_qp_mr"], bh, left=left, color=S_TD_QP,
             edgecolor="#7F1D1D", linewidth=0.95, hatch="\\\\", label="QP/MR Rebuild")
    for i in range(4):
        if d["t_td_qp_mr"][i] > 2.0:
            ax3.text(left[i] + d["t_td_qp_mr"][i] / 2.0, y[i],
                     f"{d['t_td_qp_mr'][i]:.1f}s",
                     ha="center", va="center", fontsize=12.3, fontweight="bold", color="white")
    left = left + d["t_td_qp_mr"]

    ax3.barh(y, d["t_graph_recap"], bh, left=left, color=S_GRAPH,
             edgecolor="#4C1D95", linewidth=1.0, hatch="xx", label="CUDA Graph")
    for i in range(4):
        if d["t_graph_recap"][i] > 2.0:
            ax3.text(left[i] + d["t_graph_recap"][i] / 2.0, y[i],
                     f"{d['t_graph_recap'][i]:.1f}s",
                     ha="center", va="center", fontsize=12.3, fontweight="bold", color="white")
    left = left + d["t_graph_recap"]

    speedups = d["t_total"][0] / d["t_total"]
    for i in range(4):
        sp_txt = f"{d['t_total'][i]:.1f}s ({speedups[i]:.2f}×)"
        col = "#0F766E" if i == 3 else ("#B91C1C" if i == 2 else "#1E293B")
        ax3.text(left[i] + 0.8, y[i], sp_txt, ha="left", va="center",
                 fontsize=13.8, fontweight="bold", color=col)

    ax3.set_yticks(y)
    ax3.set_yticklabels(schemes_y, fontweight="bold")
    ax3.set_xlim(0, 63.0)
    ax3.set_ylim(-0.55, 3.55)
    ax3.set_xlabel("Iteration Latency (s)")
    ax3.legend(loc="lower center", bbox_to_anchor=(0.50, 1.005), ncol=3, frameon=False,
               columnspacing=1.0, handlelength=1.4, handletextpad=0.45)
    ax3.grid(axis="x", linestyle=":", alpha=0.45)
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path,
                    default=REPO_ROOT / "results" / "h20_32gpu" / "h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl")
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT / "results" / "h20_32gpu" / "figures")
    args = ap.parse_args()

    plt.rcParams.update(FONT_RC)  # identical typography for both figures
    d = load_data(args.jsonl)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    figs = {
        "fig_h20_32gpu_qwen35_122b_breakdown_ab": plot_ab(d),
        "fig_h20_32gpu_qwen35_122b_breakdown_c": plot_c(d),
    }
    for name, fig in figs.items():
        for ext in ("pdf", "png"):
            out_p = args.out_dir / f"{name}.{ext}"
            # No bbox_inches="tight": keep exact figsize so PDF width matches
            # FIG_W for both figures -> LaTeX `width=` scaling stays identical.
            fig.savefig(out_p, facecolor="white")
            print(f"Saved: {out_p}")
        plt.close(fig)


if __name__ == "__main__":
    main()
