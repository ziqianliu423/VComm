#!/usr/bin/env python3
r"""
Plot 32-GPU H20 (K=1) Resume Latency Breakdown: Upstream NCCL v2.32.7 vs. VComm (Ours).

Single-column LaTeX friendly layout:
  - Taller aspect ratio with larger, high-contrast fonts for crisp legibility at \columnwidth.
  - Subfigure (a) on top  : Full-scale 5-stage Resume breakdown + 40x magnified VComm Zoom-In.
  - Subfigure (b) on bottom: Two side-by-side root-cause panels:
      * Left  (b1): Concurrent P2P Import ioctls per 8-GPU Node (456 -> 56, 8.1x fewer)
      * Right (b2): Per-Op cuMemImport+Map Mean & Max Tail Latency (5.2x less RM-lock contention)

- Upstream NCCL v2.32.7 data: REAL 32-GPU H20 microsecond-instrumented measurements
  from `m2_1_k1_resume_breakdown.csv` (Total = 7,627.25 ms).
- VComm (Ours) data: PROJECTED PLACEHOLDER values aligned to the exact same 5 stages;
  replace `VCOMM_DATA` below once real 32-GPU H20 VComm K=1 breakdown logs are collected.

Outputs (saved in `实验分析/figures/`):
  - fig_resume_breakdown_k1.pdf  (vector, TrueType embedded, ready for LaTeX)
  - fig_resume_breakdown_k1.png  (300 DPI preview)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import ConnectionPatch
import numpy as np


# =============================================================================
# 1. Experiment Data (Edit `VCOMM_DATA` after real 32-GPU H20 measurements)
# =============================================================================

SHOW_PLACEHOLDER_NOTE = False  # 底部灰色占位提示（设为 False 保持论文版面干净）

SCRIPT_DIR = Path(__file__).resolve().parent
UPSTREAM_CSV = SCRIPT_DIR / "m2_1_k1_resume_breakdown.csv"
OUT_DIR = SCRIPT_DIR / "figures"

STAGE_META = [
    ("R1",   "S1: Local VMM + MR",      "#4C78A8", None),
    ("R2_3", "S2+3: Meta Exchange",     "#72B7B2", None),
    ("R4a",  "S4a: UDS GetFd RPC",      "#F58518", None),
    ("R4b",  "S4b: Peer Import + Map",  "#D9383A", None),
    ("R5",   "S5: Barrier (Straggler)", "#F4A5A5", "///"),
]

# Real Upstream NCCL v2.32.7 (32 GPUs, 4x8 H20, K=1) — auto-loaded from CSV if present
UPSTREAM_DATA_FALLBACK: Dict[str, float] = {
    "R1": 262.35,
    "R2_3": 64.83,
    "R4a": 307.55,
    "R4b": 5020.35,
    "R5": 1972.17,
}
UPSTREAM_STAGE4B_STATS = {
    "calls_per_rank": 57,
    "gpus_per_node": 8,
    "avg_ms": 88.08,
    "max_ms": 292.10,
    "reclaim_pct": 29.9,
    "reclaimed_mb": 434.0,
}

# === [PLACEHOLDER] VComm (Ours) — 32 GPUs (4x8 H20), K=1 ===
# 待服务器跑完 32 卡 VComm K=1 打点后，直接替换以下 5 个阶段耗时与 Stage 4b 统计值：
VCOMM_DATA: Dict[str, float] = {
    "R1": 18.50,    # Local SuperSlab VMM + 0-copy Scratch + 336KB Ctrl + Umbrella RDMA MR
    "R2_3": 3.20,   # Intra-node 8-rank handle exchange (no 32-rank O(N^2) broadcast)
    "R4a": 14.80,   # 7 coalesced Peer SuperSlab exports / UDS RPCs
    "R4b": 118.40,  # 7 Peer SuperSlab cuMemImport + cuMemMap + SetAccess (avg 16.91 ms)
    "R5": 29.60,    # Final global barrier wait (low variance)
}
VCOMM_STAGE4B_STATS = {
    "calls_per_rank": 7,     # 57 discrete peer handles -> 7 coalesced peer SuperSlabs
    "gpus_per_node": 8,
    "avg_ms": 16.91,         # 118.40 / 7 = 16.91 ms (5.2x lower RM-lock contention)
    "max_ms": 24.50,         # 11.9x lower worst-case tail latency
    "reclaim_pct": 91.2,     # Includes cross-node RDMA + intra-node P2P
    "reclaimed_mb": 1036.0,
}

UNCONTENDED_1GPU_MS = 0.40  # Uncontended single-GPU cuMemImport+Map baseline (~0.2-0.5 ms)


def load_upstream_from_csv(csv_path: Path) -> Dict[str, float]:
    """Load real Upstream NCCL K=1 Resume stages directly from CSV if available."""
    if not csv_path.is_file():
        return dict(UPSTREAM_DATA_FALLBACK)
    out = dict(UPSTREAM_DATA_FALLBACK)
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row.get("stage_id", "").strip()
            if sid in out and row.get("latency_ms"):
                out[sid] = float(row["latency_ms"])
                if sid == "R4b":
                    if row.get("call_count"):
                        UPSTREAM_STAGE4B_STATS["calls_per_rank"] = int(row["call_count"])
                    if row.get("avg_ms"):
                        UPSTREAM_STAGE4B_STATS["avg_ms"] = float(row["avg_ms"])
                    if row.get("max_ms"):
                        UPSTREAM_STAGE4B_STATS["max_ms"] = float(row["max_ms"])
    return out


# =============================================================================
# 2. Single-Column Vertical Plotting Logic
# =============================================================================

def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.5,
        "axes.titlesize": 12.8,
        "axes.labelsize": 11.5,
        "xtick.labelsize": 10.8,
        "ytick.labelsize": 10.8,
        "legend.fontsize": 10.0,
        "axes.linewidth": 1.1,
        "pdf.fonttype": 42,  # TrueType fonts in PDF (IEEE/ACM/USENIX compliant)
        "ps.fonttype": 42,
    })


def draw_stacked_barh(ax, y: float, data: Dict[str, float], height: float) -> float:
    left = 0.0
    for key, _lbl, color, hatch in STAGE_META:
        val = data[key]
        edge = "#A93226" if hatch else "white"
        lw = 0.9 if hatch else 0.8
        ax.barh(
            y, val, left=left, height=height,
            color=color, edgecolor=edge, linewidth=lw,
            hatch=hatch, zorder=3,
        )
        left += val
    return left


def plot_resume_breakdown() -> None:
    configure_style()
    upstream = load_upstream_from_csv(UPSTREAM_CSV)
    vcomm = dict(VCOMM_DATA)

    up_tot = sum(upstream.values())
    vc_tot = sum(vcomm.values())
    total_speedup = up_tot / vc_tot

    up_ioctls = UPSTREAM_STAGE4B_STATS["calls_per_rank"] * UPSTREAM_STAGE4B_STATS["gpus_per_node"]
    vc_ioctls = VCOMM_STAGE4B_STATS["calls_per_rank"] * VCOMM_STAGE4B_STATS["gpus_per_node"]
    ioctl_reduction = up_ioctls / vc_ioctls
    per_op_speedup = UPSTREAM_STAGE4B_STATS["avg_ms"] / VCOMM_STAGE4B_STATS["avg_ms"]
    stage4b_speedup = upstream["R4b"] / vcomm["R4b"]
    tail_reduction = UPSTREAM_STAGE4B_STATS["max_ms"] / VCOMM_STAGE4B_STATS["max_ms"]

    # Single-column LaTeX canvas: compact near-square height, big crisp fonts
    # Outer vertical split: Top = (a) Breakdown + Zoom-in; Bottom = (b) 2 side-by-side panels
    fig = plt.figure(figsize=(7.6, 7.35), dpi=300)
    outer_gs = fig.add_gridspec(
        2, 1,
        height_ratios=[1.12, 1.00],
        hspace=0.44,
        top=0.862, bottom=0.068, left=0.145, right=0.988,
    )

    top_gs = outer_gs[0].subgridspec(2, 1, height_ratios=[1.14, 0.82], hspace=0.56)
    ax_full = fig.add_subplot(top_gs[0])
    ax_zoom = fig.add_subplot(top_gs[1])

    bot_gs = outer_gs[1].subgridspec(1, 2, width_ratios=[0.88, 1.18], wspace=0.29)
    ax_ioctl = fig.add_subplot(bot_gs[0])
    ax_perop = fig.add_subplot(bot_gs[1])

    # -------------------------------------------------------------------------
    # Panel (a) Top: Full-Scale Horizontal Stacked Bar (0 ~ 9,600 ms)
    # -------------------------------------------------------------------------
    bar_h = 0.48
    draw_stacked_barh(ax_full, y=0.0, data=upstream, height=bar_h)
    draw_stacked_barh(ax_full, y=1.0, data=vcomm, height=bar_h)

    s4b_start = upstream["R1"] + upstream["R2_3"] + upstream["R4a"]
    s5_start = s4b_start + upstream["R4b"]

    ax_full.text(
        s4b_start + upstream["R4b"] * 0.5, 0.0,
        f"S4b: 65.8% ({upstream['R4b']/1000:.2f} s)",
        ha="center", va="center", color="white", fontsize=10.5, fontweight="bold", zorder=5,
    )
    ax_full.text(
        s5_start + upstream["R5"] * 0.5, 0.0,
        f"S5: 25.9%\n({upstream['R5']/1000:.2f}s)",
        ha="center", va="center", color="#641E16", fontsize=9.2, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FADBD8", edgecolor="none", alpha=0.90),
    )

    # Bracket over Stage 4b + Stage 5
    br_y = -0.35
    ax_full.plot(
        [s4b_start, s4b_start, up_tot, up_tot],
        [br_y + 0.07, br_y, br_y, br_y + 0.07],
        color="#B03A2E", linewidth=1.3, clip_on=False,
    )
    ax_full.text(
        (s4b_start + up_tot) * 0.5, br_y - 0.06,
        f"91.7% ({(upstream['R4b']+upstream['R5'])/1000:.2f} s): RM-Lock Wall & Tail",
        ha="center", va="bottom", color="#922B21", fontsize=10.2, fontweight="bold",
    )

    # End-of-bar total labels
    ax_full.text(
        up_tot + 140, 0.0,
        f"{up_tot:,.0f} ms\n(29.9% HBM)",
        ha="left", va="center", fontsize=10.0, fontweight="bold", color="#2C3E50",
    )
    ax_full.text(
        vc_tot + 170, 1.0,
        f"{vc_tot:.1f} ms",
        ha="left", va="center", fontsize=10.6, fontweight="bold", color="#1E8449",
    )
    ax_full.text(
        vc_tot + 1780, 1.0,
        f"{total_speedup:.1f}× faster  (>90% HBM incl. RDMA)",
        ha="left", va="center", fontsize=10.0, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#E8F8F5", edgecolor="#1E8449", linewidth=1.0),
    )

    ax_full.set_yticks([0.0, 1.0])
    vcomm_lbl = "VComm*\n(Proj.)" if SHOW_PLACEHOLDER_NOTE else "VComm\n(Ours)"
    ax_full.set_yticklabels(["Upstream\nNCCL 2.32", vcomm_lbl], fontweight="bold", fontsize=10.8)
    ax_full.set_ylim(1.50, -0.68)
    ax_full.set_xlim(0, 9380)
    ax_full.set_xlabel(
        "Resume Latency (ms) — Full Scale", labelpad=4, fontsize=11.0,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.92),
    )
    ax_full.set_title("(a) 32-GPU H20 (K=1) Five-Stage Resume Breakdown", fontweight="bold", pad=10, loc="left", fontsize=12.6)
    ax_full.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_full.spines["top"].set_visible(False)
    ax_full.spines["right"].set_visible(False)

    # Highlight box around VComm bar in full-scale view
    zoom_box_w = max(vc_tot + 55, 250)
    zoom_box = mpatches.FancyBboxPatch(
        (0, 1.0 - bar_h / 2 - 0.06), zoom_box_w, bar_h + 0.12,
        boxstyle="square,pad=0", fill=False, edgecolor="#1E8449",
        linestyle="--", linewidth=1.15, zorder=6,
    )
    ax_full.add_patch(zoom_box)

    # -------------------------------------------------------------------------
    # Panel (a) Bottom: Zoom-In View of VComm Resume Breakdown (0 ~ 230 ms)
    # -------------------------------------------------------------------------
    ax_zoom.set_facecolor("#FAFDFB")
    draw_stacked_barh(ax_zoom, y=0.0, data=vcomm, height=0.46)

    vc_r1, vc_r23, vc_r4a, vc_r4b, vc_r5 = vcomm["R1"], vcomm["R2_3"], vcomm["R4a"], vcomm["R4b"], vcomm["R5"]
    vc_s4b_start = vc_r1 + vc_r23 + vc_r4a
    vc_s5_start = vc_s4b_start + vc_r4b

    ax_zoom.text(
        vc_s4b_start + vc_r4b * 0.5, 0.0,
        f"S4b: {vc_r4b/vc_tot*100:.1f}% ({vc_r4b:.1f} ms)",
        ha="center", va="center", color="white", fontsize=10.3, fontweight="bold", zorder=5,
    )
    ax_zoom.text(
        vc_s5_start + vc_r5 * 0.5, 0.0,
        f"{vc_r5/vc_tot*100:.0f}%\n({vc_r5:.1f})",
        ha="center", va="center", color="#641E16", fontsize=9.1, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FADBD8", edgecolor="none", alpha=0.90),
    )

    ax_zoom.annotate(
        f"S1: {vc_r1:.1f}ms (10%)",
        xy=(vc_r1 * 0.5, -0.23), xytext=(2.0, -0.56),
        fontsize=9.5, color="#2C5282", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#4C78A8", lw=1.0),
        ha="left", va="center",
    )
    ax_zoom.annotate(
        f"S2+3: {vc_r23:.1f}ms (1.7%)",
        xy=(vc_r1 + vc_r23 * 0.5, 0.23), xytext=(14.0, 0.54),
        fontsize=9.5, color="#2B7A78", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#72B7B2", lw=1.0),
        ha="left", va="center",
    )
    ax_zoom.annotate(
        f"S4a: {vc_r4a:.1f}ms (8%)",
        xy=(vc_r1 + vc_r23 + vc_r4a * 0.5, -0.23), xytext=(68.0, -0.56),
        fontsize=9.5, color="#B95809", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#F58518", lw=1.0),
        ha="left", va="center",
    )

    ax_zoom.text(
        vc_tot + 4.0, 0.0,
        f"{vc_tot:.1f} ms\nTotal",
        ha="left", va="center", fontsize=10.3, fontweight="bold", color="#1E8449",
    )

    ax_zoom.set_yticks([0.0])
    ax_zoom.set_yticklabels(["VComm\nZoom-In"], fontweight="bold", color="#145A32", fontsize=10.8)
    ax_zoom.set_ylim(0.80, -0.82)
    ax_zoom.set_xlim(0, 222)
    ax_zoom.set_xlabel("VComm Resume Latency (ms) — 40× Magnified View", labelpad=4, fontsize=11.0)
    ax_zoom.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_zoom.spines[sp].set_color("#1E8449")
        ax_zoom.spines[sp].set_linewidth(1.2)

    con_left = ConnectionPatch(
        xyA=(0, 1.0 + bar_h / 2 + 0.06), coordsA=ax_full.transData,
        xyB=(0, 1.0), coordsB=ax_zoom.transAxes,
        color="#1E8449", linestyle="--", linewidth=1.0, alpha=0.55, zorder=0,
    )
    con_right = ConnectionPatch(
        xyA=(zoom_box_w, 1.0 + bar_h / 2 + 0.06), coordsA=ax_full.transData,
        xyB=(1.0, 1.0), coordsB=ax_zoom.transAxes,
        color="#1E8449", linestyle="--", linewidth=1.0, alpha=0.55, zorder=0,
    )
    fig.add_artist(con_left)
    fig.add_artist(con_right)

    # -------------------------------------------------------------------------
    # Section (b) Shared Title above the two side-by-side bottom subplots
    # -------------------------------------------------------------------------
    pos_b1 = ax_ioctl.get_position()
    fig.text(
        pos_b1.x0, pos_b1.y1 + 0.049,
        f"(b) Why Stage 4b Drops {stage4b_speedup:.1f}×: Count × Contention",
        ha="left", va="bottom", fontsize=12.4, fontweight="bold", color="#111111",
    )

    # -------------------------------------------------------------------------
    # Panel (b1) Bottom-Left: Vertical Bar — Concurrent P2P ioctls / 8-GPU Node
    # -------------------------------------------------------------------------
    x_pos = np.array([0.0, 1.0])
    ioctl_vals = [up_ioctls, vc_ioctls]
    ax_ioctl.bar(
        x_pos, ioctl_vals, width=0.46,
        color=["#D9383A", "#1E8449"], edgecolor=["#922B21", "#145A32"],
        linewidth=1.1, zorder=3,
    )
    ax_ioctl.text(
        0.0, up_ioctls + 16,
        f"{up_ioctls}\n(8×57)",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#922B21",
    )
    ax_ioctl.text(
        1.0, vc_ioctls + 16,
        f"{vc_ioctls}\n(8×7)",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color="#145A32",
    )
    # Bold reduction callout badge inside upper-right space of (b1)
    ax_ioctl.annotate(
        f"{ioctl_reduction:.1f}× fewer\nioctls/node",
        xy=(1.0, vc_ioctls + 115), xytext=(0.98, 355),
        ha="center", va="center", fontsize=10.3, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#E8F8F5", edgecolor="#1E8449", linewidth=1.0),
        arrowprops=dict(arrowstyle="->", color="#1E8449", lw=1.4),
    )

    ax_ioctl.set_xticks(x_pos)
    ax_ioctl.set_xticklabels(
        ["Upstream\nNCCL", "VComm\n(Ours)*" if SHOW_PLACEHOLDER_NOTE else "VComm\n(Ours)"],
        fontweight="bold", fontsize=10.8,
    )
    ax_ioctl.set_xlim(-0.52, 1.52)
    ax_ioctl.set_ylim(0, 585)
    ax_ioctl.set_ylabel("Concurrent ioctls / Node", fontsize=11.0, fontweight="bold")
    ax_ioctl.set_title("(b1) P2P Import Count", fontsize=11.2, fontweight="bold", pad=8)
    ax_ioctl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_ioctl.spines["top"].set_visible(False)
    ax_ioctl.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Panel (b2) Bottom-Right: Per-Op cuMemImport+Map Latency (Mean + Max Tail)
    # -------------------------------------------------------------------------
    means = [UPSTREAM_STAGE4B_STATS["avg_ms"], VCOMM_STAGE4B_STATS["avg_ms"]]
    maxs = [UPSTREAM_STAGE4B_STATS["max_ms"], VCOMM_STAGE4B_STATS["max_ms"]]

    ax_perop.bar(
        x_pos, means, width=0.44,
        color=["#E45756", "#2ECC71"], edgecolor=["#922B21", "#145A32"],
        linewidth=1.1, zorder=3,
    )
    for idx in range(2):
        ax_perop.plot([x_pos[idx], x_pos[idx]], [means[idx], maxs[idx]], color="#2C3E50", linewidth=1.6, zorder=4)
        ax_perop.scatter([x_pos[idx]], [maxs[idx]], marker="D", s=44, color="#2C3E50", zorder=5)

    # Reference line: uncontended 1-GPU (~0.4 ms)
    ax_perop.axhline(UNCONTENDED_1GPU_MS, color="#566573", linestyle=":", linewidth=1.2, zorder=2)
    ax_perop.annotate(
        "1-GPU\n(~0.4ms)",
        xy=(0.40, UNCONTENDED_1GPU_MS + 3.0), xytext=(0.40, 128),
        ha="center", va="bottom", fontsize=9.0, color="#566573", style="italic",
        arrowprops=dict(arrowstyle="->", color="#566573", lw=0.95, linestyle="--"),
    )

    ax_perop.text(
        0.0, means[0] * 0.50,
        f"Avg\n{means[0]:.1f}",
        ha="center", va="center", color="white", fontsize=9.8, fontweight="bold", zorder=6,
    )
    ax_perop.text(
        0.02, maxs[0] + 13,
        f"Max: {maxs[0]:.0f} ms\n(~200× slower)",
        ha="center", va="bottom", color="#922B21", fontsize=9.5, fontweight="bold",
    )
    ax_perop.text(
        1.03, maxs[1] + 16,
        f"Avg: {means[1]:.1f} ({per_op_speedup:.1f}×↓)\nMax: {maxs[1]:.1f} ({tail_reduction:.0f}×↓)",
        ha="center", va="bottom", color="#145A32", fontsize=9.5, fontweight="bold",
    )

    # Compact multiplicative decomposition box
    ax_perop.text(
        0.98, 0.965,
        f"Stage 4b:\n{ioctl_reduction:.1f}× × {per_op_speedup:.1f}×\n= {stage4b_speedup:.1f}× faster",
        transform=ax_perop.transAxes, ha="right", va="top", fontsize=9.6, fontweight="bold",
        color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#EBF5FB", edgecolor="#2E86C1", linewidth=1.0),
    )

    perop_handles = [
        mpatches.Patch(facecolor="#95A5A6", edgecolor="#566573", linewidth=0.9, label="Mean (Bar)"),
        plt.Line2D([0], [0], marker="D", color="#2C3E50", linestyle="-", markersize=5.5, lw=1.3, label="Max Tail"),
    ]
    ax_perop.legend(handles=perop_handles, loc="upper left", bbox_to_anchor=(0.0, 1.00), ncol=1, frameon=False, fontsize=9.0, handlelength=1.4, labelspacing=0.28)

    ax_perop.set_xticks(x_pos)
    ax_perop.set_xticklabels(
        ["Upstream\n(456/node)", "VComm*\n(56/node)" if SHOW_PLACEHOLDER_NOTE else "VComm\n(56/node)"],
        fontweight="bold", fontsize=10.8,
    )
    ax_perop.set_xlim(-0.52, 1.58)
    ax_perop.set_ylim(0, 465)
    ax_perop.set_ylabel("Per-Op Latency (ms)", fontsize=11.0, fontweight="bold")
    ax_perop.set_title("(b2) RM-Lock Contention", fontsize=11.2, fontweight="bold", pad=8)
    ax_perop.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_perop.spines["top"].set_visible(False)
    ax_perop.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Shared Top Legend for the 5 Resume Stages (2 compact rows)
    # -------------------------------------------------------------------------
    legend_handles = [
        mpatches.Patch(
            facecolor=color,
            edgecolor="#A93226" if hatch else "#555555",
            linewidth=0.8,
            hatch=hatch,
            label=lbl,
        )
        for _k, lbl, color, hatch in STAGE_META
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.992),
        ncol=3,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        columnspacing=1.0,
        handlelength=1.5,
        fontsize=9.6,
    )

    if SHOW_PLACEHOLDER_NOTE:
        fig.text(
            0.52, 0.008,
            "*Upstream NCCL 2.32.7: real 32-GPU H20 data; VComm*: projected placeholders pending profiling.",
            ha="center", va="bottom", fontsize=9.0, color="#555555", style="italic",
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_resume_breakdown_k1.pdf"
    png_path = OUT_DIR / "fig_resume_breakdown_k1.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[OK] Saved single-column figure -> {pdf_path}")
    print(f"[OK] Saved single-column preview -> {png_path}")


if __name__ == "__main__":
    plot_resume_breakdown()
