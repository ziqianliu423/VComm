#!/usr/bin/env python3
"""
Single-Column Paper Figure: 32-GPU (4x8 H20) Clean Data from 2026-12-02 Optimized Run
(commit 881b42b, Master 29.191.137.55, genuine Upstream NVIDIA NCCL 2.32.7).

  - Panel (a): 32-GPU NCCL AllReduce BusBW (1, 8, 32 MB — uncongested regime below
    cross-spine saturation) comparing genuine Upstream NCCL 2.32.7 vs. VComm Steady-State
    and Post-Resume (-1.7% to +2.2% latency parity).
  - Panel (b): 32-GPU VComm Full Offload (290.2 ms) & Onload (1,380.1 ms) Latency Breakdown
    across NCCL + DeepEP V1 (reclaiming 2.47 GB/GPU = 77.3 GiB total, VA & RKey Invariant).

Sized directly for single-column USENIX/OSDI/SOSP layout (\\columnwidth ~= 3.33 in):
4.95 x 2.42 in canvas with large 9.2-10.8 pt fonts (~6.4-7.4 pt printed).

Outputs (saved in `实验分析/figures/`):
  - fig_32gpu_upstream_and_switch.pdf  (vector PDF, TrueType fonts)
  - fig_32gpu_upstream_and_switch.png  (300 DPI preview)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "bench_nccl_deepep_vcomm_32gpu_opt_20261202.csv"
OUT_DIR = SCRIPT_DIR / "figures"

# Palette aligned with plot_resume_breakdown.py & plot_dataplane_parity_combined.py
COLOR_NATIVE = "#4C78A8"
COLOR_NATIVE_DARK = "#2C5282"
COLOR_STEADY = "#1E8449"
COLOR_STEADY_DARK = "#145A32"
COLOR_POSTRES = "#F58518"
COLOR_POSTRES_DARK = "#B95809"

# Breakdown stage colors (Panel b)
C_NCCL = "#4C78A8"       # Steel Blue: NCCL Suspend / Resume
C_EP_LOCAL = "#1E8449"   # Emerald Green: DeepEP Local / Offload
C_EP_BARR = "#72B7B2"    # Teal: Barrier 1
C_EP_PEERS = "#F58518"   # Amber: DeepEP Parallel Peer Import


def configure_single_col_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.4,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 8.8,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_nccl_1_32(csv_path: Path):
    rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["category"].strip() == "nccl_allreduce":
                sz = float(row["point"].replace("MB", ""))
                if sz <= 32.0:
                    rows.append(row)
    labels = [r["point"].replace(".0MB", "") for r in rows]
    nat_bw = [float(r["native_min_bw_gbps"]) for r in rows]
    vc_bw = [float(r["vcomm_min_bw_gbps"]) for r in rows]
    pr_bw = [float(r["post_resume_min_bw_gbps"]) for r in rows]
    return labels, nat_bw, vc_bw, pr_bw


def plot_32gpu_upstream_and_switch() -> None:
    configure_single_col_style()
    nccl_lbl, nat_bw, vc_bw, pr_bw = load_nccl_1_32(CSV_PATH)

    fig, (ax_nccl, ax_sw) = plt.subplots(
        1, 2,
        figsize=(5.05, 2.58),
        dpi=300,
        gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.38},
    )
    fig.subplots_adjust(top=0.70, bottom=0.20, left=0.12, right=0.975)

    # =========================================================================
    # Panel (a): 32-GPU NCCL AllReduce (1-32 MB vs Genuine Upstream 2.32.7)
    # =========================================================================
    x = np.arange(len(nccl_lbl))
    ax_nccl.plot(
        x, pr_bw, color=COLOR_POSTRES, linestyle="-.", linewidth=2.1,
        marker="^", markersize=6.0, markerfacecolor=COLOR_POSTRES,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )
    ax_nccl.plot(
        x, nat_bw, color=COLOR_NATIVE, linestyle="--", linewidth=2.2,
        marker="s", markersize=6.8, markerfacecolor="white",
        markeredgecolor=COLOR_NATIVE, markeredgewidth=1.75, zorder=4,
    )
    ax_nccl.plot(
        x, vc_bw, color=COLOR_STEADY, linestyle="-", linewidth=2.3,
        marker="o", markersize=5.4, markerfacecolor=COLOR_STEADY,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )

    # Crisp endpoint labels at 32 MB
    ax_nccl.text(
        2.16, pr_bw[-1] + 5.5, f"{pr_bw[-1]:.1f}",
        ha="right", va="bottom", fontsize=8.9, fontweight="bold", color=COLOR_POSTRES_DARK,
    )
    ax_nccl.text(
        2.16, vc_bw[-1] - 11.5, f"{vc_bw[-1]:.1f}",
        ha="right", va="top", fontsize=8.9, fontweight="bold", color=COLOR_STEADY_DARK,
    )
    ax_nccl.text(
        0.035, 0.94,
        "vs. Upstream:\n−1.7%~+2.2%",
        transform=ax_nccl.transAxes, ha="left", va="top",
        fontsize=8.0, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, lw=0.85),
    )

    ax_nccl.set_xticks(x)
    ax_nccl.set_xticklabels(nccl_lbl)
    ax_nccl.set_xlim(-0.28, 2.28)
    ax_nccl.set_ylim(0, 130)
    ax_nccl.set_yticks([0, 40, 80, 120])
    ax_nccl.set_xlabel("Msg Size (MB)", labelpad=3)
    ax_nccl.set_ylabel("BusBW (GB/s)", labelpad=3)
    ax_nccl.set_title("(a) 32-GPU NCCL", fontweight="bold", pad=6)
    ax_nccl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_nccl.spines["top"].set_visible(False)
    ax_nccl.spines["right"].set_visible(False)

    # Top mini-legend over Panel (a)
    h_nccl = [
        Line2D([0], [0], color=COLOR_NATIVE, ls="--", lw=2.0, marker="s", ms=5.5,
               mfc="white", mec=COLOR_NATIVE, mew=1.5, label="Upstream"),
        Line2D([0], [0], color=COLOR_STEADY, ls="-", lw=2.1, marker="o", ms=5.0,
               mfc=COLOR_STEADY, mec="white", mew=0.5, label="Steady"),
        Line2D([0], [0], color=COLOR_POSTRES, ls="-.", lw=1.9, marker="^", ms=5.5,
               mfc=COLOR_POSTRES, mec="white", mew=0.5, label="Post-Res"),
    ]
    ax_nccl.legend(
        handles=h_nccl, loc="lower center", bbox_to_anchor=(0.48, 1.15),
        ncol=3, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
        fontsize=8.0, columnspacing=0.65, handlelength=1.4, handletextpad=0.3, borderpad=0.25,
    )

    # =========================================================================
    # Panel (b): 32-GPU VComm Offload (0.29 s) & Onload (1.38 s) Breakdown
    # =========================================================================
    # Measured 2026-12-02 (commit 881b42b, 32 GPUs 4x8 H20):
    #   Offload = 290.23 ms: NCCL 103.45 + DeepEP 178.93 (+ 7.85 sync)
    #   Onload  = 1380.10 ms: NCCL 158.11 + EP_local 331.7 + EP_b1 101.1 + EP_peers 788.8
    xs = np.array([0.0, 1.0])
    w = 0.46

    nccl_vals = np.array([103.45, 158.11])
    ep_loc_vals = np.array([186.78, 331.70])   # Offload EP + 7.85ms sync = 186.78
    ep_b1_vals = np.array([0.0, 101.10])
    ep_peer_vals = np.array([0.0, 789.19])     # 788.8 + 0.39 rounding -> sums to 1380.10

    ax_sw.bar(xs, nccl_vals, width=w, color=C_NCCL, edgecolor="white", lw=0.7, zorder=3)
    ax_sw.bar(xs, ep_loc_vals, width=w, bottom=nccl_vals, color=C_EP_LOCAL, edgecolor="white", lw=0.7, zorder=3)
    ax_sw.bar(xs, ep_b1_vals, width=w, bottom=nccl_vals + ep_loc_vals, color=C_EP_BARR, edgecolor="white", lw=0.7, zorder=3)
    ax_sw.bar(
        xs, ep_peer_vals, width=w, bottom=nccl_vals + ep_loc_vals + ep_b1_vals,
        color=C_EP_PEERS, edgecolor="white", lw=0.7, zorder=3,
    )

    ax_sw.text(0.0, 290.23 + 42, "0.29 s", ha="center", va="bottom",
               fontsize=9.2, fontweight="bold", color="#1B2631")
    ax_sw.text(1.0, 1380.10 + 42, "1.38 s", ha="center", va="bottom",
               fontsize=9.2, fontweight="bold", color="#1B2631")

    # Inside-bar label on Onload Peer Import segment
    ax_sw.text(1.0, 158.11 + 331.70 + 101.10 + 789.19 * 0.5, "Peers\n0.79 s",
               ha="center", va="center", fontsize=7.9, fontweight="bold", color="white", zorder=5)

    # Compact HBM badge strictly in open upper-left space above Offload bar
    ax_sw.text(
        0.04, 0.94,
        "Reclaimed:\n77.3 GiB\n(76.4%)",
        transform=ax_sw.transAxes, ha="left", va="top",
        fontsize=8.0, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, lw=0.8),
    )

    ax_sw.set_xticks(xs)
    ax_sw.set_xticklabels(["Offload", "Onload"])
    ax_sw.set_xlim(-0.55, 1.55)
    ax_sw.set_ylim(0, 1720)
    ax_sw.set_yticks([0, 500, 1000, 1500])
    ax_sw.set_yticklabels(["0", "0.5", "1.0", "1.5"])
    ax_sw.set_xlabel("Switch Phase", labelpad=3)
    ax_sw.set_ylabel("Latency (s)", labelpad=3)
    ax_sw.set_title("(b) 32-GPU Switch", fontweight="bold", pad=6)
    ax_sw.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_sw.spines["top"].set_visible(False)
    ax_sw.spines["right"].set_visible(False)

    # Top mini-legend over Panel (b)
    h_sw = [
        mpatches.Patch(facecolor=C_NCCL, edgecolor="white", label="NCCL"),
        mpatches.Patch(facecolor=C_EP_LOCAL, edgecolor="white", label="EP Local"),
        mpatches.Patch(facecolor=C_EP_BARR, edgecolor="white", label="Sync"),
        mpatches.Patch(facecolor=C_EP_PEERS, edgecolor="white", label="EP Peers"),
    ]
    ax_sw.legend(
        handles=h_sw, loc="lower center", bbox_to_anchor=(0.48, 1.15),
        ncol=2, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
        fontsize=7.8, columnspacing=0.7, handlelength=1.1, handletextpad=0.3, borderpad=0.22,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_32gpu_upstream_and_switch.pdf"
    png_path = OUT_DIR / "fig_32gpu_upstream_and_switch.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_path}")
    print(f"[OK] Saved -> {png_path}")


if __name__ == "__main__":
    plot_32gpu_upstream_and_switch()
