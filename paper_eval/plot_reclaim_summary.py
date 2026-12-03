#!/usr/bin/env python3
"""
Single-panel switch-latency figure for the 32-GPU (4x8 H20) reclaim run,
drawn in the same style as panel (b) of `plot_nccl_k_scaling.py`:
  - Grouped bars: Suspend vs. Resume latency (ms) per K, with values on top
  - Twin axis: offloaded HBM per GPU (MB), values printed under the x-axis

Usage:
  python3 paper_eval/plot_reclaim_summary.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent

# Identical palette to plot_nccl_k_scaling.py / plot_32gpu_ablation.py
C_VCOMM_DARK = "#145A32"
C_VCOMM_RES = "#7DCEA0"
C_AMORT = "#1F618D"

# Latest SUMMARY lines: k, reclaimed_mb, suspend_ms, resume_ms, total_ms
# K=2 updated (older run had Suspend=60.49 / Resume=307.48 / Total=404.35).
ROWS = [
    (1, 174.1, 26.46, 104.32, 134.77),
    (2, 486.0, 20.70, 171.54, 190.50),
    (4, 1166.0, 32.71, 247.22, 309.26),
    (8, 2440.0, 86.18, 381.57, 460.31),
    (16, 4878.0, 103.54, 611.22, 738.98),
]


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 16.0,
        "axes.titlesize": 16.0,
        "axes.labelsize": 16.0,
        "xtick.labelsize": 15.0,
        "ytick.labelsize": 15.0,
        "legend.fontsize": 15.0,
        "axes.linewidth": 1.05,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    ks = [r[0] for r in ROWS]
    x = np.arange(len(ks))
    width = 0.32
    offload_mb = np.array([r[1] for r in ROWS])
    susp_ms = np.array([r[2] for r in ROWS])
    res_ms = np.array([r[3] for r in ROWS])
    tot_ms = np.array([r[4] for r in ROWS])

    fig, ax = plt.subplots(figsize=(9.2, 3.60), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.855, bottom=0.13, top=0.86)

    # Grouped bars: Suspend (dark green) vs. Resume (light green, hatched)
    b1 = ax.bar(x - width / 2, susp_ms, width=width, color=C_VCOMM_DARK,
                edgecolor=C_VCOMM_DARK, lw=1.0, zorder=3)
    b2 = ax.bar(x + width / 2, res_ms, width=width, color=C_VCOMM_RES,
                edgecolor=C_VCOMM_DARK, hatch="//", lw=1.0, zorder=3)

    ymax = max(float(np.max(res_ms)) * 1.28, 10.0)
    ax.set_ylim(0, ymax)
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2, b.get_height() + ymax * 0.02,
                f"{b.get_height():.0f}",
                ha="center", va="bottom", fontsize=13.5, fontweight="bold",
                color=C_VCOMM_DARK, zorder=6,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlim(-0.48, len(x) - 1 + 0.48)
    ax.set_ylabel("Switch Latency (ms)")
    ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)

    # Twin axis: offloaded HBM per GPU (GB)
    offload_gb = offload_mb / 1024.0
    ax2 = ax.twinx()
    ax2.plot(x, offload_gb, color=C_AMORT, marker="o", lw=1.9, markersize=5.2, zorder=5)
    ax2.set_ylim(0, max(float(np.max(offload_gb)) * 1.35, 0.2))
    ax2.set_ylabel("Offloaded HBM / GPU (GB)", color=C_AMORT, fontsize=16.0)
    ax2.tick_params(axis="y", colors=C_AMORT, labelsize=15.0)
    ax2.spines["top"].set_visible(False)

    handles = [
        mpatches.Patch(facecolor=C_VCOMM_DARK, edgecolor=C_VCOMM_DARK, label="VComm Suspend"),
        mpatches.Patch(facecolor=C_VCOMM_RES, edgecolor=C_VCOMM_DARK, hatch="//", label="VComm Resume"),
        plt.Line2D([0], [0], color=C_AMORT, marker="o", lw=1.9, label="Offloaded HBM / GPU (GB)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.995),
        ncol=3,
        frameon=False,
        columnspacing=1.15,
        handletextpad=0.45,
    )

    pdf_out = REPO_ROOT / "reclaim_analysis.pdf"
    png_out = REPO_ROOT / "reclaim_analysis.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved figures:\n  - {pdf_out}\n  - {png_out}")


if __name__ == "__main__":
    main()
