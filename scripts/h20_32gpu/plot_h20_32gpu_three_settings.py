#!/usr/bin/env python3
"""Qwen3.5-122B-A10B: E2E throughput across four settings (4x8 H20, 32 GPU).

Paper style matching paper_eval/plot_e2e_normalized_4models.py:
  - single-column 5.4 x 3.1 in, dpi=300, TrueType PDF fonts
  - DejaVu Sans, dotted y grid, no top/right spines
  - soft palette: baseline blue / NCCL teal / teardown coral / VComm violet
  - shared top legend in a light frame; NO suptitle, NO panel title

Settings (S1-S4; full topology/ctx go in the figure caption, not on the x-axis):
  S1 32K/TP2PP1EP32  -> results/h20_32gpu/h20_e2e_compare_qwen3_5_122b_a10b_4x8.jsonl
  S2 64K/TP2PP1EP32  -> cluster ctx65536 JSONL (pasted by user)
  S3 32K/TP1PP2EP32  -> cluster tp1pp2 JSONL (pasted by user)
  S4 64K/TP1PP2EP32  -> cluster ctx65536+tp1pp2 summary (pasted by user)

Usage:
  python scripts/h20_32gpu/plot_h20_32gpu_three_settings.py \
    --out-dir results/h20_32gpu/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

C_BASE = "#4C78A8"
C_BASE_DARK = "#2C5282"
C_NCCL = "#439894"
C_NCCL_DARK = "#27635C"
C_TEARDOWN = "#E07B54"
C_TEARDOWN_DARK = "#A85030"
C_VCOMM = "#8A6BB6"
C_VCOMM_DARK = "#5E4585"

# IDENTICAL to paper_eval/plot_e2e_normalized_4models.py so both figures render
# at the same glyph/bar scale when inserted at the same LaTeX width.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 12.4,
    "axes.titlesize": 10.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 10.4,
    "legend.fontsize": 10.6,
    "axes.linewidth": 1.05,
    "xtick.major.width": 0.95,
    "ytick.major.width": 0.95,
    "xtick.major.size": 3.6,
    "ytick.major.size": 3.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SCHEMES = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]
LABELS = ["No-Offload", "Upstream NCCL", "Full Teardown", "VComm-Fast"]
COLORS = [C_BASE, C_NCCL, C_TEARDOWN, C_VCOMM]
DARKS = [C_BASE_DARK, C_NCCL_DARK, C_TEARDOWN_DARK, C_VCOMM_DARK]
XLABELS = ["S1", "S2", "S3", "S4"]

# e2e_tok_per_s per scheme, in SCHEMES order, for the four settings.
TOKS = np.array([
    [563773.4, 546515.7, 465094.0, 748564.6],  # S1 32K TP2PP1EP32
    [416221.2, 416373.6, 541019.3, 746417.2],  # S2 64K TP2PP1EP32
    [601261.8, 594289.5, 504089.4, 847628.7],  # S3 32K TP1PP2EP32
    [433678.4, 428108.5, 574078.1, 804593.3],  # S4 64K TP1PP2EP32
], dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path,
                    default=REPO_ROOT / "results" / "h20_32gpu" / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(5.4, 2.9), dpi=300, facecolor="white")
    # IDENTICAL canvas/margins to the 4-model figure -> same pixel size and scale.
    # left=0.16 fits the long ylabel; top=0.86 leaves room for the figure-level legend.
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.20, top=0.86)

    x = np.arange(len(XLABELS))
    bar_w = 0.185
    vcomm_gain = TOKS[:, 3] / TOKS[:, 0]
    for i in range(len(SCHEMES)):
        vals = TOKS[:, i]
        ax.bar(
            x + (i - 1.5) * bar_w, vals, width=bar_w,
            color=COLORS[i], edgecolor=DARKS[i], linewidth=0.9, zorder=3,
        )
        if i == len(SCHEMES) - 1:
            for j, v in enumerate(vals):
                ax.text(
                    x[j] + (i - 1.5) * bar_w, v + 14000,
                    f"{vcomm_gain[j]:.2f}x", ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color=DARKS[i], zorder=4,
                )

    # Leave headroom above the tallest bar for the one-row top legend.
    ax.set_ylim(0, 1120000)
    ax.set_yticks([0, 200000, 400000, 600000, 800000, 1000000])
    ax.set_yticklabels(["0", "200k", "400k", "600k", "800k", "1.0M"])
    ax.set_xlim(-0.58, len(XLABELS) - 1 + 0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(XLABELS)
    ax.set_ylabel("E2E throughput (tok/s)", labelpad=6)
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

    legend_handles = [
        Patch(facecolor=COLORS[i], edgecolor=DARKS[i], lw=0.9, label=LABELS[i])
        for i in range(len(SCHEMES))
    ]
    # One-row figure-level legend at the top of the canvas (fully inside, never clipped).
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
        ncol=4, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
        columnspacing=0.65, handlelength=1.1, borderpad=0.22, fontsize=10.6,
    )

    # NO tight bbox: fixed canvas guarantees both figures are exactly 1620x870
    # px, so LaTeX `width=` insertion scales fonts/bars identically.
    for ext in ("pdf", "png"):
        out_p = args.out_dir / f"fig_h20_32gpu_qwen35_122b_three_settings.{ext}"
        fig.savefig(out_p)
        print(f"Saved: {out_p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
