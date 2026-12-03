#!/usr/bin/env python3
"""Normalized e2e throughput vs. No-Offload for four MoE models (4x8 H20, 32 GPUs).

Matches VComm/paper_eval plotting style, single-column paper layout:
  - White LaTeX-ready canvas, 5.4 x 3.0 in, dpi=300, TrueType PDF fonts.
  - DejaVu Sans, bold titles/labels/annotations, dotted y grid, no top/right spines.
  - Unified soft palette: baseline blue / NCCL teal / teardown coral / VComm violet.
  - Shared top legend (4 patches + baseline line); no in-axis badge or title.

Usage:
  python paper_eval/plot_e2e_normalized_4models.py [input.jsonl] [out_dir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    REPO_ROOT / "results" / "h20_32gpu" / "h20_moe_scale_summary_4x8_32k128.jsonl"
)
OUT_DIR = Path(sys.argv[2]) if len(sys.argv) > 2 else (REPO_ROOT / "paper_eval" / "figures")

# Soft blue / teal / coral / violet palette (calmer than red-green clash)
C_BASE = "#4C78A8"
C_BASE_DARK = "#2C5282"
C_NCCL = "#439894"
C_NCCL_DARK = "#27635C"
C_TEARDOWN = "#E07B54"
C_TEARDOWN_DARK = "#A85030"
C_VCOMM = "#8A6BB6"
C_VCOMM_DARK = "#5E4585"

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
    "legend.fontsize": 8.6,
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

records = [json.loads(line) for line in SRC.open(encoding="utf-8")]
models: list[str] = []
for rec in records:
    if rec["model"] not in models:
        models.append(rec["model"])
models = models[:4]
schemes = ["No-Offload", "Upstream_NCCL_232", "Full_Teardown", "VCommPool_Full"]
rates = {(rec["model"], rec["scheme"]): rec["e2e_tok_per_s"] for rec in records}
ratio = np.array(
    [[rates[(model, scheme)] / rates[(model, "No-Offload")] for scheme in schemes]
     for model in models]
)

print("model | " + " | ".join(schemes))
for model, row in zip(models, ratio):
    print(model + " | " + " | ".join(f"{v:.2f}x" for v in row))

fig, ax = plt.subplots(figsize=(5.4, 2.9), dpi=300, facecolor="white")
# IDENTICAL canvas/margins to the 122B three-settings figure -> same scale in LaTeX.
fig.subplots_adjust(left=0.16, right=0.98, bottom=0.20, top=0.86)

x = np.arange(len(models))
bar_w = 0.175
colors = [C_BASE, C_NCCL, C_TEARDOWN, C_VCOMM]
darks = [C_BASE_DARK, C_NCCL_DARK, C_TEARDOWN_DARK, C_VCOMM_DARK]
for i in range(len(schemes)):
    bars = ax.bar(
        x + (i - 1.5) * bar_w, ratio[:, i], width=bar_w,
        color=colors[i], edgecolor=darks[i], linewidth=0.9, zorder=3,
    )
    if i == len(schemes) - 1:
        for j, bar in enumerate(bars):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.045,
                f"{ratio[j, i]:.2f}x", ha="center", va="bottom",
                fontsize=9.6, fontweight="bold", color=darks[i], zorder=4,
            )

ax.axhline(1.0, color="#7F8C8D", linestyle="--", linewidth=1.1, zorder=2)
ax.set_ylim(0, 2.15)  # headroom for the top legend; 2.0 tick omitted on purpose
ax.set_yticks([0, 0.5, 1.0, 1.5])
ax.set_xlim(-0.58, len(models) - 1 + 0.58)
ax.set_xticks(x)
ax.set_xticklabels([
    "Qwen3\n30B-A3B", "GLM-4.5\n106B-A12B",
    "Qwen3.5\n122B", "Qwen3\n235B",
])
ax.set_ylabel("Speedup (×)")
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

legend_handles = [
    Patch(facecolor=C_BASE, edgecolor=C_BASE_DARK, lw=0.9, label="No-Offload"),
    Patch(facecolor=C_NCCL, edgecolor=C_NCCL_DARK, lw=0.9, label="Upstream NCCL"),
    Patch(facecolor=C_TEARDOWN, edgecolor=C_TEARDOWN_DARK, lw=0.9, label="Full Teardown"),
    Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.9, label="VComm-Fast"),
    Line2D([0], [0], color="#7F8C8D", linestyle="--", lw=1.1, label="1.0× baseline"),
]
# Two-row figure-level legend at the top of the canvas (5 entries, fully inside).
fig.legend(
    handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.995),
    ncol=3, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
    columnspacing=0.65, handlelength=1.1, borderpad=0.22, fontsize=10.6,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    out_p = OUT_DIR / f"fig_e2e_normalized_4models.{ext}"
    # NO tight bbox: fixed canvas guarantees both figures are exactly 1620x870
    # px, so LaTeX `width=` insertion scales fonts/bars identically.
    fig.savefig(out_p)
    print(f"Saved: {out_p}")
plt.close(fig)
