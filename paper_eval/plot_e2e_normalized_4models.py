#!/usr/bin/env python3
"""Normalized e2e throughput vs. No-Offload for four MoE models (4x8 H20, 32 GPUs).

Matches VComm/paper_eval plotting style:
  - White LaTeX-ready canvas, 12.9 x 3.16 in, dpi=300, TrueType PDF fonts.
  - DejaVu Sans, bold titles/labels/annotations, dotted y grid, no top/right spines.
  - Soft blue / teal / coral / violet palette.
  - Shared top legend (4 patches + baseline line) and a violet result badge.

Reads the 32K/128 complete scale summary (4 models x 4 schemes) and writes
fig_e2e_normalized_4models.{pdf,png} into paper_eval/figures/.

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
    "font.size": 11.4,
    "axes.titlesize": 12.6,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.6,
    "axes.labelweight": "bold",
    "xtick.labelsize": 10.6,
    "ytick.labelsize": 10.5,
    "legend.fontsize": 9.6,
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

fig, ax = plt.subplots(figsize=(12.9, 3.16), dpi=300, facecolor="white")
fig.subplots_adjust(left=0.085, right=0.985, bottom=0.205, top=0.775)

x = np.arange(len(models))
bar_w = 0.19
colors = [C_BASE, C_NCCL, C_TEARDOWN, C_VCOMM]
darks = [C_BASE_DARK, C_NCCL_DARK, C_TEARDOWN_DARK, C_VCOMM_DARK]
for i in range(len(schemes)):
    bars = ax.bar(
        x + (i - 1.5) * bar_w, ratio[:, i], width=bar_w,
        color=colors[i], edgecolor=darks[i], linewidth=0.9, zorder=3,
    )
    for j, bar in enumerate(bars):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 0.035,
            f"{ratio[j, i]:.2f}", ha="center", va="bottom",
            fontsize=9.1, fontweight="bold", color=darks[i], zorder=4,
        )

ax.axhline(1.0, color="#7F8C8D", linestyle="--", linewidth=1.1, zorder=2)
ax.set_ylim(0, 2.08)
ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
ax.set_xlim(-0.58, len(models) - 1 + 0.58)
ax.set_xticks(x)
ax.set_xticklabels([
    "Qwen3-30B\nA3B", "GLM-4.5\nAir",
    "Qwen3.5-122B\nA10B", "Qwen3-235B\nA22B",
])
ax.set_ylabel("E2E throughput speedup (×)")
ax.set_title(
    "4-Model E2E Throughput Normalized to No-Offload (4×8 H20, 32 GPUs)",
    pad=7, loc="left",
)
ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)

ax.text(
    0.018, 0.965,
    "VComm gain: +25% ~ +76%\nvs. No-Offload",
    transform=ax.transAxes, ha="left", va="top",
    fontsize=8.8, fontweight="bold", color=C_VCOMM_DARK,
    bbox=dict(boxstyle="round,pad=0.25", facecolor="#F3EFF9",
              edgecolor=C_VCOMM, linewidth=0.85),
    zorder=6,
)

legend_handles = [
    Patch(facecolor=C_BASE, edgecolor=C_BASE_DARK, lw=0.9, label="No-Offload (baseline)"),
    Patch(facecolor=C_NCCL, edgecolor=C_NCCL_DARK, lw=0.9, label="Upstream NCCL 2.32"),
    Patch(facecolor=C_TEARDOWN, edgecolor=C_TEARDOWN_DARK, lw=0.9, label="Full Teardown"),
    Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.9, label="VCommPool Full (ours)"),
    Line2D([0], [0], color="#7F8C8D", linestyle="--", lw=1.1, label="1.0× baseline"),
]
fig.legend(
    handles=legend_handles, loc="upper center", bbox_to_anchor=(0.512, 0.985),
    ncol=5, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB",
    columnspacing=1.15, handlelength=1.6, borderpad=0.32,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "png"):
    out_p = OUT_DIR / f"fig_e2e_normalized_4models.{ext}"
    fig.savefig(out_p, bbox_inches="tight", pad_inches=0.06)
    print(f"Saved: {out_p}")
plt.close(fig)
