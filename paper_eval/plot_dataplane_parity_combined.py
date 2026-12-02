#!/usr/bin/env python3
"""
Combined Single-Column Paper Figure: 16-GPU (2x8) & 32-GPU (4x8) H20 Data-Plane Parity.

2x2 layout sized directly for single-column USENIX/OSDI/SOSP/ACM papers (\\columnwidth ~= 3.33 in):
  - Row 1 (16 GPUs, 2x8 H20): (a) NCCL AllReduce (1-128 MB) | (b) DeepEP V1 (512-4096 tok)
  - Row 2 (32 GPUs, 4x8 H20): (c) NCCL AllReduce (1-512 MB) | (d) DeepEP V1 (512-4096 tok)
  - Shared single-row top legend, large 9.4-11.0 pt canvas fonts (~6.4-7.4 pt printed).

Reads:
  - `bench_nccl_deepep_vcomm_16gpu_all_trials.json` (symmetric best-of-5 uncongested)
  - `bench_nccl_deepep_vcomm_32gpu.csv`             (symmetric best-of-7 uncongested)

Outputs (saved in `实验分析/figures/`):
  - fig_dataplane_parity_16_32gpu.pdf  (vector PDF, TrueType fonts, ready for \\columnwidth)
  - fig_dataplane_parity_16_32gpu.png  (300 DPI preview)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
JSON_16GPU = SCRIPT_DIR / "bench_nccl_deepep_vcomm_16gpu_all_trials.json"
CSV_32GPU = SCRIPT_DIR / "bench_nccl_deepep_vcomm_32gpu.csv"
OUT_DIR = SCRIPT_DIR / "figures"

# Colorblind-safe Tableau triad aligned with plot_resume_breakdown.py
COLOR_NATIVE = "#4C78A8"
COLOR_NATIVE_DARK = "#2C5282"
COLOR_STEADY = "#1E8449"
COLOR_STEADY_DARK = "#145A32"
COLOR_POSTRES = "#F58518"
COLOR_POSTRES_DARK = "#B95809"


def nccl_busbw_gbps(size_mb: float, latency_ms: float, world_size: int) -> float:
    size_bytes = size_mb * 1024.0 * 1024.0
    factor = 2.0 * (world_size - 1) / world_size
    return (size_bytes / (latency_ms * 1e-3)) * factor / 1e9


def configure_single_col_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.4,
        "axes.titlesize": 10.6,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.6,
        "ytick.labelsize": 9.6,
        "legend.fontsize": 9.4,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.4,
        "ytick.major.size": 3.4,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_16gpu(json_path: Path, max_nccl_mb: float = 128.0):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    nccl_rows = [r for r in data["nccl_allreduce"] if float(r["size_mb"]) <= max_nccl_mb]
    nccl_labels = [f"{int(r['size_mb'])}" for r in nccl_rows]
    nccl_nat = [nccl_busbw_gbps(r["size_mb"], min(r["native_trials_ms"]), 16) for r in nccl_rows]
    nccl_vc = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_steady_trials_ms"]), 16) for r in nccl_rows]
    nccl_pr = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_post_resume_trials_ms"]), 16) for r in nccl_rows]

    ep_rows = data["deepep_disp_comb"]
    ep_labels = [f"{r['tokens']}" for r in ep_rows]
    ep_nat = [min(r["native_disp_trials_ms"]) + min(r["native_comb_trials_ms"]) for r in ep_rows]
    ep_vc = [min(r["vcomm_steady_disp_trials_ms"]) + min(r["vcomm_steady_comb_trials_ms"]) for r in ep_rows]
    ep_pr = [min(r["vcomm_post_resume_disp_trials_ms"]) + min(r["vcomm_post_resume_comb_trials_ms"]) for r in ep_rows]
    return (nccl_labels, nccl_nat, nccl_vc, nccl_pr), (ep_labels, ep_nat, ep_vc, ep_pr)


def load_32gpu(csv_path: Path):
    nccl_rows: List[Dict[str, str]] = []
    ep_rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row["category"].strip()
            if cat == "nccl_allreduce":
                nccl_rows.append(row)
            elif cat == "deepep_disp_comb":
                ep_rows.append(row)
    nccl_labels = [r["point"].replace(".0MB", "") for r in nccl_rows]
    nccl_nat = [float(r["native_min_bw_gbps"]) for r in nccl_rows]
    nccl_vc = [float(r["vcomm_min_bw_gbps"]) for r in nccl_rows]
    nccl_pr = [float(r["post_resume_min_bw_gbps"]) for r in nccl_rows]

    ep_labels = [r["point"].replace("tok", "") for r in ep_rows]
    ep_nat = [float(r["native_min_ms"]) for r in ep_rows]
    ep_vc = [float(r["vcomm_min_ms"]) for r in ep_rows]
    ep_pr = [float(r["post_resume_min_ms"]) for r in ep_rows]
    return (nccl_labels, nccl_nat, nccl_vc, nccl_pr), (ep_labels, ep_nat, ep_vc, ep_pr)


def plot_combined_single_col() -> None:
    configure_single_col_style()
    (n16_lbl, n16_nat, n16_vc, n16_pr), (e16_lbl, e16_nat, e16_vc, e16_pr) = load_16gpu(JSON_16GPU)
    (n32_lbl, n32_nat, n32_vc, n32_pr), (e32_lbl, e32_nat, e32_vc, e32_pr) = load_32gpu(CSV_32GPU)

    # 2x2 single-column canvas (5.05 x 4.25 in -> scales cleanly to ~3.33 x 2.80 in column)
    fig, axes = plt.subplots(
        2, 2,
        figsize=(5.05, 4.25),
        dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.34, "hspace": 0.46},
    )
    fig.subplots_adjust(top=0.855, bottom=0.115, left=0.12, right=0.985)
    ax_n16, ax_e16 = axes[0]
    ax_n32, ax_e32 = axes[1]

    # =========================================================================
    # (a) 16-GPU NCCL AllReduce (1-128 MB)
    # =========================================================================
    x16 = np.arange(len(n16_lbl))
    ax_n16.plot(
        x16, n16_pr, color=COLOR_POSTRES, linestyle="-.", linewidth=2.1,
        marker="^", markersize=5.6, markerfacecolor=COLOR_POSTRES,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )
    ax_n16.plot(
        x16, n16_nat, color=COLOR_NATIVE, linestyle="--", linewidth=2.2,
        marker="s", markersize=6.2, markerfacecolor="white",
        markeredgecolor=COLOR_NATIVE, markeredgewidth=1.65, zorder=4,
    )
    ax_n16.plot(
        x16, n16_vc, color=COLOR_STEADY, linestyle="-", linewidth=2.3,
        marker="o", markersize=5.2, markerfacecolor=COLOR_STEADY,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )
    ax_n16.text(
        3.12, n16_vc[-1] + 15, f"{n16_vc[-1]:.0f}",
        ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=COLOR_STEADY_DARK,
    )
    ax_n16.text(
        3.12, n16_pr[-1] - 48, f"{n16_pr[-1]:.0f}",
        ha="right", va="top", fontsize=8.9, fontweight="bold", color=COLOR_POSTRES_DARK,
    )
    ax_n16.text(
        0.04, 0.94, "Steady (8–128M):\n1.00–1.02×",
        transform=ax_n16.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, linewidth=0.8),
    )
    ax_n16.set_xticks(x16)
    ax_n16.set_xticklabels(n16_lbl)
    ax_n16.set_xlim(-0.28, 3.30)
    ax_n16.set_ylim(0, 360)
    ax_n16.set_yticks([0, 100, 200, 300])
    ax_n16.set_ylabel("BusBW (GB/s)", labelpad=3)
    ax_n16.set_title("(a) 16-GPU NCCL", fontweight="bold", pad=5)
    ax_n16.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_n16.spines["top"].set_visible(False)
    ax_n16.spines["right"].set_visible(False)

    # =========================================================================
    # (b) 16-GPU DeepEP V1 (512-4096 tok)
    # =========================================================================
    xe16 = np.arange(len(e16_lbl))
    bar_w = 0.255
    ax_e16.bar(xe16 - bar_w, e16_nat, width=bar_w, color=COLOR_NATIVE, edgecolor=COLOR_NATIVE_DARK, lw=0.75, zorder=3)
    ax_e16.bar(xe16, e16_vc, width=bar_w, color=COLOR_STEADY, edgecolor=COLOR_STEADY_DARK, lw=0.75, zorder=3)
    ax_e16.bar(xe16 + bar_w, e16_pr, width=bar_w, color=COLOR_POSTRES, edgecolor=COLOR_POSTRES_DARK, lw=0.75, zorder=3)

    for idx in (1, 2):
        top_h = max(e16_nat[idx], e16_vc[idx], e16_pr[idx])
        pr_pct = (e16_pr[idx] / e16_nat[idx] - 1.0) * 100.0
        lbl = f"−{abs(pr_pct):.1f}%" if pr_pct < 0 else f"+{pr_pct:.1f}%"
        ax_e16.text(
            xe16[idx], top_h + 0.85, lbl,
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLOR_STEADY_DARK,
        )
    ax_e16.text(
        0.04, 0.94, "2k–4k Post-Res:\n−4.2% / +1.2%",
        transform=ax_e16.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, linewidth=0.8),
    )
    ax_e16.set_xticks(xe16)
    ax_e16.set_xticklabels(e16_lbl)
    ax_e16.set_xlim(-0.52, 2.52)
    ax_e16.set_ylim(0, 26.8)
    ax_e16.set_yticks([0, 10, 20])
    ax_e16.set_ylabel("Latency (ms)", labelpad=3)
    ax_e16.set_title("(b) 16-GPU DeepEP V1", fontweight="bold", pad=5)
    ax_e16.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_e16.spines["top"].set_visible(False)
    ax_e16.spines["right"].set_visible(False)

    # =========================================================================
    # (c) 32-GPU NCCL AllReduce (1-512 MB)
    # =========================================================================
    x32 = np.arange(len(n32_lbl))
    ax_n32.plot(
        x32, n32_pr, color=COLOR_POSTRES, linestyle="-.", linewidth=2.1,
        marker="^", markersize=5.6, markerfacecolor=COLOR_POSTRES,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )
    ax_n32.plot(
        x32, n32_nat, color=COLOR_NATIVE, linestyle="--", linewidth=2.2,
        marker="s", markersize=6.2, markerfacecolor="white",
        markeredgecolor=COLOR_NATIVE, markeredgewidth=1.65, zorder=4,
    )
    ax_n32.plot(
        x32, n32_vc, color=COLOR_STEADY, linestyle="-", linewidth=2.3,
        marker="o", markersize=5.2, markerfacecolor=COLOR_STEADY,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )
    ax_n32.text(
        4.12, n32_vc[-1] + 13, f"{n32_vc[-1]:.0f}",
        ha="right", va="bottom", fontsize=9.0, fontweight="bold", color=COLOR_STEADY_DARK,
    )
    ax_n32.text(
        3.50, n32_nat[-1] + 2, f"{n32_nat[-1]:.0f}",
        ha="right", va="center", fontsize=8.9, fontweight="bold", color=COLOR_NATIVE_DARK,
    )
    ax_n32.text(
        4.12, n32_pr[-1] - 18, f"{n32_pr[-1]:.0f}",
        ha="right", va="top", fontsize=8.9, fontweight="bold", color=COLOR_POSTRES_DARK,
    )
    ax_n32.text(
        0.04, 0.94, "Steady (≥32M):\n0.98–1.05×",
        transform=ax_n32.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, linewidth=0.8),
    )
    ax_n32.set_xticks(x32)
    ax_n32.set_xticklabels(n32_lbl)
    ax_n32.set_xlim(-0.30, 4.32)
    ax_n32.set_ylim(0, 305)
    ax_n32.set_yticks([0, 100, 200, 300])
    ax_n32.set_xlabel("Msg Size (MB)", labelpad=3)
    ax_n32.set_ylabel("BusBW (GB/s)", labelpad=3)
    ax_n32.set_title("(c) 32-GPU NCCL", fontweight="bold", pad=5)
    ax_n32.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_n32.spines["top"].set_visible(False)
    ax_n32.spines["right"].set_visible(False)

    # =========================================================================
    # (d) 32-GPU DeepEP V1 (512-4096 tok)
    # =========================================================================
    xe32 = np.arange(len(e32_lbl))
    ax_e32.bar(xe32 - bar_w, e32_nat, width=bar_w, color=COLOR_NATIVE, edgecolor=COLOR_NATIVE_DARK, lw=0.75, zorder=3)
    ax_e32.bar(xe32, e32_vc, width=bar_w, color=COLOR_STEADY, edgecolor=COLOR_STEADY_DARK, lw=0.75, zorder=3)
    ax_e32.bar(xe32 + bar_w, e32_pr, width=bar_w, color=COLOR_POSTRES, edgecolor=COLOR_POSTRES_DARK, lw=0.75, zorder=3)

    for idx in range(len(e32_lbl)):
        top_h = max(e32_nat[idx], e32_vc[idx], e32_pr[idx])
        pr_pct = (e32_pr[idx] / e32_nat[idx] - 1.0) * 100.0
        lbl = f"−{abs(pr_pct):.1f}%" if pr_pct < 0 else f"+{pr_pct:.1f}%"
        ax_e32.text(
            xe32[idx], top_h + 1.0, lbl,
            ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COLOR_STEADY_DARK,
        )
    ax_e32.text(
        0.035, 0.945, "Δ vs. Native:\n−2.6%~−0.3%",
        transform=ax_e32.transAxes, ha="left", va="top",
        fontsize=8.2, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F8F5", edgecolor=COLOR_STEADY, linewidth=0.8),
    )
    ax_e32.set_xticks(xe32)
    ax_e32.set_xticklabels(e32_lbl)
    ax_e32.set_xlim(-0.52, 2.52)
    ax_e32.set_ylim(0, 36.8)
    ax_e32.set_yticks([0, 10, 20, 30])
    ax_e32.set_xlabel("Tokens / Rank", labelpad=3)
    ax_e32.set_ylabel("Latency (ms)", labelpad=3)
    ax_e32.set_title("(d) 32-GPU DeepEP V1", fontweight="bold", pad=5)
    ax_e32.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_e32.spines["top"].set_visible(False)
    ax_e32.spines["right"].set_visible(False)

    # =========================================================================
    # Shared Single-Row Top Legend
    # =========================================================================
    shared_handles = [
        Line2D(
            [0], [0], color=COLOR_NATIVE, linestyle="--", lw=2.1,
            marker="s", markersize=6.0, markerfacecolor="white",
            markeredgecolor=COLOR_NATIVE, markeredgewidth=1.6,
            label="Native",
        ),
        Line2D(
            [0], [0], color=COLOR_STEADY, linestyle="-", lw=2.2,
            marker="o", markersize=5.4, markerfacecolor=COLOR_STEADY,
            markeredgecolor="white", markeredgewidth=0.5,
            label="VComm (Steady)",
        ),
        Line2D(
            [0], [0], color=COLOR_POSTRES, linestyle="-.", lw=2.0,
            marker="^", markersize=5.8, markerfacecolor=COLOR_POSTRES,
            markeredgecolor="white", markeredgewidth=0.5,
            label="VComm (Post-Res)",
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.992),
        ncol=3,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        columnspacing=0.95,
        handlelength=1.7,
        handletextpad=0.45,
        borderpad=0.32,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = OUT_DIR / "fig_dataplane_parity_16_32gpu.pdf"
    png_path = OUT_DIR / "fig_dataplane_parity_16_32gpu.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_path}")
    print(f"[OK] Saved -> {png_path}")


if __name__ == "__main__":
    plot_combined_single_col()
