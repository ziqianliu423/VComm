#!/usr/bin/env python3
"""
Single-Column Paper Figure: 16-GPU (2x8) H20 Data-Plane Parity (Native vs. VComm).

Sized directly for single-column USENIX/OSDI/SOSP/ACM layout (\\columnwidth ~= 3.33 in):
uses a compact 4.95 x 2.42 in canvas with large 9.4-11.0 pt fonts (~6.5-7.6 pt printed),
matching `plot_dataplane_parity_32gpu.py`.

Reads complete 5-trial data from `bench_nccl_deepep_vcomm_16gpu_all_trials.json`
(Panel a covers 1-128 MB to match Panel b's 16-128 MB MoE payload range).

Outputs (saved in `实验分析/figures/`):
  - fig_dataplane_parity_16gpu.pdf  (vector PDF, TrueType fonts, ready for \\columnwidth)
  - fig_dataplane_parity_16gpu.png  (300 DPI preview)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
TRIALS_JSON = SCRIPT_DIR / "bench_nccl_deepep_vcomm_16gpu_all_trials.json"
OUT_DIR = SCRIPT_DIR / "figures"

COLOR_NATIVE = "#4C78A8"
COLOR_NATIVE_DARK = "#2C5282"
COLOR_STEADY = "#1E8449"
COLOR_STEADY_DARK = "#145A32"
COLOR_POSTRES = "#F58518"
COLOR_POSTRES_DARK = "#B95809"

WORLD_SIZE = 16


def nccl_busbw_gbps(size_mb: float, latency_ms: float, world_size: int = WORLD_SIZE) -> float:
    size_bytes = size_mb * 1024.0 * 1024.0
    factor = 2.0 * (world_size - 1) / world_size
    return (size_bytes / (latency_ms * 1e-3)) * factor / 1e9


def configure_single_col_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.5,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.6,
        "xtick.labelsize": 9.8,
        "ytick.labelsize": 9.8,
        "legend.fontsize": 9.4,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def plot_16gpu_single_col(max_nccl_mb: float = 128.0) -> None:
    configure_single_col_style()
    with open(TRIALS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    nccl_rows: List[Dict] = [r for r in data["nccl_allreduce"] if float(r["size_mb"]) <= max_nccl_mb]
    nccl_labels = [f"{int(r['size_mb'])}" for r in nccl_rows]
    nccl_nat_bw = [nccl_busbw_gbps(r["size_mb"], min(r["native_trials_ms"])) for r in nccl_rows]
    nccl_vc_bw = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_steady_trials_ms"])) for r in nccl_rows]
    nccl_pr_bw = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_post_resume_trials_ms"])) for r in nccl_rows]

    ep_rows: List[Dict] = data["deepep_disp_comb"]
    ep_labels = [f"{r['tokens']}" for r in ep_rows]
    ep_nat_ms = [min(r["native_disp_trials_ms"]) + min(r["native_comb_trials_ms"]) for r in ep_rows]
    ep_vc_ms = [min(r["vcomm_steady_disp_trials_ms"]) + min(r["vcomm_steady_comb_trials_ms"]) for r in ep_rows]
    ep_pr_ms = [min(r["vcomm_post_resume_disp_trials_ms"]) + min(r["vcomm_post_resume_comb_trials_ms"]) for r in ep_rows]

    fig, (ax_nccl, ax_ep) = plt.subplots(
        1, 2,
        figsize=(4.95, 2.42),
        dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.34},
    )
    fig.subplots_adjust(top=0.74, bottom=0.21, left=0.115, right=0.985)

    # Panel (a): NCCL AllReduce (1-128 MB)
    x_nccl = np.arange(len(nccl_labels))
    ax_nccl.plot(
        x_nccl, nccl_pr_bw,
        color=COLOR_POSTRES, linestyle="-.", linewidth=2.1,
        marker="^", markersize=5.8, markerfacecolor=COLOR_POSTRES,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )
    ax_nccl.plot(
        x_nccl, nccl_nat_bw,
        color=COLOR_NATIVE, linestyle="--", linewidth=2.2,
        marker="s", markersize=6.4, markerfacecolor="white",
        markeredgecolor=COLOR_NATIVE, markeredgewidth=1.7, zorder=4,
    )
    ax_nccl.plot(
        x_nccl, nccl_vc_bw,
        color=COLOR_STEADY, linestyle="-", linewidth=2.3,
        marker="o", markersize=5.4, markerfacecolor=COLOR_STEADY,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )

    ax_nccl.text(
        3.12, nccl_vc_bw[-1] + 15,
        f"{nccl_vc_bw[-1]:.0f}",
        ha="right", va="bottom",
        fontsize=9.2, fontweight="bold", color=COLOR_STEADY_DARK,
    )
    ax_nccl.text(
        3.12, nccl_pr_bw[-1] - 48,
        f"{nccl_pr_bw[-1]:.0f}",
        ha="right", va="top",
        fontsize=9.0, fontweight="bold", color=COLOR_POSTRES_DARK,
    )

    ax_nccl.text(
        0.04, 0.94,
        "Steady (8–128M):\n1.00–1.02×",
        transform=ax_nccl.transAxes,
        ha="left", va="top",
        fontsize=8.6, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#E8F8F5",
            edgecolor=COLOR_STEADY,
            linewidth=0.85,
        ),
    )

    ax_nccl.set_xticks(x_nccl)
    ax_nccl.set_xticklabels(nccl_labels)
    ax_nccl.set_xlim(-0.28, 3.30)
    ax_nccl.set_ylim(0, 355)
    ax_nccl.set_yticks([0, 100, 200, 300])
    ax_nccl.set_xlabel("Msg Size (MB)", labelpad=3)
    ax_nccl.set_ylabel("BusBW (GB/s)", labelpad=3)
    ax_nccl.set_title("(a) NCCL AllReduce", fontweight="bold", pad=6)
    ax_nccl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_nccl.spines["top"].set_visible(False)
    ax_nccl.spines["right"].set_visible(False)

    # Panel (b): DeepEP V1
    x_ep = np.arange(len(ep_labels))
    bar_w = 0.255
    ax_ep.bar(
        x_ep - bar_w, ep_nat_ms, width=bar_w,
        color=COLOR_NATIVE, edgecolor=COLOR_NATIVE_DARK, linewidth=0.75, zorder=3,
    )
    ax_ep.bar(
        x_ep, ep_vc_ms, width=bar_w,
        color=COLOR_STEADY, edgecolor=COLOR_STEADY_DARK, linewidth=0.75, zorder=3,
    )
    ax_ep.bar(
        x_ep + bar_w, ep_pr_ms, width=bar_w,
        color=COLOR_POSTRES, edgecolor=COLOR_POSTRES_DARK, linewidth=0.75, zorder=3,
    )

    for idx in (1, 2):
        top_h = max(ep_nat_ms[idx], ep_vc_ms[idx], ep_pr_ms[idx])
        pr_pct = (ep_pr_ms[idx] / ep_nat_ms[idx] - 1.0) * 100.0
        lbl = f"−{abs(pr_pct):.1f}%" if pr_pct < 0 else f"+{pr_pct:.1f}%"
        ax_ep.text(
            x_ep[idx], top_h + 0.85,
            lbl,
            ha="center", va="bottom",
            fontsize=8.9, fontweight="bold", color=COLOR_STEADY_DARK,
        )

    ax_ep.text(
        0.04, 0.94,
        "2k–4k Post-Res:\n−4.2% / +1.2%",
        transform=ax_ep.transAxes,
        ha="left", va="top",
        fontsize=8.5, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#E8F8F5",
            edgecolor=COLOR_STEADY,
            linewidth=0.85,
        ),
    )

    ax_ep.set_xticks(x_ep)
    ax_ep.set_xticklabels(ep_labels)
    ax_ep.set_xlim(-0.52, 2.52)
    ax_ep.set_ylim(0, 26.5)
    ax_ep.set_yticks([0, 10, 20])
    ax_ep.set_xlabel("Tokens / Rank", labelpad=3)
    ax_ep.set_ylabel("Latency (ms)", labelpad=3)
    ax_ep.set_title("(b) DeepEP V1", fontweight="bold", pad=6)
    ax_ep.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_ep.spines["top"].set_visible(False)
    ax_ep.spines["right"].set_visible(False)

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
        bbox_to_anchor=(0.54, 0.99),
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
    pdf_path = OUT_DIR / "fig_dataplane_parity_16gpu.pdf"
    png_path = OUT_DIR / "fig_dataplane_parity_16gpu.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_path}")
    print(f"[OK] Saved -> {png_path}")


if __name__ == "__main__":
    plot_16gpu_single_col()
