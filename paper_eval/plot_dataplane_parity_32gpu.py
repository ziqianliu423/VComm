#!/usr/bin/env python3
"""
Single-Column Paper Figure: 32-GPU (4x8) H20 Data-Plane Parity (Native vs. VComm).

Sized directly for single-column USENIX/OSDI/SOSP/ACM layout (\\columnwidth ~= 3.33 in):
uses a compact 4.8 x 2.35 in canvas with large 9.8-11.2 pt fonts (~6.8-7.8 pt printed),
short axis labels, thick curves/markers, and zero clutter.

Reads verified 32-GPU (4x8 H20, 7 trials) symmetric Best-of-7 uncongested data from
`bench_nccl_deepep_vcomm_32gpu.csv`.

Outputs (saved in `实验分析/figures/`):
  - fig_dataplane_parity_32gpu.pdf  (vector PDF, TrueType fonts, ready for \\columnwidth)
  - fig_dataplane_parity_32gpu.png  (300 DPI preview)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
CSV_PATH = SCRIPT_DIR / "bench_nccl_deepep_vcomm_32gpu.csv"
OUT_DIR = SCRIPT_DIR / "figures"

# Colorblind-safe Tableau triad aligned with plot_resume_breakdown.py
COLOR_NATIVE = "#4C78A8"
COLOR_NATIVE_DARK = "#2C5282"
COLOR_STEADY = "#1E8449"
COLOR_STEADY_DARK = "#145A32"
COLOR_POSTRES = "#F58518"
COLOR_POSTRES_DARK = "#B95809"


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


def load_csv(csv_path: Path):
    nccl_rows: List[Dict[str, str]] = []
    ep_rows: List[Dict[str, str]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cat = row["category"].strip()
            if cat == "nccl_allreduce":
                nccl_rows.append(row)
            elif cat == "deepep_disp_comb":
                ep_rows.append(row)
    return nccl_rows, ep_rows


def plot_32gpu_single_col() -> None:
    configure_single_col_style()
    nccl_rows, ep_rows = load_csv(CSV_PATH)

    # Symmetric Best-of-7 Uncongested metrics
    nccl_labels = [r["point"].replace(".0MB", "") for r in nccl_rows]
    nccl_nat_bw = [float(r["native_min_bw_gbps"]) for r in nccl_rows]
    nccl_vc_bw = [float(r["vcomm_min_bw_gbps"]) for r in nccl_rows]
    nccl_pr_bw = [float(r["post_resume_min_bw_gbps"]) for r in nccl_rows]

    ep_labels = [r["point"].replace("tok", "") for r in ep_rows]
    ep_nat_ms = [float(r["native_min_ms"]) for r in ep_rows]
    ep_vc_ms = [float(r["vcomm_min_ms"]) for r in ep_rows]
    ep_pr_ms = [float(r["post_resume_min_ms"]) for r in ep_rows]

    # Compact single-column canvas (4.85 x 2.40 in -> scales cleanly to ~3.33 in column)
    fig, (ax_nccl, ax_ep) = plt.subplots(
        1, 2,
        figsize=(4.95, 2.42),
        dpi=300,
        gridspec_kw={"width_ratios": [1.08, 1.0], "wspace": 0.34},
    )
    fig.subplots_adjust(top=0.74, bottom=0.21, left=0.115, right=0.985)

    # =========================================================================
    # Panel (a): NCCL AllReduce BusBW (GB/s)
    # =========================================================================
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

    # Clean endpoint numbers at 512 MB (zero clutter)
    ax_nccl.text(
        4.10, nccl_vc_bw[-1] + 13,
        f"{nccl_vc_bw[-1]:.0f}",
        ha="right", va="bottom",
        fontsize=9.2, fontweight="bold", color=COLOR_STEADY_DARK,
    )
    ax_nccl.text(
        3.50, nccl_nat_bw[-1] + 2,
        f"{nccl_nat_bw[-1]:.0f}",
        ha="right", va="center",
        fontsize=9.0, fontweight="bold", color=COLOR_NATIVE_DARK,
    )
    ax_nccl.text(
        4.12, nccl_pr_bw[-1] - 18,
        f"{nccl_pr_bw[-1]:.0f}",
        ha="right", va="top",
        fontsize=9.0, fontweight="bold", color=COLOR_POSTRES_DARK,
    )

    # Compact 2-line pill in open upper-left space
    ax_nccl.text(
        0.04, 0.94,
        "Steady (≥32M):\n0.98–1.05×",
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
    ax_nccl.set_xlim(-0.30, 4.32)
    ax_nccl.set_ylim(0, 305)
    ax_nccl.set_yticks([0, 100, 200, 300])
    ax_nccl.set_xlabel("Msg Size (MB)", labelpad=3)
    ax_nccl.set_ylabel("BusBW (GB/s)", labelpad=3)
    ax_nccl.set_title("(a) NCCL AllReduce", fontweight="bold", pad=6)
    ax_nccl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_nccl.spines["top"].set_visible(False)
    ax_nccl.spines["right"].set_visible(False)

    # =========================================================================
    # Panel (b): DeepEP V1 Dispatch + Combine Latency (ms)
    # =========================================================================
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

    # Clean per-group Post-Resume vs Native parity delta (centered above each cluster)
    for idx in range(len(ep_labels)):
        top_h = max(ep_nat_ms[idx], ep_vc_ms[idx], ep_pr_ms[idx])
        pr_pct = (ep_pr_ms[idx] / ep_nat_ms[idx] - 1.0) * 100.0
        lbl = f"−{abs(pr_pct):.1f}%" if pr_pct < 0 else f"+{pr_pct:.1f}%"
        ax_ep.text(
            x_ep[idx], top_h + 1.0,
            lbl,
            ha="center", va="bottom",
            fontsize=8.9, fontweight="bold", color=COLOR_STEADY_DARK,
        )

    # Compact 2-line pill strictly in open upper-left space (clear of 4096 bars)
    ax_ep.text(
        0.035, 0.945,
        "Δ vs. Native:\n−2.6%~−0.3%",
        transform=ax_ep.transAxes,
        ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=COLOR_STEADY_DARK,
        bbox=dict(
            boxstyle="round,pad=0.25",
            facecolor="#E8F8F5",
            edgecolor=COLOR_STEADY,
            linewidth=0.85,
        ),
    )

    ax_ep.set_xticks(x_ep)
    ax_ep.set_xticklabels(ep_labels)
    ax_ep.set_xlim(-0.52, 2.52)
    ax_ep.set_ylim(0, 36.5)
    ax_ep.set_yticks([0, 10, 20, 30])
    ax_ep.set_xlabel("Tokens / Rank", labelpad=3)
    ax_ep.set_ylabel("Latency (ms)", labelpad=3)
    ax_ep.set_title("(b) DeepEP V1", fontweight="bold", pad=6)
    ax_ep.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_ep.spines["top"].set_visible(False)
    ax_ep.spines["right"].set_visible(False)

    # =========================================================================
    # Shared Single-Row Top Legend (short labels -> large readable font!)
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
    pdf_path = OUT_DIR / "fig_dataplane_parity_32gpu.pdf"
    png_path = OUT_DIR / "fig_dataplane_parity_32gpu.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_path}")
    print(f"[OK] Saved -> {png_path}")


if __name__ == "__main__":
    plot_32gpu_single_col()
