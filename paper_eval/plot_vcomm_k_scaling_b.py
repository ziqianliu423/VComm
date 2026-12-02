#!/usr/bin/env python3
"""Panel (b) only: VComm K-scaling switch latency + reclaimed HBM annotation.

Stacked Suspend + Resume latency (left axis) with amortized ms/comm (right axis),
plus reclaimed HBM (cluster GiB + reclaim%) annotated above each bar.
Data parsed from eval_nccl_k_scaling.py SUMMARY lines (K=1,2,4,8).

Stack height uses Total so the bar matches the latency label; Resume absorbs
the median non-additivity (med_tot/med_s/med_r taken independently).
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SUMMARY_TEXT = """[SUMMARY K= 1] Active=423.0 MB/GPU (13.22 GiB) | Reclaimed=174.1 MB/GPU (5.44 GiB, 41.15%) | Suspend=26.46 ms | Resume=104.32 ms | Total=134.77 ms (134.77 ms/comm) | EffBW=1.26 GiB/s/GPU (40.4 GiB/s cluster) | PASS
[SUMMARY K= 2] Active=816.0 MB/GPU (25.50 GiB) | Reclaimed=486.0 MB/GPU (15.19 GiB, 59.56%) | Suspend=20.70 ms | Resume=171.54 ms | Total=190.50 ms (95.25 ms/comm) | EffBW=2.49 GiB/s/GPU (79.7 GiB/s cluster) | PASS
[SUMMARY K= 4] Active=1498.0 MB/GPU (46.81 GiB) | Reclaimed=1166.0 MB/GPU (36.44 GiB, 77.84%) | Suspend=32.71 ms | Resume=247.22 ms | Total=309.26 ms (77.31 ms/comm) | EffBW=3.68 GiB/s/GPU (117.8 GiB/s cluster) | PASS
[SUMMARY K= 8] Active=2777.9 MB/GPU (86.81 GiB) | Reclaimed=2440.0 MB/GPU (76.25 GiB, 87.83%) | Suspend=86.18 ms | Resume=381.57 ms | Total=460.31 ms (57.54 ms/comm) | EffBW=5.18 GiB/s/GPU (165.6 GiB/s cluster) | PASS"""

C_SUSPEND = "#439894"
C_SUSPEND_DARK = "#27635C"
C_RESUME = "#8A6BB6"
C_RESUME_DARK = "#5E4585"
C_RECLAIM_DARK = "#2C5282"
C_AMORT = "#2C5282"


def parse_summary(text: str) -> list[dict]:
    pattern = (
        r"K=\s*(\d+)\].*?Active=([\d.]+) MB/GPU \(([\d.]+) GiB\).*?"
        r"Reclaimed=([\d.]+) MB/GPU \(([\d.]+) GiB, ([\d.]+)\%\).*?"
        r"Suspend=([\d.]+) ms \| Resume=([\d.]+) ms \| "
        r"Total=([\d.]+) ms \(([\d.]+) ms/comm\).*?"
        r"EffBW=([\d.]+) GiB/s/GPU \(([\d.]+) GiB/s cluster\)"
    )
    rows = []
    for m in re.finditer(pattern, text):
        k, active_mb, active_gib, rec_mb, cluster_gib, rec_pct, susp, res, tot, mpc, bw, cbw = m.groups()
        rows.append(dict(
            k=int(k), active_mb=float(active_mb), rec_mb=float(rec_mb),
            cluster_gib=float(cluster_gib), rec_pct=float(rec_pct),
            susp=float(susp), res=float(res), tot=float(tot), mpc=float(mpc),
        ))
    return rows


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.8,
        "axes.titlesize": 13.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 12.0,
        "axes.labelweight": "bold",
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 10.4,
        "axes.linewidth": 1.05,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    rows = parse_summary(SUMMARY_TEXT)
    ks = [r["k"] for r in rows]
    x = np.arange(len(ks))
    w = 0.46

    susp = np.array([r["susp"] for r in rows])
    tot = np.array([r["tot"] for r in rows])
    resume = tot - susp
    rec_mb = np.array([r["rec_mb"] for r in rows])

    fig, ax = plt.subplots(figsize=(8.8, 2.75), dpi=300)
    fig.subplots_adjust(left=0.11, right=0.825, bottom=0.17, top=0.78)

    ax.bar(x, susp, w, color=C_SUSPEND, edgecolor=C_SUSPEND_DARK, lw=0.9, zorder=3)
    ax.bar(x, resume, w, bottom=susp, color=C_RESUME,
           edgecolor=C_RESUME_DARK, hatch="//", lw=0.9, zorder=3)

    ymax = max(float(np.max(tot)) * 1.28, 10.0)
    ax.set_ylim(0, ymax)
    for i in range(len(ks)):
        ax.text(x[i], tot[i] + ymax * 0.015, f"{tot[i]:.0f}ms",
                ha="center", va="bottom", fontsize=9.6, fontweight="bold",
                color="#1C2833", zorder=6)

    ax2 = ax.twinx()
    ax2.plot(x, rec_mb, color=C_AMORT, marker="o", lw=1.9, markersize=5.4, zorder=5)
    ax2.set_ylim(0, max(float(np.max(rec_mb)) * 1.35, 100.0))
    ax2.set_ylabel("Reclaimed HBM (MB / GPU)", color=C_AMORT, fontsize=11.0, fontweight="bold")
    ax2.tick_params(axis="y", colors=C_AMORT, labelsize=10.2)
    ax2.spines["top"].set_visible(False)

    ax.set_xticks(x)
    ax.set_xticklabels([f"K={k}" for k in ks])
    ax.set_xlim(-0.58, len(ks) - 1 + 0.58)
    ax.set_ylabel("Switch Latency (ms)")
    ax.grid(axis="y", linestyle=":", alpha=0.45, zorder=0)
    ax.spines["top"].set_visible(False)

    handles = [
        mpatches.Patch(facecolor=C_SUSPEND, edgecolor=C_SUSPEND_DARK, label="Suspend"),
        mpatches.Patch(facecolor=C_RESUME, edgecolor=C_RESUME_DARK, hatch="//", label="Resume"),
        plt.Line2D([0], [0], color=C_AMORT, marker="o", lw=1.9,
                   label="Reclaimed HBM (MB / GPU)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.505, 0.90),
               ncol=3, frameon=False, columnspacing=1.15, handletextpad=0.5)

    out = Path(__file__).resolve().parent / "figures"
    for ext in ("pdf", "png"):
        p = out / f"fig_vcomm_k_scaling_b.{ext}"
        fig.savefig(p, bbox_inches="tight", pad_inches=0.04)
        print(f"Saved: {p}")
    plt.close(fig)


if __name__ == "__main__":
    main()
