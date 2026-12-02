#!/usr/bin/env python3
"""
Plot VComm Pure-NCCL Communicator-Count Scalability (K = 1, 2, 4, 8, 16)
following the OSDI/USENIX 3-panel visual specification in `HANDOFF_CONTEXT.md`:
  - Panel (a): Reclaimed vs. Residual NCCL HBM (GiB/GPU & 32-GPU Cluster GiB)
  - Panel (b): Linear-axis Stacked Suspend + Resume Latency (ms) & Amortized Cost (ms/comm)
  - Panel (c): Effective Offload Bandwidth (GiB/s/GPU)

Usage:
  python3 paper_eval/plot_nccl_k_scaling.py
  # or specify custom CSV path:
  python3 paper_eval/plot_nccl_k_scaling.py --csv results/h20_32gpu/vcomm_nccl_k_scaling_4n32g.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "figures"

C_VCOMM = "#1E8449"
C_VCOMM_DARK = "#145A32"
C_VCOMM_RES = "#7DCEA0"
C_LEAK = "#F5B7B1"
C_LEAK_EDGE = "#B03A2E"
C_AMORT = "#1F618D"


def _find_default_csv() -> Path:
    cands = [
        SCRIPT_DIR / "vcomm_nccl_k_scaling_4n32g.csv",
        REPO_ROOT / "results" / "h20_32gpu" / "vcomm_nccl_k_scaling_4n32g.csv",
        REPO_ROOT.parent / "vcomm_eval_out" / "results" / "vcomm_nccl_k_scaling_4n32g.csv",
    ]
    for p in cands:
        if p.is_file():
            return p
    return cands[0]


def plot_nccl_k_scaling(csv_path: Path, out_dir: Path, variant: str = "vcomm") -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.4,
        "axes.titlesize": 12.6,
        "axes.labelsize": 11.6,
        "xtick.labelsize": 10.6,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.05,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    rows: List[Dict[str, Any]] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("variant", "vcomm").strip() == variant:
                rows.append(r)
    if not rows:
        raise RuntimeError(f"No rows for variant='{variant}' found in {csv_path}")

    rows.sort(key=lambda r: int(r["k_groups"]))
    ks = [int(r["k_groups"]) for r in rows]
    world_size = int(rows[0].get("world_size", 32))
    x = np.arange(len(ks))
    width = 0.54

    reclaimed_gib = np.array([float(r["reclaimed_mb"]) / 1024.0 for r in rows])
    residual_gib = np.array([float(r["residual_mb"]) / 1024.0 for r in rows])
    cluster_gib = np.array([float(r["cluster_reclaimed_gib"]) for r in rows])
    reclaim_pct = np.array([float(r["reclaim_pct"]) for r in rows])

    susp_ms = np.array([float(r["suspend_ms"]) for r in rows])
    res_ms = np.array([float(r["resume_ms"]) for r in rows])
    tot_ms = np.array([float(r["total_ms"]) for r in rows])
    ms_per_comm = np.array([float(r["ms_per_comm"]) for r in rows])
    eff_bw = np.array([float(r["eff_bw_gibs"]) for r in rows])

    fig, (ax_mem, ax_lat, ax_bw) = plt.subplots(1, 3, figsize=(12.9, 3.16), dpi=300)
    plt.subplots_adjust(left=0.055, right=0.988, bottom=0.17, top=0.79, wspace=0.31)

    # --- Panel (a): Reclaimed vs Residual NCCL HBM ---
    ax_mem.bar(x, reclaimed_gib, width=width, color=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=1.0, zorder=3)
    ax_mem.bar(
        x, residual_gib, bottom=reclaimed_gib, width=width,
        color=C_LEAK, edgecolor=C_LEAK_EDGE, hatch="///", lw=0.9, zorder=3,
    )
    ymax_a = max(float(np.max(reclaimed_gib + residual_gib)) * 1.28, 0.5)
    ax_mem.set_ylim(0, ymax_a)
    for i in range(len(ks)):
        top_v = reclaimed_gib[i] + residual_gib[i]
        ax_mem.text(
            x[i], top_v + ymax_a * 0.025,
            f"{cluster_gib[i]:.0f}G\n({reclaim_pct[i]:.0f}%)",
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_VCOMM_DARK,
        )
    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels([f"K={k}" for k in ks])
    ax_mem.set_ylabel("NCCL HBM (GiB / GPU)")
    ax_mem.set_title(f"(a) {world_size}-GPU NCCL HBM Reclaimed", fontweight="bold", pad=8)
    ax_mem.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_mem.spines["top"].set_visible(False)
    ax_mem.spines["right"].set_visible(False)

    # --- Panel (b): Linear Stacked Suspend + Resume & Amortized ms/Comm ---
    ax_lat.bar(x, susp_ms, width=width, color=C_VCOMM_DARK, edgecolor=C_VCOMM_DARK, lw=1.0, zorder=3)
    ax_lat.bar(
        x, res_ms, bottom=susp_ms, width=width,
        color=C_VCOMM_RES, edgecolor=C_VCOMM_DARK, hatch="//", lw=1.0, zorder=3,
    )
    ymax_b = max(float(np.max(tot_ms)) * 1.26, 10.0)
    ax_lat.set_ylim(0, ymax_b)
    for i in range(len(ks)):
        ax_lat.text(
            x[i], tot_ms[i] + ymax_b * 0.02,
            f"{tot_ms[i]:.0f}ms",
            ha="center", va="bottom", fontsize=9.3, fontweight="bold", color="#1C2833",
        )
    ax_lat2 = ax_lat.twinx()
    ax_lat2.plot(x, ms_per_comm, color=C_AMORT, marker="o", lw=1.9, markersize=5.2, zorder=5)
    ax_lat2.set_ylim(0, max(float(np.max(ms_per_comm)) * 1.35, 5.0))
    ax_lat2.set_ylabel("Amortized (ms / Comm)", color=C_AMORT, fontsize=10.6)
    ax_lat2.tick_params(axis="y", colors=C_AMORT, labelsize=9.8)
    ax_lat2.spines["top"].set_visible(False)

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([f"K={k}" for k in ks])
    ax_lat.set_ylabel("Switch Latency (ms)")
    ax_lat.set_title("(b) Sub-Linear Switch Latency", fontweight="bold", pad=8)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_lat.spines["top"].set_visible(False)

    # --- Panel (c): Effective Offload Bandwidth ---
    ax_bw.bar(x, eff_bw, width=width, color=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=1.0, zorder=3)
    ymax_c = max(float(np.max(eff_bw)) * 1.24, 1.0)
    ax_bw.set_ylim(0, ymax_c)
    for i in range(len(ks)):
        ax_bw.text(
            x[i], eff_bw[i] + ymax_c * 0.02,
            f"{eff_bw[i]:.2f}",
            ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_VCOMM_DARK,
        )
    ax_bw.set_xticks(x)
    ax_bw.set_xticklabels([f"K={k}" for k in ks])
    ax_bw.set_ylabel("Effective BW (GiB/s / GPU)")
    ax_bw.set_title("(c) Offload Throughput Scaling", fontweight="bold", pad=8)
    ax_bw.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_bw.spines["top"].set_visible(False)
    ax_bw.spines["right"].set_visible(False)

    handles = [
        mpatches.Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, label="Sleep Reclaimed HBM / Eff. BW"),
        mpatches.Patch(facecolor=C_LEAK, edgecolor=C_LEAK_EDGE, hatch="///", label="Sleep Residual HBM"),
        mpatches.Patch(facecolor=C_VCOMM_DARK, edgecolor=C_VCOMM_DARK, label="VComm Suspend"),
        mpatches.Patch(facecolor=C_VCOMM_RES, edgecolor=C_VCOMM_DARK, hatch="//", label="VComm Resume"),
        plt.Line2D([0], [0], color=C_AMORT, marker="o", lw=1.9, label="Amortized Latency (ms / Comm)"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.505, 0.985),
        ncol=5,
        frameon=False,
        columnspacing=1.15,
        handletextpad=0.45,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = out_dir / f"fig_nccl_k_scaling_{world_size}gpu.pdf"
    png_out = out_dir / f"fig_nccl_k_scaling_{world_size}gpu.png"
    fig.savefig(pdf_out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_out, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved figures:\n  - {pdf_out}\n  - {png_out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot VComm Pure-NCCL K=1,2,4,8,16 Scalability Figure")
    ap.add_argument("--csv", type=Path, default=_find_default_csv())
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--variant", default="vcomm")
    args = ap.parse_args()
    plot_nccl_k_scaling(args.csv, args.out_dir, variant=args.variant)


if __name__ == "__main__":
    main()
