#!/usr/bin/env python3
"""
2x8 H20 (16 GPUs) Complete Experimental Visualization Suite.

Reads real 16-GPU measurements from `实验分析/`:
  1. `amem_vs_vcomm_2n16g.csv`
     -> `figures/fig_amem_vs_vcomm_2n16g.{pdf,png}`
        3-panel head-to-head comparison (Ant_AMem vs. Upstream NCCL 2.32.7 vs. VComm)
        across G1 (P2P), G2 (NCCL RDMA), G3 (SymmEP 4GB), and G4 (Full MoE).
  2. `bench_nccl_deepep_vcomm_16gpu_all_trials.json`
     -> `figures/fig_dataplane_full_16gpu.{pdf,png}`
        Full 1-512 MB NCCL AllReduce + DeepEP V1 (512-4096 tok) + Dual-Stack Switch Breakdown.
  3. `sec6_correctness_checks.csv`
     -> `figures/fig_sec6_klm_umr_16gpu.{pdf,png}`
        ConnectX-7 KLM UMR Rebind Latency (1..1024 x 2 MiB) & GPUDirect RDMA Write Bandwidth.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "figures"

CSV_4GROUPS = SCRIPT_DIR / "amem_vs_vcomm_2n16g.csv"
JSON_DATAPLANE = SCRIPT_DIR / "bench_nccl_deepep_vcomm_16gpu_all_trials.json"
CSV_SEC6 = SCRIPT_DIR / "sec6_correctness_checks.csv"

# Unified OSDI/USENIX palette matching existing figures in `实验分析/figures/`
C_AMEM = "#D9383A"
C_AMEM_DARK = "#922B21"
C_UPSTREAM = "#4C78A8"
C_UPSTREAM_DARK = "#2C5282"
C_LEAK = "#F5B7B1"
C_LEAK_EDGE = "#B03A2E"
C_VCOMM = "#1E8449"
C_VCOMM_DARK = "#145A32"
C_VCOMM_LIGHT = "#82E0AA"
C_POSTRES = "#F58518"
C_POSTRES_DARK = "#B95809"
C_SLATE = "#566573"


def configure_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10.2,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10.4,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.5,
        "axes.linewidth": 1.0,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def nccl_busbw_gbps(size_mb: float, latency_ms: float, world_size: int = 16) -> float:
    size_bytes = size_mb * 1024.0 * 1024.0
    factor = 2.0 * (world_size - 1) / world_size
    return (size_bytes / (latency_ms * 1e-3)) * factor / 1e9


# ==============================================================================
# Figure 1: 4-Scenario Head-to-Head Reclamation & Switching (2x8 H20)
#           Upstream NCCL 2.32.7 vs. VComm (Ours) — Unified Baseline HBM Budget
# ==============================================================================
def plot_fig1_4groups_comparison() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.4,
        "axes.titlesize": 12.6,
        "axes.labelsize": 11.6,
        "xtick.labelsize": 10.6,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10.6,
        "axes.linewidth": 1.05,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3.6,
        "ytick.major.size": 3.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    rows_by_grp: Dict[str, Dict[str, Dict[str, str]]] = {}
    with open(CSV_4GROUPS, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_grp.setdefault(r["group_id"].strip(), {})[r["system"].strip()] = r

    group_order = [
        ("G1_1N8G_P2P", "G1 (8G)\nP2P"),
        ("G2_2N16G_NCCL_RDMA", "G2 (16G)\nRDMA"),
        ("G3_2N16G_SymmEP_4GB", "G3 (16G)\nSymmEP"),
        ("G4_2N16G_Full_MoE", "G4 (16G)\nFull MoE"),
    ]

    x = np.arange(len(group_order))
    fig, (ax_mem, ax_lat, ax_bw) = plt.subplots(
        1, 3,
        figsize=(12.9, 3.16),
        dpi=300,
        gridspec_kw={"width_ratios": [1.18, 1.12, 1.0], "wspace": 0.27},
    )
    fig.subplots_adjust(top=0.755, bottom=0.215, left=0.058, right=0.990)

    # --------------------------------------------------------------------------
    # Panel (a): Unified Baseline Comm HBM Decomposition in Sleep (GiB/GPU)
    # --------------------------------------------------------------------------
    bar_w = 0.30
    off = bar_w * 0.54
    up_rec_gb, up_leak_gb, up_freed_pct = [], [], []
    vc_rec_gb, vc_saved_gb, vc_leak_gb, vc_freed_pct = [], [], [], []

    for gid, _ in group_order:
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        base_mb = float(up["active_hbm_mb"])
        u_rec = float(up["reclaimed_mb"])
        u_lk = float(up["leaked_mb"])
        v_act = float(vc["active_hbm_mb"])
        v_rec = float(vc["reclaimed_mb"])
        v_sav = max(0.0, base_mb - v_act)
        v_lk = float(vc["leaked_mb"])

        up_rec_gb.append(u_rec / 1024.0)
        up_leak_gb.append(u_lk / 1024.0)
        up_freed_pct.append(100.0 * u_rec / base_mb)

        vc_rec_gb.append(v_rec / 1024.0)
        vc_saved_gb.append(v_sav / 1024.0)
        vc_leak_gb.append(v_lk / 1024.0)
        vc_freed_pct.append(100.0 * (v_rec + v_sav) / base_mb)

    # Upstream NCCL 2.32: Sleep Offloaded (blue) + Leaked in Sleep (red hatched)
    ax_mem.bar(
        x - off, up_rec_gb, width=bar_w,
        color=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, linewidth=0.9, zorder=3,
    )
    ax_mem.bar(
        x - off, up_leak_gb, bottom=up_rec_gb, width=bar_w,
        color=C_LEAK, edgecolor=C_LEAK_EDGE, linewidth=0.9, hatch="///", zorder=3,
    )

    # VComm: Sleep Offloaded (dark green) + Upfront Opt-1 Saved (bright green) + Leaked (red hatched)
    vc_freed_gb = [r + s for r, s in zip(vc_rec_gb, vc_saved_gb)]
    ax_mem.bar(
        x + off, vc_rec_gb, width=bar_w,
        color=C_VCOMM, edgecolor=C_VCOMM_DARK, linewidth=0.9, zorder=3,
    )
    ax_mem.bar(
        x + off, vc_saved_gb, bottom=vc_rec_gb, width=bar_w,
        color=C_VCOMM_LIGHT, edgecolor=C_VCOMM_DARK, linewidth=0.9, zorder=3,
    )
    ax_mem.bar(
        x + off, vc_leak_gb, bottom=vc_freed_gb, width=bar_w,
        color=C_LEAK, edgecolor=C_LEAK_EDGE, linewidth=0.9, hatch="///", zorder=3,
    )

    for idx in range(len(x)):
        tot_h = up_rec_gb[idx] + up_leak_gb[idx]
        u_txt = f"{up_freed_pct[idx]:.1f}%" if idx == 0 else f"{up_freed_pct[idx]:.0f}%"
        v_txt = f"{vc_freed_pct[idx]:.1f}%" if idx == 0 else f"{vc_freed_pct[idx]:.0f}%"
        ax_mem.text(
            x[idx] - off - (0.06 if idx == 0 else 0.03), tot_h + 0.28, u_txt,
            ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=C_UPSTREAM_DARK,
        )
        ax_mem.text(
            x[idx] + off + (0.08 if idx in (0, 2) else 0.05),
            tot_h + (1.15 if idx == 0 else (0.75 if idx == 2 else 0.28)),
            v_txt,
            ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_VCOMM_DARK,
        )

    # Callout pointing directly to G1's +2.02 GiB Opt-1 upfront compaction segment
    g1_mid_y = vc_rec_gb[0] + vc_saved_gb[0] * 0.5
    ax_mem.annotate(
        "Opt 1 Upfront:\n−2.02 GiB/GPU",
        xy=(x[0] + off + bar_w * 0.5, g1_mid_y),
        xytext=(0.76, 8.95),
        ha="left", va="center", fontsize=9.1, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#EAFAF1", edgecolor=C_VCOMM, linewidth=0.85),
        arrowprops=dict(arrowstyle="->", color=C_VCOMM_DARK, lw=1.2),
        zorder=6,
    )

    ax_mem.text(
        0.985, 0.975,
        "G4 Freed (16G):\n133.1 vs 44.0 GiB",
        transform=ax_mem.transAxes, ha="right", va="top",
        fontsize=8.9, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.85),
    )

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_mem.set_xlim(-0.58, 3.62)
    ax_mem.set_ylim(0, 16.8)
    ax_mem.set_yticks([0, 4, 8, 12, 16])
    ax_mem.set_ylabel("Baseline Comm HBM (GiB)")
    ax_mem.set_title("(a) HBM Freed vs. Pinned in Sleep", fontweight="bold", pad=6)
    ax_mem.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_mem.spines["top"].set_visible(False)
    ax_mem.spines["right"].set_visible(False)

    # --------------------------------------------------------------------------
    # Panel (b): Total Switch Latency (s, Log Scale) + Speedup Badges
    # --------------------------------------------------------------------------
    up_tot_s, vc_tot_s = [], []
    for gid, _ in group_order:
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        up_tot_s.append(float(up["total_ms"]) / 1000.0)
        vc_tot_s.append(float(vc["total_ms"]) / 1000.0)

    ax_lat.set_yscale("log")

    vc_top_labels = [
        "1.63s\n(57.5×↓)",
        "2.64s\n(2.5×↓)",
        "147ms\n(100%)",
        "1.47s\n(14.8×↓)",
    ]
    for idx in range(len(x)):
        if idx == 2:
            ax_lat.scatter(
                [x[idx] - off], [0.065],
                marker="X", s=68, color=C_LEAK_EDGE, edgecolor="white", linewidth=0.6, zorder=5,
            )
            ax_lat.text(
                x[idx] - off, 0.105, "Unsupp.\n(0% Freed)",
                ha="center", va="bottom", rotation=90,
                fontsize=8.8, color=C_LEAK_EDGE, fontweight="bold",
            )
        else:
            ax_lat.bar(
                x[idx] - off, up_tot_s[idx], width=bar_w,
                color=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, linewidth=0.9, zorder=3,
            )
            ax_lat.text(
                x[idx] - off, up_tot_s[idx] * 1.18, f"{up_tot_s[idx]:.1f}s",
                ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_UPSTREAM_DARK,
            )

        ax_lat.bar(
            x[idx] + off, vc_tot_s[idx], width=bar_w,
            color=C_VCOMM, edgecolor=C_VCOMM_DARK, linewidth=0.9, zorder=3,
        )
        ax_lat.text(
            x[idx] + 0.02, vc_tot_s[idx] * 1.20, vc_top_labels[idx],
            ha="left", va="bottom", fontsize=9.0, fontweight="bold", color=C_VCOMM_DARK,
        )

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_lat.set_xlim(-0.58, 3.80)
    ax_lat.set_ylim(0.035, 310.0)
    ax_lat.set_yticks([0.1, 1.0, 10.0, 100.0])
    ax_lat.set_yticklabels(["0.1", "1", "10", "100"])
    ax_lat.set_ylabel("Switch Time (s, log)")
    ax_lat.set_title("(b) Suspend + Resume Latency", fontweight="bold", pad=6)
    ax_lat.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_lat.spines["top"].set_visible(False)
    ax_lat.spines["right"].set_visible(False)

    # --------------------------------------------------------------------------
    # Panel (c): Effective Offload Bandwidth (GiB/s/GPU)
    # --------------------------------------------------------------------------
    up_bw, vc_bw = [], []
    for gid, _ in group_order:
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        u_b = (float(up["reclaimed_mb"]) / 1024.0) / (float(up["total_ms"]) / 1000.0)
        v_b = (float(vc["reclaimed_mb"]) / 1024.0) / (float(vc["total_ms"]) / 1000.0)
        up_bw.append(u_b)
        vc_bw.append(v_b)

    ax_bw.bar(
        x - off, up_bw, width=bar_w,
        color=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, linewidth=0.9, zorder=3,
    )
    ax_bw.bar(
        x + off, vc_bw, width=bar_w,
        color=C_VCOMM, edgecolor=C_VCOMM_DARK, linewidth=0.9, zorder=3,
    )

    bw_notes = ["6.5\n(48.9×)", "1.4\n(13.4×)", "27.2\nGiB/s", "5.1\n(40.3×)"]
    for idx in range(len(x)):
        ax_bw.text(
            x[idx] - off - 0.02, up_bw[idx] + 0.65, f"{up_bw[idx]:.2f}",
            ha="center", va="bottom", fontsize=9.0, color=C_UPSTREAM_DARK, fontweight="bold",
        )
        ax_bw.text(
            x[idx] + off + 0.05, vc_bw[idx] + 0.75, bw_notes[idx],
            ha="center", va="bottom", fontsize=9.3, color=C_VCOMM_DARK, fontweight="bold",
        )

    ax_bw.set_xticks(x)
    ax_bw.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_bw.set_xlim(-0.58, 3.66)
    ax_bw.set_ylim(0, 36.0)
    ax_bw.set_yticks([0, 10, 20, 30])
    ax_bw.set_ylabel("Eff. BW (GiB/s/GPU)")
    ax_bw.set_title("(c) Effective Offload Bandwidth", fontweight="bold", pad=6)
    ax_bw.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_bw.spines["top"].set_visible(False)
    ax_bw.spines["right"].set_visible(False)

    # Shared Top Legend — moved slightly lower to sit snugly above subplot titles
    legend_handles = [
        mpatches.Patch(facecolor=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, lw=0.9, label="Upstream NCCL 2.32.7 (Offloaded)"),
        mpatches.Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.9, label="VComm: Offloaded on Sleep"),
        mpatches.Patch(facecolor=C_VCOMM_LIGHT, edgecolor=C_VCOMM_DARK, lw=0.9, label="VComm: Saved Upfront (Opt 1)"),
        mpatches.Patch(facecolor=C_LEAK, edgecolor=C_LEAK_EDGE, lw=0.9, hatch="///", label="Pinned / Leaked in Sleep"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.952),
        ncol=4,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        columnspacing=1.15,
        handlelength=1.6,
        borderpad=0.34,
        fontsize=10.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem in ("fig_upstream_vs_vcomm_2n16g", "fig_amem_vs_vcomm_2n16g"):
        pdf_p = OUT_DIR / f"{stem}.pdf"
        png_p = OUT_DIR / f"{stem}.png"
        fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
        print(f"[OK] Saved -> {pdf_p}")
        print(f"[OK] Saved -> {png_p}")
    plt.close(fig)
    configure_paper_style()


# ==============================================================================
# Figure 2: Full 16-GPU Data-Plane Parity (1-512 MB NCCL + DeepEP V1 + Switch)
# ==============================================================================
def plot_fig2_dataplane_and_switch() -> None:
    configure_paper_style()
    with open(JSON_DATAPLANE, "r", encoding="utf-8") as f:
        data = json.load(f)

    nccl_rows = data["nccl_allreduce"]
    nccl_labels = [f"{int(r['size_mb'])}" for r in nccl_rows]
    nccl_nat_bw = [nccl_busbw_gbps(r["size_mb"], min(r["native_trials_ms"]), 16) for r in nccl_rows]
    nccl_vc_bw = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_steady_trials_ms"]), 16) for r in nccl_rows]
    nccl_pr_bw = [nccl_busbw_gbps(r["size_mb"], min(r["vcomm_post_resume_trials_ms"]), 16) for r in nccl_rows]

    ep_rows = data["deepep_disp_comb"]
    ep_labels = [f"{r['tokens']}\n({r['payload_mb']}MB)" for r in ep_rows]
    ep_nat_ms = [min(r["native_disp_trials_ms"]) + min(r["native_comb_trials_ms"]) for r in ep_rows]
    ep_vc_ms = [min(r["vcomm_steady_disp_trials_ms"]) + min(r["vcomm_steady_comb_trials_ms"]) for r in ep_rows]
    ep_pr_ms = [min(r["vcomm_post_resume_disp_trials_ms"]) + min(r["vcomm_post_resume_comb_trials_ms"]) for r in ep_rows]

    fig, (ax_nccl, ax_ep, ax_sw) = plt.subplots(
        1, 3,
        figsize=(11.6, 3.55),
        dpi=300,
        gridspec_kw={"width_ratios": [1.14, 1.04, 0.96], "wspace": 0.29},
    )
    fig.subplots_adjust(top=0.79, bottom=0.18, left=0.06, right=0.985)

    # Panel (a): Full 1-512 MB NCCL AllReduce BusBW
    x_n = np.arange(len(nccl_labels))
    ax_nccl.plot(
        x_n, nccl_pr_bw, color=C_POSTRES, linestyle="-.", linewidth=2.1,
        marker="^", markersize=5.8, markerfacecolor=C_POSTRES,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3,
    )
    ax_nccl.plot(
        x_n, nccl_nat_bw, color=C_UPSTREAM, linestyle="--", linewidth=2.2,
        marker="s", markersize=6.3, markerfacecolor="white",
        markeredgecolor=C_UPSTREAM, markeredgewidth=1.65, zorder=4,
    )
    ax_nccl.plot(
        x_n, nccl_vc_bw, color=C_VCOMM, linestyle="-", linewidth=2.3,
        marker="o", markersize=5.5, markerfacecolor=C_VCOMM,
        markeredgecolor="white", markeredgewidth=0.6, zorder=5,
    )

    ax_nccl.text(
        4.05, nccl_vc_bw[-1] + 12, f"{nccl_vc_bw[-1]:.1f} GB/s",
        ha="right", va="bottom", fontsize=8.8, fontweight="bold", color=C_VCOMM_DARK,
    )
    ax_nccl.text(
        4.05, nccl_pr_bw[-1] - 14, f"{nccl_pr_bw[-1]:.1f}",
        ha="right", va="top", fontsize=8.6, fontweight="bold", color=C_POSTRES_DARK,
    )
    ax_nccl.text(
        0.04, 0.94,
        "8–512 MB Steady:\n408.2 vs 405.7 GB/s\n(1.00–1.02× parity)",
        transform=ax_nccl.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.85),
    )

    ax_nccl.set_xticks(x_n)
    ax_nccl.set_xticklabels(nccl_labels)
    ax_nccl.set_xlim(-0.30, 4.30)
    ax_nccl.set_ylim(0, 465)
    ax_nccl.set_yticks([0, 100, 200, 300, 400])
    ax_nccl.set_xlabel("Message Size (MB)")
    ax_nccl.set_ylabel("AllReduce BusBW (GB/s)")
    ax_nccl.set_title("(a) 16-GPU NCCL AllReduce (1–512 MB)", fontweight="bold", pad=7)
    ax_nccl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_nccl.spines["top"].set_visible(False)
    ax_nccl.spines["right"].set_visible(False)

    # Panel (b): DeepEP V1 Hybrid Dispatch + Combine
    x_e = np.arange(len(ep_labels))
    bw = 0.255
    ax_ep.bar(x_e - bw, ep_nat_ms, width=bw, color=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, lw=0.8, zorder=3)
    ax_ep.bar(x_e, ep_vc_ms, width=bw, color=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.8, zorder=3)
    ax_ep.bar(x_e + bw, ep_pr_ms, width=bw, color=C_POSTRES, edgecolor=C_POSTRES_DARK, lw=0.8, zorder=3)

    for idx in range(len(x_e)):
        top_h = max(ep_nat_ms[idx], ep_vc_ms[idx], ep_pr_ms[idx])
        st_pct = (ep_vc_ms[idx] / ep_nat_ms[idx] - 1.0) * 100.0
        pr_pct = (ep_pr_ms[idx] / ep_nat_ms[idx] - 1.0) * 100.0
        lbl = f"Steady: {st_pct:+.1f}%" if idx == 0 else f"Post-Res: {pr_pct:+.1f}%"
        ax_ep.text(
            x_e[idx], top_h + 0.75, lbl,
            ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=C_VCOMM_DARK,
        )

    ax_ep.text(
        0.04, 0.94,
        "2k–4k Post-Resume:\n10.13 vs 10.58 ms (−4.2%)\n20.14 vs 19.90 ms (+1.2%)",
        transform=ax_ep.transAxes, ha="left", va="top",
        fontsize=8.2, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.85),
    )

    ax_ep.set_xticks(x_e)
    ax_ep.set_xticklabels(ep_labels)
    ax_ep.set_xlim(-0.52, 2.52)
    ax_ep.set_ylim(0, 26.5)
    ax_ep.set_xlabel("Tokens / Rank (Payload)")
    ax_ep.set_ylabel("Dispatch + Combine (ms)")
    ax_ep.set_title("(b) 16-GPU DeepEP V1 Hybrid", fontweight="bold", pad=7)
    ax_ep.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_ep.spines["top"].set_visible(False)
    ax_ep.spines["right"].set_visible(False)

    # Panel (c): Dual-Stack Offload/Onload & HBM Reclamation in Real PyTorch+DeepEP Run
    stages = ["Offload\n(641 ms)", "Onload\n(1,550 ms)"]
    nccl_part = [117.18, 85.65]
    ep_part = [511.61, 1463.38]
    xs = np.arange(2)
    ax_sw.bar(xs, nccl_part, width=0.44, color="#2E86C1", edgecolor="#1B4F72", lw=0.85, zorder=3, label="NCCL PG")
    ax_sw.bar(xs, ep_part, bottom=nccl_part, width=0.44, color="#48C9B0", edgecolor="#117864", lw=0.85, zorder=3, label="DeepEP V1")

    ax_sw.text(0, 117.18 + 511.61 + 50, "NCCL: 117ms\nDeepEP: 512ms", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#1B4F72")
    ax_sw.text(1.03, 85.65 + 1463.38 + 50, "NCCL: 86ms\nDeepEP: 1,463ms", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color="#117864")

    ax_sw.text(
        0.03, 0.96,
        "Reclaimed:\n3.37 GiB/GPU (82.4%)\n53.9 GiB Cluster\nVA & RKey Invariant",
        transform=ax_sw.transAxes, ha="left", va="top",
        fontsize=7.9, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.8),
    )
    ax_sw.legend(loc="upper left", bbox_to_anchor=(0.02, 0.62), frameon=True, facecolor="white", edgecolor="#D5DBDB", fontsize=8.2)
    ax_sw.set_xticks(xs)
    ax_sw.set_xticklabels(stages)
    ax_sw.set_xlim(-0.55, 1.58)
    ax_sw.set_ylim(0, 2380)
    ax_sw.set_ylabel("Switch Breakdown (ms)")
    ax_sw.set_title("(c) Dual-Stack Switch Breakdown", fontweight="bold", pad=7)
    ax_sw.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_sw.spines["top"].set_visible(False)
    ax_sw.spines["right"].set_visible(False)

    shared_handles = [
        Line2D(
            [0], [0], color=C_UPSTREAM, linestyle="--", lw=2.1,
            marker="s", markersize=6.0, markerfacecolor="white",
            markeredgecolor=C_UPSTREAM, markeredgewidth=1.6,
            label="Native (Upstream NCCL 2.32.7 + Native DeepEP V1)",
        ),
        Line2D(
            [0], [0], color=C_VCOMM, linestyle="-", lw=2.2,
            marker="o", markersize=5.5, markerfacecolor=C_VCOMM,
            markeredgecolor="white", markeredgewidth=0.5,
            label="VComm (Steady-State)",
        ),
        Line2D(
            [0], [0], color=C_POSTRES, linestyle="-.", lw=2.0,
            marker="^", markersize=5.8, markerfacecolor=C_POSTRES,
            markeredgecolor="white", markeredgewidth=0.5,
            label="VComm (Post-Resume)",
        ),
    ]
    fig.legend(
        handles=shared_handles,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.985),
        ncol=3,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        columnspacing=1.2,
        handlelength=1.8,
        borderpad=0.36,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / "fig_dataplane_full_16gpu.pdf"
    png_p = OUT_DIR / "fig_dataplane_full_16gpu.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_p}")
    print(f"[OK] Saved -> {png_p}")


# ==============================================================================
# Figure 3: ConnectX-7 Hardware Primitives & KLM UMR Stitching (2x8 H20)
# ==============================================================================
def plot_fig3_sec6_hardware() -> None:
    configure_paper_style()

    frags, cap_labels, umr_us, bw_gbs = [], [], [], []
    with open(CSV_SEC6, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r["check_id"].strip()
            if cid.startswith("C3_"):
                n_f = int(cid.replace("C3_", "").replace("frags", ""))
                frags.append(n_f)
                mb = n_f * 2
                cap_labels.append(f"{n_f}\n({mb}M)" if mb < 1024 else f"{n_f}\n({mb//1024}G)")
                kv = dict(item.split("=") for item in r["measured_metric"].split("_") if "=" in item)
                umr_us.append(float(kv["rebind" if "rebind" in kv else "us"]))
                bw_gbs.append(float(kv["gbs"]))

    # Exact parse of `umr_rebind_us=4.81_bw_gbs=19.22_bit_err=0`
    frags, cap_labels, umr_us, bw_gbs = [], [], [], []
    with open(CSV_SEC6, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cid = r["check_id"].strip()
            if cid.startswith("C3_"):
                n_f = int(cid.replace("C3_", "").replace("frags", ""))
                frags.append(n_f)
                mb = n_f * 2
                cap_labels.append(f"{n_f}\n({mb}MiB)" if mb < 1024 else f"{n_f}\n({mb//1024}GiB)")
                m = r["measured_metric"]
                u_val = float(m.split("umr_rebind_us=")[1].split("_")[0])
                b_val = float(m.split("bw_gbs=")[1].split("_")[0])
                umr_us.append(u_val)
                bw_gbs.append(b_val)

    x = np.arange(len(frags))
    fig, (ax_u, ax_b) = plt.subplots(
        1, 2,
        figsize=(8.2, 3.25),
        dpi=300,
        gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.28},
    )
    fig.subplots_adjust(top=0.84, bottom=0.20, left=0.085, right=0.98)

    # Panel (a): O(1) Microsecond KLM UMR Page-Table Rebind
    ax_u.bar(x, umr_us, width=0.46, color=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.9, zorder=3)
    for idx, val in enumerate(umr_us):
        ax_u.text(x[idx], val + 0.22, f"{val:.2f} µs", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=C_VCOMM_DARK)

    ax_u.axhline(np.mean(umr_us), color=C_VCOMM_DARK, linestyle="--", linewidth=1.0, alpha=0.65, zorder=2)
    ax_u.text(
        0.04, 0.93,
        "1,024× Fragment Scaling:\nConstant 3.26–5.45 µs\nRKey 0x40000000 Invariant",
        transform=ax_u.transAxes, ha="left", va="top",
        fontsize=8.3, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.85),
    )

    ax_u.set_xticks(x)
    ax_u.set_xticklabels(cap_labels)
    ax_u.set_ylim(0, 8.6)
    ax_u.set_xlabel("2 MiB Physical Fragments (Total Stitched Size)")
    ax_u.set_ylabel("KLM UMR Rebind Latency (µs)")
    ax_u.set_title("(a) O(1) Hardware KLM UMR Rebind", fontweight="bold", pad=7)
    ax_u.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_u.spines["top"].set_visible(False)
    ax_u.spines["right"].set_visible(False)

    # Panel (b): Stitched Single-Rail GPUDirect RDMA Write Line-Rate BW
    ax_b.plot(
        x, bw_gbs, color=C_UPSTREAM, linestyle="-", linewidth=2.3,
        marker="o", markersize=6.5, markerfacecolor=C_UPSTREAM,
        markeredgecolor="white", markeredgewidth=0.7, zorder=4,
    )
    ax_b.axhline(25.0, color=C_SLATE, linestyle=":", linewidth=1.1, zorder=2)
    ax_b.text(4.15, 25.55, "200GbE Line Rate (25 GB/s)", ha="right", va="bottom", fontsize=8.1, color=C_SLATE, style="italic")

    for idx, val in enumerate(bw_gbs):
        ax_b.text(x[idx], val - 1.35, f"{val:.2f}", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C_UPSTREAM_DARK)

    ax_b.text(
        0.04, 0.42,
        "C2 Local_Inv Hardware Fence:\n• Fence + Dereg: 677.6 µs\n• Fault Injection: 100/100 Blocked\n• Cross-Boundary Bit Error: 0",
        transform=ax_b.transAxes, ha="left", va="top",
        fontsize=8.1, fontweight="bold", color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#EBF5FB", edgecolor="#2E86C1", linewidth=0.85),
    )

    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cap_labels)
    ax_b.set_xlim(-0.38, 4.38)
    ax_b.set_ylim(0, 29.8)
    ax_b.set_xlabel("2 MiB Physical Fragments (Total Stitched Size)")
    ax_b.set_ylabel("Single-Rail GDRDMA Write (GB/s)")
    ax_b.set_title("(b) Stitched GDRDMA Bandwidth", fontweight="bold", pad=7)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / "fig_sec6_klm_umr_16gpu.pdf"
    png_p = OUT_DIR / "fig_sec6_klm_umr_16gpu.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[OK] Saved -> {pdf_p}")
    print(f"[OK] Saved -> {png_p}")


if __name__ == "__main__":
    plot_fig1_4groups_comparison()
    plot_fig2_dataplane_and_switch()
    plot_fig3_sec6_hardware()
