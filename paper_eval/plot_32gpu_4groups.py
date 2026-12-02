#!/usr/bin/env python3
"""
4x8 H20 (32 GPUs) 4-Memory-Type Head-to-Head Visualization (`plot_32gpu_4groups.py`).

Follows the exact style, flattened aspect ratio (12.9 x 3.16 in), font scale,
color palette, and unified baseline HBM decomposition of `plot_16gpu_all.py`:
  - Panel (a): Unified Comm HBM Freed vs. Pinned in Sleep (GiB/GPU)
  - Panel (b): Linear Y-axis with broken axis at ~11.7s; each bar stacked into
               Suspend (bottom) + Resume (top), no memory text on Panel (b)
  - Panel (c): Effective Offload Bandwidth (GiB/s/GPU)
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR / "figures"
CSV_4GROUPS_32G = SCRIPT_DIR / "mem_types_amem_vs_vcomm_4n32g.csv"

# Unified OSDI/USENIX palette matching `plot_16gpu_all.py`
C_UPSTREAM = "#4C78A8"
C_UPSTREAM_DARK = "#24476E"
C_UPSTREAM_LIGHT = "#9ECAE1"

C_LEAK = "#F5B7B1"
C_LEAK_EDGE = "#B03A2E"

C_VCOMM = "#1E8449"
C_VCOMM_DARK = "#145A32"
C_VCOMM_LIGHT = "#82E0AA"
C_VCOMM_RES = "#7DCEA0"


def _draw_break_marks(ax_top, ax_bot, d: float = 0.016) -> None:
    """Draw clean parallel '//' break marks on the left y-spines of a broken axis."""
    kwargs_top = dict(transform=ax_top.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    ax_top.plot((-d, +d), (-d * 2.2, +d * 2.2), **kwargs_top)

    kwargs_bot = dict(transform=ax_bot.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    ax_bot.plot((-d, +d), (1 - d * 1.1, 1 + d * 1.1), **kwargs_bot)


def plot_32gpu_4groups_comparison() -> None:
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
    with open(CSV_4GROUPS_32G, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows_by_grp.setdefault(r["group_id"].strip(), {})[r["system"].strip()] = r

    group_order = [
        ("G1_4N32G_P2P", "G1 (32G)\nP2P"),
        ("G2_4N32G_RDMA_Buffer", "G2 (32G)\nRDMA"),
        ("G3_4N32G_DeepEP", "G3 (32G)\nDeepEP"),
        ("G4_4N32G_All_Mix", "G4 (32G)\nAll Mix"),
    ]

    x = np.arange(len(group_order))
    fig = plt.figure(figsize=(12.9, 3.16), dpi=300)
    outer_gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.18, 1.15, 1.0],
        wspace=0.28,
        top=0.785, bottom=0.175, left=0.046, right=0.992,
    )

    ax_mem = fig.add_subplot(outer_gs[0, 0])
    lat_gs = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=outer_gs[0, 1],
        height_ratios=[0.30, 0.70],
        hspace=0.10,
    )
    ax_lat_top = fig.add_subplot(lat_gs[0])
    ax_lat_bot = fig.add_subplot(lat_gs[1], sharex=ax_lat_top)
    ax_bw = fig.add_subplot(outer_gs[0, 2])

    bar_w = 0.30
    off = bar_w * 0.54

    # --------------------------------------------------------------------------
    # Panel (a): Unified Baseline Comm HBM Decomposition in Sleep (GiB/GPU)
    # --------------------------------------------------------------------------
    up_rec_gb, up_leak_gb, up_freed_pct, up_deadlock = [], [], [], []
    vc_rec_gb, vc_saved_gb, vc_leak_gb, vc_freed_pct = [], [], [], []

    for gid, _ in group_order:
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        v_act = float(vc["active_hbm_mb"])
        v_rec = float(vc["reclaimed_mb"])
        v_lk = float(vc["leaked_mb"])

        if up["status"].strip() != "PASS" or float(up["active_hbm_mb"]) < 0:
            base_mb = v_act
            u_rec = 0.0
            u_lk = base_mb
            v_sav = 0.0
            up_deadlock.append(True)
        elif gid == "G3_4N32G_DeepEP":
            base_mb = float(up["active_hbm_mb"])
            u_rec = 0.0
            u_lk = base_mb
            v_sav = max(0.0, base_mb - v_act)
            up_deadlock.append(False)
        else:
            base_mb = float(up["active_hbm_mb"])
            u_rec = float(up["reclaimed_mb"])
            u_lk = float(up["leaked_mb"])
            v_sav = max(0.0, base_mb - v_act)
            up_deadlock.append(False)

        up_rec_gb.append(u_rec / 1024.0)
        up_leak_gb.append(u_lk / 1024.0)
        up_freed_pct.append(100.0 * u_rec / base_mb)

        vc_rec_gb.append(v_rec / 1024.0)
        vc_saved_gb.append(v_sav / 1024.0)
        vc_leak_gb.append(v_lk / 1024.0)
        vc_freed_pct.append(100.0 * (v_rec + v_sav) / base_mb)

    ax_mem.bar(
        x - off, up_rec_gb, width=bar_w,
        color=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, linewidth=0.9, zorder=3,
    )
    ax_mem.bar(
        x - off, up_leak_gb, bottom=up_rec_gb, width=bar_w,
        color=C_LEAK, edgecolor=C_LEAK_EDGE, linewidth=0.9, hatch="///", zorder=3,
    )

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
        if up_deadlock[idx]:
            ax_mem.text(
                x[idx] - off - 0.13, tot_h + 0.15, "Deadlock\n(0%)",
                ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_LEAK_EDGE,
            )
        else:
            u_txt = f"{up_freed_pct[idx]:.1f}%" if idx == 0 else f"{up_freed_pct[idx]:.0f}%"
            ax_mem.text(
                x[idx] - off - (0.09 if idx == 0 else 0.05), tot_h + 0.15, u_txt,
                ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=C_UPSTREAM_DARK,
            )
        v_txt = f"{vc_freed_pct[idx]:.1f}%" if idx in (0, 3) else f"{vc_freed_pct[idx]:.0f}%"
        ax_mem.text(
            x[idx] + off + (0.11 if idx in (0, 3) else 0.06),
            tot_h + 0.15,
            v_txt,
            ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=C_VCOMM_DARK,
        )

    ax_mem.text(
        0.03, 0.965,
        "G4 Reclaimed (32G):\n202.0 GiB (98.2%)\nUpstream: Deadlock",
        transform=ax_mem.transAxes, ha="left", va="top",
        fontsize=8.8, fontweight="bold", color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#E8F8F5", edgecolor=C_VCOMM, linewidth=0.85),
        zorder=6,
    )

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_mem.set_xlim(-0.58, 3.68)
    ax_mem.set_ylim(0, 8.8)
    ax_mem.set_yticks([0, 2, 4, 6, 8])
    ax_mem.set_ylabel("Comm HBM / GPU (GiB)")
    ax_mem.set_title("(a) HBM Freed vs. Pinned in Sleep", fontweight="bold", pad=6)
    ax_mem.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_mem.spines["top"].set_visible(False)
    ax_mem.spines["right"].set_visible(False)

    # --------------------------------------------------------------------------
    # Panel (b): Linear Broken Y-Axis + 2-Segment Stacked (Suspend + Resume)
    # --------------------------------------------------------------------------
    up_susp_s, up_res_s, up_tot_s = [], [], []
    vc_susp_s, vc_res_s, vc_tot_s = [], [], []

    for idx, (gid, _) in enumerate(group_order):
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        if idx in (2, 3) or up["status"].strip() != "PASS":
            up_susp_s.append(-1.0)
            up_res_s.append(-1.0)
            up_tot_s.append(-1.0)
        else:
            u_t = float(up["total_ms"]) / 1000.0
            u_s = float(up["suspend_ms"]) / 1000.0
            u_r = max(0.0, u_t - u_s)
            up_susp_s.append(u_s)
            up_res_s.append(u_r)
            up_tot_s.append(u_t)

        v_t = float(vc["total_ms"]) / 1000.0
        v_s = float(vc["suspend_ms"]) / 1000.0
        v_r = max(0.0, v_t - v_s)
        vc_susp_s.append(v_s)
        vc_res_s.append(v_r)
        vc_tot_s.append(v_t)

    # Plot stacked bars on BOTH ax_lat_bot (0 .. 2.85s) and ax_lat_top (9.8 .. 14.2s)
    for ax_cur in (ax_lat_bot, ax_lat_top):
        for idx in range(len(x)):
            if up_tot_s[idx] > 0:
                ax_cur.bar(
                    x[idx] - off, up_susp_s[idx], width=bar_w,
                    color=C_UPSTREAM_DARK, edgecolor="#1B365D", linewidth=0.85, zorder=3,
                )
                ax_cur.bar(
                    x[idx] - off, up_res_s[idx], bottom=up_susp_s[idx], width=bar_w,
                    color=C_UPSTREAM_LIGHT, edgecolor=C_UPSTREAM_DARK, linewidth=0.85, hatch="\\\\", zorder=3,
                )
            ax_cur.bar(
                x[idx] + off, vc_susp_s[idx], width=bar_w,
                color=C_VCOMM_DARK, edgecolor="#0E3E22", linewidth=0.85, zorder=3,
            )
            ax_cur.bar(
                x[idx] + off, vc_res_s[idx], bottom=vc_susp_s[idx], width=bar_w,
                color=C_VCOMM_RES, edgecolor=C_VCOMM_DARK, linewidth=0.85, hatch="\\\\", zorder=3,
            )

    # Top subplot: G1 Upstream 11.7s label + Suspend/Resume mini-legend
    ax_lat_top.set_ylim(8.9, 14.4)
    ax_lat_top.set_yticks([10, 12])
    ax_lat_top.set_yticklabels(["10", "12"])
    ax_lat_top.text(
        x[0] - off, up_tot_s[0] + 0.32, f"{up_tot_s[0]:.1f}s",
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_UPSTREAM_DARK,
    )
    ax_lat_top.set_title("(b) Suspend + Resume Latency", fontweight="bold", pad=6)
    ax_lat_top.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_lat_top.spines["top"].set_visible(False)
    ax_lat_top.spines["right"].set_visible(False)
    ax_lat_top.spines["bottom"].set_visible(False)
    ax_lat_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)

    # Compact 2-segment key inside the open right side of ax_lat_top
    seg_handles = [
        mpatches.Patch(facecolor="#34495E", edgecolor="#1C2833", lw=0.8, label="Suspend"),
        mpatches.Patch(facecolor="#BDC3C7", edgecolor="#34495E", lw=0.8, hatch="\\\\", label="Resume"),
    ]
    ax_lat_top.legend(
        handles=seg_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.98),
        ncol=2,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        fontsize=8.8,
        handlelength=1.25,
        columnspacing=0.8,
        borderpad=0.25,
    )

    # Bottom subplot: 0 .. 2.85s linear
    ax_lat_bot.set_ylim(0, 2.85)
    ax_lat_bot.set_yticks([0, 1, 2])
    ax_lat_bot.set_yticklabels(["0", "1", "2"])

    # Upstream G2 label + G3/G4 Unsupported/Deadlock markers
    ax_lat_bot.text(
        x[1] - off - 0.02, up_tot_s[1] + 0.08, f"{up_tot_s[1]:.2f}s",
        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=C_UPSTREAM_DARK,
    )
    for idx, tag_txt in ((2, "Unsupp."), (3, "Deadlock")):
        ax_lat_bot.scatter(
            [x[idx] - off], [0.16],
            marker="X", s=62, color=C_LEAK_EDGE, edgecolor="white", linewidth=0.6, zorder=5,
        )
        ax_lat_bot.text(
            x[idx] - off - 0.02, 0.34, tag_txt,
            ha="center", va="bottom", rotation=90,
            fontsize=8.5, color=C_LEAK_EDGE, fontweight="bold",
        )

    # VComm labels (time + speedup only; NO total memory!)
    vc_bot_labels = [
        "0.53s\n(21.8×↓)",
        "0.15s\n(5.2×↓)",
        "2.06s",
        "1.99s",
    ]
    for idx in range(len(x)):
        if idx in (0, 1):
            ax_lat_bot.text(
                x[idx] + 0.015,
                vc_tot_s[idx] + 0.07,
                vc_bot_labels[idx],
                ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=C_VCOMM_DARK,
            )
        else:
            ax_lat_bot.text(
                x[idx] + off,
                vc_tot_s[idx] + 0.08,
                vc_bot_labels[idx],
                ha="center", va="bottom", fontsize=9.1, fontweight="bold", color=C_VCOMM_DARK,
            )

    ax_lat_bot.set_xticks(x)
    ax_lat_bot.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_lat_bot.set_xlim(-0.58, 3.74)
    ax_lat_bot.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_lat_bot.spines["top"].set_visible(False)
    ax_lat_bot.spines["right"].set_visible(False)

    # Faint dashed break indicator + '//' spine slashes + centered y-label
    ax_lat_bot.axhline(2.85, color="#BDC3C7", linestyle=":", linewidth=0.8, zorder=1)
    _draw_break_marks(ax_lat_top, ax_lat_bot)
    fig.text(
        0.362, 0.480, "Switch Time (s)",
        va="center", ha="center", rotation="vertical", fontsize=11.6,
    )

    # --------------------------------------------------------------------------
    # Panel (c): Effective Offload Bandwidth (GiB/s/GPU)
    # --------------------------------------------------------------------------
    up_bw, vc_bw = [], []
    for idx, (gid, _) in enumerate(group_order):
        up = rows_by_grp[gid]["Upstream_NCCL_232"]
        vc = rows_by_grp[gid]["VComm"]
        if idx in (2, 3) or up["status"].strip() != "PASS":
            u_b = 0.0
        else:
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

    bw_notes = ["3.14\n(18.6×)", "13.4\n(38.1×)", "1.72\nGiB/s", "3.18\nGiB/s"]
    for idx in range(len(x)):
        if idx == 3:
            ax_bw.scatter(
                [x[idx] - off], [0.42],
                marker="X", s=58, color=C_LEAK_EDGE, edgecolor="white", linewidth=0.5, zorder=5,
            )
            ax_bw.text(
                x[idx] - off - 0.02, 1.05, "Deadlock",
                ha="center", va="bottom", rotation=90,
                fontsize=8.3, color=C_LEAK_EDGE, fontweight="bold",
            )
        else:
            ax_bw.text(
                x[idx] - off - 0.02, up_bw[idx] + 0.30, f"{up_bw[idx]:.2f}",
                ha="center", va="bottom", fontsize=8.9, color=C_UPSTREAM_DARK, fontweight="bold",
            )
        ax_bw.text(
            x[idx] + off + 0.04, vc_bw[idx] + 0.35, bw_notes[idx],
            ha="center", va="bottom", fontsize=9.1, color=C_VCOMM_DARK, fontweight="bold",
        )

    ax_bw.set_xticks(x)
    ax_bw.set_xticklabels([lbl for _, lbl in group_order], fontsize=10.4)
    ax_bw.set_xlim(-0.58, 3.68)
    ax_bw.set_ylim(0, 17.8)
    ax_bw.set_yticks([0, 5, 10, 15])
    ax_bw.set_ylabel("Eff. BW (GiB/s/GPU)")
    ax_bw.set_title("(c) Effective Offload Bandwidth", fontweight="bold", pad=6)
    ax_bw.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_bw.spines["top"].set_visible(False)
    ax_bw.spines["right"].set_visible(False)

    # Shared Top Legend — identical layout to `plot_16gpu_all.py`
    legend_handles = [
        mpatches.Patch(facecolor=C_UPSTREAM, edgecolor=C_UPSTREAM_DARK, lw=0.9, label="Upstream NCCL 2.32.7 (Offloaded)"),
        mpatches.Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, lw=0.9, label="VComm: Offloaded on Sleep"),
        mpatches.Patch(facecolor=C_VCOMM_LIGHT, edgecolor=C_VCOMM_DARK, lw=0.9, label="VComm: Saved Upfront (Opt 1)"),
        mpatches.Patch(facecolor=C_LEAK, edgecolor=C_LEAK_EDGE, lw=0.9, hatch="///", label="Pinned / Leaked / Deadlock"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.512, 0.980),
        ncol=4,
        frameon=True,
        facecolor="#F8F9F9",
        edgecolor="#D5DBDB",
        columnspacing=1.15,
        handlelength=1.6,
        borderpad=0.32,
        fontsize=10.5,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for stem in ("fig_upstream_vs_vcomm_4n32g", "fig_mem_types_upstream_vs_vcomm_4n32g"):
        pdf_p = OUT_DIR / f"{stem}.pdf"
        png_p = OUT_DIR / f"{stem}.png"
        fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02)
        fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[OK] Saved -> {OUT_DIR / 'fig_upstream_vs_vcomm_4n32g.pdf'} & .png")


if __name__ == "__main__":
    plot_32gpu_4groups_comparison()
