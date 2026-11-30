#!/usr/bin/env python3
"""
Plot 32-GPU H20 (K=1) Resume Latency Breakdown: Upstream NCCL v2.32.7 vs. VComm (Ours).

Supports loading real measured VComm breakdown data directly from:
  --vcomm-csv  results/vcomm_k1_resume_breakdown.csv
  --vcomm-meta results/vcomm_k1_resume_meta.json

When `--vcomm-csv` is supplied, placeholder watermarks are automatically disabled and
all speedup numbers, axis limits, and callouts adapt dynamically to the real measurements.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import ConnectionPatch
import numpy as np


STAGE_META = [
    ("R1",   "Stage 1: Local VMM + Restore / MR",  "#4C78A8", None),
    ("R2_3", "Stage 2+3: Meta / Handle Exchange",  "#72B7B2", None),
    ("R4a",  "Stage 4a: UDS GetFd / Export RPC",   "#F58518", None),
    ("R4b",  "Stage 4b: Peer cuMemImport + Map",   "#D9383A", None),
    ("R5",   "Stage 5: Final Barrier (Straggler)", "#F4A5A5", "///"),
]

# Real 32-GPU H20 Upstream NCCL v2.32.7 baseline (m2_1_k1_resume_breakdown.csv)
UPSTREAM_DEFAULT: Dict[str, float] = {
    "R1": 262.35,
    "R2_3": 64.83,
    "R4a": 307.55,
    "R4b": 5020.35,
    "R5": 1972.17,
}
UPSTREAM_STATS_DEFAULT = {
    "calls_per_rank": 57,
    "gpus_per_node": 8,
    "avg_ms": 88.08,
    "max_ms": 292.10,
    "reclaim_pct": 29.9,
}

# Fallback projected placeholders (used only if --vcomm-csv is NOT supplied)
VCOMM_PLACEHOLDER: Dict[str, float] = {
    "R1": 18.50,
    "R2_3": 3.20,
    "R4a": 14.80,
    "R4b": 118.40,
    "R5": 29.60,
}
VCOMM_STATS_PLACEHOLDER = {
    "calls_per_rank": 7,
    "gpus_per_node": 8,
    "avg_ms": 16.91,
    "max_ms": 24.50,
    "reclaim_pct": 91.2,
}


def load_breakdown_csv(csv_path: Path, default_data: Dict[str, float], default_stats: Dict[str, float]):
    data = dict(default_data)
    stats = dict(default_stats)
    if not csv_path.is_file():
        return data, stats
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row.get("stage_id", "").strip()
            if sid in data and row.get("latency_ms"):
                data[sid] = float(row["latency_ms"])
            if sid == "R4b":
                if row.get("call_count"):
                    stats["calls_per_rank"] = int(float(row["call_count"]))
                if row.get("avg_ms"):
                    stats["avg_ms"] = float(row["avg_ms"])
                if row.get("max_ms"):
                    stats["max_ms"] = float(row["max_ms"])
            elif sid == "R2_3" and row.get("call_count"):
                c = int(float(row["call_count"]))
                if 1 <= c <= 16:
                    stats["gpus_per_node"] = c
    return data, stats


def configure_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.3,
        "axes.linewidth": 0.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def draw_stacked_barh(ax, y: float, data: Dict[str, float], height: float) -> float:
    left = 0.0
    for key, _lbl, color, hatch in STAGE_META:
        val = max(0.0, data[key])
        edge = "#A93226" if hatch else "white"
        lw = 0.8 if hatch else 0.7
        ax.barh(
            y, val, left=left, height=height,
            color=color, edgecolor=edge, linewidth=lw,
            hatch=hatch, zorder=3,
        )
        left += val
    return left


def render_figure(
    upstream: Dict[str, float],
    up_stats: Dict[str, float],
    vcomm: Dict[str, float],
    vc_stats: Dict[str, float],
    out_dir: Path,
    is_placeholder: bool,
    uncontended_ms: float = 0.40,
    world_size: int = 32,
) -> None:
    configure_style()

    up_tot = sum(upstream.values())
    vc_tot = max(sum(vcomm.values()), 1e-3)
    total_speedup = up_tot / vc_tot

    gpus_node = int(vc_stats.get("gpus_per_node", 8))
    up_calls = int(up_stats["calls_per_rank"])
    vc_calls = max(int(vc_stats["calls_per_rank"]), 1)
    up_ioctls = up_calls * gpus_node
    vc_ioctls = vc_calls * gpus_node
    ioctl_reduction = up_ioctls / max(vc_ioctls, 1)
    per_op_speedup = up_stats["avg_ms"] / max(vc_stats["avg_ms"], 1e-3)
    stage4b_speedup = upstream["R4b"] / max(vcomm["R4b"], 1e-3)
    tail_reduction = up_stats["max_ms"] / max(vc_stats["max_ms"], 1e-3)
    zoom_factor = max(1, int(round(up_tot / max(vc_tot, 1.0))))

    fig = plt.figure(figsize=(13.6, 5.45), dpi=300)
    outer_gs = fig.add_gridspec(1, 2, width_ratios=[1.46, 1.04], wspace=0.25, top=0.81, bottom=0.14, left=0.10, right=0.985)

    left_gs = outer_gs[0].subgridspec(2, 1, height_ratios=[1.20, 0.90], hspace=0.52)
    ax_full = fig.add_subplot(left_gs[0])
    ax_zoom = fig.add_subplot(left_gs[1])

    right_gs = outer_gs[1].subgridspec(2, 1, height_ratios=[0.84, 1.26], hspace=0.52)
    ax_ioctl = fig.add_subplot(right_gs[0])
    ax_perop = fig.add_subplot(right_gs[1])

    # --- Panel (a) Top: Full Scale ---
    bar_h = 0.46
    draw_stacked_barh(ax_full, y=0.0, data=upstream, height=bar_h)
    draw_stacked_barh(ax_full, y=1.0, data=vcomm, height=bar_h)

    s4b_start = upstream["R1"] + upstream["R2_3"] + upstream["R4a"]
    s5_start = s4b_start + upstream["R4b"]
    ax_full.text(
        s4b_start + upstream["R4b"] * 0.5, 0.0,
        f"Stage 4b: {100.0*upstream['R4b']/up_tot:.1f}% ({upstream['R4b']/1000:.2f} s)",
        ha="center", va="center", color="white", fontsize=8.4, fontweight="bold", zorder=5,
    )
    ax_full.text(
        s5_start + upstream["R5"] * 0.5, 0.0,
        f"Stage 5: {100.0*upstream['R5']/up_tot:.1f}%\n({upstream['R5']/1000:.2f} s)",
        ha="center", va="center", color="#641E16", fontsize=7.8, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="#FADBD8", edgecolor="none", alpha=0.88),
    )

    br_y = -0.34
    ax_full.plot(
        [s4b_start, s4b_start, up_tot, up_tot],
        [br_y + 0.06, br_y, br_y, br_y + 0.06],
        color="#B03A2E", linewidth=1.1, clip_on=False,
    )
    ax_full.text(
        (s4b_start + up_tot) * 0.5, br_y - 0.06,
        f"{100.0*(upstream['R4b']+upstream['R5'])/up_tot:.1f}% ({(upstream['R4b']+upstream['R5'])/1000:.2f} s): Intra-Node RM-Lock Wall & Straggler Tail",
        ha="center", va="bottom", color="#922B21", fontsize=8.1, fontweight="bold",
    )

    ax_full.text(
        up_tot + up_tot * 0.017, 0.0,
        f"{up_tot:,.0f} ms\n({up_stats['reclaim_pct']:.1f}% HBM)",
        ha="left", va="center", fontsize=8.5, fontweight="bold", color="#2C3E50",
    )
    ax_full.text(
        vc_tot + up_tot * 0.020, 1.0,
        f"{vc_tot:.1f} ms",
        ha="left", va="center", fontsize=9.0, fontweight="bold", color="#1E8449",
    )
    reclaim_str = f"{vc_stats['reclaim_pct']:.1f}% HBM" if not is_placeholder else ">90% HBM"
    ax_full.text(
        vc_tot + up_tot * 0.17, 1.0,
        f"{total_speedup:.1f}× faster Resume  (reclaiming {reclaim_str} incl. RDMA)",
        ha="left", va="center", fontsize=8.2, fontweight="bold", color="#145A32",
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#E8F8F5", edgecolor="#1E8449", linewidth=0.9),
    )

    ax_full.set_yticks([0.0, 1.0])
    vcomm_lbl = "VComm (Ours)*\n(Projected)" if is_placeholder else "VComm (Ours)"
    ax_full.set_yticklabels(["Upstream NCCL\n2.32.7", vcomm_lbl], fontweight="bold")
    ax_full.set_ylim(1.48, -0.62)
    ax_full.set_xlim(0, up_tot * 1.22)
    ax_full.set_xlabel(
        "Resume Latency (ms) — Full Scale", labelpad=4,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.92),
    )
    ax_full.set_title(f"(a) {world_size}-GPU H20 (K=1) Five-Stage Resume Latency Breakdown", fontweight="bold", pad=10, loc="left")
    ax_full.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_full.spines["top"].set_visible(False)
    ax_full.spines["right"].set_visible(False)

    zoom_box_w = max(vc_tot + up_tot * 0.005, up_tot * 0.028)
    zoom_box = mpatches.FancyBboxPatch(
        (0, 1.0 - bar_h / 2 - 0.05), zoom_box_w, bar_h + 0.10,
        boxstyle="square,pad=0", fill=False, edgecolor="#1E8449",
        linestyle="--", linewidth=1.0, zorder=6,
    )
    ax_full.add_patch(zoom_box)

    # --- Panel (a) Bottom: Zoom-In on VComm ---
    ax_zoom.set_facecolor("#FAFDFB")
    draw_stacked_barh(ax_zoom, y=0.0, data=vcomm, height=0.46)

    vc_r1, vc_r23, vc_r4a, vc_r4b, vc_r5 = vcomm["R1"], vcomm["R2_3"], vcomm["R4a"], vcomm["R4b"], vcomm["R5"]
    vc_s4b_start = vc_r1 + vc_r23 + vc_r4a
    vc_s5_start = vc_s4b_start + vc_r4b

    if vc_r4b / vc_tot >= 0.22:
        ax_zoom.text(
            vc_s4b_start + vc_r4b * 0.5, 0.0,
            f"Stage 4b: {vc_r4b/vc_tot*100:.1f}% ({vc_r4b:.1f} ms)",
            ha="center", va="center", color="white", fontsize=8.3, fontweight="bold", zorder=5,
        )
    if vc_r5 / vc_tot >= 0.10:
        ax_zoom.text(
            vc_s5_start + vc_r5 * 0.5, 0.0,
            f"{vc_r5/vc_tot*100:.0f}%\n({vc_r5:.1f})",
            ha="center", va="center", color="#641E16", fontsize=7.6, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="#FADBD8", edgecolor="none", alpha=0.88),
        )

    ax_zoom.annotate(
        f"S1: {vc_r1:.1f}ms ({100.0*vc_r1/vc_tot:.1f}%)",
        xy=(vc_r1 * 0.5, -0.23), xytext=(vc_tot * 0.01, -0.52),
        fontsize=7.6, color="#2C5282", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#4C78A8", lw=0.8),
        ha="left", va="center",
    )
    ax_zoom.annotate(
        f"S2+3: {vc_r23:.1f}ms ({100.0*vc_r23/vc_tot:.1f}%)",
        xy=(vc_r1 + vc_r23 * 0.5, 0.23), xytext=(vc_tot * 0.06, 0.50),
        fontsize=7.6, color="#2B7A78", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#72B7B2", lw=0.8),
        ha="left", va="center",
    )
    ax_zoom.annotate(
        f"S4a: {vc_r4a:.1f}ms ({100.0*vc_r4a/vc_tot:.1f}%)",
        xy=(vc_r1 + vc_r23 + vc_r4a * 0.5, -0.23), xytext=(vc_tot * 0.30, -0.52),
        fontsize=7.6, color="#B95809", fontweight="bold",
        arrowprops=dict(arrowstyle="-", color="#F58518", lw=0.8),
        ha="left", va="center",
    )

    ax_zoom.text(
        vc_tot * 1.02, 0.0,
        f"{vc_tot:.1f} ms\nTotal",
        ha="left", va="center", fontsize=8.6, fontweight="bold", color="#1E8449",
    )

    ax_zoom.set_yticks([0.0])
    ax_zoom.set_yticklabels(["VComm\nZoom-In"], fontweight="bold", color="#145A32")
    ax_zoom.set_ylim(0.74, -0.76)
    ax_zoom.set_xlim(0, vc_tot * 1.22)
    ax_zoom.set_xlabel(f"VComm Resume Latency (ms) — Magnified {zoom_factor}× View", labelpad=4)
    ax_zoom.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    for sp in ("top", "right", "bottom", "left"):
        ax_zoom.spines[sp].set_color("#1E8449")
        ax_zoom.spines[sp].set_linewidth(1.0)

    con_left = ConnectionPatch(
        xyA=(0, 1.0 + bar_h / 2 + 0.05), coordsA=ax_full.transData,
        xyB=(0, 1.0), coordsB=ax_zoom.transAxes,
        color="#1E8449", linestyle="--", linewidth=0.95, alpha=0.55, zorder=0,
    )
    con_right = ConnectionPatch(
        xyA=(zoom_box_w, 1.0 + bar_h / 2 + 0.05), coordsA=ax_full.transData,
        xyB=(1.0, 1.0), coordsB=ax_zoom.transAxes,
        color="#1E8449", linestyle="--", linewidth=0.95, alpha=0.55, zorder=0,
    )
    fig.add_artist(con_left)
    fig.add_artist(con_right)

    # --- Panel (b) Top: Concurrent ioctls/node ---
    y_pos = np.array([0.0, 1.0])
    ax_ioctl.barh(y_pos, [up_ioctls, vc_ioctls], height=0.50, color=["#D9383A", "#1E8449"], edgecolor="white", linewidth=0.8, zorder=3)
    ax_ioctl.text(up_ioctls + up_ioctls * 0.03, 0.0, f"{up_ioctls}  ({gpus_node} GPUs × {up_calls})", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#922B21")
    ax_ioctl.text(vc_ioctls + up_ioctls * 0.03, 1.0, f"{vc_ioctls}  ({gpus_node} × {vc_calls} SuperSlabs)  —  {ioctl_reduction:.1f}× fewer", va="center", ha="left", fontsize=8.4, fontweight="bold", color="#145A32")

    ax_ioctl.set_yticks(y_pos)
    ax_ioctl.set_yticklabels(["Upstream\nNCCL", "VComm\n(Ours)*" if is_placeholder else "VComm\n(Ours)"], fontweight="bold")
    ax_ioctl.set_ylim(1.52, -0.52)
    ax_ioctl.set_xlim(0, up_ioctls * 1.70)
    ax_ioctl.set_xlabel(f"Concurrent P2P Import ioctls / {gpus_node}-GPU Node", labelpad=4)
    ax_ioctl.set_title(f"(b) Why Stage 4b Drops {stage4b_speedup:.1f}×: Count × Contention", fontweight="bold", pad=10, loc="left")
    ax_ioctl.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_ioctl.spines["top"].set_visible(False)
    ax_ioctl.spines["right"].set_visible(False)

    # --- Panel (b) Bottom: Per-op latency ---
    x_pos = np.array([0.0, 1.0])
    means = [up_stats["avg_ms"], vc_stats["avg_ms"]]
    maxs = [up_stats["max_ms"], vc_stats["max_ms"]]
    y_top = max(max(maxs) * 1.25, 340.0)

    ax_perop.bar(x_pos, means, width=0.40, color=["#E45756", "#2ECC71"], edgecolor=["#922B21", "#145A32"], linewidth=1.0, zorder=3)
    for idx in range(2):
        ax_perop.plot([x_pos[idx], x_pos[idx]], [means[idx], maxs[idx]], color="#2C3E50", linewidth=1.4, zorder=4)
        ax_perop.scatter([x_pos[idx]], [maxs[idx]], marker="D", s=34, color="#2C3E50", zorder=5)

    ax_perop.axhline(uncontended_ms, color="#566573", linestyle=":", linewidth=1.1, zorder=2)
    ax_perop.annotate(
        f"Low-contention ref\n(~{uncontended_ms:.1f} ms)",
        xy=(0.45, uncontended_ms + 2.0), xytext=(0.45, y_top * 0.36),
        ha="center", va="bottom", fontsize=7.5, color="#566573", style="italic",
        arrowprops=dict(arrowstyle="->", color="#566573", lw=0.85, linestyle="--"),
    )

    ax_perop.text(0.0, means[0] * 0.50, f"Avg\n{means[0]:.1f} ms", ha="center", va="center", color="white", fontsize=8.3, fontweight="bold", zorder=6)
    ax_perop.text(0.04, maxs[0] + y_top * 0.03, f"Max: {maxs[0]:.1f} ms", ha="center", va="bottom", color="#922B21", fontsize=8.0, fontweight="bold")
    ax_perop.text(
        1.0, maxs[1] + y_top * 0.04,
        f"Avg: {means[1]:.1f} ms ({per_op_speedup:.1f}×↓)\nMax: {maxs[1]:.1f} ms ({tail_reduction:.1f}×↓)",
        ha="center", va="bottom", color="#145A32", fontsize=8.0, fontweight="bold",
    )

    ax_perop.text(
        0.985, 0.87,
        f"Stage 4b Speedup:\n{ioctl_reduction:.1f}× (fewer ioctls)\n× {per_op_speedup:.1f}× (less RM lock)\n= {stage4b_speedup:.1f}× faster",
        transform=ax_perop.transAxes, ha="right", va="top", fontsize=7.9, fontweight="bold",
        color="#1B4F72",
        bbox=dict(boxstyle="round,pad=0.34", facecolor="#EBF5FB", edgecolor="#2E86C1", linewidth=0.9),
    )

    perop_handles = [
        mpatches.Patch(facecolor="#95A5A6", edgecolor="#566573", linewidth=0.8, label="Per-op Mean (Bar)"),
        plt.Line2D([0], [0], marker="D", color="#2C3E50", linestyle="-", markersize=5.2, lw=1.2, label="Per-op Max / Tail"),
    ]
    ax_perop.legend(handles=perop_handles, loc="upper center", bbox_to_anchor=(0.50, 1.15), ncol=2, frameon=False, fontsize=8.0)

    ax_perop.set_xticks(x_pos)
    ax_perop.set_xticklabels([f"Upstream NCCL\n({up_ioctls} ioctls/node)", f"VComm (Ours){'*' if is_placeholder else ''}\n({vc_ioctls} ioctls/node)"], fontweight="bold")
    ax_perop.set_xlim(-0.48, 1.50)
    ax_perop.set_ylim(0, y_top)
    ax_perop.set_ylabel("Per-Op Import+Map (ms)")
    ax_perop.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_perop.spines["top"].set_visible(False)
    ax_perop.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(facecolor=c, edgecolor="#A93226" if h else "#555555", linewidth=0.7, hatch=h, label=lbl)
        for _k, lbl, c, h in STAGE_META
    ]
    fig.legend(
        handles=legend_handles, loc="upper center", bbox_to_anchor=(0.50, 0.985),
        ncol=3, frameon=True, facecolor="#F8F9F9", edgecolor="#D5DBDB", columnspacing=1.4, handlelength=1.6,
    )

    if is_placeholder:
        fig.text(
            0.50, 0.015,
            "*Note: Upstream NCCL 2.32.7 values are real 32-GPU H20 measurements; VComm (Ours) values are projected placeholders.",
            ha="center", va="bottom", fontsize=7.8, color="#666666", style="italic",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "fig_resume_breakdown_k1.pdf"
    png_path = out_dir / "fig_resume_breakdown_k1.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)
    print(f"[OK] Rendered figure -> {pdf_path} & {png_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-csv", type=Path, default=None)
    ap.add_argument("--vcomm-csv", type=Path, default=None)
    ap.add_argument("--vcomm-meta", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("figures"))
    args = ap.parse_args()

    upstream, up_stats = (
        load_breakdown_csv(args.upstream_csv, UPSTREAM_DEFAULT, UPSTREAM_STATS_DEFAULT)
        if args.upstream_csv else (dict(UPSTREAM_DEFAULT), dict(UPSTREAM_STATS_DEFAULT))
    )

    is_placeholder = True
    uncontended_ms = 0.40
    world_size = 32
    if args.vcomm_csv and args.vcomm_csv.is_file():
        vcomm, vc_stats = load_breakdown_csv(args.vcomm_csv, VCOMM_PLACEHOLDER, VCOMM_STATS_PLACEHOLDER)
        is_placeholder = False
    else:
        vcomm, vc_stats = dict(VCOMM_PLACEHOLDER), dict(VCOMM_STATS_PLACEHOLDER)

    if args.vcomm_meta and args.vcomm_meta.is_file():
        meta = json.loads(args.vcomm_meta.read_text(encoding="utf-8"))
        world_size = int(meta.get("world_size", world_size))
        if meta.get("k1_summary") and meta["k1_summary"].get("reclaim_pct") is not None:
            vc_stats["reclaim_pct"] = float(meta["k1_summary"]["reclaim_pct"])
        if meta.get("upstream_summary") and meta["upstream_summary"].get("reclaim_pct") is not None:
            up_stats["reclaim_pct"] = float(meta["upstream_summary"]["reclaim_pct"])
        if meta.get("uncontended_1n2g_r4b_avg_ms"):
            uncontended_ms = float(meta["uncontended_1n2g_r4b_avg_ms"])

    render_figure(
        upstream=upstream,
        up_stats=up_stats,
        vcomm=vcomm,
        vc_stats=vc_stats,
        out_dir=args.out_dir,
        is_placeholder=is_placeholder,
        uncontended_ms=uncontended_ms,
        world_size=world_size,
    )


if __name__ == "__main__":
    main()
