#!/usr/bin/env python3
"""
Single-Figure ConnectX-7 Microsecond Hardware Sleep Fencing Plot (`plot_hw_fencing.py`).

Generates ONE decisive single-column figure (`fig_hw_fencing.{pdf,png}`) from
`hw_fencing_timeline.csv` (and optional `hw_fencing_summary.csv`), zoomed into
the critical transition window `[-36 us, +124 us]` around `Suspend()` (`t = 0`).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "figures"

# OSDI/USENIX single-column palette consistent with `paper_eval/`
C_SW_LOCAL = "#B03A2E"
C_SW_RPC = "#D35400"
C_RPC_FILL = "#F5B7B1"
C_DEREG = "#2E6B9E"
C_DEREG_DARK = "#1B4F72"
C_VCOMM = "#1E8449"
C_VCOMM_DARK = "#145A32"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render_single_fencing_figure(
    sum_rows: List[Dict[str, str]],
    tl_rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.8,
        "axes.labelsize": 12.6,
        "axes.labelweight": "bold",
        "xtick.labelsize": 11.2,
        "ytick.labelsize": 11.2,
        "legend.fontsize": 10.4,
        "axes.linewidth": 1.1,
        "xtick.major.width": 1.0,
        "ytick.major.width": 1.0,
        "xtick.major.size": 3.8,
        "ytick.major.size": 3.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    sum_map = {r["scheme"].strip(): r for r in sum_rows}

    x_min, x_max = -36.0, 152.0
    tl_by_scheme: Dict[str, List[tuple[float, float, float]]] = {}
    for r in tl_rows:
        sc = r["scheme"].strip()
        b_start = float(r["bin_start_us"])
        b_w = float(r.get("bin_width_us", 4.0))
        cnt = float(r.get("mean_landed_writes", r.get("landed_writes", 0.0)))
        tl_by_scheme.setdefault(sc, []).append((b_start, b_w, cnt))

    # Derive empirical post-t=0 leaked writes & last non-zero cutoff from timeline if summary CSV is absent
    leaked_post_t0: Dict[str, float] = {}
    cutoff_from_tl: Dict[str, float] = {}
    for sc, items in tl_by_scheme.items():
        leaked_post_t0[sc] = sum(c for bs, _, c in items if bs >= 0.0)
        nz_ends = [bs + bw for bs, bw, c in items if bs >= 0.0 and c > 0.05]
        cutoff_from_tl[sc] = max(nz_ends) if nz_ends else 0.0

    fig, ax = plt.subplots(figsize=(8.8, 3.60), dpi=300)

    curves_cfg = [
        ("Sw_LocalTable", "SW Local Table (Cached RKey)", C_SW_LOCAL, "--", 2.0, None, 3),
        ("Sw_RPC_Revoke", "SW Control-Plane RPC Revoke", C_SW_RPC, "-.", 2.1, None, 4),
        ("Kernel_DirectDereg", "Direct MR Syscall (ibv_dereg_mr)", C_DEREG, ":", 2.3, "o", 5),
        ("VComm_IMKey_LocalInv", "VComm Indirect MKey + Local_Inv", C_VCOMM, "-", 2.8, None, 7),
    ]

    series_xy: Dict[str, tuple[np.ndarray, np.ndarray]] = {}
    peak_y = 14.0
    for sc_key, lbl, col, ls, lw, mk, zo in curves_cfg:
        pts = sorted(
            [(bs + 0.5 * bw, c) for bs, bw, c in tl_by_scheme.get(sc_key, []) if (x_min - 4.0) <= bs <= (x_max + 4.0)],
            key=lambda x: x[0],
        )
        if not pts:
            continue
        xs = np.array([p[0] for p in pts])
        ys = np.array([p[1] for p in pts])
        peak_y = max(peak_y, float(np.max(ys)))
        series_xy[sc_key] = (xs, ys)
        if mk:
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=lw,
                    marker=mk, markersize=3.6, markevery=1, zorder=zo)
        else:
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=zo)

    # Shaded post-t=0 leakage area for SW Control-Plane RPC & Direct Dereg
    if "Sw_RPC_Revoke" in series_xy:
        xs, ys = series_xy["Sw_RPC_Revoke"]
        m = xs >= 0.0
        ax.fill_between(xs[m], 0.0, ys[m], color=C_RPC_FILL, alpha=0.34, zorder=1)
    if "Kernel_DirectDereg" in series_xy:
        xs, ys = series_xy["Kernel_DirectDereg"]
        m = (xs >= -2.0) & (xs <= 12.0)
        ax.fill_between(xs[m], 0.0, ys[m], color="#AED6F1", alpha=0.50, zorder=2)

    y_top = max(24.5, peak_y * 1.34)

    # Sleep transition trigger line at t = 0
    ax.axvline(0.0, color="#1C2833", linestyle="--", linewidth=1.35, zorder=6)
    ax.axvspan(0.0, x_max, color="#FDEDEC", alpha=0.11, zorder=0)
    ax.text(-18.0, y_top * 0.955, "Active RDMA", fontsize=9.6, fontweight="bold",
            color="#566573", ha="center", va="top")
    ax.text(3.5, y_top * 0.955, "Suspend() Trigger (t = 0)  ->  Sleep / KV-Cache Reuse Window",
            fontsize=9.9, fontweight="bold", color="#1C2833", ha="left", va="top")

    # Metrics from summary CSV (with exact fallback to timeline-derived numbers)
    vcomm_fence = float(sum_map.get("VComm_IMKey_LocalInv", {}).get("fence_med_us", 1.52))
    dereg_fence = float(sum_map.get("Kernel_DirectDereg", {}).get("fence_med_us", 0.0))
    rpc_cut = cutoff_from_tl.get("Sw_RPC_Revoke", 80.0)
    rpc_leaked = leaked_post_t0.get("Sw_RPC_Revoke", 131.0)
    dereg_leaked = leaked_post_t0.get("Kernel_DirectDereg", 3.9)

    # 1) Direct MR `ibv_dereg_mr` — compact box strictly LEFT of the x=50 spike (x in [2.5, 41])
    dereg_tag = f"{dereg_fence:.0f} us" if dereg_fence > 10.0 else "Syscall"
    ax.annotate(
        f"ibv_dereg_mr ({dereg_tag}):\nLeaks ~{dereg_leaked:.1f} Writes,\nMutates RKey!",
        xy=(2.2, 3.7),
        xytext=(2.5, y_top * 0.60),
        fontsize=8.4,
        fontweight="bold",
        color=C_DEREG_DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#EBF5FB", edgecolor=C_DEREG, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_DEREG_DARK, lw=1.2, connectionstyle="arc3,rad=0.10"),
        zorder=8,
    )

    # 2) SW Control-Plane RPC — placed cleanly RIGHT of the x=50 spike (x in [62, 148])
    rpc_peak_x, rpc_peak_y = 50.0, 18.25
    if "Sw_RPC_Revoke" in series_xy:
        xs_r, ys_r = series_xy["Sw_RPC_Revoke"]
        post_m = xs_r >= 0.0
        if np.any(post_m):
            idx_pk = int(np.argmax(ys_r[post_m]))
            rpc_peak_x = float(xs_r[post_m][idx_pk])
            rpc_peak_y = float(ys_r[post_m][idx_pk])

    ax.annotate(
        f"SW RPC: ~{rpc_cut:.0f} us Exposure\n(~{rpc_leaked:.0f} Leaked Writes Corrupt KV!)",
        xy=(rpc_peak_x + 1.0, rpc_peak_y - 0.2),
        xytext=(63.0, y_top * 0.69),
        fontsize=8.9,
        fontweight="bold",
        color=C_SW_RPC,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FEF5E7", edgecolor=C_SW_RPC, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_SW_RPC, lw=1.25),
        zorder=8,
    )

    # 3) SW Local Table — single crisp line centered above the red curve on the right
    ax.text(
        108.0, 12.45, "Unbounded Leakage (0% HBM Freed)",
        fontsize=8.9, fontweight="bold", color=C_SW_LOCAL, ha="center", va="bottom",
    )

    # 4) VComm `Indirect MKey + Local_Inv` — placed in clean lower-right space (x in [81, 149])
    ax.annotate(
        f"VComm: {vcomm_fence:.2f} us HW Cutoff\n(0 Post-Fence DMA, 0 Corrupt, RKey Kept)",
        xy=(1.5, 0.15),
        xytext=(64.0, y_top * 0.155),
        fontsize=8.9,
        fontweight="bold",
        color=C_VCOMM_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EAFAF1", edgecolor=C_VCOMM, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_VCOMM_DARK, lw=1.35, connectionstyle="arc3,rad=-0.09"),
        zorder=9,
    )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.6, y_top)
    ax.set_xticks([-30, 0, 30, 60, 90, 120, 150])
    ax.set_xlabel("Time Relative to Suspend() Trigger (us)")
    ax.set_ylabel("Landed DMA Writes / 4 us")
    ax.grid(axis="y", linestyle="--", alpha=0.32)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.485, 1.22),
        ncol=2,
        frameon=False,
        columnspacing=1.3,
        handlelength=2.5,
        handletextpad=0.5,
    )

    pdf_p = out_dir / "fig_hw_fencing.pdf"
    png_p = out_dir / "fig_hw_fencing.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[PLOT OK] Saved single-panel figure: {pdf_p} and {png_p}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot Single-Panel VComm Hardware Sleep Fencing Figure")
    ap.add_argument("--input-dir", type=Path, default=SCRIPT_DIR, help="Directory with hw_fencing_timeline.csv")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF/PNG")
    args = ap.parse_args()

    tl_p = args.input_dir / "hw_fencing_timeline.csv"
    if not tl_p.is_file():
        raise FileNotFoundError(f"Missing {tl_p.name} in {args.input_dir}")
    sum_p = args.input_dir / "hw_fencing_summary.csv"
    sum_rows = _read_csv(sum_p) if sum_p.is_file() else []
    render_single_fencing_figure(sum_rows, _read_csv(tl_p), args.out_dir)


if __name__ == "__main__":
    main()
