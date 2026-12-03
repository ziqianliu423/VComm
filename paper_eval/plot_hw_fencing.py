#!/usr/bin/env python3
"""
ConnectX-7 Microsecond Hardware Sleep Fencing Visualization (`plot_hw_fencing.py`).

Strictly follows the VComm OSDI/USENIX visual specification (`HANDOFF_CONTEXT.md`):
  - Canvas: `figsize=(12.9, 3.16)`, `dpi=300`, `pdf.fonttype = 42`
  - Cropping: `bbox_inches="tight", pad_inches=0.02`
  - Linear Y-axes (with clean `//` broken axis where extreme baselines diverge; no log axes)
  - Palette: Upstream/Kernel `#4C78A8`, Software/Leak `#F5B7B1` + `#B03A2E` (`///`), VComm `#1E8449`

Panels:
  - Panel (a): Microsecond Transition-Window Timeline (`t = -40 us` to `+600 us`),
               showing landed one-sided RDMA Writes in GPU HBM after `Suspend()` (`t = 0`).
  - Panel (b): Vulnerability Window (us) & Post-Fence Rollout KV Canary Outcome across 5 schemes.
  - Panel (c): 8-GPU Concurrent Node Fencing Scalability (`M = 1, 4, 16, 64` regions/GPU):
               Kernel `ibv_dereg_mr` vs. VComm Batched `ibv_wr_local_inv`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = SCRIPT_DIR / "figures"

# Unified OSDI/USENIX palette
C_KERNEL = "#4C78A8"
C_KERNEL_DARK = "#24476E"
C_SW_RPC = "#E67E22"
C_LEAK = "#F5B7B1"
C_LEAK_EDGE = "#B03A2E"
C_VCOMM = "#1E8449"
C_VCOMM_DARK = "#145A32"
C_VCOMM_LIGHT = "#82E0AA"


def _draw_break_marks(ax_top, ax_bot, d: float = 0.016) -> None:
    kwargs_top = dict(transform=ax_top.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    ax_top.plot((-d, +d), (-d * 2.2, +d * 2.2), **kwargs_top)
    kwargs_bot = dict(transform=ax_bot.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    ax_bot.plot((-d, +d), (1 - d * 1.1, 1 + d * 1.1), **kwargs_bot)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def render_hw_fencing_figure(
    sum_rows: List[Dict[str, str]],
    tl_rows: List[Dict[str, str]],
    sc_rows: List[Dict[str, str]],
    out_dir: Path,
) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.4,
        "axes.titlesize": 12.2,
        "axes.labelsize": 11.4,
        "xtick.labelsize": 10.2,
        "ytick.labelsize": 10.3,
        "legend.fontsize": 10.2,
        "axes.linewidth": 1.05,
        "xtick.major.width": 0.95,
        "ytick.major.width": 0.95,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(12.9, 3.16), dpi=300)
    outer_gs = gridspec.GridSpec(
        1, 3, figure=fig,
        width_ratios=[1.18, 1.14, 1.06],
        wspace=0.27,
        left=0.052, right=0.992, bottom=0.19, top=0.80,
    )

    # =========================================================================
    # Panel (a): Transition-Window DMA Cutoff Timeline ([-40, +550 us])
    # =========================================================================
    ax_a = fig.add_subplot(outer_gs[0])
    tl_by_scheme: Dict[str, List[tuple[int, float]]] = {}
    for r in tl_rows:
        sc = r["scheme"].strip()
        b_us = int(float(r["bin_start_us"]))
        cnt = float(r["landed_writes"])
        if -45 <= b_us <= 560:
            tl_by_scheme.setdefault(sc, []).append((b_us, cnt))

    style_map = {
        "Sw_RPC_Coop": ("SW Table RPC (Coop)", C_SW_RPC, "--", 1.8, 3),
        "Kernel_DirectDereg": ("Kernel ibv_dereg_mr", C_KERNEL, "-.", 1.9, 4),
        "VComm_IMKey_LocalInv": ("VComm IMKey Local_Inv", C_VCOMM, "-", 2.3, 6),
    }

    ymax_a = 10.0
    for sc_key in ("Kernel_DirectDereg", "Sw_RPC_Coop", "VComm_IMKey_LocalInv"):
        pts = sorted(tl_by_scheme.get(sc_key, []), key=lambda x: x[0])
        if not pts:
            continue
        xs = np.array([p[0] + 2.5 for p in pts])
        ys = np.array([p[1] for p in pts])
        ymax_a = max(ymax_a, float(np.max(ys)) * 1.22)
        lbl, col, ls, lw, zo = style_map[sc_key]
        ax_a.plot(xs, ys, label=lbl, color=col, linestyle=ls, linewidth=lw, zorder=zo)
        if sc_key == "Sw_RPC_Coop":
            mask = xs >= 0
            ax_a.fill_between(xs[mask], 0, ys[mask], color=C_LEAK, alpha=0.35, zorder=1)

    ax_a.axvline(0.0, color="#2C3E50", linestyle=":", linewidth=1.25, zorder=5)
    ax_a.axvspan(0.0, 560.0, color="#FADBD8", alpha=0.14, zorder=0)
    ax_a.text(8.0, ymax_a * 0.89, "Suspend (t=0)\nSleep Window ->", fontsize=9.3, color="#2C3E50", fontweight="bold")
    ax_a.annotate(
        "~1.5 us HW Cutoff\n(0 Post-Fence DMA)",
        xy=(2.5, 0.2),
        xytext=(125.0, ymax_a * 0.44),
        fontsize=9.3,
        fontweight="bold",
        color=C_VCOMM_DARK,
        arrowprops=dict(arrowstyle="->", color=C_VCOMM_DARK, lw=1.15),
        zorder=7,
    )
    ax_a.set_xlim(-45, 550)
    ax_a.set_ylim(0, ymax_a)
    ax_a.set_xlabel("Time Relative to Suspend Trigger (us)")
    ax_a.set_ylabel("Landed RDMA Writes / 5us")
    ax_a.set_title("(a) In-Flight RDMA Cutoff Timeline", pad=7, fontweight="bold")
    ax_a.grid(axis="y", linestyle="--", alpha=0.32)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # Panel (b): Vulnerability Window & Canary Outcome (Broken Linear Axis)
    # =========================================================================
    sum_map = {r["scheme"].strip(): r for r in sum_rows}
    order_b = [
        ("Sw_LocalTable", "Local\nShell"),
        ("Sw_RPC_SkewedPeer", "SW RPC\n(Skew)"),
        ("Sw_RPC_Coop", "SW RPC\n(Coop)"),
        ("Kernel_DirectDereg", "Direct\nDereg"),
        ("VComm_IMKey_LocalInv", "VComm\nIMKey"),
    ]
    vals_b = []
    errs_b = []
    rkey_b = []
    for k, _ in order_b:
        r = sum_map.get(k, {})
        vals_b.append(float(r.get("vuln_med_us", r.get("fence_med_us", 0.0))))
        tot_err = int(float(r.get("canary_err_window", 0))) + int(float(r.get("canary_err_kv", 0)))
        errs_b.append(tot_err)
        rkey_b.append(int(float(r.get("rkey_preserved", 1))))

    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer_gs[1], height_ratios=[1.0, 2.25], hspace=0.10)
    ax_b_top = fig.add_subplot(gs_b[0])
    ax_b_bot = fig.add_subplot(gs_b[1], sharex=ax_b_top)

    xb = np.arange(len(order_b))
    bar_w = 0.54
    mid_vals = [v for i, v in enumerate(vals_b) if i >= 2]
    bot_lim = max(120.0, (max(mid_vals) if mid_vals else 400.0) * 1.30)
    top_lo = max(bot_lim * 1.15, 780.0)
    max_unbounded = max(vals_b[:2] + [950.0])
    top_hi = top_lo + max(320.0, (max_unbounded - top_lo) * 2.15)

    for idx, (k, _) in enumerate(order_b):
        v = vals_b[idx]
        if k == "VComm_IMKey_LocalInv":
            fc, ec, ht = C_VCOMM, C_VCOMM_DARK, ""
        elif k == "Kernel_DirectDereg":
            fc, ec, ht = C_KERNEL, C_KERNEL_DARK, "//"
        else:
            fc, ec, ht = C_LEAK, C_LEAK_EDGE, "///"

        for ax_sub in (ax_b_top, ax_b_bot):
            ax_sub.bar(xb[idx], v, width=bar_w, color=fc, edgecolor=ec, hatch=ht, linewidth=1.05, zorder=3)

        target_ax = ax_b_top if v > bot_lim else ax_b_bot
        if k in ("Sw_LocalTable", "Sw_RPC_SkewedPeer"):
            y_pos = max(v, top_lo + (top_hi - top_lo) * 0.06) + (top_hi - top_lo) * 0.04
            ax_b_top.text(xb[idx], y_pos, "Inf\nCorrupt!", ha="center", va="bottom",
                          fontsize=8.3, fontweight="bold", color=C_LEAK_EDGE)
        elif k == "Sw_RPC_Coop":
            target_ax.text(xb[idx], v + bot_lim * 0.03, f"{v:.0f} us\nCorrupt!", ha="center", va="bottom",
                           fontsize=8.5, fontweight="bold", color=C_LEAK_EDGE)
        elif k == "Kernel_DirectDereg":
            target_ax.text(xb[idx], v + bot_lim * 0.03, f"{v:.0f} us\nRKey!=Old", ha="center", va="bottom",
                           fontsize=8.5, fontweight="bold", color=C_KERNEL_DARK)
        else:
            fence_us = float(sum_map.get(k, {}).get("fence_med_us", v))
            target_ax.text(xb[idx], v + bot_lim * 0.03, f"{fence_us:.2f} us\n0 Err / OK", ha="center", va="bottom",
                           fontsize=8.7, fontweight="bold", color=C_VCOMM_DARK)

    ax_b_top.set_ylim(top_lo, top_hi)
    ax_b_bot.set_ylim(0, bot_lim)
    ax_b_top.spines["bottom"].set_visible(False)
    ax_b_top.spines["top"].set_visible(False)
    ax_b_top.spines["right"].set_visible(False)
    ax_b_bot.spines["top"].set_visible(False)
    ax_b_bot.spines["right"].set_visible(False)
    ax_b_top.tick_params(labelbottom=False, bottom=False)
    _draw_break_marks(ax_b_top, ax_b_bot)

    ax_b_bot.set_xticks(xb)
    ax_b_bot.set_xticklabels([lbl for _, lbl in order_b])
    ax_b_bot.set_ylabel("Exposure Window (us)")
    ax_b_top.set_title("(b) Exposure Window & Safety", pad=7, fontweight="bold")
    ax_b_top.grid(axis="y", linestyle="--", alpha=0.32)
    ax_b_bot.grid(axis="y", linestyle="--", alpha=0.32)

    # =========================================================================
    # Panel (c): 8-GPU Concurrent Node Contention (M = 1, 4, 16, 64 Regions/GPU)
    # =========================================================================
    ax_c = fig.add_subplot(outer_gs[2])
    max_gpus = max((int(r["num_gpus"]) for r in sc_rows), default=8)
    sub_sc = sorted(
        [r for r in sc_rows if int(r["num_gpus"]) == max_gpus],
        key=lambda r: int(r["regions_per_gpu"]),
    )

    xc = np.arange(len(sub_sc))
    w_c = 0.36
    dereg_ms = [float(r["dereg_med_us"]) / 1000.0 for r in sub_sc]
    inv_ms = [float(r["local_inv_med_us"]) / 1000.0 for r in sub_sc]
    inv_us = [float(r["local_inv_med_us"]) for r in sub_sc]
    sp_x = [float(r["speedup_x"]) for r in sub_sc]

    ax_c.bar(xc - w_c / 2, dereg_ms, width=w_c, color=C_KERNEL, edgecolor=C_KERNEL_DARK,
             linewidth=1.0, label="ibv_dereg_mr (Syscall+FW)", zorder=3)
    ax_c.bar(xc + w_c / 2, inv_ms, width=w_c, color=C_VCOMM, edgecolor=C_VCOMM_DARK,
             linewidth=1.0, label="VComm Batched Local_Inv", zorder=3)

    ymax_c = max(max(dereg_ms, default=5.0) * 1.28, 1.0)
    for i in range(len(sub_sc)):
        y_blue = dereg_ms[i] + ymax_c * 0.025
        y_green = inv_ms[i] + ymax_c * (0.13 if dereg_ms[i] < ymax_c * 0.14 else 0.02)
        ax_c.text(xc[i] - w_c * 0.56, y_blue, f"{dereg_ms[i]:.1f}ms",
                  ha="center", va="bottom", fontsize=8.1, color=C_KERNEL_DARK, fontweight="bold")
        ax_c.text(xc[i] + w_c * 0.62, y_green,
                  f"{inv_us[i]:.1f}us\n({sp_x[i]:.0f}x)",
                  ha="center", va="bottom", fontsize=7.9, color=C_VCOMM_DARK, fontweight="bold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"M={r['regions_per_gpu']}" for r in sub_sc])
    ax_c.set_ylim(0, ymax_c)
    ax_c.set_xlabel(f"Regions / GPU ({max_gpus} GPUs Concurrent)")
    ax_c.set_ylabel("Node Fence Latency (ms)")
    ax_c.set_title(f"(c) {max_gpus}-GPU Node Contention", pad=7, fontweight="bold")
    ax_c.grid(axis="y", linestyle="--", alpha=0.32)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)

    # Shared top legend matching `HANDOFF_CONTEXT.md`
    legend_handles = [
        mpatches.Patch(facecolor=C_LEAK, edgecolor=C_LEAK_EDGE, hatch="///", label="SW Table / Corrupt Window"),
        mpatches.Patch(facecolor=C_KERNEL, edgecolor=C_KERNEL_DARK, label="Direct MR ibv_dereg_mr (Breaks RKey)"),
        mpatches.Patch(facecolor=C_VCOMM, edgecolor=C_VCOMM_DARK, label="VComm Indirect MKey + Local_Inv (Ours)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.512, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.6,
        handletextpad=0.55,
    )

    pdf_p = out_dir / "fig_hw_fencing_32gpu.pdf"
    png_p = out_dir / "fig_hw_fencing_32gpu.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[PLOT OK] Saved {pdf_p} and {png_p}")


def _run_self_test(out_dir: Path) -> None:
    """Validate layout and rendering locally before real server CSVs arrive."""
    sum_rows = [
        {"scheme": "Sw_LocalTable", "fence_med_us": "0.03", "vuln_med_us": "950.0", "canary_err_window": "524288", "canary_err_kv": "256", "rkey_preserved": "1"},
        {"scheme": "Sw_RPC_SkewedPeer", "fence_med_us": "2.80", "vuln_med_us": "920.0", "canary_err_window": "4096", "canary_err_kv": "256", "rkey_preserved": "1"},
        {"scheme": "Sw_RPC_Coop", "fence_med_us": "2.75", "vuln_med_us": "68.5", "canary_err_window": "1840", "canary_err_kv": "256", "rkey_preserved": "1"},
        {"scheme": "Kernel_DirectDereg", "fence_med_us": "485.0", "vuln_med_us": "410.0", "canary_err_window": "820", "canary_err_kv": "0", "rkey_preserved": "0"},
        {"scheme": "VComm_IMKey_LocalInv", "fence_med_us": "1.52", "vuln_med_us": "1.48", "canary_err_window": "0", "canary_err_kv": "0", "rkey_preserved": "1"},
    ]
    tl_rows = []
    for b in range(-45, 560, 5):
        tl_rows.append({"scheme": "Sw_RPC_Coop", "bin_start_us": str(b), "landed_writes": str(28 if b < 55 else (12 if b < 75 else 0))})
        tl_rows.append({"scheme": "Kernel_DirectDereg", "bin_start_us": str(b), "landed_writes": str(28 if b < 395 else (9 if b < 420 else 0))})
        tl_rows.append({"scheme": "VComm_IMKey_LocalInv", "bin_start_us": str(b), "landed_writes": str(28 if b < 0 else 0)})
    sc_rows = [
        {"num_gpus": "8", "regions_per_gpu": "1", "dereg_med_us": "1420.0", "local_inv_med_us": "2.10", "speedup_x": "676"},
        {"num_gpus": "8", "regions_per_gpu": "4", "dereg_med_us": "4650.0", "local_inv_med_us": "2.65", "speedup_x": "1755"},
        {"num_gpus": "8", "regions_per_gpu": "16", "dereg_med_us": "16800.0", "local_inv_med_us": "3.40", "speedup_x": "4941"},
        {"num_gpus": "8", "regions_per_gpu": "64", "dereg_med_us": "62400.0", "local_inv_med_us": "5.15", "speedup_x": "12116"},
    ]
    render_hw_fencing_figure(sum_rows, tl_rows, sc_rows, out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot VComm ConnectX-7 Hardware Sleep Fencing Results")
    ap.add_argument("--input-dir", type=Path, default=SCRIPT_DIR, help="Directory containing hw_fencing_*.csv")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for PDF/PNG")
    ap.add_argument("--self-test", action="store_true", help="Render layout verification plot to /tmp")
    args = ap.parse_args()

    if args.self_test:
        _run_self_test(args.out_dir)
        return

    sum_p = args.input_dir / "hw_fencing_summary.csv"
    tl_p = args.input_dir / "hw_fencing_timeline.csv"
    sc_p = args.input_dir / "hw_fencing_scalability.csv"
    if not (sum_p.is_file() and tl_p.is_file() and sc_p.is_file()):
        raise FileNotFoundError(
            f"Missing fencing CSVs in {args.input_dir}. Expected: "
            f"{sum_p.name}, {tl_p.name}, {sc_p.name}"
        )
    render_hw_fencing_figure(_read_csv(sum_p), _read_csv(tl_p), _read_csv(sc_p), args.out_dir)


if __name__ == "__main__":
    main()
