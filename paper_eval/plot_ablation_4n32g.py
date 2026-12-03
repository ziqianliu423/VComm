#!/usr/bin/env python3
"""Plot 32-GPU 4-Group VComm Ablation Figure from `vcomm_ablation_4n32g.csv`.

Panels match the paper layout (`fig_ablation_4n32g.pdf`):
  - (a) Reclaimed vs. Residual HBM (GiB/GPU) + Active NIC MR count (`NMR`)
  - (b) Suspend + Resume Latency (s) with broken linear axis & speedup vs `VComm-Base`
  - (c) Resume stage breakdown (`NCCL ctrl + AG`, `MR rebind`, `DeepEP buffer`,
        `DeepEP barriers`, `Not profiled`)

Usage:
  python3 paper_eval/plot_ablation_4n32g.py --csv paper_eval/vcomm_ablation_4n32g.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent

DISPLAY_ORDER: List[Tuple[str, str, str]] = [
    ("vcomm-base-bilateral", "VComm-Base\n(Bilateral)", "VComm-Base\n(Bilateral)"),
    ("vcomm-base", "VComm-Base", "VComm-Base"),
    ("vcomm-opt123", "VComm-Base\n+opt1", "VComm-Base\n+opt1"),
    ("vcomm-fast", "VComm-Fast", "VComm-Fast"),
]

C_OFFLOAD = "#1E8449"
C_OFFLOAD_EDGE = "#145A32"
C_RESID = "#F5B7B1"
C_RESID_EDGE = "#B03A2E"
C_SUSP = "#195A36"
C_RES = "#7DCEA0"

C_NCCL_CTRL = "#5DADE2"
C_MR_REBIND = "#1F618D"
C_EP_BUF = "#B9770E"
C_EP_BAR = "#FAD7A0"
C_UNPROF = "#D5D8DC"


def _f(row: Dict[str, str], key: str, default: float = 0.0) -> float:
    val = str(row.get(key, "")).strip()
    if not val:
        return default
    try:
        return float(val)
    except ValueError:
        return default


def _draw_break_marks(ax_top, ax_bot, d: float = 0.018, h_ratio: float = 0.72 / 0.28) -> None:
    dy_bot = d * 0.95
    dy_top = dy_bot * h_ratio
    kw_t = dict(transform=ax_top.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    kw_b = dict(transform=ax_bot.transAxes, color="#2C3E50", clip_on=False, lw=1.1, zorder=8)
    ax_top.plot((-d, +d), (-dy_top, +dy_top), **kw_t)
    ax_bot.plot((-d, +d), (1 - dy_bot, 1 + dy_bot), **kw_b)


def load_ablation_rows(csv_path: Path) -> List[Tuple[str, str, str, Dict[str, str]]]:
    by_cfg: Dict[str, Dict[str, str]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cfg = row.get("config", "").strip()
            if cfg:
                by_cfg[cfg] = row
    ordered: List[Tuple[str, str, str, Dict[str, str]]] = []
    for cfg_id, x_lbl, y_lbl in DISPLAY_ORDER:
        if cfg_id in by_cfg:
            ordered.append((cfg_id, x_lbl, y_lbl, by_cfg[cfg_id]))
    if not ordered:
        raise RuntimeError(f"No recognized ablation rows found in {csv_path}")
    return ordered


def plot_ablation(csv_path: Path, out_pdf: Path, out_png: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 11.2,
        "axes.titlesize": 12.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 11.4,
        "xtick.labelsize": 10.4,
        "ytick.labelsize": 10.4,
        "legend.fontsize": 10.2,
        "axes.linewidth": 1.05,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    items = load_ablation_rows(csv_path)
    n = len(items)
    x = np.arange(n)
    bw = 0.52

    recl_gib = np.array([_f(r, "reclaimed_mb") / 1024.0 for _, _, _, r in items])
    resid_mb = np.array([max(0.0, _f(r, "residual_mb")) for _, _, _, r in items])
    resid_gib = resid_mb / 1024.0
    recl_pct = np.array([_f(r, "reclaim_pct") for _, _, _, r in items])

    nmr_vals: List[int] = []
    for cfg_id, _, _, r in items:
        lm = int(round(_f(r, "leaf_mrs", 0.0)))
        ep_off = int(round(_f(r, "deepep_offload", 0.0 if cfg_id == "vcomm-base-bilateral" else 1.0)))
        # Include 1 symmetric RDMA MR when DeepEP V1 RDMA heap is active
        ep_mr = 1 if _f(r, "rdma_mb", 0.0) > 0 else 0
        nmr_vals.append(lm + ep_mr if lm > 0 else 0)

    susp_s = np.array([_f(r, "suspend_ms") / 1e3 for _, _, _, r in items])
    tot_s = np.array([_f(r, "total_ms") / 1e3 for _, _, _, r in items])
    res_s = np.maximum(0.0, tot_s - susp_s)

    base_tot_s = next(
        (_f(r, "total_ms") / 1e3 for cid, _, _, r in items if cid == "vcomm-base" and _f(r, "total_ms") > 0),
        float(tot_s[0]) if len(tot_s) else 1.0,
    )

    fig = plt.figure(figsize=(10.2, 6.2), dpi=300)
    outer = gridspec.GridSpec(
        2, 2, figure=fig, height_ratios=[1.05, 1.08], width_ratios=[1.0, 1.0],
        hspace=0.44, wspace=0.22, left=0.11, right=0.985, top=0.885, bottom=0.095,
    )

    # ---------------- Panel (a): Reclaimed vs. Residual HBM ----------------
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.bar(x, recl_gib, bw, color=C_OFFLOAD, edgecolor=C_OFFLOAD_EDGE, lw=0.95, zorder=3)
    ax_a.bar(x, resid_gib, bw, bottom=recl_gib, color=C_RESID, edgecolor=C_RESID_EDGE, hatch="///", lw=0.95, zorder=3)

    ymax_a = max(float(np.max(recl_gib + resid_gib)) * 1.22, 7.2)
    ax_a.set_ylim(0, ymax_a)
    for i in range(n):
        top_i = recl_gib[i] + resid_gib[i]
        ax_a.text(
            x[i], top_i + ymax_a * 0.02, f"{recl_pct[i]:.1f}%",
            ha="center", va="bottom", fontsize=10.2, fontweight="bold", color="#145A32",
        )
        if resid_mb[i] >= 50.0:
            lbl_res = f"{resid_mb[i] / 1024.0:.1f} GiB" if resid_mb[i] >= 1024.0 else f"{resid_mb[i]:.0f} MB"
            ax_a.text(
                x[i], recl_gib[i] + max(resid_gib[i] * 0.5, 0.18), lbl_res,
                ha="center", va="center", fontsize=9.0, fontweight="bold", color="#922B21",
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.78),
                zorder=6,
            )
        if nmr_vals[i] > 0 and recl_gib[i] >= 1.1:
            ax_a.text(
                x[i], min(recl_gib[i] * 0.42, 1.25), f"NMR=\n{nmr_vals[i]}",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color="white", zorder=5,
            )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([xl for _, xl, _, _ in items])
    ax_a.set_ylabel("Comm HBM / GPU (GiB)")
    ax_a.set_title("(a) Reclaimed vs. Residual HBM", pad=7)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)

    # ---------------- Panel (b): Suspend + Resume Latency ----------------
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], height_ratios=[0.28, 0.72], hspace=0.08)
    ax_bt = fig.add_subplot(gs_b[0])
    ax_bb = fig.add_subplot(gs_b[1], sharex=ax_bt)

    fast_vals = [tot_s[i] for i, (cid, _, _, _) in enumerate(items) if cid not in ("vcomm-base-bilateral", "vcomm-base")]
    y_split = max((max(fast_vals) * 1.42 if fast_vals else 3.2), 2.8)
    slow_vals = [v for v in tot_s if v > y_split]
    max_s = max(float(np.max(tot_s)), y_split + 3.0)
    top_lo = min(slow_vals) * 0.78 if slow_vals else y_split + 1.0
    top_lo = max(top_lo, y_split + 0.4)
    top_hi = max(max_s * 1.24, top_lo + 2.0)

    for ax in (ax_bt, ax_bb):
        ax.bar(x, susp_s, bw, color=C_SUSP, edgecolor="#0E3B22", lw=0.95, zorder=3)
        ax.bar(x, res_s, bw, bottom=susp_s, color=C_RES, edgecolor=C_OFFLOAD_EDGE, hatch="\\\\", lw=0.95, zorder=3)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle=":", alpha=0.4, zorder=0)

    ax_bt.spines["top"].set_visible(False)
    ax_bt.spines["bottom"].set_visible(False)
    ax_bt.tick_params(bottom=False, labelbottom=False)
    ax_bb.spines["top"].set_visible(False)

    ax_bb.set_ylim(0, y_split)
    ax_bt.set_ylim(top_lo, top_hi)
    _draw_break_marks(ax_bt, ax_bb)

    for i, (cid, _, _, _) in enumerate(items):
        sp_txt = ""
        if cid not in ("vcomm-base-bilateral", "vcomm-base") and tot_s[i] > 0:
            sp_txt = f"\n({base_tot_s / tot_s[i]:.2f}\u00d7\u2193)"
        if tot_s[i] > y_split:
            ax_bt.text(
                x[i], tot_s[i] + (top_hi - top_lo) * 0.06,
                f"{tot_s[i]:.1f}s{sp_txt}",
                ha="center", va="bottom", fontsize=10.0, fontweight="bold", color="#145A32",
            )
        else:
            ax_bb.text(
                x[i], tot_s[i] + y_split * 0.025,
                f"{tot_s[i]:.2f}s{sp_txt}",
                ha="center", va="bottom", fontsize=9.6, fontweight="bold", color="#145A32",
            )

    ax_bb.set_xticks(x)
    ax_bb.set_xticklabels([xl for _, xl, _, _ in items])
    ax_bt.set_title("(b) Suspend + Resume Latency", pad=7)

    # Top shared legend for (a) & (b)
    top_handles = [
        mpatches.Patch(facecolor=C_OFFLOAD, edgecolor=C_OFFLOAD_EDGE, label="VComm offloaded"),
        mpatches.Patch(facecolor=C_RESID, edgecolor=C_RESID_EDGE, hatch="///", label="Residual"),
        mpatches.Patch(facecolor=C_SUSP, edgecolor="#0E3B22", label="Suspend"),
        mpatches.Patch(facecolor=C_RES, edgecolor=C_OFFLOAD_EDGE, hatch="\\\\", label="Resume"),
    ]
    fig.legend(
        handles=top_handles, loc="upper center", bbox_to_anchor=(0.53, 0.985),
        ncol=4, frameon=True, edgecolor="#D5D8DC", columnspacing=1.3, handletextpad=0.5,
    )

    # ---------------- Panel (c): Resume Stage Breakdown ----------------
    ax_c = fig.add_subplot(outer[1, :])
    y_c = np.arange(n)[::-1]
    bh = 0.56

    nccl_ctrl, mr_reb, ep_buf, ep_bar, unprof, res_tot, nccl_res, ep_res = [], [], [], [], [], [], [], []
    for cid, _, _, r in items:
        r_tot = _f(r, "resume_ms")
        nr = _f(r, "nccl_res_ms")
        er = _f(r, "deepep_res_ms")
        pmr = _f(r, "pool_mr_ms")
        r1 = _f(r, "r1_ms")
        r23 = _f(r, "r2_3_ms")
        r4a = _f(r, "r4a_ms")
        r4b = _f(r, "r4b_ms")
        r5 = _f(r, "r5_ms")
        prof_nccl = r1 + r23 + r4a + r4b + r5
        mr_part = min(pmr, nr) if pmr > 0 else 0.0
        ctrl_part = max(0.0, min(prof_nccl, nr) - mr_part) if prof_nccl > 0 else max(0.0, nr - mr_part)

        eloc = _f(r, "ep_local_ms")
        epeer = _f(r, "ep_peers_ms")
        eb1 = _f(r, "ep_barrier1_ms")
        eb2 = _f(r, "ep_barrier2_ms")
        ep_buf_part = min(er, eloc + epeer)
        ep_bar_part = min(max(0.0, er - ep_buf_part), eb1 + eb2)
        rem_part = max(0.0, r_tot - (ctrl_part + mr_part + ep_buf_part + ep_bar_part))

        nccl_ctrl.append(ctrl_part)
        mr_reb.append(mr_part)
        ep_buf.append(ep_buf_part)
        ep_bar.append(ep_bar_part)
        unprof.append(rem_part)
        res_tot.append(r_tot)
        nccl_res.append(nr)
        ep_res.append(er)

    s1 = np.array(nccl_ctrl)
    s2 = np.array(mr_reb)
    s3 = np.array(ep_buf)
    s4 = np.array(ep_bar)
    s5 = np.array(unprof)

    ax_c.barh(y_c, s1, bh, color=C_NCCL_CTRL, edgecolor="#2471A3", lw=0.7, label="NCCL ctrl + AG")
    ax_c.barh(y_c, s2, bh, left=s1, color=C_MR_REBIND, edgecolor="#154360", lw=0.7, label="MR rebind")
    ax_c.barh(y_c, s3, bh, left=s1 + s2, color=C_EP_BUF, edgecolor="#7E5109", lw=0.7, label="DeepEP buffer")
    ax_c.barh(y_c, s4, bh, left=s1 + s2 + s3, color=C_EP_BAR, edgecolor="#9C640C", lw=0.7, label="DeepEP barriers")
    ax_c.barh(y_c, s5, bh, left=s1 + s2 + s3 + s4, color=C_UNPROF, edgecolor="#7F8C8D", lw=0.7, label="Not profiled")

    xmax_c = max(float(np.max(res_tot)) * 1.18, 2500.0)
    ax_c.set_xlim(0, xmax_c)
    for i in range(n):
        ep_str = f"EP {ep_res[i]:.0f}" if ep_res[i] > 0.5 else "EP pinned"
        lbl_c = f"{res_tot[i]:.0f} ms  (NCCL {nccl_res[i]:.0f} | {ep_str})"
        tx = min(res_tot[i] + xmax_c * 0.012, xmax_c * 0.62) if res_tot[i] < xmax_c * 0.55 else max(xmax_c * 0.45, res_tot[i] - xmax_c * 0.36)
        ty = y_c[i] + (0.34 if res_tot[i] >= xmax_c * 0.55 else 0.0)
        va = "bottom" if res_tot[i] >= xmax_c * 0.55 else "center"
        ax_c.text(
            res_tot[i] + xmax_c * 0.01 if res_tot[i] < xmax_c * 0.62 else res_tot[i] * 0.52,
            ty, lbl_c, ha="left" if res_tot[i] < xmax_c * 0.62 else "center",
            va=va, fontsize=9.8, fontweight="bold", color="#1C2833",
        )

    ax_c.set_ylim(-0.52, n - 0.32)
    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([yl for _, _, yl, _ in items])
    ax_c.set_xlabel("Resume stage time (ms)")
    ax_c.set_title("(c) Where the remaining time goes", pad=11)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_c.legend(loc="lower right", frameon=True, edgecolor="#D5D8DC", fontsize=9.4)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot 4-Group VComm Ablation Figure from CSV")
    ap.add_argument(
        "--csv",
        type=Path,
        default=SCRIPT_DIR / "vcomm_ablation_4n32g.csv",
        help="Path to vcomm_ablation_4n32g.csv exported from cluster",
    )
    ap.add_argument(
        "--out-prefix",
        type=Path,
        default=SCRIPT_DIR / "figures" / "fig_ablation_4n32g_4groups",
        help="Output path prefix without extension (pass paper_eval/figures/fig_ablation_4n32g to overwrite paper PDF)",
    )
    args = ap.parse_args()
    plot_ablation(args.csv, args.out_prefix.with_suffix(".pdf"), args.out_prefix.with_suffix(".png"))


if __name__ == "__main__":
    main()
