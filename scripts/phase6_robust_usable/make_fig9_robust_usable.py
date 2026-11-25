"""Generate IEEE Transactions Figure 9:
  (a) Universal SafeGate Rescue Across Clean-Theft, Burst-25%, BadCh-Pop & Stream-Mix
  (b) Unified Montage-Agnostic SpatialBandFlow Across 4 Tasks + 0.5 s High-ITR SSVEP
  (c) True Zero-Shot Cross-Hardware Transfer (22-ch BCIC-IV-2a -> 20-ch OpenBMI, N=54)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_table(csv_path: Path) -> Dict[Tuple[str, str], dict]:
    out: Dict[Tuple[str, str], dict] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["suite"], r["method"])] = r
    return out


def _val(tbl: Dict[Tuple[str, str], dict], suite: str, method: str, col: str) -> float:
    r = tbl.get((suite, method))
    if r is None or r.get(col, "") == "":
        return 0.0
    return float(r[col])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("leaderboard/phase6_robust_usable_v1.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("leaderboard/paper_assets"))
    args = ap.parse_args()

    tbl = _load_table(args.csv)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.45), dpi=300)
    fig.subplots_adjust(left=0.048, right=0.992, bottom=0.23, top=0.84, wspace=0.25)

    # ------------------------------------------------------------------
    # Panel (a): Universal SafeGate Rescue (Base vs. +SafeGate)
    # ------------------------------------------------------------------
    ax = axes[0]
    cases = [
        ("Sleep MASS\nClean Δ\n(Zero-Cal)", "Sleep_MASS_SS3_5Fold_P1", "BandRouteNet_EEGDN_Oracle", "BandRouteNet_EEGDN_Oracle+SafeGate", "clean_delta_pp"),
        ("Sleep EDF-78\nClean Δ\n(Zero-Cal)", "Sleep_EDF78_5Fold_P1", "BandRouteNet_EEGDN_Oracle", "BandRouteNet_EEGDN_Oracle+SafeGate", "clean_delta_pp"),
        ("SSVEP Bench\nBadCh-Pop\n(DenoFlow)", "SSVEP_Bench35_1p0s_P1", "DenoFlow_MC", "DenoFlow_MC+SafeGate", "badch_pop_gain_pp"),
        ("MI BCIC-2a\nBadCh-Pop\n(DenoFlow)", "MI_BCIC2a_9Subj_P1", "DenoFlow_MC", "DenoFlow_MC+SafeGate", "badch_pop_gain_pp"),
        ("Sleep EDF-78\nCore-3 Gain\n(DenoFlow)", "Sleep_EDF78_5Fold_P1", "DenoFlow_1D", "DenoFlow_1D+SafeGate", "core3_gain_pp"),
    ]
    x = np.arange(len(cases))
    w = 0.35
    b_vals = [_val(tbl, s, mb, c) for _, s, mb, _, c in cases]
    g_vals = [_val(tbl, s, mg, c) for _, s, _, mg, c in cases]

    bars1 = ax.bar(x - w / 2, b_vals, width=w, color="#C95B50", edgecolor="#222222", linewidth=0.6, label="Base Denoiser (Ungated)")
    bars2 = ax.bar(x + w / 2, g_vals, width=w, color="#1F77B4", edgecolor="#222222", linewidth=0.6, label="+ SafeGate Wrapper")
    ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cases], fontsize=7.3)
    ax.set_ylabel("Downstream Δ / Gain (pp)")
    ax.set_title("(a) Plug-and-Play SafeGate Rescue", fontweight="bold", pad=8)
    ymin_a = min(min(b_vals), min(g_vals), -5.0) * 1.25
    ymax_a = max(max(b_vals), max(g_vals), 8.0) * 1.30
    ax.set_ylim(ymin_a, ymax_a)
    for bar in list(bars1) + list(bars2):
        v = bar.get_height()
        va = "bottom" if v >= 0 else "top"
        dy = 1.0 if v >= 0 else -1.2
        ax.text(bar.get_x() + bar.get_width() / 2, v + dy, f"{v:+.1f}", ha="center", va=va, fontsize=6.6, fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (b): Montage-Agnostic SpatialBandFlow Across 5 Regimes (Composite Gain)
    # ------------------------------------------------------------------
    ax = axes[1]
    regimes = [
        ("SSVEP Bench\n(9-ch, N=35)", "SSVEP_Bench35_1p0s_P1", "DenoFlow_MC", "BandRouteNet_TaskBlind", "SpatialBandFlow+SafeGate"),
        ("SSVEP BETA\n(9-ch, N=70)", "SSVEP_BETA70_1p0s_P1", "DenoFlow_MC", "BandRouteNet_TaskBlind", "SpatialBandFlow+SafeGate"),
        ("MI BCIC-2a\n(22-ch, N=9)", "MI_BCIC2a_9Subj_P1", "DenoFlow_MC", "BandRouteNet_TaskBlind", "SpatialBandFlow"),
        ("DEAP P1\n(28-ch, N=20)", "Emotion_DEAP_20Subj_P1", "DenoFlow_MC", "BandRouteNet_TaskBlind", "SpatialBandFlow"),
        ("Sleep MASS\n(1-ch, N=5)", "Sleep_MASS_SS3_5Fold_P1", "DenoFlow_1D", "BandRouteNet_TaskBlind", "SpatialBandFlow_1D+SafeGate"),
    ]
    xb = np.arange(len(regimes))
    wb = 0.25
    v_df = [_val(tbl, s, m1, "comp_gain_pp") for _, s, m1, _, _ in regimes]
    v_br = [_val(tbl, s, m2, "comp_gain_pp") for _, s, _, m2, _ in regimes]
    v_sb = [_val(tbl, s, m3, "comp_gain_pp") for _, s, _, _, m3 in regimes]

    ax.bar(xb - wb, v_df, width=wb, color="#4C78A8", edgecolor="#222222", linewidth=0.55, label="DenoFlow (Fixed-C)")
    ax.bar(xb, v_br, width=wb, color="#F58518", edgecolor="#222222", linewidth=0.55, label="BandRouteNet (1-ch)")
    b3 = ax.bar(xb + wb, v_sb, width=wb, color="#2CA02C", edgecolor="#222222", linewidth=0.55, label="SpatialBandFlow (Any-C)")
    ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=7.3)
    ax.set_ylabel("Composite EOG+EMG Gain (pp)")
    ax.set_title("(b) Unified Any-Montage SpatialBandFlow", fontweight="bold", pad=8)
    ymin_b = min(min(v_df), min(v_br), min(v_sb), -1.0) * 1.30 - 0.8
    ymax_b = max(max(v_df), max(v_br), max(v_sb), 5.0) * 1.42
    ax.set_ylim(ymin_b, ymax_b)
    for bar in b3:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + (0.45 if v >= 0 else -0.8), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=6.7, color="#176117", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    # ------------------------------------------------------------------
    # Panel (c): OpenBMI 54-Subject Cross-Hardware Transfer (22-ch -> 20-ch)
    # ------------------------------------------------------------------
    ax = axes[2]
    ob_methods = [
        ("EEGDnet\n(Oracle)", "EEGDnet_Oracle"),
        ("ASR\n(Calib.)", "ASR"),
        ("BandRouteNet\nZero-Shot", "BandRouteNet_ZeroShot_BCIC2a"),
        ("SpatialBF\nZero-Shot\n(22->20ch)", "SpatialBandFlow_ZeroShot+SafeGate"),
        ("SpatialBF\nOpenBMI-CV\n+SafeGate", "SpatialBandFlow_OpenBMI_CV+SafeGate"),
    ]
    xc = np.arange(len(ob_methods))
    wc = 0.25
    ob_core = [_val(tbl, "MI_OpenBMI_54Subj_P1", m, "comp_gain_pp") for _, m in ob_methods]
    ob_bad = [_val(tbl, "MI_OpenBMI_54Subj_P1", m, "badch_pop_gain_pp") for _, m in ob_methods]
    ob_str = [_val(tbl, "MI_OpenBMI_54Subj_P1", m, "stream_gain_pp") for _, m in ob_methods]

    ax.bar(xc - wc, ob_core, width=wc, color="#59A14F", edgecolor="#222222", linewidth=0.55, label="Composite Gain")
    bc2 = ax.bar(xc, ob_bad, width=wc, color="#E15759", edgecolor="#222222", linewidth=0.55, label="BadCh-Pop Gain")
    bc3 = ax.bar(xc + wc, ob_str, width=wc, color="#2B5C8F", edgecolor="#222222", linewidth=0.55, label="Stream-Mix Utility")
    ax.axhline(0.0, color="#333333", linewidth=0.8, linestyle="--")
    ax.set_xticks(xc)
    ax.set_xticklabels([lbl for lbl, _ in ob_methods], fontsize=7.3)
    ax.set_ylabel("OpenBMI Downstream Gain (pp, N=54)")
    ax.set_title("(c) Cross-Hardware MI Transfer (22->20 ch)", fontweight="bold", pad=8)
    ymin_c = -1.2
    ymax_c = max(max(ob_core), max(ob_bad), max(ob_str), 4.0) * 1.36
    ax.set_ylim(ymin_c, ymax_c)
    for bar in bc2:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.30, f"{v:+.1f}", ha="center", va="bottom", fontsize=6.5, color="#8C1D1F", fontweight="bold")
    for bar in bc3:
        v = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.30, f"{v:+.1f}", ha="center", va="bottom", fontsize=6.5, color="#163A5F", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pdf_p = args.out_dir / "fig9_safegate_and_spatial_bandflow.pdf"
    png_p = args.out_dir / "fig9_safegate_and_spatial_bandflow.png"
    fig.savefig(pdf_p)
    fig.savefig(png_p, dpi=300)
    plt.close(fig)
    print(f"Saved {pdf_p} and {png_p}")


if __name__ == "__main__":
    main()
