"""Generate publication-grade IEEE Fig 6: SSVEP Mechanism + DenoFlow Ablation & Cross-Task Cure."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def _f(val: str) -> float:
    try:
        return float(val)
    except Exception:
        return float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leaderboard-dir", type=Path, default=Path("leaderboard"))
    p.add_argument("--out-dir", type=Path, default=Path("leaderboard/paper_assets"))
    args = p.parse_args()

    harm_rows = _read_csv(args.leaderboard_dir / "ssvep_harmonic_retention_v1.csv")
    abl_rows = _read_csv(args.leaderboard_dir / "ssvep_denoflow_ablation_v1.csv")
    b31_rows = _read_csv(args.leaderboard_dir / "ssvep_interface_audit_v1.csv")
    ct_rows = _read_csv(args.leaderboard_dir / "denoflow_cross_task_v1.csv")
    v1_core = _read_csv(args.leaderboard_dir / "core3snr_results_v1.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.6,
        "legend.fontsize": 7.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.7), dpi=300)

    # ------------------------------------------------------------------
    # Panel A: Harmonic Retention (Clean ssvep_bench, h1..h4 amp ratio)
    # ------------------------------------------------------------------
    ax = axes[0]
    harm_methods = [
        ("EEGDnet", "Zero-Shot EEGDnet (1D)", "#d62728"),
        ("CT_DCENet", "Zero-Shot CT_DCENet (1D)", "#ff7f0e"),
        ("V1_SingleCh_PB_MSE", "V1: 1D SSVEP-Adapted", "#9467bd"),
        ("V3_DenoFlow_MC_ComplexSpec", "V3: DenoFlow-MC (Cross-DS)", "#1f77b4"),
        ("WithinSubj_DenoFlow_FLOW_CLS", "Within-Subj DenoFlow", "#2ca02c"),
    ]
    hm_idx = {(r["dataset"], r["condition"], r["method"]): r for r in harm_rows}
    x = np.arange(4)
    w = 0.155
    for i, (mkey, label, col) in enumerate(harm_methods):
        row = hm_idx.get(("ssvep_bench", "clean", mkey))
        if not row:
            continue
        vals = [_f(row.get(f"h{h}_amp_ratio", "nan")) for h in (1, 2, 3, 4)]
        ax.bar(x + (i - 2) * w, vals, width=w, label=label, color=col, alpha=0.92)
    ax.axhline(1.0, color="#333333", linestyle="--", linewidth=0.9, label="Ideal (1.0)")
    ax.set_xticks(x)
    ax.set_xticklabels([r"$f_0$", r"$2f_0$", r"$3f_0$", r"$4f_0$"])
    ax.set_ylim(0.0, 1.38)
    ax.set_ylabel("Amplitude Retention Ratio (Clean SSVEP)")
    ax.set_title("(a) Mechanism: Harmonic Erasure vs. Preservation")
    ax.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.9, columnspacing=0.8)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel B: Ablation Ladder on ssvep_bench In-Band [8-80 Hz] (all 4 artifacts)
    # ------------------------------------------------------------------
    ax = axes[1]
    dec_specs = [
        ("frozen_clean/none/FBCCA", "FBCCA (P1)", "#1f77b4"),
        ("frozen_clean/none/CNNFormer", "CNNFormer (P1)", "#ff7f0e"),
        ("frozen_clean/none/SSVEPformer", "SSVEPformer (P1)", "#2ca02c"),
    ]
    ladder = [
        ("b31", "EEGDnet", "Zero-Shot\nEEGDnet"),
        ("b31", "EEGDnet_pb6_90", "Zero-Shot\n+PB[6-90]"),
        ("abl", "V1_SingleCh_PB_MSE", "V1: 1D\nPB+MSE"),
        ("b31", "ASR", "ASR\n(Spatial)"),
        ("abl", "V2_DenoFlow_MC_Flow", "V2: MC\nFlow"),
        ("abl", "V3_DenoFlow_MC_ComplexSpec", "V3: MC+\nCompSpec"),
        ("abl", "V4_DenoFlow_MC_CLS", "V4: V3+\nAuxCLS"),
        ("abl", "WithinSubj_DenoFlow_FLOW_CLS", "Within\nFLOW_CLS"),
    ]
    b31_idx = {(r["dataset"], r["snr_mode"], r["artifact_group"], r["method"], r["decoder"]): _f(r["delta_vs_identity_pp"]) for r in b31_rows}
    abl_idx = {(r["eval_dataset"], r["snr_mode"], r["artifact_group"], r["method"], r["decoder"]): _f(r["delta_vs_noisy_pp"]) for r in abl_rows}

    lx = np.arange(len(ladder))
    lw = 0.25
    for j, (dk, dlabel, col) in enumerate(dec_specs):
        vals = []
        for src, mkey, _ in ladder:
            if src == "b31":
                v = b31_idx.get(("ssvep_bench", "inband_8_80", "all4", mkey, dk), float("nan"))
            else:
                v = abl_idx.get(("ssvep_bench", "inband_8_80", "all4", mkey, dk), float("nan"))
            vals.append(v)
        ax.bar(lx + (j - 1) * lw, vals, width=lw, label=dlabel, color=col, alpha=0.92)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(lx)
    ax.set_xticklabels([it[2] for it in ladder], fontsize=6.6)
    ax.set_ylabel("In-Band [8–80 Hz] Recovery vs. Noisy (pp)")
    ax.set_title("(b) First-Principles Ablation Ladder (SSVEP-Bench)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel C: Cross-Task Cure — v1.0 Zero-Shot EEGDnet vs Blind DenoFlow (P1)
    # ------------------------------------------------------------------
    ax = axes[2]

    def _v1_eegdnet_gain(task_name: str, ds_name: str, par_name: str, iface_filter: str = "") -> float:
        vals = []
        for r in v1_core:
            if r.get("task") != task_name or r.get("dataset") != ds_name or r.get("paradigm") != par_name:
                continue
            if r.get("protocol") != "frozen_clean" or r.get("model") != "EEGDnet":
                continue
            if iface_filter and r.get("interface") != iface_filter:
                continue
            vals.append(_f(r.get("plugin_gain", "nan")) * 100.0)
        return float(np.nanmean(vals)) if vals else float("nan")

    def _v1_eegdnet_clean(task_name: str, ds_name: str, par_name: str, iface_filter: str = "") -> float:
        vals = []
        for r in v1_core:
            if r.get("task") != task_name or r.get("dataset") != ds_name or r.get("paradigm") != par_name:
                continue
            if r.get("protocol") != "frozen_clean" or r.get("model") != "EEGDnet":
                continue
            if iface_filter and r.get("interface") != iface_filter:
                continue
            vals.append(_f(r.get("clean_preservation_gain", "nan")) * 100.0)
        return float(np.nanmean(vals)) if vals else float("nan")

    # SSVEP: deep decoders (CNNFormer + SSVEPformer) in-band on ssvep_bench
    v1_ssvep_gain = float(np.nanmean([
        b31_idx.get(("ssvep_bench", "inband_8_80", "all4", "EEGDnet", d), float("nan"))
        for d in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer")
    ]))
    df_ssvep_gain = float(np.nanmean([
        abl_idx.get(("ssvep_bench", "inband_8_80", "all4", "V3_DenoFlow_MC_ComplexSpec", d), float("nan"))
        for d in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer")
    ]))
    df_ssvep_clean = float(np.nanmean([
        _f(r["clean_delta_pp"]) for r in abl_rows
        if r["eval_dataset"] == "ssvep_bench" and r["method"] == "V3_DenoFlow_MC_ComplexSpec"
        and r["snr_mode"] == "inband_8_80" and r["artifact_group"] == "all4"
        and r["decoder"] in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer")
    ]))

    def _ct_vals(task_f: str, ds_f: str, par_sub: str, cond: str):
        sub = [
            r for r in ct_rows
            if r["task"] == task_f and r["dataset"] == ds_f and par_sub in r["paradigm"]
            and r["condition_group"] == cond and r["decoder"].startswith("frozen_clean/")
        ]
        if not sub:
            return float("nan"), float("nan")
        return float(np.nanmean([_f(r["delta_vs_noisy_pp"]) for r in sub])), float(np.nanmean([_f(r["clean_delta_pp"]) for r in sub]))

    mi_gain, mi_clean = _ct_vals("mi", "mi_bci", "cross_session", "standard_4art")
    mi_comp, _ = _ct_vals("mi", "mi_bci", "cross_session", "composite_EOG+EMG")
    mass_gain, mass_clean = _ct_vals("sleep", "mass_ss3", "sleepedf2mass", "standard_4art")
    sedf_gain, sedf_clean = _ct_vals("sleep", "sleepedf78", "mass2sleepedf", "standard_4art")

    # Compare v1.0 EEGDnet (generic) vs Blind DenoFlow across 4 cross-task benchmarks
    ct_labels = [
        "SSVEP-Bench\n(Deep P1, 9ch)",
        "MI BCIC-2a\n(LOSO, 22ch)",
        "Sleep MASS\n(Cross-DS, 1ch)",
        "Sleep-EDF\n(Cross-Mont., 1ch)",
    ]
    v1_gains = [
        v1_ssvep_gain,
        _v1_eegdnet_gain("mi", "mi_bci", "cross_session"),
        _v1_eegdnet_gain("sleep", "mass_ss3", "subject_wise", "generic"),
        _v1_eegdnet_gain("sleep", "sleepedf78", "subject_wise", "generic"),
    ]
    df_gains = [df_ssvep_gain, mi_gain, mass_gain, sedf_gain]
    df_cleans = [df_ssvep_clean, mi_clean, mass_clean, sedf_clean]

    cx = np.arange(len(ct_labels))
    cw = 0.26
    ax.bar(cx - cw, v1_gains, width=cw, label="v1.0 EEGDnet (Oracle, Generic)", color="#d62728", alpha=0.88)
    ax.bar(cx, df_gains, width=cw, label="Blind DenoFlow-ComplexSpec (P1)", color="#1f77b4", alpha=0.92)
    ax.bar(cx + cw, df_cleans, width=cw, label="DenoFlow Clean Δ (No α-Hack)", color="#7f7f7f", alpha=0.85)
    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(cx)
    ax.set_xticklabels(ct_labels, fontsize=7.0)
    ax.set_ylabel("Change vs. Noisy / Clean Baseline (pp)")
    ax.set_title("(c) Cross-Task Cure: v1.0 Oracle vs. Blind DenoFlow")
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        out_file = args.out_dir / f"fig6_ssvep_mechanism_and_denoflow.{ext}"
        fig.savefig(out_file, bbox_inches="tight")
        print(f"Saved {out_file}", flush=True)


if __name__ == "__main__":
    main()
