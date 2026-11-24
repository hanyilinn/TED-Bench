"""Generate publication-grade IEEE Fig 8: Cross-Paradigm Regime Specialization,
2x2 Factorial Disentanglement (Spatial Geometry x ComplexSpec Loss), and High-Density Pareto Frontier.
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


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as h:
        return list(csv.DictReader(h))


def _f(val: object) -> float:
    try:
        return float(val)  # type: ignore[arg-type]
    except Exception:
        return float("nan")


def _mean(vals: List[float]) -> float:
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leaderboard-dir", type=Path, default=Path("leaderboard"))
    p.add_argument("--out-dir", type=Path, default=Path("leaderboard/paper_assets"))
    args = p.parse_args()

    p5 = _read_csv(args.leaderboard_dir / "phase5_bandroutenet_vs_denoflow_v1.csv")
    abl = _read_csv(args.leaderboard_dir / "ssvep_denoflow_ablation_v1.csv")
    ct = _read_csv(args.leaderboard_dir / "denoflow_cross_task_v1.csv")
    eff = _read_csv(args.leaderboard_dir / "efficiency_benchmark.csv")
    stress = _read_csv(args.leaderboard_dir / "stress_test_results_v1.csv")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.6,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 4.9), dpi=300)

    # Helper lookups
    def _p5_val(task: str, ds: str, par_sub: str, method: str, dec_filter, col: str = "all4_gain_pp") -> float:
        vals = [
            _f(r.get(col, "nan"))
            for r in p5
            if r.get("task") == task
            and r.get("dataset") == ds
            and par_sub in r.get("paradigm", "")
            and r.get("method") == method
            and dec_filter(r.get("decoder", ""))
        ]
        return _mean(vals)

    def _abl_val(eval_ds: str, method: str, snr_mode: str, ag: str, dec_filter, col: str = "delta_vs_noisy_pp") -> float:
        vals = [
            _f(r.get(col, "nan"))
            for r in abl
            if r.get("eval_dataset") == eval_ds
            and r.get("method") == method
            and r.get("snr_mode") == snr_mode
            and r.get("artifact_group") == ag
            and dec_filter(r.get("decoder", ""))
        ]
        return _mean(vals)

    def _ct_val(task: str, ds: str, par_sub: str, cond: str, dec_filter, col: str = "delta_vs_noisy_pp") -> float:
        vals = [
            _f(r.get(col, "nan"))
            for r in ct
            if r.get("task") == task
            and r.get("dataset") == ds
            and par_sub in r.get("paradigm", "")
            and r.get("condition_group") == cond
            and dec_filter(r.get("decoder", ""))
        ]
        return _mean(vals)

    is_ssvep_deep = lambda d: d in ("frozen_clean/none/CNNFormer", "frozen_clean/none/SSVEPformer")
    is_fc = lambda d: d.startswith("frozen_clean")

    # ------------------------------------------------------------------
    # Panel (a): Symmetric 2-vs-2 Physiological Regime Split (6 Cohorts)
    # ------------------------------------------------------------------
    ax = axes[0]
    cohorts = [
        "SSVEP Bench\n(9ch, N=35)",
        "SSVEP BETA\n(9ch, N=70)",
        "MI BCIC-2a\n(22ch, N=9)",
        "Sleep MASS\n(1ch, N=5)",
        "Sleep EDF78\n(1ch, N=5)",
        "Emotion DEAP\n(28ch, N=20)",
    ]

    br_mse = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "BandRouteNet_TaskBlind", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "BandRouteNet_TaskBlind", is_ssvep_deep),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_TaskBlind", is_fc),
        _p5_val("sleep", "mass_ss3", "sleepedf2mass", "BandRouteNet_TaskBlind", is_fc),
        _p5_val("sleep", "sleepedf78", "mass2sleepedf", "BandRouteNet_TaskBlind", is_fc),
        _p5_val("emotion", "DEAP", "cross_subject_5fold", "BandRouteNet_TaskBlind", lambda d: d == "frozen_clean/ALL_4FAM"),
    ]
    df_cspec = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "DenoFlow_MC_ComplexSpec", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "DenoFlow_MC_ComplexSpec", is_ssvep_deep),
        _p5_val("mi", "mi_bci", "cross_session", "DenoFlow_MC_ComplexSpec", is_fc),
        _p5_val("sleep", "mass_ss3", "sleepedf2mass", "DenoFlow_1D_ComplexSpec", is_fc),
        _p5_val("sleep", "sleepedf78", "mass2sleepedf", "DenoFlow_1D_ComplexSpec", is_fc),
        _p5_val("emotion", "DEAP", "cross_subject_5fold", "DenoFlow_MC_ComplexSpec", lambda d: d == "frozen_clean/ALL_4FAM"),
    ]
    br_oracle = [
        _p5_val("ssvep", "ssvep_bench", "eegdn_zero_shot|inband_8_80", "BandRouteNet_EEGDN_Oracle", is_ssvep_deep),
        float("nan"),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_EEGDN_Oracle", is_fc),
        _p5_val("sleep", "mass_ss3", "eegdn_zero_shot", "BandRouteNet_EEGDN_Oracle", is_fc),
        float("nan"),
        float("nan"),
    ]

    ax.axvspan(-0.5, 2.5, color="#e8f1fa", alpha=0.55, zorder=0)
    ax.axvspan(2.5, 5.5, color="#fdf0e6", alpha=0.55, zorder=0)
    ax.axvline(2.5, color="#666666", linestyle="--", linewidth=0.9)

    x = np.arange(len(cohorts))
    w = 0.26
    for i in range(len(cohorts)):
        if np.isfinite(br_oracle[i]):
            ax.bar(
                x[i] - w,
                br_oracle[i],
                width=w,
                color="#8c8c8c",
                alpha=0.88,
                label="BandRouteNet (EEGDN Zero-Shot)" if i == 0 else None,
            )
    b1 = ax.bar(x, br_mse, width=w, color="#d95f02", alpha=0.92, label="BandRouteNet-TaskBlind (1D 6-Band)")
    b2 = ax.bar(x + w, df_cspec, width=w, color="#1f77b4", alpha=0.92, label="DenoFlow+ComplexSpec (MC / 1D Flow)")

    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            if np.isfinite(h):
                va = "bottom" if h >= 0 else "top"
                dy = 0.35 if h >= 0 else -0.45
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=6.4, fontweight="bold")

    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cohorts, fontsize=7.2)
    ax.set_ylim(-8.2, 23.0)
    ax.set_ylabel("Plug-and-Play P1 Downstream Gain (pp)")
    ax.set_title("(a) 2-vs-2 Physiological Regime Split (Zero Target Leakage)")
    ax.text(1.0, 21.3, "Spatially Coupled / Harmonic\n(DenoFlow-MC Wins)", ha="center", va="top", fontsize=7.1, color="#124e78", fontweight="bold")
    ax.text(4.0, 21.3, "1-Ch Slow-Wave / Envelope\n(BandRouteNet Wins)", ha="center", va="top", fontsize=7.1, color="#993d00", fontweight="bold")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel (b): 2x2 Factorial Disentanglement (Spatial Geometry x Loss)
    # ------------------------------------------------------------------
    ax = axes[1]
    fac_groups = [
        "SSVEP Bench\n(Deep P1, 9ch)",
        "SSVEP BETA\n(Deep P1, 9ch)",
        "MI BCIC-2a\n(P1 All-4, 22ch)",
        "MI BCIC-2a\n(Comp EOG+EMG)",
        "Sleep MASS\n(P1 All-4, 1ch)",
    ]

    v_1d_mse = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "BandRouteNet_TaskBlind", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "BandRouteNet_TaskBlind", is_ssvep_deep),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_TaskBlind", is_fc),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_TaskBlind", is_fc, col="composite_gain_pp"),
        _p5_val("sleep", "mass_ss3", "sleepedf2mass", "BandRouteNet_TaskBlind", is_fc),
    ]
    v_1d_cspec = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "BandRouteNet_TaskBlind_ComplexSpec", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "BandRouteNet_TaskBlind_ComplexSpec", is_ssvep_deep),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_TaskBlind_ComplexSpec", is_fc),
        _p5_val("mi", "mi_bci", "cross_session", "BandRouteNet_TaskBlind_ComplexSpec", is_fc, col="composite_gain_pp"),
        _p5_val("sleep", "mass_ss3", "sleepedf2mass", "BandRouteNet_TaskBlind_ComplexSpec", is_fc),
    ]
    v_mc_mse = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "DenoFlow_MC_Flow_MSE", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "DenoFlow_MC_Flow_MSE", is_ssvep_deep),
        float("nan"),
        float("nan"),
        float("nan"),
    ]
    v_mc_cspec = [
        _p5_val("ssvep", "ssvep_bench", "beta2bench|inband_8_80", "DenoFlow_MC_ComplexSpec", is_ssvep_deep),
        _p5_val("ssvep", "ssvep_beta", "bench2beta|inband_8_80", "DenoFlow_MC_ComplexSpec", is_ssvep_deep),
        _p5_val("mi", "mi_bci", "cross_session", "DenoFlow_MC_ComplexSpec", is_fc),
        _p5_val("mi", "mi_bci", "cross_session", "DenoFlow_MC_ComplexSpec", is_fc, col="composite_gain_pp"),
        _p5_val("sleep", "mass_ss3", "sleepedf2mass", "DenoFlow_1D_ComplexSpec", is_fc),
    ]

    fx = np.arange(len(fac_groups))
    fw = 0.20
    r1 = ax.bar(fx - 1.5 * fw, v_1d_mse, width=fw, color="#d95f02", alpha=0.90, label="1D BandRouteNet (Time MSE)")
    r2 = ax.bar(fx - 0.5 * fw, v_1d_cspec, width=fw, color="#fdae61", edgecolor="#a63603", linewidth=0.7, alpha=0.95, label="1D BandRouteNet (+ComplexSpec)")
    for i in range(len(fac_groups)):
        if np.isfinite(v_mc_mse[i]):
            ax.bar(
                fx[i] + 0.5 * fw,
                v_mc_mse[i],
                width=fw,
                color="#6baed6",
                alpha=0.92,
                label="MC DenoFlow (Flow MSE Only)" if i == 0 else None,
            )
    # Shift MC+ComplexSpec slightly closer where v_mc_mse is absent so bars look tight
    mc_x = [fx[i] + (1.5 * fw if np.isfinite(v_mc_mse[i]) else 0.5 * fw) for i in range(len(fac_groups))]
    r4 = ax.bar(mc_x, v_mc_cspec, width=fw, color="#1f77b4", alpha=0.95, label="MC/1D DenoFlow (+ComplexSpec)")

    for bars in (r1, r2, r4):
        for rect in bars:
            h = rect.get_height()
            if np.isfinite(h):
                va = "bottom" if h >= 0 else "top"
                dy = 0.30 if h >= 0 else -0.40
                ax.text(rect.get_x() + rect.get_width() / 2.0, h + dy, f"{h:+.1f}", ha="center", va=va, fontsize=6.1, fontweight="bold")

    ax.axhline(0.0, color="#222222", linewidth=0.9)
    ax.set_xticks(fx)
    ax.set_xticklabels(fac_groups, fontsize=7.1)
    ax.set_ylim(-5.2, 23.0)
    ax.set_ylabel("Downstream Gain vs. Noisy (pp)")
    ax.set_title("(b) 2×2 Factorial: Spatial Geometry vs. ComplexSpec Loss")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.5)
    ax.grid(axis="y", alpha=0.25)

    # ------------------------------------------------------------------
    # Panel (c): High-Density 28-Ch DEAP Accuracy-Latency Pareto Frontier
    # ------------------------------------------------------------------
    ax = axes[2]
    eff_deap = {r["model"]: _f(r["latency_ms_per_trial"]) for r in eff if r.get("task") == "emotion"}

    def _deap_comp(model_prefix: str) -> float:
        vals = [
            _f(r.get("plugin_gain", "nan")) * 100.0
            for r in stress
            if r.get("task") == "emotion"
            and r.get("scenario") == "composite_EOG_EMG"
            and (r.get("method", "") == model_prefix or r.get("method", "").startswith(model_prefix + "@"))
        ]
        return _mean(vals)

    pts = [
        ("BandpassNotch\n(Blind 1D)", eff_deap.get("BandpassNotch", 9.99), _deap_comp("BandpassNotch"), "#2ca02c", "s", (6, 4)),
        ("ASR\n(Blind Spatial)", eff_deap.get("ASR", 26.78), _deap_comp("ASR"), "#17becf", "D", (-14, 7)),
        ("WaveletBayes", eff_deap.get("WaveletBayes", 7.95), _deap_comp("WaveletBayes"), "#7f7f7f", "^", (6, -8)),
        ("EEGDnet\n(Oracle 1D)", eff_deap.get("EEGDnet", 94.91), _deap_comp("EEGDnet"), "#d62728", "v", (6, 3)),
        ("ResCNN\n(Oracle 1D)", eff_deap.get("ResCNN", 92.90), _deap_comp("ResCNN"), "#e377c2", "v", (6, -10)),
        ("CT_DCENet\n(Oracle 1D)", eff_deap.get("CT_DCENet", 191.32), _deap_comp("CT_DCENet"), "#8c564b", "v", (-18, -14)),
        (
            "DenoFlow-MC (28-ch)\n[56.7 ms, 12.3× faster]",
            _p5_val("emotion", "DEAP", "cross_subject_5fold", "DenoFlow_MC_ComplexSpec", lambda d: d == "frozen_clean/ALL_4FAM", col="latency_ms"),
            _p5_val("emotion", "DEAP", "cross_subject_5fold", "DenoFlow_MC_ComplexSpec", lambda d: d == "frozen_clean/ALL_4FAM", col="composite_gain_pp"),
            "#1f77b4",
            "*",
            (-42, -22),
        ),
        (
            "BandRouteNet (1D×28)\n[699.6 ms, +10.2 pp]",
            _p5_val("emotion", "DEAP", "cross_subject_5fold", "BandRouteNet_TaskBlind", lambda d: d == "frozen_clean/ALL_4FAM", col="latency_ms"),
            _p5_val("emotion", "DEAP", "cross_subject_5fold", "BandRouteNet_TaskBlind", lambda d: d == "frozen_clean/ALL_4FAM", col="composite_gain_pp"),
            "#d95f02",
            "o",
            (-92, -16),
        ),
    ]

    for label, lx_ms, gy_pp, col, mk, offset in pts:
        if not (np.isfinite(lx_ms) and np.isfinite(gy_pp)):
            continue
        sz = 135 if mk == "*" else (75 if mk in ("o", "D") else 52)
        ax.scatter([lx_ms], [gy_pp], s=sz, c=col, marker=mk, edgecolors="#222222", linewidths=0.6, zorder=4)
        ax.annotate(
            label,
            (lx_ms, gy_pp),
            xytext=offset,
            textcoords="offset points",
            fontsize=6.6,
            fontweight="bold" if mk in ("*", "o") else "normal",
            color=col if mk in ("*", "o") else "#222222",
        )

    ax.axhline(0.0, color="#222222", linestyle="--", linewidth=0.85)
    ax.set_xscale("log")
    ax.set_xlim(5.0, 1400.0)
    ax.set_ylim(-14.5, 13.0)
    ax.set_xlabel("GPU/CPU Latency per 60 s 28-Ch DEAP Trial (ms, log scale)")
    ax.set_ylabel("Blind Composite EOG+EMG Gain (pp)")
    ax.set_title("(c) High-Density (28-Ch) Composite Stress vs. Latency Frontier")
    ax.grid(True, which="both", alpha=0.22)

    fig.tight_layout(pad=1.15)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pdf_out = args.out_dir / "fig8_bandroutenet_vs_denoflow_regime_map.pdf"
    png_out = args.out_dir / "fig8_bandroutenet_vs_denoflow_regime_map.png"
    fig.savefig(pdf_out, bbox_inches="tight")
    fig.savefig(png_out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Fig. 8 -> {pdf_out} & {png_out}", flush=True)


if __name__ == "__main__":
    main()
