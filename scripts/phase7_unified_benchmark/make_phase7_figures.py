"""Generate publication-grade IEEE Transactions vector figures for Phase 7 Unified Benchmark."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NEURAL_ALL = [
    "SimpleCNN", "ResCNN", "EEGDnet", "EEGIFNet", "CT_DCENet",
    "DuoCL", "GCTNet", "EEGDiR", "EEGDfus", "STAND_Net", "BandRouteNet",
    "DenoFlow_1D", "Diff_ADN", "MTGNet",
]

TASK_SUBS = [
    ("MI", "mi_bci/cross_session", "MI (BCIC-IV-2a, 22-ch)"),
    ("Emotion", "DEAP", "Emotion (DEAP, 28-ch)"),
    ("Sleep", "sleep_sleepedf2mass", "Sleep (MASS-SS3, 1-ch)"),
    ("SSVEP", "ssvep_ssvep_bench/inband_8_80_deep", "SSVEP Deep (Bench-40, 9-ch)"),
]


def _plot_track1_vs_track2(df: pd.DataFrame, out_dir: Path) -> None:
    p1 = df[df["protocol"] == "frozen_clean"]
    present = set(p1["model"].unique())
    neural = [m for m in NEURAL_ALL if m in present]
    fig, axes = plt.subplots(1, 4, figsize=(14.0, max(4.4, 0.38 * len(neural))), sharey=True)
    y = np.arange(len(neural))

    for ax, (task, sub, title) in zip(axes, TASK_SUBS):
        g1 = p1[(p1["run_tag"] == "track1_zs_aligned") & (p1["subtask"] == sub)].set_index("model")
        g2 = p1[(p1["run_tag"] == "track2_ft_aligned") & (p1["subtask"] == sub)].set_index("model")
        v1 = [float(g1.loc[m, "gain_pp"]) if m in g1.index else np.nan for m in neural]
        v2 = [float(g2.loc[m, "gain_pp"]) if m in g2.index else np.nan for m in neural]

        ax.axvline(0.0, color="#222222", lw=0.9, ls="--", zorder=1)
        # Reference vertical lines for ASR (spatial classical) and DenoFlow_MC (multi-channel neural)
        if "ASR" in g1.index:
            asr_v = float(g1.loc["ASR", "gain_pp"])
            ax.axvline(asr_v, color="#2F855A", lw=1.2, ls=":", label="ASR (Spatial Classical)" if task == "MI" else None)
        if "DenoFlow_MC" in g2.index:
            df_v = float(g2.loc["DenoFlow_MC", "gain_pp"])
            ax.axvline(df_v, color="#805AD5", lw=1.4, ls="-.", label="DenoFlow-MC (Multi-Ch Ref)" if task == "MI" else None)

        for i in range(len(neural)):
            if np.isfinite(v1[i]) and np.isfinite(v2[i]):
                col = "#2B6CB0" if v2[i] >= v1[i] else "#C53030"
                ax.plot([v1[i], v2[i]], [y[i], y[i]], color=col, lw=1.5, alpha=0.75, zorder=2)
        ax.scatter(v1, y, color="#C44E52", s=36, label="Track 1: Zero-Shot (Aligned)" if task == "MI" else None, zorder=3)
        ax.scatter(v2, y, color="#2B6CB0", s=40, marker="D", label="Track 2: Cross-Subj. Fine-Tuned" if task == "MI" else None, zorder=4)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel(r"P1 Downstream Gain $\Delta_{\mathrm{plugin}}$ (pp)")
        ax.set_yticks(y)
        ax.set_yticklabels([m.replace("_", "-") for m in neural])

    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "fig1_track1_vs_track2_v2.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_track1_vs_track2_v2.png", bbox_inches="tight")
    plt.close(fig)


def _plot_ablation_ladder(df: pd.DataFrame, out_dir: Path) -> None:
    p1 = df[df["protocol"] == "frozen_clean"]
    ab_models = ["ResCNN", "EEGDnet", "EEGIFNet", "CT_DCENet", "GCTNet"]
    stages = [
        ("ablation_zs_raw", "1. Raw ZS\n(No PB)"),
        ("track1_zs_aligned", "2. +Task\nPassband"),
        ("ablation_ft_mse_pc", "3. +Task FT\n(Per-Ch MSE)"),
        ("ablation_ft_spec_trms", "4. Trial-RMS\n+Spec (1D)"),
    ]
    tasks = [
        ("mi_bci/cross_session", "MI (BCIC-IV-2a)"),
        ("ssvep_ssvep_bench/inband_8_80_deep", "SSVEP Deep (CNNFormer/SSVEPformer)"),
        ("sleep_sleepedf2mass", "Sleep (MASS-SS3)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    colors = ["#8C564B", "#DD8452", "#2B6CB0", "#C44E52"]

    for ax, (sub, title) in zip(axes, tasks):
        xs, means, errs, labels_use, cols_use = [], [], [], [], []
        for idx, (tag, lbl) in enumerate(stages):
            g = p1[(p1["run_tag"] == tag) & (p1["subtask"] == sub) & (p1["model"].isin(ab_models))]
            if len(g) == 0:
                continue
            xs.append(len(xs))
            means.append(float(g["gain_pp"].mean()))
            errs.append(float(g["gain_pp"].std(ddof=1)) if len(g) > 1 else 0.0)
            labels_use.append(lbl)
            cols_use.append(colors[idx])
        if not xs:
            continue
        bars = ax.bar(xs, means, yerr=errs, capsize=3, color=cols_use, alpha=0.90, edgecolor="#222222", lw=0.6)
        ax.axhline(0.0, color="#222222", lw=0.8, ls="--")
        y_hi = max(m + e for m, e in zip(means, errs))
        y_lo = min(m - e for m, e in zip(means, errs))
        span = max(y_hi - y_lo, 4.0)
        pad = 0.04 * span
        ax.set_ylim(min(y_lo - 0.16 * span, -0.1 * span), max(y_hi + 0.16 * span, 0.1 * span))
        for b, m, e in zip(bars, means, errs):
            if m >= 0:
                ax.text(b.get_x() + b.get_width() / 2.0, m + e + pad, f"{m:+.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
            else:
                ax.text(b.get_x() + b.get_width() / 2.0, m - e - pad, f"{m:+.1f}", ha="center", va="top", fontsize=7.8, fontweight="bold")
        ax.set_xticks(xs)
        ax.set_xticklabels(labels_use, fontsize=7.5)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(r"5-Model Mean P1 Gain (pp)")

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_preprocessing_ablation_v2.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_preprocessing_ablation_v2.png", bbox_inches="tight")
    plt.close(fig)


def _plot_signal_vs_downstream(df: pd.DataFrame, out_dir: Path) -> None:
    p1 = df[(df["protocol"] == "frozen_clean") & (df["run_tag"].isin(["track1_zs_aligned", "track2_ft_aligned"]))]
    fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.3))
    for ax, (_, sub, title) in zip(axes, TASK_SUBS):
        g = p1[p1["subtask"] == sub].dropna(subset=["cc", "gain_pp"])
        for tag, col, mk, lbl in [
            ("track1_zs_aligned", "#C44E52", "o", "Track 1: Zero-Shot"),
            ("track2_ft_aligned", "#2B6CB0", "D", "Track 2: Cross-Subj. Fine-Tuned"),
        ]:
            gt = g[g["run_tag"] == tag]
            if len(gt):
                ax.scatter(gt["cc"], gt["gain_pp"], c=col, marker=mk, s=30, alpha=0.88, edgecolors="#222222", lw=0.35, label=lbl)
        if len(g) >= 4:
            rho = float(g["cc"].corr(g["gain_pp"], method="spearman"))
            ax.text(
                0.04, 0.94, rf"Spearman $\rho={rho:+.2f}$",
                transform=ax.transAxes, ha="left", va="top", fontsize=7.6,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CCCCCC", alpha=0.9),
            )
        ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Waveform Correlation (CC)")
        ax.set_ylabel(r"P1 Gain $\Delta_{\mathrm{plugin}}$ (pp)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fig3_signal_vs_downstream_v2.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_signal_vs_downstream_v2.png", bbox_inches="tight")
    plt.close(fig)


def _plot_efficiency_pareto(df: pd.DataFrame, out_dir: Path) -> None:
    p1 = df[(df["protocol"] == "frozen_clean") & (df["run_tag"] == "track2_ft_aligned")]
    subs = [s for _, s, _ in TASK_SUBS]
    g = p1[p1["subtask"].isin(subs)].groupby("model", as_index=False).agg(
        mean_gain=("gain_pp", "mean"),
        mean_clean=("clean_pres_pp", "mean"),
        mean_lat=("lat_ms", "mean"),
        params=("params", "first"),
        n_tasks=("subtask", "nunique"),
    ).dropna(subset=["mean_gain", "mean_lat"])
    g = g[g["n_tasks"] == 4].copy()
    if len(g) == 0:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    sizes = np.clip(np.sqrt(g["params"].fillna(2e5) / 1e4) * 11.0, 38, 320)
    sc = ax.scatter(
        g["mean_lat"], g["mean_gain"], s=sizes, c=g["mean_clean"],
        cmap="RdYlGn", vmin=-8.0, vmax=1.0, edgecolors="#222222", lw=0.8, alpha=0.92, zorder=3,
    )
    # Non-overlapping curated offsets (dx_pt, dy_pt, ha)
    offsets = {
        "DenoFlow_MC":  (10, 2, "left"),
        "Diff_ADN":     (0, 14, "center"),
        "DenoFlow_1D":  (10, -14, "left"),
        "BandRouteNet": (0, 14, "center"),
        "STAND_Net":    (0, -18, "center"),
        "MTGNet":       (0, 16, "center"),
        "GCTNet":       (0, -20, "center"),
        "ResCNN":       (12, 16, "left"),
        "SimpleCNN":    (14, 1, "left"),
        "EEGIFNet":     (-12, 12, "right"),
        "EEGDiR":       (12, -13, "left"),
        "EEGDnet":      (-10, -12, "right"),
        "CT_DCENet":    (10, -4, "left"),
        "DuoCL":        (10, -2, "left"),
        "EEGDfus":      (-10, 6, "right"),
    }
    for _, r in g.iterrows():
        m = str(r["model"])
        lbl = m.replace("_", "-")
        dx, dy, ha = offsets.get(m, (8, 4, "left"))
        ax.annotate(
            lbl, (r["mean_lat"], r["mean_gain"]),
            xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=7.6,
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.55, shrinkA=0, shrinkB=4),
        )
    ax.set_xscale("log")
    x_min, x_max = float(g["mean_lat"].min()), float(g["mean_lat"].max())
    ax.set_xlim(x_min * 0.65, x_max * 1.9)
    ax.set_ylim(float(g["mean_gain"].min()) - 1.5, float(g["mean_gain"].max()) + 1.8)
    ax.axhline(0.0, color="#333333", lw=0.8, ls="--")
    ax.set_xlabel("Mean Inference Latency per Trial/Epoch across 4 Tasks (ms, log scale)")
    ax.set_ylabel("4-Task Mean P1 Downstream Gain (pp)")
    ax.set_title("Accuracy–Latency–Clean-Safety Pareto Frontier (Track 2, 4-Task Mean)", fontweight="bold")
    fig.colorbar(sc, ax=ax, label=r"Mean Clean Distortion $\Delta_{\mathrm{clean}}$ (pp)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig4_efficiency_pareto_v2.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig4_efficiency_pareto_v2.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=package_root() / "leaderboard/unified_benchmark_v2_all.csv")
    ap.add_argument("--out-dir", type=Path, default=paths().output_root / "phase7_figures")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _plot_track1_vs_track2(df, args.out_dir)
    _plot_ablation_ladder(df, args.out_dir)
    _plot_signal_vs_downstream(df, args.out_dir)
    _plot_efficiency_pareto(df, args.out_dir)
    print(f"Saved Phase 7 figures to {args.out_dir}")


if __name__ == "__main__":
    main()
