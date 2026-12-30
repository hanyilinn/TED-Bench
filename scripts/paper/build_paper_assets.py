"""Generate publication-ready IEEE TNSRE/TBME/JBHI vector figures and formatted summary tables."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "EEGDnet": "#1f77b4",
    "EEGIFNet": "#2ca02c",
    "SimpleCNN": "#ff7f0e",
    "ResCNN": "#9467bd",
    "CT_DCENet": "#d62728",
    "BandpassNotch": "#17becf",
    "WaveletBayes": "#8c564b",
    "ASR": "#e377c2",
    "ICA_ICLabel": "#7f7f7f",
    "Identity": "#222222",
}


def _configure_ieee_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "figure.dpi": 200,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def plot_efficiency_pareto(eff_csv: Path, core_csv: Path, out_dir: Path) -> None:
    if not eff_csv.is_file() or not core_csv.is_file():
        return
    eff = pd.read_csv(eff_csv)
    core = pd.read_csv(core_csv)
    mi_core = core[(core["task"] == "mi") & (core["protocol"] == "frozen_clean")]
    if mi_core.empty:
        return
    gain_by_model = mi_core.groupby("model")["plugin_gain"].mean() * 100.0
    eff_mi = eff[eff["task"] == "mi"].copy()
    eff_mi["mi_gain_pp"] = eff_mi["model"].map(gain_by_model)
    eff_mi = eff_mi.dropna(subset=["mi_gain_pp"])
    if eff_mi.empty:
        return

    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for _, r in eff_mi.iterrows():
        color = "#1f77b4" if r["family"] == "neural" else "#2ca02c"
        marker = "o" if r["family"] == "neural" else "s"
        ax.scatter(float(r["latency_ms_per_trial"]), float(r["mi_gain_pp"]), c=color, marker=marker, s=55, alpha=0.88)
        ax.annotate(str(r["model"]), (float(r["latency_ms_per_trial"]), float(r["mi_gain_pp"])), xytext=(4, 3), textcoords="offset points", fontsize=7.5)
    ax.set_xscale("log")
    ax.axhline(0.0, color="#444444", linewidth=0.9, linestyle=":")
    ax.set_xlabel("Inference Latency per Trial (ms, log scale)")
    ax.set_ylabel("Mean MI P1 Plugin Gain (pp)")
    ax.set_title("MTB-EEG Efficiency vs. Downstream Utility Frontier (MI, -5/0/+5 dB)")
    fig.tight_layout()
    fig.savefig(out_dir / "fig5_efficiency_pareto.pdf")
    fig.savefig(out_dir / "fig5_efficiency_pareto.png")
    plt.close(fig)


def plot_clean_preservation_and_stress(std_csv: Path, stress_csv: Path, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel A: Clean Preservation Gain across tasks (P1)
    ax = axes[0]
    if std_csv.is_file():
        df = pd.read_csv(std_csv)
        p1 = df[(df["suite"] == "full_10snr_m7_p2") & (df["protocol"] == "frozen_clean") & (df["interface"].isin(["native", "generic", "locked_development_alpha"]))]
        p1 = p1.dropna(subset=["clean_preservation_gain"])
        models = [m for m in ("BandpassNotch", "WaveletBayes", "ASR", "EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet") if m in set(p1["model"])]
        tasks = [t for t in ("mi", "sleep", "emotion", "ssvep") if t in set(p1["task"])]
        if models and tasks:
            pivot = p1.pivot_table(index="task", columns="model", values="clean_preservation_gain", aggfunc="mean") * 100.0
            pivot = pivot.reindex(index=tasks, columns=models)
            x = np.arange(len(tasks))
            width = 0.8 / max(len(models), 1)
            for idx, mod in enumerate(models):
                vals = pivot[mod].values
                ax.bar(x + (idx - (len(models) - 1) / 2.0) * width, vals, width=width, label=mod, color=PALETTE.get(mod))
            ax.set_xticks(x)
            ax.set_xticklabels([t.upper() for t in tasks])
            ax.axhline(0.0, color="#222222", linewidth=0.9)
            ax.set_ylabel("Clean Preservation Δ (pp)")
            ax.set_title("Clean EEG Distortion Across Tasks (P1)")
            ax.legend(ncol=2, frameon=False)

    # Panel B: Stress Test Composite vs Oracle Mismatch (P1)
    ax2 = axes[1]
    if stress_csv.is_file():
        st = pd.read_csv(stress_csv)
        st_p1 = st[st["protocol"] == "frozen_clean"]
        if not st_p1.empty:
            top = st_p1.groupby(["scenario", "method"])["plugin_gain"].mean().unstack("scenario") * 100.0
            keep_methods = [m for m in top.index if "Identity" not in m][:10]
            sub = top.loc[keep_methods]
            sub.plot(kind="barh", ax=ax2)
            ax2.axvline(0.0, color="#222222", linewidth=0.9)
            ax2.set_xlabel("Mean Plugin Gain Across 4 Tasks (pp)")
            ax2.set_title("Composite EOG+EMG & Oracle-Mismatch Stress Tests")
            ax2.legend(frameon=False, fontsize=7)

    fig.tight_layout()
    fig.savefig(out_dir / "fig4_clean_preservation_and_stress.pdf")
    fig.savefig(out_dir / "fig4_clean_preservation_and_stress.png")
    plt.close(fig)


def plot_snr_curves(per_snr_csv: Path, out_dir: Path) -> None:
    if not per_snr_csv.is_file():
        return
    df = pd.read_csv(per_snr_csv)
    p1 = df[(df["protocol"] == "frozen_clean") & (df["interface"].isin(["native", "generic", "locked_development_alpha"]))]
    tasks = [t for t in ("mi", "sleep", "emotion", "ssvep") if t in set(p1["task"])]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.3 * len(tasks), 3.3), sharey=False)
    if len(tasks) == 1:
        axes = [axes]
    models_to_plot = ("Identity", "BandpassNotch", "ASR", "WaveletBayes", "EEGDnet", "EEGIFNet", "CT_DCENet")
    for ax, task in zip(axes, tasks):
        sub = p1[p1["task"] == task]
        agg = sub.groupby(["model", "snr_db"])["system_score"].mean().reset_index()
        for mod in models_to_plot:
            ms = agg[agg["model"] == mod].sort_values("snr_db")
            if ms.empty:
                continue
            ls = "--" if mod in ("Identity", "BandpassNotch", "ASR", "WaveletBayes") else "-"
            ax.plot(ms["snr_db"], ms["system_score"] * 100.0, label=mod, color=PALETTE.get(mod), linestyle=ls, marker="o", markersize=2.8)
        ax.set_title(task.upper())
        ax.set_xlabel("Nominal SNR (dB)")
        ax.set_ylabel("Downstream Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_snr_dose_response.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig3_snr_dose_response.png", bbox_inches="tight")
    plt.close(fig)


def plot_signal_vs_downstream(std_csv: Path, sig_csv: Path, out_dir: Path) -> None:
    if not std_csv.is_file() or not sig_csv.is_file():
        return
    std = pd.read_csv(std_csv)
    sig = pd.read_csv(sig_csv)
    sig_all = sig[(sig["artifact"] == "ALL") & (sig["snr_db"].isin([-5.0, 0.0, 5.0]))]
    p1 = std[(std["suite"] == "full_10snr_m7_p2") & (std["protocol"] == "frozen_clean") & (std["interface"].isin(["native", "generic", "locked_development_alpha"]))]
    s_task = sig_all.groupby(["task", "model"])["SNR_improvement_mean"].mean().reset_index()
    d_task = p1.groupby(["task", "model"])["plugin_gain"].mean().reset_index()
    merged = pd.merge(s_task, d_task, on=["task", "model"])
    if merged.empty:
        return
    merged["gain_pp"] = merged["plugin_gain"] * 100.0
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    task_markers = {"mi": "o", "sleep": "s", "emotion": "^", "ssvep": "D"}
    for task, grp in merged.groupby("task"):
        for _, r in grp.iterrows():
            ax.scatter(
                float(r["SNR_improvement_mean"]), float(r["gain_pp"]),
                c=PALETTE.get(r["model"], "#333333"), marker=task_markers.get(task, "o"), s=55, alpha=0.9,
            )
            ax.annotate(f"{r['model']}({task[:2].upper()})", (float(r["SNR_improvement_mean"]), float(r["gain_pp"])), xytext=(3, 2), textcoords="offset points", fontsize=6.5)
    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle=":")
    ax.axvline(0.0, color="#333333", linewidth=0.9, linestyle=":")
    ax.set_xlabel("Same-Domain ΔSNR (dB) [Core SNRs]")
    ax.set_ylabel("Downstream P1 Plugin Gain (pp)")
    ax.set_title("Waveform ΔSNR vs. Downstream Utility Divergence Across 4 Tasks")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_signal_vs_downstream.pdf")
    fig.savefig(out_dir / "fig2_signal_vs_downstream.png")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--leaderboard-dir", type=Path, default=package_root() / "leaderboard")
    p.add_argument("--out-dir", type=Path, default=package_root() / "leaderboard/paper_assets")
    args = p.parse_args()

    _configure_ieee_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lb = args.leaderboard_dir

    plot_efficiency_pareto(lb / "efficiency_benchmark.csv", lb / "core3snr_results_v1.csv", args.out_dir)
    plot_clean_preservation_and_stress(lb / "standard_results_v1.csv", lb / "stress_test_results_v1.csv", args.out_dir)
    plot_snr_curves(lb / "per_snr_results_v1.csv", args.out_dir)
    plot_signal_vs_downstream(lb / "standard_results_v1.csv", lb / "signal_results_v1.csv", args.out_dir)
    print(f"[PAPER ASSETS] generated in {args.out_dir}")


if __name__ == "__main__":
    main()
