#!/usr/bin/env python3
"""Build publication-oriented AttnSleep + DeepSleepNet sleep artifacts.

The script consumes only the audited summary tables produced by
extract_sleep_unified_v1.py.  It never scans legacy result directories.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper_outputs" / "sleep_unified_attnsleep_deepsleepnet_v1"

DECODERS = ["AttnSleep", "DeepSleepNet"]
STRATA = [
    ("mass_ss3", "subject_wise", "MASS-SS3\nsubject-wise"),
    ("sleepedf78", "subject_wise", "Sleep-EDF-78\nsubject-wise"),
    ("sleepedf78", "cross_night", "Sleep-EDF-78\ncross-night"),
]
PROTOCOLS = ["frozen_clean", "noise_augmented", "denoiser_aware"]
PROTOCOL_LABELS = {
    "frozen_clean": "Frozen clean",
    "noise_augmented": "Noise-augmented",
    "denoiser_aware": "Denoiser-aware",
}
COLORS = {
    "frozen_clean": "#2166AC",
    "noise_augmented": "#7B3294",
    "denoiser_aware": "#D6604D",
}
MARKERS = {"AttnSleep": "o", "DeepSleepNet": "s"}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.5,
        "axes.labelsize": 8,
        "axes.titlesize": 8.5,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.7,
        "lines.linewidth": 1.25,
        "savefig.dpi": 600,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", bbox_inches="tight", dpi=600)
    plt.close(fig)


def pick(df: pd.DataFrame, decoder: str, dataset: str, paradigm: str,
         protocol: str, mode: str = "residual") -> pd.Series:
    rows = df[(df.decoder == decoder) & (df.dataset == dataset) &
              (df.paradigm == paradigm) & (df.protocol == protocol) &
              (df["mode"] == mode)]
    if len(rows) != 1:
        raise ValueError(f"expected one row, found {len(rows)} for "
                         f"{decoder}/{dataset}/{paradigm}/{mode}/{protocol}")
    return rows.iloc[0]


def make_core_figure(summary: pd.DataFrame, snr: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.15, 5.0), constrained_layout=True)
    panel = iter("abcd")
    for row_idx, decoder in enumerate(DECODERS):
        ax = axes[row_idx, 0]
        x = np.arange(len(STRATA), dtype=float)
        # The frozen-clean path is the least assumption-laden demonstration of
        # the paper's causal sequence: clean -> noisy -> denoised.
        stages = [
            ("mean_clean_macro_f1", "ci95_low_clean_macro_f1", "ci95_high_clean_macro_f1", "Clean", "#222222", "o"),
            ("mean_noisy_macro_f1", "ci95_low_noisy_macro_f1", "ci95_high_noisy_macro_f1", "Noisy", "#B2182B", "v"),
            ("mean_processed_macro_f1", "ci95_low_processed_macro_f1", "ci95_high_processed_macro_f1", "Residual-denoised", "#2166AC", "s"),
        ]
        offsets = [-0.20, 0.0, 0.20]
        for (value_col, low_col, high_col, stage, color, marker), offset in zip(stages, offsets):
            vals, lows, highs = [], [], []
            for dataset, paradigm, _ in STRATA:
                rec = pick(summary, decoder, dataset, paradigm, "frozen_clean")
                vals.append(rec[value_col]); lows.append(rec[low_col]); highs.append(rec[high_col])
            vals = np.asarray(vals)
            yerr = np.vstack([vals - np.asarray(lows), np.asarray(highs) - vals])
            ax.errorbar(x + offset, vals, yerr=yerr, fmt=marker, ms=4.2, color=color,
                        capsize=2, elinewidth=0.75, label=stage, zorder=3)
        for k, (dataset, paradigm, _) in enumerate(STRATA):
            rec = pick(summary, decoder, dataset, paradigm, "frozen_clean")
            ax.plot(x[k] + np.asarray(offsets),
                    [rec["mean_clean_macro_f1"], rec["mean_noisy_macro_f1"], rec["mean_processed_macro_f1"]],
                    color="#888888", lw=0.7, zorder=1)
        ax.set_xticks(x, [label for _, _, label in STRATA])
        ax.set_ylim(0.25, 0.85)
        ax.set_ylabel("Macro-F1")
        ax.set_title(f"({next(panel)}) {decoder}: clean $\\rightarrow$ noisy $\\rightarrow$ denoised")
        ax.grid(axis="y", color="#D9D9D9", lw=0.45, alpha=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=3, loc="lower left", columnspacing=0.8,
                  handlelength=1.0)

        ax = axes[row_idx, 1]
        for dataset, paradigm, label in STRATA:
            rows = snr[(snr.decoder == decoder) & (snr.dataset == dataset) &
                       (snr.paradigm == paradigm)].sort_values("snr_db")
            y = rows["mean"].to_numpy()
            lo = rows["ci95_low"].to_numpy()
            hi = rows["ci95_high"].to_numpy()
            ax.plot(rows["snr_db"], y, marker=MARKERS[decoder], ms=3.4, label=label.replace("\n", " "))
            ax.fill_between(rows["snr_db"], lo, hi, alpha=0.13)
        ax.axhline(0, color="#333333", lw=0.65)
        ax.set_xticks([-5, 0, 5])
        ax.set_xlabel("Input SNR (dB)")
        ax.set_ylabel(r"Recovery, $\Delta$ macro-F1")
        ax.set_title(f"({next(panel)}) {decoder}: frozen-clean across SNR")
        ax.grid(color="#D9D9D9", lw=0.45, alpha=0.8)
        ax.legend(frameon=False, loc="best")
    save(fig, "fig_sleep_unified_core")


def make_matrix_figure(den: pd.DataFrame) -> None:
    residual = den[den["mode"] == "residual"].copy()
    denoisers = ["EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet"]
    values = residual["mean"].to_numpy()
    vmax = max(abs(np.nanpercentile(values, 2)), abs(np.nanpercentile(values, 98)))
    vmax = max(vmax, 0.01)
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    cmap = mpl.colormaps["RdBu_r"]
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.25), constrained_layout=True,
                             sharex=True, sharey=True)
    for i, decoder in enumerate(DECODERS):
        for j, (dataset, paradigm, label) in enumerate(STRATA):
            ax = axes[i, j]
            block = residual[(residual.decoder == decoder) &
                             (residual.dataset == dataset) &
                             (residual.paradigm == paradigm)]
            mat = np.full((len(denoisers), len(PROTOCOLS)), np.nan)
            qmat = np.full_like(mat, np.nan)
            for r, denoiser in enumerate(denoisers):
                for c, protocol in enumerate(PROTOCOLS):
                    hit = block[(block.denoiser == denoiser) & (block.protocol == protocol)]
                    if len(hit) == 1:
                        mat[r, c] = hit.iloc[0]["mean"]
                        qmat[r, c] = hit.iloc[0]["q_bh"]
            im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    if np.isfinite(mat[r, c]):
                        star = "*" if qmat[r, c] < 0.05 else ""
                        color = "white" if abs(mat[r, c]) > 0.62 * vmax else "black"
                        ax.text(c, r, f"{mat[r,c]:+.3f}{star}", ha="center", va="center",
                                fontsize=5.6, color=color)
            ax.set_title(f"({chr(97 + i*3 + j)}) {decoder}\n{label.replace(chr(10), ' ')}")
            ax.set_xticks(range(len(PROTOCOLS)), ["Frozen", "Noise-aug.", "Aware"], rotation=25, ha="right")
            ax.set_yticks(range(len(denoisers)), denoisers)
    cbar = fig.colorbar(im, ax=axes, shrink=0.83, pad=0.02)
    cbar.set_label(r"Recovery, $\Delta$ macro-F1")
    fig.text(0.5, -0.01, "Cell values are independent-unit means; * BH-adjusted q < 0.05 within decoder and stratum.",
             ha="center", fontsize=6.5)
    save(fig, "fig_sleep_unified_denoiser_matrix")


def make_artifact_snr_figure(art: pd.DataFrame) -> None:
    noises = ["EOG", "EMG", "ECG", "motion"]
    snrs = [-5, 0, 5]
    vmax = max(abs(np.nanpercentile(art["mean"], 2)), abs(np.nanpercentile(art["mean"], 98)), 0.01)
    norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.0), constrained_layout=True,
                             sharex=True, sharey=True)
    for i, decoder in enumerate(DECODERS):
        for j, (dataset, paradigm, label) in enumerate(STRATA):
            ax = axes[i, j]
            block = art[(art.decoder == decoder) & (art.dataset == dataset) &
                        (art.paradigm == paradigm)]
            mat = np.full((len(noises), len(snrs)), np.nan)
            for r, noise in enumerate(noises):
                for c, snr_db in enumerate(snrs):
                    hit = block[(block.noise == noise) & (block.snr_db == snr_db)]
                    if len(hit) == 1:
                        mat[r, c] = hit.iloc[0]["mean"]
            im = ax.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
            for r in range(mat.shape[0]):
                for c in range(mat.shape[1]):
                    color = "white" if abs(mat[r, c]) > 0.62 * vmax else "black"
                    ax.text(c, r, f"{mat[r,c]:+.3f}", ha="center", va="center",
                            fontsize=6, color=color)
            ax.set_title(f"({chr(97 + i*3 + j)}) {decoder}\n{label.replace(chr(10), ' ')}")
            ax.set_xticks(range(3), ["-5", "0", "+5"])
            ax.set_yticks(range(4), noises)
            if i == 1:
                ax.set_xlabel("SNR (dB)")
    cbar = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label(r"Frozen-clean residual recovery, $\Delta$ macro-F1")
    save(fig, "fig_sleep_unified_artifact_snr")


def make_mode_ablation(summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.65), constrained_layout=True, sharey=True)
    for idx, decoder in enumerate(DECODERS):
        ax = axes[idx]
        residual = summary[(summary.decoder == decoder) & (summary["mode"] == "residual")]
        generic = summary[(summary.decoder == decoder) & (summary["mode"] == "generic")]
        merged = residual.merge(generic, on=["decoder", "dataset", "paradigm", "protocol"], suffixes=("_res", "_gen"))
        for protocol in PROTOCOLS:
            hit = merged[merged.protocol == protocol]
            ax.scatter(hit["mean_gen"], hit["mean_res"], s=28, color=COLORS[protocol],
                       label=PROTOCOL_LABELS[protocol], alpha=0.9, edgecolor="white", linewidth=0.4)
        lo = min(merged["mean_gen"].min(), merged["mean_res"].min()) - 0.02
        hi = max(merged["mean_gen"].max(), merged["mean_res"].max()) + 0.02
        ax.plot([lo, hi], [lo, hi], ls="--", color="#777777", lw=0.7)
        ax.axhline(0, color="#333333", lw=0.5)
        ax.axvline(0, color="#333333", lw=0.5)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Full-replacement recovery")
        ax.set_title(f"({chr(97+idx)}) {decoder}")
        ax.grid(color="#E0E0E0", lw=0.4)
        if idx == 0:
            ax.set_ylabel("Residual-interface recovery")
            ax.legend(frameon=False, loc="upper left")
    save(fig, "fig_sleep_unified_mode_ablation")


def write_main_table(summary: pd.DataFrame) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Unified sleep-staging task recovery with the residual denoiser interface, averaged with equal weight over five denoisers, four artifact types, and three SNRs after aggregation to the independent unit. Values are mean macro-F1 changes with 95\% cluster-bootstrap confidence intervals. Recovery is processed minus noisy performance; closure is recovery divided by the magnitude of noise-induced degradation. AttnSleep and DeepSleepNet use residual coefficients $\alpha=0.50$ and $\alpha=0.20$, respectively, selected independently before opening their evaluation grids.}",
        r"\label{tab:sleep_unified}",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\begin{tabular}{lllrccc}",
        r"\toprule",
        r"Decoder & Dataset / paradigm & Protocol & $n$ & Noise degradation & Denoising recovery & Closure \\",
        r"\midrule",
    ]
    for decoder in DECODERS:
        for dataset, paradigm, label in STRATA:
            for protocol in ["frozen_clean", "denoiser_aware"]:
                row = pick(summary, decoder, dataset, paradigm, protocol)
                degradation = row["mean_degradation_macro_f1"]
                deg_lo = row["ci95_low_degradation_macro_f1"]
                deg_hi = row["ci95_high_degradation_macro_f1"]
                rec = row["mean"]
                lo = row["ci95_low"]
                hi = row["ci95_high"]
                closure = row["closure_ratio_of_means"] * 100
                dlabel = label.replace("\n", " ")
                lines.append(
                    f"{decoder} & {dlabel} & {PROTOCOL_LABELS[protocol]} & {int(row['n_independent_units'])} & "
                    f"{degradation:+.3f} [{deg_lo:+.3f}, {deg_hi:+.3f}] & "
                    f"{rec:+.3f} [{lo:+.3f}, {hi:+.3f}] & {closure:.1f}\\% \\\\" 
                )
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.extend([r"\end{tabular}", r"\end{table*}"])
    (OUT / "table_sleep_unified_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_caption_and_notes(audit: dict) -> None:
    text = f"""# Unified sleep-staging figure captions and analysis notes

## Main Figure: task-effect decomposition and SNR dependence

**Caption.** Unified task-oriented evaluation of residual EEG denoising for sleep staging. (a,c) Frozen-clean macro-F1 follows the prespecified clean $\\rightarrow$ noisy $\\rightarrow$ residual-denoised sequence for AttnSleep and DeepSleepNet across MASS-SS3 subject-wise, Sleep-EDF-78 subject-wise, and Sleep-EDF-78 cross-night evaluation. (b,d) Processed-minus-noisy recovery stratified by input SNR. Conditions are averaged with equal weight over the relevant artifact types and denoisers after aggregation to the independent unit. Symbols and bands show 95% cluster-bootstrap confidence intervals over held-out folds or persons; cross-night directions are averaged within person before inference. Positive recovery indicates movement toward the clean reference. The two decoders reproduce the same qualitative result, but are not treated as a causal head-to-head comparison because their preselected residual coefficients differ ($\\alpha=0.50$ versus $0.20$).

## Main/Supplementary Figure: denoiser-by-protocol matrix

**Caption.** Recovery by five denoisers and three decoder-training protocols under a residual interface. Each cell is the independent-unit mean of processed-minus-noisy macro-F1 over four artifact types and three SNRs. Asterisks denote BH-adjusted $q<0.05$ within decoder and dataset/paradigm stratum. A common diverging color scale is used across all panels.

## Supplementary Figure: artifact-by-SNR analysis

**Caption.** Frozen-clean residual recovery resolved by artifact type and SNR. Each cell averages the five denoisers after first aggregating the two cross-night directions within person. The figure tests whether the aggregate conclusion is driven by a narrow corruption condition.

## Supplementary Figure: interface ablation

**Caption.** Residual versus full-replacement denoiser interfaces. Points represent decoder-by-dataset/paradigm-by-protocol summaries. The diagonal marks equal recovery. Full replacement is frequently harmful, whereas residual mixing preserves task-relevant structure and yields positive recovery in the principal settings.

## Provenance and mandatory caveats

- Included sources only: `{audit['source_roots']['AttnSleep']}` and `{audit['source_roots']['DeepSleepNet']}`.
- Completed manifests: {audit['manifest_counts']['AttnSleep']} per decoder; no pilot, smoke, v1 AttnSleep, or domain-adaptation directory was scanned.
- Noisy waveform identity: {audit['cross_decoder_waveform_overlap']['noisy']['sha256_matches']}/{audit['cross_decoder_waveform_overlap']['noisy']['compared']} matched hashes across decoders.
- Generic denoised waveform identity: {audit['cross_decoder_waveform_overlap']['generic']['sha256_matches']}/{audit['cross_decoder_waveform_overlap']['generic']['compared']} matched; therefore decoder contrasts are replications, not paired model comparisons.
- AttnSleep fixed-label repair: {audit['metric_audit']['attnsleep_fixed_label_reconstructions']} metric blocks were reconstructed from stored per-class F1 values, assigning zero to the absent sleep stage, to enforce a fixed five-stage macro-F1 denominator.
- Inference: 5,000 cluster-bootstrap resamples, seed 20260925; Wilcoxon signed-rank tests and BH correction. Cross-night directions are averaged to one person-level unit.
"""
    (OUT / "figure_captions_and_analysis_notes.md").write_text(text, encoding="utf-8")


def write_results_text(summary: pd.DataFrame) -> None:
    def fmt(decoder, dataset, paradigm, protocol):
        r = pick(summary, decoder, dataset, paradigm, protocol)
        return (f"{r['mean']:+.3f} (95\\% CI {r['ci95_low']:+.3f} to {r['ci95_high']:+.3f}; "
                f"closure {100*r['closure_ratio_of_means']:.1f}\\%)")

    paragraph = f"""% LaTeX-ready draft; verify journal-specific terminology at final submission.
\\subsection{{Sleep-staging recovery replicates across two temporal decoders}}
Additive artifacts reduced frozen-clean macro-F1 in every decoder--dataset/paradigm stratum (Table~\\ref{{tab:sleep_unified}}). Under the residual interface, frozen-clean recovery was positive for DeepSleepNet on MASS-SS3 ({fmt('DeepSleepNet','mass_ss3','subject_wise','frozen_clean')}), Sleep-EDF-78 subject-wise ({fmt('DeepSleepNet','sleepedf78','subject_wise','frozen_clean')}), and Sleep-EDF-78 cross-night ({fmt('DeepSleepNet','sleepedf78','cross_night','frozen_clean')}). AttnSleep showed positive frozen-clean recovery for Sleep-EDF-78 cross-night ({fmt('AttnSleep','sleepedf78','cross_night','frozen_clean')}) and a directionally positive but uncertain effect on MASS-SS3 ({fmt('AttnSleep','mass_ss3','subject_wise','frozen_clean')}). Denoiser-aware decoding produced larger and consistently positive gains for both architectures, including {fmt('AttnSleep','sleepedf78','cross_night','denoiser_aware')} for AttnSleep and {fmt('DeepSleepNet','sleepedf78','cross_night','denoiser_aware')} for DeepSleepNet. These findings support the claim that task-relevant information can be partially recovered after denoising, while also showing that the amount of recovery depends on the decoder-training protocol and interface.

The two architectures are interpreted as qualitative replication rather than a direct superiority test: their residual coefficients were fixed independently ($\\alpha=0.50$ for AttnSleep and $0.20$ for DeepSleepNet), and 1,200 of 11,460 generic-denoised waveform hashes differed between grids. In contrast, all 2,292 noisy waveform hashes matched, supporting a common corruption baseline. Full replacement was frequently detrimental, whereas residual mixing reduced this failure mode (Fig.~\\ref{{fig:sleep_interface_ablation}}). Accordingly, the paper should claim robust direction-of-effect replication, not decoder equivalence or a universal denoiser ranking.
"""
    (OUT / "sleep_results_section.tex").write_text(paragraph, encoding="utf-8")


def write_artifact_manifest() -> None:
    records = []
    for path in sorted(OUT.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.name == "artifact_manifest.json":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append({"file": path.name, "bytes": path.stat().st_size, "sha256": digest})
    payload = {
        "bundle": "sleep_unified_attnsleep_deepsleepnet_v1",
        "generator": str(Path(__file__).resolve()),
        "files": records,
    }
    (OUT / "artifact_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    configure_style()
    audit = json.loads((OUT / "integrity_audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "complete" or audit.get("errors"):
        raise RuntimeError("integrity audit is not clean")
    summary = pd.read_csv(OUT / "table_decoder_summary.csv")
    den = pd.read_csv(OUT / "table_denoiser_summary.csv")
    snr = pd.read_csv(OUT / "table_snr_summary.csv")
    art = pd.read_csv(OUT / "table_artifact_snr_summary.csv")
    make_core_figure(summary, snr)
    make_matrix_figure(den)
    make_artifact_snr_figure(art)
    make_mode_ablation(summary)
    write_main_table(summary)
    write_caption_and_notes(audit)
    write_results_text(summary)
    write_artifact_manifest()
    print(json.dumps({"status": "complete", "output_dir": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
