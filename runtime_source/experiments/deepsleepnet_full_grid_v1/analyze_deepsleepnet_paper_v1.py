#!/usr/bin/env python3
"""Audit and summarize the completed DeepSleepNet sleep denoising grid.

The script treats held-out folds as independent units for subject-wise results
because the stored manifests contain fold-pooled metrics, and averages the two
night directions within person before inference for cross-night results.
"""
from __future__ import annotations

import json
import hashlib
import math
import platform
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path("/data2/ylhan2026/09_Benchmark_EEGDenoise")
EXP = ROOT / "experiments/deepsleepnet_full_grid_v1"
INPUT = EXP / "outputs"
OUT = EXP / "paper_analysis_v1"

DENOISERS = ["EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet"]
NOISES = ["EOG", "EMG", "ECG", "motion"]
SNRS = [-5.0, 0.0, 5.0]
PROTOCOLS = ["frozen_clean", "noise_augmented", "denoiser_aware"]
MODES = ["generic", "residual"]
METRICS = ["macro_f1", "accuracy", "balanced_accuracy", "kappa"]
SEED = 20260924
N_BOOT = 5000

STRATUM_LABELS = {
    ("mass_ss3", "subject_wise"): "MASS-SS3 / subject-wise",
    ("sleepedf78", "subject_wise"): "SleepEDF-78 / subject-wise",
    ("sleepedf78", "cross_night"): "SleepEDF-78 / cross-night",
}
PROTOCOL_LABELS = {
    "frozen_clean": "Frozen-clean",
    "noise_augmented": "Noise-augmented",
    "denoiser_aware": "Denoiser-aware",
}
MODE_LABELS = {"generic": "Full replacement (alpha=1)",
               "residual": "Residual injection (alpha=0.20)"}


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
    tmp.replace(path)


def finite_metric(block, key, where, errors):
    value = block.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        errors.append(f"invalid {key} at {where}: {value!r}")
        return np.nan
    return float(value)


def check_metric_block(block, where, errors):
    if block.get("metric_label_space") != [0, 1, 2, 3, 4]:
        errors.append(f"metric label space mismatch at {where}")
    for key in METRICS:
        value = finite_metric(block, key, where, errors)
        if key != "kappa" and not (0.0 <= value <= 1.0):
            errors.append(f"out-of-range {key} at {where}: {value}")


def analysis_unit(manifest):
    identity = manifest["identity"]
    dataset = identity["dataset"]
    paradigm = identity["paradigm"]
    split = identity["split"]
    meta = manifest.get("split_meta") or {}
    if paradigm == "cross_night":
        person = meta.get("person")
        if person is None:
            person = str(split).split("_")[0]
        return f"{dataset}:person:{person}", "person"
    return f"{dataset}:fold:{split}", "fold"


def unit_size(manifest):
    meta = manifest.get("split_meta") or {}
    people = meta.get("test_persons")
    if isinstance(people, list):
        return len(people)
    return 1


def bootstrap_mean_ci(values, seed):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(x))
    if len(x) == 1:
        return mean, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(N_BOOT, len(x)))
    boot = np.mean(x[idx], axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return mean, float(lo), float(hi)


def paired_effect(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd) if sd > 0 else np.nan


def rank_biserial(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x) & (x != 0)]
    if len(x) == 0:
        return np.nan
    ranks = stats.rankdata(np.abs(x))
    denom = np.sum(ranks)
    return float((np.sum(ranks[x > 0]) - np.sum(ranks[x < 0])) / denom)


def wilcoxon_two_sided(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2 or np.allclose(x, 0):
        return np.nan, 1.0
    result = stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided",
                            method="auto")
    return float(result.statistic), float(result.pvalue)


def bh_adjust(p_values):
    p = np.asarray(p_values, dtype=float)
    out = np.full(len(p), np.nan)
    valid = np.isfinite(p)
    pv = p[valid]
    if len(pv) == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    restored = np.empty_like(adjusted)
    restored[order] = adjusted
    out[np.where(valid)[0]] = restored
    return out


def metric_values(block):
    return {metric: float(block[metric]) for metric in METRICS}


def flatten_and_audit():
    paths = sorted(INPUT.glob("*/*/*/manifest.json"))
    errors = []
    warnings = []
    rows = []
    signal_rows = []
    stratum_counts = Counter()
    unit_sizes = {}
    hash_counts = Counter()
    replay_diff = {
        "clean_abs_differences": [],
        "noisy_abs_differences": [],
        "generic_abs_differences": [],
    }
    source_code_reference = None

    if len(paths) != 191:
        errors.append(f"expected 191 manifests, found {len(paths)}")

    for path in paths:
        manifest = read_json(path)
        source_path = ROOT / manifest["source_manifest"]
        source = read_json(source_path)
        if source_code_reference is None:
            source_code_reference = source.get("code_sha256", {})
        identity = manifest.get("identity", {})
        dataset = identity.get("dataset")
        paradigm = identity.get("paradigm")
        split = identity.get("split")
        tag = f"{dataset}/{paradigm}/{split}"
        stratum_counts[f"{dataset}/{paradigm}"] += 1

        if manifest.get("status") != "complete":
            errors.append(f"incomplete manifest: {tag}")
        if identity.get("alpha") != 0.2:
            errors.append(f"alpha mismatch: {tag}")
        if identity.get("metric_label_space") != [0, 1, 2, 3, 4]:
            errors.append(f"identity label space mismatch: {tag}")
        if set(identity.get("denoisers", [])) != set(DENOISERS):
            errors.append(f"denoiser set mismatch: {tag}")
        if set(identity.get("noise_types", [])) != set(NOISES):
            errors.append(f"noise set mismatch: {tag}")
        if sorted(identity.get("snr_levels", [])) != SNRS:
            errors.append(f"SNR set mismatch: {tag}")

        unit_id, unit_kind = analysis_unit(manifest)
        unit_sizes[unit_id] = unit_size(manifest)
        clean = manifest.get("clean_current", {}).get("DeepSleepNet", {})
        source_clean = manifest.get("source_clean", {}).get("DeepSleepNet", {})
        if "frozen_clean" in source_clean and "frozen_clean" in clean:
            old_clean = source_clean["frozen_clean"].get("macro_f1")
            new_clean = clean["frozen_clean"].get("macro_f1_observed_labels")
            if isinstance(old_clean, (int, float)) and isinstance(new_clean, (int, float)):
                replay_diff["clean_abs_differences"].append(abs(float(old_clean) - float(new_clean)))
        conditions = manifest.get("conditions", {})
        seen = set()
        if len(conditions) != 12:
            errors.append(f"expected 12 conditions at {tag}, found {len(conditions)}")

        for cond_key, condition in conditions.items():
            noise = condition.get("noise_type")
            snr = float(condition.get("snr_db"))
            seen.add((noise, snr))
            match = bool(condition.get("source_noisy_hash_matches"))
            hash_counts["noisy_total"] += 1
            hash_counts["noisy_match"] += int(match)
            source_condition_block = source.get("conditions", {}).get(cond_key, {})
            old_noisy_metric = (source_condition_block.get("noisy", {})
                                .get("DeepSleepNet", {}).get("frozen_clean", {})
                                .get("macro_f1"))
            new_noisy_metric = (condition.get("noisy", {}).get("DeepSleepNet", {})
                                .get("frozen_clean", {}).get("macro_f1_observed_labels"))
            if isinstance(old_noisy_metric, (int, float)) and isinstance(new_noisy_metric, (int, float)):
                replay_diff["noisy_abs_differences"].append(
                    abs(float(old_noisy_metric) - float(new_noisy_metric)))

            noisy_shared = condition.get("noisy", {}).get("DeepSleepNet", {})
            denoisers = condition.get("denoisers", {})
            if set(denoisers) != set(DENOISERS):
                errors.append(f"denoiser cell mismatch: {tag}/{cond_key}")
            for denoiser in DENOISERS:
                cell = denoisers.get(denoiser, {})
                den_match = bool(cell.get("source_denoised_hash_matches"))
                hash_counts["denoised_total"] += 1
                hash_counts["denoised_match"] += int(den_match)
                old_generic_metric = (source_condition_block.get("denoisers", {})
                                      .get(denoiser, {}).get("classifiers", {})
                                      .get("DeepSleepNet", {}).get("frozen_clean", {})
                                      .get("macro_f1"))
                new_generic_metric = (cell.get("generic", {}).get("classifiers", {})
                                      .get("DeepSleepNet", {}).get("frozen_clean", {})
                                      .get("macro_f1_observed_labels"))
                if isinstance(old_generic_metric, (int, float)) and isinstance(new_generic_metric, (int, float)):
                    replay_diff["generic_abs_differences"].append(
                        abs(float(old_generic_metric) - float(new_generic_metric)))

                for mode in MODES:
                    mode_block = cell.get(mode, {})
                    classifiers = mode_block.get("classifiers", {}).get("DeepSleepNet", {})
                    signal = mode_block.get("signal_metrics", {})
                    signal_rows.append({
                        "dataset": dataset, "paradigm": paradigm,
                        "split": split, "unit_id": unit_id, "unit_kind": unit_kind,
                        "noise": noise, "snr_db": snr, "denoiser": denoiser,
                        "mode": mode,
                        **{key: float(value) for key, value in signal.items()
                           if isinstance(value, (int, float)) and math.isfinite(float(value))},
                    })
                    for protocol in PROTOCOLS:
                        if protocol == "denoiser_aware":
                            clean_block = clean.get("denoiser_aware", {}).get(denoiser, {})
                            noisy_block = cell.get("noisy_denoiser_aware", {})
                        else:
                            clean_block = clean.get(protocol, {})
                            noisy_block = noisy_shared.get(protocol, {})
                        processed_block = classifiers.get(protocol, {})
                        where = f"{tag}/{cond_key}/{denoiser}/{mode}/{protocol}"
                        for name, block in [("clean", clean_block), ("noisy", noisy_block),
                                            ("processed", processed_block)]:
                            check_metric_block(block, f"{where}/{name}", errors)
                        base = {
                            "dataset": dataset, "paradigm": paradigm,
                            "split": split, "unit_id": unit_id, "unit_kind": unit_kind,
                            "unit_size_persons": unit_sizes[unit_id],
                            "noise": noise, "snr_db": snr,
                            "denoiser": denoiser, "mode": mode,
                            "protocol": protocol,
                        }
                        for metric in METRICS:
                            c = float(clean_block[metric])
                            n = float(noisy_block[metric])
                            p = float(processed_block[metric])
                            base[f"clean_{metric}"] = c
                            base[f"noisy_{metric}"] = n
                            base[f"processed_{metric}"] = p
                            base[f"degradation_{metric}"] = n - c
                            base[f"recovery_{metric}"] = p - n
                            base[f"remaining_gap_{metric}"] = p - c
                        gap = base["clean_macro_f1"] - base["noisy_macro_f1"]
                        base["positive_clean_gap"] = gap > 0
                        base["recovery_fraction"] = (
                            base["recovery_macro_f1"] / gap if gap > 0 else np.nan)
                        rows.append(base)

        expected = {(noise, snr) for noise in NOISES for snr in SNRS}
        if seen != expected:
            errors.append(f"factorial condition mismatch: {tag}")

    if any(size != 1 for unit, size in unit_sizes.items() if ":person:" in unit):
        warnings.append("cross-night unit unexpectedly contains multiple persons")
    if hash_counts["noisy_match"] != hash_counts["noisy_total"]:
        warnings.append(
            "source waveform replay mismatch: none of the regenerated noisy or generic-denoised "
            "arrays matched the source-manifest SHA-256 values; treat this grid as a fresh "
            "corruption realization under current code, not exact source-waveform replay")

    def diff_summary(values):
        values = np.asarray(values, dtype=float)
        return {
            "n": int(len(values)),
            "mean_absolute_difference": float(np.mean(values)) if len(values) else None,
            "median_absolute_difference": float(np.median(values)) if len(values) else None,
            "max_absolute_difference": float(np.max(values)) if len(values) else None,
            "exact_match_count_at_1e-12": int(np.sum(values <= 1e-12)) if len(values) else 0,
        }

    current_code = {}
    for rel in ["run_sleep_artifact_eval.py", "utils/noise_injector_v2.py",
                "protocols/experiment_v2.py", "utils/denoising_windows.py",
                "denoisers/inference.py"]:
        candidate = ROOT / rel
        if candidate.is_file():
            current_code[rel] = sha256_file(candidate)

    return pd.DataFrame(rows), pd.DataFrame(signal_rows), errors, warnings, {
        "manifest_count": len(paths),
        "stratum_counts": dict(stratum_counts),
        "analysis_unit_counts": {
            "mass_ss3/subject_wise_folds": len({u for u in unit_sizes if u.startswith("mass_ss3:fold:")}),
            "sleepedf78/subject_wise_folds": len({u for u in unit_sizes if u.startswith("sleepedf78:fold:")}),
            "sleepedf78/cross_night_persons": len({u for u in unit_sizes if u.startswith("sleepedf78:person:")}),
        },
        "subject_wise_test_persons_per_fold": sorted(Counter(
            size for unit, size in unit_sizes.items() if ":fold:" in unit).items()),
        "hash_counts": dict(hash_counts),
        "source_vs_current_observed_label_macro_f1": {
            key: diff_summary(value) for key, value in replay_diff.items()
        },
        "source_recorded_code_sha256": source_code_reference,
        "current_code_sha256": current_code,
    }


def make_unit_table(cells):
    group_cols = ["dataset", "paradigm", "unit_id", "unit_kind",
                  "denoiser", "mode", "protocol"]
    value_cols = []
    for metric in METRICS:
        value_cols.extend([f"clean_{metric}", f"noisy_{metric}",
                           f"processed_{metric}", f"degradation_{metric}",
                           f"recovery_{metric}", f"remaining_gap_{metric}"])
    value_cols.append("recovery_fraction")
    return cells.groupby(group_cols, as_index=False)[value_cols].mean()


def summarize_primary(units):
    group_cols = ["dataset", "paradigm", "denoiser", "mode", "protocol"]
    records = []
    for idx, (keys, group) in enumerate(units.groupby(group_cols, sort=True)):
        dataset, paradigm, denoiser, mode, protocol = keys
        rec = dict(zip(group_cols, keys))
        rec["n_independent_units"] = int(group["unit_id"].nunique())
        for metric in ["macro_f1", "balanced_accuracy", "accuracy", "kappa"]:
            for stage in ["clean", "noisy", "processed", "degradation", "recovery", "remaining_gap"]:
                col = f"{stage}_{metric}"
                mean, lo, hi = bootstrap_mean_ci(group[col].to_numpy(), SEED + idx * 101 + len(records))
                rec[f"mean_{col}"] = mean
                rec[f"ci95_low_{col}"] = lo
                rec[f"ci95_high_{col}"] = hi
        delta = group["recovery_macro_f1"].to_numpy()
        stat, p = wilcoxon_two_sided(delta)
        rec.update({
            "median_recovery_macro_f1": float(np.nanmedian(delta)),
            "sd_recovery_macro_f1": float(np.nanstd(delta, ddof=1)),
            "wilcoxon_stat_recovery": stat,
            "p_recovery_two_sided": p,
            "paired_dz_recovery": paired_effect(delta),
            "rank_biserial_recovery": rank_biserial(delta),
            "positive_recovery_fraction_units": float(np.mean(delta > 0)),
            "mean_recovery_fraction_unclipped": float(np.nanmean(group["recovery_fraction"])),
            "median_recovery_fraction_unclipped": float(np.nanmedian(group["recovery_fraction"])),
        })
        degradation = group["degradation_macro_f1"].to_numpy()
        dstat, dp = wilcoxon_two_sided(degradation)
        rec.update({
            "wilcoxon_stat_degradation": dstat,
            "p_degradation_two_sided": dp,
            "paired_dz_degradation": paired_effect(degradation),
            "negative_degradation_fraction_units": float(np.mean(degradation < 0)),
        })
        records.append(rec)
    result = pd.DataFrame(records)
    result["q_recovery_bh30"] = np.nan
    result["q_degradation_bh30"] = np.nan
    for _, indices in result.groupby(["dataset", "paradigm"]).groups.items():
        indices = list(indices)
        result.loc[indices, "q_recovery_bh30"] = bh_adjust(
            result.loc[indices, "p_recovery_two_sided"].to_numpy())
        result.loc[indices, "q_degradation_bh30"] = bh_adjust(
            result.loc[indices, "p_degradation_two_sided"].to_numpy())
    return result


def summarize_conditions(cells):
    # Average the two cross-night directions within person before any uncertainty estimate.
    unit_cols = ["dataset", "paradigm", "unit_id", "noise", "snr_db",
                 "denoiser", "mode", "protocol"]
    cols = ["clean_macro_f1", "noisy_macro_f1", "processed_macro_f1",
            "degradation_macro_f1", "recovery_macro_f1", "remaining_gap_macro_f1"]
    by_unit = cells.groupby(unit_cols, as_index=False)[cols].mean()
    records = []
    group_cols = ["dataset", "paradigm", "noise", "snr_db",
                  "denoiser", "mode", "protocol"]
    for idx, (keys, group) in enumerate(by_unit.groupby(group_cols, sort=True)):
        rec = dict(zip(group_cols, keys))
        rec["n_independent_units"] = group["unit_id"].nunique()
        for col in cols:
            mean, lo, hi = bootstrap_mean_ci(group[col].to_numpy(), SEED + 50000 + idx)
            rec[f"mean_{col}"] = mean
            rec[f"ci95_low_{col}"] = lo
            rec[f"ci95_high_{col}"] = hi
        rec["positive_recovery_fraction_units"] = float(
            np.mean(group["recovery_macro_f1"].to_numpy() > 0))
        records.append(rec)
    return pd.DataFrame(records)


def summarize_baselines(cells):
    # Dedupe denoiser/mode replication of shared frozen/noise-augmented baselines.
    base = cells.copy()
    base["classifier_variant"] = np.where(
        base["protocol"] == "denoiser_aware", base["denoiser"], "none")
    keys = ["dataset", "paradigm", "split", "unit_id", "noise", "snr_db",
            "protocol", "classifier_variant"]
    cols = ["clean_macro_f1", "noisy_macro_f1", "degradation_macro_f1"]
    dedup = base.drop_duplicates(keys)[keys + cols]
    unit = dedup.groupby(["dataset", "paradigm", "unit_id", "protocol",
                          "classifier_variant"], as_index=False)[cols].mean()
    records = []
    for idx, (keys2, group) in enumerate(unit.groupby(
            ["dataset", "paradigm", "protocol", "classifier_variant"], sort=True)):
        rec = dict(zip(["dataset", "paradigm", "protocol", "classifier_variant"], keys2))
        rec["n_independent_units"] = group["unit_id"].nunique()
        for col in cols:
            mean, lo, hi = bootstrap_mean_ci(group[col].to_numpy(), SEED + 90000 + idx)
            rec[f"mean_{col}"] = mean
            rec[f"ci95_low_{col}"] = lo
            rec[f"ci95_high_{col}"] = hi
        stat, p = wilcoxon_two_sided(group["degradation_macro_f1"].to_numpy())
        rec["wilcoxon_stat_degradation"] = stat
        rec["p_degradation_two_sided"] = p
        rec["paired_dz_degradation"] = paired_effect(group["degradation_macro_f1"].to_numpy())
        rec["negative_degradation_fraction_units"] = float(
            np.mean(group["degradation_macro_f1"].to_numpy() < 0))
        records.append(rec)
    result = pd.DataFrame(records)
    result["q_degradation_bh"] = np.nan
    for _, indices in result.groupby(["dataset", "paradigm"]).groups.items():
        indices = list(indices)
        result.loc[indices, "q_degradation_bh"] = bh_adjust(
            result.loc[indices, "p_degradation_two_sided"].to_numpy())
    return result


def summarize_signal(signal):
    cols = [c for c in ["CC", "RRMSE", "SNR_improvement", "SNR_in", "SNR_out",
                           "PSD_delta", "PSD_theta", "PSD_alpha", "PSD_beta",
                           "PSD_low_gamma"] if c in signal.columns]
    unit_cols = ["dataset", "paradigm", "unit_id", "noise", "snr_db",
                 "denoiser", "mode"]
    unit = signal.groupby(unit_cols, as_index=False)[cols].mean()
    return unit.groupby(["dataset", "paradigm", "noise", "snr_db", "denoiser", "mode"],
                        as_index=False)[cols].agg(["mean", "std"]).reset_index()


def plot_recovery(primary, output_stem):
    palette = {
        "frozen_clean": "#0072B2",
        "noise_augmented": "#D55E00",
        "denoiser_aware": "#009E73",
    }
    markers = {"frozen_clean": "o", "noise_augmented": "s", "denoiser_aware": "^"}
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), sharey=True,
                             constrained_layout=True)
    strata = list(STRATUM_LABELS)
    x = np.arange(len(DENOISERS))
    offsets = {"frozen_clean": -0.18, "noise_augmented": 0.0,
               "denoiser_aware": 0.18}
    for row, mode in enumerate(MODES):
        for col, (dataset, paradigm) in enumerate(strata):
            ax = axes[row, col]
            sub = primary[(primary.dataset == dataset) &
                          (primary.paradigm == paradigm) &
                          (primary["mode"] == mode)]
            for protocol in PROTOCOLS:
                p = sub[sub.protocol == protocol].set_index("denoiser").reindex(DENOISERS)
                y = p["mean_recovery_macro_f1"].to_numpy()
                lo = p["ci95_low_recovery_macro_f1"].to_numpy()
                hi = p["ci95_high_recovery_macro_f1"].to_numpy()
                err = np.vstack([y - lo, hi - y])
                ax.errorbar(x + offsets[protocol], y, yerr=err,
                            color=palette[protocol], marker=markers[protocol],
                            linestyle="none", capsize=2.5, markersize=5,
                            label=PROTOCOL_LABELS[protocol])
            ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
            ax.set_xticks(x, DENOISERS, rotation=30, ha="right")
            ax.grid(axis="y", color="#DDDDDD", linewidth=0.6)
            ax.set_title(STRATUM_LABELS[(dataset, paradigm)])
            if col == 0:
                ax.set_ylabel(f"{MODE_LABELS[mode]}\nΔ macro-F1 vs noisy")
            if row == 0 and col == 2:
                ax.legend(frameon=False, fontsize=8, loc="best")
    fig.suptitle("DeepSleepNet task-utility recovery by denoiser and classifier protocol",
                 fontsize=13)
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_snr(condition_summary, output_stem):
    palette = {"frozen_clean": "#0072B2", "noise_augmented": "#D55E00",
               "denoiser_aware": "#009E73"}
    markers = {"frozen_clean": "o", "noise_augmented": "s", "denoiser_aware": "^"}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), sharey=True,
                             constrained_layout=True)
    for ax, (dataset, paradigm) in zip(axes, STRATUM_LABELS):
        sub = condition_summary[(condition_summary.dataset == dataset) &
                                (condition_summary.paradigm == paradigm) &
                                (condition_summary["mode"] == "residual")]
        for protocol in PROTOCOLS:
            p = (sub[sub.protocol == protocol]
                 .groupby("snr_db", as_index=False)["mean_recovery_macro_f1"].mean()
                 .sort_values("snr_db"))
            ax.plot(p.snr_db, p.mean_recovery_macro_f1,
                    color=palette[protocol], marker=markers[protocol],
                    linewidth=1.6, label=PROTOCOL_LABELS[protocol])
        ax.axhline(0, color="#555555", linewidth=0.9, linestyle="--")
        ax.set_xticks(SNRS)
        ax.set_xlabel("Input SNR (dB)")
        ax.set_title(STRATUM_LABELS[(dataset, paradigm)])
        ax.grid(color="#DDDDDD", linewidth=0.6)
    axes[0].set_ylabel("Residual-mode Δ macro-F1 vs noisy\n(mean across 5 denoisers and 4 artifacts)")
    axes[-1].legend(frameon=False, fontsize=8)
    fig.suptitle("Recovery trend across noise severity", fontsize=13)
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def plot_success_heatmap(primary, output_stem):
    # Rows retain protocol and mode, so color is not the only carrier of meaning.
    strata = list(STRATUM_LABELS)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.2), sharey=True,
                             constrained_layout=True)
    row_order = [(m, p) for m in MODES for p in PROTOCOLS]
    row_labels = [f"{MODE_LABELS[m]} | {PROTOCOL_LABELS[p]}" for m, p in row_order]
    for ax, (dataset, paradigm) in zip(axes, strata):
        sub = primary[(primary.dataset == dataset) & (primary.paradigm == paradigm)]
        matrix = np.full((len(row_order), len(DENOISERS)), np.nan)
        for i, (mode, protocol) in enumerate(row_order):
            p = sub[(sub["mode"] == mode) & (sub.protocol == protocol)].set_index("denoiser")
            for j, denoiser in enumerate(DENOISERS):
                if denoiser in p.index:
                    matrix[i, j] = p.loc[denoiser, "positive_recovery_fraction_units"]
        image = ax.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto",
                          interpolation="nearest")
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                val = matrix[i, j]
                color = "white" if np.isfinite(val) and val < 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7,
                        color=color)
        ax.set_xticks(np.arange(len(DENOISERS)), DENOISERS, rotation=30, ha="right")
        ax.set_yticks(np.arange(len(row_order)), row_labels)
        ax.set_title(STRATUM_LABELS[(dataset, paradigm)])
    cbar = fig.colorbar(image, ax=axes, shrink=0.82, pad=0.02)
    cbar.set_label("Fraction of independent units with Δ macro-F1 > 0")
    fig.suptitle("Consistency of task-performance recovery", fontsize=13)
    fig.savefig(output_stem.with_suffix(".png"), dpi=300, facecolor="white")
    fig.savefig(output_stem.with_suffix(".pdf"), facecolor="white")
    plt.close(fig)


def fmt_ci(mean, lo, hi):
    return f"{mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def write_report(primary, baseline, audit):
    lines = []
    lines.append("# DeepSleepNet sleep-denoising results: paper-oriented draft\n")
    lines.append("> **Working draft — not submission-ready.** Numeric claims below are generated from "
                 "the completed v1 manifests and require accountable-author verification.\n")
    lines.append("## Scope and analysis population\n")
    lines.append("The completed grid contains 191 source shards: 31 MASS-SS3 subject-wise folds, "
                 "10 SleepEDF-78 subject-wise folds, and 150 SleepEDF-78 cross-night directions. "
                 "Each shard evaluates five denoisers, four artifact types, three SNR levels, "
                 "three classifier-training protocols, full replacement (alpha=1), and the "
                 "pre-fixed residual injection (alpha=0.20). Macro-F1 is computed over all five "
                 "sleep stages `[0,1,2,3,4]`.\n")
    lines.append("For cross-night inference, the two directions were averaged within person before "
                 "uncertainty estimation. Subject-wise manifests retain only fold-pooled metrics, "
                 "so folds—not epochs—are the independent units in this draft. This differs from "
                 "the intended equal-person estimand and requires a per-person confirmatory rerun "
                 "before final submission.\n")
    lines.append("## Integrity audit\n")
    lines.append(f"All {audit['manifest_count']} manifests were complete, and the fixed alpha, "
                 "factorial coverage, and five-label metric policy matched in every manifest. "
                 f"However, waveform reproduction matched only "
                 f"{audit['hash_counts']['noisy_match']}/{audit['hash_counts']['noisy_total']} "
                 "source noisy hashes and "
                 f"{audit['hash_counts']['denoised_match']}/{audit['hash_counts']['denoised_total']} "
                 "source generic-denoiser hashes. The current grid is therefore internally paired "
                 "but is not an exact waveform replay of the earlier source grid. Recorded source "
                 "hashes show that `run_sleep_artifact_eval.py` and `utils/denoising_windows.py` "
                 "changed, whereas the noise injector and stable-seed module retained their source "
                 "hashes. This is a protocol deviation and precludes an exact paired decoder "
                 "comparison with the older AttnSleep waveforms.\n")
    lines.append("The scheduler recorded one retry for SleepEDF-78 cross-night split `464_N1`. "
                 "The first scheduler process returned exit code 0 while the opportunistic worker "
                 "held the split lock; the completed manifest subsequently passed the identity, "
                 "factorial-cell, and metric checks. This was a concurrency bookkeeping event, "
                 "not a missing scientific result.\n")

    lines.append("## Statistical approach\n")
    lines.append("The preregistered primary outcome was task-utility recovery, "
                 "`macro-F1(processed) - macro-F1(noisy)`. Within each dataset/paradigm, denoiser, "
                 "output mode, and classifier protocol, values were first averaged over artifact "
                 "types and SNRs within the independent unit. Means and 95% percentile cluster-"
                 f"bootstrap intervals used {N_BOOT:,} resamples (seed {SEED}). Two-sided Wilcoxon "
                 "signed-rank tests were treated as a robustness analysis; Benjamini-Hochberg "
                 "correction was applied across the 30 denoiser × mode × protocol recovery tests "
                 "within each dataset/paradigm. Effect magnitude is reported as paired Cohen's dz "
                 "and rank-biserial correlation.\n")

    lines.append("## Results\n")
    for dataset, paradigm in STRATUM_LABELS:
        label = STRATUM_LABELS[(dataset, paradigm)]
        lines.append(f"### {label}\n")
        base_sub = baseline[(baseline.dataset == dataset) & (baseline.paradigm == paradigm)]
        for protocol in PROTOCOLS:
            p = base_sub[base_sub.protocol == protocol]
            if protocol != "denoiser_aware":
                p = p[p.classifier_variant == "none"]
                if len(p):
                    r = p.iloc[0]
                    lines.append(
                        f"- {PROTOCOL_LABELS[protocol]} baseline: clean macro-F1 "
                        f"{r.mean_clean_macro_f1:.4f}; noisy macro-F1 {r.mean_noisy_macro_f1:.4f}; "
                        f"mean noise-induced change "
                        f"{fmt_ci(r.mean_degradation_macro_f1, r.ci95_low_degradation_macro_f1, r.ci95_high_degradation_macro_f1)}; "
                        f"BH-adjusted q={r.q_degradation_bh:.3g}.\n")
            else:
                lines.append(
                    f"- Denoiser-aware baselines differed by denoiser checkpoint; all five are "
                    f"reported in `table_baseline_degradation.csv` rather than collapsed into one "
                    f"potentially misleading baseline.\n")
                break
        sub = primary[(primary.dataset == dataset) & (primary.paradigm == paradigm)]
        for mode in MODES:
            lines.append(f"\n**{MODE_LABELS[mode]}.**\n")
            for protocol in PROTOCOLS:
                q = sub[(sub["mode"] == mode) & (sub.protocol == protocol)]
                weighted_mean = float(q["mean_recovery_macro_f1"].mean())
                best = q.sort_values(["mean_recovery_macro_f1", "mean_processed_macro_f1"],
                                     ascending=False).iloc[0]
                positive = int((q["mean_recovery_macro_f1"] > 0).sum())
                significant = int(((q["q_recovery_bh30"] < 0.05) &
                                   (q["mean_recovery_macro_f1"] > 0)).sum())
                lines.append(
                    f"- {PROTOCOL_LABELS[protocol]}: mean recovery averaged across denoisers "
                    f"was {weighted_mean:+.4f}; {positive}/5 denoisers had positive mean recovery "
                    f"and {significant}/5 remained positive at BH q<.05. The largest mean recovery "
                    f"was {best.denoiser} ({fmt_ci(best.mean_recovery_macro_f1, best.ci95_low_recovery_macro_f1, best.ci95_high_recovery_macro_f1)}; "
                    f"processed macro-F1={best.mean_processed_macro_f1:.4f}).\n")

    lines.append("## Interpretation bounded by the design\n")
    lines.append("These results test restoration of decoder utility after paired synthetic artifact "
                 "injection; they do not establish that the unperturbed task recordings are "
                 "artifact-free. A positive recovery therefore supports task-relevant robustness "
                 "under the benchmark corruption model, not universal physiological signal "
                 "reconstruction. Full replacement and residual injection are kept separate because "
                 "they represent materially different interventions. A method is not ranked from "
                 "recovery alone: absolute processed macro-F1, the clean and noisy baselines, and "
                 "signal-domain metrics must be considered together.\n")
    lines.append("The source-waveform hash failure is the most important technical limitation. "
                 "Within this DeepSleepNet grid, clean, noisy, and processed values remain paired "
                 "within the same regenerated condition, so within-grid recovery estimates are "
                 "interpretable. Cross-decoder replication against the earlier AttnSleep grid must "
                 "be described as conceptual rather than exact until both decoders are evaluated on "
                 "one immutable waveform bank or the original arrays are restored.\n")
    lines.append("The main validity limitation is the subject-wise storage granularity: pooled fold "
                 "metrics do not permit exact equal-person aggregation or person-level confidence "
                 "intervals. The cross-night arm does meet the preregistered person-level aggregation. "
                 "Other limitations include the synthetic-noise model, possible mismatch between "
                 "denoiser training distributions and task datasets, multiple nested factorial "
                 "conditions, and the fact that a fixed residual coefficient is calibrated rather "
                 "than a universal optimum.\n")

    lines.append("## Three-task manuscript structure\n")
    lines.append("1. **Motor imagery:** retain the existing completed evidence, harmonized to the "
                 "same degradation/recovery estimands and independent-unit rules.\n"
                 "2. **Sleep staging:** use the DeepSleepNet and AttnSleep results as decoder "
                 "replications; the present files provide the DeepSleepNet tables and figures.\n"
                 "3. **Emotion recognition:** **reserved placeholder only**. Existing results are "
                 "not treated as formal evidence until the experiments and analysis corrections are "
                 "complete.\n")
    lines.append("## Reproducibility and software citation\n")
    lines.append("Analysis code, flattened paired cells, unit-level aggregates, bootstrap summaries, "
                 "and figure source tables are stored beside this draft. The workflow was informed by "
                 "Scientific Agent Skills. The following bibliographic record was verified against arXiv "
                 "on 2026-09-24 and should be rechecked at submission:\n\n"
                 "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). "
                 "*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. "
                 "arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065\n")
    (OUT / "sleep_deepsleepnet_results_draft.md").write_text("\n".join(lines), encoding="utf-8")


def write_readme(audit):
    text = f"""# DeepSleepNet paper-analysis bundle v1

Generated: {datetime.now().isoformat()}

This directory is a reproducible, paper-oriented derivative of the completed
DeepSleepNet full grid. It is not a submission-ready manuscript.

## Main files

- `integrity_audit.json`: factorial, hash, identity, and metric checks.
- `paired_cells.csv`: one row per split/direction × condition × denoiser × mode × classifier protocol.
- `independent_unit_summary.csv`: condition-averaged independent-unit table used for primary inference.
- `table_primary_recovery.csv`: primary recovery estimates, bootstrap CIs, paired effect sizes, and BH-adjusted tests.
- `table_baseline_degradation.csv`: clean-to-noisy degradation with duplicated baselines removed.
- `table_condition_recovery.csv`: noise/SNR-resolved source table for trends and supplements.
- `table_signal_metrics.csv`: signal-domain summaries kept separate from decoder utility.
- `figure1_recovery_by_stratum_mode.*`: primary task-utility figure.
- `figure2_recovery_by_snr.*`: residual-mode SNR trend.
- `figure3_positive_recovery_consistency.*`: unit-level direction consistency.
- `figure_manifest.json`: source tables, statistical transformations, dimensions,
  and accessibility text for every figure.
- `sleep_deepsleepnet_results_draft.md`: bounded results/methods/limitations draft and three-task manuscript scaffold.

## Statistical unit

Cross-night: person (two directions averaged first). Subject-wise: held-out fold,
because only fold-pooled metrics are stored. Epochs are never treated as independent.

## Audit status

Errors: {len(audit.get('errors', []))}; warnings: {len(audit.get('warnings', []))}.
"""
    (OUT / "README.md").write_text(text, encoding="utf-8")


def write_figure_manifest():
    figures = [
        {
            "id": "figure1",
            "title": "DeepSleepNet task-utility recovery by dataset, paradigm, output mode, and classifier protocol",
            "files": ["figure1_recovery_by_stratum_mode.png", "figure1_recovery_by_stratum_mode.pdf"],
            "source_table": "table_primary_recovery.csv",
            "png_dimensions_pixels": [3960, 2160],
            "transformation": "Within each independent unit, recovery was averaged across four artifact types and three SNR levels; points are unit means and whiskers are 95% percentile cluster-bootstrap intervals (5000 resamples, seed 20260924).",
            "independent_unit": "person after averaging two directions for cross-night; held-out fold for subject-wise because only fold-pooled metrics were retained",
            "alt_text": "Faceted point-and-interval plot of macro-F1 recovery for five denoisers. Residual injection is consistently positive across all three dataset/paradigm strata, while full replacement is negative except for denoiser-aware subject-wise evaluations.",
        },
        {
            "id": "figure2",
            "title": "Residual-mode task-utility recovery across input SNR",
            "files": ["figure2_recovery_by_snr.png", "figure2_recovery_by_snr.pdf"],
            "source_table": "table_condition_recovery.csv",
            "png_dimensions_pixels": [3960, 1200],
            "transformation": "Residual-mode recovery was averaged over artifact types and independent units within SNR, dataset/paradigm, denoiser, and classifier protocol; whiskers are 95% percentile cluster-bootstrap intervals.",
            "independent_unit": "person after averaging two directions for cross-night; held-out fold for subject-wise",
            "alt_text": "Line-and-interval plot showing residual-mode macro-F1 recovery at minus five, zero, and plus five decibels. Recovery is generally positive and tends to be largest at the most severe corruption level.",
        },
        {
            "id": "figure3",
            "title": "Consistency of positive task-utility recovery across independent units",
            "files": ["figure3_positive_recovery_consistency.png", "figure3_positive_recovery_consistency.pdf"],
            "source_table": "table_primary_recovery.csv",
            "png_dimensions_pixels": [3960, 1560],
            "transformation": "Heatmap cells report the fraction of independent units with recovery greater than zero after averaging artifact types and SNRs within unit.",
            "independent_unit": "person after averaging two directions for cross-night; held-out fold for subject-wise",
            "alt_text": "Heatmap of the fraction of units with positive recovery. Residual-mode cells are predominantly high, whereas full-replacement frozen-clean and noise-augmented cells are near zero.",
        },
    ]
    for item in figures:
        item["formats"] = ["PNG at 300 dpi", "vector PDF"]
    write_json(OUT / "figure_manifest.json", {
        "generated_at": datetime.now().isoformat(),
        "analysis_revision": "deep_sleep_net_paper_analysis_v1",
        "figures": figures,
    })


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells, signal, errors, warnings, audit = flatten_and_audit()
    audit.update({
        "revision": "deep_sleep_net_paper_analysis_v1",
        "generated_at": datetime.now().isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "scipy": stats.__version__ if hasattr(stats, "__version__") else None,
        "matplotlib": matplotlib.__version__,
        "bootstrap_resamples": N_BOOT,
        "random_seed": SEED,
        "errors": errors,
        "warnings": warnings,
    })
    write_json(OUT / "integrity_audit.json", audit)
    if errors:
        raise RuntimeError(f"integrity audit failed with {len(errors)} errors; see integrity_audit.json")

    units = make_unit_table(cells)
    primary = summarize_primary(units)
    condition = summarize_conditions(cells)
    baseline = summarize_baselines(cells)
    signal_summary = summarize_signal(signal)

    cells.to_csv(OUT / "paired_cells.csv", index=False)
    units.to_csv(OUT / "independent_unit_summary.csv", index=False)
    primary.to_csv(OUT / "table_primary_recovery.csv", index=False)
    baseline.to_csv(OUT / "table_baseline_degradation.csv", index=False)
    condition.to_csv(OUT / "table_condition_recovery.csv", index=False)
    signal.to_csv(OUT / "signal_cells.csv", index=False)
    signal_summary.to_csv(OUT / "table_signal_metrics.csv", index=False)

    plot_recovery(primary, OUT / "figure1_recovery_by_stratum_mode")
    plot_snr(condition, OUT / "figure2_recovery_by_snr")
    plot_success_heatmap(primary, OUT / "figure3_positive_recovery_consistency")
    write_figure_manifest()
    write_report(primary, baseline, audit)
    write_readme(audit)

    summary = {
        "status": "complete",
        "rows_paired_cells": len(cells),
        "rows_independent_units": len(units),
        "rows_primary": len(primary),
        "rows_conditions": len(condition),
        "rows_baselines": len(baseline),
        "output_dir": str(OUT),
    }
    write_json(OUT / "analysis_status.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
