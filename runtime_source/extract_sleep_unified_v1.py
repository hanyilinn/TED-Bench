#!/usr/bin/env python3
"""Audit and aggregate the latest AttnSleep and DeepSleepNet sleep grids.

This script intentionally does not pool the two decoders into a single inferential
estimate because their residual coefficients and regenerated waveform banks differ.
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path("/data2/ylhan2026/09_Benchmark_EEGDenoise")
OUT = ROOT / "analysis_sleep_unified_attnsleep_deepsleepnet_v1"
CONFIGS = {
    "AttnSleep": {
        "root": ROOT / "results_sleep_attnsleep_residual_v2",
        "alpha": 0.5,
        "revision": "sleep_attnsleep_residual_grid_v2",
    },
    "DeepSleepNet": {
        "root": ROOT / "experiments/deepsleepnet_full_grid_v1/outputs",
        "alpha": 0.2,
        "revision": "sleep_deepsleepnet_residual_full_grid_v1",
    },
}
DENOISERS = ["EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet"]
NOISES = ["EOG", "EMG", "ECG", "motion"]
SNRS = [-5.0, 0.0, 5.0]
PROTOCOLS = ["frozen_clean", "noise_augmented", "denoiser_aware"]
MODES = ["generic", "residual"]
EXPECTED_STRATA = {
    ("mass_ss3", "subject_wise"): 31,
    ("sleepedf78", "subject_wise"): 10,
    ("sleepedf78", "cross_night"): 150,
}
SEED = 20260925
N_BOOT = 5000


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
    tmp.replace(path)


def unit_id(manifest):
    identity = manifest["identity"]
    dataset = identity["dataset"]
    paradigm = identity["paradigm"]
    split = identity["split"]
    if paradigm == "cross_night":
        person = (manifest.get("split_meta") or {}).get("person")
        if person is None:
            person = str(split).split("_")[0]
        return f"{dataset}:person:{person}", "person"
    return f"{dataset}:fold:{split}", "fold"


def metric_value(block, decoder, where, errors, metric_audit):
    value = block.get("macro_f1")
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        errors.append(f"invalid macro_f1 at {where}: {value!r}")
        return np.nan
    value = float(value)
    if not 0 <= value <= 1:
        errors.append(f"out-of-range macro_f1 at {where}: {value}")
    class_values = [block.get(f"f1_class_{idx}") for idx in range(5)]
    present = [isinstance(item, (int, float)) and math.isfinite(float(item))
               for item in class_values]
    metric_audit["metric_blocks"] += 1
    if all(present):
        expected = float(np.mean(class_values))
        if abs(expected - value) > 1e-10:
            errors.append(f"five-class macro_f1 mismatch at {where}: {value} vs {expected}")
        value = expected
    elif decoder == "AttnSleep":
        # The legacy AttnSleep evaluator stored per-class F1 only for labels
        # present in y_true and used sklearn's implicit union of y_true/y_pred
        # for macro_f1.  Hence the macro denominator could change by condition.
        # The fixed five-stage metric is exactly recoverable from the stored
        # per-class values: an absent ground-truth stage has F1=0 under
        # labels=[0,1,2,3,4].  Reconstruct it here without re-running inference.
        fixed = [float(item) if ok else 0.0
                 for item, ok in zip(class_values, present)]
        value = float(np.mean(fixed))
        metric_audit["attnsleep_fixed_label_reconstructions"] += 1
        metric_audit["attnsleep_missing_component_counts"][str(sum(not ok for ok in present))] += 1
    else:
        errors.append(f"missing fixed-label F1 components at {where}")
    label_space = block.get("metric_label_space")
    if label_space is not None and label_space != [0, 1, 2, 3, 4]:
        errors.append(f"metric label space mismatch at {where}: {label_space}")
    return value


def bootstrap_mean(values, seed):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(N_BOOT, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))


def wilcoxon(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values) or np.allclose(values, 0):
        return 0.0, 1.0
    result = stats.wilcoxon(values, alternative="two-sided", zero_method="wilcox")
    return float(result.statistic), float(result.pvalue)


def bh(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values)
    ranked = values[order]
    adjusted = ranked * len(values) / np.arange(1, len(values) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    out = np.empty_like(adjusted)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def summarize(frame, group_cols, value_col="recovery_macro_f1", family_cols=None):
    records = []
    for idx, (keys, group) in enumerate(frame.groupby(group_cols, sort=True)):
        if not isinstance(keys, tuple):
            keys = (keys,)
        values = group[value_col].to_numpy(dtype=float)
        mean, low, high = bootstrap_mean(values, SEED + 97 * idx)
        stat, p = wilcoxon(values)
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
        record = dict(zip(group_cols, keys))
        record.update({
            "n_independent_units": int(group["unit_id"].nunique()),
            "mean": mean,
            "ci95_low": low,
            "ci95_high": high,
            "sd": sd,
            "median": float(np.median(values)),
            "positive_fraction": float(np.mean(values > 0)),
            "wilcoxon_stat": stat,
            "p_two_sided": p,
            "paired_dz": float(mean / sd) if sd and np.isfinite(sd) and sd > 0 else np.nan,
        })
        records.append(record)
    result = pd.DataFrame(records)
    if family_cols and len(result):
        result["q_bh"] = np.nan
        for _, indexes in result.groupby(family_cols, sort=False).groups.items():
            indexes = list(indexes)
            result.loc[indexes, "q_bh"] = bh(result.loc[indexes, "p_two_sided"].to_numpy())
    return result


def parse_all():
    errors = []
    warnings = []
    metric_audit = {
        "metric_blocks": 0,
        "attnsleep_fixed_label_reconstructions": 0,
        "attnsleep_missing_component_counts": defaultdict(int),
        "policy": "fixed five-stage macro-F1; absent stored AttnSleep class components are reconstructed as zero",
    }
    rows = []
    manifest_counts = {}
    stratum_counts = defaultdict(dict)
    unit_kinds = defaultdict(set)
    waveform = defaultdict(lambda: {"noisy": {}, "generic": {}})
    identity_hashes = defaultdict(dict)

    for decoder, cfg in CONFIGS.items():
        paths = sorted(cfg["root"].rglob("manifest.json"))
        manifest_counts[decoder] = len(paths)
        if len(paths) != 191:
            errors.append(f"{decoder}: expected 191 manifests, found {len(paths)}")
        for path in paths:
            manifest = read_json(path)
            identity = manifest.get("identity") or {}
            dataset = identity.get("dataset")
            paradigm = identity.get("paradigm")
            split = identity.get("split")
            tag = f"{decoder}/{dataset}/{paradigm}/{split}"
            if manifest.get("status") != "complete":
                errors.append(f"incomplete manifest: {tag}")
            if identity.get("revision") != cfg["revision"]:
                errors.append(f"revision mismatch: {tag}/{identity.get('revision')}")
            if float(identity.get("alpha", np.nan)) != cfg["alpha"]:
                errors.append(f"alpha mismatch: {tag}/{identity.get('alpha')}")
            if set(identity.get("denoisers", [])) != set(DENOISERS):
                errors.append(f"denoiser set mismatch: {tag}")
            if set(identity.get("noise_types", [])) != set(NOISES):
                errors.append(f"noise set mismatch: {tag}")
            if sorted(identity.get("snr_levels", [])) != SNRS:
                errors.append(f"SNR set mismatch: {tag}")
            stratum_counts[decoder][f"{dataset}/{paradigm}"] = (
                stratum_counts[decoder].get(f"{dataset}/{paradigm}", 0) + 1)
            unit, kind = unit_id(manifest)
            unit_kinds[decoder].add((unit, kind))
            identity_hashes[decoder][(dataset, paradigm, split)] = manifest.get("identity_sha256")

            clean = (manifest.get("clean_current") or {}).get(decoder, {})
            conditions = manifest.get("conditions") or {}
            if len(conditions) != 12:
                errors.append(f"condition count mismatch: {tag}/{len(conditions)}")
            seen = set()
            for condition_key, condition in conditions.items():
                noise = condition.get("noise_type")
                snr = float(condition.get("snr_db"))
                seen.add((noise, snr))
                waveform[decoder]["noisy"][(dataset, paradigm, split, condition_key)] = condition.get("current_noisy_sha256")
                noisy_shared = (condition.get("noisy") or {}).get(decoder, {})
                denoisers = condition.get("denoisers") or {}
                if set(denoisers) != set(DENOISERS):
                    errors.append(f"denoiser cells mismatch: {tag}/{condition_key}")
                for denoiser in DENOISERS:
                    cell = denoisers.get(denoiser) or {}
                    waveform[decoder]["generic"][(dataset, paradigm, split, condition_key, denoiser)] = cell.get("current_denoised_sha256")
                    for mode in MODES:
                        mode_block = cell.get(mode) or {}
                        if mode == "residual" and float(mode_block.get("alpha", np.nan)) != cfg["alpha"]:
                            errors.append(f"residual alpha mismatch: {tag}/{condition_key}/{denoiser}")
                        classifiers = (mode_block.get("classifiers") or {}).get(decoder, {})
                        for protocol in PROTOCOLS:
                            if protocol == "denoiser_aware":
                                clean_block = (clean.get("denoiser_aware") or {}).get(denoiser, {})
                                noisy_block = cell.get("noisy_denoiser_aware") or {}
                            else:
                                clean_block = clean.get(protocol) or {}
                                noisy_block = noisy_shared.get(protocol) or {}
                            processed_block = classifiers.get(protocol) or {}
                            where = f"{tag}/{condition_key}/{denoiser}/{mode}/{protocol}"
                            c = metric_value(clean_block, decoder, where + "/clean", errors, metric_audit)
                            n = metric_value(noisy_block, decoder, where + "/noisy", errors, metric_audit)
                            p = metric_value(processed_block, decoder, where + "/processed", errors, metric_audit)
                            rows.append({
                                "decoder": decoder,
                                "residual_alpha": cfg["alpha"],
                                "dataset": dataset,
                                "paradigm": paradigm,
                                "split": split,
                                "unit_id": unit,
                                "unit_kind": kind,
                                "noise": noise,
                                "snr_db": snr,
                                "denoiser": denoiser,
                                "mode": mode,
                                "protocol": protocol,
                                "clean_macro_f1": c,
                                "noisy_macro_f1": n,
                                "processed_macro_f1": p,
                                "degradation_macro_f1": n - c,
                                "recovery_macro_f1": p - n,
                                "remaining_gap_macro_f1": p - c,
                            })
            expected = {(noise, snr) for noise in NOISES for snr in SNRS}
            if seen != expected:
                errors.append(f"factorial coverage mismatch: {tag}")

    for decoder in CONFIGS:
        for (dataset, paradigm), expected in EXPECTED_STRATA.items():
            observed = stratum_counts[decoder].get(f"{dataset}/{paradigm}", 0)
            if observed != expected:
                errors.append(f"{decoder}/{dataset}/{paradigm}: expected {expected}, found {observed}")

    waveform_overlap = {}
    for kind in ["noisy", "generic"]:
        left = waveform["AttnSleep"][kind]
        right = waveform["DeepSleepNet"][kind]
        keys = sorted(set(left) & set(right))
        matches = sum(left[key] == right[key] for key in keys)
        waveform_overlap[kind] = {"compared": len(keys), "sha256_matches": matches}
    if waveform_overlap["noisy"]["sha256_matches"] != waveform_overlap["noisy"]["compared"]:
        warnings.append("decoder grids do not share one immutable noisy waveform bank")
    if waveform_overlap["generic"]["sha256_matches"] != waveform_overlap["generic"]["compared"]:
        warnings.append("some generic denoised waveform hashes differ between decoder grids; decoder results are treated as replications, not paired head-to-head comparisons")
    if CONFIGS["AttnSleep"]["alpha"] != CONFIGS["DeepSleepNet"]["alpha"]:
        warnings.append("decoder-specific residual alpha values differ; do not interpret decoder contrasts as causal head-to-head comparisons")
    if metric_audit["attnsleep_fixed_label_reconstructions"]:
        warnings.append("legacy AttnSleep macro-F1 was reconstructed from stored per-class F1 values onto the fixed five-stage label space")
    metric_audit["attnsleep_missing_component_counts"] = dict(
        metric_audit["attnsleep_missing_component_counts"])

    audit = {
        "generated_at": datetime.now().isoformat(),
        "status": "failed" if errors else "complete",
        "analysis_revision": "sleep_unified_attnsleep_deepsleepnet_v1",
        "source_roots": {key: str(value["root"]) for key, value in CONFIGS.items()},
        "residual_alpha": {key: value["alpha"] for key, value in CONFIGS.items()},
        "expected_revisions": {key: value["revision"] for key, value in CONFIGS.items()},
        "manifest_counts": manifest_counts,
        "stratum_counts": dict(stratum_counts),
        "unit_counts": {
            decoder: {
                "fold": sum(kind == "fold" for _, kind in values),
                "person": sum(kind == "person" for _, kind in values),
            }
            for decoder, values in unit_kinds.items()
        },
        "cross_decoder_waveform_overlap": waveform_overlap,
        "metric_audit": metric_audit,
        "errors": errors,
        "warnings": warnings,
        "python": sys.version,
        "platform": platform.platform(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "bootstrap_resamples": N_BOOT,
        "random_seed": SEED,
    }
    return pd.DataFrame(rows), audit


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells, audit = parse_all()
    write_json(OUT / "integrity_audit.json", audit)
    if audit["errors"]:
        raise RuntimeError(f"audit failed with {len(audit['errors'])} errors")

    unit_cols = ["decoder", "residual_alpha", "dataset", "paradigm", "unit_id", "unit_kind", "denoiser", "mode", "protocol"]
    unit = cells.groupby(unit_cols, as_index=False)[
        ["clean_macro_f1", "noisy_macro_f1", "processed_macro_f1", "degradation_macro_f1", "recovery_macro_f1", "remaining_gap_macro_f1"]
    ].mean()

    denoiser_summary = summarize(
        unit,
        ["decoder", "residual_alpha", "dataset", "paradigm", "mode", "protocol", "denoiser"],
        family_cols=["decoder", "dataset", "paradigm"],
    )

    unit_decoder = unit.groupby(
        ["decoder", "residual_alpha", "dataset", "paradigm", "unit_id", "unit_kind", "mode", "protocol"],
        as_index=False,
    )[["clean_macro_f1", "noisy_macro_f1", "processed_macro_f1", "degradation_macro_f1", "recovery_macro_f1", "remaining_gap_macro_f1"]].mean()
    decoder_summary = summarize(
        unit_decoder,
        ["decoder", "residual_alpha", "dataset", "paradigm", "mode", "protocol"],
        family_cols=["decoder", "dataset", "paradigm"],
    )

    # Add separately bootstrapped absolute anchors and closure ratio to the decoder summary.
    anchor_records = []
    for idx, (keys, group) in enumerate(unit_decoder.groupby(
        ["decoder", "residual_alpha", "dataset", "paradigm", "mode", "protocol"], sort=True
    )):
        record = dict(zip(["decoder", "residual_alpha", "dataset", "paradigm", "mode", "protocol"], keys))
        for column in ["clean_macro_f1", "noisy_macro_f1", "processed_macro_f1", "degradation_macro_f1", "remaining_gap_macro_f1"]:
            mean, low, high = bootstrap_mean(group[column].to_numpy(), SEED + 100003 + idx * 101)
            record[f"mean_{column}"] = mean
            record[f"ci95_low_{column}"] = low
            record[f"ci95_high_{column}"] = high
        loss = -record["mean_degradation_macro_f1"]
        record["closure_ratio_of_means"] = record.get("mean_recovery_macro_f1", np.nan) / loss if loss > 0 else np.nan
        anchor_records.append(record)
    anchors = pd.DataFrame(anchor_records)
    decoder_summary = decoder_summary.merge(
        anchors,
        on=["decoder", "residual_alpha", "dataset", "paradigm", "mode", "protocol"],
        how="left",
    )
    decoder_summary["closure_ratio_of_means"] = (
        decoder_summary["mean"] / -decoder_summary["mean_degradation_macro_f1"]
    ).where(decoder_summary["mean_degradation_macro_f1"] < 0)

    residual_frozen = cells[(cells["mode"] == "residual") & (cells["protocol"] == "frozen_clean")]
    snr_unit = residual_frozen.groupby(
        ["decoder", "residual_alpha", "dataset", "paradigm", "unit_id", "unit_kind", "snr_db"], as_index=False
    )["recovery_macro_f1"].mean()
    snr_summary = summarize(snr_unit, ["decoder", "residual_alpha", "dataset", "paradigm", "snr_db"])

    artifact_snr_unit = residual_frozen.groupby(
        ["decoder", "residual_alpha", "dataset", "paradigm", "unit_id", "unit_kind", "noise", "snr_db"], as_index=False
    )["recovery_macro_f1"].mean()
    artifact_snr_summary = summarize(
        artifact_snr_unit,
        ["decoder", "residual_alpha", "dataset", "paradigm", "noise", "snr_db"],
    )

    cells.to_csv(OUT / "paired_cells.csv", index=False)
    unit.to_csv(OUT / "independent_unit_by_denoiser.csv", index=False)
    unit_decoder.to_csv(OUT / "independent_unit_decoder_mean.csv", index=False)
    denoiser_summary.to_csv(OUT / "table_denoiser_summary.csv", index=False)
    decoder_summary.to_csv(OUT / "table_decoder_summary.csv", index=False)
    snr_summary.to_csv(OUT / "table_snr_summary.csv", index=False)
    artifact_snr_summary.to_csv(OUT / "table_artifact_snr_summary.csv", index=False)

    status = {
        "status": "complete",
        "paired_cells": len(cells),
        "independent_unit_by_denoiser": len(unit),
        "decoder_summary_rows": len(decoder_summary),
        "denoiser_summary_rows": len(denoiser_summary),
        "snr_summary_rows": len(snr_summary),
        "artifact_snr_summary_rows": len(artifact_snr_summary),
        "output_dir": str(OUT),
    }
    write_json(OUT / "analysis_status.json", status)
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
