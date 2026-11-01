#!/usr/bin/env python3
"""Quantify amplitude and distribution drift in cached denoiser outputs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.noise_injector_v2 import restore_amplitude, standardize_per_channel


def _read_json(path: Path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _load(root: Path, record, indices=None):
    value = np.load(root / record["path"], mmap_mode="r")
    if indices is None:
        return np.asarray(value)
    return np.asarray(value[indices], dtype=np.float32)


def _quantiles(value):
    value = np.asarray(value, dtype=np.float64)
    return {
        "q05": float(np.quantile(value, 0.05)),
        "median": float(np.quantile(value, 0.50)),
        "q95": float(np.quantile(value, 0.95)),
    }


def _signal_summary(value):
    value = np.asarray(value, dtype=np.float64)
    channel_mean = value.mean(axis=-1)
    channel_std = value.std(axis=-1)
    channel_rms = np.sqrt(np.mean(value * value, axis=-1))
    return {
        "global_mean": float(value.mean()),
        "global_std": float(value.std()),
        "global_rms": float(np.sqrt(np.mean(value * value))),
        "channel_mean": _quantiles(channel_mean),
        "channel_std": _quantiles(channel_std),
        "channel_rms": _quantiles(channel_rms),
    }


def _condition_summary(clean, noisy, denoised):
    eps = 1e-20
    clean_mean = clean.mean(axis=-1)
    noisy_mean = noisy.mean(axis=-1)
    denoised_mean = denoised.mean(axis=-1)
    clean_std = clean.std(axis=-1)
    noisy_std = noisy.std(axis=-1)
    denoised_std = denoised.std(axis=-1)
    clean_rms = np.sqrt(np.mean(clean * clean, axis=-1))
    noisy_rms = np.sqrt(np.mean(noisy * noisy, axis=-1))
    denoised_rms = np.sqrt(np.mean(denoised * denoised, axis=-1))
    std_ratio_clean = denoised_std / np.maximum(clean_std, eps)
    std_ratio_noisy = denoised_std / np.maximum(noisy_std, eps)
    return {
        "clean": _signal_summary(clean),
        "noisy": _signal_summary(noisy),
        "denoised": _signal_summary(denoised),
        "denoised_std_over_clean": _quantiles(std_ratio_clean),
        "denoised_std_over_noisy": _quantiles(std_ratio_noisy),
        "denoised_rms_over_clean": _quantiles(
            denoised_rms / np.maximum(clean_rms, eps)
        ),
        "denoised_rms_over_noisy": _quantiles(
            denoised_rms / np.maximum(noisy_rms, eps)
        ),
        "denoised_mean_shift_over_clean_std": _quantiles(
            np.abs(denoised_mean - clean_mean) / np.maximum(clean_std, eps)
        ),
        "noisy_mean_shift_over_clean_std": _quantiles(
            np.abs(noisy_mean - clean_mean) / np.maximum(clean_std, eps)
        ),
        "fraction_denoised_std_outside_20pct_of_clean": float(
            np.mean((std_ratio_clean < 0.8) | (std_ratio_clean > 1.2))
        ),
        "fraction_denoised_std_outside_20pct_of_noisy": float(
            np.mean((std_ratio_noisy < 0.8) | (std_ratio_noisy > 1.2))
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--denoiser", required=True)
    parser.add_argument("--max-trials", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260829)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    fold_dir = args.cache_dir / "folds" / f"fold_{args.fold}"
    fold_manifest = _read_json(fold_dir / "manifest.json")
    model_dir = fold_dir / "denoisers" / args.denoiser
    model_manifest = _read_json(model_dir / "manifest.json")
    n_test = int(fold_manifest["arrays"]["test_clean"]["shape"][0])
    count = min(args.max_trials, n_test)
    indices = np.sort(
        np.random.RandomState(args.seed).choice(n_test, count, replace=False)
    )
    clean = _load(fold_dir, fold_manifest["arrays"]["test_clean"], indices)

    output = {
        "cache_dir": str(args.cache_dir.resolve()),
        "fold": args.fold,
        "denoiser": args.denoiser,
        "sampled_trials": int(count),
        "sample_indices": indices.tolist(),
        "conditions": {},
    }
    round_trip_done = False
    for noise_type in fold_manifest["noise_types"]:
        residual = _load(
            fold_dir,
            fold_manifest["test_corruptions"][noise_type]["base_residual"],
            indices,
        )
        for snr_db in fold_manifest["snr_levels"]:
            condition = f"{float(snr_db):.1f}dB"
            noisy = clean + residual * 10.0 ** (-0.05 * float(snr_db))
            record = model_manifest["test_outputs"][noise_type][condition][
                "denoised"
            ]
            denoised = _load(model_dir, record, indices)
            key = f"{noise_type}_{condition}"
            output["conditions"][key] = _condition_summary(
                clean, noisy, denoised
            )
            if not round_trip_done:
                standardized, scale = standardize_per_channel(noisy[..., :512])
                restored = restore_amplitude(standardized, scale)
                output["standardization_round_trip"] = {
                    "max_abs_error": float(np.max(np.abs(restored - noisy[..., :512]))),
                    "standardized_channel_std": _quantiles(
                        standardized.std(axis=-1)
                    ),
                    "standardized_channel_mean": _quantiles(
                        standardized.mean(axis=-1)
                    ),
                    "centers_mean": False,
                }
                round_trip_done = True

    rendered = json.dumps(output, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if not args.quiet:
        print(rendered)


if __name__ == "__main__":
    main()
