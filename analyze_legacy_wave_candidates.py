#!/usr/bin/env python3
"""Summarize legacy float16 wave-grid results for candidate generation only.

These values are explicitly non-confirmatory because the source cache predates
the finite-float32 gate.  The output is used only to decide what to test again
on the rebuilt float32 cache.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parent
FILES = {
    "seed": ROOT / "server_snapshot" / "emotion_waveform_20260925" / "legacy_seed_long_dep.csv",
    "seediv": ROOT / "server_snapshot" / "emotion_waveform_20260925" / "legacy_seediv_long_dep.csv",
}
WAVE = {"TSception", "DeepConvNet"}
AVAILABLE_F32_DENOISERS = {"EEGDnet", "EEGIFNet", "SimpleCNN"}


def summarize(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if row["classifier"] in WAVE and row["protocol"] in {
            "frozen_clean", "noise_augmented"
        }:
            groups[(row["classifier"], row["protocol"])].append(row)

    output = {}
    for (clf, protocol), group in sorted(groups.items()):
        by_split: dict[str, list[dict]] = defaultdict(list)
        for row in group:
            by_split[row["split"]].append(row)
        split_rows = []
        by_den_values: dict[str, list[float]] = defaultdict(list)
        for split, srows in sorted(by_split.items()):
            clean = [float(r["macro_f1"]) for r in srows if r["kind"] == "clean"]
            noisy = [float(r["macro_f1"]) for r in srows if r["kind"] == "noisy"]
            den = [
                float(r["macro_f1"])
                for r in srows
                if r["kind"] == "denoised"
                and r["denoiser"] in AVAILABLE_F32_DENOISERS
            ]
            if not clean or not noisy or not den:
                continue
            noisy_mean = mean(noisy)
            den_mean = mean(den)
            for denoiser in sorted(AVAILABLE_F32_DENOISERS):
                vals = [
                    float(r["macro_f1"])
                    for r in srows
                    if r["kind"] == "denoised" and r["denoiser"] == denoiser
                ]
                if vals:
                    by_den_values[denoiser].append(mean(vals) - noisy_mean)
            split_rows.append({
                "split": split,
                "clean": mean(clean),
                "degradation": mean(clean) - noisy_mean,
                "recovery": den_mean - noisy_mean,
            })
        output[f"{clf}|{protocol}"] = {
            "n_splits": len(split_rows),
            "clean_mean": mean(r["clean"] for r in split_rows),
            "degradation_mean": mean(r["degradation"] for r in split_rows),
            "degradation_median": median(r["degradation"] for r in split_rows),
            "recovery_mean": mean(r["recovery"] for r in split_rows),
            "recovery_median": median(r["recovery"] for r in split_rows),
            "recovery_positive_splits": sum(r["recovery"] > 0 for r in split_rows),
            "recovery_by_available_f32_denoiser": {
                d: {
                    "mean": mean(v),
                    "median": median(v),
                    "positive_splits": sum(x > 0 for x in v),
                    "n": len(v),
                }
                for d, v in sorted(by_den_values.items())
            },
        }
    return output


if __name__ == "__main__":
    result = {
        "claim_status": "candidate_generation_only_invalid_legacy_float16_cache",
        "datasets": {name: summarize(path) for name, path in FILES.items()},
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
