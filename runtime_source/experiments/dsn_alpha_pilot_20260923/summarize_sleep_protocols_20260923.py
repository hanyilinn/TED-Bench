#!/usr/bin/env python3
"""Three same-waveform DeepSleepNet training protocols on SleepEDF EOG 0 dB."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def ci(values):
    a = np.asarray(values, dtype=float)
    ix = np.random.default_rng(20260923).integers(0, len(a), (20000, len(a)))
    return np.quantile(a[ix].mean(axis=1), [.025, .975]).tolist()


rows = []
for i in range(1, 11):
    split = "fold_%02d" % i
    files = {
        "frozen_clean": HERE / "generic_outputs/sleepedf78" / split / "summary.json",
        "noise_augmented": HERE / "noiseaug_outputs/sleepedf78" / split / "summary.json",
        "denoiser_aware": HERE / "aware_outputs/sleepedf78" / split / "summary.json",
    }
    data = {k: read(p) for k, p in files.items()}
    hashes = [v["test"]["noisy_sha256"] for v in data.values()]
    assert len(set(hashes)) == 1, split
    den_hashes = [v["test"]["generic_denoised_sha256"] for v in data.values()]
    assert len(set(den_hashes)) == 1, split
    row = {"split": split, "protocols": {}}
    for name, result in data.items():
        assert result["status"] == "complete", split
        t = result["test"]
        key = "%.3f" % result["selected_alpha"]
        row["protocols"][name] = {
            "alpha": result["selected_alpha"],
            "clean": t["clean"]["macro_f1"],
            "noisy": t["noisy"]["macro_f1"],
            "residual": t["alphas"][key]["metrics"]["macro_f1"],
            "full": t["alphas"]["1.000"]["metrics"]["macro_f1"],
            "n3_noisy": t["noisy"]["f1_class_3"],
            "n3_residual": t["alphas"][key]["metrics"]["f1_class_3"],
        }
    rows.append(row)
summary = {"n": len(rows), "waveform_hash_exact_count": len(rows), "protocols": {}}
for name in ("frozen_clean", "noise_augmented", "denoiser_aware"):
    arr = np.asarray([[r["protocols"][name][k] for k in ("clean", "noisy", "residual", "full", "n3_noisy", "n3_residual")] for r in rows])
    gain = arr[:, 2] - arr[:, 1]
    summary["protocols"][name] = {
        "clean": float(arr[:, 0].mean()), "noisy": float(arr[:, 1].mean()),
        "residual": float(arr[:, 2].mean()), "full": float(arr[:, 3].mean()),
        "n3_noisy": float(arr[:, 4].mean()), "n3_residual": float(arr[:, 5].mean()),
        "gain": {"mean": float(gain.mean()), "ci95": ci(gain), "positive": int((gain > 0).sum())},
        "restoration_fraction_of_mean_gap": float(gain.mean() / (arr[:, 0].mean() - arr[:, 1].mean())),
    }
for name in ("noise_augmented", "denoiser_aware"):
    diffs = [r["protocols"][name]["residual"] - r["protocols"]["frozen_clean"]["residual"] for r in rows]
    summary["protocols"][name]["absolute_residual_minus_frozen"] = {
        "mean": float(np.mean(diffs)), "ci95": ci(diffs), "positive": sum(v > 0 for v in diffs)}
result = {"summary": summary, "rows": rows}
path = HERE / "analysis_sleep_protocols_summary.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True))
print("wrote", path)
