#!/usr/bin/env python3
"""Same-checkpoint denoiser-aware DeepSleepNet subject-wise comparison."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def ci(values):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20260923)
    idx = rng.integers(0, len(v), (20000, len(v)))
    return np.quantile(v[idx].mean(axis=1), [.025, .975]).tolist()


def summarize(dataset, expected):
    rows = []
    for p in sorted((HERE / "aware_outputs" / dataset).glob("fold_*/summary.json")):
        a = read(p)
        b = read(HERE / "generic_outputs" / dataset / p.parent.name / "summary.json")
        assert a["status"] == b["status"] == "complete", p
        ta, tb = a["test"], b["test"]
        assert ta["noisy_sha256"] == tb["noisy_sha256"], p
        ka, kb = "%.3f" % a["selected_alpha"], "%.3f" % b["selected_alpha"]
        rows.append({
            "split": p.parent.name,
            "aware_alpha": a["selected_alpha"],
            "frozen_alpha": b["selected_alpha"],
            "denoised_hash_equal": ta["generic_denoised_sha256"] == tb["generic_denoised_sha256"],
            "aware_clean": ta["clean"]["macro_f1"],
            "aware_noisy": ta["noisy"]["macro_f1"],
            "aware_residual": ta["alphas"][ka]["metrics"]["macro_f1"],
            "aware_full": ta["alphas"]["1.000"]["metrics"]["macro_f1"],
            "frozen_clean": tb["clean"]["macro_f1"],
            "frozen_noisy": tb["noisy"]["macro_f1"],
            "frozen_residual": tb["alphas"][kb]["metrics"]["macro_f1"],
            "aware_n3_noisy": ta["noisy"]["f1_class_3"],
            "aware_n3_residual": ta["alphas"][ka]["metrics"]["f1_class_3"],
        })
    assert len(rows) == expected, (dataset, len(rows), expected)
    fields = ["aware_clean", "aware_noisy", "aware_residual", "aware_full", "frozen_clean", "frozen_noisy", "frozen_residual", "aware_n3_noisy", "aware_n3_residual"]
    out = {k: float(np.mean([r[k] for r in rows])) for k in fields}
    out["n"] = len(rows)
    out["denoised_hash_exact_count"] = sum(r["denoised_hash_equal"] for r in rows)
    out["aware_alpha_histogram"] = dict(Counter(str(r["aware_alpha"]) for r in rows))
    comparisons = {
        "aware_gain": [r["aware_residual"] - r["aware_noisy"] for r in rows],
        "frozen_gain": [r["frozen_residual"] - r["frozen_noisy"] for r in rows],
        "gain_difference_aware_minus_frozen": [(r["aware_residual"] - r["aware_noisy"]) - (r["frozen_residual"] - r["frozen_noisy"]) for r in rows],
        "absolute_residual_aware_minus_frozen": [r["aware_residual"] - r["frozen_residual"] for r in rows],
        "clean_aware_minus_frozen": [r["aware_clean"] - r["frozen_clean"] for r in rows],
    }
    for k, v in comparisons.items():
        out[k] = {"mean": float(np.mean(v)), "ci95": ci(v), "positive": sum(x > 0 for x in v)}
    return {"summary": out, "rows": rows}


if __name__ == "__main__":
    result = {
        "mass_ss3_subject_wise": summarize("mass_ss3", 31),
        "sleepedf78_subject_wise": summarize("sleepedf78", 10),
        "confidence_interval": "20,000 seeded bootstrap replicates resampling subject-wise folds",
    }
    path = HERE / "analysis_aware_summary.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    for name, value in result.items():
        if isinstance(value, dict) and "summary" in value:
            print(name, json.dumps(value["summary"], sort_keys=True))
    print("wrote", path)
