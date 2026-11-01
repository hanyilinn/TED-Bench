#!/usr/bin/env python3
"""Paired SleepEDF-78 EOG -5 dB stress-test summary."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ATTN = ROOT / "results_sleep_attnsleep_residual_v2/sleepedf78/subject_wise"


def read(path):
    return json.loads(path.read_text())


def ci(values):
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(20260923)
    ix = rng.integers(0, len(a), (20000, len(a)))
    return np.quantile(a[ix].mean(axis=1), [.025, .975]).tolist()


rows = []
for p in sorted((HERE / "snr_m5_outputs/sleepedf78").glob("fold_*/summary.json")):
    a = read(p)
    b = read(ATTN / p.parent.name / "manifest.json")
    t = a["test"]
    c = b["conditions"]["EOG_-5.0dB"]
    d = c["denoisers"]["EEGDnet"]
    assert a["status"] == "complete"
    assert t["noisy_sha256"] == c["current_noisy_sha256"], p
    k = "%.3f" % a["selected_alpha"]
    rows.append({
        "split": p.parent.name,
        "alpha": a["selected_alpha"],
        "denoised_hash_exact": t["generic_denoised_sha256"] == d["current_denoised_sha256"],
        "dsn_clean": t["clean"]["macro_f1"],
        "dsn_noisy": t["noisy"]["macro_f1"],
        "dsn_residual": t["alphas"][k]["metrics"]["macro_f1"],
        "dsn_full": t["alphas"]["1.000"]["metrics"]["macro_f1"],
        "attn_clean": b["clean_current"]["AttnSleep"]["frozen_clean"]["macro_f1"],
        "attn_noisy": c["noisy"]["AttnSleep"]["frozen_clean"]["macro_f1"],
        "attn_residual": d["residual"]["classifiers"]["AttnSleep"]["frozen_clean"]["macro_f1"],
        "dsn_n3_noisy": t["noisy"]["f1_class_3"],
        "dsn_n3_residual": t["alphas"][k]["metrics"]["f1_class_3"],
        "dsn_n3_full": t["alphas"]["1.000"]["metrics"]["f1_class_3"],
    })
assert len(rows) == 10, len(rows)
fields = ["dsn_clean", "dsn_noisy", "dsn_residual", "dsn_full", "attn_clean", "attn_noisy", "attn_residual", "dsn_n3_noisy", "dsn_n3_residual", "dsn_n3_full"]
summary = {k: float(np.mean([r[k] for r in rows])) for k in fields}
summary["n"] = len(rows)
summary["denoised_hash_exact_count"] = sum(r["denoised_hash_exact"] for r in rows)
summary["alphas"] = dict(Counter(str(r["alpha"]) for r in rows))
for name, values in {
    "dsn_gain": [r["dsn_residual"] - r["dsn_noisy"] for r in rows],
    "attn_gain": [r["attn_residual"] - r["attn_noisy"] for r in rows],
    "paired_gain_difference": [(r["dsn_residual"] - r["dsn_noisy"]) - (r["attn_residual"] - r["attn_noisy"]) for r in rows],
}.items():
    summary[name] = {"mean": float(np.mean(values)), "ci95": ci(values), "positive": sum(v > 0 for v in values)}
summary["dsn_restoration_fraction_of_mean_gap"] = (summary["dsn_residual"] - summary["dsn_noisy"]) / (summary["dsn_clean"] - summary["dsn_noisy"])
summary["attn_restoration_fraction_of_mean_gap"] = (summary["attn_residual"] - summary["attn_noisy"]) / (summary["attn_clean"] - summary["attn_noisy"])
result = {"summary": summary, "rows": rows}
path = HERE / "analysis_snr_m5_summary.json"
path.write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(summary, sort_keys=True))
print("wrote", path)
