#!/usr/bin/env python3
"""Summarize paired DeepSleepNet/AttnSleep EOG 0 dB experiments."""
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ATTN = ROOT / "results_sleep_attnsleep_residual_v2"
SEED = 20260923


def read(path):
    return json.loads(path.read_text())


def interval(x, groups=None):
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(SEED)
    if groups is None:
        means = x[rng.integers(0, len(x), (20000, len(x)))].mean(axis=1)
    else:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        vals = [x[groups == g] for g in unique]
        indices = rng.integers(0, len(vals), (20000, len(vals)))
        means = np.array([np.concatenate([vals[i] for i in row]).mean() for row in indices])
    return [float(v) for v in np.quantile(means, [.025, .975])]


def aggregate(rows, clustered=False):
    groups = [r["person"] for r in rows] if clustered else None
    fields = ["dsn_clean", "dsn_noisy", "dsn_residual", "dsn_full", "attn_clean", "attn_noisy", "attn_residual", "dsn_accuracy_noisy", "dsn_accuracy_residual", "attn_accuracy_noisy", "attn_accuracy_residual", "dsn_n3_noisy", "dsn_n3_residual", "dsn_n3_full"]
    out = {k: float(np.mean([r[k] for r in rows if r[k] is not None])) for k in fields}
    out["n3_available"] = sum(r["dsn_n3_noisy"] is not None for r in rows)
    out["n"] = len(rows)
    out["n_persons"] = len(set(r["person"] for r in rows))
    for name, values in {
        "dsn_gain": [r["dsn_residual"] - r["dsn_noisy"] for r in rows],
        "attn_gain": [r["attn_residual"] - r["attn_noisy"] for r in rows],
        "paired_gain_difference": [(r["dsn_residual"] - r["dsn_noisy"]) - (r["attn_residual"] - r["attn_noisy"]) for r in rows],
        "dsn_accuracy_gain": [r["dsn_accuracy_residual"] - r["dsn_accuracy_noisy"] for r in rows],
        "attn_accuracy_gain": [r["attn_accuracy_residual"] - r["attn_accuracy_noisy"] for r in rows],
    }.items():
        out[name] = {"mean": float(np.mean(values)), "ci95": interval(values, groups), "positive": int(sum(v > 0 for v in values))}
    out["median_restoration_fraction"] = float(np.median([(r["dsn_residual"] - r["dsn_noisy"]) / (r["dsn_clean"] - r["dsn_noisy"]) for r in rows if r["dsn_clean"] > r["dsn_noisy"]]))
    return out


def subjectwise(dataset, expected):
    rows = []
    alphas = Counter()
    for p in sorted((HERE / "generic_outputs" / dataset).glob("fold_*/summary.json")):
        a = read(p)
        split = p.parent.name
        b = read(ATTN / dataset / "subject_wise" / split / "manifest.json")
        t = a["test"]
        c = b["conditions"]["EOG_0.0dB"]
        d = c["denoisers"]["EEGDnet"]
        assert a["status"] == "complete"
        assert t["noisy_sha256"] == c["current_noisy_sha256"], split
        assert t["generic_denoised_sha256"] == d["current_denoised_sha256"], split
        key = "%.3f" % a["selected_alpha"]
        alphas[str(a["selected_alpha"])] += 1
        rows.append({
            "split": split, "person": split,
            "dsn_clean": t["clean"]["macro_f1"],
            "dsn_noisy": t["noisy"]["macro_f1"],
            "dsn_residual": t["alphas"][key]["metrics"]["macro_f1"],
            "dsn_full": t["alphas"]["1.000"]["metrics"]["macro_f1"],
            "attn_clean": b["clean_current"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "attn_noisy": c["noisy"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "attn_residual": d["residual"]["classifiers"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "dsn_accuracy_noisy": t["noisy"]["accuracy"],
            "dsn_accuracy_residual": t["alphas"][key]["metrics"]["accuracy"],
            "attn_accuracy_noisy": c["noisy"]["AttnSleep"]["frozen_clean"]["accuracy"],
            "attn_accuracy_residual": d["residual"]["classifiers"]["AttnSleep"]["frozen_clean"]["accuracy"],
            "dsn_n3_noisy": t["noisy"]["f1_class_3"],
            "dsn_n3_residual": t["alphas"][key]["metrics"]["f1_class_3"],
            "dsn_n3_full": t["alphas"]["1.000"]["metrics"]["f1_class_3"],
        })
    assert len(rows) == expected, (dataset, len(rows), expected)
    return {"summary": aggregate(rows), "alphas": dict(alphas), "rows": rows}


def crossnight(expected):
    rows = []
    base = HERE / "crossnight_outputs/sleepedf78/cross_night"
    for p in sorted(base.glob("*/manifest.json")):
        a = read(p)
        if a["status"] != "complete":
            continue
        split = p.parent.name
        b = read(ATTN / "sleepedf78/cross_night" / split / "manifest.json")
        c = a["conditions"]["EOG_0.0dB"]
        d = c["denoisers"]["EEGDnet"]
        ac = b["conditions"]["EOG_0.0dB"]
        ad = ac["denoisers"]["EEGDnet"]
        assert c["current_noisy_sha256"] == ac["current_noisy_sha256"], split
        exact_denoised_hash = d["current_denoised_sha256"] == ad["current_denoised_sha256"]
        if not exact_denoised_hash:
            # Four splits differ only at floating precision; require numerical agreement.
            metrics_a = d["generic"]["signal_metrics"]
            metrics_b = ad["generic"]["signal_metrics"]
            assert max(abs(metrics_a[k] - metrics_b[k]) for k in metrics_a) < 1e-6, split
        rows.append({
            "waveform_hash_exact": exact_denoised_hash,
            "all_five_classes": all("f1_class_%d" % j in c["noisy"]["DeepSleepNet"]["frozen_clean"] for j in range(5)),
            "split": split, "person": split.split("_")[0],
            "dsn_clean": a["clean_current"]["DeepSleepNet"]["frozen_clean"]["macro_f1"],
            "dsn_noisy": c["noisy"]["DeepSleepNet"]["frozen_clean"]["macro_f1"],
            "dsn_residual": d["residual"]["classifiers"]["DeepSleepNet"]["frozen_clean"]["macro_f1"],
            "dsn_full": d["generic"]["classifiers"]["DeepSleepNet"]["frozen_clean"]["macro_f1"],
            "attn_clean": b["clean_current"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "attn_noisy": ac["noisy"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "attn_residual": ad["residual"]["classifiers"]["AttnSleep"]["frozen_clean"]["macro_f1"],
            "dsn_accuracy_noisy": c["noisy"]["DeepSleepNet"]["frozen_clean"]["accuracy"],
            "dsn_accuracy_residual": d["residual"]["classifiers"]["DeepSleepNet"]["frozen_clean"]["accuracy"],
            "attn_accuracy_noisy": ac["noisy"]["AttnSleep"]["frozen_clean"]["accuracy"],
            "attn_accuracy_residual": ad["residual"]["classifiers"]["AttnSleep"]["frozen_clean"]["accuracy"],
            "dsn_n3_noisy": c["noisy"]["DeepSleepNet"]["frozen_clean"].get("f1_class_3"),
            "dsn_n3_residual": d["residual"]["classifiers"]["DeepSleepNet"]["frozen_clean"].get("f1_class_3"),
            "dsn_n3_full": d["generic"]["classifiers"]["DeepSleepNet"]["frozen_clean"].get("f1_class_3"),
        })
    assert len(rows) == expected, (len(rows), expected)
    exact = [r for r in rows if r["waveform_hash_exact"]]
    complete5 = [r for r in rows if r["all_five_classes"]]
    exact5 = [r for r in complete5 if r["waveform_hash_exact"]]
    return {"summary": aggregate(complete5, clustered=True),
            "exact_five_class_summary": aggregate(exact5, clustered=True),
            "all_nights_descriptive": aggregate(rows, clustered=True),
            "n_total_nights": len(rows),
            "n_five_class_nights": len(complete5),
            "exact_denoised_hash_count": len(exact),
            "near_hash_mismatch_splits": [r["split"] for r in rows if not r["waveform_hash_exact"]],
            "rows": rows}


def crossnight_protocols():
    """Compare the three DeepSleepNet classifier protocols on five-class nights."""
    records = {p: [] for p in ("frozen_clean", "noise_augmented", "denoiser_aware")}
    base = HERE / "crossnight_outputs/sleepedf78/cross_night"
    for path in sorted(base.glob("*/manifest.json")):
        result = read(path)
        condition = result["conditions"]["EOG_0.0dB"]
        cell = condition["denoisers"]["EEGDnet"]
        if not all("f1_class_%d" % j in condition["noisy"]["DeepSleepNet"]["frozen_clean"] for j in range(5)):
            continue
        person = path.parent.name.split("_")[0]
        for protocol in records:
            clean = (result["clean_current"]["DeepSleepNet"][protocol]["EEGDnet"]
                     if protocol == "denoiser_aware" else result["clean_current"]["DeepSleepNet"][protocol])
            noisy = (cell["noisy_denoiser_aware"] if protocol == "denoiser_aware"
                     else condition["noisy"]["DeepSleepNet"][protocol])
            residual = cell["residual"]["classifiers"]["DeepSleepNet"][protocol]
            full = cell["generic"]["classifiers"]["DeepSleepNet"][protocol]
            records[protocol].append((person, clean["macro_f1"], noisy["macro_f1"],
                                      residual["macro_f1"], full["macro_f1"]))
    out = {}
    for protocol, values in records.items():
        groups = [v[0] for v in values]
        metrics = np.asarray([v[1:] for v in values])
        gain = metrics[:, 2] - metrics[:, 1]
        out[protocol] = {
            "n": len(values), "n_persons": len(set(groups)),
            "clean": float(metrics[:, 0].mean()),
            "noisy": float(metrics[:, 1].mean()),
            "residual": float(metrics[:, 2].mean()),
            "full": float(metrics[:, 3].mean()),
            "gain": {"mean": float(gain.mean()), "ci95": interval(gain, groups),
                     "positive": int((gain > 0).sum())},
        }
    return out


if __name__ == "__main__":
    result = {
        "mass_ss3_subject_wise": subjectwise("mass_ss3", 31),
        "sleepedf78_subject_wise": subjectwise("sleepedf78", 10),
        "sleepedf78_cross_night": crossnight(150),
        "sleepedf78_cross_night_protocols": crossnight_protocols(),
        "confidence_interval": "20,000 seeded bootstrap replicates; split units for subject-wise and clustered by participant for cross-night",
    }
    p = HERE / "analysis_summary.json"
    p.write_text(json.dumps(result, indent=2) + "\n")
    for name, obj in result.items():
        if isinstance(obj, dict) and "summary" in obj:
            print(name, json.dumps(obj["summary"], sort_keys=True))
    print("wrote", p)
