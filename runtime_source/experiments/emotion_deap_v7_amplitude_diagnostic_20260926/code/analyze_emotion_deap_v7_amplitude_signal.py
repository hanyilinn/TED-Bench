#!/usr/bin/env python3
"""Development-only trial-RMS diagnostic for DEAP V/A."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.stats import pointbiserialr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


SUBJECTS = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)
MASTER_SEED = 20260926


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    spec.loader.exec_module(module)
    return module


def probe(labels: np.ndarray, feature: np.ndarray, subject: int):
    if labels.shape != (40,) or feature.shape != (40,):
        raise RuntimeError("unexpected trial shape")
    r = float(pointbiserialr(labels, feature).statistic)
    skf = StratifiedKFold(n_splits=5, shuffle=True,
                          random_state=MASTER_SEED + subject)
    predictions = np.full(40, -1, dtype=np.int64)
    for train_idx, test_idx in skf.split(np.zeros(40), labels):
        scaler = StandardScaler().fit(feature[train_idx, None])
        x_train = scaler.transform(feature[train_idx, None])
        x_test = scaler.transform(feature[test_idx, None])
        model = LogisticRegression(C=1.0, class_weight="balanced",
                                   random_state=MASTER_SEED, max_iter=1000)
        model.fit(x_train, labels[train_idx])
        predictions[test_idx] = model.predict(x_test)
    if np.any(predictions < 0):
        raise RuntimeError("incomplete outer predictions")
    return {"pointbiserial_r": r, "abs_pointbiserial_r": abs(r),
            "one_feature_cv_macro_f1": float(f1_score(
                labels, predictions, average="macro", zero_division=0)),
            "n_positive_trials": int(labels.sum()),
            "n_negative_trials": int((labels == 0).sum()),
            "label_group_mean_log_rms": {
                "0": float(feature[labels == 0].mean()),
                "1": float(feature[labels == 1].mean())}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    base = load_module("deap_v1_base", args.base_code)
    rows = {}
    for subject in SUBJECTS:
        raw_v, v_labels = base.load_subject(args.source_root, "V", subject)
        _, a_labels = base.load_subject(args.source_root, "A", subject)
        clean = base.clean_filter(raw_v)
        centered = clean - clean.mean(axis=-1, keepdims=True)
        segment_rms = np.sqrt(np.mean(centered.astype(np.float64) ** 2,
                                      axis=(-2, -1)))
        trial_log_rms = np.log(np.maximum(segment_rms, 1e-12)).mean(axis=1)
        if not np.isfinite(trial_log_rms).all():
            raise RuntimeError(f"nonfinite RMS: sub{subject}")
        rows[str(subject)] = {
            "A": probe(a_labels, trial_log_rms, subject),
            "V": probe(v_labels, trial_log_rms, subject)}
        print(f"sub{subject:02d} A r={rows[str(subject)]['A']['pointbiserial_r']:+.3f} "
              f"CV-F1={rows[str(subject)]['A']['one_feature_cv_macro_f1']:.3f} "
              f"V r={rows[str(subject)]['V']['pointbiserial_r']:+.3f}", flush=True)
    abs_a = np.array([row["A"]["abs_pointbiserial_r"] for row in rows.values()])
    abs_v = np.array([row["V"]["abs_pointbiserial_r"] for row in rows.values()])
    f1_a = np.array([row["A"]["one_feature_cv_macro_f1"] for row in rows.values()])
    f1_v = np.array([row["V"]["one_feature_cv_macro_f1"] for row in rows.values()])
    gain = float((abs_a - abs_v).mean())
    count = int((abs_a > abs_v).sum())
    f1_mean = float(f1_a.mean())
    advance = bool(gain >= 0.05 and count >= 8 and f1_mean >= 0.52)
    result = {
        "diagnostic_id": "emotion_deap_v7_amplitude_signal_dev_20260926",
        "development_only": True, "independent_unit": "subject",
        "subjects": list(SUBJECTS), "subject_rows": rows,
        "mean_abs_r_A": float(abs_a.mean()),
        "mean_abs_r_V": float(abs_v.mean()),
        "mean_A_minus_V_abs_r": gain,
        "subjects_A_abs_r_greater_than_V": count,
        "mean_one_feature_cv_macro_f1_A": f1_mean,
        "mean_one_feature_cv_macro_f1_V": float(f1_v.mean()),
        "advance_to_normalizer_experiment": advance,
        "interpretation": "exploratory feature diagnostic, not causal or confirmatory"
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# DEAP v7 amplitude-signal diagnostic", "",
             "Development subjects only; independent unit: subject.", "",
             f"Mean |r| A: {abs_a.mean():.3f}; V: {abs_v.mean():.3f}; "
             f"paired A−V: {gain:+.3f}.",
             f"A stronger than V in {count}/12 subjects.",
             f"One-feature held-out macro-F1 A: {f1_mean:.3f}; V: {f1_v.mean():.3f}.",
             f"Predeclared normalizer-experiment heuristic: {'PASS' if advance else 'FAIL'}.",
             "", "This is exploratory mechanism evidence, not a denoising result."]
    (args.output_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
