#!/usr/bin/env python3
"""FACED development-only low-capacity spectral decoder diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


EXPECTED_CHANNELS = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2",
)
REGIONS = {
    "frontal": ("Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5", "FC6"),
    "central_temporal": ("Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6"),
    "parietal": ("Pz", "P3", "P4", "P7", "P8", "PO3", "PO4"),
    "occipital": ("Oz", "O1", "O2"),
}
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}


def features(clean: np.ndarray, channels: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    if clean.shape != (28, 8, 30, 512) or channels != EXPECTED_CHANNELS:
        raise RuntimeError("unexpected canonical FACED clean geometry or channel order")
    freqs, power = welch(clean.astype(np.float64), fs=128, nperseg=512, axis=-1)
    columns, names = [], []
    for region, names_in_region in REGIONS.items():
        idx = [channels.index(name) for name in names_in_region]
        for band, (low, high) in BANDS.items():
            select = (freqs >= low) & (freqs < high)
            value = np.log10(np.maximum(power[:, :, idx, :][:, :, :, select].mean(axis=-1), 1e-12))
            columns.append(value.mean(axis=(1, 2)))
            names.append(f"{region}_{band}")
    matrix = np.stack(columns, axis=-1)
    if matrix.shape != (28, 20) or not np.isfinite(matrix).all():
        raise RuntimeError("invalid bandpower feature matrix")
    return matrix, names


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--fixed-summary", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected FACED development allocation")
    fixed = json.loads(args.fixed_summary.read_text(encoding="utf-8"))
    results = {}
    for endpoint in ("V", "A"):
        rows, excluded = {}, {}
        for sid in subjects:
            with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as cache:
                clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
                labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
                channels = tuple(str(c) for c in cache["channels"])
            counts = np.bincount(labels, minlength=2)
            if counts.min() < 4:
                excluded[sid] = counts.tolist()
                continue
            x, names = features(clean, channels)
            splits = StratifiedKFold(n_splits=4, shuffle=True,
                                     random_state=20260926 + int(sid.split("-")[1]))
            prediction = np.full(28, -1, dtype=np.int64)
            folds = []
            for fold, (train_idx, test_idx) in enumerate(splits.split(x, labels)):
                model = make_pipeline(StandardScaler(), LogisticRegression(
                    C=1.0, class_weight="balanced", solver="liblinear", max_iter=1000))
                model.fit(x[train_idx], labels[train_idx])
                prediction[test_idx] = model.predict(x[test_idx])
                folds.append({"fold": fold, "train_idx": train_idx.tolist(),
                              "test_idx": test_idx.tolist()})
            if np.any(prediction < 0):
                raise RuntimeError("outer-test coverage incomplete")
            rows[sid] = {
                "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(labels, prediction)),
                "class_counts": counts.tolist(), "labels": labels.tolist(),
                "predictions": prediction.tolist(), "folds": folds,
            }
        baseline_rows = fixed["arms"]["clean"]["families"][f"{endpoint}_TS"]["subject_rows"]
        if set(rows) != set(baseline_rows):
            raise RuntimeError("bandpower/TSception eligible subject mismatch")
        scores = [row["macro_f1"] for row in rows.values()]
        baseline = [baseline_rows[sid]["macro_f1"] for sid in rows]
        results[endpoint] = {
            "n_eligible_subjects": len(rows), "excluded": excluded,
            "mean_bandpower_macro_f1": float(np.mean(scores)),
            "mean_matched_clean_TSception_macro_f1": float(np.mean(baseline)),
            "mean_bandpower_minus_TSception": float(np.mean(np.asarray(scores) - baseline)),
            "feature_names": names, "subject_rows": rows,
        }
    payload = {
        "amendment_id": "emotion_faced_v1_bandpower_diagnostic_20260926",
        "stage": "FACED development diagnostic only", "confirmation_access": False,
        "endpoints": results,
        "note": "This diagnostic cannot satisfy the TSception/DeepConvNet benchmark gate.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED bandpower diagnostic on 20 development subjects", "",
             "Five fixed frequency bands × four fixed scalp regions; one low-capacity logistic readout. "
             "Trial-disjoint fourfold scoring; not an independent confirmation or a substitute for the waveform families.", "",
             "| Endpoint | Eligible | Bandpower macro-F1 | Matched clean TSception | Paired mean difference |",
             "|---|---:|---:|---:|---:|"]
    for endpoint, row in results.items():
        lines.append(f"| {endpoint} | {row['n_eligible_subjects']}/20 | "
                     f"{row['mean_bandpower_macro_f1']:.4f} | "
                     f"{row['mean_matched_clean_TSception_macro_f1']:.4f} | "
                     f"{row['mean_bandpower_minus_TSception']:+.4f} |")
    lines.append("")
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
