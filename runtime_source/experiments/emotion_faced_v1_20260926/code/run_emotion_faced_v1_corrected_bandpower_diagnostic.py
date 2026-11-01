#!/usr/bin/env python3
"""Run the frozen FACED bandpower readout on the corrected development cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from run_emotion_faced_v1_bandpower_diagnostic import features


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--corrected-screen", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected development allocation")
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if screen.get("n_passing_families") != 0 or screen.get("confirmation_access") is not False:
        raise RuntimeError("unexpected corrected-screen provenance")

    results = {}
    for endpoint in ("V", "A"):
        baseline = {
            row["subject"]: row["corrected_macro_f1"]
            for row in screen["families"][f"{endpoint}_TS"]["completed_subjects"]
        }
        excluded = {}
        rows = {}
        names = None
        for sid in subjects:
            with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as cache:
                clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
                labels = np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
                channels = tuple(str(c) for c in cache["channels"])
            counts = np.bincount(labels, minlength=2)
            if counts.min() < 4:
                excluded[sid] = counts.tolist()
                continue
            matrix, names = features(clean, channels)
            splitter = StratifiedKFold(
                n_splits=4, shuffle=True, random_state=20260926 + int(sid.split("-")[1])
            )
            prediction = np.full(28, -1, dtype=np.int64)
            folds = []
            for fold, (train_idx, test_idx) in enumerate(splitter.split(matrix, labels)):
                model = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=1.0, class_weight="balanced", solver="liblinear", max_iter=1000
                    ),
                )
                model.fit(matrix[train_idx], labels[train_idx])
                prediction[test_idx] = model.predict(matrix[test_idx])
                folds.append(
                    {"fold": fold, "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist()}
                )
            if np.any(prediction < 0):
                raise RuntimeError(f"incomplete held-out coverage for {sid} {endpoint}")
            rows[sid] = {
                "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
                "accuracy": float(accuracy_score(labels, prediction)),
                "class_counts": counts.tolist(),
                "labels": labels.tolist(),
                "predictions": prediction.tolist(),
                "folds": folds,
            }
        if set(rows) != set(baseline):
            raise RuntimeError(f"eligibility mismatch for {endpoint}")
        scores = np.array([rows[sid]["macro_f1"] for sid in rows], dtype=float)
        ts_scores = np.array([baseline[sid] for sid in rows], dtype=float)
        results[endpoint] = {
            "n_eligible_subjects": len(rows),
            "excluded": excluded,
            "mean_bandpower_macro_f1": float(scores.mean()),
            "mean_matched_corrected_TSception_macro_f1": float(ts_scores.mean()),
            "mean_paired_difference": float((scores - ts_scores).mean()),
            "feature_names": names,
            "subject_rows": rows,
        }

    payload = {
        "amendment_id": "emotion_faced_v1_corrected_bandpower_diagnostic_20260926",
        "stage": "FACED corrected development diagnosis only",
        "subjects": subjects,
        "confirmation_access": False,
        "endpoints": results,
        "note": "Bandpower is not a substitute for the required waveform decoder families.",
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# FACED corrected-cache bandpower development diagnosis",
        "",
        "Fixed 20-feature bandpower logistic readout; subject-level video-trial-disjoint fourfold scoring. This cannot satisfy the waveform-model clean gate.",
        "",
        "| Endpoint | Eligible | Bandpower macro-F1 | Corrected TSception | Paired difference |",
        "|---|---:|---:|---:|---:|",
    ]
    for endpoint, row in results.items():
        lines.append(
            f"| {endpoint} | {row['n_eligible_subjects']}/20 | "
            f"{row['mean_bandpower_macro_f1']:.4f} | "
            f"{row['mean_matched_corrected_TSception_macro_f1']:.4f} | "
            f"{row['mean_paired_difference']:+.4f} |"
        )
    lines.append("")
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
