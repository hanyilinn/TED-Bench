#!/usr/bin/env python3
"""Audit and summarize the fixed FACED corrected-cache 2x2 clean factorial."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


AMENDMENT = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
CONFIGS = ("z_segment", "z_trial", "rms_segment", "rms_trial")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def descriptives(values: np.ndarray, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(20000, len(values)))
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "ci95_subject_bootstrap_descriptive": np.quantile(
                values[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--corrected-screen", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected frozen development allocation")
    corrected = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if corrected.get("confirmation_access") is not False or set(corrected["subjects"]) != set(subjects):
        raise RuntimeError("corrected clean screen/allocation mismatch")
    families = {}
    for family in FAMILIES:
        control = corrected["families"][family]
        eligible = {row["subject"]: row for row in control["completed_subjects"]}
        excluded = {row["subject"]: row for row in control["ineligible_subjects"]}
        if set(eligible) | set(excluded) != set(subjects) or set(eligible) & set(excluded):
            raise RuntimeError(f"control eligibility mismatch: {family}")
        by_config = {}
        reference_labels = {}
        reference_cache_sha = {}
        for config in CONFIGS:
            rows = {}
            seen_excluded = {}
            for sid in subjects:
                path = args.model_root / config / family / sid / "summary.json"
                row = json.loads(path.read_text(encoding="utf-8"))
                if (row.get("amendment_id") != AMENDMENT or row.get("config") != config
                        or row.get("family") != family or row.get("subject") != sid):
                    raise RuntimeError(f"factorial identity mismatch: {path}")
                if row["status"] == "ineligible":
                    if sid not in excluded or row["class_counts"] != excluded[sid]["class_counts"]:
                        raise RuntimeError(f"factorial ineligibility mismatch: {path}")
                    seen_excluded[sid] = row["class_counts"]
                    continue
                if row["status"] != "complete" or sid not in eligible:
                    raise RuntimeError(f"factorial incomplete/eligibility mismatch: {path}")
                if row["class_counts"] != eligible[sid]["class_counts"]:
                    raise RuntimeError(f"factorial class-count mismatch: {path}")
                labels = np.asarray(row["labels"], dtype=np.int64)
                predictions = np.asarray(row["predictions"], dtype=np.int64)
                if sid in reference_labels and row["labels"] != reference_labels[sid]:
                    raise RuntimeError(f"factorial cross-cell label mismatch: {path}")
                if sid in reference_cache_sha and row["cache_sha256"] != reference_cache_sha[sid]:
                    raise RuntimeError(f"factorial cross-cell corrected-cache mismatch: {path}")
                reference_labels[sid] = row["labels"]
                reference_cache_sha[sid] = row["cache_sha256"]
                if (labels.shape != (28,) or predictions.shape != (28,)
                        or set(np.unique(labels)) != {0, 1}
                        or not set(np.unique(predictions)) <= {0, 1}
                        or len(row["folds"]) != 4):
                    raise RuntimeError(f"factorial label/prediction geometry mismatch: {path}")
                if (not np.isclose(row["macro_f1"], f1_score(labels, predictions, average="macro", zero_division=0))
                        or not np.isclose(row["accuracy"], accuracy_score(labels, predictions))):
                    raise RuntimeError(f"factorial metric recomputation failed: {path}")
                expected = StratifiedKFold(n_splits=4, shuffle=True,
                                           random_state=20260926 + int(sid.split("-")[1]))
                coverage = np.zeros(28, dtype=np.int64)
                for fold, ((train_idx, test_idx), saved) in enumerate(zip(
                        expected.split(np.zeros(28), labels), row["folds"])):
                    if (saved["fold"] != fold or saved["train_idx"] != train_idx.tolist()
                            or saved["test_idx"] != test_idx.tolist()
                            or saved["test_predictions"] != predictions[test_idx].tolist()):
                        raise RuntimeError(f"factorial fold/leakage audit failed: {path}")
                    coverage[test_idx] += 1
                if not np.all(coverage == 1):
                    raise RuntimeError(f"factorial test coverage failed: {path}")
                rows[sid] = {"macro_f1": row["macro_f1"], "accuracy": row["accuracy"],
                             "class_counts": row["class_counts"],
                             "cache_sha256": row["cache_sha256"]}
            if set(rows) != set(eligible) or set(seen_excluded) != set(excluded):
                raise RuntimeError(f"factorial eligibility-set mismatch: {config}/{family}")
            scores = np.asarray([rows[s]["macro_f1"] for s in sorted(rows)], dtype=float)
            by_config[config] = {"n_eligible": len(rows), "n_ineligible": len(seen_excluded),
                                 "scores": rows, "ineligible": seen_excluded,
                                 "macro_f1": descriptives(scores, 20260927 + len(family) + CONFIGS.index(config))}
        order = sorted(eligible)
        cell = {config: np.asarray([by_config[config]["scores"][s]["macro_f1"]
                                    for s in order], dtype=float) for config in CONFIGS}
        contrasts = {
            "normalizer_rms_minus_z": ((cell["rms_segment"] + cell["rms_trial"])
                                       - (cell["z_segment"] + cell["z_trial"])) / 2,
            "supervision_trial_minus_segment": ((cell["z_trial"] + cell["rms_trial"])
                                                - (cell["z_segment"] + cell["rms_segment"])) / 2,
            "interaction": (cell["rms_trial"] - cell["rms_segment"])
                           - (cell["z_trial"] - cell["z_segment"]),
        }
        families[family] = {
            "eligible_subjects": order,
            "ineligible_subjects": sorted(excluded),
            "cells": by_config,
            "paired_factor_contrasts": {
                key: {**descriptives(value, 20261001 + len(family) + i),
                      "positive_subjects": int((value > 0).sum())}
                for i, (key, value) in enumerate(contrasts.items())},
        }
    configs = {}
    for config in CONFIGS:
        means = {family: families[family]["cells"][config]["macro_f1"]["mean"]
                 for family in FAMILIES}
        passing = [family for family in FAMILIES if means[family] >= 0.55]
        configs[config] = {"family_means": means, "passing_families": passing,
                           "n_passing_families": len(passing),
                           "unweighted_mean_of_family_means": float(np.mean(list(means.values())))}
    selected = max(CONFIGS, key=lambda c: (configs[c]["n_passing_families"],
                                           configs[c]["unweighted_mean_of_family_means"],
                                           -CONFIGS.index(c)))
    advance = configs[selected]["n_passing_families"] >= 3
    payload = {"amendment_id": AMENDMENT,
               "stage": "FACED corrected-cache full-development clean 2x2 factorial",
               "subjects": subjects, "families": families, "configs": configs,
               "selected_config": selected, "selected_config_advance": advance,
               "confirmation_access": False,
               "note": "Exploratory development selection only; no denoising or external validation has been performed."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED corrected-cache 2×2 clean-waveform development factorial", "",
             "All cells use the same 20 allocated development participants, video-disjoint folds, model seeds and four-trial batches. Subject is the independent unit. This is exploratory selection, not confirmation.", "",
             "| Configuration | V_TS (n=18) | A_TS (n=16) | V_DC (n=18) | A_DC (n=16) | ≥0.55 families |",
             "|---|---:|---:|---:|---:|---:|"]
    for config in CONFIGS:
        m = configs[config]["family_means"]
        lines.append(f"| {config} | {m['V_TS']:.4f} | {m['A_TS']:.4f} | "
                     f"{m['V_DC']:.4f} | {m['A_DC']:.4f} | "
                     f"{configs[config]['n_passing_families']}/4 |")
    lines.extend(["", f"Prelocked selected cell: **{selected}**; clean prerequisite "
                  f"{configs[selected]['n_passing_families']}/4; "
                  f"advance to separately frozen development denoising grid: "
                  f"**{'YES' if advance else 'NO'}**.",
                  "The FACED confirmation and reserve participants remained unopened.", "",
                  "The subject-level means, bootstrap descriptives, and paired factor contrasts are in `summary.json`; no unadjusted significance claim is made from selected cells.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
