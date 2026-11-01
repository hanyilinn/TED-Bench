#!/usr/bin/env python3
"""Audit every FACED 2-s development output against matched 4-s z_segment."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


AMENDMENT = "emotion_faced_v1_corrected_2s_segment_dev_20260927"
CONTROL = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def describe(values: np.ndarray, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(20000, len(values)))
    return {"mean": float(values.mean()), "median": float(np.median(values)),
            "ci95_subject_bootstrap_descriptive": np.quantile(
                values[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def audit_complete(row: dict, sid: str, family: str, cache_sha: str) -> None:
    if (row.get("amendment_id") != AMENDMENT or row.get("status") != "complete"
            or row.get("subject") != sid or row.get("family") != family
            or row.get("cache_sha256") != cache_sha or row.get("seconds") != 2
            or row.get("n_views") != 16 or row.get("n_time") != 256
            or row.get("confirmation_access") is not False):
        raise RuntimeError(f"2-s identity/provenance mismatch: {family}/{sid}")
    labels = np.asarray(row["labels"], dtype=np.int64)
    pred = np.asarray(row["predictions"], dtype=np.int64)
    if (labels.shape != (28,) or pred.shape != (28,)
            or set(np.unique(labels)) != {0, 1}
            or not set(np.unique(pred)) <= {0, 1}
            or len(row.get("folds", [])) != 4
            or np.bincount(labels, minlength=2).tolist() != row["class_counts"]):
        raise RuntimeError(f"2-s label/prediction shape mismatch: {family}/{sid}")
    if (not np.isclose(row["macro_f1"], f1_score(labels, pred, average="macro", zero_division=0))
            or not np.isclose(row["accuracy"], accuracy_score(labels, pred))):
        raise RuntimeError(f"2-s metric recomputation failed: {family}/{sid}")
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=20260926 + int(sid.split("-")[1]))
    coverage = np.zeros(28, dtype=int)
    for fold, ((tr, te), saved) in enumerate(zip(split.split(np.zeros(28), labels), row["folds"])):
        if (saved["fold"] != fold or saved["train_idx"] != tr.tolist()
                or saved["test_idx"] != te.tolist()
                or saved["test_predictions"] != pred[te].tolist()
                or len(saved["test_video_ids"]) != len(te)):
            raise RuntimeError(f"2-s fold mismatch: {family}/{sid}/fold{fold}")
        coverage[te] += 1
    if not np.all(coverage == 1):
        raise RuntimeError(f"2-s held-out video coverage failed: {family}/{sid}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--control-root", type=Path, required=True)
    p.add_argument("--corrected-screen", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if (plan.get("amendment_id") != AMENDMENT or plan.get("confirmation_access") is not False
            or len(subjects) != 20 or len(set(subjects)) != 20
            or schedule.get("amendment_id") != AMENDMENT
            or schedule.get("development_subjects") != subjects
            or len(schedule.get("jobs", [])) != 80
            or {(r["subject"], r["family"]) for r in schedule["jobs"]}
               != {(s, f) for s in subjects for f in FAMILIES}
            or screen.get("confirmation_access") is not False
            or set(screen["subjects"]) != set(subjects)):
        raise RuntimeError("2-s plan/schedule/screen mismatch")
    families = {}
    for family in FAMILIES:
        screen_family = screen["families"][family]
        eligible = {r["subject"]: r for r in screen_family["completed_subjects"]}
        excluded = {r["subject"]: r for r in screen_family["ineligible_subjects"]}
        if set(eligible) | set(excluded) != set(subjects) or set(eligible) & set(excluded):
            raise RuntimeError(f"screen eligibility mismatch: {family}")
        scores, controls, ineligible = {}, {}, {}
        for sid in subjects:
            path = args.model_root / family / sid / "summary.json"
            control_path = args.control_root / "z_segment" / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            old = json.loads(control_path.read_text(encoding="utf-8"))
            if (old.get("amendment_id") != CONTROL or old.get("config") != "z_segment"
                    or old.get("subject") != sid or old.get("family") != family
                    or old.get("class_counts") != row.get("class_counts")
                    or old.get("cache_sha256") != row.get("cache_sha256")):
                raise RuntimeError(f"4-s matched-control provenance mismatch: {family}/{sid}")
            if sid in excluded:
                if (row.get("status") != "ineligible" or old.get("status") != "ineligible"
                        or row["class_counts"] != excluded[sid]["class_counts"]):
                    raise RuntimeError(f"2-s eligibility mismatch: {family}/{sid}")
                ineligible[sid] = row["class_counts"]
                continue
            if (sid not in eligible or old.get("status") != "complete"
                    or row.get("class_counts") != eligible[sid]["class_counts"]
                    or row.get("labels") != old.get("labels")):
                raise RuntimeError(f"2-s eligible label/control mismatch: {family}/{sid}")
            audit_complete(row, sid, family, old["cache_sha256"])
            for key in ("epochs", "lr", "weight_decay", "batch_size_trials"):
                if row["hyperparameters"][key] != old["hyperparameters"][key]:
                    raise RuntimeError(f"2-s matched hyperparameter mismatch: {family}/{sid}/{key}")
            if (row["hyperparameters"]["normalization"] != "z_segment"
                    or row["hyperparameters"]["supervision"] != "segment"):
                raise RuntimeError(f"2-s control-arm mismatch: {family}/{sid}")
            scores[sid] = {"macro_f1": row["macro_f1"], "accuracy": row["accuracy"],
                           "class_counts": row["class_counts"],
                           "cache_sha256": row["cache_sha256"]}
            controls[sid] = old["macro_f1"]
        if set(scores) != set(eligible) or set(ineligible) != set(excluded):
            raise RuntimeError(f"2-s final eligibility-set mismatch: {family}")
        order = sorted(scores)
        current = np.asarray([scores[s]["macro_f1"] for s in order])
        old = np.asarray([controls[s] for s in order])
        delta = current - old
        families[family] = {"n_eligible": len(order), "n_ineligible": len(ineligible),
                            "eligible_subjects": order, "ineligible_subjects": ineligible,
                            "scores": scores, "matched_4s_z_segment_scores": controls,
                            "macro_f1_2s": describe(current, 20260927 + len(family)),
                            "macro_f1_4s": describe(old, 20261027 + len(family)),
                            "paired_2s_minus_4s": {**describe(delta, 20261127 + len(family)),
                                                   "positive_subjects": int((delta > 0).sum())}}
    means = {family: families[family]["macro_f1_2s"]["mean"] for family in FAMILIES}
    passing = [family for family in FAMILIES if means[family] >= 0.55]
    payload = {"amendment_id": AMENDMENT,
               "stage": "FACED corrected-cache 2-second segment-loss development clean screen",
               "subjects": subjects, "families": families, "family_means": means,
               "passing_families": passing, "n_passing_families": len(passing),
               "advance_to_separately_frozen_denoising_grid": len(passing) >= 3,
               "confirmation_access": False,
               "note": "Development reuse; descriptive subject bootstrap, not independent evidence."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED corrected-cache 2-s clean-waveform development screen", "",
             "Same 20 development subjects, video-disjoint folds, seeds, segment loss, optimizer and four-video batches as the existing 4-s `z_segment` arm. Input duration changes model temporal geometry; this is a whole-protocol comparison, not proof that view count alone caused a difference.", "",
             "| Family | Eligible | 4-s macro-F1 | 2-s macro-F1 | Paired change | ≥0.55? |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family in FAMILIES:
        r = families[family]
        lines.append(f"| {family} | {r['n_eligible']} | {r['macro_f1_4s']['mean']:.4f} | "
                     f"{r['macro_f1_2s']['mean']:.4f} | "
                     f"{r['paired_2s_minus_4s']['mean']:+.4f} | "
                     f"{'YES' if family in passing else 'NO'} |")
    lines.extend(["", f"Clean prerequisite: **{len(passing)}/4** families; advance to separately frozen denoising grid: **{'YES' if len(passing) >= 3 else 'NO'}**.",
                  "These are exploratory, previously inspected development participants; FACED confirmation and reserve remained unopened. Subject-level results and descriptive bootstrap intervals are in `summary.json`.",
                  "", "Protocol-guidance attribution: Kassis et al., *Scientific Agent Skills* (2026), https://doi.org/10.48550/arXiv.2609.00065. The experimental-design and optimize-for-gpu skill checklists informed prespecification, split isolation, and bounded GPU deployment; they do not validate the empirical result.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
