#!/usr/bin/env python3
"""Audit FACED corrected-cache 4/8/16-second clean-carrier development study."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


AMENDMENT = "emotion_faced_v1_corrected_window_length_development_20260927"
CONTROL_AMENDMENT = "emotion_faced_v1_corrected_clean_2x2_factorial_20260927"
LENGTHS = (4, 8, 16)
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def describe(values: np.ndarray, seed: int) -> dict:
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(20000, len(values)))
    return {"mean": float(values.mean()),
            "median": float(np.median(values)),
            "ci95_subject_bootstrap_descriptive": np.quantile(
                values[draws].mean(axis=1), [0.025, 0.975]).tolist()}


def audit_result(row: dict, sid: str, family: str, seconds: int,
                 class_counts: list[int], path: Path) -> None:
    if (row.get("subject") != sid or row.get("family") != family
            or row.get("class_counts") != class_counts or row.get("status") != "complete"):
        raise RuntimeError(f"window result identity/eligibility mismatch: {path}")
    if seconds == 4:
        if row.get("amendment_id") != CONTROL_AMENDMENT or row.get("config") != "z_trial":
            raise RuntimeError(f"unexpected 4s factorial control: {path}")
    else:
        if (row.get("amendment_id") != AMENDMENT or row.get("seconds") != seconds
                or row.get("n_windows") != 32 // seconds
                or row.get("n_time") != 128 * seconds):
            raise RuntimeError(f"unexpected window result provenance: {path}")
    labels = np.asarray(row["labels"], dtype=np.int64)
    pred = np.asarray(row["predictions"], dtype=np.int64)
    if (labels.shape != (28,) or pred.shape != (28,)
            or not set(np.unique(pred)) <= {0, 1}
            or len(row.get("folds", [])) != 4):
        raise RuntimeError(f"invalid window predictions: {path}")
    if (not np.isclose(row["macro_f1"], f1_score(labels, pred, average="macro", zero_division=0))
            or not np.isclose(row["accuracy"], accuracy_score(labels, pred))):
        raise RuntimeError(f"window metric recomputation failed: {path}")
    expected = StratifiedKFold(n_splits=4, shuffle=True,
                               random_state=20260926 + int(sid.split("-")[1]))
    coverage = np.zeros(28, dtype=np.int64)
    for fold, ((train_idx, test_idx), saved) in enumerate(zip(
            expected.split(np.zeros(28), labels), row["folds"])):
        if (saved["fold"] != fold or saved["train_idx"] != train_idx.tolist()
                or saved["test_idx"] != test_idx.tolist()
                or saved["test_predictions"] != pred[test_idx].tolist()):
            raise RuntimeError(f"window fold identity/leakage audit failed: {path}")
        coverage[test_idx] += 1
    if not np.all(coverage == 1):
        raise RuntimeError(f"window outer-test coverage failed: {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--control-root", type=Path, required=True)
    p.add_argument("--window-root", type=Path, required=True)
    p.add_argument("--corrected-screen", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected frozen FACED development allocation")
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    if screen.get("confirmation_access") is not False or set(screen["subjects"]) != set(subjects):
        raise RuntimeError("corrected-screen allocation/provenance mismatch")
    families = {}
    for family in FAMILIES:
        source = screen["families"][family]
        eligible = {r["subject"]: r for r in source["completed_subjects"]}
        excluded = {r["subject"]: r for r in source["ineligible_subjects"]}
        if set(eligible) | set(excluded) != set(subjects) or set(eligible) & set(excluded):
            raise RuntimeError(f"invalid corrected-screen eligibility: {family}")
        by_length = {}
        control_labels = {}
        control_cache_hash = {}
        control_hp = {}
        for seconds in LENGTHS:
            rows, ineligible = {}, {}
            for sid in subjects:
                path = (args.control_root / "z_trial" / family / sid / "summary.json"
                        if seconds == 4 else
                        args.window_root / f"{seconds}s" / family / sid / "summary.json")
                row = json.loads(path.read_text(encoding="utf-8"))
                if row.get("status") == "ineligible":
                    if (sid not in excluded or row.get("class_counts") != excluded[sid]["class_counts"]
                            or row.get("cache_sha256") is None):
                        raise RuntimeError(f"window ineligibility mismatch: {path}")
                    ineligible[sid] = row["class_counts"]
                    continue
                if sid not in eligible:
                    raise RuntimeError(f"unexpected eligible window subject: {path}")
                audit_result(row, sid, family, seconds, eligible[sid]["class_counts"], path)
                if seconds == 4:
                    control_labels[sid] = row["labels"]
                    control_cache_hash[sid] = row["cache_sha256"]
                    control_hp[sid] = row["hyperparameters"]
                else:
                    if (row["labels"] != control_labels[sid]
                            or row["cache_sha256"] != control_cache_hash[sid]):
                        raise RuntimeError(f"window cross-length label/cache mismatch: {path}")
                    for key in ("epochs", "lr", "weight_decay", "batch_size_trials"):
                        if row["hyperparameters"][key] != control_hp[sid][key]:
                            raise RuntimeError(f"window cross-length training setting mismatch: {path}")
                rows[sid] = {"macro_f1": row["macro_f1"], "accuracy": row["accuracy"],
                             "class_counts": row["class_counts"],
                             "cache_sha256": row["cache_sha256"]}
            if set(rows) != set(eligible) or set(ineligible) != set(excluded):
                raise RuntimeError(f"window eligibility-set mismatch: {seconds}s/{family}")
            ordered = sorted(rows)
            scores = np.asarray([rows[s]["macro_f1"] for s in ordered], dtype=float)
            by_length[f"{seconds}s"] = {"n_eligible": len(rows),
                                        "n_ineligible": len(ineligible),
                                        "scores": rows, "ineligible": ineligible,
                                        "macro_f1": describe(scores, 20260927 + seconds + len(family))}
        ordered = sorted(eligible)
        control = np.asarray([by_length["4s"]["scores"][s]["macro_f1"] for s in ordered])
        paired = {}
        for seconds in (8, 16):
            values = np.asarray([by_length[f"{seconds}s"]["scores"][s]["macro_f1"]
                                 for s in ordered])
            delta = values - control
            paired[f"{seconds}s_minus_4s"] = {**describe(delta, 20261027 + seconds + len(family)),
                                                "positive_subjects": int((delta > 0).sum())}
        families[family] = {"eligible_subjects": ordered,
                            "ineligible_subjects": sorted(excluded),
                            "lengths": by_length, "paired_vs_4s": paired}
    lengths = {}
    for seconds in LENGTHS:
        means = {family: families[family]["lengths"][f"{seconds}s"]["macro_f1"]["mean"]
                 for family in FAMILIES}
        passing = [family for family in FAMILIES if means[family] >= 0.55]
        lengths[f"{seconds}s"] = {"family_means": means, "passing_families": passing,
                                   "n_passing_families": len(passing),
                                   "unweighted_mean_of_family_means": float(np.mean(list(means.values())))}
    selected_seconds = max(LENGTHS, key=lambda seconds: (
        lengths[f"{seconds}s"]["n_passing_families"],
        lengths[f"{seconds}s"]["unweighted_mean_of_family_means"], -seconds))
    selected = f"{selected_seconds}s"
    advance = lengths[selected]["n_passing_families"] >= 3
    payload = {"amendment_id": AMENDMENT,
               "stage": "FACED corrected-cache 4/8/16s clean-waveform development comparison",
               "subjects": subjects, "families": families, "lengths": lengths,
               "selected_length": selected, "selected_length_advance": advance,
               "confirmation_access": False,
               "note": "Exploratory development; 4s is the completed factorial z_trial cell, not a new confirmation."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED corrected-cache 4/8/16-second clean-waveform development comparison", "",
             "The 4-second row reuses the matched `z_trial` factorial cell. All lengths use the same subjects, trial-disjoint folds, seeds, trial-level loss and fixed optimizer settings. Subject is the independent unit; these development subjects have been inspected before.", "",
             "| Window length | V_TS (n=18) | A_TS (n=16) | V_DC (n=18) | A_DC (n=16) | ≥0.55 families |",
             "|---|---:|---:|---:|---:|---:|"]
    for seconds in LENGTHS:
        row = lengths[f"{seconds}s"]
        m = row["family_means"]
        lines.append(f"| {seconds}s | {m['V_TS']:.4f} | {m['A_TS']:.4f} | "
                     f"{m['V_DC']:.4f} | {m['A_DC']:.4f} | {row['n_passing_families']}/4 |")
    lines.extend(["", f"Prelocked selected common window: **{selected}**; clean prerequisite "
                  f"{lengths[selected]['n_passing_families']}/4; advance to separately frozen "
                  f"development denoising grid: **{'YES' if advance else 'NO'}**.",
                  "FACED confirmation and reserve participants remained unopened. Paired subject contrasts and descriptive bootstrap intervals are in `summary.json`.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
