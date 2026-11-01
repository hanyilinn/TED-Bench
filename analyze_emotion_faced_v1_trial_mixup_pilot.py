#!/usr/bin/env python3
"""Audit and summarize fixed FACED trial-mixup pilot against archived 2x controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checked_score(labels: list[int], predictions: list[int], expected: float) -> float:
    if len(labels) != 28 or len(predictions) != 28 or set(labels) != {0, 1}:
        raise RuntimeError("unexpected held-out-video label/prediction coverage")
    value = float(f1_score(labels, predictions, average="macro", zero_division=0))
    if abs(value - expected) > 1e-10:
        raise RuntimeError("archived macro-F1 does not match predictions")
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = load(args.amendment)
    if (plan["amendment_id"] != "emotion_faced_v1_trial_mixup_pilot_20260927"
            or plan["families"] != list(FAMILIES)
            or len(plan["development_subjects"]) != 3
            or plan["confirmation_access"] is not False
            or plan["reserve_access"] is not False):
        raise RuntimeError("pilot plan changed")
    report = {"amendment_id": plan["amendment_id"], "stage": "development pilot only",
              "confirmation_access": False, "reserve_access": False,
              "families": {}, "source_paths": {}}
    passed = []
    for family in FAMILIES:
        rows = []
        for subject in plan["development_subjects"]:
            candidate_path = args.candidate_root / family / subject / "summary.json"
            baseline_path = args.baseline_root / family / subject / "summary.json"
            candidate, baseline = load(candidate_path), load(baseline_path)
            if (candidate["status"] != "complete" or baseline["status"] != "complete"
                    or candidate["family"] != family or baseline["family"] != family
                    or candidate["subject"] != subject or baseline["subject"] != subject
                    or candidate["labels"] != baseline["labels"]
                    or candidate["cache_sha256"] != baseline["cache_sha256"]
                    or len(candidate["folds"]) != 4 or len(baseline["folds"]) != 4):
                raise RuntimeError(f"candidate/control provenance mismatch: {family}/{subject}")
            for candidate_fold, baseline_fold in zip(candidate["folds"], baseline["folds"]):
                if (candidate_fold["fold"] != baseline_fold["fold"]
                        or candidate_fold["seed"] != baseline_fold["seed"]
                        or candidate_fold["train_idx"] != baseline_fold["train_idx"]
                        or candidate_fold["test_idx"] != baseline_fold["test_idx"]):
                    raise RuntimeError(f"candidate/control fold mismatch: {family}/{subject}")
            candidate_score = checked_score(candidate["labels"], candidate["predictions"],
                                            candidate["macro_f1"])
            control_score = checked_score(baseline["labels"], baseline["predictions"]["2"],
                                          baseline["macro_f1"]["2"])
            rows.append({"subject": subject, "candidate_macro_f1": candidate_score,
                         "control_macro_f1": control_score,
                         "paired_gain": candidate_score - control_score,
                         "candidate_positive_predictions": sum(candidate["predictions"]),
                         "control_positive_predictions": sum(baseline["predictions"]["2"])})
            report["source_paths"][f"{family}/{subject}"] = {
                "candidate": str(candidate_path), "control": str(baseline_path)}
        candidate_mean = float(np.mean([r["candidate_macro_f1"] for r in rows]))
        control_mean = float(np.mean([r["control_macro_f1"] for r in rows]))
        gain = candidate_mean - control_mean
        positives = sum(r["paired_gain"] > 0 for r in rows)
        family_pass = candidate_mean >= 0.55 and gain >= 0.03 and positives >= 2
        report["families"][family] = {
            "participants": rows, "candidate_mean_macro_f1": candidate_mean,
            "control_mean_macro_f1": control_mean, "mean_paired_gain": gain,
            "positive_participants": positives, "pilot_pass": family_pass}
        if family_pass:
            passed.append(family)
    report["passed_families"] = passed
    report["pilot_progression_pass"] = len(passed) >= 3
    report["decision"] = ("eligible_for_separately_frozen_full_development_screen"
                          if report["pilot_progression_pass"] else "stop_mixup_branch")
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(report, indent=2) + "\n",
                                                   encoding="utf-8")
    lines = ["# FACED trial-level mixup — fixed three-person development pilot", "",
             "The pilot uses only three previously inspected development participants. "
             "It is neither an independent test nor a denoising comparison.", "",
             "| Family | Candidate clean F1 | Matched 2x control | Paired gain | Improved people | Pilot gate |",
             "|---|---:|---:|---:|---:|---|"]
    for family in FAMILIES:
        cell = report["families"][family]
        lines.append(f"| {family} | {cell['candidate_mean_macro_f1']:.4f} | "
                     f"{cell['control_mean_macro_f1']:.4f} | "
                     f"{cell['mean_paired_gain']:+.4f} | "
                     f"{cell['positive_participants']}/3 | "
                     f"{'PASS' if cell['pilot_pass'] else 'FAIL'} |")
    lines += ["", f"**Fixed pilot progression:** {len(passed)}/4 family gates; "
              f"{report['decision']}.", "",
              "A pilot pass would permit only a separately fixed all-development clean screen. "
              "A failure stops this branch. FACED confirmation/reserve and the frozen DEAP "
              "1/4 confirmation gate are unchanged.", "",
              "The participant-level predictions and matched fold identifiers are retained in "
              "`summary.json` and the per-subject manifests."]
    (args.output_root / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
