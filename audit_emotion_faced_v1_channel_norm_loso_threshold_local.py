#!/usr/bin/env python3
"""Independent pure-Python audit of FACED subject-disjoint threshold results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
THRESHOLDS = (0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def f1(y: list[int], p: list[float], threshold: float) -> float:
    predictions = [int(value > threshold) for value in p]
    scores = []
    for label in (0, 1):
        tp = sum(a == label and b == label for a, b in zip(y, predictions))
        fp = sum(a != label and b == label for a, b in zip(y, predictions))
        fn = sum(a == label and b != label for a, b in zip(y, predictions))
        den = 2 * tp + fp + fn
        scores.append(2 * tp / den if den else 0.0)
    return sum(scores) / 2


def require(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--extraction-root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--channel-summary", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    channel = json.loads(args.channel_summary.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    checks = 0
    require(summary["plan_sha256"] == digest(args.plan), "plan digest")
    require(summary["allocation_sha256"] == digest(args.allocation), "allocation digest")
    require(summary["channel_summary_sha256"] == digest(args.channel_summary), "channel digest")
    require(summary["confirmation_access"] is False, "confirmation marker")
    require(summary["n_scheduled_subject_family_jobs"] == 80, "scheduled count")
    require(summary["n_eligible_subject_family_jobs"] == 68, "eligible count")
    checks += 6
    computed = {}
    all_rows = {(r["family"], r["subject"]): r for r in summary["subjects"]}
    for family in FAMILIES:
        extraction = {}
        for sid in subjects:
            path = args.extraction_root / family / f"{sid}.json"
            require(summary["extraction_sha256"][f"{family}/{sid}"] == digest(path),
                    f"extraction digest {family}/{sid}")
            record = json.loads(path.read_text(encoding="utf-8"))
            require(record["family"] == family and record["subject"] == sid
                    and record["confirmation_access"] is False,
                    f"extraction identity {family}/{sid}")
            extraction[sid] = record
            checks += 2
        eligible = [r for r in extraction.values() if r["status"] == "complete"]
        require(len(eligible) == (18 if family.startswith("V") else 16),
                f"eligibility {family}")
        calibrated = []
        baselines = []
        deltas = []
        for target in eligible:
            sid = target["subject"]
            others = [r for r in eligible if r["subject"] != sid]
            threshold_means = {
                t: sum(f1(r["labels"], r["probability_positive"], t) for r in others) / len(others)
                for t in THRESHOLDS
            }
            threshold = min(THRESHOLDS,
                            key=lambda t: (-threshold_means[t], abs(t - 0.5), t))
            row = all_rows[(family, sid)]
            target_score = f1(target["labels"], target["probability_positive"], threshold)
            baseline = f1(target["labels"], target["probability_positive"], 0.5)
            require(threshold == row["threshold_selected_without_target_labels"],
                    f"selected threshold {family}/{sid}")
            require(abs(target_score - row["macro_f1_crossfit_threshold"]) < 1e-12,
                    f"target F1 {family}/{sid}")
            require(abs(baseline - row["macro_f1_baseline_0_5"]) < 1e-12,
                    f"baseline F1 {family}/{sid}")
            require(abs(target_score - baseline - row["paired_delta"]) < 1e-12,
                    f"paired delta {family}/{sid}")
            for key, value in row["other_subject_training_means_by_threshold"].items():
                require(abs(threshold_means[float(key)] - value) < 1e-12,
                        f"other-subject score {family}/{sid}/{key}")
                checks += 1
            calibrated.append(target_score)
            baselines.append(baseline)
            deltas.append(target_score - baseline)
            checks += 4
        record = summary["families"][family]
        mean_calibrated = sum(calibrated) / len(calibrated)
        mean_baseline = sum(baselines) / len(baselines)
        require(abs(mean_calibrated - record["crossfit_threshold_mean_macro_f1"]) < 1e-12,
                f"calibrated mean {family}")
        require(abs(mean_baseline - record["baseline_channel_norm_mean_macro_f1"]) < 1e-12,
                f"baseline mean {family}")
        require(abs(mean_baseline - channel["families"][family]["channel_norm_mean"]) < 1e-12,
                f"frozen control {family}")
        require(abs(sum(deltas) / len(deltas) - record["paired_mean_delta"]) < 1e-12,
                f"mean delta {family}")
        require((mean_calibrated >= 0.55) is record["clean_gate_pass"],
                f"clean gate {family}")
        computed[family] = mean_calibrated
        checks += 6
    passing = [f for f in FAMILIES if computed[f] >= 0.55]
    require(summary["passing_families"] == passing, "passing families")
    require(summary["advance_to_separately_frozen_development_denoising_grid"]
            is (len(passing) >= 3), "advance decision")
    checks += 2
    print(json.dumps({"status": "PASS", "checks": checks,
                      "summary_sha256": digest(args.summary),
                      "crossfit_means": computed, "passing": passing,
                      "advance": len(passing) >= 3}, indent=2))


if __name__ == "__main__":
    main()
