#!/usr/bin/env python3
"""Independent arithmetic/allocation audit of the FACED epoch-vote summary."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def binary_macro_f1(actual: list[int], predicted: list[int]) -> float:
    scores = []
    for label in (0, 1):
        tp = sum(a == label and p == label for a, p in zip(actual, predicted))
        fp = sum(a != label and p == label for a, p in zip(actual, predicted))
        fn = sum(a == label and p != label for a, p in zip(actual, predicted))
        denom = 2 * tp + fp + fn
        scores.append(2 * tp / denom if denom else 0.0)
    return sum(scores) / 2


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--epoch-summary", type=Path, required=True)
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    epoch = json.loads(args.epoch_summary.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    checks = 0

    require(summary["plan_id"] == plan["plan_id"], "plan identity")
    require(summary["source_sha256"]["plan"] == digest(args.plan), "plan digest")
    require(summary["source_sha256"]["allocation"] == digest(args.allocation), "allocation digest")
    require(summary["confirmation_access"] is False, "confirmation marker")
    require(summary["n_scheduled_jobs"] == 80, "job count")
    require({(r["family"], r["subject"]) for r in summary["subjects"]}
            == {(f, s) for f in FAMILIES for s in subjects}, "development-only identity")
    checks += 6
    recomputed = {}
    eligible_total = 0
    for family in FAMILIES:
        rows = [r for r in summary["subjects"] if r["family"] == family]
        complete = [r for r in rows if r["status"] == "complete"]
        eligible_total += len(complete)
        require(len(rows) == 20 and len(complete) == (18 if family.startswith("V") else 16),
                f"eligibility: {family}")
        votes = []
        controls = []
        deltas = []
        for r in complete:
            y = r["labels"]
            snaps = r["snapshot_predictions"]
            require(len(y) == 28 and set(y) <= {0, 1}, f"labels: {family}/{r['subject']}")
            require(set(snaps) == {"1", "2", "4"}, f"snapshots: {family}/{r['subject']}")
            require(all(len(snaps[k]) == 28 and set(snaps[k]) <= {0, 1} for k in snaps),
                    f"predictions: {family}/{r['subject']}")
            vote = [int(snaps["1"][j] + snaps["2"][j] + snaps["4"][j] >= 2)
                    for j in range(28)]
            require(vote == r["vote_predictions"], f"vote: {family}/{r['subject']}")
            f_vote = binary_macro_f1(y, vote)
            f_4x = binary_macro_f1(y, snaps["4"])
            require(abs(f_vote - r["vote_macro_f1"]) < 1e-12, f"vote F1: {family}/{r['subject']}")
            require(abs(f_4x - r["snapshot_4x_macro_f1"]) < 1e-12,
                    f"4x F1: {family}/{r['subject']}")
            require(abs(f_vote - f_4x - r["paired_delta_vote_minus_4x"]) < 1e-12,
                    f"delta: {family}/{r['subject']}")
            votes.append(f_vote)
            controls.append(f_4x)
            deltas.append(f_vote - f_4x)
            checks += 7
        f = summary["families"][family]
        mean_vote = sum(votes) / len(votes)
        mean_control = sum(controls) / len(controls)
        mean_delta = sum(deltas) / len(deltas)
        require(abs(mean_vote - f["vote_mean_macro_f1"]) < 1e-12, f"vote mean: {family}")
        require(abs(mean_control - f["snapshot_4x_mean_macro_f1"]) < 1e-12,
                f"control mean: {family}")
        require(abs(mean_delta - f["paired_mean_delta"]) < 1e-12, f"delta mean: {family}")
        require(abs(mean_control - epoch["families"][family]["means"]["4"]) < 1e-12,
                f"prior epoch control parity: {family}")
        require(sum(d > 1e-12 for d in deltas) == f["paired_positive_subjects"],
                f"positive subjects: {family}; local={sum(d > 1e-12 for d in deltas)}, "
                f"saved={f['paired_positive_subjects']}, near_zero_saved="
                f"{[r['paired_delta_vote_minus_4x'] for r in complete if abs(r['paired_delta_vote_minus_4x']) < 1e-12]}")
        require((mean_vote >= 0.55) is f["clean_gate_pass"], f"gate: {family}")
        recomputed[family] = round(mean_vote, 6)
        checks += 7
    passing = [f for f in FAMILIES if recomputed[f] >= 0.55]
    require(eligible_total == summary["n_complete_jobs"] == 68, "complete count")
    require(summary["n_ineligible_jobs"] == 12, "ineligible count")
    require(summary["passing_families"] == passing, "passing families")
    require(summary["advance_to_separately_frozen_development_denoising_grid"]
            is (len(passing) >= 3), "advance decision")
    checks += 4
    print(json.dumps({"status": "PASS", "checks": checks,
                      "summary_sha256": digest(args.summary), "eligible_jobs": eligible_total,
                      "vote_means": recomputed, "passing_families": passing,
                      "advance": len(passing) >= 3}, indent=2))


if __name__ == "__main__":
    main()
