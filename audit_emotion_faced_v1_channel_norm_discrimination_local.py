#!/usr/bin/env python3
"""Pure-Python pairwise-ranking audit of the FACED discrimination summary."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)


def auc_pairwise(y: list[int], p: list[float]) -> float:
    positives = [x for label, x in zip(y, p) if label == 1]
    negatives = [x for label, x in zip(y, p) if label == 0]
    return sum((a > b) + 0.5 * (a == b) for a in positives for b in negatives) / (len(positives) * len(negatives))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--extraction-root", type=Path, required=True)
    parser.add_argument("--threshold-summary", type=Path, required=True)
    parser.add_argument("--discrimination-summary", type=Path, required=True)
    args = parser.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    threshold = json.loads(args.threshold_summary.read_text(encoding="utf-8"))
    discrimination = json.loads(args.discrimination_summary.read_text(encoding="utf-8"))
    require(discrimination["threshold_summary_sha256"] == sha256(args.threshold_summary), "threshold summary hash")
    require(discrimination["allocation_sha256"] == sha256(args.allocation), "allocation hash")
    require(discrimination["confirmation_access"] is False and discrimination["reserve_access"] is False, "partition access")
    by_key = {(row["family"], row["subject"]): row for row in discrimination["subjects"]}
    checks = 3
    total = 0
    for family in FAMILIES:
        aucs, briers, nulls = [], [], []
        for subject in allocation["development_subjects"]:
            path = args.extraction_root / family / f"{subject}.json"
            require(sha256(path) == threshold["extraction_sha256"][f"{family}/{subject}"], "extraction hash")
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["status"] == "ineligible":
                checks += 1
                continue
            y, p = record["labels"], record["probability_positive"]
            result = by_key[(family, subject)]
            rate = sum(y) / len(y)
            auc = auc_pairwise(y, p)
            brier = sum((a - b) ** 2 for a, b in zip(y, p)) / len(y)
            null = sum((a - rate) ** 2 for a in y) / len(y)
            for label, got, expected in (("AUC", auc, result["roc_auc"]),
                                         ("Brier", brier, result["brier"]),
                                         ("null Brier", null, result["subject_prevalence_null_brier"])):
                require(abs(got - expected) < 1e-12, f"{label} {family}/{subject}")
                checks += 1
            aucs.append(auc)
            briers.append(brier)
            nulls.append(null)
            total += 1
        family_row = discrimination["families"][family]
        require(family_row["n"] == len(aucs), f"eligible {family}")
        require(abs(sum(aucs) / len(aucs) - family_row["mean_subject_roc_auc"]) < 1e-12, f"mean AUC {family}")
        require(abs(sum(briers) / len(briers) - family_row["mean_brier"]) < 1e-12, f"mean Brier {family}")
        require(abs(sum(nulls) / len(nulls) - family_row["mean_subject_prevalence_null_brier"]) < 1e-12, f"mean null {family}")
        require(family_row["subjects_auc_above_0_5"] == sum(a > 0.5 for a in aucs), f"positive ranks {family}")
        checks += 5
    require(total == 68 and len(by_key) == 68, "row coverage")
    checks += 1
    print(json.dumps({"status": "PASS", "checks": checks, "eligible_rows": total,
                      "summary_sha256": sha256(args.discrimination_summary)}, indent=2))


if __name__ == "__main__":
    main()
