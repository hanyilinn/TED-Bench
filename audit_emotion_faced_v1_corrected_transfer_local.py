#!/usr/bin/env python3
"""Independent local aggregate/gate audit for completed FACED corrected transfer."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def near(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-12


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--factorial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    factorial = json.loads(args.factorial.read_text(encoding="utf-8"))
    dev = set(allocation["development_subjects"])
    if (len(dev) != 20 or dev & set(allocation["confirmation_subjects"])
            or data.get("amendment_id") != amendment.get("amendment_id")
            or data.get("confirmation_access") is not False
            or set(data.get("subjects", [])) != dev
            or set(data.get("families", {})) != set(FAMILIES)):
        raise RuntimeError("allocation, amendment or analysis identity mismatch")
    passed = []
    for family in FAMILIES:
        item = data["families"][family]
        rows = item["subject_rows"]
        excluded = item["ineligible_subjects"]
        expected_eligible = set(factorial["families"][family]["cells"]["z_segment"]["scores"])
        if (set(rows) != expected_eligible or set(rows) | set(excluded) != dev
                or set(rows) & set(excluded)
                or item["n_eligible"] != len(rows)
                or item["n_ineligible"] != len(excluded)):
            raise RuntimeError(f"eligible subject coverage mismatch: {family}")
        transfer = [row["transfer_macro_f1"] for row in rows.values()]
        scratch = [row["scratch_macro_f1"] for row in rows.values()]
        paired = [a - b for a, b in zip(transfer, scratch)]
        for key, values in (("transfer", transfer), ("scratch_matched", scratch),
                            ("transfer_minus_scratch", paired)):
            reported = item[key]
            if (not near(reported["mean"], mean(values))
                    or not near(reported["median"], median(values))
                    or not reported["ci95_subject_bootstrap_descriptive"][0]
                        <= reported["mean"]
                        <= reported["ci95_subject_bootstrap_descriptive"][1]):
                raise RuntimeError(f"descriptive summary mismatch: {family}/{key}")
        if (item["transfer_minus_scratch"]["positive_subjects"] != sum(v > 0 for v in paired)
                or item["clean_gate_pass"] != (mean(transfer) >= 0.55)
                or not near(item["factorial_z_segment_contextual_mean"],
                            factorial["families"][family]["cells"]["z_segment"]["macro_f1"]["mean"])):
            raise RuntimeError(f"gate/context mismatch: {family}")
        if item["clean_gate_pass"]:
            passed.append(family)
    if (data["passed_clean_families"] != passed
            or data["clean_prerequisite_pass"] != (len(passed) >= 3)):
        raise RuntimeError("composite clean prerequisite mismatch")
    report = {
        "status": "PASS: subject coverage, descriptive arithmetic, contextual control and frozen clean gate",
        "summary_sha256": hashlib.sha256(args.summary.read_bytes()).hexdigest(),
        "passed_clean_families": passed,
        "clean_prerequisite_pass": len(passed) >= 3,
        "confirmation_access": False,
        "scope_limit": "Aggregated summary only; individual server checkpoints and source EEG are not independently re-read here."
    }
    if args.output.exists():
        raise FileExistsError("refusing to overwrite local transfer audit")
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
