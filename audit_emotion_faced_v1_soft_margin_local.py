#!/usr/bin/env python3
"""Independent local aggregate audit of the FACED soft-margin development screen."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
AMENDMENT = "emotion_faced_v1_soft_margin_dev_20260927"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def near(a: float, b: float) -> bool:
    return abs(a - b) < 1e-12


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    result = json.loads(args.result.read_text(encoding="utf-8"))
    control = json.loads(args.control.read_text(encoding="utf-8"))
    margin = json.loads(args.margin.read_text(encoding="utf-8"))
    checks = 0

    def require(condition: bool, message: str) -> None:
        nonlocal checks
        checks += 1
        if not condition:
            raise RuntimeError(message)

    require(plan["amendment_id"] == schedule["amendment_id"] == result["amendment_id"] == AMENDMENT,
            "plan/schedule/result identity mismatch")
    require(plan["confirmation_access"] is False and result["confirmation_access"] is False
            and result["reserve_access"] is False, "allocation boundary mismatch")
    subjects = schedule["development_subjects"]
    require(len(subjects) == 20 and len(set(subjects)) == 20
            and set(subjects) == set(margin["per_subject"]), "development participant mismatch")
    expected = [(sid, family) for sid in subjects for family in FAMILIES]
    random.Random(20260927).shuffle(expected)
    require(len(schedule["jobs"]) == 80, "schedule length mismatch")
    for index, job in enumerate(schedule["jobs"]):
        require((job["subject"], job["family"], job["gpu"])
                == (*expected[index], index % 4), "seeded job schedule mismatch")
    archived = {(r["family"], r["subject"]): r for r in control["subjects"]}
    require(len(archived) == 80, "archived hard-control row count mismatch")
    complete = ineligible = 0
    passed = []
    for family in FAMILIES:
        rows = result["families"][family]["subjects"]
        expected_eligible = {sid for sid in subjects if margin["per_subject"][sid][family[0]]["eligible"]}
        require(set(rows) == expected_eligible, "family eligibility differs from rating-derived eligibility")
        require(len(rows) == (18 if family.startswith("V_") else 16), "eligible count differs")
        soft, hard, deltas = [], [], []
        for sid in subjects:
            control_row = archived[(family, sid)]
            if sid not in rows:
                require(control_row["status"] == "ineligible", "control ineligible mismatch")
                ineligible += 1
                continue
            row = rows[sid]
            require(control_row["status"] == "complete", "control complete status mismatch")
            require(near(row["hard_2x_macro_f1"], control_row["macro_f1"]["2"]),
                    "subject hard-control score mismatch")
            require(near(row["soft_macro_f1"] - row["hard_2x_macro_f1"], row["paired_delta"]),
                    "subject paired delta mismatch")
            soft.append(row["soft_macro_f1"])
            hard.append(row["hard_2x_macro_f1"])
            deltas.append(row["paired_delta"])
            complete += 1
        family_result = result["families"][family]
        require(near(statistics.mean(soft), family_result["soft_mean"]), "family soft mean mismatch")
        require(near(statistics.mean(hard), family_result["hard_2x_mean"]), "family hard mean mismatch")
        require(near(statistics.mean(deltas), family_result["paired_delta_mean"]),
                "family delta mean mismatch")
        require(near(family_result["hard_2x_mean"], control["families"][family]["means"]["2"]),
                "archived control family mean mismatch")
        if family_result["soft_mean"] >= 0.55:
            passed.append(family)
    require(complete == result["n_complete"] == 68 and ineligible == result["n_ineligible"] == 12,
            "complete/ineligible job totals mismatch")
    require(passed == result["passing_families"], "passing-family list mismatch")
    task_gate = (len(passed) >= 3 and {f[0] for f in passed} == {"V", "A"}
                 and {f[2:] for f in passed} == {"TS", "DC"})
    require(task_gate == result["advance_to_new_development_denoising_plan"], "gate mismatch")
    output = {"status": "PASS: local aggregate, archived-control and schedule consistency",
              "checks": checks, "complete": complete, "ineligible": ineligible,
              "passing_families": passed, "advance": task_gate,
              "input_sha256": {"plan": digest(args.plan), "schedule": digest(args.schedule),
                               "result": digest(args.result), "control": digest(args.control),
                               "margin": digest(args.margin)},
              "scope_limit": "Does not independently retrain models or reconstruct the 80 per-job fold predictions."}
    args.output.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(output["status"], checks, "checks;", complete, "complete;", ineligible, "ineligible")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    base = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926")
    p.add_argument("--plan", type=Path, default=Path("emotion_faced_v1_soft_margin_dev_amendment_20260927.json"))
    p.add_argument("--schedule", type=Path, default=base / "soft_margin_dev_20260927/schedule.json")
    p.add_argument("--result", type=Path, default=base / "soft_margin_dev_20260927/summary.json")
    p.add_argument("--control", type=Path, default=base / "epoch_curve_dev_20260927/summary.json")
    p.add_argument("--margin", type=Path, default=base / "rating_margin_20260927/summary.json")
    p.add_argument("--output", type=Path, default=base / "soft_margin_dev_20260927/LOCAL_AUDIT.json")
    run(p.parse_args())
