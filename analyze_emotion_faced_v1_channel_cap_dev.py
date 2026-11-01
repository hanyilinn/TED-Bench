#!/usr/bin/env python3
"""Audit all channel-cap jobs and apply the frozen clean gate."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from sklearn.metrics import f1_score


AMENDMENT = "emotion_faced_v1_channel_cap_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def write_atomic(path: Path, content: str) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    expected = {(sid, family) for sid in subjects for family in FAMILIES}
    observed = {(job["subject"], job["family"]) for job in schedule["jobs"]}
    if (plan.get("amendment_id") != AMENDMENT or schedule.get("amendment_id") != AMENDMENT
            or len(subjects) != 20 or len(schedule["jobs"]) != 80 or observed != expected
            or plan.get("confirmation_access") is not False
            or schedule.get("confirmation_access") is not False):
        raise RuntimeError("plan/schedule/allocation mismatch")
    family_rows = {}
    complete, ineligible = 0, 0
    for family in FAMILIES:
        values, controls, rows = [], [], {}
        for sid in subjects:
            result = json.loads((args.model_root / family / sid / "summary.json").read_text(encoding="utf-8"))
            baseline = json.loads((args.baseline_root / family / sid / "summary.json")
                                  .read_text(encoding="utf-8"))
            if (result.get("amendment_id") != AMENDMENT or result.get("subject") != sid
                    or result.get("family") != family or result.get("cache_sha256") != baseline.get("cache_sha256")
                    or result.get("class_counts") != baseline.get("class_counts")):
                raise RuntimeError("result/control provenance mismatch")
            if result["status"] == "ineligible":
                if baseline["status"] != "ineligible":
                    raise RuntimeError("eligibility mismatch")
                ineligible += 1
                continue
            if result["status"] != "complete" or baseline["status"] != "complete":
                raise RuntimeError("incomplete job")
            if result["labels"] != baseline["labels"] or len(result["predictions"]) != 28:
                raise RuntimeError("trial labels/predictions mismatch")
            if len(result["folds"]) != 4:
                raise RuntimeError("incomplete fold coverage")
            covered = []
            for fold, control_fold in zip(result["folds"], baseline["folds"]):
                if (fold["test_idx"] != control_fold["test_idx"]
                        or fold["train_idx"] != control_fold["train_idx"]
                        or fold["seed"] != control_fold["seed"]):
                    raise RuntimeError("fold pairing mismatch")
                if [result["predictions"][i] for i in fold["test_idx"]] != fold["test_predictions"]:
                    raise RuntimeError("fold prediction mismatch")
                if (len(fold["channel_rms_uv"]) != 30 or len(fold["channel_gain"]) != 30
                        or min(fold["channel_rms_uv"]) <= 1e-6
                        or min(fold["channel_gain"]) <= 0
                        or max(fold["channel_gain"]) > 1
                        or fold["median_rms_uv"] <= 1e-6):
                    raise RuntimeError("missing fitted channel-cap statistics")
                for rms, gain in zip(fold["channel_rms_uv"], fold["channel_gain"]):
                    if abs(gain - min(1.0, 2.0 * fold["median_rms_uv"] / rms)) > 1e-6:
                        raise RuntimeError("fitted channel-cap formula mismatch")
                covered.extend(fold["test_idx"])
            if sorted(covered) != list(range(28)):
                raise RuntimeError("held-out video coverage mismatch")
            score = float(f1_score(result["labels"], result["predictions"],
                                   average="macro", zero_division=0))
            control = float(baseline["macro_f1"]["2"])
            if (abs(score - result["macro_f1"]) > 1e-12
                    or abs(control - result["baseline_2x_macro_f1"]) > 1e-12
                    or abs(score - control - result["paired_delta"]) > 1e-12):
                raise RuntimeError("subject metric mismatch")
            values.append(score)
            controls.append(control)
            rows[sid] = {"channel_cap_macro_f1": score,
                         "hard_z_2x_macro_f1": control,
                         "paired_delta": score - control}
            complete += 1
        if len(values) != (18 if family.startswith("V_") else 16):
            raise RuntimeError("unexpected eligible-subject count")
        family_rows[family] = {"n_eligible": len(values),
                               "channel_cap_mean": statistics.mean(values),
                               "hard_z_2x_mean": statistics.mean(controls),
                               "paired_delta_mean": statistics.mean(a-b for a, b in zip(values, controls)),
                               "subjects": rows}
    if complete != 68 or ineligible != 12:
        raise RuntimeError("expected 68 eligible and 12 ineligible jobs")
    passing = [family for family in FAMILIES if family_rows[family]["channel_cap_mean"] >= 0.55]
    gate = (len(passing) >= 3 and {f[0] for f in passing} == {"V", "A"}
            and {f[2:] for f in passing} == {"TS", "DC"})
    payload = {"amendment_id": AMENDMENT,
               "stage": "FACED corrected channel-cap clean development",
               "n_complete": complete, "n_ineligible": ineligible,
               "families": family_rows, "passing_families": passing,
               "advance_to_new_development_denoising_plan": gate,
               "confirmation_access": False, "reserve_access": False,
               "note": "Exploratory clean-only development; no denoising or external confirmation."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    write_atomic(args.output_root / "summary.json", json.dumps(payload, indent=2) + "\n")
    table = ["| Family | n | Channel-cap clean F1 | Archived 2× global-z F1 | Paired delta | >=0.55 |",
             "|---|---:|---:|---:|---:|---|"]
    for family in FAMILIES:
        row = family_rows[family]
        table.append(f"| {family} | {row['n_eligible']} | {row['channel_cap_mean']:.4f} | "
                     f"{row['hard_z_2x_mean']:.4f} | {row['paired_delta_mean']:+.4f} | "
                     f"{'YES' if family in passing else 'NO'} |")
    report = ("# FACED corrected-cache training-fold channel capping clean screen\n\n"
              "The only new protocol is training-fold 2x-median RMS attenuation of only unusually high-amplitude electrodes, followed by unchanged global segment z. "
              "All 30 channels, held-out binary labels, four video folds, model architectures, seeds and 2× "
              "training duration are retained. Twenty development subjects were scheduled: 68 eligible "
              "subject-family jobs and 12 fixed class-balance exclusions. These repeatedly examined development "
              "subjects do not constitute independent replication.\n\n"
              + "\n".join(table) + "\n\n"
              + f"Predeclared common-setting clean prerequisite: **{'PASS' if gate else 'FAIL'}** "
              + f"({len(passing)}/4 families). Advance to a separately fixed development denoising grid: "
              + f"**{'YES' if gate else 'NO'}**. FACED confirmation and reserve remain unopened; "
              "DEAP's independent strict gate remains 1/4.\n\n"
              "The full subject scores and fold checks are in `summary.json`. This normalization contrast "
              "does not identify a causal ocular mechanism and does not establish denoising recovery.\n\n"
              "Design safeguards follow [Kassis et al., *Scientific Agent Skills* (2026), arXiv:2609.00065]"
              "(https://arxiv.org/abs/2609.00065); the workflow citation is not an EEG-effect source. "
              "Human author verification is pending.\n")
    write_atomic(args.output_root / "REPORT.md", report)
    print(f"[channel-cap] {complete} complete, {ineligible} ineligible, "
          f"{len(passing)}/4 pass, advance={gate}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--baseline-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    run(p.parse_args())
