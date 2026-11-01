#!/usr/bin/env python3
"""Audit all FACED corrected-transfer development folds and enforce the frozen gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold


AMENDMENT = "emotion_faced_v1_corrected_transfer_full_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def descriptive(values: list[float], seed: int) -> dict:
    array = np.asarray(values, dtype=float)
    generator = np.random.default_rng(seed)
    samples = array[generator.integers(0, len(array), size=(20000, len(array)))].mean(axis=1)
    return {"mean": float(array.mean()), "median": float(np.median(array)),
            "ci95_subject_bootstrap_descriptive": np.quantile(samples, [0.025, 0.975]).tolist()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--amendment", type=Path, required=True)
    p.add_argument("--schedule", type=Path, required=True)
    p.add_argument("--corrected-screen", type=Path, required=True)
    p.add_argument("--factorial", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    amendment = json.loads(args.amendment.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    screen = json.loads(args.corrected_screen.read_text(encoding="utf-8"))
    factorial = json.loads(args.factorial.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (amendment.get("amendment_id") != AMENDMENT
            or amendment.get("confirmation_access") is not False
            or schedule.get("amendment_id") != AMENDMENT
            or schedule["development_subjects"] != subjects
            or len(schedule["jobs"]) != 80
            or {tuple((job["subject"], job["family"])) for job in schedule["jobs"]}
                != {(sid, family) for sid in subjects for family in FAMILIES}
            or len(subjects) != 20 or len(set(subjects)) != 20
            or screen.get("confirmation_access") is not False):
        raise RuntimeError("amendment, schedule, allocation, or corrected screen mismatch")
    families = {}
    for family in FAMILIES:
        control = screen["families"][family]
        eligible = {row["subject"]: row for row in control["completed_subjects"]}
        excluded = {row["subject"]: row for row in control["ineligible_subjects"]}
        if set(eligible) | set(excluded) != set(subjects) or set(eligible) & set(excluded):
            raise RuntimeError(f"control eligibility mismatch: {family}")
        completed, ineligible = {}, {}
        for sid in subjects:
            path = args.model_root / family / sid / "summary.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row.get("amendment_id") != AMENDMENT or row.get("subject") != sid
                    or row.get("family") != family or row.get("confirmation_access") is not False):
                raise RuntimeError(f"transfer identity mismatch: {path}")
            if row["status"] == "ineligible":
                if sid not in excluded or row["class_counts"] != excluded[sid]["class_counts"]:
                    raise RuntimeError(f"ineligibility mismatch: {path}")
                ineligible[sid] = row["class_counts"]
                continue
            reference = factorial["families"][family]["cells"]["z_segment"]["scores"].get(sid)
            if (row["status"] != "complete" or sid not in eligible
                    or row["class_counts"] != eligible[sid]["class_counts"]
                    or reference is None
                    or row["target_cache_sha256"] != reference["cache_sha256"]):
                raise RuntimeError(f"completed transfer/control mismatch: {path}")
            labels = np.asarray(row["labels"], dtype=np.int64)
            transfer = np.asarray(row["transfer_predictions"], dtype=np.int64)
            scratch = np.asarray(row["scratch_predictions"], dtype=np.int64)
            if (labels.shape != (28,) or transfer.shape != (28,) or scratch.shape != (28,)
                    or set(np.unique(labels)) != {0, 1}
                    or not set(np.unique(transfer)) <= {0, 1}
                    or not set(np.unique(scratch)) <= {0, 1}
                    or len(row["folds"]) != 4):
                raise RuntimeError(f"label/prediction shape mismatch: {path}")
            for key, predictions in (("transfer", transfer), ("scratch", scratch)):
                if (not np.isclose(row[f"{key}_macro_f1"],
                                   f1_score(labels, predictions, average="macro", zero_division=0))
                        or not np.isclose(row[f"{key}_accuracy"], accuracy_score(labels, predictions))):
                    raise RuntimeError(f"metric mismatch: {path}/{key}")
            split = StratifiedKFold(n_splits=4, shuffle=True,
                                    random_state=20260926 + int(sid.split("-")[1]))
            coverage = np.zeros(28, dtype=int)
            for fold_idx, ((train_idx, test_idx), saved) in enumerate(
                    zip(split.split(np.zeros(28), labels), row["folds"])):
                if (saved["fold"] != fold_idx
                        or saved["target_train_idx"] != train_idx.tolist()
                        or saved["target_test_idx"] != test_idx.tolist()
                        or saved["target_test_labels"] != labels[test_idx].tolist()
                        or saved["transfer_test_predictions"] != transfer[test_idx].tolist()
                        or saved["scratch_test_predictions"] != scratch[test_idx].tolist()
                        or saved["pretraining_subject_count"] != 19
                        or saved["pretraining_trials"] != 19 * (28 - len(test_idx))
                        or saved["pretraining_video_overlap_with_test"] != []):
                    raise RuntimeError(f"fold/source exclusion mismatch: {path}/fold{fold_idx}")
                coverage[test_idx] += 1
            if not np.all(coverage == 1):
                raise RuntimeError(f"outer-test coverage mismatch: {path}")
            completed[sid] = {"transfer_macro_f1": row["transfer_macro_f1"],
                              "scratch_macro_f1": row["scratch_macro_f1"],
                              "target_cache_sha256": row["target_cache_sha256"],
                              "source_cache_hash_digest": row["source_cache_hash_digest"]}
        if set(completed) != set(eligible) or set(ineligible) != set(excluded):
            raise RuntimeError(f"transfer subject coverage mismatch: {family}")
        ordered = sorted(completed)
        transfer_scores = [completed[s]["transfer_macro_f1"] for s in ordered]
        scratch_scores = [completed[s]["scratch_macro_f1"] for s in ordered]
        paired = [a - b for a, b in zip(transfer_scores, scratch_scores)]
        contextual = factorial["families"][family]["cells"]["z_segment"]["macro_f1"]["mean"]
        families[family] = {
            "n_eligible": len(completed), "n_ineligible": len(ineligible),
            "eligible_subjects": ordered, "ineligible_subjects": ineligible,
            "subject_rows": completed,
            "transfer": descriptive(transfer_scores, 20260927 + FAMILIES.index(family)),
            "scratch_matched": descriptive(scratch_scores, 20260937 + FAMILIES.index(family)),
            "transfer_minus_scratch": {
                **descriptive(paired, 20260947 + FAMILIES.index(family)),
                "positive_subjects": sum(v > 0 for v in paired),
            },
            "factorial_z_segment_contextual_mean": contextual,
            "clean_gate_pass": float(np.mean(transfer_scores)) >= 0.55,
        }
    passed = [family for family in FAMILIES if families[family]["clean_gate_pass"]]
    output = {"amendment_id": AMENDMENT,
              "stage": "FACED corrected transfer full development clean-carrier screen",
              "subjects": subjects, "families": families,
              "passed_clean_families": passed,
              "clean_prerequisite_pass": len(passed) >= 3,
              "confirmation_access": False,
              "interpretation": "Exploratory development only; no artifact/SNR/denoiser grid or confirmation in this analysis."}
    if args.output_root.exists():
        raise FileExistsError("refusing to overwrite transfer analysis")
    args.output_root.mkdir(parents=True)
    (args.output_root / "summary.json").write_text(json.dumps(output, indent=2) + "\n",
                                                    encoding="utf-8")
    lines = ["# FACED corrected-cache stimulus-disjoint transfer development",
             "", "All 20 allocated development participants and both waveform decoders were evaluated; participant is the independent unit. Source-subject pretraining excluded every held-out video identity. This is not independent confirmation.",
             "", "| Family | n | Corrected z-segment context | Matched scratch | Transfer | Transfer−scratch | Positive subjects | Clean gate |",
             "|---|---:|---:|---:|---:|---:|---:|---|"]
    for family in FAMILIES:
        row = families[family]
        lines.append(f"| {family} | {row['n_eligible']} | "
                     f"{row['factorial_z_segment_contextual_mean']:.4f} | "
                     f"{row['scratch_matched']['mean']:.4f} | "
                     f"{row['transfer']['mean']:.4f} | "
                     f"{row['transfer_minus_scratch']['mean']:+.4f} | "
                     f"{row['transfer_minus_scratch']['positive_subjects']}/{row['n_eligible']} | "
                     f"{'PASS' if row['clean_gate_pass'] else 'FAIL'} |")
    lines.extend(["", f"Prespecified clean-carrier prerequisite: **{len(passed)}/4** families at mean macro-F1 >=0.55; advancement: **{'YES' if output['clean_prerequisite_pass'] else 'NO'}**.",
                  "The contextual z-segment cell has a different training schedule and is not an isolated pretraining contrast; the matched scratch arm is the appropriate paired comparison.",
                  "Subject-bootstrap intervals in summary.json are descriptive. No confirmatory test, denoising claim, or external-validation claim is made.",
                  "FACED confirmation and reserve recordings were not opened.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
