#!/usr/bin/env python3
"""Fixed three-snapshot vote over completed FACED development predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


PLAN_ID = "emotion_faced_v1_epoch_vote_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
SNAPSHOTS = ("1", "2", "4")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(f1_score(labels, predictions, labels=[0, 1], average="macro", zero_division=0))


def ci(values: list[float], seed: int) -> list[float]:
    x = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(20000, len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("families") != list(FAMILIES) or len(subjects) != 20
            or len(set(subjects)) != 20):
        raise RuntimeError("plan or development allocation mismatch")

    rows = []
    for family in FAMILIES:
        for subject in subjects:
            path = args.model_root / family / subject / "summary.json"
            control_path = args.control_root / "z_segment" / family / subject / "summary.json"
            result = json.loads(path.read_text(encoding="utf-8"))
            control = json.loads(control_path.read_text(encoding="utf-8"))
            if (result.get("amendment_id") != plan["input_amendment"]
                    or result.get("family") != family or result.get("subject") != subject
                    or result.get("status") != control.get("status")
                    or result.get("class_counts") != control.get("class_counts")):
                raise RuntimeError(f"provenance/status mismatch: {family}/{subject}")
            if result["status"] == "ineligible":
                rows.append({"family": family, "subject": subject, "status": "ineligible"})
                continue
            if result["status"] != "complete":
                raise RuntimeError(f"nonterminal result: {family}/{subject}")
            labels = np.asarray(result["labels"], dtype=np.int64)
            if (labels.shape != (28,) or not set(labels.tolist()) <= {0, 1}
                    or labels.tolist() != control["labels"] or len(result["folds"]) != 4):
                raise RuntimeError(f"label/fold mismatch: {family}/{subject}")
            coverage = {m: np.full(28, -1, dtype=np.int64) for m in SNAPSHOTS}
            for fold in result["folds"]:
                test_idx = np.asarray(fold["test_idx"], dtype=np.int64)
                train_idx = np.asarray(fold["train_idx"], dtype=np.int64)
                if (len(set(test_idx.tolist())) != len(test_idx) or len(test_idx) != 7
                        or len(train_idx) != 21 or set(test_idx.tolist()) & set(train_idx.tolist())
                        or sorted(test_idx.tolist() + train_idx.tolist()) != list(range(28))):
                    raise RuntimeError(f"invalid whole-trial split: {family}/{subject}")
                for multiplier in SNAPSHOTS:
                    fold_pred = np.asarray(fold["test_predictions"][multiplier], dtype=np.int64)
                    if (fold_pred.shape != test_idx.shape or np.any(coverage[multiplier][test_idx] >= 0)
                            or not set(fold_pred.tolist()) <= {0, 1}):
                        raise RuntimeError(f"invalid predictions: {family}/{subject}/{multiplier}")
                    coverage[multiplier][test_idx] = fold_pred
            for multiplier in SNAPSHOTS:
                stored = np.asarray(result["predictions"][multiplier], dtype=np.int64)
                if (stored.shape != (28,) or np.any(coverage[multiplier] < 0)
                        or not np.array_equal(coverage[multiplier], stored)
                        or abs(macro_f1(labels, stored) - result["macro_f1"][multiplier]) > 1e-10):
                    raise RuntimeError(f"coverage/score mismatch: {family}/{subject}/{multiplier}")
            if (result["predictions"]["1"] != control["predictions"]
                    or abs(result["macro_f1"]["1"] - control["macro_f1"]) > 1e-10):
                raise RuntimeError(f"1x control parity failed: {family}/{subject}")
            vote = (sum(coverage[m] for m in SNAPSHOTS) >= 2).astype(np.int64)
            score_vote = macro_f1(labels, vote)
            score_4x = macro_f1(labels, coverage["4"])
            rows.append({"family": family, "subject": subject, "status": "complete",
                         "labels": labels.tolist(), "vote_predictions": vote.tolist(),
                         "snapshot_predictions": {m: coverage[m].tolist() for m in SNAPSHOTS},
                         "vote_macro_f1": score_vote, "snapshot_4x_macro_f1": score_4x,
                         "paired_delta_vote_minus_4x": score_vote - score_4x})

    families = {}
    for family_index, family in enumerate(FAMILIES):
        items = [r for r in rows if r["family"] == family and r["status"] == "complete"]
        expected = 18 if family.startswith("V") else 16
        if len(items) != expected:
            raise RuntimeError(f"eligibility changed: {family}")
        votes = [r["vote_macro_f1"] for r in items]
        controls = [r["snapshot_4x_macro_f1"] for r in items]
        deltas = [r["paired_delta_vote_minus_4x"] for r in items]
        families[family] = {
            "n": len(items),
            "vote_mean_macro_f1": float(np.mean(votes)),
            "snapshot_4x_mean_macro_f1": float(np.mean(controls)),
            "paired_mean_delta": float(np.mean(deltas)),
            "paired_positive_subjects": int(sum(d > 1e-12 for d in deltas)),
            "vote_descriptive_subject_bootstrap_95ci": ci(votes, 20260927 + family_index * 2),
            "delta_descriptive_subject_bootstrap_95ci": ci(deltas, 20260928 + family_index * 2),
            "clean_gate_pass": bool(np.mean(votes) >= 0.55),
        }
    passing = [family for family in FAMILIES if families[family]["clean_gate_pass"]]
    payload = {
        "plan_id": PLAN_ID,
        "status": "complete_development_only",
        "source_sha256": {"plan": sha256(args.plan), "allocation": sha256(args.allocation)},
        "n_scheduled_jobs": len(rows),
        "n_complete_jobs": sum(r["status"] == "complete" for r in rows),
        "n_ineligible_jobs": sum(r["status"] == "ineligible" for r in rows),
        "families": families,
        "subjects": rows,
        "passing_families": passing,
        "advance_to_separately_frozen_development_denoising_grid": len(passing) >= 3,
        "confirmation_access": False,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED fixed-snapshot-vote development screen", "",
             "Three pre-existing epoch snapshots (1x, 2x, 4x) were combined by",
             "binary majority vote at each held-out video trial. This read existing",
             "predictions only; it retrained no model and accessed no FACED confirmation data.", "",
             "| Family | Eligible subjects | Selected 4x | Fixed vote | Paired vote−4x | Clean ≥0.55 |",
             "|---|---:|---:|---:|---:|:---:|"]
    for family in FAMILIES:
        f = families[family]
        lines.append(f"| {family} | {f['n']} | {f['snapshot_4x_mean_macro_f1']:.4f} | "
                     f"{f['vote_mean_macro_f1']:.4f} | {f['paired_mean_delta']:+.4f} | "
                     f"{'yes' if f['clean_gate_pass'] else 'no'} |")
    lines += ["", f"The unchanged ≥3/4 clean-carrier prerequisite: **{'PASS' if len(passing) >= 3 else 'FAIL'} ({len(passing)}/4)**.",
              "No artifact/SNR/denoiser grid or confirmation access is justified by a failed prerequisite.",
              "This is exploratory reuse of repeatedly examined development participants, not independent replication.", "",
              "Design unit and repeated-measure separation follow [Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065).", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "passing": passing,
                      "advance": payload["advance_to_separately_frozen_development_denoising_grid"],
                      "eligible_jobs": payload["n_complete_jobs"]}, indent=2))


if __name__ == "__main__":
    main()
