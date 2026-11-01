#!/usr/bin/env python3
"""Validate and summarize the frozen FACED clean epoch-duration development screen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold


AMENDMENT = "emotion_faced_v1_corrected_epoch_curve_dev_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
MULTIPLIERS = ("1", "2", "4")
MASTER_SEED = 20260926


def bootstrap_mean(values: list[float], seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=np.float64)
    samples = x[rng.integers(0, len(x), size=(20000, len(x)))].mean(axis=1)
    return [float(v) for v in np.quantile(samples, [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--amendment", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.amendment.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("amendment_id") != AMENDMENT or plan.get("confirmation_access") is not False
            or schedule.get("amendment_id") != AMENDMENT or schedule.get("confirmation_access") is not False
            or schedule["development_subjects"] != subjects
            or len(schedule["jobs"]) != 80
            or {(j["subject"], j["family"]) for j in schedule["jobs"]}
            != {(s, f) for s in subjects for f in FAMILIES}):
        raise RuntimeError("amendment/allocation/schedule mismatch")

    rows = []
    parity_failures = []
    fold_failures = []
    for family in FAMILIES:
        endpoint = family[0]
        for sid in subjects:
            path = args.model_root / family / sid / "summary.json"
            if not path.exists():
                raise RuntimeError(f"missing scheduled result {family}/{sid}")
            result = json.loads(path.read_text(encoding="utf-8"))
            control_path = args.control_root / "z_segment" / family / sid / "summary.json"
            control = json.loads(control_path.read_text(encoding="utf-8"))
            if (result.get("amendment_id") != AMENDMENT or result.get("family") != family
                    or result.get("subject") != sid or result.get("endpoint") != endpoint
                    or result.get("class_counts") != control.get("class_counts")):
                raise RuntimeError(f"result/control provenance mismatch {family}/{sid}")
            if result["status"] != control["status"]:
                raise RuntimeError(f"eligibility mismatch {family}/{sid}")
            if result["status"] == "ineligible":
                rows.append({"family": family, "subject": sid, "status": "ineligible",
                             "class_counts": result["class_counts"]})
                continue
            if result["status"] != "complete":
                raise RuntimeError(f"nonterminal scheduled result {family}/{sid}")
            labels = np.asarray(result["labels"], dtype=np.int64)
            if labels.shape != (28,) or result["labels"] != control["labels"]:
                raise RuntimeError(f"label mismatch {family}/{sid}")
            fold_predictions = {m: np.full(28, -1, dtype=np.int64) for m in MULTIPLIERS}
            expected = StratifiedKFold(n_splits=4, shuffle=True,
                                       random_state=MASTER_SEED + int(sid.split("-")[1]))
            if len(result["folds"]) != 4:
                raise RuntimeError(f"unexpected number of folds {family}/{sid}")
            for fold, ((train_idx, test_idx), saved) in enumerate(
                    zip(expected.split(np.zeros(28), labels), result["folds"])):
                if (saved["fold"] != fold or saved["train_idx"] != train_idx.tolist()
                        or saved["test_idx"] != test_idx.tolist()
                        or len(saved["train_loss_by_epoch"]) != 4 * plan["base_epochs"][family]
                        or not np.all(np.isfinite(saved["train_loss_by_epoch"]))):
                    fold_failures.append(f"{family}/{sid}/fold{fold}")
                for m in MULTIPLIERS:
                    p = np.asarray(saved["test_predictions"][m], dtype=np.int64)
                    if p.shape != test_idx.shape or np.any(fold_predictions[m][test_idx] >= 0):
                        fold_failures.append(f"{family}/{sid}/fold{fold}/x{m}")
                    else:
                        fold_predictions[m][test_idx] = p
            scores = {}
            for m in MULTIPLIERS:
                predictions = np.asarray(result["predictions"][m], dtype=np.int64)
                if (predictions.shape != (28,) or np.any(fold_predictions[m] < 0)
                        or not np.array_equal(predictions, fold_predictions[m])):
                    fold_failures.append(f"{family}/{sid}/x{m}/coverage")
                score = float(f1_score(labels, predictions, average="macro", zero_division=0))
                if abs(score - result["macro_f1"][m]) > 1e-10:
                    raise RuntimeError(f"score arithmetic mismatch {family}/{sid}/x{m}")
                scores[m] = score
            if (result["predictions"]["1"] != control["predictions"]
                    or abs(scores["1"] - control["macro_f1"]) > 1e-10):
                parity_failures.append(f"{family}/{sid}")
            rows.append({"family": family, "subject": sid, "status": "complete",
                         "class_counts": result["class_counts"], "macro_f1": scores,
                         "delta_2_minus_1": scores["2"] - scores["1"],
                         "delta_4_minus_1": scores["4"] - scores["1"]})
    families = {}
    for index, family in enumerate(FAMILIES):
        relevant = [r for r in rows if r["family"] == family and r["status"] == "complete"]
        expected_n = 18 if family.startswith("V") else 16
        if len(relevant) != expected_n:
            raise RuntimeError(f"eligible count changed for {family}")
        means = {m: float(np.mean([r["macro_f1"][m] for r in relevant])) for m in MULTIPLIERS}
        cis = {m: bootstrap_mean([r["macro_f1"][m] for r in relevant], 20260927 + index * 10 + int(m))
               for m in MULTIPLIERS}
        families[family] = {"n": len(relevant), "means": means,
                            "descriptive_subject_bootstrap_95ci": cis,
                            "paired_mean_delta_2_minus_1": float(np.mean([r["delta_2_minus_1"] for r in relevant])),
                            "paired_mean_delta_4_minus_1": float(np.mean([r["delta_4_minus_1"] for r in relevant]))}
    ranking = sorted(MULTIPLIERS,
                     key=lambda m: (-sum(families[f]["means"][m] >= 0.55 for f in FAMILIES),
                                    -np.mean([families[f]["means"][m] for f in FAMILIES]),
                                    int(m)))
    selected = ranking[0]
    passing = [f for f in FAMILIES if families[f]["means"][selected] >= 0.55]
    valid = not parity_failures and not fold_failures
    advance = valid and len(passing) >= 3
    payload = {"amendment_id": AMENDMENT, "status": "valid" if valid else "invalid",
               "stage": "exploratory FACED development clean-carrier epoch curve",
               "participants": 20, "eligible_subject_family_jobs": 68,
               "ineligible_subject_family_jobs": 12,
               "families": families, "subjects": rows,
               "baseline_parity_failures": parity_failures,
               "fold_validation_failures": fold_failures,
               "selection_ranking": ranking, "selected_common_multiplier": selected,
               "selected_passing_families": passing,
               "advance_to_separately_frozen_denoiser_grid": advance,
               "confirmation_access": False}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED corrected-cache epoch-duration development screen", "",
             f"Technical validation: **{'PASS' if valid else 'FAIL'}**; 1x baseline parity failures: {len(parity_failures)}; fold validation failures: {len(fold_failures)}.",
             "", "| Family | n | 1x | 2x | 4x |", "|---|---:|---:|---:|---:|"]
    for f in FAMILIES:
        d = families[f]
        lines.append(f"| {f} | {d['n']} | {d['means']['1']:.4f} | {d['means']['2']:.4f} | {d['means']['4']:.4f} |")
    lines += ["", f"Predeclared common multiplier: **{selected}x**; clean families >=0.55: **{len(passing)}/4** ({', '.join(passing) if passing else 'none'}).",
              f"Advance to a separately frozen development denoiser grid: **{'YES' if advance else 'NO'}**.", "",
              "This uses the same 20 repeatedly examined development participants. It is neither independent replication nor FACED external confirmation; the 40 confirmation and 30 reserve participants remain unopened. A clean gate alone is not a denoising result.",
              "", "Procedure: [Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065).", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"status": payload["status"], "selected": selected,
                      "passing": passing, "advance": advance,
                      "parity_failures": parity_failures,
                      "fold_failures": fold_failures}, indent=2))
    if not valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
