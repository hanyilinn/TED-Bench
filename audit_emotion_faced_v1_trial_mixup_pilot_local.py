#!/usr/bin/env python3
"""Independent manifest-level audit of the fixed FACED mixup pilot."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/trial_mixup_pilot_20260927")
PLAN = Path("emotion_faced_v1_trial_mixup_pilot_amendment_20260927.json")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def macro_f1(labels: list[int], predictions: list[int]) -> float:
    result = []
    for cls in (0, 1):
        tp = sum(y == cls and p == cls for y, p in zip(labels, predictions))
        fp = sum(y != cls and p == cls for y, p in zip(labels, predictions))
        fn = sum(y == cls and p != cls for y, p in zip(labels, predictions))
        result.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(result) / 2


def main() -> None:
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    server = json.loads((ROOT / "server_summary.json").read_text(encoding="utf-8"))
    require(plan["families"] == list(FAMILIES), "family plan")
    require(plan["development_subjects"] == ["sub-000", "sub-001", "sub-041"], "pilot IDs")
    require(plan["confirmation_access"] is False and plan["reserve_access"] is False,
            "plan partition boundary")
    require(server["confirmation_access"] is False and server["reserve_access"] is False,
            "summary partition boundary")
    checks = 4
    result = {"status": "PASS", "families": {}, "participant_rows": []}
    passes = []
    for family in FAMILIES:
        candidate_values, control_values, gains = [], [], []
        for subject in plan["development_subjects"]:
            cpath = ROOT / "models_trial_mixup_pilot_20260927" / family / subject / "summary.json"
            bpath = ROOT / "models_epoch_curve_dev_20260927" / family / subject / "summary.json"
            candidate = json.loads(cpath.read_text(encoding="utf-8"))
            baseline = json.loads(bpath.read_text(encoding="utf-8"))
            require(candidate["status"] == baseline["status"] == "complete", "job status")
            require(candidate["amendment_id"] == plan["amendment_id"], "candidate plan")
            require(candidate["subject"] == baseline["subject"] == subject
                    and candidate["family"] == baseline["family"] == family, "identity")
            require(candidate["cache_sha256"] == baseline["cache_sha256"], "cache parity")
            require(candidate["confirmation_access"] is False
                    and candidate["reserve_access"] is False, "manifest partition boundary")
            labels = candidate["labels"]
            require(labels == baseline["labels"] and len(labels) == 28
                    and set(labels) == {0, 1}, "video labels")
            require(candidate["class_counts"] == [labels.count(0), labels.count(1)]
                    and min(candidate["class_counts"]) >= 4, "eligibility counts")
            cpred = candidate["predictions"]
            bpred = baseline["predictions"]["2"]
            require(len(cpred) == len(bpred) == 28
                    and set(cpred).issubset({0, 1}) and set(bpred).issubset({0, 1}),
                    "prediction geometry")
            require(candidate["hyperparameters"]["epochs"] ==
                    2 * baseline["hyperparameters"]["base_epochs"], "epoch parity")
            require(candidate["hyperparameters"]["mixup_alpha"] == 0.2, "mixup alpha")
            checks += 10
            seen, mix_seeds = set(), set()
            require(len(candidate["folds"]) == len(baseline["folds"]) == 4, "fold count")
            for fold_number, (c, b) in enumerate(zip(candidate["folds"], baseline["folds"])):
                require(c["fold"] == b["fold"] == fold_number, "fold identity")
                require(c["seed"] == b["seed"], "model seed parity")
                train, test = set(c["train_idx"]), set(c["test_idx"])
                require(c["train_idx"] == b["train_idx"] and c["test_idx"] == b["test_idx"],
                        "paired folds")
                require(len(train) == 21 and len(test) == 7 and not train & test
                        and train | test == set(range(28)), "whole-video partition")
                require(not seen & test, "test video reused")
                seen |= test
                require([cpred[i] for i in c["test_idx"]] == c["test_predictions"],
                        "candidate fold predictions")
                require([bpred[i] for i in b["test_idx"]] == b["test_predictions"]["2"],
                        "control fold predictions")
                require(c["mix_count"] == 21 * candidate["hyperparameters"]["epochs"],
                        "mixup trial count")
                mix_seeds.add(c["mix_seed"])
                checks += 8
            require(seen == set(range(28)) and len(mix_seeds) == 4, "fold coverage/seeds")
            cscore, bscore = macro_f1(labels, cpred), macro_f1(labels, bpred)
            require(abs(cscore - candidate["macro_f1"]) < 1e-12, "candidate F1")
            require(abs(bscore - baseline["macro_f1"]["2"]) < 1e-12, "control F1")
            result["participant_rows"].append({"family": family, "subject": subject,
                                               "candidate": cscore, "control": bscore,
                                               "paired_gain": cscore - bscore})
            candidate_values.append(cscore)
            control_values.append(bscore)
            gains.append(cscore - bscore)
            checks += 4
        mean_candidate = float(np.mean(candidate_values))
        mean_control = float(np.mean(control_values))
        mean_gain = float(np.mean(gains))
        positive = sum(gain > 0 for gain in gains)
        passed = mean_candidate >= 0.55 and mean_gain >= 0.03 and positive >= 2
        s = server["families"][family]
        for key, value in (("candidate_mean_macro_f1", mean_candidate),
                           ("control_mean_macro_f1", mean_control),
                           ("mean_paired_gain", mean_gain)):
            require(abs(s[key] - value) < 1e-12, f"server aggregate {family}/{key}")
            checks += 1
        require(s["positive_participants"] == positive and s["pilot_pass"] is passed,
                "server family gate")
        result["families"][family] = {"candidate": mean_candidate,
                                      "control": mean_control, "gain": mean_gain,
                                      "positive_participants": positive, "pilot_pass": passed}
        if passed:
            passes.append(family)
        checks += 1
    require(server["passed_families"] == passes
            and server["pilot_progression_pass"] is (len(passes) >= 3)
            and server["decision"] == "stop_mixup_branch", "fixed stop rule")
    checks += 1
    result["checks"] = checks
    result["passed_families"] = passes
    result["decision"] = "stop_mixup_branch"
    result["manifest_archive_sha256"] = hashlib.sha256(
        (ROOT / "pilot_manifests.tar.gz").read_bytes()).hexdigest()
    result["server_summary_sha256"] = hashlib.sha256(
        (ROOT / "server_summary.json").read_bytes()).hexdigest()
    (ROOT / "LOCAL_AUDIT.json").write_text(json.dumps(result, indent=2) + "\n",
                                           encoding="utf-8")
    print(json.dumps({"status": result["status"], "checks": checks,
                      "passed_families": passes, "decision": result["decision"]}, indent=2))


if __name__ == "__main__":
    main()
