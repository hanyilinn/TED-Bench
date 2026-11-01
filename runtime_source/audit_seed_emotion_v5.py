#!/usr/bin/env python3
"""Adversarial contract audit for a prepared SEED v5 fold and optional result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np

from utils.prepared_cache_v4 import load_array, sha256_file, sha256_json


PIPELINE_REVISION = "5.0_seed_emotion_subject_group_prepared_cache_v1"
RESULT_SCHEMA_REVISION = "5.1_seed_emotion_prediction_artifacts_utility_v1"


def _read(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _metric_contract(metrics: Dict[str, Any], test_subjects: set[str]) -> None:
    for key in ("accuracy", "balanced_accuracy", "macro_f1", "trial_level"):
        if key not in metrics:
            raise AssertionError(f"Missing task metric: {key}")
    if not 0.0 <= float(metrics["accuracy"]) <= 1.0:
        raise AssertionError("Window accuracy is outside [0, 1]")
    if not 0.0 <= float(metrics["trial_level"]["accuracy"]) <= 1.0:
        raise AssertionError("Trial accuracy is outside [0, 1]")
    if set(metrics.get("subject_level", {})) != test_subjects:
        raise AssertionError("Per-subject metrics do not cover the outer test group")


def _artifact_contract(
    output_dir: Path,
    result: Dict[str, Any],
    evaluation_key: str,
) -> None:
    ref = result.get("prediction_artifacts", {}).get(evaluation_key)
    if not ref:
        raise AssertionError(f"Missing prediction artifact: {evaluation_key}")
    manifest_path = output_dir / ref["manifest_path"]
    if not manifest_path.is_file():
        raise AssertionError(f"Missing prediction artifact manifest: {manifest_path}")
    if sha256_file(manifest_path) != ref["manifest_sha256"]:
        raise AssertionError(f"Prediction artifact manifest hash mismatch: {manifest_path}")
    manifest = _read(manifest_path)
    if (
        manifest.get("status") != "complete"
        or manifest.get("identity_sha256") != ref["identity_sha256"]
        or manifest.get("identity", {}).get("evaluation_key") != evaluation_key
    ):
        raise AssertionError(f"Prediction artifact identity mismatch: {manifest_path}")
    required = {
        "window_uid", "window_y_true", "window_y_pred", "window_probability",
        "trial_uid", "trial_y_true", "trial_y_pred", "trial_probability",
    }
    if set(manifest.get("arrays", {})) != required:
        raise AssertionError(f"Prediction artifact arrays are incomplete: {manifest_path}")
    for record in manifest["arrays"].values():
        load_array(output_dir, record, verify_hash=True)


def _utility_contract(entry: Dict[str, Any], protocol: str) -> None:
    utility = entry.get("utility", {}).get(protocol)
    if not utility:
        raise AssertionError(f"Missing utility metrics for protocol={protocol}")
    for level in ("window_level", "trial_level"):
        if level not in utility:
            raise AssertionError(f"Missing {level} utility metrics for protocol={protocol}")
        if not isinstance(utility[level].get("TUG"), dict):
            raise AssertionError(f"Missing TUG utility map for protocol={protocol}")
        if not isinstance(utility[level].get("CGR"), dict):
            raise AssertionError(f"Missing CGR utility map for protocol={protocol}")


def audit(cache_dir: Path, fold: int, result_path: Path | None) -> Dict[str, Any]:
    root = _read(cache_dir / "manifest.json")
    fold_dir = cache_dir / "folds" / f"fold_{fold}"
    manifest = _read(fold_dir / "manifest.json")
    if manifest.get("pipeline_revision") != PIPELINE_REVISION:
        raise AssertionError("Pipeline revision mismatch")
    registered = root.get("folds", {}).get(f"fold_{fold}")
    if not registered or registered.get("fold_content_sha256") != manifest.get(
        "fold_content_sha256"
    ):
        raise AssertionError("Root-to-fold hash linkage failed")

    plan = manifest["plan"]
    roles = {
        "fit": set(plan["fit_subjects"]),
        "validation": set(plan["validation_subjects"]),
        "test": set(plan["test_subjects"]),
    }
    if len(roles["test"]) != 3 or len(roles["validation"]) != 1:
        raise AssertionError("Expected three test subjects and one validation subject")
    if any(
        roles[left] & roles[right]
        for left, right in (("fit", "validation"), ("fit", "test"), ("validation", "test"))
    ):
        raise AssertionError("Subject leakage across fold roles")

    arrays = manifest["arrays"]
    role_summary: Dict[str, Any] = {}
    loaded = {}
    for role in roles:
        y = load_array(fold_dir, arrays[f"{role}_labels"], verify_hash=True)
        uid = load_array(fold_dir, arrays[f"{role}_trial_uid"], verify_hash=True)
        clean = load_array(fold_dir, arrays[f"{role}_clean"], verify_hash=True)
        if len(clean) != len(y) or len(uid) != len(y) or not np.isfinite(clean).all():
            raise AssertionError(f"Invalid aligned arrays for role={role}")
        uid_text = uid.astype(str)
        subjects = {value.split(":")[2] for value in uid_text}
        if subjects != roles[role]:
            raise AssertionError(f"UID subject set mismatch for role={role}")
        if set(np.unique(y).tolist()) != {0, 1, 2}:
            raise AssertionError(f"Role={role} does not contain all three labels")
        loaded[role] = (y, uid_text, clean)
        values, counts = np.unique(y, return_counts=True)
        role_summary[role] = {
            "subjects": sorted(subjects),
            "n_windows": int(len(y)),
            "n_trials": int(len({value.rsplit(":window", 1)[0] for value in uid_text})),
            "class_counts": dict(zip(map(str, values.tolist()), counts.tolist())),
        }
    uid_sets = {role: set(value[1].tolist()) for role, value in loaded.items()}
    if uid_sets["fit"] & uid_sets["validation"] or uid_sets["fit"] & uid_sets["test"] or uid_sets["validation"] & uid_sets["test"]:
        raise AssertionError("Window UID leakage across fold roles")

    clean_test = loaded["test"][2]
    snr_error = {}
    for noise_type, condition in manifest["test_corruptions"].items():
        residual = load_array(
            fold_dir, condition["base_residual"], verify_hash=True,
        )
        clean_power = np.mean(clean_test.astype(np.float64) ** 2, axis=(1, 2))
        residual_power = np.mean(residual.astype(np.float64) ** 2, axis=(1, 2))
        base_snr = 10.0 * np.log10(clean_power / residual_power)
        error = float(np.max(np.abs(base_snr)))
        if error > 0.05:
            raise AssertionError(
                f"Base residual is not calibrated to 0 dB: {noise_type} error={error}"
            )
        snr_error[noise_type] = error

    report: Dict[str, Any] = {
        "status": "prepared_fold_passed",
        "fold": fold,
        "fold_content_sha256": manifest["fold_content_sha256"],
        "roles": role_summary,
        "max_per_window_base_snr_error_db": snr_error,
    }
    if result_path is not None:
        result = _read(result_path)
        if result.get("status") != "complete":
            raise AssertionError("Result is not complete")
        if result.get("result_schema_revision") != RESULT_SCHEMA_REVISION:
            raise AssertionError("Result schema revision mismatch")
        if result.get("fold_content_sha256") != manifest["fold_content_sha256"]:
            raise AssertionError("Result-to-fold hash linkage failed")
        output_dir = result_path.parent
        test_subjects = roles["test"]
        for classifier in result["classifiers"]:
            clean_entry = result["clean"].get(classifier, {})
            for protocol in ("frozen_clean", "noise_augmented"):
                _metric_contract(clean_entry[protocol], test_subjects)
                _artifact_contract(
                    output_dir, result, f"clean/{classifier}/{protocol}",
                )
            for denoiser in result["denoisers"]:
                _metric_contract(clean_entry["denoiser_aware"][denoiser], test_subjects)
                _artifact_contract(
                    output_dir, result,
                    f"clean/{classifier}/denoiser_aware/{denoiser}",
                )
        expected_conditions = {
            f"{noise}_{float(snr):.1f}dB"
            for noise in manifest["noise_types"] for snr in manifest["snr_levels"]
        }
        if set(result["conditions"]) != expected_conditions:
            raise AssertionError("Result condition grid is incomplete")
        for condition in result["conditions"].values():
            condition_key = (
                f"{condition['noise_type']}_{float(condition['snr_db']):.1f}dB"
            )
            for classifier in result["classifiers"]:
                for protocol in ("frozen_clean", "noise_augmented"):
                    _metric_contract(
                        condition["noisy"][classifier][protocol], test_subjects,
                    )
                    _artifact_contract(
                        output_dir, result,
                        f"condition/{condition_key}/noisy/{classifier}/{protocol}",
                    )
                for denoiser in result["denoisers"]:
                    _metric_contract(
                        condition["noisy"][classifier]["denoiser_aware"][denoiser],
                        test_subjects,
                    )
                    _artifact_contract(
                        output_dir, result,
                        f"condition/{condition_key}/noisy/{classifier}/"
                        f"denoiser_aware/{denoiser}",
                    )
            for denoiser in result["denoisers"]:
                entry = condition["denoisers"][denoiser]
                for classifier in result["classifiers"]:
                    for protocol in ("frozen_clean", "noise_augmented", "denoiser_aware"):
                        _metric_contract(
                            entry["classifiers"][classifier][protocol], test_subjects,
                        )
                        _artifact_contract(
                            output_dir, result,
                            f"condition/{condition_key}/denoised/{denoiser}/"
                            f"{classifier}/{protocol}",
                        )
                        _utility_contract(entry["classifiers"][classifier], protocol)
        report["status"] = "result_passed"
        report["result_identity_sha256"] = result["identity_sha256"]
        report["result_content_summary_sha256"] = sha256_json({
            "clean": result["clean"], "conditions": result["conditions"],
        })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit(args.cache_dir, args.fold, args.result)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, sort_keys=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
