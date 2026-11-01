#!/usr/bin/env python3
"""Cross-subject threshold calibration on frozen DEAP A_DC checkpoint logits."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score


SUBJECTS = (1, 5, 9, 13, 17, 21, 25, 29)
THRESHOLDS = (.35, .40, .45, .50, .55, .60, .65)


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def macro_f1(labels, probs, threshold):
    return float(f1_score(labels, (probs > threshold).astype(np.int64),
                          average="macro", zero_division=0))


def extract_subject(base, mix, gate, args, subject, device):
    raw, labels = base.load_subject(args.source_root, "A", subject)
    clean = base.clean_filter(raw)
    bundle = gate.load_bundle(base, mix, args.source_root, args.model_root,
                              "A_DC", subject, device)
    logits = np.full((40, 15, 2), np.nan, dtype=np.float32)
    counts = np.zeros(40, dtype=np.int8)
    for test_idx, model in bundle:
        block = base.logits_for_trials(model, clean[test_idx], device)
        if block.shape != (len(test_idx), 15, 2):
            raise RuntimeError(f"bad logits shape: sub{subject}")
        logits[test_idx] = block
        counts[test_idx] += 1
    if not np.array_equal(counts, np.ones(40, dtype=np.int8)):
        raise RuntimeError(f"non-OOF test allocation: sub{subject}")
    if not np.isfinite(logits).all():
        raise RuntimeError(f"nonfinite logits: sub{subject}")
    mean_logits = logits.mean(axis=1).astype(np.float64)
    difference = mean_logits[:, 1] - mean_logits[:, 0]
    probs = 1.0 / (1.0 + np.exp(-np.clip(difference, -80, 80)))
    original = json.loads((args.model_root / "eval_manifests" /
                           f"sub{subject:02d}.json").read_text())
    if original["status"] != "complete":
        raise RuntimeError(f"original method-gate manifest incomplete: sub{subject}")
    reference = float(original["clean"]["A_DC"]["macro_f1"])
    base_pred = mean_logits.argmax(axis=1)
    baseline = float(f1_score(labels, base_pred, average="macro", zero_division=0))
    if abs(baseline - reference) > 1e-12 or not np.array_equal(
            base_pred, (probs > .5).astype(np.int64)):
        raise RuntimeError(f"baseline parity failure: sub{subject}")
    return {"subject": subject, "labels": labels.astype(int).tolist(),
            "positive_probabilities": probs.tolist(), "baseline_macro_f1": baseline,
            "reference_macro_f1": reference, "n_oof_trials": 40,
            "n_segments_per_trial": 15, "n_folds": 5}


def choose_threshold(rows):
    scores = {str(t): float(np.mean([
        macro_f1(np.asarray(row["labels"]),
                 np.asarray(row["positive_probabilities"]), t)
        for row in rows])) for t in THRESHOLDS}
    selected = min(THRESHOLDS,
                   key=lambda t: (-scores[str(t)], abs(t - .5), t))
    return selected, scores


def analyze(rows):
    target_results = []
    for target in rows:
        training = [r for r in rows if r["subject"] != target["subject"]]
        threshold, training_scores = choose_threshold(training)
        test_score = macro_f1(np.asarray(target["labels"]),
                              np.asarray(target["positive_probabilities"]),
                              threshold)
        target_results.append({
            "subject": target["subject"], "threshold_from_other_seven": threshold,
            "baseline_macro_f1": target["baseline_macro_f1"],
            "calibrated_macro_f1": test_score,
            "paired_delta": test_score - target["baseline_macro_f1"],
            "training_mean_scores": training_scores,
        })
    calibrated = np.array([r["calibrated_macro_f1"] for r in target_results])
    deltas = np.array([r["paired_delta"] for r in target_results])
    improved = int(np.sum(deltas > 1e-12))
    screen = bool(calibrated.mean() >= .55 and deltas.mean() >= .015 and improved >= 6)
    deployment_threshold, all_scores = choose_threshold(rows)
    return {
        "plan_id": "emotion_deap_v9_a_dc_loso_calibration_20260927",
        "subjects": list(SUBJECTS), "n_subjects": len(rows),
        "baseline_mean_clean_macro_f1": float(np.mean(
            [r["baseline_macro_f1"] for r in target_results])),
        "loso_calibrated_mean_clean_macro_f1": float(calibrated.mean()),
        "loso_mean_delta": float(deltas.mean()),
        "improved_subjects": improved,
        "clean_screen_pass": screen,
        "deployment_threshold_from_all_eight": deployment_threshold,
        "all_eight_training_mean_scores": all_scores,
        "target_results": target_results,
        "independent_confirmation": False,
        "advance_to_noisy_analysis": screen,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--gate-code", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subject", type=int, choices=SUBJECTS)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.subject is not None:
        base = load_module("deap_v9_base", args.base_code)
        mix = load_module("deap_v9_mix", args.mix_code)
        gate = load_module("deap_v9_gate", args.gate_code)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        row = extract_subject(base, mix, gate, args, args.subject, device)
        (args.out / f"sub{args.subject:02d}.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8")
        print(f"sub{args.subject} parity={row['baseline_macro_f1']:.6f}")
        return
    rows = [json.loads((args.out / f"sub{s:02d}.json").read_text())
            for s in SUBJECTS]
    if [r["subject"] for r in rows] != list(SUBJECTS):
        raise RuntimeError("subject order mismatch")
    result = analyze(rows)
    (args.out / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8")
    lines = ["# DEAP A×DeepConvNet leave-one-subject-out threshold screen", "",
             "Exploratory: the eight method-gate subjects were previously examined.",
             "Threshold for each target subject was selected only from the other seven;"
             " 40 held-out video trials per subject were scored once.", "",
             "| Baseline mean | Calibrated mean | Paired Δ | Improved subjects | Clean screen |",
             "|---:|---:|---:|---:|:---:|",
             f"| {result['baseline_mean_clean_macro_f1']:.4f} | "
             f"{result['loso_calibrated_mean_clean_macro_f1']:.4f} | "
             f"{result['loso_mean_delta']:+.4f} | "
             f"{result['improved_subjects']}/8 | "
             f"{'PASS' if result['clean_screen_pass'] else 'FAIL'} |", "",
             f"All-development deployment threshold: "
             f"{result['deployment_threshold_from_all_eight']:.2f} (not externally tested).",
             f"Advance to noisy/denoised analysis: "
             f"{'YES' if result['advance_to_noisy_analysis'] else 'NO'}.",
             "DEAP v3 independent confirmation remains unchanged.", "",
             "Design procedure: Kassis et al., Scientific Agent Skills "
             "(arXiv:2609.00065, current v2 checked 2026-09-27); "
             "used for subject-level replication and fixed sequential progression, "
             "not as scientific validation of this outcome.", ""]
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
