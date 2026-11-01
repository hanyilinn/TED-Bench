#!/usr/bin/env python3
"""Fixed clean trial-aggregation screen on DEAP A_DC method-gate subjects."""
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
RULES = ("baseline", "median_logit", "mean_probability", "majority_vote")
PREFERENCE = ("median_logit", "mean_probability", "majority_vote")


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def predict(logits: np.ndarray, rule: str) -> np.ndarray:
    if rule == "baseline":
        return logits.mean(axis=1).argmax(axis=1)
    if rule == "median_logit":
        return np.median(logits, axis=1).argmax(axis=1)
    if rule == "mean_probability":
        stable = logits - logits.max(axis=2, keepdims=True)
        exp = np.exp(stable)
        probs = exp / exp.sum(axis=2, keepdims=True)
        return probs.mean(axis=1).argmax(axis=1)
    if rule == "majority_vote":
        votes = logits.argmax(axis=2)
        return (votes.sum(axis=1) >= 8).astype(np.int64)
    raise ValueError(rule)


def subject_result(base, gate, mix, args, subject: int, device):
    raw, labels = base.load_subject(args.source_root, "A", subject)
    clean = base.clean_filter(raw)
    bundle = gate.load_bundle(base, mix, args.source_root, args.model_root,
                              "A_DC", subject, device)
    out_logits = np.full((40, 15, 2), np.nan, dtype=np.float32)
    counts = np.zeros(40, dtype=np.int8)
    for test_idx, model in bundle:
        fold_logits = base.logits_for_trials(model, clean[test_idx], device)
        if fold_logits.shape != (len(test_idx), 15, 2):
            raise RuntimeError(f"unexpected logits shape: sub{subject}")
        out_logits[test_idx] = fold_logits
        counts[test_idx] += 1
    if not np.array_equal(counts, np.ones(40, dtype=np.int8)):
        raise RuntimeError(f"non-OOF prediction allocation: sub{subject}")
    if not np.isfinite(out_logits).all():
        raise RuntimeError(f"nonfinite logits: sub{subject}")
    scores = {rule: float(f1_score(labels, predict(out_logits, rule),
                                   average="macro", zero_division=0))
              for rule in RULES}
    original = json.loads((args.model_root / "eval_manifests" /
                           f"sub{subject:02d}.json").read_text())
    if original["status"] != "complete":
        raise RuntimeError(f"incomplete original: sub{subject}")
    expected = float(original["clean"]["A_DC"]["macro_f1"])
    if abs(scores["baseline"] - expected) > 1e-12:
        raise RuntimeError(f"baseline parity failure: sub{subject}: "
                           f"{scores['baseline']} != {expected}")
    return {"subject": subject, "scores": scores, "baseline_parity": True,
            "n_trials": 40, "n_segments_per_trial": 15,
            "n_oof_folds": len(bundle)}


def analyze(rows):
    baseline = np.array([r["scores"]["baseline"] for r in rows])
    summary = {}
    for rule in RULES:
        vals = np.array([r["scores"][rule] for r in rows])
        delta = vals - baseline
        advance = bool(rule != "baseline" and vals.mean() >= .55 and
                       delta.mean() >= .015 and np.sum(delta > 1e-12) >= 6)
        summary[rule] = {"mean_clean_macro_f1": float(vals.mean()),
                         "mean_delta_vs_baseline": float(delta.mean()),
                         "improved_subjects": int(np.sum(delta > 1e-12)),
                         "advanced_clean_screen": advance}
    qualified = [r for r in PREFERENCE if summary[r]["advanced_clean_screen"]]
    qualified.sort(key=lambda r: (-summary[r]["mean_delta_vs_baseline"],
                                  -summary[r]["improved_subjects"],
                                  PREFERENCE.index(r)))
    return summary, qualified[0] if qualified else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--base-code", type=Path, required=True)
    p.add_argument("--gate-code", type=Path, required=True)
    p.add_argument("--mix-code", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--subject", type=int, choices=SUBJECTS)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.subject is not None:
        base = load_module("deap_v8_base", args.base_code)
        mix = load_module("deap_v8_mix", args.mix_code)
        gate = load_module("deap_v8_gate", args.gate_code)
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        row = subject_result(base, gate, mix, args, args.subject, device)
        (args.out / f"sub{args.subject:02d}.json").write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(row))
        return
    rows = []
    for subject in SUBJECTS:
        path = args.out / f"sub{subject:02d}.json"
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    summary, selected = analyze(rows)
    payload = {"plan_id": "emotion_deap_v8_a_dc_pooling_screen_20260927",
               "subjects": list(SUBJECTS), "n_subjects": len(rows),
               "summary": summary, "selected_for_noisy_analysis": selected,
               "independent_confirmation": False, "subject_rows": rows}
    (args.out / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# DEAP A×DeepConvNet fixed pooling clean screen", "",
             "Exploratory only: all eight subjects were previously used in method development.",
             "Original model weights and preprocessing were unchanged; baseline parity is exact for each subject.", "",
             "| Aggregation | Mean clean macro-F1 | Δ vs baseline | Improved subjects | Advance |",
             "|---|---:|---:|---:|:---:|"]
    for rule in RULES:
        s = summary[rule]
        lines.append(f"| {rule} | {s['mean_clean_macro_f1']:.4f} | "
                     f"{s['mean_delta_vs_baseline']:+.4f} | "
                     f"{s['improved_subjects']}/8 | "
                     f"{'YES' if s['advanced_clean_screen'] else 'NO'} |")
    lines += ["", f"Selected for further noisy analysis: {selected or 'none'}.",
              "No new independent DEAP confirmation claim is possible from this screen.", ""]
    (args.out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
