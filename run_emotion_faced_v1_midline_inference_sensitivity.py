#!/usr/bin/env python3
"""Frozen-checkpoint inference sensitivity to FACED midline interpolation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score


PLAN_ID = "emotion_faced_v1_midline_inference_sensitivity_20260927"
FAMILIES = {"V_TS": ("V", "TSception"), "A_TS": ("A", "TSception"),
            "V_DC": ("V", "DeepConvNet"), "A_DC": ("A", "DeepConvNet")}
SUBJECTS = ("sub-000", "sub-001", "sub-041")
CHANNELS = ("Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2",
            "FC5", "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2",
            "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3",
            "PO4", "Oz", "O1", "O2")
MIDLINE = {"Fz": ("F3", "F4"), "Cz": ("C3", "C4"),
           "Pz": ("P3", "P4"), "Oz": ("O1", "O2")}
CONDITIONS = ("original", "rereference_only", "synthetic_midline")


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def reref(x):
    return (x - x.mean(axis=2, keepdims=True)).astype(np.float32)


def transform(x, condition):
    if condition == "original":
        return x
    if condition == "rereference_only":
        return reref(x)
    if condition == "synthetic_midline":
        out = x.copy()
        for name, (a, b) in MIDLINE.items():
            out[:, :, CHANNELS.index(name), :] = .5 * (
                x[:, :, CHANNELS.index(a), :] + x[:, :, CHANNELS.index(b), :])
        return reref(out)
    raise ValueError(condition)


def load_subject(args, sid, endpoint):
    path = args.cache_root / f"{sid}.npz"
    meta = json.loads((args.cache_root / f"{sid}.json").read_text(encoding="utf-8"))
    if (meta.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or meta.get("status") != "complete"
            or meta.get("edge_quality_gate_pass") is not True
            or meta.get("window_mode") != "late32"
            or meta.get("same_labels_ratings_video_order_and_source_samples") is not True):
        raise RuntimeError(f"incorrect target cache provenance: {sid}")
    with np.load(path, allow_pickle=False) as data:
        x = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        labels = np.asarray(data[f"labels_{endpoint}"], dtype=np.int64)
        channels = tuple(str(ch) for ch in data["channels"])
    if (x.shape != (28, 8, 30, 512) or labels.shape != (28,)
            or channels != CHANNELS or sha256(path) != meta["cache_sha256"]):
        raise RuntimeError(f"target cache mismatch: {sid}")
    return x, labels, meta["cache_sha256"]


def validate(args):
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    if (plan.get("id") != PLAN_ID or plan.get("subjects") != list(SUBJECTS)
            or plan.get("families") != list(FAMILIES)
            or len(set(allocation["development_subjects"])) != 20
            or not set(SUBJECTS) <= set(allocation["development_subjects"])):
        raise RuntimeError("plan or development allocation mismatch")
    return sha256(args.plan)


def run_subject(args, plan_sha):
    sid, family = args.subject, args.family
    endpoint, decoder = FAMILIES[family]
    x, labels, cache_sha = load_subject(args, sid, endpoint)
    archived = json.loads((args.model_root / family / sid / "summary.json")
                          .read_text(encoding="utf-8"))
    if (archived["status"] != "complete" or archived["target_cache_sha256"] != cache_sha
            or archived["family"] != family or archived["subject"] != sid
            or archived["labels"] != labels.tolist()):
        raise RuntimeError("archived checkpoint/target mismatch")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.decoder_code.parent))
    import run_emotion_faced_v1_decoder_pilot as decoder_module
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    predictions = {condition: np.full(28, -1, dtype=np.int64)
                   for condition in CONDITIONS}
    folds = []
    for fold in range(4):
        path = args.model_root / family / sid / f"fold{fold}.pt"
        cp = torch.load(path, map_location="cpu", weights_only=False)
        if (cp["amendment_id"] != archived["amendment_id"]
                or cp["family"] != family or cp["subject"] != sid
                or cp["target_cache_sha256"] != cache_sha):
            raise RuntimeError("fold checkpoint provenance mismatch")
        fold_record = cp["fold_record"]
        test = np.asarray(fold_record["target_test_idx"], dtype=np.int64)
        if (len(test) != 7 or np.any(test < 0) or np.any(test >= 28)
                or [int(labels[i]) for i in test] != fold_record["target_test_labels"]):
            raise RuntimeError("fold test geometry/labels mismatch")
        model = decoder_module.make_model(args.source_root, decoder).to(device)
        model.load_state_dict(cp["scratch_state_dict"])
        model.eval()
        out = {}
        for condition in CONDITIONS:
            logits = decoder_module.predict(model, transform(x[test], condition), device)
            pred = logits.mean(axis=1).argmax(axis=1).astype(np.int64)
            if np.any(predictions[condition][test] >= 0):
                raise RuntimeError("duplicate held-out video prediction")
            predictions[condition][test] = pred
            out[condition] = pred.tolist()
        folds.append({"fold": fold, "test_idx": test.tolist(),
                      "test_labels": labels[test].tolist(),
                      "condition_predictions": out,
                      "checkpoint_sha256": sha256(path)})
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if any(np.any(pred < 0) for pred in predictions.values()):
        raise RuntimeError("incomplete held-out prediction coverage")
    if (predictions["original"].tolist() != archived["scratch_predictions"]
            or abs(float(f1_score(labels, predictions["original"],
                                  average="macro", zero_division=0))
                   - float(archived["scratch_macro_f1"])) > 1e-12):
        raise RuntimeError("original 30-channel baseline parity failed")
    scores = {condition: {
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "predicted_positive": int(pred.sum()),
        "switches_vs_original": int(np.sum(pred != predictions["original"])),
    } for condition, pred in predictions.items()}
    row = {"plan_id": PLAN_ID, "plan_sha256": plan_sha,
           "status": "complete", "subject": sid, "family": family,
           "target_cache_sha256": cache_sha, "labels": labels.tolist(),
           "scores": scores,
           "predictions": {k: v.tolist() for k, v in predictions.items()},
           "folds": folds, "baseline_parity": True,
           "confirmation_access": False}
    target = args.output_root / family / sid / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    print(f"[midline] {family}/{sid} original={scores['original']['macro_f1']:.4f} "
          f"synthetic={scores['synthetic_midline']['macro_f1']:.4f}", flush=True)


def analyze(args, plan_sha):
    families = {}
    for family in FAMILIES:
        rows = []
        for sid in SUBJECTS:
            row = json.loads((args.output_root / family / sid / "summary.json")
                             .read_text(encoding="utf-8"))
            if (row.get("status") != "complete" or row.get("plan_sha256") != plan_sha
                    or row.get("subject") != sid or row.get("family") != family
                    or row.get("baseline_parity") is not True):
                raise RuntimeError("incomplete/mismatched sensitivity row")
            rows.append(row)
        families[family] = {
            condition: {
                "mean_subject_macro_f1": float(np.mean([
                    row["scores"][condition]["macro_f1"] for row in rows])),
                "total_prediction_switches_vs_original": int(sum(
                    row["scores"][condition]["switches_vs_original"] for row in rows)),
                "subject_rows": {row["subject"]: row["scores"][condition]
                                 for row in rows},
            } for condition in CONDITIONS}
    payload = {"plan_id": PLAN_ID, "plan_sha256": plan_sha,
               "subjects": list(SUBJECTS), "families": families,
               "status": "post_hoc_development_sensitivity",
               "independent_confirmation": False}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# Frozen FACED 30-channel midline-inference sensitivity", "",
             "Existing target-only scratch weights and held-out-video folds; three previously examined development participants; no retraining.",
             "Original predictions reproduce each archived 30-channel scratch result exactly.", "",
             "| Family | Original F1 | Rereference-only F1 / switches | Synthetic-midline F1 / switches |",
             "|---|---:|---:|---:|"]
    for family, row in families.items():
        orig = row["original"]
        ref = row["rereference_only"]
        syn = row["synthetic_midline"]
        lines.append(f"| {family} | {orig['mean_subject_macro_f1']:.4f} | "
                     f"{ref['mean_subject_macro_f1']:.4f} / "
                     f"{ref['total_prediction_switches_vs_original']} | "
                     f"{syn['mean_subject_macro_f1']:.4f} / "
                     f"{syn['total_prediction_switches_vs_original']} |")
    lines += ["", "These perturbations diagnose sensitivity of already trained models to test-input shift. They cannot establish a causal training-montage benefit, external generalization or denoising recovery.",
              "FACED confirmation/reserve stay unopened; all prior progression failures stand.", "",
              "Procedure reference: Kassis et al., *Scientific Agent Skills*, arXiv:2609.00065 (current v2 checked 2026-09-27); used to separate observation from mechanism, not as validation of an outcome.", ""]
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("subject", "analyze"), required=True)
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--model-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--decoder-code", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=SUBJECTS)
    p.add_argument("--family", choices=tuple(FAMILIES))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    torch.set_num_threads(1)
    plan_sha = validate(args)
    if args.stage == "subject":
        if args.subject is None or args.family is None:
            raise RuntimeError("subject and family required")
        run_subject(args, plan_sha)
    else:
        analyze(args, plan_sha)


if __name__ == "__main__":
    main()
