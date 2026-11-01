#!/usr/bin/env python3
"""Reconstruct FACED held-out trial probabilities from saved development weights."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model
from run_emotion_faced_v1_factorial_clean_dev import infer


PILOT_ID = "emotion_faced_v1_checkpoint_probability_pilot_20260927"
EPOCH_ID = "emotion_faced_v1_corrected_epoch_curve_dev_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subject = plan["pilot_subject"]
    family = plan["pilot_family"]
    fold_index = plan["pilot_fold"]
    if (plan.get("plan_id") != PILOT_ID or plan.get("confirmation_access") is not False
            or plan.get("source_data_read_only") is not True
            or plan.get("device") != "cpu" or plan.get("multipliers") != [1, 2, 4]
            or subject not in allocation["development_subjects"]
            or family not in FAMILIES):
        raise RuntimeError("pilot plan/allocation mismatch")
    endpoint, decoder, _ = FAMILIES[family]
    manifest_path = args.cache_root / f"{subject}.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
            or manifest.get("status") != "complete"
            or manifest.get("edge_quality_gate_pass") is not True):
        raise RuntimeError("corrected development cache failed provenance/quality")
    summary_path = args.model_root / family / subject / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if (summary.get("amendment_id") != EPOCH_ID or summary.get("status") != "complete"
            or summary.get("cache_sha256") != manifest["cache_sha256"]
            or summary.get("subject") != subject or summary.get("family") != family
            or summary.get("endpoint") != endpoint or len(summary["folds"]) != 4):
        raise RuntimeError("epoch summary/cache mismatch")
    with np.load(args.cache_root / f"{subject}.npz", allow_pickle=False) as cache:
        clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
    if clean.shape != (28, 8, 30, 512) or not np.isfinite(clean).all():
        raise RuntimeError("unexpected corrected-cache signal geometry")
    fold = summary["folds"][fold_index]
    test_idx = np.asarray(fold["test_idx"], dtype=np.int64)
    if (fold["fold"] != fold_index or len(test_idx) != 7
            or len(set(test_idx.tolist())) != 7):
        raise RuntimeError("invalid frozen test fold")
    results = {}
    for multiplier in plan["multipliers"]:
        path = args.model_root / family / subject / f"fold{fold_index}_x{multiplier}.pt"
        checkpoint = torch.load(path, map_location="cpu")
        if (checkpoint.get("amendment_id") != EPOCH_ID
                or checkpoint.get("family") != family
                or checkpoint.get("subject") != subject
                or checkpoint.get("fold") != fold_index
                or checkpoint.get("multiplier") != multiplier
                or checkpoint.get("test_idx") != test_idx.tolist()
                or checkpoint.get("cache_sha256") != manifest["cache_sha256"]):
            raise RuntimeError(f"checkpoint provenance mismatch: x{multiplier}")
        model = make_model(args.source_root, decoder).to(torch.device("cpu"))
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        logits = infer(model, clean[test_idx], "z", None, torch.device("cpu")).mean(axis=1)
        if logits.shape != (7, 2) or not np.isfinite(logits).all():
            raise RuntimeError(f"invalid logits: x{multiplier}")
        probabilities = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        predictions = logits.argmax(axis=1).tolist()
        if (predictions != checkpoint["test_predictions"]
                or predictions != fold["test_predictions"][str(multiplier)]
                or predictions != np.asarray(summary["predictions"][str(multiplier)])[test_idx].tolist()
                or not np.isfinite(probabilities).all()):
            raise RuntimeError(f"saved prediction parity failed: x{multiplier}")
        results[str(multiplier)] = {"checkpoint_sha256": sha256(path),
                                    "probability_positive": probabilities[:, 1].tolist(),
                                    "predictions": predictions,
                                    "parity_pass": True}
    output = {"plan_id": PILOT_ID, "status": "technical_parity_pass",
              "subject": subject, "family": family, "fold": fold_index,
              "test_idx": test_idx.tolist(), "cache_sha256": manifest["cache_sha256"],
              "summary_sha256": sha256(summary_path), "results": results,
              "confirmation_access": False}
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / "pilot.json"
    target.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": output["status"], "snapshots": list(results),
                      "test_trials": len(test_idx)}, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
