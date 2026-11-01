#!/usr/bin/env python3
"""Extract parity-checked held-out FACED channel-norm video probabilities."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model
from run_emotion_faced_v1_channel_fold_norm_dev import AMENDMENT, infer


PLAN_ID = "emotion_faced_v1_channel_norm_loso_threshold_dev_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--allocation", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--family", choices=tuple(FAMILIES), required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    allocation = json.loads(args.allocation.read_text(encoding="utf-8"))
    subjects = allocation["development_subjects"]
    if (plan.get("plan_id") != PLAN_ID or plan.get("confirmation_access") is not False
            or plan.get("reserve_access") is not False
            or plan.get("source_data_read_only") is not True
            or plan.get("snapshot_multiplier") != 2
            or plan.get("families") != list(FAMILIES)
            or len(subjects) != 20 or len(set(subjects)) != 20):
        raise RuntimeError("plan/allocation mismatch")
    endpoint, decoder, _ = FAMILIES[args.family]
    for subject in subjects:
        cache_manifest = json.loads((args.cache_root / f"{subject}.json").read_text(encoding="utf-8"))
        summary_path = args.model_root / args.family / subject / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (cache_manifest.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
                or cache_manifest.get("status") != "complete"
                or cache_manifest.get("edge_quality_gate_pass") is not True
                or summary.get("amendment_id") != AMENDMENT
                or summary.get("subject") != subject or summary.get("family") != args.family
                or summary.get("endpoint") != endpoint
                or summary.get("cache_sha256") != cache_manifest["cache_sha256"]):
            raise RuntimeError(f"cache/summary provenance failed: {args.family}/{subject}")
        target = args.output_root / args.family / f"{subject}.json"
        base = {"plan_id": PLAN_ID, "family": args.family, "subject": subject,
                "endpoint": endpoint, "status": summary["status"],
                "cache_sha256": cache_manifest["cache_sha256"],
                "summary_sha256": sha256(summary_path),
                "class_counts": summary["class_counts"],
                "confirmation_access": False, "reserve_access": False}
        if summary["status"] == "ineligible":
            save(target, {**base, "reason": summary["reason"]})
            continue
        if summary["status"] != "complete" or len(summary["folds"]) != 4:
            raise RuntimeError(f"nonterminal eligible result: {args.family}/{subject}")
        with np.load(args.cache_root / f"{subject}.npz", allow_pickle=False) as cache:
            clean = np.asarray(cache["clean_segments_uv"], dtype=np.float32)
        if clean.shape != (28, 8, 30, 512) or not np.isfinite(clean).all():
            raise RuntimeError(f"invalid cache signal: {subject}")
        probabilities = np.full(28, np.nan, dtype=np.float64)
        reconstructed = np.full(28, -1, dtype=np.int64)
        checkpoints = []
        for fold_index, fold in enumerate(summary["folds"]):
            test_idx = np.asarray(fold["test_idx"], dtype=np.int64)
            path = args.model_root / args.family / subject / f"fold{fold_index}.pt"
            checkpoint = torch.load(path, map_location="cpu")
            if (fold["fold"] != fold_index or len(test_idx) != 7
                    or checkpoint.get("amendment_id") != AMENDMENT
                    or checkpoint.get("family") != args.family
                    or checkpoint.get("subject") != subject
                    or checkpoint.get("fold") != fold_index
                    or checkpoint.get("test_idx") != test_idx.tolist()
                    or checkpoint.get("train_idx") != fold["train_idx"]
                    or checkpoint.get("cache_sha256") != cache_manifest["cache_sha256"]
                    or np.any(np.isfinite(probabilities[test_idx]))):
                raise RuntimeError(f"checkpoint/fold mismatch: {args.family}/{subject}/{fold_index}")
            mean = np.asarray(checkpoint["channel_mean_uv"], dtype=np.float32).reshape(1, 1, 30, 1)
            std = np.asarray(checkpoint["channel_std_uv"], dtype=np.float32).reshape(1, 1, 30, 1)
            if (checkpoint["channel_mean_uv"] != fold["channel_mean_uv"]
                    or checkpoint["channel_std_uv"] != fold["channel_std_uv"]
                    or not np.isfinite(mean).all() or not np.isfinite(std).all()
                    or np.any(std <= 1e-6)):
                raise RuntimeError(f"channel-statistics mismatch: {args.family}/{subject}/{fold_index}")
            model = make_model(args.source_root, decoder).to(torch.device("cpu"))
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            logits = infer(model, clean[test_idx], mean, std, torch.device("cpu")).mean(axis=1)
            if logits.shape != (7, 2) or not np.isfinite(logits).all():
                raise RuntimeError(f"invalid logits: {args.family}/{subject}/{fold_index}")
            prob = np.exp(logits - logits.max(axis=1, keepdims=True))
            prob /= prob.sum(axis=1, keepdims=True)
            pred = logits.argmax(axis=1)
            if (pred.tolist() != checkpoint["test_predictions"]
                    or pred.tolist() != fold["test_predictions"]):
                raise RuntimeError(f"saved fold prediction parity failed: {args.family}/{subject}/{fold_index}")
            probabilities[test_idx] = prob[:, 1]
            reconstructed[test_idx] = pred
            checkpoints.append({"fold": fold_index, "sha256": sha256(path),
                                "test_idx": test_idx.tolist()})
            del model
        if (not np.isfinite(probabilities).all() or np.any(reconstructed < 0)
                or reconstructed.tolist() != summary["predictions"]
                or not np.array_equal((probabilities > 0.5).astype(np.int64), reconstructed)):
            raise RuntimeError(f"whole-subject 0.5 parity failed: {args.family}/{subject}")
        save(target, {**base, "status": "complete", "labels": summary["labels"],
                      "probability_positive": probabilities.tolist(),
                      "predictions_at_0_5": reconstructed.tolist(),
                      "saved_channel_norm_macro_f1": summary["macro_f1"],
                      "checkpoints": checkpoints})
        print(f"[prob] {args.family}/{subject} complete", flush=True)
    print(json.dumps({"family": args.family, "status": "all_20_terminal", "confirmation_access": False}))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
