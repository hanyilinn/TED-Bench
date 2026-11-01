#!/usr/bin/env python3
"""Label-only FACED development audit; never reads EEG or holdout data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score


ENDPOINTS = ("V", "A")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    subjects = json.loads(args.allocation.read_text(encoding="utf-8"))["development_subjects"]
    if len(subjects) != 20 or len(set(subjects)) != 20:
        raise RuntimeError("unexpected frozen development allocation")
    labels_by_endpoint = {e: {} for e in ENDPOINTS}
    ratings_by_endpoint = {e: {} for e in ENDPOINTS}
    for sid in subjects:
        manifest = json.loads((args.cache_root / f"{sid}.json")
                              .read_text(encoding="utf-8"))
        if manifest.get("window_mode") != "late32":
            raise RuntimeError("not late32 source cache")
        videos = [int(x["video_index"]) for x in manifest["video_windows"]]
        if len(videos) != 28 or set(videos) != set(range(1, 29)):
            raise RuntimeError(f"invalid video index set: {sid}")
        with np.load(args.cache_root / f"{sid}.npz", allow_pickle=False) as data:
            for e in ENDPOINTS:
                labels = np.asarray(data[f"labels_{e}"], dtype=np.int64)
                ratings = np.asarray(data[f"ratings_{e}"], dtype=np.float64)
                if labels.shape != (28,) or ratings.shape != (28,):
                    raise RuntimeError("unexpected label/rating geometry")
                if not np.array_equal(labels, (ratings >= 3.5).astype(np.int64)):
                    raise RuntimeError("frozen binary label threshold mismatch")
                labels_by_endpoint[e][sid] = dict(zip(videos, map(int, labels)))
                ratings_by_endpoint[e][sid] = dict(zip(videos, map(float, ratings)))
    results = {}
    for e in ENDPOINTS:
        matrix = np.asarray([[labels_by_endpoint[e][sid][video]
                              for video in range(1, 29)] for sid in subjects],
                            dtype=np.int64)
        ratings = np.asarray([[ratings_by_endpoint[e][sid][video]
                               for video in range(1, 29)] for sid in subjects],
                             dtype=np.float64)
        prevalence = matrix.mean(axis=0)
        rows = []
        for idx, sid in enumerate(subjects):
            target = matrix[idx]
            other = np.delete(matrix, idx, axis=0)
            video_predictions = (other.mean(axis=0) > 0.5).astype(np.int64)
            majority = np.full(28, int(np.bincount(target, minlength=2).argmax()),
                               dtype=np.int64)
            counts = np.bincount(target, minlength=2)
            rows.append({"subject": sid, "class_counts": counts.tolist(),
                         "eligible_for_4fold": bool(counts.min() >= 4),
                         "video_identity_macro_f1": float(f1_score(
                             target, video_predictions, average="macro", zero_division=0)),
                         "subject_majority_macro_f1": float(f1_score(
                             target, majority, average="macro", zero_division=0))})
        eligible = [x for x in rows if x["eligible_for_4fold"]]
        results[e] = {
            "n_subjects": len(rows), "n_eligible": len(eligible),
            "video_positive_prevalence": {str(v): float(prevalence[v - 1])
                                          for v in range(1, 29)},
            "n_videos_with_at_least_80pct_label_consensus":
            int(np.count_nonzero((prevalence <= 0.2) | (prevalence >= 0.8))),
            "mean_between_subject_rating_sd_per_video":
            float(np.mean(ratings.std(axis=0, ddof=1))),
            "eligible_mean_video_identity_macro_f1": float(np.mean([
                x["video_identity_macro_f1"] for x in eligible])),
            "eligible_mean_subject_majority_macro_f1": float(np.mean([
                x["subject_majority_macro_f1"] for x in eligible])),
            "all_subject_mean_video_identity_macro_f1": float(np.mean([
                x["video_identity_macro_f1"] for x in rows])),
            "subject_rows": rows,
        }
    payload = {"diagnostic_id": "emotion_faced_v1_label_consistency_20260926",
               "stage": "label-only development stimulus-consistency audit",
               "subjects": subjects, "endpoints": results,
               "eeg_access": False, "confirmation_access": False,
               "interpretation_limit": "Video-identity prediction is not a valid EEG decoder or denoising benchmark."}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED development self-report label consistency", "",
             "Only labels/ratings and video identities from the 20 preallocated "
             "development subjects were read. The leave-one-subject-out video baseline "
             "is a stimulus-label diagnostic, not an EEG model or denoising result.", "",
             "| Endpoint | Eligible subjects | Videos with >=80% label consensus | Video-ID macro-F1 | Subject-majority macro-F1 |",
             "|---|---:|---:|---:|---:|"]
    for e in ENDPOINTS:
        row = results[e]
        lines.append(f"| {e} | {row['n_eligible']} | "
                     f"{row['n_videos_with_at_least_80pct_label_consensus']}/28 | "
                     f"{row['eligible_mean_video_identity_macro_f1']:.4f} | "
                     f"{row['eligible_mean_subject_majority_macro_f1']:.4f} |")
    lines.extend(["", "This diagnostic cannot rescue the previously contaminated "
                  "EEG clean baseline; the corrected filter-first waveform screen is separate.", "",
                  "Method note: the scientific-critical-thinking workflow was used to "
                  "separate label-consensus evidence from EEG-decodability claims. "
                  "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. "
                  "(2026). Scientific Agent Skills: A Library of Procedural Knowledge "
                  "for Research Agents. arXiv:2609.00065. "
                  "https://doi.org/10.48550/arXiv.2609.00065", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
