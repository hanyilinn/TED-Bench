#!/usr/bin/env python3
"""Read-only original-author-rating to BIDS/cache join for FACED development."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat


PILOT_METADATA = {"sub-000", "sub-001", "sub-041", "sub-100"}
AUTHOR_BASE = (
    "https://raw.githubusercontent.com/Rmin-cmd/FACED_Code/master/"
    "Validation/Classification_validation/Svm_analysis/After_remarks"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def author_ratings(path: Path) -> dict[int, dict[str, float]]:
    data = loadmat(path, simplify_cells=True)
    entries = data.get("After_remark")
    if not isinstance(entries, (list, np.ndarray)) or len(entries) != 28:
        raise ValueError("expected 28 author After_remark entries")
    result = {}
    for entry in entries:
        if not isinstance(entry, dict) or "vid" not in entry or "score" not in entry:
            raise ValueError("unexpected author entry structure")
        vid = int(entry["vid"])
        score = np.asarray(entry["score"], dtype=np.float64).reshape(-1)
        if vid in result or vid not in range(1, 29) or score.shape != (12,):
            raise ValueError("duplicate/out-of-range video ID or score vector")
        if not np.isfinite(score).all():
            raise ValueError("nonfinite author rating")
        result[vid] = {"A": float(score[8]), "V": float(score[9])}
    if set(result) != set(range(1, 29)):
        raise ValueError("author video IDs not 1..28")
    return result


def events_by_video(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    videos = [row for row in rows if row.get("video_index") not in (None, "", "n/a")]
    videos.sort(key=lambda row: float(row["onset"]))
    if len(videos) != 28 or {int(row["video_index"]) for row in videos} != set(range(1, 29)):
        raise ValueError("BIDS video IDs not exactly 1..28")
    return videos


def audit_subject(sid: str, experiment: Path, quantized_cache: bool) -> dict:
    author_path = experiment / "original_author_ratings_dev_20260927" / f"{sid}.mat"
    metadata_root = experiment / ("raw_pilot" if sid in PILOT_METADATA else "raw_development")
    events_path = (metadata_root / sid / "eeg" /
                   f"{sid}_task-watchingVideoClips_events.tsv")
    cache_path = experiment / "cache_filter_first_development" / f"{sid}.npz"
    original = author_ratings(author_path)
    videos = events_by_video(events_path)
    with np.load(cache_path, allow_pickle=False) as cache:
        cache_rating = {endpoint: np.asarray(cache[f"ratings_{endpoint}"], dtype=np.float64)
                        for endpoint in ("V", "A")}
        cache_label = {endpoint: np.asarray(cache[f"labels_{endpoint}"], dtype=np.int64)
                       for endpoint in ("V", "A")}
    for endpoint in ("V", "A"):
        if cache_rating[endpoint].shape != (28,) or cache_label[endpoint].shape != (28,):
            raise ValueError("unexpected corrected-cache rating/label shape")

    joins = []
    for index, event in enumerate(videos):
        vid = int(event["video_index"])
        for endpoint, column in (("V", "Valence"), ("A", "Arousal")):
            author_value = original[vid][endpoint]
            bids_value = float(event[column])
            cache_value = float(cache_rating[endpoint][index])
            expected_cache = float(np.float32(author_value))
            cache_binary = int(cache_label[endpoint][index])
            expected_binary = int(author_value >= 3.5)
            joins.append({
                "video_id": vid, "chronological_index": index,
                "endpoint": endpoint, "author": author_value, "bids": bids_value,
                "cache": cache_value, "expected_cache_float32": expected_cache,
                "cache_label": cache_binary,
                "expected_label": expected_binary,
                "author_bids_match": author_value == bids_value,
                "author_cache_match": author_value == cache_value,
                "author_cache_float32_match": expected_cache == cache_value,
                "label_match": expected_binary == cache_binary,
            })
    return {
        "subject": sid,
        "author_source": f"{AUTHOR_BASE}/{sid.replace('-', '')}/After_remarks.mat",
        "author_file_sha256": sha256(author_path),
        "events_sha256": sha256(events_path),
        "cache_sha256": sha256(cache_path),
        "video_count": len(videos), "endpoint_joins": len(joins),
        "author_bids_matches": sum(x["author_bids_match"] for x in joins),
        "author_cache_matches": sum(x["author_cache_match"] for x in joins),
        "author_cache_float32_matches": sum(x["author_cache_float32_match"] for x in joins),
        "label_matches": sum(x["label_match"] for x in joins),
        "joins": joins,
        "pass": all(x["author_bids_match"] and
                    (x["author_cache_float32_match"] if quantized_cache
                     else x["author_cache_match"]) and
                    x["label_match"] for x in joins),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--quantized-cache", action="store_true",
                   help="require exact equality after IEEE float32 serialization")
    args = p.parse_args()
    experiment = args.experiment.resolve(strict=True)
    allocation = json.loads((experiment / "code" /
                             "emotion_faced_v1_usable_allocation_20260926.json")
                            .read_text(encoding="utf-8"))
    development = list(allocation["development_subjects"])
    if len(development) != 20 or len(set(development)) != 20:
        raise ValueError("unexpected FACED development allocation")
    rows = []
    for sid in development:
        try:
            row = audit_subject(sid, experiment, args.quantized_cache)
        except Exception as exc:
            row = {"subject": sid, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        print(f"[author-rating-audit] {sid} pass={row['pass']}", flush=True)
    summary = {
        "plan_id": "emotion_faced_v1_author_rating_provenance_20260927",
        "source": AUTHOR_BASE, "scope": "20 frozen FACED development subjects only",
        "comparison_mode": "float32_serialization" if args.quantized_cache else "exact_double",
        "subjects": development, "subject_count": len(rows),
        "video_count": sum(row.get("video_count", 0) for row in rows),
        "endpoint_joins": sum(row.get("endpoint_joins", 0) for row in rows),
        "author_bids_matches": sum(row.get("author_bids_matches", 0) for row in rows),
        "author_cache_matches": sum(row.get("author_cache_matches", 0) for row in rows),
        "author_cache_float32_matches": sum(
            row.get("author_cache_float32_matches", 0) for row in rows),
        "label_matches": sum(row.get("label_matches", 0) for row in rows),
        "rows": rows, "all_pass": all(row["pass"] for row in rows),
        "confirmation_access": False, "reserve_access": False,
        "model_training": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not summary["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
