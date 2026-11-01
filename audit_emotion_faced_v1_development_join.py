#!/usr/bin/env python3
"""Read-only BIDS-events-to-corrected-cache join audit for FACED development only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_subject(sid: str, metadata_root: Path, cache_root: Path) -> dict:
    stem = f"{sid}_task-watchingVideoClips_"
    eeg_root = metadata_root / sid / "eeg"
    events_path = eeg_root / f"{stem}events.tsv"
    eeg_path = eeg_root / f"{stem}eeg.json"
    manifest_path = cache_root / f"{sid}.json"
    cache_path = cache_root / f"{sid}.npz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    eeg_metadata = json.loads(eeg_path.read_text(encoding="utf-8"))
    sample_rate = float(eeg_metadata["SamplingFrequency"])
    if sample_rate not in (250.0, 1000.0):
        raise ValueError(f"unexpected source sampling rate {sample_rate}")
    if manifest["subject"] != sid or manifest["window_mode"] != "late32":
        raise ValueError("subject or late32 window mode mismatch")
    if manifest["events_tsv_sha256"] != sha256(events_path):
        raise ValueError("events TSV hash mismatch")
    if manifest["cache_sha256"] != sha256(cache_path):
        raise ValueError("corrected cache hash mismatch")
    if float(manifest["event_sample_rate_hz"]) != sample_rate:
        raise ValueError("manifest/event sampling rate mismatch")

    with events_path.open("r", encoding="utf-8-sig", newline="") as handle:
        all_events = list(csv.DictReader(handle, delimiter="\t"))
    events = [row for row in all_events if row.get("video_index", "n/a") not in ("n/a", "")]
    events.sort(key=lambda row: float(row["onset"]))
    windows = manifest["video_windows"]
    if len(events) != 28 or len(windows) != 28:
        raise ValueError("expected 28 video events and 28 cache windows")
    if {int(row["video_index"]) for row in events} != set(range(1, 29)):
        raise ValueError("video indices are not the unique set 1..28")

    with np.load(cache_path, allow_pickle=False) as cache:
        ratings = {e: np.asarray(cache[f"ratings_{e}"]) for e in ("V", "A")}
        labels = {e: np.asarray(cache[f"labels_{e}"]) for e in ("V", "A")}
    for endpoint in ("V", "A"):
        if ratings[endpoint].shape != (28,) or labels[endpoint].shape != (28,):
            raise ValueError(f"{endpoint} ratings/labels shape mismatch")
        if not np.isfinite(ratings[endpoint]).all():
            raise ValueError(f"{endpoint} contains nonfinite ratings")

    checked_trials = 0
    for index, (row, window) in enumerate(zip(events, windows)):
        video_id = int(row["video_index"])
        onset = float(row["onset"])
        sample = int(row["sample"])
        duration = float(row["duration"])
        if video_id != int(window["video_index"]):
            raise ValueError(f"trial {index}: video ID mismatch")
        if sample != int(window["onset_sample_original_rate"]):
            raise ValueError(f"trial {index}: event sample mismatch")
        if abs(sample / sample_rate - onset) > 0.01:
            raise ValueError(f"trial {index}: onset/sample disagreement")
        onset_250 = int(round(sample * 250.0 / sample_rate))
        start_250 = onset_250 + int(round((duration - 32.0) * 250.0))
        stop_250 = start_250 + 8000
        if duration < 32.0 or start_250 < onset_250:
            raise ValueError(f"trial {index}: video too short")
        if stop_250 > onset_250 + int(round(duration * 250.0)) + 1:
            raise ValueError(f"trial {index}: window exceeds video")
        if start_250 != int(window["zarr_start_sample_250hz"]):
            raise ValueError(f"trial {index}: late32 source start mismatch")
        if abs(float(window["duration_seconds"]) - duration) > 1e-6:
            raise ValueError(f"trial {index}: duration mismatch")
        if abs(float(window["window_relative_start_seconds"]) - (start_250 - onset_250) / 250.0) > 1e-6:
            raise ValueError(f"trial {index}: relative start mismatch")
        if abs(float(window["window_relative_stop_seconds"]) - (stop_250 - onset_250) / 250.0) > 1e-6:
            raise ValueError(f"trial {index}: relative stop mismatch")
        for endpoint, column in (("V", "Valence"), ("A", "Arousal")):
            expected_rating = np.float32(float(row[column]))
            if not np.isfinite(expected_rating) or not 0 <= expected_rating <= 7:
                raise ValueError(f"trial {index}: {endpoint} event rating invalid")
            if ratings[endpoint][index] != expected_rating:
                raise ValueError(f"trial {index}: {endpoint} cache/event rating mismatch")
            if int(labels[endpoint][index]) != int(expected_rating >= 3.5):
                raise ValueError(f"trial {index}: {endpoint} binary label mismatch")
        checked_trials += 1

    for endpoint in ("V", "A"):
        observed = labels[endpoint]
        counts = manifest["label_counts"][endpoint]
        neg = int((observed == 0).sum())
        pos = int((observed == 1).sum())
        if (neg != int(counts["negative"]) or pos != int(counts["positive"])
                or (min(neg, pos) >= 4) != bool(counts["eligible_for_4fold"])):
            raise ValueError(f"{endpoint} manifest class counts mismatch")
    return {"subject": sid, "video_trials_checked": checked_trials,
            "endpoint_trial_ratings_checked": checked_trials * 2,
            "all_checks_pass": True}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve(strict=True)
    output = args.out.resolve()
    if output == experiment or experiment not in output.parents:
        parser.error("Output must be inside the FACED benchmark experiment directory")
    allocation = json.loads((experiment / "code" / "emotion_faced_v1_usable_allocation_20260926.json").read_text(encoding="utf-8"))
    development = allocation["development_subjects"]
    confirmation = allocation["confirmation_subjects"]
    reserve = allocation["reserve_subjects"]
    if (len(development) != 20 or len(confirmation) != 40 or len(reserve) != 30
            or set(development) & (set(confirmation) | set(reserve))):
        raise RuntimeError("frozen allocation invalid; stop before reading metadata")
    pilot = set(allocation["fixed_pilot_development_subjects"])
    cache_root = experiment / "cache_filter_first_development"
    rows = []
    failures = []
    for sid in development:
        metadata_root = experiment / ("raw_pilot" if sid in pilot else "raw_development")
        try:
            rows.append(check_subject(sid, metadata_root, cache_root))
            print(f"audited {sid}", flush=True)
        except Exception as exc:
            failures.append({"subject": sid, "error": f"{type(exc).__name__}: {exc}"})
            print(f"FAILED {sid}: {exc}", flush=True)
    all_pass = len(rows) == 20 and not failures and sum(r["video_trials_checked"] for r in rows) == 560
    result = {
        "scope": "frozen FACED development allocation only",
        "confirmation_or_reserve_files_read": False,
        "development_subject_count": len(development),
        "video_trials_checked": sum(r["video_trials_checked"] for r in rows),
        "endpoint_trial_ratings_checked": sum(r["endpoint_trial_ratings_checked"] for r in rows),
        "all_pass": all_pass,
        "rows": rows,
        "failures": failures,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in ("rows", "failures")}, indent=2))
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
