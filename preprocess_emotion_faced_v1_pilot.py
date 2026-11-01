#!/usr/bin/env python3
"""FACED pilot BDF -> 128 Hz 30-scalp-channel 32-second trial cache."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


PILOT_SUBJECTS = ("sub-000", "sub-001", "sub-041", "sub-100")
EXPECTED_CHANNELS = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T3", "T4", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "T5", "T6", "PO3", "PO4", "Oz", "O1", "O2",
)
ARTIFACT_TYPES = ("EOG", "EMG", "ECG", "motion")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_events(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    trials = [row for row in rows if row.get("video_index", "n/a") not in {"n/a", ""}]
    trials.sort(key=lambda row: float(row["onset"]))
    if len(trials) != 28 or {int(row["video_index"]) for row in trials} != set(range(1, 29)):
        raise RuntimeError(f"expected 28 unique videos in {path}, got {len(trials)}")
    for row in trials:
        if float(row["duration"]) < 34.0:
            raise RuntimeError(f"video shorter than fixed 2+32s window: {row}")
    return trials


def load_channel_names(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    names = tuple(row["name"] for row in rows if row["type"] == "EEG"
                  and row["name"] not in {"A1", "A2"})
    if names != EXPECTED_CHANNELS:
        raise RuntimeError(f"unexpected scalp-channel list {names}")
    return names


def process_subject(root: Path, output_root: Path, sid: str):
    eeg = root / sid / "eeg"
    stem = f"{sid}_task-watchingVideoClips_"
    bdf = eeg / (stem + "eeg.bdf")
    events_tsv = eeg / (stem + "events.tsv")
    channels_tsv = eeg / (stem + "channels.tsv")
    for path in (bdf, events_tsv, channels_tsv):
        if not path.is_file() or path.stat().st_size == 0:
            raise FileNotFoundError(path)
    channels = load_channel_names(channels_tsv)
    events = load_events(events_tsv)
    raw = mne.io.read_raw_bdf(str(bdf), preload=False, verbose="ERROR")
    if abs(float(raw.info["sfreq"]) - 1000.0) > 1e-9:
        raise RuntimeError(f"unexpected BDF sample rate: {raw.info['sfreq']}")
    missing = [name for name in channels if name not in raw.ch_names]
    if missing:
        raise RuntimeError(f"BDF missing channels: {missing}; names={raw.ch_names}")
    raw_trials = []
    ratings = {"V": [], "A": []}
    onset_rows = []
    for row in events:
        start = int(row["sample"]) + 2000
        stop = start + 32000
        if stop > raw.n_times:
            raise RuntimeError(f"video interval exceeds BDF: {sid} {row['video_index']}")
        data = raw.get_data(picks=list(channels), start=start, stop=stop)
        if data.shape != (30, 32000):
            raise RuntimeError(f"unexpected BDF trial shape {data.shape}")
        data = data.astype(np.float64, copy=False) * 1e6  # MNE volts -> microvolts
        data -= data.mean(axis=0, keepdims=True)  # average scalp reference
        down = resample_poly(data, 16, 125, axis=-1).astype(np.float32)
        if down.shape != (30, 4096) or not np.isfinite(down).all():
            raise RuntimeError(f"invalid 128 Hz trial: {sid} {row['video_index']}")
        raw_trials.append(down)
        ratings["V"].append(float(row["Valence"]))
        ratings["A"].append(float(row["Arousal"]))
        onset_rows.append({"video_index": int(row["video_index"]),
                           "sample": int(row["sample"]),
                           "duration_seconds": float(row["duration"]),
                           "window_start_sample": start})
    raw_trials = np.stack(raw_trials)
    sos = butter(3, [1.0 / 64.0, 45.0 / 64.0], btype="band", output="sos")
    clean = sosfiltfilt(sos, raw_trials, axis=-1).astype(np.float32)
    clean_segments = clean.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    if clean_segments.shape != (28, 8, 30, 512):
        raise RuntimeError("unexpected clean segment shape")
    labels = {}
    counts = {}
    for endpoint in ("V", "A"):
        rating = np.asarray(ratings[endpoint], dtype=np.float32)
        if not np.isfinite(rating).all() or np.any((rating < 0) | (rating > 7)):
            raise RuntimeError(f"invalid {endpoint} ratings for {sid}")
        label = (rating >= 3.5).astype(np.int64)
        labels[endpoint] = label
        counts[endpoint] = {"negative": int((label == 0).sum()),
                            "positive": int((label == 1).sum()),
                            "eligible_for_4fold": bool(min(np.bincount(label, minlength=2)) >= 4)}
    output_root.mkdir(parents=True, exist_ok=True)
    cache_path = output_root / f"{sid}.npz"
    temp = output_root / f"{sid}.tmp.npz"
    np.savez_compressed(temp, raw_resampled_uv=raw_trials,
                        clean_segments_uv=clean_segments,
                        labels_V=labels["V"], labels_A=labels["A"],
                        ratings_V=np.asarray(ratings["V"], dtype=np.float32),
                        ratings_A=np.asarray(ratings["A"], dtype=np.float32),
                        channels=np.asarray(channels))
    temp.replace(cache_path)
    metadata = {
        "dataset": "FACED nm000112 v1.1.3", "subject": sid,
        "source_bdf": str(bdf), "source_bdf_bytes": bdf.stat().st_size,
        "source_bdf_sha256": sha256(bdf),
        "source_events_sha256": sha256(events_tsv),
        "source_channels_sha256": sha256(channels_tsv),
        "sampling_rate_original_hz": 1000,
        "sampling_rate_cache_hz": 128,
        "scalp_channels": list(channels),
        "raw_shape": list(raw_trials.shape),
        "clean_segments_shape": list(clean_segments.shape),
        "label_counts": counts,
        "raw_microvolt_rms": float(np.sqrt(np.mean(raw_trials.astype(np.float64) ** 2))),
        "clean_microvolt_rms": float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))),
        "raw_microvolt_max_abs": float(np.max(np.abs(raw_trials))),
        "video_windows": onset_rows,
        "cache_sha256": sha256(cache_path),
    }
    (output_root / f"{sid}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[preprocess] {sid} V={counts['V']} A={counts['A']} "
          f"cleanRMS={metadata['clean_microvolt_rms']:.2f}uV", flush=True)
    return metadata


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subjects", nargs="+", default=list(PILOT_SUBJECTS))
    args = p.parse_args()
    for sid in args.subjects:
        if sid not in PILOT_SUBJECTS:
            raise ValueError(f"subject {sid} outside frozen pilot list")
        process_subject(args.raw_root, args.output_root, sid)


if __name__ == "__main__":
    main()
