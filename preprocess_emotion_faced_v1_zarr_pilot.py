#!/usr/bin/env python3
"""Read fixed-length FACED development windows from official NEMAR Zarr."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr
from scipy.signal import butter, resample_poly, sosfiltfilt
from zarr.storage import FsspecStore


PILOT_SUBJECTS = ("sub-000", "sub-001", "sub-041", "sub-100")
EXPECTED_CHANNELS = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2",
)
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
EXCLUDED = {"A1", "A2", "HEOR", "HEOL"}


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


def load_channels(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    names = tuple(row["name"] for row in rows if row["type"] == "EEG"
                  and row["name"] not in EXCLUDED)
    canonical = tuple(ALIASES.get(name, name) for name in names)
    if canonical != EXPECTED_CHANNELS:
        raise RuntimeError(f"unexpected scalp-channel list: {names}")
    return names, canonical


def store_for_subject(index: dict, sid: str):
    stores = [item for item in index["stores"]
              if item["path"].startswith(f"{sid}/")]
    if len(stores) != 1:
        raise RuntimeError(f"expected one converted Zarr store for {sid}, got {len(stores)}")
    store = stores[0]
    groups = [item for item in store["groups"]
              if item["modality"] == "EEG" and float(item["rate"]) == 250.0]
    if len(groups) != 1:
        raise RuntimeError(f"expected one 250 Hz EEG group for {sid}")
    return store["zarr"], groups[0]["name"]


def process_subject(args, index: dict, sid: str):
    eeg_meta = args.metadata_root / sid / "eeg"
    stem = f"{sid}_task-watchingVideoClips_"
    events_tsv = eeg_meta / (stem + "events.tsv")
    channels_tsv = eeg_meta / (stem + "channels.tsv")
    eeg_json = eeg_meta / (stem + "eeg.json")
    channels, canonical_channels = load_channels(channels_tsv)
    eeg_metadata = json.loads(eeg_json.read_text(encoding="utf-8"))
    event_sample_rate = float(eeg_metadata["SamplingFrequency"])
    if event_sample_rate not in {250.0, 1000.0}:
        raise RuntimeError(f"unexpected original sample rate: {sid} {event_sample_rate}")
    events = load_events(events_tsv)
    store_path, group_name = store_for_subject(index, sid)
    uri = "s3://nemar/nm000112/zarr/" + store_path
    store = FsspecStore.from_url(
        uri, storage_options={"anon": True,
                              "client_kwargs": {"region_name": "us-east-2"}})
    root = zarr.open_group(store=store, mode="r", zarr_format=3)
    group = root[group_name]
    array = group["0"]
    if array.shape[0] != 32 or float(group.attrs["rate"]) != 250.0:
        raise RuntimeError(f"unexpected Zarr geometry {sid}: {array.shape}")
    source_channels = list(group.attrs["channels"])
    source_names = [row["label"] for row in source_channels]
    if any(row["unit"] != "µV" for row in source_channels):
        raise RuntimeError(f"unexpected physical units for {sid}")
    if tuple(name for name in source_names if name not in EXCLUDED) != channels:
        raise RuntimeError(f"Zarr/TSV channel mismatch for {sid}")
    select = [source_names.index(name) for name in channels]
    scale = np.asarray(array.attrs["scale"], dtype=np.float64)
    offset = np.asarray(array.attrs["offset"], dtype=np.float64)
    if scale.shape != (32,) or offset.shape != (32,):
        raise RuntimeError("unexpected Zarr scale/offset")
    source_rate = float(array.attrs["source_rate_hz"])
    if source_rate != event_sample_rate:
        raise RuntimeError(f"event/Zarr source-rate mismatch: {sid}")
    if (not bool(array.attrs["usable_for_inference"]) or
            (source_rate != 250.0 and not bool(array.attrs["anti_aliased"]))):
        raise RuntimeError(f"Zarr mirror not marked inference-usable for {sid}")
    raw_trials = []
    ratings = {"V": [], "A": []}
    windows = []
    for row in events:
        onset_from_sample = int(row["sample"]) / event_sample_rate
        if abs(onset_from_sample - float(row["onset"])) > 0.01:
            raise RuntimeError(f"event onset/sample disagreement: {sid}")
        onset_250 = int(round(int(row["sample"]) * 250.0 / event_sample_rate))
        duration = float(row["duration"])
        if args.window == "early32":
            start = onset_250 + 500
        else:
            start = onset_250 + int(round((duration - 32.0) * 250.0))
        stop = start + 8000
        if start < onset_250 or stop > array.shape[1] or stop > onset_250 + int(round(duration * 250.0)) + 1:
            raise RuntimeError(f"window exceeds Zarr recording: {sid}")
        digital = np.asarray(array[:, start:stop])
        if digital.shape != (32, 8000):
            raise RuntimeError(f"unexpected Zarr trial shape: {digital.shape}")
        physical = digital.astype(np.float64) * scale[:, None] + offset[:, None]
        scalp = physical[select]
        scalp -= scalp.mean(axis=0, keepdims=True)
        down = resample_poly(scalp, 64, 125, axis=-1).astype(np.float32)
        if down.shape != (30, 4096) or not np.isfinite(down).all():
            raise RuntimeError(f"invalid resampled trial: {sid} video{row['video_index']}")
        raw_trials.append(down)
        ratings["V"].append(float(row["Valence"]))
        ratings["A"].append(float(row["Arousal"]))
        windows.append({"video_index": int(row["video_index"]),
                        "onset_sample_original_rate": int(row["sample"]),
                        "zarr_start_sample_250hz": start,
                        "window_relative_start_seconds": (start - onset_250) / 250.0,
                        "window_relative_stop_seconds": (stop - onset_250) / 250.0,
                        "duration_seconds": float(row["duration"])})
        print(f"[slice] {sid} {len(raw_trials)}/28", flush=True)
    raw_trials = np.stack(raw_trials)
    sos = butter(3, [1.0 / 64.0, 45.0 / 64.0], btype="band", output="sos")
    clean = sosfiltfilt(sos, raw_trials, axis=-1).astype(np.float32)
    clean_segments = clean.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    labels, counts = {}, {}
    for endpoint in ("V", "A"):
        rating = np.asarray(ratings[endpoint], dtype=np.float32)
        if not np.isfinite(rating).all() or np.any((rating < 0) | (rating > 7)):
            raise RuntimeError(f"invalid {endpoint} ratings: {sid}")
        labels[endpoint] = (rating >= 3.5).astype(np.int64)
        counts[endpoint] = {
            "negative": int((labels[endpoint] == 0).sum()),
            "positive": int((labels[endpoint] == 1).sum()),
            "eligible_for_4fold": bool(min(np.bincount(labels[endpoint], minlength=2)) >= 4)}
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / f"{sid}.npz"
    temp = args.output_root / f"{sid}.tmp.npz"
    np.savez_compressed(temp, raw_resampled_uv=raw_trials,
                        clean_segments_uv=clean_segments,
                        ratings_V=np.asarray(ratings["V"], dtype=np.float32),
                        ratings_A=np.asarray(ratings["A"], dtype=np.float32),
                        labels_V=labels["V"], labels_A=labels["A"],
                        channels=np.asarray(canonical_channels))
    temp.replace(target)
    metadata = {
        "dataset": "FACED nm000112 v1.1.3", "subject": sid,
        "zarr_uri": uri, "group": group_name,
        "source_zarr_shape": list(array.shape),
        "source_rate_hz": source_rate, "zarr_rate_hz": 250,
        "event_sample_rate_hz": event_sample_rate, "cache_rate_hz": 128,
        "window_mode": args.window,
        "source_channels": source_names, "scalp_channels": list(canonical_channels),
        "scalp_source_labels": list(channels),
        "raw_shape": list(raw_trials.shape),
        "clean_segments_shape": list(clean_segments.shape),
        "label_counts": counts,
        "raw_microvolt_rms": float(np.sqrt(np.mean(raw_trials.astype(np.float64) ** 2))),
        "clean_microvolt_rms": float(np.sqrt(np.mean(clean.astype(np.float64) ** 2))),
        "raw_microvolt_max_abs": float(np.max(np.abs(raw_trials))),
        "zarr_index_sha256": sha256(args.zarr_index),
        "events_tsv_sha256": sha256(events_tsv),
        "channels_tsv_sha256": sha256(channels_tsv),
        "cache_sha256": sha256(target),
        "video_windows": windows,
    }
    (args.output_root / f"{sid}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[preprocess] COMPLETE {sid} V={counts['V']} A={counts['A']} "
          f"cleanRMS={metadata['clean_microvolt_rms']:.2f}uV", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata-root", type=Path, required=True)
    p.add_argument("--zarr-index", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--window", choices=("early32", "late32"), default="early32")
    p.add_argument("--subjects", nargs="+", default=list(PILOT_SUBJECTS))
    p.add_argument("--development-allocation", type=Path,
                   help="Allow only preallocated development subjects beyond the fixed pilot")
    args = p.parse_args()
    index = json.loads(args.zarr_index.read_text(encoding="utf-8"))
    allowed = set(PILOT_SUBJECTS)
    if args.development_allocation is not None:
        allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
        allowed = set(allocation["development_subjects"])
        if not set(PILOT_SUBJECTS) <= allowed or len(allowed) != 20:
            raise RuntimeError("unexpected FACED development allocation")
    for sid in args.subjects:
        if sid not in allowed:
            raise ValueError(f"subject {sid} outside frozen development allocation")
        process_subject(args, index, sid)


if __name__ == "__main__":
    main()
