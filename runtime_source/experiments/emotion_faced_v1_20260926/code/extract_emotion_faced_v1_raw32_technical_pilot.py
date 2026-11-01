#!/usr/bin/env python3
"""Extract official FACED 32-channel 250-Hz late32 pilot EEG without cleaning."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import zarr
from zarr.storage import FsspecStore

from preprocess_emotion_faced_v1_zarr_pilot import (
    ALIASES, EXPECTED_CHANNELS, load_events, store_for_subject,
)


PILOT = ("sub-000", "sub-001", "sub-041")
EXCLUDED = {"A1", "A2", "HEOR", "HEOL"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(args):
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    if (len(allocation["development_subjects"]) != 20 or
            args.subject not in PILOT or
            not set(PILOT) <= set(allocation["development_subjects"])):
        raise RuntimeError("subject outside frozen FACED development technical pilot")
    index = json.loads(args.zarr_index.read_text(encoding="utf-8"))
    sid = args.subject
    stem = f"{sid}_task-watchingVideoClips_"
    meta_root = args.metadata_root / sid / "eeg"
    events = load_events(meta_root / (stem + "events.tsv"))
    eeg_meta = json.loads((meta_root / (stem + "eeg.json")).read_text(encoding="utf-8"))
    event_rate = float(eeg_meta["SamplingFrequency"])
    if event_rate not in {250.0, 1000.0}:
        raise RuntimeError("unexpected original event rate")
    store_path, group_name = store_for_subject(index, sid)
    uri = "s3://nemar/nm000112/zarr/" + store_path
    store = FsspecStore.from_url(
        uri, storage_options={"anon": True,
                              "client_kwargs": {"region_name": "us-east-2"}})
    group = zarr.open_group(store=store, mode="r", zarr_format=3)[group_name]
    array = group["0"]
    source_channels = tuple(row["label"] for row in group.attrs["channels"])
    units = tuple(row["unit"] for row in group.attrs["channels"])
    canonical = tuple(ALIASES.get(name, name) for name in source_channels)
    scalp = tuple(name for name in canonical if name not in EXCLUDED)
    if (array.shape[0] != 32 or len(source_channels) != 32 or
            scalp != EXPECTED_CHANNELS or
            tuple(name for name in source_channels if name in EXCLUDED) != ("A1", "A2") or
            set(units) != {"µV"} or
            float(group.attrs["rate"]) != 250.0):
        raise RuntimeError(f"unexpected FACED raw32 source geometry/channels: {sid}")
    source_rate = float(array.attrs["source_rate_hz"])
    if (source_rate != event_rate or
            not bool(array.attrs["usable_for_inference"]) or
            (source_rate != 250.0 and not bool(array.attrs["anti_aliased"]))):
        raise RuntimeError("source sample-rate or inference-usable audit failed")
    scale = np.asarray(array.attrs["scale"], dtype=np.float64)
    offset = np.asarray(array.attrs["offset"], dtype=np.float64)
    if scale.shape != (32,) or offset.shape != (32,):
        raise RuntimeError("invalid physical scale/offset")
    raw, ratings = [], {"V": [], "A": []}
    windows = []
    for row in events:
        sample = int(row["sample"])
        onset = float(row["onset"])
        duration = float(row["duration"])
        if abs(sample / event_rate - onset) > 0.01 or duration < 32.0:
            raise RuntimeError(f"event timing mismatch for {sid}")
        onset_250 = int(round(sample * 250.0 / event_rate))
        start = onset_250 + int(round((duration - 32.0) * 250.0))
        stop = start + 8000
        if (start < onset_250 or stop > array.shape[1] or
                stop > onset_250 + int(round(duration * 250.0)) + 1):
            raise RuntimeError(f"window outside official recording for {sid}")
        digital = np.asarray(array[:, start:stop])
        if digital.shape != (32, 8000):
            raise RuntimeError("unexpected raw32 trial shape")
        physical_uv = digital.astype(np.float64) * scale[:, None] + offset[:, None]
        if not np.isfinite(physical_uv).all():
            raise RuntimeError("nonfinite raw32 physical EEG")
        raw.append(physical_uv.astype(np.float32))
        ratings["V"].append(float(row["Valence"]))
        ratings["A"].append(float(row["Arousal"]))
        windows.append({"video_index": int(row["video_index"]),
                        "start_sample_250hz": start,
                        "duration_seconds": duration})
        print(f"[raw32] {sid} {len(raw)}/28", flush=True)
    raw = np.stack(raw)
    if raw.shape != (28, 32, 8000):
        raise RuntimeError("raw32 stack geometry mismatch")
    old_meta = json.loads((args.late_cache_root / f"{sid}.json").read_text(encoding="utf-8"))
    with np.load(args.late_cache_root / f"{sid}.npz", allow_pickle=False) as old:
        old_ratings = {e: np.asarray(old[f"ratings_{e}"], dtype=np.float32) for e in ("V", "A")}
        old_labels = {e: np.asarray(old[f"labels_{e}"], dtype=np.int64) for e in ("V", "A")}
    for i, window in enumerate(windows):
        ref = old_meta["video_windows"][i]
        if (window["video_index"] != ref["video_index"] or
                window["start_sample_250hz"] != ref["zarr_start_sample_250hz"]):
            raise RuntimeError(f"late32 window/video alignment mismatch for {sid}/{i}")
    for endpoint in ("V", "A"):
        proposed = np.asarray(ratings[endpoint], dtype=np.float32)
        if (not np.array_equal(proposed, old_ratings[endpoint]) or
                not np.array_equal((proposed >= 3.5).astype(np.int64), old_labels[endpoint])):
            raise RuntimeError(f"rating/label mismatch for {sid}/{endpoint}")
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / f"{sid}.npz"
    temp = args.output_root / f"{sid}.tmp.npz"
    np.savez_compressed(temp, raw_250hz_uv=raw, source_channels=np.asarray(source_channels),
                        canonical_channels=np.asarray(canonical),
                        ratings_V=old_ratings["V"], ratings_A=old_ratings["A"],
                        labels_V=old_labels["V"], labels_A=old_labels["A"])
    temp.replace(target)
    manifest = {
        "amendment_id": "emotion_faced_v1_raw32_technical_pilot_20260926",
        "status": "complete", "subject": sid,
        "source_zarr_uri": uri, "group": group_name,
        "source_rate_hz": source_rate, "zarr_rate_hz": 250,
        "event_rate_hz": event_rate, "shape": list(raw.shape),
        "source_channels": list(source_channels),
        "canonical_channels": list(canonical),
        "units": "µV", "window": "last32",
        "video_windows": windows,
        "aligned_to_prior_late32_cache": True,
        "source_late32_cache_sha256": sha256(args.late_cache_root / f"{sid}.npz"),
        "raw32_cache_sha256": sha256(target),
    }
    (args.output_root / f"{sid}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[raw32] COMPLETE {sid} aligned=28/28", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--metadata-root", type=Path, required=True)
    p.add_argument("--zarr-index", type=Path, required=True)
    p.add_argument("--late-cache-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=PILOT, required=True)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
