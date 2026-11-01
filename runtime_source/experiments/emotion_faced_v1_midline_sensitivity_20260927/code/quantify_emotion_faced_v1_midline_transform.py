#!/usr/bin/env python3
"""Label-blind magnitude check for the frozen FACED midline transform."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SUBJECTS = ("sub-000", "sub-001", "sub-041")
CHANNELS = ("Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2",
            "FC5", "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2",
            "CP5", "CP6", "Pz", "P3", "P4", "P7", "P8", "PO3",
            "PO4", "Oz", "O1", "O2")
MIDLINE = {"Fz": ("F3", "F4"), "Cz": ("C3", "C4"),
           "Pz": ("P3", "P4"), "Oz": ("O1", "O2")}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rms(x):
    return float(np.sqrt(np.mean(np.square(x.astype(np.float64)))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for sid in SUBJECTS:
        path = args.cache_root / f"{sid}.npz"
        meta = json.loads((args.cache_root / f"{sid}.json").read_text(encoding="utf-8"))
        if (meta.get("amendment_id") != "emotion_faced_v1_filter_first_correction_20260926"
                or meta.get("status") != "complete"
                or meta.get("window_mode") != "late32"
                or digest(path) != meta["cache_sha256"]):
            raise RuntimeError(f"incorrect corrected-cache provenance: {sid}")
        with np.load(path, allow_pickle=False) as data:
            x = np.asarray(data["clean_segments_uv"], dtype=np.float32)
            channels = tuple(str(v) for v in data["channels"])
        if x.shape != (28, 8, 30, 512) or channels != CHANNELS:
            raise RuntimeError(f"unexpected data geometry: {sid}")
        ref = x - x.mean(axis=2, keepdims=True)
        synth = x.copy()
        channel_stats = {}
        for name, (a, b) in MIDLINE.items():
            idx = CHANNELS.index(name)
            neighbor = .5 * (x[:, :, CHANNELS.index(a), :]
                             + x[:, :, CHANNELS.index(b), :])
            channel_stats[name] = {"original_rms_uv": rms(x[:, :, idx, :]),
                                   "replacement_minus_original_rms_uv":
                                   rms(neighbor - x[:, :, idx, :])}
            synth[:, :, idx, :] = neighbor
        synth -= synth.mean(axis=2, keepdims=True)
        signal = rms(x)
        row = {"subject": sid, "cache_sha256": meta["cache_sha256"],
               "original_rms_uv": signal,
               "rereference_minus_original_rms_uv": rms(ref - x),
               "synthetic_minus_original_rms_uv": rms(synth - x),
               "synthetic_relative_rms": rms(synth - x) / max(signal, 1e-12),
               "midline_channels": channel_stats}
        rows.append(row)
    payload = {"dataset": "FACED corrected late32 development",
               "subjects": list(SUBJECTS), "label_blind": True,
               "rows": rows, "confirmation_access": False}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({row["subject"]: row["synthetic_relative_rms"]
                      for row in rows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
