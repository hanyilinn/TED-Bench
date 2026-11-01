#!/usr/bin/env python3
"""Source-inspired ocular-ICA contrast using preallocated FACED late32 development cache."""
from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt


PILOT = ("sub-000", "sub-001", "sub-041")
EXPECTED_CHANNELS = (
    "Fp1", "Fp2", "Fz", "F3", "F4", "F7", "F8", "FC1", "FC2", "FC5",
    "FC6", "Cz", "C3", "C4", "T7", "T8", "CP1", "CP2", "CP5", "CP6",
    "Pz", "P3", "P4", "P7", "P8", "PO3", "PO4", "Oz", "O1", "O2",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run(args):
    allocation = json.loads(args.development_allocation.read_text(encoding="utf-8"))
    if (len(allocation["development_subjects"]) != 20 or
            args.subject not in PILOT or
            not set(PILOT) <= set(allocation["development_subjects"])):
        raise RuntimeError("subject outside frozen FACED ICA development pilot")
    source = args.late_cache_root / f"{args.subject}.npz"
    source_meta = json.loads((args.late_cache_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if source_meta["window_mode"] != "late32":
        raise RuntimeError("source is not late32")
    with np.load(source, allow_pickle=False) as data:
        raw = np.asarray(data["raw_resampled_uv"], dtype=np.float32)
        old_clean = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        channels = tuple(str(c) for c in data["channels"])
        passthrough = {key: np.asarray(data[key]) for key in
                       ("ratings_V", "ratings_A", "labels_V", "labels_A")}
    if (raw.shape != (28, 30, 4096) or old_clean.shape != (28, 8, 30, 512) or
            channels != EXPECTED_CHANNELS or not np.isfinite(raw).all()):
        raise RuntimeError("unexpected late32 source cache geometry")
    sos = butter(3, [1 / 64, 45 / 64], btype="band", output="sos")
    info = mne.create_info(list(channels), sfreq=128.0, ch_types=["eeg"] * 30)
    montage = mne.channels.make_standard_montage("standard_1020")
    cleaned, trial_audits = [], []
    for trial_idx in range(28):
        filtered = sosfiltfilt(sos, raw[trial_idx].astype(np.float64), axis=-1)
        trial = mne.io.RawArray(filtered * 1e-6, info.copy(), verbose="ERROR")
        trial.set_montage(montage, on_missing="raise", verbose="ERROR")
        seed = 20260926 + int(args.subject.split("-")[1]) * 100 + trial_idx
        ica = mne.preprocessing.ICA(n_components=29, method="fastica",
                                    random_state=seed, max_iter=400)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ica.fit(trial, verbose="ERROR")
            idx1, scores1 = ica.find_bads_eog(trial, ch_name="Fp1", verbose="ERROR")
            idx2, scores2 = ica.find_bads_eog(trial, ch_name="Fp2", verbose="ERROR")
        candidates = set(idx1) | set(idx2)
        ranked = sorted(candidates,
                        key=lambda idx: max(abs(scores1[idx]), abs(scores2[idx])),
                        reverse=True)
        excluded = ranked[:2]
        ica.apply(trial, exclude=excluded, verbose="ERROR")
        result = trial.get_data() * 1e6
        result -= result.mean(axis=0, keepdims=True)
        if result.shape != (30, 4096) or not np.isfinite(result).all():
            raise RuntimeError(f"invalid ICA-cleaned trial {trial_idx}")
        cleaned.append(result.astype(np.float32))
        trial_audits.append({
            "trial_index": trial_idx,
            "video_index": source_meta["video_windows"][trial_idx]["video_index"],
            "seed": seed, "n_ica_components": int(ica.n_components_),
            "eog_candidates_fp1": list(map(int, idx1)),
            "eog_candidates_fp2": list(map(int, idx2)),
            "excluded_components": list(map(int, excluded)),
            "fit_iterations": int(ica.n_iter_),
            "warnings": [str(item.message) for item in caught],
            "filtered_rms_uv": float(np.sqrt(np.mean(filtered ** 2))),
            "cleaned_rms_uv": float(np.sqrt(np.mean(result ** 2))),
        })
        print(f"[ica] {args.subject} {trial_idx + 1}/28 "
              f"excluded={excluded} iter={ica.n_iter_}", flush=True)
    cleaned = np.stack(cleaned)
    segments = cleaned.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / f"{args.subject}.npz"
    temp = args.output_root / f"{args.subject}.tmp.npz"
    np.savez_compressed(temp, raw_resampled_uv=raw, clean_segments_uv=segments,
                        channels=np.asarray(channels), **passthrough)
    temp.replace(target)
    meta = {
        "amendment_id": "emotion_faced_v1_source_inspired_ica_pilot_20260926",
        "status": "complete", "subject": args.subject,
        "source_window_mode": "late32", "n_trials": 28,
        "source_cache_sha256": sha256(source), "output_cache_sha256": sha256(target),
        "same_labels_and_order": True,
        "source_clean_rms_uv": float(np.sqrt(np.mean(old_clean.astype(np.float64) ** 2))),
        "ica_clean_rms_uv": float(np.sqrt(np.mean(cleaned.astype(np.float64) ** 2))),
        "trials_with_excluded_component": sum(bool(x["excluded_components"]) for x in trial_audits),
        "total_excluded_components": sum(len(x["excluded_components"]) for x in trial_audits),
        "video_windows": source_meta["video_windows"],
        "trial_audits": trial_audits,
    }
    (args.output_root / f"{args.subject}.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[ica] COMPLETE {args.subject} "
          f"trials_with_exclusion={meta['trials_with_excluded_component']}/28", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--late-cache-root", type=Path, required=True)
    p.add_argument("--development-allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=PILOT, required=True)
    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
