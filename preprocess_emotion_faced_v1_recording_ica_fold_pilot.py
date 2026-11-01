#!/usr/bin/env python3
"""FACED pilot fold-wise training-only ICA to 30x128-Hz waveform cache."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.model_selection import StratifiedKFold

from audit_emotion_faced_v1_raw32_ica_methods import PILOT, NONSCALP


AMENDMENT = "emotion_faced_v1_recording_ica_decoder_pilot_20260926"


def process_fold(filtered_uv, channels, train_idx, test_idx, sid, endpoint, fold):
    scalp_idx = [i for i, ch in enumerate(channels) if ch not in NONSCALP]
    if len(scalp_idx) != 30:
        raise RuntimeError("expected 30 scalp channels")
    train_rms = np.sqrt(np.mean(filtered_uv[train_idx][:, scalp_idx, :] ** 2,
                                axis=(0, 2)))
    bads = [channels[i] for i, value in zip(scalp_idx, train_rms)
            if value < 0.1 or value > 150]
    if len(bads) > 3:
        raise RuntimeError(f"more than three bad channels: {bads}")
    info = mne.create_info(list(channels), 250.0, ["eeg"] * 32)
    info.set_montage(mne.channels.make_standard_montage("standard_1020"),
                    on_missing="ignore")
    epochs = mne.EpochsArray(filtered_uv * 1e-6, info,
                             tmin=0, baseline=None, verbose="ERROR")
    epochs.info["bads"] = list(bads)
    if bads:
        epochs.interpolate_bads(reset_bads=True, verbose="ERROR")
    fit_epochs = epochs[train_idx]
    seed = 20260926 + int(sid.split("-")[1])
    ica = mne.preprocessing.ICA(n_components=31 - len(bads), method="fastica",
                                random_state=seed, max_iter=1000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(fit_epochs, decim=2, verbose="ERROR")
        idx1, scores1 = ica.find_bads_eog(fit_epochs, ch_name="Fp1", verbose="ERROR")
        idx2, scores2 = ica.find_bads_eog(fit_epochs, ch_name="Fp2", verbose="ERROR")
        ranked = sorted(set(idx1) | set(idx2),
                        key=lambda i: max(abs(scores1[i]), abs(scores2[i])),
                        reverse=True)
        excluded = ranked[:2]
        cleaned = epochs.copy()
        ica.apply(cleaned, exclude=excluded, verbose="ERROR")
    warning_text = [str(x.message) for x in caught]
    if ica.n_iter_ >= 1000 or any("did not converge" in x.lower() for x in warning_text):
        raise RuntimeError(f"FastICA did not converge: {ica.n_iter_}, {warning_text}")
    output_uv = cleaned.get_data()[:, scalp_idx, :] * 1e6
    source_uv = epochs.get_data()[:, scalp_idx, :] * 1e6
    if not np.isfinite(output_uv).all():
        raise RuntimeError("nonfinite cleaned EEG")
    ratio = float(np.sqrt(np.mean(output_uv[test_idx] ** 2)) /
                  max(np.sqrt(np.mean(source_uv[test_idx] ** 2)), 1e-12))
    if not 0.05 <= ratio <= 5:
        raise RuntimeError(f"unsafe held-out scalp RMS ratio: {ratio}")
    output_uv -= output_uv.mean(axis=1, keepdims=True)
    resampled = resample_poly(output_uv, 64, 125, axis=-1)
    if resampled.shape != (28, 30, 4096) or not np.isfinite(resampled).all():
        raise RuntimeError("invalid resampled waveform geometry")
    segments = resampled.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    audit = {"subject": sid, "endpoint": endpoint, "fold": fold,
             "train_idx": train_idx.tolist(), "test_idx": test_idx.tolist(),
             "bad_channels": bads, "n_components": int(ica.n_components_),
             "fit_iterations": int(ica.n_iter_),
             "excluded_components": list(map(int, excluded)),
             "heldout_scalp_rms_ratio": ratio, "warnings": warning_text,
             "converged": True, "safe_output": True}
    return segments.astype(np.float32), audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw32-root", type=Path, required=True)
    p.add_argument("--late32-root", type=Path, required=True)
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", choices=PILOT, required=True)
    p.add_argument("--endpoint", choices=("V", "A"), required=True)
    args = p.parse_args()
    allowed = json.loads(args.allocation.read_text(encoding="utf-8"))["development_subjects"]
    if len(allowed) != 20 or args.subject not in allowed:
        raise RuntimeError("outside frozen development allocation")
    raw_meta = json.loads((args.raw32_root / f"{args.subject}.json").read_text(encoding="utf-8"))
    if raw_meta["status"] != "complete" or not raw_meta["aligned_to_prior_late32_cache"]:
        raise RuntimeError("raw32 alignment not certified")
    with np.load(args.raw32_root / f"{args.subject}.npz", allow_pickle=False) as data:
        raw_uv = np.asarray(data["raw_250hz_uv"], dtype=np.float64)
        channels = tuple(str(x) for x in data["canonical_channels"])
        labels = np.asarray(data[f"labels_{args.endpoint}"], dtype=np.int64)
    with np.load(args.late32_root / f"{args.subject}.npz", allow_pickle=False) as base:
        if not np.array_equal(labels, base[f"labels_{args.endpoint}"]):
            raise RuntimeError("labels differ from matched late32 baseline")
    if raw_uv.shape != (28, 32, 8000) or np.bincount(labels, minlength=2).min() < 4:
        raise RuntimeError("invalid raw32 geometry or eligible labels")
    sos = butter(3, [1.0 / 125.0, 45.0 / 125.0], btype="band", output="sos")
    filtered_uv = sosfiltfilt(sos, raw_uv, axis=-1)
    skf = StratifiedKFold(n_splits=4, shuffle=True,
                          random_state=20260926 + int(args.subject.split("-")[1]))
    out = args.output_root / args.endpoint / args.subject
    out.mkdir(parents=True, exist_ok=True)
    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(28), labels)):
        target = out / f"fold{fold}.npz"
        manifest = out / f"fold{fold}.json"
        if target.exists() and manifest.exists():
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            if saved.get("status") == "complete" and saved.get("amendment_id") == AMENDMENT:
                print(f"[fold-ica] skip {args.subject}/{args.endpoint}/fold{fold}", flush=True)
                continue
        try:
            segments, audit = process_fold(filtered_uv, channels, train_idx, test_idx,
                                           args.subject, args.endpoint, fold)
        except Exception as exc:
            failure = {"amendment_id": AMENDMENT, "status": "failed",
                       "subject": args.subject, "endpoint": args.endpoint,
                       "fold": fold, "error": repr(exc)}
            manifest.write_text(json.dumps(failure, indent=2) + "\n", encoding="utf-8")
            raise
        temp = out / f"fold{fold}.tmp.npz"
        np.savez_compressed(temp, clean_segments_uv=segments,
                            labels=labels, channels=np.asarray(channels))
        temp.replace(target)
        audit.update({"amendment_id": AMENDMENT, "status": "complete"})
        manifest.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        print(f"[fold-ica] COMPLETE {args.subject}/{args.endpoint}/fold{fold} "
              f"iter={audit['fit_iterations']} ratio={audit['heldout_scalp_rms_ratio']:.3f}",
              flush=True)


if __name__ == "__main__":
    main()
