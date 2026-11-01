#!/usr/bin/env python3
"""Label-blind, training-trials-only ICA technical audit on three FACED subjects."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from audit_emotion_faced_v1_raw32_ica_methods import PILOT, NONSCALP


METHODS = ("fastica", "infomax_extended")


def prepare(data_uv, channels):
    if data_uv.shape != (28, 32, 8000) or len(channels) != 32:
        raise RuntimeError("unexpected raw32 pilot dimensions")
    sos = butter(3, [1.0 / 125.0, 45.0 / 125.0], btype="band", output="sos")
    filtered_uv = sosfiltfilt(sos, data_uv.astype(np.float64), axis=-1)
    if not np.isfinite(filtered_uv).all():
        raise RuntimeError("nonfinite EEG")
    scalp_idx = [i for i, ch in enumerate(channels) if ch not in NONSCALP]
    if len(scalp_idx) != 30:
        raise RuntimeError("expected 30 scalp channels")
    train_rms = np.sqrt(np.mean(filtered_uv[1:, scalp_idx, :] ** 2,
                                axis=(0, 2)))
    bads = [channels[i] for i, value in zip(scalp_idx, train_rms)
            if value < 0.1 or value > 150.0]
    info = mne.create_info(list(channels), 250.0, ["eeg"] * 32)
    info.set_montage(mne.channels.make_standard_montage("standard_1020"),
                    on_missing="ignore")
    train = mne.EpochsArray(filtered_uv[1:] * 1e-6, info,
                            tmin=0, baseline=None, verbose="ERROR")
    heldout = mne.EpochsArray(filtered_uv[:1] * 1e-6, info,
                              tmin=0, baseline=None, verbose="ERROR")
    train.info["bads"] = list(bads)
    heldout.info["bads"] = list(bads)
    if bads:
        train.interpolate_bads(reset_bads=True, verbose="ERROR")
        heldout.interpolate_bads(reset_bads=True, verbose="ERROR")
    return train, heldout, scalp_idx, train_rms, bads


def audit(train, heldout, scalp_idx, method, sid, n_components):
    config = {"n_components": n_components, "random_state": 20260926 +
              int(sid.split("-")[1]), "max_iter": 1000}
    if method == "fastica":
        config["method"] = "fastica"
    else:
        config["method"] = "infomax"
        config["fit_params"] = {"extended": True}
    ica = mne.preprocessing.ICA(**config)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(train, decim=2, verbose="ERROR")
        idx1, scores1 = ica.find_bads_eog(train, ch_name="Fp1", verbose="ERROR")
        idx2, scores2 = ica.find_bads_eog(train, ch_name="Fp2", verbose="ERROR")
        ranked = sorted(set(idx1) | set(idx2),
                        key=lambda i: max(abs(scores1[i]), abs(scores2[i])),
                        reverse=True)
        excluded = ranked[:2]
        cleaned = heldout.copy()
        ica.apply(cleaned, exclude=excluded, verbose="ERROR")
    warnings_text = [str(x.message) for x in caught]
    before = heldout.get_data(picks=scalp_idx)
    after = cleaned.get_data(picks=scalp_idx)
    before_rms = float(np.sqrt(np.mean(before ** 2)))
    after_rms = float(np.sqrt(np.mean(after ** 2)))
    ratio = after_rms / max(before_rms, 1e-12)
    converged = (ica.n_iter_ < 1000 and not any(
        "did not converge" in x.lower() for x in warnings_text))
    safe = bool(np.isfinite(after).all() and 0.05 <= ratio <= 5)
    return {"method": method, "n_components_requested": n_components,
            "n_components_fitted": int(ica.n_components_),
            "iterations": int(ica.n_iter_), "converged": bool(converged),
            "safe_output": safe, "heldout_scalp_rms_ratio": ratio,
            "excluded_components": list(map(int, excluded)),
            "warnings": warnings_text}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw32-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    prepared, rows = {}, {}
    for sid in PILOT:
        meta = json.loads((args.raw32_root / f"{sid}.json").read_text(encoding="utf-8"))
        if meta["status"] != "complete" or not meta["aligned_to_prior_late32_cache"]:
            raise RuntimeError(f"unaligned raw32 cache: {sid}")
        with np.load(args.raw32_root / f"{sid}.npz", allow_pickle=False) as data:
            raw = np.asarray(data["raw_250hz_uv"])
            channels = tuple(str(x) for x in data["canonical_channels"])
        train, heldout, scalp_idx, train_rms, bads = prepare(raw, channels)
        rows[sid] = {"subject": sid, "fit_trials": list(range(1, 28)),
                     "heldout_trial": 0, "heldout_video_index":
                     meta["video_windows"][0]["video_index"],
                     "train_scalp_rms_uv": {channels[i]: float(x)
                                            for i, x in zip(scalp_idx, train_rms)},
                     "bad_channels": bads, "bad_channel_limit_pass": len(bads) <= 3,
                     "methods": {}}
        prepared[sid] = train, heldout, scalp_idx, 31 - len(bads)
    selected = None
    for method in METHODS:
        for sid in PILOT:
            if not rows[sid]["bad_channel_limit_pass"]:
                continue
            train, heldout, scalp_idx, n_components = prepared[sid]
            try:
                row = audit(train, heldout, scalp_idx, method, sid, n_components)
            except Exception as exc:
                row = {"method": method, "error": repr(exc),
                       "converged": False, "safe_output": False}
            rows[sid]["methods"][method] = row
            print(f"[recording-ica] {sid} {method} "
                  f"converged={row['converged']} safe={row['safe_output']}",
                  flush=True)
        if all(rows[sid]["bad_channel_limit_pass"] and
               rows[sid]["methods"].get(method, {}).get("converged") and
               rows[sid]["methods"].get(method, {}).get("safe_output")
               for sid in PILOT):
            selected = method
            break
    result = {"amendment_id": "emotion_faced_v1_recording_ica_technical_20260926",
              "stage": "training-trial-only ICA technical smoke",
              "subjects": list(PILOT), "selected_method": selected,
              "technical_gate_pass": selected is not None,
              "confirmation_access": False, "subject_rows": rows}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED recording-level ICA label-blind technical smoke", "",
             "ICA fitted on trials 1–27 and applied to trial 0. No ratings, "
             "decoder outcomes or confirmation EEG used.", "",
             "| Subject | Bad channels | FastICA | Extended Infomax |",
             "|---|---|:---:|:---:|"]
    for sid in PILOT:
        row = rows[sid]
        verdict = lambda m: "pass" if row["methods"].get(m, {}).get("converged") and row["methods"].get(m, {}).get("safe_output") else "fail/not run"
        lines.append(f"| {sid} | {', '.join(row['bad_channels']) or 'none'} | "
                     f"{verdict('fastica')} | {verdict('infomax_extended')} |")
    lines.extend(["", f"Technical gate: {'PASS' if selected else 'FAIL'}; "
                  f"selected method: {selected or 'none'}.", ""])
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
