#!/usr/bin/env python3
"""Label-blind FACED raw32 ICA convergence audit on three fixed pilot trials."""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt


PILOT = ("sub-000", "sub-001", "sub-041")
METHODS = ("fastica", "infomax_extended")
NONSCALP = {"A1", "A2", "HEOR", "HEOL"}


def prepare_trial(data_uv: np.ndarray, channels: tuple[str, ...]):
    if data_uv.shape != (32, 8000) or len(channels) != 32:
        raise RuntimeError("unexpected raw32 technical geometry")
    sos = butter(3, [1.0 / 125.0, 45.0 / 125.0], btype="band", output="sos")
    filtered = sosfiltfilt(sos, data_uv.astype(np.float64), axis=-1)
    scalp_idx = [i for i, name in enumerate(channels) if name not in NONSCALP]
    if len(scalp_idx) != 30:
        raise RuntimeError("expected 30 scalp channels")
    median_abs = float(np.median(np.abs(filtered[scalp_idx])))
    if median_abs <= 0 or not np.isfinite(median_abs):
        raise RuntimeError("invalid pooled scalp median amplitude")
    fraction = np.mean(np.abs(filtered[scalp_idx]) > 3.0 * median_abs, axis=1)
    bads = [channels[i] for i, value in zip(scalp_idx, fraction) if value > 0.30]
    return filtered, scalp_idx, median_abs, fraction, bads


def make_mne_raw(filtered_uv: np.ndarray, channels: tuple[str, ...], bads: list[str]):
    info = mne.create_info(list(channels), 250.0, ["eeg"] * 32)
    raw = mne.io.RawArray(filtered_uv * 1e-6, info, verbose="ERROR")
    raw.set_montage(mne.channels.make_standard_montage("standard_1020"),
                    on_missing="ignore", verbose="ERROR")
    raw.info["bads"] = bads
    if bads:
        raw.interpolate_bads(reset_bads=True, verbose="ERROR")
    return raw


def audit_method(raw: mne.io.BaseRaw, method: str, seed: int,
                 n_components: int, scalp_idx: list[int]) -> dict:
    config = {"n_components": n_components, "random_state": seed, "max_iter": 1000}
    if method == "fastica":
        config["method"] = "fastica"
    else:
        config["method"] = "infomax"
        config["fit_params"] = {"extended": True}
    ica = mne.preprocessing.ICA(**config)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ica.fit(raw.copy(), verbose="ERROR")
        idx1, score1 = ica.find_bads_eog(raw, ch_name="Fp1", verbose="ERROR")
        idx2, score2 = ica.find_bads_eog(raw, ch_name="Fp2", verbose="ERROR")
        candidates = set(idx1) | set(idx2)
        ranked = sorted(candidates,
                        key=lambda i: max(abs(score1[i]), abs(score2[i])),
                        reverse=True)
        excluded = ranked[:2]
        cleaned = raw.copy()
        ica.apply(cleaned, exclude=excluded, verbose="ERROR")
    warnings_text = [str(item.message) for item in caught]
    before = raw.get_data(picks=scalp_idx)
    after = cleaned.get_data(picks=scalp_idx)
    before_rms = float(np.sqrt(np.mean(before ** 2)))
    after_rms = float(np.sqrt(np.mean(after ** 2)))
    ratio = after_rms / max(before_rms, 1e-12)
    converged = (ica.n_iter_ < 1000 and
                 not any("did not converge" in item.lower() for item in warnings_text))
    safe_output = (np.isfinite(after).all() and 0.05 <= ratio <= 5.0)
    return {
        "method": method, "seed": seed,
        "n_components_requested": n_components,
        "n_components_fitted": int(ica.n_components_),
        "iterations": int(ica.n_iter_),
        "converged": bool(converged),
        "safe_output": bool(safe_output),
        "excluded_components": list(map(int, excluded)),
        "eog_candidates_fp1": list(map(int, idx1)),
        "eog_candidates_fp2": list(map(int, idx2)),
        "scalp_rms_ratio_after_before": ratio,
        "warnings": warnings_text,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw32-root", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    args = p.parse_args()
    rows = {}
    for sid in PILOT:
        manifest = json.loads((args.raw32_root / f"{sid}.json").read_text(encoding="utf-8"))
        if manifest["status"] != "complete" or not manifest["aligned_to_prior_late32_cache"]:
            raise RuntimeError(f"unaligned raw32 cache for {sid}")
        with np.load(args.raw32_root / f"{sid}.npz", allow_pickle=False) as data:
            trial = np.asarray(data["raw_250hz_uv"][0], dtype=np.float64)
            channels = tuple(str(c) for c in data["canonical_channels"])
        filtered, scalp_idx, median_abs, fraction, bads = prepare_trial(trial, channels)
        row = {
            "subject": sid, "trial_index": 0,
            "video_index": manifest["video_windows"][0]["video_index"],
            "pooled_scalp_median_abs_uv": median_abs,
            "bad_channel_fraction_gt_3x_median": {
                channels[i]: float(value) for i, value in zip(scalp_idx, fraction)},
            "bad_channels": bads,
            "bad_channel_limit_pass": len(bads) <= 3,
            "methods": {},
        }
        if len(bads) <= 3:
            raw = make_mne_raw(filtered, channels, bads)
            n_components = 31 - len(bads)
            for method in METHODS:
                seed = 20260926 + int(sid.split("-")[1])
                try:
                    row["methods"][method] = audit_method(
                        raw, method, seed, n_components, scalp_idx)
                except Exception as exc:
                    row["methods"][method] = {"method": method, "error": repr(exc),
                                              "converged": False, "safe_output": False}
                print(f"[ica-method] {sid} {method} "
                      f"converged={row['methods'][method]['converged']} "
                      f"safe={row['methods'][method]['safe_output']}", flush=True)
        rows[sid] = row
    selected = None
    for method in METHODS:
        if all(rows[sid]["bad_channel_limit_pass"] and
               rows[sid]["methods"][method]["converged"] and
               rows[sid]["methods"][method]["safe_output"]
               for sid in PILOT):
            selected = method
            break
    payload = {
        "amendment_id": "emotion_faced_v1_raw32_technical_pilot_20260926",
        "stage": "label-blind technical method selection on fixed development trials",
        "subjects": list(PILOT), "methods_in_priority_order": list(METHODS),
        "selected_method": selected,
        "technical_gate_pass": selected is not None,
        "confirmation_access": False,
        "subject_rows": rows,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED raw32 ICA label-blind technical smoke", "",
             "Only trial 0 of the three preallocated development pilot subjects was used. "
             "No decoder, label outcome, confirmation EEG or reserve EEG influenced method selection.", "",
             "| Subject | Bad scalp channels | FastICA convergence | Extended Infomax convergence |",
             "|---|---|:---:|:---:|"]
    for sid in PILOT:
        row = rows[sid]
        fast = row["methods"].get("fastica", {})
        info = row["methods"].get("infomax_extended", {})
        lines.append(f"| {sid} | {', '.join(row['bad_channels']) or 'none'} | "
                     f"{'yes' if fast.get('converged') and fast.get('safe_output') else 'no'} | "
                     f"{'yes' if info.get('converged') and info.get('safe_output') else 'no'} |")
    lines.extend(["", f"Selected method: {selected or 'none'}; "
                  f"technical gate: {'PASS' if selected else 'FAIL'}.", ""])
    (args.output_root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
