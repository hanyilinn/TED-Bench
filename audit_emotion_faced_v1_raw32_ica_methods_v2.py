#!/usr/bin/env python3
"""Single label-blind FACED raw32 ICA technical repair; preserve v1 result."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

from audit_emotion_faced_v1_raw32_ica_methods import (
    METHODS, NONSCALP, PILOT, audit_method, make_mne_raw,
)


def prepare_trial(data_uv: np.ndarray, channels: tuple[str, ...]):
    if data_uv.shape != (32, 8000) or len(channels) != 32:
        raise RuntimeError("unexpected raw32 technical geometry")
    sos = butter(3, [1.0 / 125.0, 45.0 / 125.0], btype="band", output="sos")
    filtered = sosfiltfilt(sos, data_uv.astype(np.float64), axis=-1)
    scalp_idx = [i for i, name in enumerate(channels) if name not in NONSCALP]
    if len(scalp_idx) != 30 or not np.isfinite(filtered).all():
        raise RuntimeError("invalid 30-scalp filtered geometry")
    rms = np.sqrt(np.mean(filtered[scalp_idx] ** 2, axis=1))
    bads = [channels[i] for i, value in zip(scalp_idx, rms)
            if value < 0.1 or value > 150.0]
    return filtered, scalp_idx, rms, bads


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
        filtered, scalp_idx, rms, bads = prepare_trial(trial, channels)
        row = {
            "subject": sid, "trial_index": 0,
            "video_index": manifest["video_windows"][0]["video_index"],
            "scalp_rms_uv": {channels[i]: float(value)
                              for i, value in zip(scalp_idx, rms)},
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
                    row["methods"][method] = {
                        "method": method, "error": repr(exc),
                        "converged": False, "safe_output": False,
                    }
                print(f"[ica-method-v2] {sid} {method} "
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
        "amendment_id": "emotion_faced_v1_raw32_technical_pilot_v2_20260926",
        "stage": "single label-blind technical repair on original fixed pilot trials",
        "parent_technical_gate_pass": False,
        "subjects": list(PILOT), "methods_in_priority_order": list(METHODS),
        "selected_method": selected, "technical_gate_pass": selected is not None,
        "confirmation_access": False, "subject_rows": rows,
    }
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# FACED raw32 ICA label-blind technical smoke v2", "",
             "The original v1 technical failure is retained. This single repair checks "
             "only the same three trial-0 signals and cannot establish any decoder result.", "",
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
    report = "\n".join(lines)
    (args.output_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
