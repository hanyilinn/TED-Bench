"""Batch 2.0: Profile all 11 neural denoisers + 5 classical/spatial baselines across 4 task geometries."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    IdentityDenoiser,
    MTBConfig,
    NEURAL_ARCHITECTURES,
    NeuralDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.metrics.efficiency import profile_denoiser

CH22_MI = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
CH9_SSVEP = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]
CH28_DEAP = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "P3", "P7", "PO3", "O1",
    "Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
]

TASK_PROFILES = {
    "mi": {"shape": (16, 22, 1024), "sfreq": 256.0, "channels": CH22_MI},
    "ssvep": {"shape": (16, 9, 1024), "sfreq": 256.0, "channels": CH9_SSVEP},
    "sleep": {"shape": (16, 1, 3000), "sfreq": 100.0, "channels": ["Fpz-Cz"]},
    "emotion": {"shape": (4, 28, 7680), "sfreq": 128.0, "channels": CH28_DEAP},
}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output-dir", type=Path, default=package_root() / "leaderboard")
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()

    cfg = MTBConfig.from_env(legacy_root=args.legacy_root)
    rows: List[Dict[str, object]] = []

    classical_builders = [
        ("Identity", lambda: IdentityDenoiser()),
        ("BandpassNotch", lambda: BandpassNotchDenoiser()),
        ("WaveletBayes", lambda: WaveletBayesDenoiser()),
        ("ASR", lambda: ASRDenoiser()),
        ("ICA_ICLabel", lambda: ICAICLabelDenoiser()),
    ]

    for task_name, spec in TASK_PROFILES.items():
        shape = spec["shape"]
        sfreq = spec["sfreq"]
        channels = spec["channels"]

        # Classical / Spatial (CPU)
        for cname, builder in classical_builders:
            den = builder()
            if den.spatial == "multi_channel" and shape[1] < 2:
                continue
            if cname == "ICA_ICLabel" and shape[1] < 16:
                continue  # ICLabel requires broad scalp coverage (MI 22ch, DEAP 28ch)
            try:
                rec = profile_denoiser(
                    den,
                    shape=shape,
                    sfreq=sfreq,
                    artifact_type="EOG",
                    channel_names=channels,
                    task=task_name,
                    warmup=1,
                    repeats=2 if cname == "ICA_ICLabel" else args.repeats,
                )
                rec.update({"task": task_name, "family": "classical", "device": "cpu"})
                rows.append(rec)
                print(f"[PROF] {task_name:7s} | cpu  | {cname:14s} | {rec['latency_ms_per_trial']:.2f} ms/trial | RTF={rec['realtime_factor']:.4f}", flush=True)
            except Exception as exc:
                print(f"[WARN] {task_name} {cname} failed: {exc}", flush=True)

        # Neural (GPU + CPU for canonical MI geometry)
        devices = [f"cuda:{args.gpu}", "cpu"] if task_name == "mi" else [f"cuda:{args.gpu}"]
        for dev in devices:
            for arch in NEURAL_ARCHITECTURES:
                den = NeuralDenoiser(arch, config=cfg, device=dev)
                try:
                    rec = profile_denoiser(
                        den,
                        shape=shape,
                        sfreq=sfreq,
                        artifact_type="EOG",
                        channel_names=channels,
                        task=task_name,
                        warmup=1,
                        repeats=2 if dev == "cpu" else args.repeats,
                    )
                    rec.update({"task": task_name, "family": "neural", "device": "gpu" if dev.startswith("cuda") else "cpu"})
                    rows.append(rec)
                    pm = f"{rec['num_parameters_m']:.3f}M" if rec["num_parameters_m"] is not None else "n/a"
                    print(f"[PROF] {task_name:7s} | {rec['device']:4s} | {arch:14s} | params={pm} | {rec['latency_ms_per_trial']:.2f} ms/trial | RTF={rec['realtime_factor']:.4f}", flush=True)
                except Exception as exc:
                    print(f"[WARN] {task_name} {dev} {arch} failed: {exc}", flush=True)
                finally:
                    den.clear_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "efficiency_benchmark.json"
    csv_path = args.output_dir / "efficiency_benchmark.csv"
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if rows:
        fieldnames = list(rows[0].keys())
        for r in rows[1:]:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            w = csv.DictWriter(handle, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    print(f"Saved {len(rows)} profiling rows -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
