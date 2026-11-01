#!/usr/bin/env python3
"""Prepare FACED train-partition replace50/concat50 decoder variants."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np


NOISES = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)
MASTER_SEED = 20260926


def stable_seed(*parts: object) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-root", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--subject", required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.benchmark_root))
    from utils.noise_injector_v2 import NoiseInjectorV2

    sid = args.subject
    if args.cache.name != f"{sid}.npz":
        raise RuntimeError("cache path/subject mismatch")
    with np.load(args.cache, allow_pickle=False) as data:
        raw = np.asarray(data["raw_resampled_uv"], dtype=np.float32)
        clean_segments = np.asarray(data["clean_segments_uv"], dtype=np.float32)
        channels = [str(x) for x in data["channels"]]
    if raw.shape != (28, 30, 4096) or clean_segments.shape != (28, 8, 30, 512):
        raise RuntimeError(f"unexpected FACED cache shapes {raw.shape} {clean_segments.shape}")
    clean = clean_segments.transpose(0, 2, 1, 3).reshape(28, 30, 4096)
    variant = clean.copy()
    rng = np.random.default_rng(stable_seed(MASTER_SEED, "FACED", sid, "train_assignment"))
    trial_indices = rng.permutation(28)[:14]
    conditions = list(product(NOISES, SNRS))
    conditions = [conditions[i % len(conditions)] for i in range(14)]
    rng.shuffle(conditions)
    assignment = {int(trial): (noise, float(snr))
                  for trial, (noise, snr) in zip(trial_indices, conditions)}
    injector = NoiseInjectorV2(
        sfreq=128.0,
        seed=stable_seed(MASTER_SEED, "FACED", sid, "train_injector"),
        artifact_partition="train", split_seed=1, channel_names=channels)
    mismatches = {}
    for noise in NOISES:
        injected = injector.inject_dB(
            raw, noise, snr_db=list(SNRS),
            seed=stable_seed(MASTER_SEED, "FACED", sid, "train", noise))
        actual_clean = np.asarray(injected["clean"][:28], dtype=np.float32)
        mismatch = float(np.max(np.abs(actual_clean - clean)))
        mismatches[noise] = mismatch
        if not np.allclose(actual_clean, clean, rtol=2e-5, atol=2e-5):
            raise RuntimeError(f"injector clean mismatch {sid} {noise}: {mismatch}")
        for snr_index, snr in enumerate(SNRS):
            selected = [trial for trial, condition in assignment.items()
                        if condition == (noise, snr)]
            if selected:
                noisy = injected["noisy"][snr_index * 28:(snr_index + 1) * 28]
                variant[selected] = noisy[selected]
        del injected
    variant_segments = variant.reshape(28, 30, 8, 512).transpose(0, 2, 1, 3)
    args.output_root.mkdir(parents=True, exist_ok=True)
    target = args.output_root / f"{sid}.npz"
    temp = args.output_root / f"{sid}.tmp.npz"
    np.savez_compressed(temp, variant_segments_uv=variant_segments)
    temp.replace(target)
    manifest = {
        "subject": sid, "status": "complete",
        "source_cache": str(args.cache),
        "source_cache_sha256": sha256(args.cache),
        "variant_sha256": sha256(target),
        "assignment": {str(k): {"noise": v[0], "snr_db": v[1]}
                       for k, v in sorted(assignment.items())},
        "n_assigned_trials": len(assignment),
        "clean_filter_max_abs_mismatch_by_artifact": mismatches,
        "variant_shape": list(variant_segments.shape),
        "artifact_partition": "train",
        "test_artifact_partition_not_accessed": True,
    }
    (args.output_root / f"{sid}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[variant] COMPLETE {sid} n_assigned={len(assignment)} "
          f"max_mismatch={max(mismatches.values()):.6g}", flush=True)


if __name__ == "__main__":
    main()
