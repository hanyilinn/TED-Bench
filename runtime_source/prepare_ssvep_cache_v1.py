#!/usr/bin/env python3
"""SSVEP clean-trial cache preparation (per subject) for the artifact-eval branch.

Mirrors the durable, content-verified cache idiom of run_clean_cross_session /
prepared_cache_v4: one directory per subject with an atomic manifest and hashed
arrays. The cache stores a single 256 Hz, 9-channel (posterior montage), broad
[1,100] Hz clean version of every trial, block-major. Decoders apply their own
narrower filters at decode time (FBCCA butter10 sub-bands up to 96 Hz,
CNN-Former butter6 6-50/14-50/22-50), so nothing above the common cache band is
thrown away and the pipeline clean reference stays comparable to offline FBCCA.

Layout per subject directory: manifest.json, trials_clean.npy, labels.npy,
block_ids.npy. One subject = one split of the later artifact-eval runner; the
last block is held out as the test block (bench block 5 of 6, BETA block 3 of 4),
matching the cross-block protocol the original CNN-Former was trained under.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import scipy.signal
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from protocols.experiment_v2 import _stable_seed
from tasks.ssvep import loader as ssvep
from utils.noise_injector_v2 import _apply_filter, _design_bandpass
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    array_record,
    exclusive_lock,
    joint_record_hash,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)

PIPELINE_REVISION = "ssvep_clean_cache_v1"
TARGET_SFREQ = 256
BANDPASS_HZ = [1.0, 100.0]
BANDPASS_ORDER = 3
MONTAGE_REVISION = "ssvep_posterior9_v1"
TRIALS_PER_BLOCK = 40
N_CLASSES = 40
# Decode-window geometry (seconds from trial start). The cache itself stores full
# trials; these constants are recorded so the runner/decoders agree on slicing.
DECODE_OFFSET_S = ssvep.STIM_ONSET_S + ssvep.LATENCY_S  # 0.64 s

# number of blocks per dataset task
N_BLOCKS = {"ssvep_bench": 6, "ssvep_beta": 4}
N_SUBJECTS = {"ssvep_bench": ssvep.BENCH_SUBJECTS, "ssvep_beta": ssvep.BETA_SUBJECTS}


def _subject_id(subject_index: int) -> str:
    return f"S{subject_index:02d}"


def _resample_time(data: np.ndarray, up: int = TARGET_SFREQ, down: int = ssvep.FS) -> np.ndarray:
    """Resample trailing time axis to TARGET_SFREQ (256/250 rational)."""
    return resample_poly(np.asarray(data, dtype=np.float64), up=up, down=down, axis=-1)


def _block_major(
    montage: np.ndarray,  # (9, T, trials_per_block, n_blocks) after montage slice
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten (ch, time, target, block) into block-major rows.

    Returns trials[block*40+target, ch, time], labels, block_ids.
    """
    # montage has axes (channel, time, target, block) -> transpose to
    # (block, target, channel, time) and reshape rows block-major.
    moved = np.transpose(montage, (3, 2, 0, 1))
    n_blocks = moved.shape[0]
    n_trials = n_blocks * TRIALS_PER_BLOCK
    trials = moved.reshape(n_trials, moved.shape[2], moved.shape[3])
    labels = np.tile(np.arange(TRIALS_PER_BLOCK, dtype=np.int64), n_blocks)
    block_ids = np.repeat(np.arange(n_blocks, dtype=np.int64), TRIALS_PER_BLOCK)
    return trials, labels, block_ids


def _subject_identity(dataset: str, subject: int, n_time: int) -> Dict[str, Any]:
    # n_time here is the *resampled* @256 length (1536/768/1024). BETA's short
    # stimulus group (raw T=750) becomes 768 @256; the long group (raw T=1000)
    # becomes 1024. The threshold therefore compares against 768, not 750.
    stim_len = 5.0 if dataset == "ssvep_bench" else (2.0 if n_time <= 768 else 3.0)
    return {
        "pipeline_revision": PIPELINE_REVISION,
        "dataset": dataset,
        "subject": _subject_id(subject),
        "target_sfreq_hz": TARGET_SFREQ,
        "resample": "poly256_over_250",
        "bandpass_hz": BANDPASS_HZ,
        "bandpass_order": BANDPASS_ORDER,
        "montage_revision": MONTAGE_REVISION,
        "channel_names": ssvep.CHANNEL_NAMES,
        "montage_rows": ssvep.MONTAGE_ROWS,
        "n_blocks": N_BLOCKS[dataset],
        "trials_per_block": TRIALS_PER_BLOCK,
        "n_time": int(n_time),
        "stim_onset_s": ssvep.STIM_ONSET_S,
        "latency_s": ssvep.LATENCY_S,
        "stim_len_s": stim_len,
    }


def _load_raw_subject(dataset: str, subject: int):
    """Return a canonical montage-sliced (ch=9, T, ...) raw trial cube + metadata."""
    if dataset == "ssvep_bench":
        raw, freqs = ssvep.load_bench_subject(subject)   # (64,1500,40,6)
        montage = raw[ssvep.MONTAGE_ROWS, :, :, :]        # (9,1500,40,6) target x block
        n_blocks = 6
        source_path = f"{ssvep.BENCH_DIR}/S{subject}.mat"
    else:
        raw, freqs, stim_len = ssvep.load_beta_subject(subject)  # (64,T,4,40)
        # BETA axis order is (ch, time, block, condition): bring to the canonical
        # (ch, time, target, block) used by _block_major.
        montage = raw[ssvep.MONTAGE_ROWS, :, :, :].transpose(0, 1, 3, 2)
        n_blocks = 4
        source_path = f"{ssvep.BETA_DIR}/S{subject}.mat"
    freqs = np.asarray(freqs, dtype=np.float64)
    return montage, freqs, n_blocks, source_path


def _cached_manifest(subject_dir: Path, expected_identity: Dict[str, Any]) -> Dict[str, Any]:
    """Load + structurally verify a subject manifest without touching its arrays."""
    manifest_path = subject_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete" or manifest.get("identity") != expected_identity:
        raise ValueError(f"SSVEP cache identity mismatch: {subject_dir}")
    if manifest.get("joint_contract_sha256") != joint_record_hash(
        manifest["arrays"], ("trials_clean", "labels", "block_ids")
    ):
        raise ValueError(f"SSVEP joint contract mismatch: {subject_dir}")
    return manifest


def build_subject_cache(dataset: str, subject: int, cache_root: Path) -> Path:
    """Build (or verify) one subject's clean cache; returns its directory."""
    if dataset not in N_BLOCKS:
        raise ValueError(f"Unknown ssvep dataset: {dataset}")
    montage, freqs, n_blocks, source_path = _load_raw_subject(dataset, subject)
    trials_raw, labels, block_ids = _block_major(montage)
    del montage
    resampled = _resample_time(trials_raw)                      # (rows, 9, n_time@256)
    bandpass = _design_bandpass(BANDPASS_HZ[0], BANDPASS_HZ[1], TARGET_SFREQ, order=BANDPASS_ORDER)
    trials = _apply_filter(resampled, bandpass).astype(np.float32, copy=False)
    del resampled, trials_raw
    n_time = trials.shape[-1]
    identity = _subject_identity(dataset, subject, n_time)

    subject_dir = cache_root / dataset / _subject_id(subject)
    manifest_path = subject_dir / "manifest.json"
    if manifest_path.is_file():
        _cached_manifest(subject_dir, identity)
        return subject_dir

    subject_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(subject_dir / ".build.lock", wait=True):
        if manifest_path.is_file():
            _cached_manifest(subject_dir, identity)
            return subject_dir
        values = {
            "trials_clean": trials,
            "labels": labels.astype(np.int64, copy=False),
            "block_ids": block_ids.astype(np.int64, copy=False),
        }
        records = {
            name: atomic_save_array(value, subject_dir / f"{name}.npy")
            for name, value in values.items()
        }
        ordered = ("trials_clean", "labels", "block_ids")
        sources = [{
            "path": str(source_path),
            "sha256": sha256_file(source_path),
            "n_trials": int(len(labels)),
            "freqs": [float(f) for f in freqs],
            "freqs_sha256": sha256_array(freqs),
        }]
        manifest = {
            "status": "complete",
            "identity": identity,
            "sources": sources,
            "arrays": records,
            "joint_contract_sha256": joint_record_hash(records, ordered),
            "freqs": [float(f) for f in freqs],
            "created_at": datetime.now().isoformat(),
        }
        atomic_json_dump(manifest, manifest_path)
    _cached_manifest(subject_dir, identity)
    return subject_dir


def load_subject_cache(
    dataset: str, subject: str, cache_root: Path, verify: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Read a prepared subject's arrays + manifest (verifying contract)."""
    subject_index = int(subject[1:])
    subject_dir = cache_root / dataset / subject
    if not (subject_dir / "manifest.json").is_file():
        raise FileNotFoundError(f"SSVEP cache missing: {subject_dir}")
    stored_n_time = None
    manifest_path = subject_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise RuntimeError(f"SSVEP cache incomplete: {subject_dir}")
    stored_n_time = manifest["identity"].get("n_time")
    expected_full = _subject_identity(dataset, subject_index, stored_n_time)
    _cached_manifest(subject_dir, expected_full)
    arrays = {
        name: load_array(subject_dir, record, verify_hash=verify)
        for name, record in manifest["arrays"].items()
    }
    return arrays, manifest


def make_split(
    arrays: Dict[str, np.ndarray],
    manifest: Dict[str, Any],
    cache_root: Path,
    split_seed: int = 42,
    model_seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Carve one subject's trials into fit/val/test by whole recording blocks.

    Test is the last block (bench block 5, BETA block 3); the block before it is
    held out as validation (bench block 4, BETA block 2); the remaining earlier
    blocks are fit. Every block contains exactly one trial per class, so each of
    the three subsets is class-balanced (fit bench 160 / BETA 80, val 40, test
    40). A whole-block val (rather than the MI trial-level 20% carve) is required
    because BETA leaves only 3 trials per class after the test block -- a 20%
    stratified holdout of 120 trials cannot cover 40 classes. The held-out val
    block is unseen during fit, giving CNN-Former's early stopping a genuine
    cross-block generalisation signal (the same structure as the test block).
    """
    trials = np.asarray(arrays["trials_clean"], dtype=np.float32)
    labels = np.asarray(arrays["labels"]).astype(np.int64, copy=False)
    block_ids = np.asarray(arrays["block_ids"]).astype(np.int64, copy=False)
    n_blocks = int(np.max(block_ids)) + 1
    test_block = n_blocks - 1
    val_block = n_blocks - 2

    is_fit = (block_ids < val_block) & ~(block_ids == test_block)
    is_val = block_ids == val_block
    is_test = block_ids == test_block

    data = {
        "X_fit": np.asarray(trials[is_fit], dtype=np.float32),
        "y_fit": np.asarray(labels[is_fit], dtype=np.int64),
        "X_val": np.asarray(trials[is_val], dtype=np.float32),
        "y_val": np.asarray(labels[is_val], dtype=np.int64),
        "X_test": np.asarray(trials[is_test], dtype=np.float32),
        "y_test": np.asarray(labels[is_test], dtype=np.int64),
    }

    identity = manifest["identity"]
    split_meta = {
        "cache_root": str(cache_root),
        "cache_identity": identity,
        "joint_contract_sha256": manifest.get("joint_contract_sha256"),
        "montage_revision": identity["montage_revision"],
        "channels": identity["channel_names"],
        "freqs": [float(v) for v in manifest["freqs"]],
        "n_blocks": int(identity["n_blocks"]),
        "val_split": "whole_block",
        "fit_blocks": [int(b) for b in range(val_block)],
        "test_block": int(test_block),
        "val_block": int(val_block),
        "stim_onset_s": float(identity["stim_onset_s"]),
        "latency_s": float(identity["latency_s"]),
        "stim_len_s": float(identity["stim_len_s"]),
        "sfreq": float(identity["target_sfreq_hz"]),
        "fold_seed": int(_stable_seed(model_seed, identity["dataset"], identity["subject"])),
        "fit_blocks_sha256": sha256_array(np.asarray(sorted(set(block_ids[is_fit].tolist())))),
        "validation_block_sha256": sha256_array(np.asarray([val_block], dtype=np.int64)),
        "test_block_sha256": sha256_array(np.asarray([test_block], dtype=np.int64)),
    }
    return data, split_meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=tuple(N_BLOCKS), required=True)
    parser.add_argument("--subjects", nargs="+", default=None,
                        help="subject indices to build (default: all)")
    parser.add_argument("--cache-dir", type=Path,
                        default=Path("prepared_cache_ssvep_v1"))
    args = parser.parse_args()
    if args.subjects is None:
        subject_indices = range(1, N_SUBJECTS[args.task] + 1)
    else:
        subject_indices = [int(s) for s in args.subjects]
    for subject_index in subject_indices:
        subject_dir = build_subject_cache(args.task, subject_index, args.cache_dir)
        print(f"complete {args.task}/{_subject_id(subject_index)} -> {subject_dir}", flush=True)


if __name__ == "__main__":
    main()
