#!/usr/bin/env python3
"""Build a test-blind, stage-balanced sleep denoiser adaptation corpus."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from scipy.stats import rankdata


def stable_seed(base: int, text: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{base}/{text}".encode()).digest()[:8], "little") % (2**32)


def time_quality(x: np.ndarray) -> np.ndarray:
    """Five conservative technical-artifact features for [N,200] uV windows."""
    x = np.asarray(x, dtype=np.float64)
    eps = np.finfo(float).eps
    absx = np.abs(x)
    rms = np.sqrt(np.mean(x * x, axis=1))
    dx = np.diff(x, axis=1)
    derivative = np.sqrt(np.mean(dx * dx, axis=1)) / np.maximum(rms, eps)
    medabs = np.median(absx, axis=1)
    tail = np.mean(absx > 5.0 * np.maximum(medabs[:, None], eps), axis=1)
    flat = np.mean(np.abs(dx) <= 1e-6 * np.maximum(rms[:, None], eps), axis=1)
    centered = x - np.mean(x, axis=1, keepdims=True)
    m2 = np.mean(centered * centered, axis=1)
    kurt = np.maximum(np.mean(centered**4, axis=1) / np.maximum(m2 * m2, eps) - 3.0, 0.0)
    return np.column_stack((np.log1p(np.ptp(x, axis=1)), derivative, kurt, tail, flat))


def stage_percentile_score(features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    score = np.empty(len(labels), dtype=np.float64)
    for stage in range(5):
        idx = np.flatnonzero(labels == stage)
        block = features[idx]
        ranks = np.column_stack([rankdata(block[:, j], method="average") / len(idx)
                                 for j in range(block.shape[1])])
        score[idx] = np.mean(ranks, axis=1)
    return score


def capped_select(indices: np.ndarray, recording: np.ndarray, n: int, cap: int,
                  score: np.ndarray | None, seed: int) -> np.ndarray:
    if score is None:
        order = np.random.default_rng(seed).permutation(indices)
    else:
        order = indices[np.argsort(score[indices], kind="stable")]
    selected, counts = [], {}
    for i in order:
        rec = str(recording[i])
        if counts.get(rec, 0) >= cap:
            continue
        selected.append(int(i)); counts[rec] = counts.get(rec, 0) + 1
        if len(selected) == n:
            return np.asarray(selected, dtype=np.int64)
    raise RuntimeError(f"cannot select {n} with cap={cap}; got {len(selected)}")


def collect(project: Path, persons: list[int], max_per_recording: int, seed: int):
    sys.path.insert(0, str(project))
    from tasks.sleep.loader_npz import load_recording, recordings_of_person
    windows, labels, recordings, epochs, offsets = [], [], [], [], []
    for person in persons:
        for rec in recordings_of_person("sleepedf78", person):
            x, y, _ = load_recording("sleepedf78", rec)
            rng = np.random.default_rng(stable_seed(seed, rec))
            # Approximately stage-balanced candidate sampling per recording.
            per_stage = max(1, math.ceil(max_per_recording / 5))
            chosen = []
            for stage in range(5):
                ids = np.flatnonzero(y == stage)
                k = min(len(ids), per_stage)
                if k:
                    chosen.extend(rng.choice(ids, k, replace=False).tolist())
            if len(chosen) > max_per_recording:
                chosen = rng.choice(chosen, max_per_recording, replace=False).tolist()
            chosen = np.sort(np.asarray(chosen, dtype=np.int64))
            offs = rng.integers(0, x.shape[1] - 200 + 1, size=len(chosen))
            for e, off in zip(chosen, offs):
                windows.append(np.asarray(x[e, off:off + 200], dtype=np.float32))
                labels.append(int(y[e])); recordings.append(rec)
                epochs.append(int(e)); offsets.append(int(off))
            print(f"[sleep-corpus] {rec}: {len(chosen)} candidates", flush=True)
    return (np.stack(windows), np.asarray(labels, dtype=np.int8),
            np.asarray(recordings), np.asarray(epochs), np.asarray(offsets))


def to_256(x: np.ndarray) -> np.ndarray:
    y = resample_poly(x, 64, 25, axis=-1).astype(np.float32)
    if y.shape[1] != 512:
        raise AssertionError(y.shape)
    return y[:, None, :]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    pbytes = a.protocol.read_bytes(); p = json.loads(pbytes)
    sys.path.insert(0, str(a.project))
    from tasks.sleep.loader_npz import subject_wise_folds
    fold = subject_wise_folds(p["dataset"])[p["fold"] - 1]
    train_people, val_people = fold["train_persons"], fold["val_persons"]
    if set(train_people) & set(val_people) or set(train_people) & set(fold["test_persons"]):
        raise AssertionError("partition overlap")

    c = p["candidate_sampling"]
    X, y, rec, epoch, off = collect(a.project, train_people,
                                     c["max_epochs_per_training_recording"], p["seed"])
    feat = time_quality(X); score = stage_percentile_score(feat, y)
    t = p["training"]; per_stage = t["windows_per_stage"]; cap = t["max_selected_windows_per_recording_per_arm"]
    all_idx, quality_idx = [], []
    for stage in range(5):
        ids = np.flatnonzero(y == stage)
        all_idx.append(capped_select(ids, rec, per_stage, cap, None,
                                     stable_seed(p["seed"], f"all/stage/{stage}")))
        quality_idx.append(capped_select(ids, rec, per_stage, cap, score,
                                         stable_seed(p["seed"], f"quality/stage/{stage}")))
    all_idx, quality_idx = np.concatenate(all_idx), np.concatenate(quality_idx)

    val_candidates = int(c.get("max_epochs_per_validation_recording", 256))
    VX, Vy, Vrec, Vepoch, Voff = collect(a.project, val_people, val_candidates, p["seed"] + 1)
    val_idx = []
    val_cap = int(t.get("max_selected_validation_windows_per_recording", 64))
    for stage in range(5):
        ids = np.flatnonzero(Vy == stage)
        val_idx.append(capped_select(ids, Vrec, t["validation_windows_per_stage"], val_cap,
                                     None, stable_seed(p["seed"], f"val/stage/{stage}")))
    val_idx = np.concatenate(val_idx)

    out_npz = a.out_dir / "corpus.npz"
    np.savez_compressed(
        out_npz,
        X_all=to_256(X[all_idx]), y_all=y[all_idx], rec_all=rec[all_idx],
        epoch_all=epoch[all_idx], offset_all=off[all_idx], quality_score_all=score[all_idx],
        X_quality=to_256(X[quality_idx]), y_quality=y[quality_idx], rec_quality=rec[quality_idx],
        epoch_quality=epoch[quality_idx], offset_quality=off[quality_idx], quality_score_quality=score[quality_idx],
        X_val=to_256(VX[val_idx]), y_val=Vy[val_idx], rec_val=Vrec[val_idx],
        epoch_val=Vepoch[val_idx], offset_val=Voff[val_idx],
    )
    manifest = {
        "protocol_id": p["protocol_id"],
        "protocol_sha256": hashlib.sha256(pbytes).hexdigest(),
        "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "corpus_sha256": hashlib.sha256(out_npz.read_bytes()).hexdigest(),
        "train_persons": train_people, "val_persons": val_people,
        "test_persons_not_read": fold["test_persons"],
        "shapes": {"all": list(to_256(X[all_idx]).shape),
                   "quality": list(to_256(X[quality_idx]).shape),
                   "val": list(to_256(VX[val_idx]).shape)},
        "stage_counts": {
            "all": np.bincount(y[all_idx], minlength=5).tolist(),
            "quality": np.bincount(y[quality_idx], minlength=5).tolist(),
            "val": np.bincount(Vy[val_idx], minlength=5).tolist(),
        },
        "quality_score_median": {"all": float(np.median(score[all_idx])),
                                 "quality": float(np.median(score[quality_idx]))},
        "recording_counts": {"all": int(len(np.unique(rec[all_idx]))),
                             "quality": int(len(np.unique(rec[quality_idx]))),
                             "val": int(len(np.unique(Vrec[val_idx])))},
    }
    (a.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
