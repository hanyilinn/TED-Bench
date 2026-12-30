#!/usr/bin/env python3
"""SSVEPformer inter-subject LOSO artifact-removal benchmark shard (Phase-1b).

One shard = one (task, subject) and writes a single resumable manifest under
  results_ssvep_artifact_eval_win1p0_loso/{task}/cross_block/{subject}/.
Only window_s = 1.0 is produced (SSVEPformer's fixed decode window).

Protocol -- inter-subject leave-one-subject-out (LOSO), faithful to Chen et al.
2023 (the model is calibration-free): the decoder for subject s is trained on the
pooled FULL trials of every OTHER subject in the task, then evaluated on the
same last-block 40-trial test set the Phase-1 FBCCA / CNN-Former decoders use, so
the clean / noisy / denoised cells line up with the win1p0 result root. The
decode grid (4 noise types x 3 SNR x 5 denoisers, frozen_clean, signal metrics,
TUG/CGR inputs) is byte-for-byte the Phase-1 recipe; only the classifier differs.

The Phase-1 runner run_ssvep_artifact_eval.py and the frozen Phase-1 result roots
results_ssvep_artifact_eval_win{0p5,1p0,1p5} are NOT modified; helper functions
(seed, atomic dumps, lock, predict-metrics) are imported from it.
"""
from __future__ import annotations

import argparse
from mtb_eeg._runtime import file_lock as fcntl
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.task_specific.ssvepformer_torch import SSVEPformerClassifier  # noqa: E402
from evaluation.metrics import compute_all_signal_metrics                       # noqa: E402
from protocols.experiment_v2 import _stable_seed                               # noqa: E402
from run_ssvep_artifact_eval import (                                         # noqa: E402
    _atomic_pickle_dump,
    _hold_process_lock,
    _predict_metrics,
    _read_json,
    _reset_seed,
    _runtime,
)
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add           # noqa: E402
from utils.noise_injector_v2 import NoiseInjectorV2                             # noqa: E402
from utils.prepared_cache_v4 import (                                           # noqa: E402
    atomic_json_dump,
    atomic_save_array,
    sha256_array,
    sha256_file,
    sha256_json,
)

import prepare_ssvep_cache_v1 as ssvep_prep                                     # noqa: E402

PIPELINE_REVISION = "ssvep_artifact_eval_loso_v1p0"
PARADIGM = "cross_block"
WINDOW_S = 1.0
_WINDOW_LABEL = "1p0"
CLASSIFIER = "SSVEPformer"
PROTOCOLS = ("frozen_clean",)
DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_LEVELS = (-5.0, 0.0, 5.0)

SSVEPFORMER_EPOCHS = 100     # paper recipe (no early stopping)
CROP_START_S = 0.64          # stim onset 0.5 s + latency 0.14 s (Dataset-2 rule)
SFREQ = 256.0


def _save_root(base: Path) -> Path:
    return base if base is not None else PROJECT_ROOT / "results_ssvep_artifact_eval_win1p0_loso"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ssvep_bench", "ssvep_beta"), required=True)
    parser.add_argument("--subject", required=True)          # e.g. S01
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--denoisers", nargs="+", default=list(DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(NOISE_TYPES))
    parser.add_argument("--snr-levels", nargs="+", type=float, default=list(SNR_LEVELS))
    parser.add_argument("--save-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("prepared_cache_ssvep_v1"))
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    parser.add_argument("--epochs-override", type=int)
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false")
    return parser.parse_args()


def _subject_ids(n_subjects: int) -> list[str]:
    return [f"S{i:02d}" for i in range(1, n_subjects + 1)]


def _code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "run_ssvep_loso_eval.py",
        PROJECT_ROOT / "run_ssvep_artifact_eval.py",
        PROJECT_ROOT / "prepare_ssvep_cache_v1.py",
        PROJECT_ROOT / "tasks" / "ssvep" / "loader.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "ssvepformer_torch.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "utils" / "denoising_windows.py",
        PROJECT_ROOT / "denoisers" / "inference.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
    ]
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

    task = args.task
    subject = args.subject
    device = f"cuda:{args.gpu}"
    result_dir = _save_root(args.save_dir) / task / PARADIGM / subject
    result_dir.mkdir(parents=True, exist_ok=True)

    # ---- lock + skip-complete -----------------------------------------------
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if manifest.get("status") == "complete":
            print(f"skip complete {manifest_path}", flush=True)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
            return

    # ---- target split (only X_test/y_test + split_meta are used) ------------
    target_arrays, cache_manifest = ssvep_prep.load_subject_cache(
        task, subject, args.cache_dir, verify=args.verify_cache_hashes
    )
    data, split_meta = ssvep_prep.make_split(target_arrays, cache_manifest, args.cache_dir)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)
    channel_names = split_meta["channels"]

    # ---- inter-subject LOSO training pool (every other subject, full trials) --
    # BETA mixes two trial lengths (S1-S15 short 768, S16-S70 long 1024); the
    # SSVEPformer only reads the [0.64, 1.64] s decode window, interior to both,
    # so every pool subject's trials are truncated to the common minimum length
    # (768 for BETA, 1536 for Benchmark) -- faithful pooling across the whole
    # subject group without padding/mismatch.
    all_ids = _subject_ids(ssvep_prep.N_SUBJECTS[task])
    pool_ids = [s for s in all_ids if s != subject]
    pool_X, pool_y = [], []
    for sid in pool_ids:
        a, _ = ssvep_prep.load_subject_cache(
            task, sid, args.cache_dir, verify=args.verify_cache_hashes
        )
        pool_X.append(np.asarray(a["trials_clean"], dtype=np.float32))
        pool_y.append(np.asarray(a["labels"], dtype=np.int64))
    pool_len = int(min(a.shape[2] for a in pool_X))
    X_pool = np.concatenate([a[:, :, :pool_len] for a in pool_X], axis=0)
    y_pool = np.concatenate(pool_y, axis=0)
    del pool_X, pool_y

    identity = {
        "schema_version": 1,
        "pipeline_revision": PIPELINE_REVISION,
        "task": task,
        "paradigm": PARADIGM,
        "split": subject,
        "window_s": WINDOW_S,
        "classifiers": [CLASSIFIER],
        "denoisers": list(args.denoisers),
        "protocols": list(PROTOCOLS),
        "noise_types": list(args.noise_types),
        "snr_levels": [float(v) for v in args.snr_levels],
        "split_meta": split_meta,
        "code_sha256": _code_identity(),
        "runtime": _runtime(),
        "denoising_window": OLA_METADATA,
    }
    manifest = {
        **identity,
        "identity_sha256": sha256_json(identity),
        "decoder_training": {
            CLASSIFIER: {
                "protocol": "loso_inter_subject",
                "train_pool": "all_other_subjects_full_trials",
                "excluded_subject": subject,
                "n_pool_subjects": int(len(pool_ids)),
                "pool_trials": int(len(y_pool)),
                "pool_trial_len": int(pool_len),
            }
        },
        "status": "training",
        "started_at": datetime.now().isoformat(),
        "training": {},
        "clean": {},
        "conditions": {},
    }
    atomic_json_dump(manifest, manifest_path)

    # ---- fit SSVEPformer on the LOSO pool (frozen_clean, denoiser none) ------
    epochs = args.epochs_override if args.epochs_override is not None else SSVEPFORMER_EPOCHS
    kwargs = {
        "n_channels": int(X_pool.shape[1]),
        "n_classes": int(np.unique(y_pool).size),
        "sfreq": float(split_meta["sfreq"]),
        "crop_start_s": CROP_START_S,
        "epochs": int(epochs),
        "batch_size": 128,
        "device": device,
    }
    seed = _stable_seed(
        int(split_meta["fold_seed"]), CLASSIFIER, "frozen_clean", "none", args.model_seed
    )
    _reset_seed(seed)
    clf = SSVEPformerClassifier(**kwargs)
    started = time.time()
    clf.fit(X_pool, y_pool, verbose=False)
    train_seconds = time.time() - started
    clf._model.to("cpu")
    clf.device = "cpu"
    torch.cuda.empty_cache()

    checkpoint_dir = result_dir / "classifier_checkpoints" / "frozen_clean" / "none" / CLASSIFIER
    checkpoint = _atomic_pickle_dump(clf, checkpoint_dir / "classifier.pkl")
    train_manifest = {
        "classifier": CLASSIFIER,
        "protocol": "frozen_clean",
        "denoiser": "none",
        "analytic": False,
        "seed": int(seed),
        "kwargs": {k: v for k, v in kwargs.items() if k != "device"},
        "training_seconds": float(train_seconds),
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
        "checkpoint": checkpoint,
    }
    manifest["training"][f"frozen_clean/none/{CLASSIFIER}"] = train_manifest
    atomic_json_dump(manifest, manifest_path)

    manifest["status"] = "evaluating"
    atomic_json_dump(manifest, manifest_path)

    # ---- clean reference ----------------------------------------------------
    manifest["clean"][CLASSIFIER] = {
        "frozen_clean": _predict_metrics(clf, X_test, y_test, device)
    }
    atomic_json_dump(manifest, manifest_path)

    # ---- noisy / denoised test conditions (Phase-1 grid, verbatim) ------------
    base_seed = int(split_meta["fold_seed"])
    test_injector = NoiseInjectorV2(
        sfreq=SFREQ, seed=43, artifact_partition="test", channel_names=channel_names
    )
    for noise_type in args.noise_types:
        injected = test_injector.inject_dB(
            X_test, noise_type, snr_db=[0.0],
            seed=_stable_seed(base_seed, "test", noise_type),
        )
        for snr_db in args.snr_levels:
            condition_key = f"{noise_type}_{float(snr_db):.1f}dB"
            scale = 10.0 ** (-0.05 * float(snr_db))
            noisy = X_test + injected["noise"] * scale
            condition = {
                "noise_type": noise_type,
                "snr_db": float(snr_db),
                "noisy_sha256": sha256_array(noisy),
                "spatial_model": injected["spatial_model"],
                "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
                "artifact_epoch_synthesis": injected["artifact_epoch_synthesis"],
                "noisy": {
                    CLASSIFIER: {"frozen_clean": _predict_metrics(clf, noisy, y_test, device)}
                },
                "denoisers": {},
            }
            for denoiser in args.denoisers:
                denoised = denoise_overlap_add(
                    noisy, denoiser, noise_type, task, False, device,
                    trial_batch_size=args.denoise_batch_size,
                )
                from denoisers.inference import clear_cache
                clear_cache()
                denoiser_entry = {
                    "denoised_sha256": sha256_array(denoised),
                    "signal_metrics": compute_all_signal_metrics(
                        noisy, denoised, X_test, sfreq=SFREQ
                    ),
                    "classifiers": {
                        CLASSIFIER: {
                            "frozen_clean": _predict_metrics(clf, denoised, y_test, device)
                        }
                    },
                }
                condition["denoisers"][denoiser] = denoiser_entry
                del denoised
            manifest["conditions"][condition_key] = condition
            atomic_json_dump(manifest, manifest_path)
            print(f"evaluated {task}/{PARADIGM}/{subject} w1.0 {condition_key}", flush=True)
            del noisy

    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now().isoformat()
    manifest["array_records"] = {
        "y_true": atomic_save_array(y_test.astype(np.int64), result_dir / "y_true.npy"),
    }
    atomic_json_dump(manifest, manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(f"complete result={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
