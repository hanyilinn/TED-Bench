#!/usr/bin/env python3
"""SSVEP protocol-equivalence artifact-removal benchmark shard (Route B).

One shard = one (task, subject) and writes a single resumable manifest under
  results_ssvep_artifact_eval_win1p0_protocols/{task}/cross_block/{subject}/.
Window_s is fixed at 1.0 and the only classifier is the subject-specific
CNN-Former (same training recipe / decode window as Phase-1).

Purpose -- give SSVEP the MI-parity training-protocol matrix. Phase-1 ran every
SSVEP decoder under `frozen_clean` only and found all five MI denoisers almost
uniformly harmful (negative TUG). MI / emotion conclusions, by contrast, are all
drawn under the three-protocol schema (frozen_clean / noise_augmented /
denoiser_aware); in MI denoiser-aware training turns denoising positive, in
emotion-dep it stays negative. This runner adds the two remaining protocols for
the subject-specific CNN-Former (bench 35 + BETA 70 subjects) so the SSVEP
denoiser-value question can be asked on the same schema as MI / emotion.

Protocol recipe (mirrors run_mi_v2_artifact_eval.py verbatim):
  * noise_augmented classifier  trained on 50% clean + 50% raw-noisy fit/val
                                (balanced 4-noise x 3-SNR mix, train artifact bank).
  * denoiser_aware[den]         trained on 50% clean + 50% denoiser(den)-of-noisy
                                fit/val mix, one classifier per denoiser.
  * The DA classifier is NEVER scored on raw-noisy input (MI schema): its gain is
    reported against frozen raw noisy (closure), see analyzer recovery_long.csv.
The decode grid (4 noise types x 3 SNR x 5 denoisers) and every test seed /
condition key are byte-for-byte the Phase-1 recipe, so the frozen_clean leaves of
this subject already exist in the win1p0 root and are NOT re-run here.

The Phase-1 runner run_ssvep_artifact_eval.py and the frozen Phase-1 / LOSO
result roots are NOT modified; seed / atomic-dump / lock / predict / train
helpers are imported from run_ssvep_artifact_eval, and the three mix helpers are
ported verbatim from run_mi_v2_artifact_eval (L391-464) for determinism.

Result schema per complete manifest (mirrors the MI manifest):
  clean[clf]["noise_augmented"]                       = aug classifier on clean last-block test
  clean[clf]["denoiser_aware"][den]                   = DA(den) classifier on clean last-block test
  conditions["{noise}_{snr}dB"].noisy[clf]["noise_augmented"]
                                                       = aug classifier on raw noisy test
  conditions[..].denoisers[den].classifiers[clf]["noise_augmented"|"denoiser_aware"]
                                                       = classifier on denoiser(den, noisy test)
  training["{noise_augmented|denoiser_aware}"/{none|den}/CNNFormer"] = fit record + ckpt
  (frozen_clean for this subject lives in results_ssvep_artifact_eval_win1p0.)
"""
from __future__ import annotations

import argparse
from mtb_eeg._runtime import file_lock as fcntl
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import compute_all_signal_metrics                       # noqa: E402
from protocols.experiment_v2 import _stable_seed                               # noqa: E402
from run_ssvep_artifact_eval import (                                         # noqa: E402
    _atomic_pickle_dump,
    _hold_process_lock,
    _load_split,
    _predict_metrics,
    _read_json,
    _train_classifier,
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

PIPELINE_REVISION = "ssvep_artifact_eval_v2_protocols"
PARADIGM = "cross_block"
WINDOW_S = 1.0
_WINDOW_LABEL = "1p0"
CLASSIFIERS = ("CNNFormer",)          # Route-B scope (user): subject-specific CNN-Former only
PROTOCOLS = ("noise_augmented", "denoiser_aware")
DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_LEVELS = (-5.0, 0.0, 5.0)
SFREQ = 256.0


def _save_root(base: Path) -> Path:
    return base if base is not None else PROJECT_ROOT / f"results_ssvep_artifact_eval_win{_WINDOW_LABEL}_protocols"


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
    # the shared _train_classifier reads these; CNN-Former only ever runs at 1.0 s
    parser.add_argument("--window-s", type=float, default=WINDOW_S, choices=(WINDOW_S,))
    parser.add_argument("--use-mpcr", dest="use_mpcr", action="store_true", default=None)
    parser.add_argument("--no-mpcr", dest="use_mpcr", action="store_false")
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false")
    return parser.parse_args()


def _runtime() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic": True,
    }


# ---------------------------------------------------------------------------
# Augmentation mix helpers -- ported VERBATIM from run_mi_v2_artifact_eval.py
# L391-465 (same noise assignment rng replay, same seeds) so DA/noise-augmented
# training arrays are bit-reproducible against the MI recipe. Do not edit.
# ---------------------------------------------------------------------------
def _clean_variant_mix(clean: np.ndarray, variant: np.ndarray, seed: int) -> np.ndarray:
    if clean.shape != variant.shape:
        raise ValueError("clean and variant arrays must align")
    rng = np.random.RandomState(seed)
    use_variant = np.zeros(len(clean), dtype=bool)
    use_variant[rng.permutation(len(clean))[: len(clean) // 2]] = True
    mixed = np.array(clean, dtype=np.float32, copy=True)
    mixed[use_variant] = variant[use_variant]
    return mixed


def _make_balanced_noisy_mix(
    clean: np.ndarray,
    noise_types: Iterable[str],
    snr_levels: Iterable[float],
    injector: NoiseInjectorV2,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    clean = np.asarray(clean, dtype=np.float32)
    noise_types = list(noise_types)
    snr_levels = np.asarray(list(snr_levels), dtype=np.float32)
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(clean) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[: len(clean)]
    selected_snr = rng.choice(snr_levels, size=len(clean))
    noisy = np.empty_like(clean, dtype=np.float32)
    by_type = {}
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        injected = injector.inject_dB(
            clean[idx], noise_type, snr_db=[0.0], seed=_stable_seed(seed, noise_type)
        )
        scale = 10.0 ** (-0.05 * selected_snr[idx])
        noisy[idx] = clean[idx] + injected["noise"] * scale[:, None, None]
        by_type[noise_type] = {
            "n_trials": int(len(idx)),
            "spatial_model": injected["spatial_model"],
            "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
        }
    return noisy, {
        "sha256": sha256_array(noisy),
        "noise_types": noise_types,
        "snr_levels": [float(v) for v in snr_levels],
        "artifact_assignment": "balanced_then_shuffled",
        "snr_sampling": "uniform_over_configured_levels",
        "by_type": by_type,
    }


def _denoise_mix(
    noisy: np.ndarray,
    assignment_noise_types: Iterable[str],
    seed: int,
    denoiser: str,
    task_name: str,
    device: str,
    trial_batch_size: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    noise_types = list(assignment_noise_types)
    rng = np.random.RandomState(seed)
    assignment = np.tile(np.arange(len(noise_types)), int(np.ceil(len(noisy) / len(noise_types))))
    rng.shuffle(assignment)
    assignment = assignment[: len(noisy)]
    out = np.empty_like(noisy, dtype=np.float32)
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        out[idx] = denoise_overlap_add(
            noisy[idx], denoiser, noise_type, task_name, False, device,
            trial_batch_size=trial_batch_size,
        )
        from denoisers.inference import clear_cache
        clear_cache()
    return out, {"sha256": sha256_array(out)}


# ---------------------------------------------------------------------------
def _code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "run_ssvep_protocol_eval.py",
        PROJECT_ROOT / "run_ssvep_artifact_eval.py",
        PROJECT_ROOT / "run_mi_v2_artifact_eval.py",
        PROJECT_ROOT / "prepare_ssvep_cache_v1.py",
        PROJECT_ROOT / "tasks" / "ssvep" / "loader.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "cnnformer_torch.py",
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
    os.environ.setdefault("MKL_NUM_THREADS", "2")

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

    # ---- subject split (full clean fit / val / last-block test) -------------
    data, split_meta = _load_split(args)
    X_fit = np.asarray(data["X_fit"], dtype=np.float32)
    y_fit = np.array(data["y_fit"], copy=True)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.array(data["y_val"], copy=True)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)
    channel_names = split_meta["channels"]
    base_seed = int(split_meta["fold_seed"])

    identity = {
        "schema_version": 2,
        "pipeline_revision": PIPELINE_REVISION,
        "task": task,
        "paradigm": PARADIGM,
        "split": subject,
        "window_s": float(WINDOW_S),
        "classifiers": list(CLASSIFIERS),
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
        "note": ("protocol-equivalence root: carries noise_augmented + denoiser_aware "
                 "for the subject-specific CNN-Former only; the frozen_clean leaves of "
                 "this (task, subject) live in results_ssvep_artifact_eval_win1p0 and "
                 "are unioned by the analyzer."),
        "status": "training",
        "started_at": datetime.now().isoformat(),
        "training": {},
        "clean": {},
        "conditions": {},
    }
    atomic_json_dump(manifest, manifest_path)

    # ---- balanced noisy mixes of the fit/val clean trials (train artifact bank)
    train_injector = NoiseInjectorV2(
        sfreq=SFREQ, seed=42, artifact_partition="train", channel_names=channel_names
    )
    test_injector = NoiseInjectorV2(
        sfreq=SFREQ, seed=43, artifact_partition="test", channel_names=channel_names
    )
    train_noisy, train_aug_meta = _make_balanced_noisy_mix(
        X_fit, args.noise_types, args.snr_levels, train_injector,
        _stable_seed(base_seed, "train_aug"),
    )
    val_noisy, val_aug_meta = _make_balanced_noisy_mix(
        X_val, args.noise_types, args.snr_levels, train_injector,
        _stable_seed(base_seed, "val_aug"),
    )
    manifest["training_augmentation"] = {
        "fit": train_aug_meta,
        "validation": val_aug_meta,
        "injector": {"sfreq": SFREQ, "seed": 42, "artifact_partition": "train"},
    }
    atomic_json_dump(manifest, manifest_path)

    # ---- noise_augmented classifier (denoiser "none") ------------------------
    trained: Dict[str, Any] = {"noise_augmented": {}, "denoiser_aware": {}}
    checkpoint_root = result_dir / "classifier_checkpoints"
    for classifier_name in CLASSIFIERS:
        seed = _stable_seed(base_seed, classifier_name, "noise_augmented", "none", args.model_seed)
        clf, train_manifest = _train_classifier(
            args, classifier_name, "noise_augmented",
            _clean_variant_mix(X_fit, train_noisy, base_seed + 1), y_fit,
            _clean_variant_mix(X_val, val_noisy, base_seed + 2), y_val,
            split_meta, device, seed,
        )
        trained["noise_augmented"][classifier_name] = clf
        ckpt = _atomic_pickle_dump(
            clf, checkpoint_root / "noise_augmented" / "none" / classifier_name / "classifier.pkl"
        )
        train_manifest["checkpoint"] = ckpt
        manifest["training"][f"noise_augmented/none/{classifier_name}"] = train_manifest
        atomic_json_dump(manifest, manifest_path)

    # ---- denoiser-aware classifiers (one per denoiser) ------------------------
    for denoiser in args.denoisers:
        denoised_fit, denoised_fit_meta = _denoise_mix(
            train_noisy, args.noise_types, _stable_seed(base_seed, "train_aug"),
            denoiser, task, device, args.denoise_batch_size,
        )
        denoised_val, denoised_val_meta = _denoise_mix(
            val_noisy, args.noise_types, _stable_seed(base_seed, "val_aug"),
            denoiser, task, device, args.denoise_batch_size,
        )
        manifest.setdefault("denoiser_aware_training", {})[denoiser] = {
            "fit": denoised_fit_meta,
            "validation": denoised_val_meta,
        }
        for classifier_name in CLASSIFIERS:
            seed = _stable_seed(base_seed, classifier_name, "denoiser_aware", denoiser, args.model_seed)
            clf, train_manifest = _train_classifier(
                args, classifier_name, "denoiser_aware",
                _clean_variant_mix(X_fit, denoised_fit, base_seed + 3), y_fit,
                _clean_variant_mix(X_val, denoised_val, base_seed + 4), y_val,
                split_meta, device, seed,
            )
            # shared _train_classifier hardcodes denoiser="none"; fix for DA leaves.
            train_manifest["denoiser"] = denoiser
            trained["denoiser_aware"][denoiser] = {classifier_name: clf}
            ckpt = _atomic_pickle_dump(
                clf, checkpoint_root / "denoiser_aware" / denoiser / classifier_name / "classifier.pkl"
            )
            train_manifest["checkpoint"] = ckpt
            manifest["training"][f"denoiser_aware/{denoiser}/{classifier_name}"] = train_manifest
            atomic_json_dump(manifest, manifest_path)
        del denoised_fit, denoised_val

    manifest["status"] = "evaluating"
    atomic_json_dump(manifest, manifest_path)

    # ---- clean reference -----------------------------------------------------
    for classifier_name in CLASSIFIERS:
        clean_entry = {
            "noise_augmented": _predict_metrics(
                trained["noise_augmented"][classifier_name], X_test, y_test, device
            ),
            "denoiser_aware": {
                denoiser: _predict_metrics(
                    trained["denoiser_aware"][denoiser][classifier_name],
                    X_test, y_test, device,
                )
                for denoiser in args.denoisers
            },
        }
        manifest["clean"][classifier_name] = clean_entry
    atomic_json_dump(manifest, manifest_path)

    # ---- noisy / denoised test conditions (Phase-1 grid, verbatim) ------------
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
                "noisy": {},
                "denoisers": {},
            }
            for classifier_name in CLASSIFIERS:
                condition["noisy"][classifier_name] = {
                    "noise_augmented": _predict_metrics(
                        trained["noise_augmented"][classifier_name], noisy, y_test, device
                    ),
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
                    "classifiers": {},
                }
                for classifier_name in CLASSIFIERS:
                    denoiser_entry["classifiers"][classifier_name] = {
                        "noise_augmented": _predict_metrics(
                            trained["noise_augmented"][classifier_name], denoised, y_test, device
                        ),
                        "denoiser_aware": _predict_metrics(
                            trained["denoiser_aware"][denoiser][classifier_name],
                            denoised, y_test, device,
                        ),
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
