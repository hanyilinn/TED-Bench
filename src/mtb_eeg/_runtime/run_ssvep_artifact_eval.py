#!/usr/bin/env python3
"""SSVEP artifact-removal benchmark shard (Phase 1: FBCCA + CNN-Former frozen_clean).

One shard = one (task, subject, decode window) split and writes a single resumable
manifest under  results_ssvep_artifact_eval_win{0p5|1p0|1p5}/{task}/cross_block/{subject}/.
Mirrors run_mi_v2_artifact_eval.py (same manifest idioms, per-condition atomic
dumps, skip-complete) but for the SSVEP downstream task.

Phase-1 scope (see paper_baselines/ssvep/README.md provenance):
  * Protocols: only "frozen_clean" (a supervised CNN-Former trained on clean fit
    trials, plus the analytic FBCCA which needs no training). The
    noise_augmented / denoiser_aware leaves of the MI schema are NOT produced in
    Phase 1 and are simply absent from the manifest.
  * Classifiers: FBCCA (analytic, window-agnostic) is run at every --window-s;
    CNN-Former trains at its fixed 1.0 s decode window only, so passing
    CNN-Former with --window-s != 1.0 is an error.
  * Decoders receive FULL-LENGTH trials (no runner-side window slice -- each
    decoder slices its own decode window internally: FBCCA [0.64, 0.64+L],
    CNN-Former the fixed [0.64, 1.64] s crop).

Result schema per complete manifest:
  clean[clf]["frozen_clean"]                          = classifier on clean last-block test
  conditions["{noise}_{snr}dB"].noisy[clf]["frozen_clean"]
                                                       = classifier on raw noisy test
  conditions[..].denoisers[den].classifiers[clf]["frozen_clean"]
                                                       = classifier on denoiser(den, noisy test)
  training["frozen_clean/none/{FBCCA|CNNFormer}"]     = fit record (FBCCA analytic, no ckpt)
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import pickle
import platform
import random
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import scipy
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.task_specific.cnnformer_torch import CNNFormerClassifier
from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier
from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
from protocols.experiment_v2 import _stable_seed
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    load_array,
    sha256_array,
    sha256_file,
    sha256_json,
)

import prepare_ssvep_cache_v1 as ssvep_prep

PIPELINE_REVISION = "ssvep_artifact_eval_v1p1"
PARADIGM = "cross_block"
CLASSIFIERS = ("FBCCA", "CNNFormer")
DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
PROTOCOLS = ("frozen_clean",)  # Phase-1 only
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_LEVELS = (-5.0, 0.0, 5.0)

# CNN-Former decode/train geometry (seconds).
CNN_FORMER_WINDOW_S = 1.0
CNN_FORMER_SFREQ = 256.0
CNN_FORMER_EPOCHS = 400
CNN_FORMER_PATIENCE = 60
CNN_FORMER_BATCH = 256
CNN_FORMER_STEPS = 10
# CNN-Former training augmentation. Empirical ablation on bench S01 (dev): with
# batch 256 / 10 steps/epoch, training WITHOUT MPCR converges to ~90% best-val by
# ~170 epochs while MPCR (data_generator.py port) trails several epochs behind at
# ~2x per-epoch cost. Default is therefore OFF for the benchmark run; the switch
# remains for dev parity. Set via --use-mpcr / --no-mpcr per shard if needed.
CNN_USE_MPCR_DEFAULT = False

_WINDOW_LABEL = {0.5: "0p5", 1.0: "1p0", 1.5: "1p5"}


def _save_root_for(window_s: float, base: Path) -> Path:
    label = _WINDOW_LABEL[window_s]
    return base if base is not None else PROJECT_ROOT / f"results_ssvep_artifact_eval_win{label}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("ssvep_bench", "ssvep_beta"), required=True)
    parser.add_argument("--subject", required=True)          # e.g. S01
    parser.add_argument("--window-s", type=float, default=1.0, choices=(0.5, 1.0, 1.5))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--classifiers", nargs="+",
                        default=None,
                        help="default FBCCA everywhere; FBCCA+CNNFormer at window 1.0")
    parser.add_argument("--denoisers", nargs="+", default=list(DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(NOISE_TYPES))
    parser.add_argument("--snr-levels", nargs="+", type=float, default=list(SNR_LEVELS))
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="overrides the per-window default result root")
    parser.add_argument("--cache-dir", type=Path, default=Path("prepared_cache_ssvep_v1"))
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    parser.add_argument("--epochs-override", type=int)
    parser.add_argument("--use-mpcr", dest="use_mpcr", action="store_true", default=None)
    parser.add_argument("--no-mpcr", dest="use_mpcr", action="store_false")
    parser.set_defaults(verify_cache_hashes=True)
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false")
    return parser.parse_args()


def _resolve_classifiers(args: argparse.Namespace) -> list[str]:
    if args.classifiers is not None:
        chosen = list(args.classifiers)
    elif args.window_s == CNN_FORMER_WINDOW_S:
        chosen = list(CLASSIFIERS)
    else:
        chosen = ["FBCCA"]
    if "CNNFormer" in chosen and args.window_s != CNN_FORMER_WINDOW_S:
        raise ValueError("CNN-Former trains/decodes only at --window-s 1.0")
    return chosen


def _runtime() -> Dict[str, Any]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "deterministic": True,
    }


def _reset_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _atomic_pickle_dump(value: Any, path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".pkl"
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "size_bytes": int(path.stat().st_size),
    }


def _hold_process_lock(path: Path):
    from mtb_eeg._runtime import file_lock as fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"Result shard already running: {path}") from error
    return handle


def _load_split(args: argparse.Namespace):
    """Whole-block split (fit / val / last-block test) from the per-subject cache."""
    arrays, manifest = ssvep_prep.load_subject_cache(
        args.task, args.subject, args.cache_dir, verify=args.verify_cache_hashes
    )
    return ssvep_prep.make_split(arrays, manifest, args.cache_dir)


def _fit_classifier(clf, X, y, X_val, y_val) -> None:
    signature = inspect.signature(clf.fit)
    has_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    )
    supports_validation = (
        has_var_kwargs
        or ("X_val" in signature.parameters and "y_val" in signature.parameters)
    )
    supports_verbose = has_var_kwargs or "verbose" in signature.parameters
    kwargs = {}
    if supports_validation:
        kwargs.update({"X_val": X_val, "y_val": y_val})
    if supports_verbose:
        kwargs["verbose"] = False
    clf.fit(X, y, **kwargs)


def _train_classifier(
    args: argparse.Namespace,
    classifier_name: str,
    protocol: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    split_meta: Dict[str, Any],
    device: str,
    seed: int,
):
    """Fit one classifier under frozen_clean and return (clf, train_manifest)."""
    if classifier_name == "FBCCA":
        clf = FBCCAClassifier(
            freqs=split_meta["freqs"], window_s=args.window_s,
            sfreq=split_meta["sfreq"], device="cpu",
        )
        started = time.time()
        clf.fit(X_train, y_train)  # no-op, analytic
        return clf, {
            "classifier": classifier_name,
            "protocol": protocol,
            "denoiser": "none",
            "analytic": True,
            "seed": int(seed),
            "training_seconds": time.time() - started,
            "best_epoch": None,
            "best_validation_score": None,
        }

    epochs = args.epochs_override if args.epochs_override is not None else CNN_FORMER_EPOCHS
    use_mpcr = args.use_mpcr if args.use_mpcr is not None else CNN_USE_MPCR_DEFAULT
    kwargs = {
        "n_channels": int(X_train.shape[1]),
        "win_points": 256,
        "n_classes": int(np.unique(y_train).size),
        "sfreq": split_meta["sfreq"],
        "crop_start_s": 0.64,
        "crop_end_s": float(split_meta["stim_onset_s"] + split_meta["stim_len_s"]),
        "lr": 1e-3,
        "batch_size": CNN_FORMER_BATCH,
        "steps_per_epoch": CNN_FORMER_STEPS,
        "epochs": int(epochs),
        "patience": int(epochs if args.epochs_override is not None else CNN_FORMER_PATIENCE),
        "device": device,
    }
    # use_mpcr stays on the classifier's own default unless the caller forced it.
    if use_mpcr is not None:
        kwargs["use_mpcr"] = bool(use_mpcr)
    _reset_seed(seed)
    clf = CNNFormerClassifier(**kwargs)
    started = time.time()
    _fit_classifier(clf, X_train, y_train, X_val, y_val)
    if getattr(clf, "_model", None) is not None:
        clf._model.to("cpu")
        clf.device = "cpu"
        torch.cuda.empty_cache()
    manifest = {
        "classifier": classifier_name,
        "protocol": protocol,
        "denoiser": "none",
        "analytic": False,
        "seed": int(seed),
        "kwargs": {k: v for k, v in kwargs.items() if k != "device"},
        "training_seconds": time.time() - started,
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
    }
    return clf, manifest


def _predict_metrics(classifier, X: np.ndarray, y: np.ndarray, device: str) -> Dict[str, Any]:
    """Balanced accuracy etc. on FULL-LENGTH trials (decoders slice internally)."""
    model = getattr(classifier, "_model", None)
    if model is not None:
        model.to(device)
        classifier.device = device
    prediction = classifier.predict(X)
    probability = classifier.predict_proba(X)
    metrics = compute_task_metrics(y, prediction, probability)
    if model is not None:
        model.to("cpu")
        classifier.device = "cpu"
        torch.cuda.empty_cache()
    return metrics


def _result_dir(args: argparse.Namespace) -> Path:
    return _save_root_for(args.window_s, args.save_dir) / args.task / PARADIGM / args.subject


def _code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "run_ssvep_artifact_eval.py",
        PROJECT_ROOT / "prepare_ssvep_cache_v1.py",
        PROJECT_ROOT / "tasks" / "ssvep" / "loader.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "ssvep_fbcca.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "cnnformer_torch.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "utils" / "denoising_windows.py",
        PROJECT_ROOT / "denoisers" / "inference.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
    ]
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def main() -> None:
    from mtb_eeg._runtime import file_lock as fcntl

    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    classifiers = _resolve_classifiers(args)
    unknown_classifiers = sorted(set(classifiers) - set(CLASSIFIERS))
    unknown_denoisers = sorted(set(args.denoisers) - set(DENOISERS))
    if unknown_classifiers or unknown_denoisers:
        raise ValueError(
            f"Unsupported classifiers={unknown_classifiers}, denoisers={unknown_denoisers}"
        )

    device = f"cuda:{args.gpu}"
    result_dir = _result_dir(args)
    result_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        if manifest.get("status") == "complete":
            print(f"skip complete {manifest_path}", flush=True)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
            return

    data, split_meta = _load_split(args)
    channel_names = split_meta["channels"]
    test_injector = NoiseInjectorV2(
        sfreq=256, seed=43, artifact_partition="test", channel_names=channel_names
    )
    base_seed = int(split_meta["fold_seed"])
    identity = {
        "schema_version": 1,
        "pipeline_revision": PIPELINE_REVISION,
        "task": args.task,
        "paradigm": PARADIGM,
        "split": args.subject,
        "window_s": float(args.window_s),
        "classifiers": list(classifiers),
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
        "status": "training",
        "started_at": datetime.now().isoformat(),
        "training": {},
        "clean": {},
        "conditions": {},
    }
    atomic_json_dump(manifest, manifest_path)

    X_fit = np.asarray(data["X_fit"], dtype=np.float32)
    y_fit = np.array(data["y_fit"], copy=True)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.array(data["y_val"], copy=True)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)

    # --- training (frozen_clean only, denoiser "none") -----------------------
    trained: Dict[str, Any] = {}
    checkpoint_root = result_dir / "classifier_checkpoints"
    for classifier_name in classifiers:
        seed = _stable_seed(base_seed, classifier_name, "frozen_clean", "none", args.model_seed)
        clf, train_manifest = _train_classifier(
            args, classifier_name, "frozen_clean",
            X_fit, y_fit, X_val, y_val, split_meta, device, seed,
        )
        trained[classifier_name] = clf
        if classifier_name != "FBCCA":
            ckpt = _atomic_pickle_dump(
                clf, checkpoint_root / "frozen_clean" / "none" / classifier_name / "classifier.pkl"
            )
            train_manifest["checkpoint"] = ckpt
        manifest["training"][f"frozen_clean/none/{classifier_name}"] = train_manifest
        atomic_json_dump(manifest, manifest_path)

    manifest["status"] = "evaluating"
    atomic_json_dump(manifest, manifest_path)

    # --- clean reference -----------------------------------------------------
    for classifier_name in classifiers:
        manifest["clean"][classifier_name] = {
            "frozen_clean": _predict_metrics(trained[classifier_name], X_test, y_test, device)
        }
    atomic_json_dump(manifest, manifest_path)

    # --- noisy / denoised test conditions ------------------------------------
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
            for classifier_name in classifiers:
                condition["noisy"][classifier_name] = {
                    "frozen_clean": _predict_metrics(
                        trained[classifier_name], noisy, y_test, device
                    ),
                }
            for denoiser in args.denoisers:
                denoised = denoise_overlap_add(
                    noisy, denoiser, noise_type, args.task, False, device,
                    trial_batch_size=args.denoise_batch_size,
                )
                from denoisers.inference import clear_cache
                clear_cache()
                denoiser_entry = {
                    "denoised_sha256": sha256_array(denoised),
                    "signal_metrics": compute_all_signal_metrics(
                        noisy, denoised, X_test, sfreq=256.0
                    ),
                    "classifiers": {},
                }
                for classifier_name in classifiers:
                    denoiser_entry["classifiers"][classifier_name] = {
                        "frozen_clean": _predict_metrics(
                            trained[classifier_name], denoised, y_test, device
                        ),
                    }
                condition["denoisers"][denoiser] = denoiser_entry
                del denoised
            manifest["conditions"][condition_key] = condition
            atomic_json_dump(manifest, manifest_path)
            print(f"evaluated {args.task}/{PARADIGM}/{args.subject} w{args.window_s:.1f} {condition_key}",
                  flush=True)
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
