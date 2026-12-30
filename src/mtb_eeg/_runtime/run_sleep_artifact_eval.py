#!/usr/bin/env python3
"""Sleep-staging artifact-removal benchmark shard (frozen_clean, single channel).

One shard = one (dataset, paradigm, split) and writes a single resumable manifest
under  results_sleep_artifact_eval_v1/{dataset}/{paradigm}/{split}/.  Mirrors the
SSVEP/MI runners (same manifest idioms, per-condition atomic dumps, skip-complete)
but for the sleep-staging downstream: decoders are DeepSleepNet (two-stage, needs
recording boundaries) and AttnSleep (per-epoch), both trained on *clean* epochs and
evaluated on clean / noisy / denoiser(noisy) test epochs (frozen_clean protocol).

Split addressing
  subject_wise : {sleepedf78: 10, mass_ss3: 31} subject-wise folds, split id
                 ``fold_01`` .. ``fold_10``/``fold_31`` (test block f, val block
                 (f+1)%K, train = the other blocks -- see tasks/sleep/loader_npz).
  cross_night  : sleepedf78 only, split id ``{person}_N1``/``{person}_N2``
                 (train = whole night 1/2, test = the other night, early-stop val =
                 the trailing 20% of the train night).  DeepSleepNet *warm-starts*
                 from the leave-person-out subject_wise fold checkpoint (the fold in
                 whose *test* block the person sits), then fine-tunes on night 1;
                 AttnSleep fits from scratch (no sequence model to warm).

Signal path (per the sleep-branch plan): decoders decode the 100 Hz / 3000-pt
epoch (per-epoch z-scored).  Noise is injected at 256 Hz (the benchmark's denoiser
domain): the clean test epochs are resampled 100 -> 256 Hz, a per-noise artifact is
added at 0 dB reference, each SNR is a re-scale of that artifact, denoisers run as
512-pt overlap-add over the 256 Hz epoch, and every decode input is resampled back
256 -> 100 Hz so clean / noisy / denoised share one nominal grid.  Signal metrics
are computed in the 256 Hz domain against the resampled clean reference.

Recoverability: status ``training`` / ``evaluating`` / ``complete``.  A run may be
resumed from ``evaluating`` (per-classifier checkpoints are reloaded, finished
conditions are skipped); resuming requires the same ``run_config``.  A ``complete``
manifest is skipped entirely.
"""
from __future__ import annotations

import argparse
from mtb_eeg._runtime import file_lock as fcntl
import json
import os
import pickle
import platform
import random
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy
import scipy.signal
import sklearn
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from classifiers.task_specific.attnsleep_torch import (
    DEFAULT_BATCH_SIZE as ATTN_DEFAULT_BATCH,
    DEFAULT_EPOCHS as ATTN_DEFAULT_EPOCHS,
    DEFAULT_LR as ATTN_DEFAULT_LR,
    DEFAULT_PATIENCE as ATTN_DEFAULT_PATIENCE,
)
from classifiers.task_specific.deepsleepnet_torch import (
    DEFAULT_CNN_BATCH as DSN_DEFAULT_CNN_BATCH,
    DEFAULT_CNN_EPOCHS as DSN_DEFAULT_CNN_EPOCHS,
    DEFAULT_LR as DSN_DEFAULT_LR,
    DEFAULT_PATIENCE as DSN_DEFAULT_PATIENCE,
    DEFAULT_SEQ_BATCH as DSN_DEFAULT_SEQ_BATCH,
    DEFAULT_SEQ_EPOCHS as DSN_DEFAULT_SEQ_EPOCHS,
    DEFAULT_SEQ_LEN,
)
from classifiers.task_specific.attnsleep_torch import AttnSleepClassifier
from classifiers.task_specific.deepsleepnet_torch import DeepSleepNetClassifier
from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
from protocols.experiment_v2 import _stable_seed
from utils.denoising_windows import OLA_METADATA, denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    sha256_array,
    sha256_file,
    sha256_json,
)

import prepare_sleep_cache_v1 as sleep_prep
from tasks.sleep import loader_npz as sleep

PIPELINE_REVISION = "sleep_artifact_eval_v1"
DATASETS = ("sleepedf78", "mass_ss3")
PARADIGMS = ("subject_wise", "cross_night")
CLASSIFIERS = ("DeepSleepNet", "AttnSleep")
DENOISERS = ("EEGIFNet", "EEGDnet", "SimpleCNN", "ResCNN", "CT_DCENet")
PROTOCOLS = ("frozen_clean",)          # Phase-1 / Phase-A only
NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")
SNR_LEVELS = (-5.0, 0.0, 5.0)

# Geometry: decoders are 100 Hz / 3000-pt (30 s); the noise/denoise domain is the
# benchmark-standard 256 Hz.  3000*(64/25)=7680 exactly, and back 7680*(25/64)=3000.
DEC_SFREQ = sleep.FS                       # 100
DEC_POINTS = sleep.EPOCH_POINTS            # 3000
RT_SFREQ = 256.0
RT_UP, RT_DOWN = 64, 25                    # 256/100 in lowest terms

# Base seed for deriving a per-split seed (model / test-injection seeding).
BASE_SPLIT_SEED = 2026

SUBJECT_WISE = "subject_wise"
CROSS_NIGHT = "cross_night"
_FROZEN = "frozen_clean"
_DEFAULT_CACHE = Path("prepared_cache_sleep_v1")


# --------------------------------------------------------------------------- #
# Resampling helpers (100 <-> 256 Hz, exact integer length round-trips)
# --------------------------------------------------------------------------- #
def _resample(x: np.ndarray, up: int, down: int) -> np.ndarray:
    return scipy.signal.resample_poly(
        np.asarray(x, dtype=np.float32), up, down, axis=-1)


def _to256(x100: np.ndarray) -> np.ndarray:
    """(n, 3000) -> (n, 7680): 100 Hz decoder domain -> 256 Hz denoiser domain."""
    return _resample(x100, RT_UP, RT_DOWN)


def _to100(x256: np.ndarray) -> np.ndarray:
    """(n, 7680) -> (n, 3000): back to the decoder domain."""
    return _resample(x256, RT_DOWN, RT_UP)


# --------------------------------------------------------------------------- #
# CLI / runtime helpers
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DATASETS), required=True)
    parser.add_argument("--paradigm", choices=list(PARADIGMS), required=True)
    parser.add_argument(
        "--split", required=True,
        help="subject_wise: 'fold_NN'; cross_night: '{person}_N1'|'{person}_N2'")
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--classifiers", nargs="+", choices=list(CLASSIFIERS),
                        default=list(CLASSIFIERS))
    parser.add_argument("--denoisers", nargs="+", default=list(DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(NOISE_TYPES))
    parser.add_argument("--snr-levels", nargs="+", type=float,
                        default=list(SNR_LEVELS))
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="default results_sleep_artifact_eval_v1")
    parser.add_argument("--cache-dir", type=Path, default=_DEFAULT_CACHE)
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    parser.add_argument("--epochs-override", type=int,
                        help="cap every decoder's epochs (smoke/limited runs)")
    parser.add_argument("--lr-override", type=float, default=None,
                        help="replace the classifiers' default learning rate "
                             "(both DeepSleepNet and AttnSleep, which share one "
                             "Adam lr).  Added 2026-09-14 for the AttnSleep "
                             "tuning control: that adapter's recipe plateaus at "
                             "epoch 2-4 on every EDF fold, which is an "
                             "optimization signature, not a data one.  Recorded "
                             "in run_config, so a control run is distinguishable "
                             "from the frozen recipe by its manifest alone.")
    parser.add_argument("--patience-override", type=int, default=None,
                        help="replace the classifiers' early-stopping patience")
    parser.add_argument("--max-fit-epochs", type=int, default=None,
                        help="cap TRAIN epochs at whole-recording granularity "
                             "(subject_wise) or rows (cross_night)")
    parser.add_argument("--max-val-epochs", type=int, default=None)
    parser.add_argument("--max-test-epochs", type=int, default=None)
    parser.add_argument("--dsn-seq-bpe", type=int, default=None,
                        help="DeepSleepNet seq window batches per epoch override")
    parser.add_argument("--verbose", action="store_true",
                        help="print per-epoch fit progress (smoke/calibration)")
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false", default=True,
                        help="do not re-check the recording index manifests")
    parser.add_argument("--from-scratch", action="store_true",
                        help="cross_night: train DeepSleepNet without the "
                             "subject_wise fold init (dev only)")
    parser.add_argument("--phase-a", action="store_true",
                        help="stop after the clean block (no noise/denoiser "
                             "conditions); leaves status 'evaluating' + phase_a "
                             "so a later full run resumes and appends the grid")
    return parser.parse_args()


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


def _hold_process_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = open(path, "a+", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        handle.close()
        raise RuntimeError(f"Result shard already running: {path}") from error
    return handle


def _atomic_pickle_dump(value: Any, path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.partial-", suffix=".pkl")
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
    return {"path": path.name, "sha256": sha256_file(path),
            "size_bytes": int(path.stat().st_size)}


def _save_root(args: argparse.Namespace) -> Path:
    return (args.save_dir if args.save_dir is not None
            else PROJECT_ROOT / "results_sleep_artifact_eval_v1")


def _result_dir(args: argparse.Namespace) -> Path:
    return _save_root(args) / args.dataset / args.paradigm / args.split


def _pickle_load_cpu(path: Path) -> Any:
    """pickle.load a classifier checkpoint onto CPU regardless of recorded device.

    Checkpoints are pickled while the model lives on a CUDA device, so their
    tensor storages carry a hardcoded ``cuda:N`` location. Reloading under a
    different ``CUDA_VISIBLE_DEVICES`` mapping (or any single-device context)
    fails unless every storage is mapped to CPU first -- plain ``pickle.load``
    has no ``map_location``, but each storage is internally restored through
    ``torch.serialization.default_restore_location`` (TypedStorage.__reduce__ ->
    torch.load legacy). Patch it to force CPU for the duration of the load; the
    caller moves the model back onto the target device via ``_to_device``.
    """
    from torch.serialization import default_restore_location

    def _force_cpu(storage, location):
        return storage

    original = default_restore_location
    torch.serialization.default_restore_location = _force_cpu
    try:
        with open(path, "rb") as handle:
            return pickle.load(handle)
    finally:
        torch.serialization.default_restore_location = original


def _classifier_ckpt_path(result_dir: Path, name: str) -> Path:
    return (result_dir / "classifier_checkpoints" / _FROZEN / "none"
            / name / "classifier.pkl")


# --------------------------------------------------------------------------- #
# Split resolution / data assembly
# --------------------------------------------------------------------------- #
def _resolve_split(dataset: str, paradigm: str, split: str) -> Dict[str, Any]:
    if paradigm == SUBJECT_WISE:
        match = re.fullmatch(r"fold_(\d+)", split)
        if match is None:
            raise ValueError(f"subject_wise split must be 'fold_NN', got {split!r}")
        fold = int(match.group(1))
        for entry in sleep.subject_wise_folds(dataset):
            if entry["fold"] == fold:
                return {"paradigm": paradigm, "fold": fold, "entry": entry}
        raise ValueError(f"dataset {dataset} has no fold {fold}")
    # cross_night
    if dataset != "sleepedf78":
        raise ValueError("cross_night paradigm exists only for sleepedf78")
    match = re.fullmatch(r"(\d+)_(N1|N2)", split)
    if match is None:
        raise ValueError(f"cross_night split must be '{{person}}_N1|N2', got {split!r}")
    person, direction = int(match.group(1)), match.group(2)
    for cand in sleep.cross_night_plan()["splits"]:
        if cand["person"] == person and cand["direction"] == direction:
            return {"paradigm": paradigm, "person": person, "direction": direction,
                    "split": cand}
    raise ValueError(f"no cross_night split {split!r} "
                     f"(single-night person or unknown)")


def _recordings_of_persons(dataset: str, persons: List[int]) -> List[str]:
    """All recordings of the listed persons, sorted by (person, night)."""
    recs = [r for p in persons for r in sleep.recordings_of_person(dataset, p)]
    return sorted(recs, key=lambda r: (sleep.recording_info(dataset, r)["person"],
                                       sleep.recording_info(dataset, r)["night"]))


def _assemble(dataset: str, recordings: List[str], cache_root: Path,
              verify: bool) -> Dict[str, Any]:
    """Concatenate whole recordings into (X, y, rec_ids) + per-recording meta."""
    if verify:
        for recording in recordings:
            sleep_prep.load_recording_index(cache_root, dataset, recording,
                                            verify_source=False)
    Xs, ys, ids, per_rec = [], [], [], []
    for rec_id, recording in enumerate(recordings):
        x, y, meta = sleep.load_recording(dataset, recording)
        Xs.append(x)
        ys.append(y)
        ids.append(np.full(len(y), rec_id, dtype=np.int64))
        per_rec.append({"recording": recording, "person": meta["person"],
                        "night": meta["night"], "n_epochs": int(meta["n_epochs"]),
                        "class_counts": meta["class_counts"]})
    if not Xs:
        raise ValueError(f"no recordings to assemble for {dataset}: {recordings}")
    return {
        "X": np.concatenate(Xs).astype(np.float32, copy=False),     # (n, 3000)
        "y": np.concatenate(ys).astype(np.int64, copy=False),
        "rec_ids": np.concatenate(ids),                              # (n,) int64
        "per_rec": per_rec,
    }


def _class_counts(y: np.ndarray) -> List[int]:
    return [int(v) for v in np.bincount(y, minlength=sleep.N_CLASSES)]


def _n_epochs_of(cache_root: Path, dataset: str, recording: str) -> int:
    """A recording's epoch count (prefers the index cache, no source read)."""
    manifest_path = sleep_prep.recording_manifest_path(cache_root, dataset, recording)
    if manifest_path.is_file():
        return int(_read_json(manifest_path)["identity"]["n_epochs"])
    _, _, meta = sleep.load_recording(dataset, recording)
    return int(meta["n_epochs"])


def _pick_whole_recordings(dataset: str, recordings: List[str], cache_root: Path,
                           max_epochs: Optional[int]) -> List[str]:
    """Keep whole recordings in sorted order while cumulative n_epochs <= cap."""
    if max_epochs is None:
        return recordings
    kept: List[str] = []
    total = 0
    for recording in recordings:
        n = _n_epochs_of(cache_root, dataset, recording)
        if kept and total + n > max_epochs:
            break
        kept.append(recording)
        total += n
    if not kept:                          # even the first recording exceeds the cap
        kept = recordings[:1]
    return kept


def _load_split(args: argparse.Namespace, spec: Dict[str, Any]) -> Dict[str, Any]:
    dataset, cache_root = args.dataset, args.cache_dir
    paradigm = spec["paradigm"]
    if paradigm == SUBJECT_WISE:
        entry = spec["entry"]
        set_recs = {
            "fit": _pick_whole_recordings(
                dataset, _recordings_of_persons(dataset, entry["train_persons"]),
                cache_root, args.max_fit_epochs),
            "val": _pick_whole_recordings(
                dataset, _recordings_of_persons(dataset, entry["val_persons"]),
                cache_root, args.max_val_epochs),
            "test": _pick_whole_recordings(
                dataset, _recordings_of_persons(dataset, entry["test_persons"]),
                cache_root, args.max_test_epochs),
        }
        sets = {key: _assemble(dataset, recs, cache_root,
                               args.verify_cache_hashes)
                for key, recs in set_recs.items()}
        split_meta = {
            "fold": entry["fold"],
            "train_persons": entry["train_persons"],
            "val_persons": entry["val_persons"],
            "test_persons": entry["test_persons"],
            "train_recordings": [p["recording"] for p in sets["fit"]["per_rec"]],
            "val_recordings": [p["recording"] for p in sets["val"]["per_rec"]],
            "test_recordings": [p["recording"] for p in sets["test"]["per_rec"]],
            "n_train_epochs": int(len(sets["fit"]["y"])),
            "n_val_epochs": int(len(sets["val"]["y"])),
            "n_test_epochs": int(len(sets["test"]["y"])),
            "train_class_counts": _class_counts(sets["fit"]["y"]),
            "val_class_counts": _class_counts(sets["val"]["y"]),
            "test_class_counts": _class_counts(sets["test"]["y"]),
        }
        return {
            "X_fit": sets["fit"]["X"], "y_fit": sets["fit"]["y"],
            "fit_rec_ids": sets["fit"]["rec_ids"],
            "X_val": sets["val"]["X"], "y_val": sets["val"]["y"],
            "val_rec_ids": sets["val"]["rec_ids"],
            "X_test": sets["test"]["X"], "y_test": sets["test"]["y"],
            "test_rec_ids": sets["test"]["rec_ids"],
            "split_meta": split_meta,
        }
    # cross_night (sleepedf78): train night head 80% / tail 20% val -> other night
    cand = spec["split"]
    x1, y1, _ = sleep.load_recording(dataset, cand["train_recording"])
    x2, y2, _ = sleep.load_recording(dataset, cand["test_recording"])
    split_at = int(len(y1) * 0.8)
    X_fit, y_fit = x1[:split_at], y1[:split_at].astype(np.int64, copy=False)
    X_val, y_val = x1[split_at:], y1[split_at:].astype(np.int64, copy=False)
    X_test, y_test = x2, y2.astype(np.int64, copy=False)
    if args.max_fit_epochs is not None:
        cap = max(args.max_fit_epochs, DEFAULT_SEQ_LEN)
        X_fit, y_fit = X_fit[:cap], y_fit[:cap]
    if args.max_test_epochs is not None:
        X_test, y_test = X_test[:args.max_test_epochs], y_test[:args.max_test_epochs]
    split_meta = {
        "person": cand["person"],
        "direction": cand["direction"],
        "train_recording": cand["train_recording"],
        "test_recording": cand["test_recording"],
        "subject_wise_init_fold": cand["subject_wise_init_fold"],
        "val_is_train_tail_fraction": 0.2,
        "train_class_counts": _class_counts(y_fit),
        "test_class_counts": _class_counts(y_test),
    }
    return {
        "X_fit": np.ascontiguousarray(X_fit, dtype=np.float32),
        "y_fit": y_fit,
        "fit_rec_ids": np.zeros(len(y_fit), dtype=np.int64),
        "X_val": np.ascontiguousarray(X_val, dtype=np.float32),
        "y_val": y_val,
        "val_rec_ids": np.zeros(len(y_val), dtype=np.int64),
        "X_test": np.ascontiguousarray(X_test, dtype=np.float32),
        "y_test": y_test,
        "test_rec_ids": np.zeros(len(y_test), dtype=np.int64),
        "split_meta": split_meta,
    }


# --------------------------------------------------------------------------- #
# Classifier fit / predict plumbing
# --------------------------------------------------------------------------- #
def _classifier_kwargs(args: argparse.Namespace, name: str, seed: int) -> Dict[str, Any]:
    common = {
        "n_channels": 1, "n_timepoints": sleep.EPOCH_POINTS,
        "n_classes": sleep.N_CLASSES, "sfreq": sleep.FS,
        "device": f"cuda:{args.gpu}", "seed": int(seed),
    }
    lr = args.lr_override
    patience = args.patience_override
    if name == "AttnSleep":
        common.update({
            "lr": ATTN_DEFAULT_LR if lr is None else float(lr),
            "batch_size": ATTN_DEFAULT_BATCH,
            "epochs": args.epochs_override if args.epochs_override is not None
            else ATTN_DEFAULT_EPOCHS,
            "patience": ATTN_DEFAULT_PATIENCE if patience is None else int(patience),
        })
    else:
        common.update({
            "lr": DSN_DEFAULT_LR if lr is None else float(lr),
            "seq_len": DEFAULT_SEQ_LEN,
            "cnn_batch_size": DSN_DEFAULT_CNN_BATCH,
            "seq_batch_size": DSN_DEFAULT_SEQ_BATCH,
            "cnn_epochs": args.epochs_override if args.epochs_override is not None
            else DSN_DEFAULT_CNN_EPOCHS,
            "seq_epochs": args.epochs_override if args.epochs_override is not None
            else DSN_DEFAULT_SEQ_EPOCHS,
            "patience": DSN_DEFAULT_PATIENCE if patience is None else int(patience),
            "val_eval_stride": 4,
        })
        if args.dsn_seq_bpe is not None:
            common["seq_batches_per_epoch"] = args.dsn_seq_bpe
    return common


def _subject_wise_ckpt_for_person(args, spec) -> Path:
    """Subject_wise fold checkpoint in whose *test* block the person sits."""
    fold = spec["split"]["subject_wise_init_fold"]
    if fold is None:
        raise FileNotFoundError("person has no subject_wise fold assignment")
    return _classifier_ckpt_path(
        _save_root(args) / args.dataset / SUBJECT_WISE / f"fold_{int(fold):02d}",
        "DeepSleepNet")


def _fit_one(args, name: str, data: Dict[str, Any], spec: Dict[str, Any],
             seed: int) -> Tuple[Any, Dict[str, Any]]:
    kwargs = _classifier_kwargs(args, name, seed)
    _reset_seed(seed)
    started = time.time()
    if name == "AttnSleep":
        clf = AttnSleepClassifier(**kwargs)
        clf.fit(data["X_fit"], data["y_fit"], X_val=data["X_val"],
                y_val=data["y_val"], verbose=args.verbose)
        manifest = {"warm_start": False}
    else:
        clf = DeepSleepNetClassifier(**kwargs)
        fit_kwargs = dict(rec_ids=data["fit_rec_ids"],
                          val_rec_ids=data["val_rec_ids"])
        if spec["paradigm"] == CROSS_NIGHT and not args.from_scratch:
            init_path = _subject_wise_ckpt_for_person(args, spec)
            if not init_path.is_file():
                raise FileNotFoundError(
                    "cross_night DeepSleepNet warm start needs the subject_wise "
                    "fold checkpoint for this person; run the dataset's subject_wise "
                    f"fold {spec['split']['subject_wise_init_fold']} first, or pass "
                    f"--from-scratch. Missing: {init_path}")
            state = _load_classifier_state(init_path)
            fit_kwargs.update({"init": state, "skip_stage1": True})
            manifest = {"warm_start": True, "init_from": str(init_path)}
        else:
            manifest = {"warm_start": False}
        clf.fit(data["X_fit"], data["y_fit"], X_val=data["X_val"],
                y_val=data["y_val"], verbose=args.verbose, **fit_kwargs)
    if getattr(clf, "_model", None) is not None:
        _to_device(clf, "cpu")
        torch.cuda.empty_cache()
    manifest.update({
        "classifier": name, "protocol": _FROZEN, "denoiser": "none",
        "analytic": False, "seed": int(seed),
        "kwargs": {k: v for k, v in kwargs.items() if k != "device"},
        "training_seconds": time.time() - started,
        "best_epoch": getattr(clf, "best_epoch_", None),
        "best_validation_score": getattr(clf, "best_val_score_", None),
    })
    return clf, manifest


def _load_classifier_state(pickle_path: Path) -> Dict[str, Any]:
    clf = _pickle_load_cpu(pickle_path)
    feature_net, seq_net = clf._model
    return {"feature_net": feature_net.state_dict(),
            "seq_net": seq_net.state_dict()}


def _to_device(clf, device: str) -> None:
    """Move an adapter's held model(s) (single module or tuple) to device."""
    model = getattr(clf, "_model", None)
    if isinstance(model, tuple):
        for module in model:
            module.to(device)
    elif model is not None:
        model.to(device)
    clf.device = device


def _predict_proba(clf, name: str, X: np.ndarray,
                   rec_ids: Optional[np.ndarray]) -> np.ndarray:
    if name == "DeepSleepNet":
        return clf.predict_proba(X, rec_ids=rec_ids)
    return clf.predict_proba(X)


def _predict_metrics(clf, name: str, X: np.ndarray, y: np.ndarray,
                     rec_ids: Optional[np.ndarray], device: str) -> Dict[str, Any]:
    """One predict_proba pass -> task metrics (+ per-class F1 from the same pass).

    predict_proba is the expensive path for DeepSleepNet (stride-1 softmax mean over
    covering windows) and predict() simply argmaxes it, so we never call both.
    """
    _to_device(clf, device)
    try:
        proba = _predict_proba(clf, name, X, rec_ids)
    finally:
        _to_device(clf, "cpu")
        torch.cuda.empty_cache()
    pred = np.argmax(proba, axis=1).astype(np.int64)
    return compute_task_metrics(y, pred, proba)


# --------------------------------------------------------------------------- #
# Code identity / run_config
# --------------------------------------------------------------------------- #
def _code_identity() -> Dict[str, str]:
    paths = [
        PROJECT_ROOT / "run_sleep_artifact_eval.py",
        PROJECT_ROOT / "prepare_sleep_cache_v1.py",
        PROJECT_ROOT / "tasks" / "sleep" / "loader_npz.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "attnsleep_torch.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "deepsleepnet_torch.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "vendor" / "sleep"
        / "attnsleep_model.py",
        PROJECT_ROOT / "classifiers" / "task_specific" / "vendor" / "sleep"
        / "deepsleepnet_model.py",
        PROJECT_ROOT / "classifiers" / "models.py",
        PROJECT_ROOT / "utils" / "prepared_cache_v4.py",
        PROJECT_ROOT / "utils" / "noise_injector_v2.py",
        PROJECT_ROOT / "utils" / "denoising_windows.py",
        PROJECT_ROOT / "denoisers" / "inference.py",
        PROJECT_ROOT / "evaluation" / "metrics.py",
        PROJECT_ROOT / "protocols" / "experiment_v2.py",
    ]
    return {str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in paths}


def _run_config(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        "model_seed": int(args.model_seed),
        "epochs_override": args.epochs_override,
        "lr_override": args.lr_override,
        "patience_override": args.patience_override,
        "max_fit_epochs": args.max_fit_epochs,
        "max_val_epochs": args.max_val_epochs,
        "max_test_epochs": args.max_test_epochs,
        "dsn_seq_bpe": args.dsn_seq_bpe,
        "denoise_batch_size": int(args.denoise_batch_size),
        "from_scratch": bool(args.from_scratch),
    }


def _training_key(name: str) -> str:
    return f"{_FROZEN}/none/{name}"


def _load_ckpt(result_dir: Path, name: str) -> Any:
    return _pickle_load_cpu(_classifier_ckpt_path(result_dir, name))


def _load_reusable_trained(manifest: Dict[str, Any], run_config: Dict[str, Any],
                           result_dir: Path, names: List[str]) -> Dict[str, Any]:
    """Reload per-classifier ckpts only when they belong to this exact run_config.

    A checkpoint is reusable iff the manifest records a training entry for it and
    the stored run_config matches -- stale checkpoints from a reconfigured earlier
    run must never be silently reused.
    """
    if manifest.get("run_config") != run_config:
        return {}
    trained: Dict[str, Any] = {}
    for name in names:
        path = _classifier_ckpt_path(result_dir, name)
        if manifest.get("training", {}).get(_training_key(name)) is not None \
                and path.is_file():
            trained[name] = _load_ckpt(result_dir, name)
    return trained


def _grid_done(manifest: Dict[str, Any], args: argparse.Namespace) -> bool:
    if not manifest.get("clean"):
        return False
    for noise_type in args.noise_types:
        for snr_db in args.snr_levels:
            key = f"{noise_type}_{float(snr_db):.1f}dB"
            if key not in manifest.get("conditions", {}):
                return False
    return True


def _condition_covers(condition: Optional[Dict[str, Any]],
                      denoisers: List[str], classifiers: List[str]) -> bool:
    """A stored condition is complete iff it holds every requested denoiser with
    the requested classifiers under protocol frozen_clean (partial runs — e.g. a
    calibration shard computed with a denoiser/noise subset — must be recomputed
    rather than skipped)."""
    if not isinstance(condition, dict) or not condition.get("noisy"):
        return False
    for clf in classifiers:
        if condition["noisy"].get(clf, {}).get("frozen_clean") is None:
            return False
    den_block = condition.get("denoisers", {})
    for den in denoisers:
        entry = den_block.get(den)
        if not isinstance(entry, dict):
            return False
        for clf in classifiers:
            if entry.get("classifiers", {}).get(clf, {}).get("frozen_clean") \
                    is None:
                return False
    return True


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    classifiers = list(args.classifiers)
    unknown_denoisers = sorted(set(args.denoisers) - set(DENOISERS))
    if unknown_denoisers:
        raise ValueError(f"Unsupported denoisers={unknown_denoisers}")

    device = f"cuda:{args.gpu}"
    spec = _resolve_split(args.dataset, args.paradigm, args.split)
    run_config = _run_config(args)
    result_dir = _result_dir(args)
    result_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(result_dir / ".run.lock")
    manifest_path = result_dir / "manifest.json"

    if manifest_path.is_file():
        old = _read_json(manifest_path)
        if old.get("status") == "complete":
            print(f"skip complete {manifest_path}", flush=True)
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
            return
        if old.get("run_config") != run_config:
            # Reconfigured: retrain + re-evaluate from a clean manifest.  Existing
            # stale ckpt files are harmless because reuse is gated on the manifest
            # training record (which is wiped here) matching run_config.
            manifest = None
            print("run_config changed; starting fresh", flush=True)
        else:
            manifest = old
    else:
        manifest = None

    data = _load_split(args, spec)
    split_meta = data["split_meta"]
    split_seed = _stable_seed(BASE_SPLIT_SEED, args.dataset, args.paradigm,
                              args.split)
    channel_name = sleep.DECODE_CHANNEL[args.dataset]["name"]

    if manifest is None:
        identity = {
            "schema_version": 1,
            "pipeline_revision": PIPELINE_REVISION,
            "dataset": args.dataset,
            "paradigm": args.paradigm,
            "split": args.split,
            "classifiers": classifiers,
            "denoisers": list(args.denoisers),
            "protocols": list(PROTOCOLS),
            "noise_types": list(args.noise_types),
            "snr_levels": [float(v) for v in args.snr_levels],
            "decode_sfreq": DEC_SFREQ,
            "decode_epoch_points": DEC_POINTS,
            "decode_channel": channel_name,
            "roundtrip_sfreq": RT_SFREQ,
            "split_seed": split_seed,
            "split_meta": split_meta,
            "code_sha256": _code_identity(),
            "runtime": _runtime(),
            "denoising_window": OLA_METADATA,
        }
        manifest = {
            **identity,
            "identity_sha256": sha256_json(identity),
            "run_config": run_config,
            "status": "training",
            "started_at": datetime.now().isoformat(),
            "training": {},
            "clean": {},
            "conditions": {},
        }
        atomic_json_dump(manifest, manifest_path)
    else:
        if manifest.get("split_meta") != split_meta:
            raise RuntimeError("existing manifest split_meta differs from the "
                               "current split definition; refusing to continue")

    X_fit = np.asarray(data["X_fit"], dtype=np.float32)
    y_fit = np.array(data["y_fit"], copy=True)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.array(data["y_val"], copy=True)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)
    test_rec_ids = np.asarray(data["test_rec_ids"], dtype=np.int64)

    # --- training (frozen_clean, denoiser "none"); reuse matching ckpts ---------
    trained = _load_reusable_trained(manifest, run_config, result_dir, classifiers)
    newly_trained = []
    for name in classifiers:
        if name in trained:
            continue
        seed = _stable_seed(split_seed, name, _FROZEN, "none", args.model_seed)
        clf, train_manifest = _fit_one(args, name, data, spec, seed)
        trained[name] = clf
        newly_trained.append(name)
        _to_device(clf, "cpu")  # dump CPU tensors so ckpts stay device-agnostic
        ckpt = _atomic_pickle_dump(clf, _classifier_ckpt_path(result_dir, name))
        train_manifest["checkpoint"] = ckpt
        manifest["training"][_training_key(name)] = train_manifest
        atomic_json_dump(manifest, manifest_path)
    if newly_trained or manifest.get("status") != "evaluating":
        manifest["status"] = "evaluating"
        atomic_json_dump(manifest, manifest_path)
    print(f"trained classifiers: {sorted(trained)}", flush=True)

    if _grid_done(manifest, args):
        manifest["status"] = "complete"
        manifest["finished_at"] = datetime.now().isoformat()
        manifest.pop("phase_a", None)
        if not manifest.get("array_records"):
            manifest["array_records"] = {
                "y_true": atomic_save_array(y_test.astype(np.int64),
                                            result_dir / "y_true.npy")}
        atomic_json_dump(manifest, manifest_path)
        print(f"complete (resume) result={manifest_path}", flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        return

    if not manifest.get("clean"):
        # clean reference on the 256 Hz round-trip grid (same nominal grid as the
        # noisy/denoised decode inputs)
        X_test_clean100 = _to100(_to256(X_test))
        clean_block = {}
        for name in classifiers:
            clean_block[name] = {"frozen_clean": _predict_metrics(
                trained[name], name, X_test_clean100, y_test, test_rec_ids,
                device)}
        manifest["clean"] = clean_block
        atomic_json_dump(manifest, manifest_path)

    if args.phase_a:
        manifest["status"] = "evaluating"
        manifest["phase_a"] = True
        manifest["array_records"] = {
            "y_true": atomic_save_array(y_test.astype(np.int64),
                                        result_dir / "y_true.npy")}
        atomic_json_dump(manifest, manifest_path)
        print(f"phase-a done result={manifest_path}", flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        return

    # --- 256 Hz test domain + per-noise artifact bank --------------------------
    X_test_256 = _to256(X_test)[:, None, :]             # (n, 1, 7680)
    injector = NoiseInjectorV2(sfreq=RT_SFREQ, seed=43, artifact_partition="test",
                               channel_names=[channel_name])
    injected_cache: Dict[str, Dict[str, Any]] = {}
    for noise_type in args.noise_types:
        injected_cache[noise_type] = injector.inject_dB(
            X_test_256, noise_type, snr_db=[0.0],
            seed=_stable_seed(split_seed, "test", noise_type))

    # --- noisy / denoised test conditions --------------------------------------
    for noise_type in args.noise_types:
        injected = injected_cache[noise_type]
        for snr_db in args.snr_levels:
            condition_key = f"{noise_type}_{float(snr_db):.1f}dB"
            if _condition_covers(manifest["conditions"].get(condition_key),
                                 args.denoisers, classifiers):
                print(f"skip existing condition {condition_key}", flush=True)
                continue
            if condition_key in manifest["conditions"]:
                print(f"recompute incomplete condition {condition_key} "
                      f"(missing denoisers/classifiers)", flush=True)
                del manifest["conditions"][condition_key]
            scale = 10.0 ** (-0.05 * float(snr_db))
            noisy_256 = X_test_256 + injected["noise"] * scale   # (n, 1, 7680)
            noisy_100 = _to100(noisy_256[:, 0, :])
            condition = {
                "noise_type": noise_type,
                "snr_db": float(snr_db),
                "noisy_sha256": sha256_array(noisy_100),
                "spatial_model": injected["spatial_model"],
                "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
                "artifact_epoch_synthesis": injected["artifact_epoch_synthesis"],
                "noisy": {},
                "denoisers": {},
            }
            for name in classifiers:
                condition["noisy"][name] = {"frozen_clean": _predict_metrics(
                    trained[name], name, noisy_100, y_test, test_rec_ids, device)}
            for denoiser in args.denoisers:
                denoised_256 = denoise_overlap_add(
                    noisy_256, denoiser, noise_type, args.dataset, False, device,
                    trial_batch_size=args.denoise_batch_size,
                )
                from denoisers.inference import clear_cache
                clear_cache()
                denoised_100 = _to100(denoised_256[:, 0, :])
                denoiser_entry = {
                    "denoised_sha256": sha256_array(denoised_100),
                    "signal_metrics": compute_all_signal_metrics(
                        noisy_256, denoised_256, X_test_256, sfreq=RT_SFREQ),
                    "classifiers": {},
                }
                for name in classifiers:
                    denoiser_entry["classifiers"][name] = {
                        "frozen_clean": _predict_metrics(
                            trained[name], name, denoised_100, y_test,
                            test_rec_ids, device)}
                condition["denoisers"][denoiser] = denoiser_entry
                del denoised_256, denoised_100
            manifest["conditions"][condition_key] = condition
            atomic_json_dump(manifest, manifest_path)
            print(f"evaluated {args.dataset}/{args.paradigm}/{args.split} "
                  f"{condition_key}", flush=True)
            del noisy_256, noisy_100

    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now().isoformat()
    manifest.pop("phase_a", None)
    manifest["array_records"] = {
        "y_true": atomic_save_array(y_test.astype(np.int64),
                                    result_dir / "y_true.npy"),
    }
    atomic_json_dump(manifest, manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(f"complete result={manifest_path}", flush=True)


if __name__ == "__main__":
    main()
