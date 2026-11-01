#!/usr/bin/env python3
"""Evaluate a preregistered fixed residual mix with DeepSleepNet checkpoints.

This is a paired extension of ``results_sleep_artifact_eval_v1``.  It rebuilds
the exact test noise and generic denoiser output from every complete source
shard, records comparison with stored SHA-256 digests, and evaluates

    residual = noisy + alpha * (generic_denoised - noisy)

with alpha fixed before this grid is opened.  No classifier or denoiser is
trained here.  The experimental unit remains the held-out person/night split.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import run_sleep_artifact_eval as R
from denoisers.inference import clear_cache
from utils.denoising_windows import denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2
from tasks.sleep import loader_npz as sleep

REVISION = "sleep_deepsleepnet_residual_full_grid_v1"
SOURCE_ROOT_DEFAULT = ROOT / "results_sleep_artifact_eval_v1"
OUTPUT_ROOT_DEFAULT = Path(__file__).resolve().parent / "outputs"
ALPHA_DEFAULT = 0.2
SLEEP_LABELS = np.arange(5, dtype=np.int64)


def predict_metrics_fixed_labels(clf, name: str, X: np.ndarray,
                                 y: np.ndarray, rec_ids: np.ndarray,
                                 device: str) -> Dict[str, Any]:
    """Predict once and force the sleep macro-F1 denominator to all five stages."""
    from sklearn.metrics import f1_score

    R._to_device(clf, device)
    try:
        proba = R._predict_proba(clf, name, X, rec_ids)
    finally:
        R._to_device(clf, "cpu")
        torch.cuda.empty_cache()
    pred = np.argmax(proba, axis=1).astype(np.int64)
    metrics = R.compute_task_metrics(y, pred, proba)
    metrics["macro_f1_observed_labels"] = metrics["macro_f1"]
    fixed = f1_score(y, pred, labels=SLEEP_LABELS, average=None,
                     zero_division=0)
    metrics["macro_f1"] = float(np.mean(fixed))
    for label, score in zip(SLEEP_LABELS, fixed):
        metrics[f"f1_class_{int(label)}"] = float(score)
    metrics["metric_label_space"] = [int(v) for v in SLEEP_LABELS]
    return metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=R.DATASETS, required=True)
    p.add_argument("--paradigm", choices=R.PARADIGMS, required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gpu", default="0", help="Logical CUDA index")
    p.add_argument("--alpha", type=float, default=ALPHA_DEFAULT)
    p.add_argument("--denoisers", nargs="+", choices=R.DENOISERS,
                   default=list(R.DENOISERS))
    p.add_argument("--noise-types", nargs="+", choices=R.NOISE_TYPES,
                   default=list(R.NOISE_TYPES))
    p.add_argument("--snr-levels", nargs="+", type=float,
                   default=list(R.SNR_LEVELS))
    p.add_argument("--denoise-batch-size", type=int, default=16)
    p.add_argument("--source-root", type=Path, default=SOURCE_ROOT_DEFAULT)
    p.add_argument("--output-root", type=Path, default=OUTPUT_ROOT_DEFAULT)
    p.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    p.add_argument("--verify-cache-hashes", action="store_true")
    return p.parse_args()


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def checkpoint_path(source_dir: Path, protocol: str, denoiser: str) -> Path:
    den = denoiser if protocol == "denoiser_aware" else "none"
    return (source_dir / "classifier_checkpoints" / protocol / den /
            "DeepSleepNet" / "classifier.pkl")


def training_record(source: Dict[str, Any], protocol: str,
                    denoiser: str) -> Dict[str, Any]:
    key = f"{protocol}/{denoiser}/DeepSleepNet"
    block = source["training"] if protocol == "frozen_clean" \
        else source["phase2_training"]
    if key not in block:
        raise RuntimeError(f"source checkpoint metadata missing: {key}")
    return block[key]


def load_classifier(source_dir: Path, source: Dict[str, Any], protocol: str,
                    denoiser: str, device: str):
    path = checkpoint_path(source_dir, protocol, denoiser)
    record = training_record(source, protocol, denoiser)
    expected = record["checkpoint"]["sha256"]
    if not path.is_file():
        raise FileNotFoundError(path)
    actual = R.sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"checkpoint hash mismatch: {path}: {actual} != {expected}")
    clf = R._pickle_load_cpu(path)
    R._to_device(clf, "cpu")
    return clf, {"path": str(path.relative_to(ROOT)), "sha256": actual}


def complete_cell(cell: Dict[str, Any]) -> bool:
    generic = cell.get("generic", {}).get("classifiers", {}).get("DeepSleepNet", {})
    residual = cell.get("residual", {}).get("classifiers", {}).get("DeepSleepNet", {})
    needed = ("frozen_clean", "noise_augmented", "denoiser_aware")
    return ("current_denoised_sha256" in cell and
            "noisy_denoiser_aware" in cell and
            all(p in generic for p in needed) and
            all(p in residual for p in needed))


def source_condition(source: Dict[str, Any], noise_type: str,
                     snr_db: float) -> tuple[str, Dict[str, Any]]:
    matches = [(k, v) for k, v in source["conditions"].items()
               if v["noise_type"] == noise_type and
               float(v["snr_db"]) == float(snr_db)]
    if len(matches) != 1:
        raise RuntimeError(f"expected one source condition for {noise_type}/{snr_db}, got {len(matches)}")
    return matches[0]


def load_test_only(args: argparse.Namespace, spec: Dict[str, Any]):
    """Load only held-out data; this runner never trains and needs no fit/val."""
    if spec["paradigm"] == R.SUBJECT_WISE:
        recordings = R._recordings_of_persons(
            args.dataset, spec["entry"]["test_persons"])
        block = R._assemble(args.dataset, recordings, args.cache_dir,
                            args.verify_cache_hashes)
        return block["X"], block["y"], block["rec_ids"]
    cand = spec["split"]
    x, y, _ = sleep.load_recording(args.dataset, cand["test_recording"])
    return (np.ascontiguousarray(x, dtype=np.float32),
            y.astype(np.int64, copy=False),
            np.zeros(len(y), dtype=np.int64))


def main() -> None:
    args = parse_args()
    if not (0.0 < args.alpha <= 1.0):
        raise ValueError("alpha must be in (0, 1]")
    if args.dataset == "mass_ss3" and args.paradigm == "cross_night":
        raise ValueError("MASS-SS3 has no cross-night paradigm in this benchmark")

    source_dir = args.source_root / args.dataset / args.paradigm / args.split
    source_path = source_dir / "manifest.json"
    source = read_json(source_path)
    if source.get("status") != "complete" or source.get("phase2_status") != "complete":
        raise RuntimeError(f"source shard is not Phase-1/Phase-2 complete: {source_path}")

    out_dir = args.output_root / args.dataset / args.paradigm / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = open(out_dir / ".lock", "a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"locked: {out_dir}", flush=True)
        return

    identity = {
        "revision": REVISION,
        "dataset": args.dataset,
        "paradigm": args.paradigm,
        "split": args.split,
        "alpha": float(args.alpha),
        "metric_label_space": [int(v) for v in SLEEP_LABELS],
        "macro_f1_policy": "sklearn f1_score labels=[0,1,2,3,4] zero_division=0",
        "denoisers": list(args.denoisers),
        "noise_types": list(args.noise_types),
        "snr_levels": [float(v) for v in args.snr_levels],
        "source_identity_sha256": source.get("identity_sha256"),
        "source_phase2_identity_sha256": source.get("phase2_identity_sha256"),
        "code_sha256": R.sha256_file(Path(__file__)),
    }
    identity_sha = R.sha256_json(identity)
    out_path = out_dir / "manifest.json"
    if out_path.is_file():
        manifest = read_json(out_path)
        if manifest.get("identity_sha256") != identity_sha:
            raise RuntimeError(f"refusing incompatible resume: {out_path}")
        if manifest.get("status") == "complete":
            print(f"already complete: {out_path}", flush=True)
            return
    else:
        manifest = {
            "schema_version": 1,
            "identity": identity,
            "identity_sha256": identity_sha,
            "status": "evaluating",
            "started_at": datetime.now().isoformat(),
            "source_manifest": str(source_path.relative_to(ROOT)),
            "split_meta": source.get("split_meta"),
            "source_clean": {"DeepSleepNet": source["clean"]["DeepSleepNet"]},
            "checkpoints": {},
            "conditions": {},
            "runtime": {
                "host": platform.node(), "pid": os.getpid(),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "logical_device": f"cuda:{args.gpu}",
                "torch": torch.__version__, "numpy": np.__version__,
            },
        }
        R.atomic_json_dump(manifest, out_path)

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    classifiers: Dict[str, Any] = {}
    for protocol, denoiser in [("frozen_clean", "none"),
                                ("noise_augmented", "none")]:
        clf, meta = load_classifier(source_dir, source, protocol, denoiser, device)
        classifiers[f"{protocol}/{denoiser}"] = clf
        manifest["checkpoints"][f"{protocol}/{denoiser}/DeepSleepNet"] = meta
    for denoiser in args.denoisers:
        clf, meta = load_classifier(source_dir, source, "denoiser_aware", denoiser, device)
        classifiers[f"denoiser_aware/{denoiser}"] = clf
        manifest["checkpoints"][f"denoiser_aware/{denoiser}/DeepSleepNet"] = meta
    R.atomic_json_dump(manifest, out_path)

    spec = R._resolve_split(args.dataset, args.paradigm, args.split)
    x_test, y_test, test_rec_ids = load_test_only(args, spec)
    x_clean_256 = R._to256(x_test)[:, None, :]
    x_clean_100 = R._to100(x_clean_256[:, 0, :])
    if "clean_current" not in manifest:
        manifest["clean_current"] = {"DeepSleepNet": {
            "frozen_clean": predict_metrics_fixed_labels(
                classifiers["frozen_clean/none"], "DeepSleepNet", x_clean_100,
                y_test, test_rec_ids, device),
            "noise_augmented": predict_metrics_fixed_labels(
                classifiers["noise_augmented/none"], "DeepSleepNet", x_clean_100,
                y_test, test_rec_ids, device),
            "denoiser_aware": {},
        }}
        for denoiser in args.denoisers:
            manifest["clean_current"]["DeepSleepNet"]["denoiser_aware"][denoiser] = \
                predict_metrics_fixed_labels(classifiers[f"denoiser_aware/{denoiser}"],
                                   "DeepSleepNet", x_clean_100, y_test,
                                   test_rec_ids, device)
        R.atomic_json_dump(manifest, out_path)
    channel_name = sleep.DECODE_CHANNEL[args.dataset]["name"]
    split_seed = R._stable_seed(R.BASE_SPLIT_SEED, args.dataset,
                                args.paradigm, args.split)
    injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=43,
                               artifact_partition="test",
                               channel_names=[channel_name])

    for noise_type in args.noise_types:
        injected = injector.inject_dB(
            x_clean_256, noise_type, snr_db=[0.0],
            seed=R._stable_seed(split_seed, "test", noise_type))
        for snr_db in args.snr_levels:
            source_key, src = source_condition(source, noise_type, snr_db)
            noisy_256 = x_clean_256 + injected["noise"] * (10.0 ** (-0.05 * float(snr_db)))
            noisy_100 = R._to100(noisy_256[:, 0, :])
            noisy_sha = R.sha256_array(noisy_100)
            condition = manifest["conditions"].setdefault(source_key, {
                "noise_type": noise_type,
                "snr_db": float(snr_db),
                "current_noisy_sha256": noisy_sha,
                "source_noisy_sha256": src["noisy_sha256"],
                "source_noisy_hash_matches": noisy_sha == src["noisy_sha256"],
                "noisy": {"DeepSleepNet": {
                    "frozen_clean": predict_metrics_fixed_labels(
                        classifiers["frozen_clean/none"], "DeepSleepNet", noisy_100,
                        y_test, test_rec_ids, device),
                    "noise_augmented": predict_metrics_fixed_labels(
                        classifiers["noise_augmented/none"], "DeepSleepNet", noisy_100,
                        y_test, test_rec_ids, device),
                }},
                "denoisers": {},
            })
            for denoiser in args.denoisers:
                existing = condition["denoisers"].get(denoiser, {})
                if complete_cell(existing):
                    continue
                started = time.time()
                denoised_256 = denoise_overlap_add(
                    noisy_256, denoiser, noise_type, args.dataset, False, device,
                    trial_batch_size=args.denoise_batch_size)
                clear_cache()
                denoised_100 = R._to100(denoised_256[:, 0, :])
                den_sha = R.sha256_array(denoised_100)
                mixed_256 = noisy_256 + float(args.alpha) * (denoised_256 - noisy_256)
                mixed_100 = R._to100(mixed_256[:, 0, :])
                generic_results = {}
                residual_results = {}
                for protocol, key in [
                    ("frozen_clean", "frozen_clean/none"),
                    ("noise_augmented", "noise_augmented/none"),
                    ("denoiser_aware", f"denoiser_aware/{denoiser}"),
                ]:
                    generic_results[protocol] = predict_metrics_fixed_labels(
                        classifiers[key], "DeepSleepNet", denoised_100, y_test,
                        test_rec_ids, device)
                    residual_results[protocol] = predict_metrics_fixed_labels(
                        classifiers[key], "DeepSleepNet", mixed_100, y_test,
                        test_rec_ids, device)
                condition["denoisers"][denoiser] = {
                    "source_manifest_denoised_sha256":
                        src["denoisers"][denoiser]["denoised_sha256"],
                    "source_denoised_hash_matches": den_sha ==
                        src["denoisers"][denoiser]["denoised_sha256"],
                    "current_denoised_sha256": den_sha,
                    "noisy_denoiser_aware": predict_metrics_fixed_labels(
                        classifiers[f"denoiser_aware/{denoiser}"], "DeepSleepNet",
                        noisy_100, y_test, test_rec_ids, device),
                    "generic": {
                        "signal_metrics": R.compute_all_signal_metrics(
                            noisy_256, denoised_256, x_clean_256,
                            sfreq=R.RT_SFREQ),
                        "classifiers": {"DeepSleepNet": generic_results},
                    },
                    "residual": {
                        "alpha": float(args.alpha),
                        "mixed_sha256": R.sha256_array(mixed_100),
                        "signal_metrics": R.compute_all_signal_metrics(
                            noisy_256, mixed_256, x_clean_256,
                            sfreq=R.RT_SFREQ),
                        "classifiers": {"DeepSleepNet": residual_results},
                    },
                    "seconds": time.time() - started,
                }
                manifest["conditions"][source_key] = condition
                R.atomic_json_dump(manifest, out_path)
                print(f"evaluated {args.dataset}/{args.paradigm}/{args.split} "
                      f"{source_key}/{denoiser}", flush=True)
                del denoised_256, denoised_100, mixed_256, mixed_100
            del noisy_256, noisy_100
        del injected

    manifest["status"] = "complete"
    manifest["finished_at"] = datetime.now().isoformat()
    R.atomic_json_dump(manifest, out_path)
    print(f"complete result={out_path}", flush=True)


if __name__ == "__main__":
    main()
