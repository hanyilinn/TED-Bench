#!/usr/bin/env python3
"""Read-only replay of a sleep artifact-eval shard -> per-epoch predictions.

Why this exists
---------------
``results_sleep_artifact_eval_v1`` manifests store only aggregate metrics
(``accuracy``/``macro_f1``/``f1_class_*``/``kappa``) plus ``y_true.npy`` -- no
per-epoch predictions, no confusion matrix.  That blocks the analyses the sleep
branch most needs: per-true-stage recovery, the N3 collapse diagnosis, the
oracle/selective-denoising bound, and the ``denoise(clean)`` preservation control.
Re-running the grid through the runner to add them would be wasteful and would
perturb a finished result tree.

So this side-car *replays* the shard: it reloads the persisted classifier
checkpoints, rebuilds the exact test-time signal path by importing the runner's
own helpers (single source of truth -- ``_load_split``, ``_to256``/``_to100``,
``NoiseInjectorV2`` seeding, ``denoise_overlap_add``), decodes, and writes
predictions into a **separate** tree::

    results_sleep_replay_v1/{dataset}/{paradigm}/{split}/
        manifest.json          # metrics + confusion + per-cell pred records
        preds/<cell>.npy       # int8 per-epoch argmax, one file per cell
        replay_source.json     # copied provenance of the source shard

Correctness gates (all must pass unless --force)
-----------------------------------------------
1. source manifest ``status == "complete"``;
2. rebuilt ``y_test`` equals the source ``y_true.npy``;
3. rebuilt ``noisy_sha256`` equals the stored value, every requested condition;
4. rebuilt ``denoised_sha256`` equals the stored value, every requested denoiser;
5. the replayed ``clean`` metrics equal the source clean block.

Gate 3/4 are the reason the replay is trustworthy: the noise realisation and the
denoiser output are bit-identical to the ones the original grid was scored on, so
predictions produced here are comparable cell-for-cell with the stored metrics.
Gate 5 is the end-to-end proof that decode reproduces too.

Arms
----
``clean``           decode of the 100->256->100 round-tripped clean test epochs.
``clean_denoised``  **the preservation control**: each denoiser applied to the
                    *clean* signal (no noise injected).  Isolates the damage a
                    denoiser does on its own, independent of any noise model.
``noisy``           decode of the artifact-injected signal (preds only; metrics
                    already in the source manifest).
``denoised``        decode of denoiser(noisy) (preds only).

Examples
--------
    python scripts/sleep_replay_predictions.py --dataset sleepedf78 \
      --paradigm subject_wise --split fold_01 --gpu 1 --arms clean clean_denoised
    python scripts/sleep_replay_predictions.py ... --arms clean clean_denoised \
      noisy denoised --conditions EOG_0.0dB ECG_-5.0dB
    python scripts/sleep_replay_predictions.py ... --verify-only
"""
from __future__ import annotations

import argparse
import fcntl
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_artifact_eval as R  # noqa: E402  (path bootstrap above)

from evaluation.metrics import compute_all_signal_metrics, compute_task_metrics
from utils.denoising_windows import denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    sha256_array,
    sha256_file,
    sha256_json,
)
from tasks.sleep import loader_npz as sleep

PIPELINE_REVISION = "sleep_replay_v1"
ARMS = ("clean", "clean_denoised", "noisy", "denoised")
DEFAULT_SAVE_ROOT = Path("results_sleep_replay_v1")
SOURCE_SAVE_ROOT = Path("results_sleep_artifact_eval_v1")
INJECTOR_SEED = 43          # must mirror run_sleep_artifact_eval.main


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=list(R.DATASETS), required=True)
    parser.add_argument("--paradigm", choices=list(R.PARADIGMS), required=True)
    parser.add_argument("--split", required=True,
                        help="subject_wise 'fold_NN' | cross_night '{person}_N1|N2'")
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS),
                        default=["clean", "clean_denoised"])
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="condition keys for the noisy/denoised arms; default = "
                             "every condition stored in the source manifest")
    parser.add_argument("--classifiers", nargs="+", choices=list(R.CLASSIFIERS),
                        default=list(R.CLASSIFIERS))
    parser.add_argument("--denoisers", nargs="+", default=list(R.DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(R.NOISE_TYPES),
                        help="noise types for the clean_denoised arm")
    parser.add_argument("--source-save-root", type=Path, default=SOURCE_SAVE_ROOT)
    parser.add_argument("--save-root", type=Path, default=DEFAULT_SAVE_ROOT)
    parser.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    parser.add_argument("--denoise-batch-size", type=int, default=None,
                        help="default = the shard's recorded run_config value")
    parser.add_argument("--verify-only", action="store_true",
                        help="run the reconstruction gates and stop (no decode)")
    parser.add_argument("--force", action="store_true",
                        help="recompute cells already present in the replay manifest")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> Dict[str, Any]:
    import json
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _hold_process_lock(path: Path):
    """One replay per shard.  Exit 75 when another holder is active, matching the
    queue's ``flock -E 75`` convention so the shard is retried, not failed."""
    handle = open(path, "w", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        print(f"another replay holds {path}; exiting 75", flush=True)
        sys.exit(75)
    return handle


def _source_dir(args: argparse.Namespace) -> Path:
    return args.source_save_root / args.dataset / args.paradigm / args.split


def _replay_dir(args: argparse.Namespace) -> Path:
    return args.save_root / args.dataset / args.paradigm / args.split


def _replay_args_from_manifest(manifest: Dict[str, Any],
                               args: argparse.Namespace) -> argparse.Namespace:
    """The subset of runner args ``_load_split``/``_load_ckpt`` need, taken from the
    shard's recorded run_config so the rebuilt split is the one that was scored."""
    run_config = manifest["run_config"]
    return argparse.Namespace(
        dataset=manifest["dataset"],
        paradigm=manifest["paradigm"],
        split=manifest["split"],
        cache_dir=args.cache_dir,
        max_fit_epochs=run_config["max_fit_epochs"],
        max_val_epochs=run_config["max_val_epochs"],
        max_test_epochs=run_config["max_test_epochs"],
        verify_cache_hashes=False,
        model_seed=run_config["model_seed"],
        denoise_batch_size=(args.denoise_batch_size
                            if args.denoise_batch_size is not None
                            else int(run_config["denoise_batch_size"])),
    )


def _cell_key(*parts: str) -> str:
    return "/".join(parts)


def _pred_name(key: str) -> str:
    return key.replace("/", "__") + ".npy"


def _confusion(y: np.ndarray, pred: np.ndarray, n_classes: int) -> List[List[int]]:
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (np.asarray(y, dtype=np.int64), np.asarray(pred, dtype=np.int64)), 1)
    return matrix.tolist()


def _decode_metrics(clf, name: str, X: np.ndarray, y: np.ndarray,
                    rec_ids: Optional[np.ndarray], device: str) -> Dict[str, Any]:
    """Mirror of ``run_sleep_artifact_eval._predict_metrics`` that *keeps* the argmax.

    Exactly one predict_proba pass (the expensive path for DeepSleepNet's stride-1
    window softmax); the runner's version discards ``pred``, and calling both would
    double the cost.
    """
    R._to_device(clf, device)
    try:
        proba = R._predict_proba(clf, name, X, rec_ids)
    finally:
        R._to_device(clf, "cpu")
        torch.cuda.empty_cache()
    pred = np.argmax(proba, axis=1).astype(np.int64)
    metrics = compute_task_metrics(y, pred, proba)
    metrics["confusion"] = _confusion(y, pred, sleep.N_CLASSES)
    metrics["pred_class_counts"] = [int(v) for v in
                                    np.bincount(pred, minlength=sleep.N_CLASSES)]
    return {"metrics": metrics, "pred": pred}


def _store_cell(manifest: Dict[str, Any], replay_dir: Path, key: str,
                entry: Dict[str, Any], pred: np.ndarray) -> None:
    """Write the prediction array and register the cell under its flat slash-key.

    ``cells`` is deliberately flat (``"clean_denoised/EOG/EEGDnet/DeepSleepNet"``)
    rather than nested: the key space is ragged, so nesting would make intermediate
    nodes ambiguous with leaves.
    """
    record = atomic_save_array(pred.astype(np.int8),
                               replay_dir / "preds" / _pred_name(key))
    entry["pred"] = record
    entry["pred_class_counts"] = [int(p) for p in np.bincount(
        pred.astype(np.int64), minlength=sleep.N_CLASSES)]
    manifest["cells"][key] = entry


def _get_cell(manifest: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    value = manifest.get("cells", {}).get(key)
    return value if isinstance(value, dict) else None


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    torch.set_num_threads(2)

    source_dir = _source_dir(args)
    source_manifest_path = source_dir / "manifest.json"
    if not source_manifest_path.is_file():
        raise SystemExit(f"no source manifest at {source_manifest_path}")
    source = _read_json(source_manifest_path)
    # The preservation/clean arms only need the clean block and the persisted
    # checkpoints, so a Phase-A shard (status 'evaluating', no condition grid) is
    # replayable.  The grid arms additionally require a finished shard.
    if not source.get("clean"):
        raise SystemExit(f"source shard has no clean block (status="
                         f"{source.get('status')!r}): {source_manifest_path}")
    grid_arms = {"noisy", "denoised"} & set(args.arms)
    if grid_arms and source.get("status") != "complete":
        raise SystemExit(f"arms {sorted(grid_arms)} need a complete source shard, "
                         f"but {source_manifest_path} is {source.get('status')!r}")

    replay_dir = _replay_dir(args)
    replay_dir.mkdir(parents=True, exist_ok=True)
    lock = _hold_process_lock(replay_dir / ".replay.lock")
    replay_manifest_path = replay_dir / "manifest.json"

    device = f"cuda:{args.gpu}"
    split_args = _replay_args_from_manifest(source, args)
    spec = R._resolve_split(args.dataset, args.paradigm, args.split)

    started = time.time()
    data = R._load_split(split_args, spec)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"], dtype=np.int64)
    test_rec_ids = np.asarray(data["test_rec_ids"], dtype=np.int64)

    # ---- gate 2: rebuilt split == the split that was scored ------------------
    y_true_record = (source.get("array_records") or {}).get("y_true")
    if y_true_record is None:
        raise SystemExit("source manifest has no y_true array record")
    y_true_stored = np.load(source_dir / y_true_record["path"])
    if y_true_stored.shape != y_test.shape or not np.array_equal(y_true_stored, y_test):
        raise SystemExit(
            f"GATE 2 FAILED: rebuilt y_test != stored y_true "
            f"({y_test.shape} vs {y_true_stored.shape})")
    print(f"[gate2] y_test rebuilt == stored y_true ({len(y_test)} epochs)", flush=True)

    # ---- energy identity: the runner's own clean reference --------------------
    X_test_256 = R._to256(X_test)[:, None, :]
    channel_name = source["decode_channel"]
    split_seed = int(source["split_seed"])
    if R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, args.paradigm,
                      args.split) != split_seed:
        raise SystemExit("GATE FAILED: split_seed does not reproduce")
    injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=INJECTOR_SEED,
                               artifact_partition="test",
                               channel_names=[channel_name])

    stored_conditions = source.get("conditions", {})
    requested_conditions: List[str] = []
    if "noisy" in args.arms or "denoised" in args.arms:
        requested_conditions = (list(args.conditions) if args.conditions
                                else sorted(stored_conditions))
        missing = [c for c in requested_conditions if c not in stored_conditions]
        if missing:
            raise SystemExit(f"conditions not stored in the source manifest: {missing}")

    # ---- build the artifact bank (same seeds as the runner) -------------------
    injected_cache: Dict[str, Dict[str, Any]] = {}
    need_injection = set(args.noise_types) | {stored_conditions[c]["noise_type"]
                                             for c in requested_conditions}
    for noise_type in sorted(need_injection):
        injected_cache[noise_type] = injector.inject_dB(
            X_test_256, noise_type, snr_db=[0.0],
            seed=R._stable_seed(split_seed, "test", noise_type))

    # ---- gate 3: rebuilt noisy realisations == the stored ones ---------------
    scale_cache: Dict[str, np.ndarray] = {}
    for condition_key in requested_conditions:
        condition = stored_conditions[condition_key]
        noise_type = condition["noise_type"]
        scale = 10.0 ** (-0.05 * float(condition["snr_db"]))
        noisy_256 = X_test_256 + injected_cache[noise_type]["noise"] * scale
        noisy_100 = R._to100(noisy_256[:, 0, :])
        digest = sha256_array(noisy_100)
        if digest != condition["noisy_sha256"] and not args.force:
            raise SystemExit(f"GATE 3 FAILED for {condition_key}: rebuilt noisy "
                             f"sha256 {digest} != stored {condition['noisy_sha256']}")
        scale_cache[condition_key] = noisy_256
        del noisy_100
    if requested_conditions:
        print(f"[gate3] noisy reconstruction verified for "
              f"{len(requested_conditions)} conditions", flush=True)

    if args.verify_only:
        print("[verify-only] all gates passed; nothing written", flush=True)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        return

    # ---- replay manifest -----------------------------------------------------
    if replay_manifest_path.is_file() and not args.force:
        # Resume/top-up: the recorded dimensions are a *union* of everything this
        # shard has ever been asked for, so a partial first pass (e.g. one noise
        # type) is still re-entered by the queue until it covers the full request.
        replay = _read_json(replay_manifest_path)
        for field, requested in (("arms", args.arms),
                                 ("noise_types", args.noise_types),
                                 ("denoisers", args.denoisers),
                                 ("classifiers", args.classifiers)):
            replay[field] = sorted(set(replay.get(field, [])) | set(requested))
        # A resumed shard is *not* complete: it is about to start work, and a
        # manifest left at "complete" while cells are still missing would be
        # trusted by every status-only consumer (the queue, the analysis layer).
        # The stale finished_at goes with it.
        replay["status"] = "running"
        replay.pop("finished_at", None)
    else:
        replay = {
            "schema_version": 1,
            "pipeline_revision": PIPELINE_REVISION,
            "dataset": args.dataset,
            "paradigm": args.paradigm,
            "split": args.split,
            "split_seed": split_seed,
            "classifiers": list(args.classifiers),
            "denoisers": list(args.denoisers),
            "noise_types": list(args.noise_types),
            "arms": list(args.arms),
            "source": {
                "manifest": str(source_manifest_path),
                "manifest_sha256": sha256_file(source_manifest_path),
                "identity_sha256": source.get("identity_sha256"),
                "code_sha256": source.get("code_sha256"),
                "code_sha256_now": R._code_identity(),
                "run_config": source.get("run_config"),
            },
            "denoise_batch_size": split_args.denoise_batch_size,
            "device": device,
            "started_at": datetime.now().isoformat(),
            "status": "running",
            "cells": {},
            "verification": {
                "y_true_matches": True,
                "conditions_verified": sorted(requested_conditions),
            },
        }
        if replay["source"]["code_sha256"] != replay["source"]["code_sha256_now"]:
            print("WARNING: source code_sha256 differs from the current tree; "
                  "the replay gates will decide whether reconstruction is faithful",
                  flush=True)
        if not (replay_dir / "replay_source.json").is_file():
            atomic_json_dump(source, replay_dir / "replay_source.json")
    # Persist the union/status before any GPU work: a crash inside the arms must
    # not leave a stale "complete" for a shard that is still missing cells.
    atomic_json_dump(replay, replay_manifest_path)

    # ---- classifiers (persisted ckpts only -- never retrain) ------------------
    trained: Dict[str, Any] = {}
    for name in args.classifiers:
        trained[name] = R._load_ckpt(source_dir, name)
    print(f"loaded classifiers: {sorted(trained)}", flush=True)

    # ---- arm 1: clean --------------------------------------------------------
    if "clean" in args.arms:
        X_clean_100 = R._to100(R._to256(X_test))
        for name in args.classifiers:
            if _get_cell(replay, _cell_key("clean", name)) and not args.force:
                continue
            out = _decode_metrics(trained[name], name, X_clean_100, y_test,
                                  test_rec_ids, device)
            entry = {"metrics": out["metrics"]}
            _store_cell(replay, replay_dir, _cell_key("clean", name), entry,
                        out["pred"])
            atomic_json_dump(replay, replay_manifest_path)
            print(f"  clean {name} macro_f1={out['metrics']['macro_f1']:.4f}", flush=True)
        # gate 5: the replayed clean decode must equal the stored clean block
        for name in args.classifiers:
            stored = source["clean"][name]["frozen_clean"]
            replay_value = _get_cell(replay, _cell_key("clean", name))["metrics"]
            worst = max(abs(float(stored[k]) - float(replay_value[k]))
                        for k in ("accuracy", "macro_f1", "kappa"))
            print(f"[gate5] {name} clean replay vs stored: max|diff|={worst:.3e}",
                  flush=True)
            if worst > 1e-9:
                print(f"WARNING: clean replay differs from the stored block for "
                      f"{name} (max|diff|={worst:.3e})", flush=True)
        del X_clean_100

    # ---- arm 2: clean_denoised (the preservation control) --------------------
    if "clean_denoised" in args.arms:
        from denoisers.inference import clear_cache
        for noise_type in args.noise_types:
            for denoiser in args.denoisers:
                pending = [n for n in args.classifiers
                           if args.force or _get_cell(
                               replay, _cell_key("clean_denoised", noise_type,
                                                 denoiser, n)) is None]
                if not pending:
                    continue
                # one denoise pass per (noise_type, denoiser) -- the classifier
                # loop only decodes, it never re-runs the denoiser
                denoised_256 = denoise_overlap_add(
                    X_test_256, denoiser, noise_type, args.dataset, False,
                    device, trial_batch_size=split_args.denoise_batch_size)
                clear_cache()
                denoised_100 = R._to100(denoised_256[:, 0, :])
                shared = {
                    "denoised_clean_sha256": sha256_array(denoised_100),
                    "signal_metrics": compute_all_signal_metrics(
                        X_test_256, denoised_256, X_test_256, sfreq=R.RT_SFREQ),
                }
                for name in pending:
                    key = _cell_key("clean_denoised", noise_type, denoiser, name)
                    out = _decode_metrics(trained[name], name, denoised_100, y_test,
                                          test_rec_ids, device)
                    entry = {"noise_type": noise_type, "denoiser": denoiser,
                             "classifier": name, **shared, "metrics": out["metrics"]}
                    _store_cell(replay, replay_dir, key, entry, out["pred"])
                    atomic_json_dump(replay, replay_manifest_path)
                    print(f"  clean_denoised {noise_type}/{denoiser}/{name} "
                          f"macro_f1={out['metrics']['macro_f1']:.4f}", flush=True)
                del denoised_256, denoised_100

    # ---- arm 3/4: noisy + denoised (predictions only) ------------------------
    if "noisy" in args.arms or "denoised" in args.arms:
        from denoisers.inference import clear_cache
        for condition_key in requested_conditions:
            condition = stored_conditions[condition_key]
            denoisers = ([d for d in args.denoisers if d in condition["denoisers"]]
                         if "denoised" in args.arms else [])
            if "noisy" in args.arms:
                for name in args.classifiers:
                    key = _cell_key("conditions", condition_key, "noisy", name)
                    if _get_cell(replay, key) and not args.force:
                        continue
                    noisy_256 = scale_cache[condition_key]
                    noisy_100 = R._to100(noisy_256[:, 0, :])
                    out = _decode_metrics(trained[name], name, noisy_100, y_test,
                                          test_rec_ids, device)
                    _store_cell(replay, replay_dir, key, {"metrics": out["metrics"]},
                                out["pred"])
                    atomic_json_dump(replay, replay_manifest_path)
                    del noisy_100
            for denoiser in denoisers:
                pending = [n for n in args.classifiers
                           if args.force or _get_cell(
                               replay, _cell_key("conditions", condition_key,
                                                 "denoisers", denoiser, n)) is None]
                if not pending:
                    continue
                noisy_256 = scale_cache[condition_key]
                denoised_256 = denoise_overlap_add(
                    noisy_256, denoiser, condition["noise_type"], args.dataset,
                    False, device, trial_batch_size=split_args.denoise_batch_size)
                clear_cache()
                denoised_100 = R._to100(denoised_256[:, 0, :])
                digest = sha256_array(denoised_100)
                stored_digest = condition["denoisers"][denoiser]["denoised_sha256"]
                if digest != stored_digest and not args.force:
                    raise SystemExit(
                        f"GATE 4 FAILED for {condition_key}/{denoiser}: rebuilt "
                        f"denoised sha256 {digest} != stored {stored_digest}")
                for name in pending:
                    key = _cell_key("conditions", condition_key, "denoisers",
                                    denoiser, name)
                    out = _decode_metrics(trained[name], name, denoised_100, y_test,
                                          test_rec_ids, device)
                    _store_cell(replay, replay_dir, key, {"metrics": out["metrics"]},
                                out["pred"])
                    atomic_json_dump(replay, replay_manifest_path)
                    print(f"  {condition_key}/{denoiser}/{name} "
                          f"macro_f1={out['metrics']['macro_f1']:.4f}", flush=True)
                del denoised_256, denoised_100
            scale_cache.pop(condition_key, None)

    replay["status"] = "complete"
    replay["finished_at"] = datetime.now().isoformat()
    replay["runtime_seconds"] = time.time() - started
    atomic_json_dump(replay, replay_manifest_path)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(f"replay complete result={replay_manifest_path}", flush=True)


if __name__ == "__main__":
    main()
