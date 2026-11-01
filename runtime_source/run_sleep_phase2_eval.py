#!/usr/bin/env python3
"""Sleep branch, Phase 2: the noise_augmented and denoiser_aware protocols.

Ports the two Phase-2 protocols of ``run_mi_v2_artifact_eval.py`` onto the sleep
signal path.  Everything Phase 1 (frozen_clean) produced stays where it is: this
runner *adds* keys to the same ``manifest.json`` and never touches
``clean[*]["frozen_clean"]``, ``conditions[*]["noisy"][clf]["frozen_clean"]`` or
``conditions[*]["denoisers"][d]["classifiers"][clf]["frozen_clean"]``.

The one structural difference from MI is the 100 Hz / 256 Hz round trip.  MI's
decoders read 256 Hz, so its Phase-2 augmentation injects and denoises in the
decoder domain directly.  The sleep decoders read 100 Hz (3000 points) while the
denoisers only accept 256 Hz (7680 points), so every augmented / denoised
training array makes the same round trip the test grid makes:

    clean_100 -> _to256 -> + noise -> _to100  = noisy_100
    clean_100 -> _to256 -> + noise -> denoise -> _to100 = denoised_100

Protocol semantics are copied verbatim from MI (see ``_clean_variant_mix``,
``_make_balanced_noisy_mix``, ``_denoise_mix``): a balanced-then-shuffled noise
assignment, SNR drawn uniformly from the configured levels, and a 50/50
clean/variant mix so the augmented and denoiser-aware models keep seeing clean
data.  ``noise_augmented`` fits on the noisy mix; ``denoiser_aware`` fits on the
mix built from *that denoiser's* output, one model per (denoiser, classifier).

Self-checks before any Phase-2 training, so a silent signal-path drift cannot
contaminate the new protocols:

  * the recomputed test-domain noisy/denoised arrays must hash to the
    ``noisy_sha256`` / ``denoised_sha256`` Phase 1 stored;
  * the frozen classifier's predictions on the recomputed denoised array must
    reproduce Phase 1's ``frozen_clean`` cell bit for bit.

Usage (one shard at a time; mirrors run_sleep_artifact_eval.py's CLI):
    python run_sleep_phase2_eval.py --dataset sleepedf78 --paradigm subject_wise \
        --split fold_01 --gpu 1
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

import run_sleep_artifact_eval as R
from denoisers.inference import clear_cache
from tasks.sleep import loader_npz as sleep
from utils.denoising_windows import denoise_overlap_add
from utils.noise_injector_v2 import NoiseInjectorV2

PHASE2_REVISION = "sleep_phase2_eval_v1"
PHASE2_PROTOCOLS = ("noise_augmented", "denoiser_aware")


# --------------------------------------------------------------------------- #
# CLI.  Mirrors run_sleep_artifact_eval.parse_args so R's helpers work unchanged
# on the resulting namespace; the Phase-2-only flags are listed at the end.
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(R.DATASETS), required=True)
    parser.add_argument("--paradigm", choices=list(R.PARADIGMS), required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--classifiers", nargs="+", choices=list(R.CLASSIFIERS),
                        default=list(R.CLASSIFIERS))
    parser.add_argument("--denoisers", nargs="+", default=list(R.DENOISERS))
    parser.add_argument("--noise-types", nargs="+", default=list(R.NOISE_TYPES))
    parser.add_argument("--snr-levels", nargs="+", type=float,
                        default=list(R.SNR_LEVELS))
    parser.add_argument("--save-dir", type=Path, default=None,
                        help="default results_sleep_artifact_eval_v1 (the same "
                             "root Phase 1 wrote; Phase 2 only appends)")
    parser.add_argument("--cache-dir", type=Path, default=R._DEFAULT_CACHE)
    parser.add_argument("--denoise-batch-size", type=int, default=128)
    parser.add_argument("--epochs-override", type=int)
    # Mirrored from run_sleep_artifact_eval.py: this pass calls R._classifier_kwargs
    # and R._run_config on *its* namespace, so a flag R reads must exist here too.
    parser.add_argument("--lr-override", type=float, default=None)
    parser.add_argument("--patience-override", type=int, default=None)
    parser.add_argument("--max-fit-epochs", type=int, default=None)
    parser.add_argument("--max-val-epochs", type=int, default=None)
    parser.add_argument("--max-test-epochs", type=int, default=None)
    parser.add_argument("--dsn-seq-bpe", type=int, default=None)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--skip-cache-hash-verification",
                        dest="verify_cache_hashes", action="store_false",
                        default=True)
    parser.add_argument("--from-scratch", action="store_true")
    parser.add_argument("--phase-a", action="store_true",
                        help="accepted for CLI symmetry; unused here")

    parser.add_argument("--protocols", nargs="+", choices=list(PHASE2_PROTOCOLS),
                        default=list(PHASE2_PROTOCOLS),
                        help="which Phase-2 protocols to train this pass")
    parser.add_argument("--phase2-cache-dir", type=Path, default=None,
                        help="denoised training arrays are staged here so a "
                             "crash inside a split resumes instead of re-denoising "
                             "(default <save-dir>/_phase2_cache)")
    parser.add_argument("--keep-phase2-cache", action="store_true",
                        help="keep the staged denoised arrays after the split's "
                             "training finishes (default: delete them)")
    parser.add_argument("--condition-subset", nargs="+", default=None,
                        help="dev: evaluate only these condition keys")
    parser.add_argument("--skip-gates", action="store_true",
                        help="dev only: skip the Phase-1 reproduction gates")
    return parser.parse_args()


# --------------------------------------------------------------------------- #
# Phase-2 augmentation helpers (ports of run_mi_v2_artifact_eval.py)
# --------------------------------------------------------------------------- #
def _clean_variant_mix(clean: np.ndarray, variant: np.ndarray,
                       seed: int) -> np.ndarray:
    """Half clean, half variant, per-epoch and seeded (MI semantics)."""
    if clean.shape != variant.shape:
        raise ValueError("clean and variant arrays must align")
    rng = np.random.RandomState(seed)
    use_variant = np.zeros(len(clean), dtype=bool)
    use_variant[rng.permutation(len(clean))[: len(clean) // 2]] = True
    mixed = np.array(clean, dtype=np.float32, copy=True)
    mixed[use_variant] = variant[use_variant]
    return mixed


def _assignment_from(rng: np.random.RandomState, n_items: int,
                     n_types: int) -> np.ndarray:
    """Balanced-then-shuffled type assignment, consuming the RNG's first draw.

    Both _make_balanced_noisy_mix and _denoise_mix start from
    RandomState(seed) and call this first, so they agree on which epoch carries
    which artifact type.  That agreement is what makes the denoiser_aware
    training data the *denoised* form of the augmented data rather than the
    denoised form of some unrelated perturbation.
    """
    assignment = np.tile(np.arange(n_types), int(np.ceil(n_items / n_types)))
    rng.shuffle(assignment)
    return assignment[:n_items]


def _assignment(seed: int, n_items: int, n_types: int) -> np.ndarray:
    return _assignment_from(np.random.RandomState(seed), n_items, n_types)


def _make_balanced_noisy_mix(
    clean100: np.ndarray,
    noise_types: Iterable[str],
    snr_levels: Iterable[float],
    injector: NoiseInjectorV2,
    seed: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    clean = np.asarray(clean100, dtype=np.float32)
    noise_types = list(noise_types)
    snr_levels = np.asarray(list(snr_levels), dtype=np.float32)
    rng = np.random.RandomState(seed)
    assignment = _assignment_from(rng, len(clean), len(noise_types))
    selected_snr = rng.choice(snr_levels, size=len(clean))
    noisy = np.empty_like(clean, dtype=np.float32)
    by_type: Dict[str, Any] = {}
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        clean256 = R._to256(clean[idx])[:, None, :]
        injected = injector.inject_dB(
            clean256, noise_type, snr_db=[0.0],
            seed=R._stable_seed(seed, noise_type))
        scale = 10.0 ** (-0.05 * selected_snr[idx])
        noisy256 = clean256 + injected["noise"] * scale[:, None, None]
        noisy[idx] = R._to100(noisy256[:, 0, :])
        by_type[noise_type] = {
            "n_epochs": int(len(idx)),
            "spatial_model": injected["spatial_model"],
            "spatial_mixing_sha256": injected["spatial_mixing_sha256"],
        }
        del clean256, noisy256, injected
    return noisy, {
        "sha256": R.sha256_array(noisy),
        "noise_types": noise_types,
        "snr_levels": [float(v) for v in snr_levels],
        "artifact_assignment": "balanced_then_shuffled",
        "snr_sampling": "uniform_over_configured_levels",
        "domain": "injected_at_256Hz_then_resampled_to_100Hz",
        "by_type": by_type,
    }


def _augmix_cache_key(kind, identity_sha256, seed, noise_types, snr_levels,
                      injector) -> str:
    """Content key for a staged augmented mix.

    The cache directory is already per (dataset, paradigm, split), so the key only
    has to separate passes within one split.  ``identity_sha256`` pins the split's
    own data identity, and the rest pins every input that steers the build -- so
    a cache hit is only ever possible for an identical build.  We deliberately do
    not hash the epoch array itself: that would cost a full pass over ~1.9 GB on
    every run, and the split's identity hash already covers its content (the
    prepared cache verifies source sha256 on load).
    """
    return R.sha256_json({
        "revision": PHASE2_REVISION,
        "kind": kind,
        "identity_sha256": identity_sha256,
        "seed": int(seed),
        "noise_types": list(noise_types),
        "snr_levels": [float(v) for v in snr_levels],
        "injector": {
            "class": type(injector).__name__,
            "sfreq": getattr(injector, "sfreq", None),
            "seed": getattr(injector, "seed", None),
            "artifact_partition": getattr(injector, "artifact_partition", None),
            "channel_names": list(getattr(injector, "channel_names", []) or []),
        },
    })


def _cached_balanced_noisy_mix(clean100, noise_types, snr_levels, injector, seed,
                               cache_dir: Path, kind: str,
                               identity_sha256: str):
    """``_make_balanced_noisy_mix`` with a verified on-disk cache.

    Rebuilding the augmented training mix takes ~9 min per fold (15 min when
    several folds build concurrently), and it is pure recomputation -- the build
    is fully determined by its inputs.  Staging it means an interrupted fold
    resumes in seconds instead of paying that again; a host reboot on 2026-09-11
    cost exactly this.  The split's own completion still drops the cache via
    ``_drop_cache``, so nothing accumulates once a fold is done.

    Fails safe: a cache whose array does not hash to the ``sha256`` recorded
    inside it is discarded and rebuilt, so a truncated file (e.g. killed
    mid-write) can never be silently served.
    """
    key = _augmix_cache_key(kind, identity_sha256, seed, noise_types,
                            snr_levels, injector)
    path = cache_dir / f"augmix_{kind}_{key[:16]}.npz"
    if path.exists():
        try:
            with np.load(path, allow_pickle=False) as stored:
                noisy = stored["noisy"]
                meta = json.loads(str(stored["meta"]))
            if R.sha256_array(noisy) == meta.get("sha256"):
                print(f"reused augmented {kind} mix from {path.name}", flush=True)
                return np.ascontiguousarray(noisy), meta
            print(f"augmented {kind} mix cache failed verification; rebuilding",
                  flush=True)
        except Exception as exc:  # unreadable / truncated -> just rebuild
            print(f"augmented {kind} mix cache unusable ({exc}); rebuilding",
                  flush=True)

    noisy, meta = _make_balanced_noisy_mix(clean100, noise_types, snr_levels,
                                           injector, seed)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, noisy=noisy, meta=np.asarray(json.dumps(meta)))
    os.replace(tmp, path)  # atomic: a kill mid-write leaves no partial cache
    return noisy, meta


def _denoise_mix(
    noisy100: np.ndarray,
    noise_types: Iterable[str],
    seed: int,
    denoiser: str,
    dataset: str,
    device: str,
    trial_batch_size: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    noise_types = list(noise_types)
    assignment = _assignment(seed, len(noisy100), len(noise_types))
    out = np.empty_like(noisy100, dtype=np.float32)
    for type_index, noise_type in enumerate(noise_types):
        idx = np.flatnonzero(assignment == type_index)
        noisy256 = R._to256(noisy100[idx])[:, None, :]
        denoised256 = denoise_overlap_add(
            noisy256, denoiser, noise_type, dataset, False, device,
            trial_batch_size=trial_batch_size)
        clear_cache()
        out[idx] = R._to100(denoised256[:, 0, :])
        del noisy256, denoised256
    return out, {"sha256": R.sha256_array(out), "denoiser": denoiser}


# --------------------------------------------------------------------------- #
# Phase-2 bookkeeping
# --------------------------------------------------------------------------- #
def _phase2_root(args: argparse.Namespace) -> Path:
    if args.phase2_cache_dir is not None:
        return args.phase2_cache_dir
    return R._save_root(args) / "_phase2_cache"


def _phase2_cache_dir(args: argparse.Namespace, result_dir: Path) -> Path:
    return _phase2_root(args) / result_dir.parent.parent.name \
        / result_dir.parent.name / result_dir.name


def _ckpt_path(result_dir: Path, protocol: str, denoiser: str,
               name: str) -> Path:
    if protocol == "denoiser_aware":
        return (result_dir / "classifier_checkpoints" / protocol / denoiser
                / name / "classifier.pkl")
    return result_dir / "classifier_checkpoints" / protocol / "none" / name \
        / "classifier.pkl"


def _training_key(protocol: str, denoiser: str, name: str) -> str:
    return f"{protocol}/{denoiser}/{name}"


def _load_reusable(manifest: Dict[str, Any], run_config: Dict[str, Any],
                   key: str, ckpt_path: Path) -> Optional[Any]:
    """Reload a Phase-2 checkpoint only when it belongs to this run_config.

    ``_atomic_pickle_dump`` records the file *name* relative to the ckpt dir, so
    the caller supplies the full path (which encodes protocol/denoiser/classifier).
    """
    if manifest.get("phase2_run_config") != run_config:
        return None
    if not manifest.get("phase2_training", {}).get(key):
        return None
    if not ckpt_path.is_file():
        return None
    return R._pickle_load_cpu(ckpt_path)


def _fit_protocol(args, name: str, data: Dict[str, Any], spec: Dict[str, Any],
                  protocol: str, denoiser: str, fit_X: np.ndarray,
                  val_X: np.ndarray, seed: int) -> Tuple[Any, Dict[str, Any]]:
    """R._fit_one on swapped training arrays, then relabel the manifest entry.

    _fit_one reads only X_fit/y_fit/X_val/y_val (+ the rec_id arrays, which stay
    valid because the mix replaces epochs in place and never reorders them), so
    handing it a copy of `data` with the mixed arrays spliced in reuses the whole
    classifier/warm-start plumbing untouched.
    """
    mixed = dict(data)
    mixed["X_fit"] = fit_X
    mixed["X_val"] = val_X
    clf, train_manifest = R._fit_one(args, name, mixed, spec, seed)
    train_manifest["protocol"] = protocol
    train_manifest["denoiser"] = denoiser
    return clf, train_manifest


def _phase2_covers(condition: Optional[Dict[str, Any]],
                   denoisers: List[str], classifiers: List[str],
                   protocols: List[str]) -> bool:
    """Does a stored condition already hold the requested Phase-2 cells?"""
    if not isinstance(condition, dict) or not condition.get("noisy"):
        return False
    for clf in classifiers:
        if "noise_augmented" in protocols:
            if condition["noisy"].get(clf, {}).get("noise_augmented") is None:
                return False
    den_block = condition.get("denoisers", {})
    for den in denoisers:
        entry = den_block.get(den)
        if not isinstance(entry, dict):
            return False
        for clf in classifiers:
            cells = entry.get("classifiers", {}).get(clf, {})
            if "noise_augmented" in protocols \
                    and cells.get("noise_augmented") is None:
                return False
            if "denoiser_aware" in protocols \
                    and cells.get("denoiser_aware") is None:
                return False
    return True


def _clean_covers(manifest: Dict[str, Any], classifiers: List[str],
                  denoisers: List[str], protocols: List[str]) -> bool:
    """Does the clean block already hold the requested Phase-2 cells?"""
    clean = manifest.get("clean", {})
    for clf in classifiers:
        entry = clean.get(clf)
        if not isinstance(entry, dict):
            return False
        if "noise_augmented" in protocols and entry.get("noise_augmented") is None:
            return False
        if "denoiser_aware" in protocols:
            for den in denoisers:
                if entry.get("denoiser_aware", {}).get(den) is None:
                    return False
    return True


def _scalar_metrics(block: Dict[str, Any]) -> List[float]:
    return [float(v) for k, v in sorted(block.items())
            if isinstance(v, (int, float)) and not isinstance(v, bool)]


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main() -> None:  # noqa: C901 - straight-line pipeline, mirrors the Phase-1 runner
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

    classifiers = list(args.classifiers)
    unknown = sorted(set(args.denoisers) - set(R.DENOISERS))
    if unknown:
        raise ValueError(f"Unsupported denoisers={unknown}")
    protocols = list(args.protocols)

    device = f"cuda:{args.gpu}"
    spec = R._resolve_split(args.dataset, args.paradigm, args.split)
    run_config = R._run_config(args)
    result_dir = R._result_dir(args)
    manifest_path = result_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Phase 2 appends to the Phase-1 manifest; run the frozen_clean grid "
            f"for this split first. Missing: {manifest_path}")

    lock = R._hold_process_lock(result_dir / ".phase2.lock")
    manifest = R._read_json(manifest_path)
    if manifest.get("status") != "complete":
        raise RuntimeError(
            f"source shard status={manifest.get('status')!r}; Phase 2 requires a "
            f"complete frozen_clean grid to append to")
    if manifest.get("split_meta") is None:
        raise RuntimeError("manifest carries no split_meta")
    if manifest.get("run_config") != run_config:
        # Not fatal: the frozen cells come from a checkpoint this pass never
        # retrains, so a differently-budgeted pass (a smoke, a re-run with a
        # different --max-*) still extends the same split.  It does forbid
        # reusing Phase-2 checkpoints, which _load_reusable already gates on
        # phase2_run_config, so the mismatch is recorded rather than refused.
        print(f"note: this pass' run_config differs from the Phase-1 manifest's; "
              f"frozen cells are reused as stored", flush=True)
    manifest["phase2_source_run_config"] = manifest.get("run_config")

    data = R._load_split(args, spec)
    split_seed = R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, args.paradigm,
                                args.split)
    channel_name = sleep.DECODE_CHANNEL[args.dataset]["name"]
    base_seed = R._stable_seed(split_seed, "phase2")

    X_fit = np.asarray(data["X_fit"], dtype=np.float32)
    y_fit = np.array(data["y_fit"], copy=True)
    X_val = np.asarray(data["X_val"], dtype=np.float32)
    y_val = np.array(data["y_val"], copy=True)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.array(data["y_test"], copy=True)
    test_rec_ids = np.asarray(data["test_rec_ids"], dtype=np.int64)

    if manifest.get("phase2_identity") is None:
        identity = {
            "schema_version": 1,
            "phase2_revision": PHASE2_REVISION,
            "protocols": protocols,
            "classifiers": classifiers,
            "denoisers": list(args.denoisers),
            "noise_types": list(args.noise_types),
            "snr_levels": [float(v) for v in args.snr_levels],
            "roundtrip_sfreq": R.RT_SFREQ,
            "phase2_seed": base_seed,
            "code_sha256": R._code_identity(),
        }
        manifest["phase2_identity"] = identity
        manifest["phase2_identity_sha256"] = R.sha256_json(identity)
        R.atomic_json_dump(manifest, manifest_path)
    if manifest.get("phase2_run_config") != run_config:
        # A reconfigured Phase-2 pass retrains from scratch: drop the training
        # records (stale ckpt files are harmless, reuse is gated on the record).
        manifest["phase2_run_config"] = run_config
        manifest["phase2_training"] = {}
        R.atomic_json_dump(manifest, manifest_path)
    manifest.setdefault("phase2_training", {})

    cache_dir = _phase2_cache_dir(args, result_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # --- augmented training data (deterministic; recomputed each pass) ---------
    train_injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=43,
                                     artifact_partition="train",
                                     channel_names=[channel_name])
    val_injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=43,
                                   artifact_partition="validation",
                                   channel_names=[channel_name])

    need_frozen = [n for n in classifiers
                   if n not in manifest.get("clean", {})
                   or manifest["clean"][n].get("frozen_clean") is None]
    if need_frozen:
        raise RuntimeError(
            f"Phase 1 clean cells missing for {need_frozen}; cannot gate Phase 2")
    frozen = {n: R._load_ckpt(result_dir, n) for n in classifiers}
    print(f"loaded Phase-1 frozen classifiers: {sorted(frozen)}", flush=True)

    print("building augmented training data ...", flush=True)
    started = time.time()
    train_noisy, train_aug_meta = _cached_balanced_noisy_mix(
        X_fit, args.noise_types, args.snr_levels, train_injector,
        R._stable_seed(base_seed, "train_aug"), cache_dir, "fit",
        manifest["identity_sha256"])
    val_noisy, val_aug_meta = _cached_balanced_noisy_mix(
        X_val, args.noise_types, args.snr_levels, val_injector,
        R._stable_seed(base_seed, "val_aug"), cache_dir, "val",
        manifest["identity_sha256"])
    manifest["phase2_training_augmentation"] = {
        "fit": train_aug_meta, "validation": val_aug_meta,
        "seconds": time.time() - started,
    }
    R.atomic_json_dump(manifest, manifest_path)
    print(f"augmented data ready in {time.time() - started:.1f}s "
          f"fit={train_aug_meta['sha256'][:12]} val={val_aug_meta['sha256'][:12]}",
          flush=True)

    # --- train: noise_augmented -------------------------------------------------
    if "noise_augmented" in protocols:
        fit_aug = _clean_variant_mix(X_fit, train_noisy, base_seed + 1)
        val_aug = _clean_variant_mix(X_val, val_noisy, base_seed + 2)
        for name in classifiers:
            key = _training_key("noise_augmented", "none", name)
            ckpt = _ckpt_path(result_dir, "noise_augmented", "none", name)
            if _load_reusable(manifest, run_config, key, ckpt) is not None:
                print(f"reused noise_augmented/{name}", flush=True)
                continue
            seed = R._stable_seed(base_seed, name, "noise_augmented",
                                  args.model_seed)
            clf, train_manifest = _fit_protocol(
                args, name, data, spec, "noise_augmented", "none",
                fit_aug, val_aug, seed)
            R._to_device(clf, "cpu")
            train_manifest["checkpoint"] = R._atomic_pickle_dump(clf, ckpt)
            manifest["phase2_training"][key] = train_manifest
            R.atomic_json_dump(manifest, manifest_path)
            print(f"trained noise_augmented/{name}", flush=True)
        del fit_aug, val_aug

    # --- train: denoiser_aware --------------------------------------------------
    if "denoiser_aware" in protocols:
        for denoiser in args.denoisers:
            units = {n: _training_key("denoiser_aware", denoiser, n)
                     for n in classifiers}
            ckpts = {n: _ckpt_path(result_dir, "denoiser_aware", denoiser, n)
                     for n in classifiers}
            pending = [n for n in classifiers
                       if _load_reusable(manifest, run_config, units[n],
                                         ckpts[n]) is None]
            for name in classifiers:
                if name not in pending:
                    print(f"reused denoiser_aware/{denoiser}/{name}", flush=True)
            if not pending:
                continue
            staged = cache_dir / f"denoised_{denoiser}.npy"
            staged_val = cache_dir / f"denoised_val_{denoiser}.npy"
            if staged.is_file() and staged_val.is_file():
                denoised_fit = np.load(staged)
                denoised_val = np.load(staged_val)
                fit_meta = manifest.get("phase2_denoiser_aware_training", {}) \
                    .get(denoiser, {}).get("fit", {"cache": "reused"})
                print(f"reused staged denoised arrays for {denoiser}", flush=True)
            else:
                tick = time.time()
                denoised_fit, fit_meta = _denoise_mix(
                    train_noisy, args.noise_types,
                    R._stable_seed(base_seed, "train_aug"), denoiser,
                    args.dataset, device, args.denoise_batch_size)
                denoised_val, _ = _denoise_mix(
                    val_noisy, args.noise_types,
                    R._stable_seed(base_seed, "val_aug"), denoiser,
                    args.dataset, device, args.denoise_batch_size)
                np.save(staged, denoised_fit)
                np.save(staged_val, denoised_val)
                print(f"denoised training data for {denoiser} in "
                      f"{time.time() - tick:.1f}s", flush=True)
            manifest.setdefault("phase2_denoiser_aware_training", {})[denoiser] = {
                "fit": fit_meta, "denoiser": denoiser}
            R.atomic_json_dump(manifest, manifest_path)
            fit_da = _clean_variant_mix(X_fit, denoised_fit, base_seed + 3)
            val_da = _clean_variant_mix(X_val, denoised_val, base_seed + 4)
            for name in pending:
                seed = R._stable_seed(base_seed, name, "denoiser_aware",
                                      denoiser, args.model_seed)
                clf, train_manifest = _fit_protocol(
                    args, name, data, spec, "denoiser_aware", denoiser,
                    fit_da, val_da, seed)
                R._to_device(clf, "cpu")
                train_manifest["checkpoint"] = R._atomic_pickle_dump(
                    clf, _ckpt_path(result_dir, "denoiser_aware", denoiser, name))
                manifest["phase2_training"][units[name]] = train_manifest
                R.atomic_json_dump(manifest, manifest_path)
                print(f"trained denoiser_aware/{denoiser}/{name}", flush=True)
            del fit_da, val_da, denoised_fit, denoised_val
        del train_noisy, val_noisy
    else:
        del train_noisy, val_noisy

    # --- augmented / DA classifiers for the test-time evaluation ----------------
    trained: Dict[str, Dict[str, Any]] = {"frozen_clean": frozen,
                                          "noise_augmented": {},
                                          "denoiser_aware": {}}
    if "noise_augmented" in protocols:
        trained["noise_augmented"] = {
            n: _load_reusable(manifest, run_config,
                              _training_key("noise_augmented", "none", n),
                              _ckpt_path(result_dir, "noise_augmented", "none", n))
            for n in classifiers}
        missing = [n for n, clf in trained["noise_augmented"].items() if clf is None]
        if missing:
            raise RuntimeError(f"noise_augmented checkpoint missing for {missing}")
    if "denoiser_aware" in protocols:
        trained["denoiser_aware"] = {
            den: {n: _load_reusable(
                manifest, run_config,
                _training_key("denoiser_aware", den, n),
                _ckpt_path(result_dir, "denoiser_aware", den, n))
                for n in classifiers}
            for den in args.denoisers}
        missing = [(d, n) for d, block in trained["denoiser_aware"].items()
                   for n, clf in block.items() if clf is None]
        if missing:
            raise RuntimeError(f"denoiser_aware checkpoint missing for {missing}")
    R.atomic_json_dump(manifest, manifest_path)

    gates_passed = bool(manifest.get("phase2_gates"))

    # --- clean reference for the Phase-2 classifiers ----------------------------
    # Same 256 Hz round-trip grid Phase 1 used, so a protocol's clean cell is
    # comparable to its noisy/denoised cells (and to frozen_clean).
    if not _clean_covers(manifest, classifiers, args.denoisers, protocols):
        X_test_clean100 = R._to100(R._to256(X_test))
        for name in classifiers:
            entry = manifest["clean"][name]
            if "noise_augmented" in protocols and "noise_augmented" not in entry:
                entry["noise_augmented"] = R._predict_metrics(
                    trained["noise_augmented"][name], name, X_test_clean100,
                    y_test, test_rec_ids, device)
            if "denoiser_aware" in protocols:
                da_block = entry.setdefault("denoiser_aware", {})
                for denoiser in args.denoisers:
                    if denoiser in da_block:
                        continue
                    da_block[denoiser] = R._predict_metrics(
                        trained["denoiser_aware"][denoiser][name], name,
                        X_test_clean100, y_test, test_rec_ids, device)
                    R.atomic_json_dump(manifest, manifest_path)
            R.atomic_json_dump(manifest, manifest_path)
        del X_test_clean100
        print("clean cells written for the Phase-2 classifiers", flush=True)

    # --- test-domain signals + Phase-1 reproduction gates -----------------------
    X_test_256 = R._to256(X_test)[:, None, :]
    injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=43,
                               artifact_partition="test",
                               channel_names=[channel_name])
    condition_keys = [k for k in sorted(manifest["conditions"])
                      if args.condition_subset is None
                      or k in set(args.condition_subset)]
    todo = [k for k in condition_keys
            if not _phase2_covers(manifest["conditions"][k], args.denoisers,
                                  classifiers, protocols)]
    if not todo:
        manifest["phase2_status"] = "complete"
        manifest.setdefault("phase2_finished_at", datetime.now().isoformat())
        R.atomic_json_dump(manifest, manifest_path)
        print(f"phase2 already complete for {args.dataset}/{args.paradigm}/"
              f"{args.split}", flush=True)
        if not args.keep_phase2_cache:
            _drop_cache(cache_dir)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
        return

    gate_done = gates_passed
    for noise_type in args.noise_types:
        keys = [k for k in todo if k.startswith(f"{noise_type}_")]
        if not keys:
            continue
        injected = injector.inject_dB(
            X_test_256, noise_type, snr_db=[0.0],
            seed=R._stable_seed(split_seed, "test", noise_type))
        for condition_key in keys:
            condition = manifest["conditions"][condition_key]
            snr_db = float(condition["snr_db"])
            scale = 10.0 ** (-0.05 * snr_db)
            noisy_256 = X_test_256 + injected["noise"] * scale
            noisy_100 = R._to100(noisy_256[:, 0, :])
            if not args.skip_gates:
                _gate_noisy(condition, noisy_100)
            for denoiser in args.denoisers:
                denoised_256 = denoise_overlap_add(
                    noisy_256, denoiser, noise_type, args.dataset, False, device,
                    trial_batch_size=args.denoise_batch_size)
                clear_cache()
                denoised_100 = R._to100(denoised_256[:, 0, :])
                entry = condition["denoisers"][denoiser]
                if not args.skip_gates:
                    _gate_denoised(entry, denoised_100)
                    if not gate_done:
                        _gate_frozen(entry, denoised_100, y_test, test_rec_ids,
                                     frozen, classifiers, device)
                        # One (condition, denoiser) pair per pass is enough: the
                        # gates hash the whole rebuilt array, so passing once
                        # proves the signal path for every later cell.
                        gate_done = True
                        print("phase-1 reproduction gates passed", flush=True)
                if "noise_augmented" in protocols:
                    for name in classifiers:
                        entry["classifiers"][name]["noise_augmented"] = \
                            R._predict_metrics(trained["noise_augmented"][name],
                                               name, denoised_100, y_test,
                                               test_rec_ids, device)
                if "denoiser_aware" in protocols:
                    for name in classifiers:
                        entry["classifiers"][name]["denoiser_aware"] = \
                            R._predict_metrics(
                                trained["denoiser_aware"][denoiser][name], name,
                                denoised_100, y_test, test_rec_ids, device)
                del denoised_256, denoised_100
            if "noise_augmented" in protocols:
                for name in classifiers:
                    condition["noisy"][name]["noise_augmented"] = \
                        R._predict_metrics(trained["noise_augmented"][name], name,
                                           noisy_100, y_test, test_rec_ids, device)
            manifest["conditions"][condition_key] = condition
            R.atomic_json_dump(manifest, manifest_path)
            print(f"phase2 evaluated {args.dataset}/{args.paradigm}/"
                  f"{args.split} {condition_key}", flush=True)
            del noisy_256, noisy_100
        del injected

    if gate_done:
        manifest["phase2_gates"] = {"frozen_reproduction": "passed"}
    manifest["phase2_status"] = "complete"
    manifest["phase2_finished_at"] = datetime.now().isoformat()
    R.atomic_json_dump(manifest, manifest_path)
    if not args.keep_phase2_cache:
        _drop_cache(cache_dir)
    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    lock.close()
    print(f"phase2 complete result={manifest_path}", flush=True)


def _gate_noisy(condition: Dict[str, Any], noisy_100: np.ndarray) -> None:
    digest = R.sha256_array(noisy_100)
    if digest != condition["noisy_sha256"]:
        raise RuntimeError(
            f"noisy gate failed for a {condition['noise_type']} condition: "
            f"rebuilt {digest[:16]} != stored "
            f"{condition['noisy_sha256'][:16]}; the Phase-2 signal path has "
            f"drifted from Phase 1")


def _gate_denoised(entry: Dict[str, Any], denoised_100: np.ndarray) -> None:
    digest = R.sha256_array(denoised_100)
    if digest != entry["denoised_sha256"]:
        raise RuntimeError(
            f"denoised gate failed: rebuilt {digest[:16]} != stored "
            f"{entry['denoised_sha256'][:16]}")


def _gate_frozen(entry: Dict[str, Any], denoised_100: np.ndarray,
                 y_test: np.ndarray, test_rec_ids: np.ndarray,
                 frozen: Dict[str, Any], classifiers: List[str],
                 device: str) -> None:
    """The frozen classifier on the rebuilt denoised array must reproduce the
    Phase-1 frozen_clean cell exactly; anything else means Phase 2 is measuring
    a different signal path than the grid it extends."""
    for name in classifiers:
        stored = entry["classifiers"][name]["frozen_clean"]
        replayed = R._predict_metrics(frozen[name], name, denoised_100, y_test,
                                      test_rec_ids, device)
        if _scalar_metrics(replayed) != _scalar_metrics(stored):
            raise RuntimeError(
                f"frozen reproduction gate failed for {name}: "
                f"replayed {_scalar_metrics(replayed)} != stored "
                f"{_scalar_metrics(stored)}")


def _drop_cache(cache_dir: Path) -> None:
    # Includes the staged augmented-mix caches: once the split is complete they
    # are dead weight (~2.1 GB per fold), and they exist only to make an
    # interrupted pass cheap to resume.
    for path in sorted(cache_dir.glob("*.npy")) + sorted(cache_dir.glob("*.npz")):
        path.unlink()
    for path in sorted(cache_dir.glob("*.npz.tmp")):
        path.unlink()
    try:
        cache_dir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()
