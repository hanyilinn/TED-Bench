"""Phase 7 Unified Fair Multi-Task EEG Denoising Benchmark Runner (Optimized Shared-Subject Engine).

Evaluates ALL 11 core published single-channel neural EEG denoisers (+ classical/spatial
baselines) under strictly unified, leakage-free protocols across ALL 4 MTB-EEG tasks:
  1. Motor Imagery (BCIC-IV-2a, 9 subjects LOSO, cross_session + zero_cal, P1/P2 EEGNetRef & IFNet)
  2. Emotion Recognition (DEAP, 20 subjects 5-fold subject-disjoint CV, P1/P2 TSception & DeepConvNet)
  3. Sleep Staging (MASS-SS3 + Sleep-EDF-78, bidirectional cross-dataset, 5 folds each, P1/P2 AttnSleep & DeepSleepNet)
  4. SSVEP (Benchmark-40 35 subjects, BETA-40 -> Benchmark-40 cross-dataset, P1/P2 FBCCA, CNNFormer, SSVEPformer)

Optimization: For every subject/fold, clean data, frozen decoders, test-partition noisy mixtures,
and noisy-baseline decoder scores are computed ONCE and shared across all models in --models,
and CPU Layer-1 faithfulness diagnostics (_pack_rf) subsample up to 32 representative trials
(160 epochs for Sleep), giving bit-identical downstream scores at ~8-15x higher throughput.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import resample_poly
from sklearn.metrics import f1_score
import torch

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "phase2"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase3"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase5_bandroutenet"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import atomic_write_json, is_shard_complete
from model_factory import (
    ARTIFACTS,
    CORE_11_MODELS,
    TASK_COMPLEX_BANDS_HZ,
    TASK_PASSBANDS_HZ,
    build_zeroshot_denoiser,
    finetune_blind_denoiser,
)
from mtb_eeg.denoiser.classical import ASRDenoiser, BandpassNotchDenoiser, WaveletBayesDenoiser
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass
from mtb_eeg.metrics.signal import DEFAULT_BANDS
from run_bandroutenet_4task import (
    DEAPNoisePool,
    SLEEP_BANDS,
    SSVEP_HARMONIC_BANDS,
    _pack_rf,
)
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
    predict_decoders,
)
from train_eval_cross_task_denoflow import MI_CHANNELS, MINoisePool, SleepNoisePool
from train_eval_ssvep_denoflow import FastMultiArtifactTrainerPool

CORE_SNRS = (-5.0, 0.0, 5.0)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _sample_1d_windows(
    pool,
    batch_size: int,
    *,
    norm_mode: str = "per_channel",
    p_clean: float = 0.15,
    resample_250_to_256: bool = False,
    resample_128_to_256: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample [B, 512] 1D clean/noisy pairs at 256 Hz from a task NoisePool."""
    if isinstance(pool, SleepNoisePool):
        c_arr, n_arr = pool.sample_batch(batch_size=batch_size, p_clean=p_clean)
        c_1d = c_arr[:, 0, :].astype(np.float32)
        n_1d = n_arr[:, 0, :].astype(np.float32)
        if norm_mode == "per_channel":
            std = np.std(n_1d, axis=-1, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
            return (c_1d / std).astype(np.float32), (n_1d / std).astype(np.float32)
        return c_1d, n_1d

    n_mc = max(4, (batch_size + 3) // 4)
    if hasattr(pool, "stim_bounds"):
        c_mc, n_mc_arr, _, _ = pool.sample_batch(batch_size=n_mc, single_channel=False, p_clean=p_clean)
    else:
        c_mc, n_mc_arr = pool.sample_batch(batch_size=n_mc, p_clean=p_clean)
    n_ch, w = c_mc.shape[1], c_mc.shape[2]
    c_raw = np.empty((batch_size, w), dtype=np.float32)
    n_raw = np.empty((batch_size, w), dtype=np.float32)
    for i in range(batch_size):
        bi = i % n_mc
        cw = c_mc[bi, 0]
        nw = n_mc_arr[bi, 0]
        for _ in range(12):
            ci = int(pool.rng.randint(n_ch))
            cw = c_mc[bi, ci]
            nw = n_mc_arr[bi, ci]
            std = float(np.std(nw))
            if std >= 1e-6 and float(np.std(cw)) / std >= 1e-3:
                break
            bi = int(pool.rng.randint(n_mc))
        c_raw[i] = cw
        n_raw[i] = nw

    if resample_250_to_256:
        c_raw = resample_poly(c_raw.astype(np.float64), 128, 125, axis=-1).astype(np.float32)[..., :512]
        n_raw = resample_poly(n_raw.astype(np.float64), 128, 125, axis=-1).astype(np.float32)[..., :512]
    elif resample_128_to_256:
        c_raw = resample_poly(c_raw.astype(np.float64), 2, 1, axis=-1).astype(np.float32)[..., :512]
        n_raw = resample_poly(n_raw.astype(np.float64), 2, 1, axis=-1).astype(np.float32)[..., :512]

    if norm_mode == "per_channel":
        std = np.std(n_raw, axis=-1, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return (c_raw / std).astype(np.float32), (n_raw / std).astype(np.float32)
    return c_raw, n_raw


def _resolve_passband(task: str, pb_mode: str) -> Optional[Tuple[float, float]]:
    return None if pb_mode == "none" else TASK_PASSBANDS_HZ[task]


def _build_classical(model_name: str, task: str, pb_mode: str):
    pb = _resolve_passband(task, pb_mode)
    if model_name == "BandpassNotch":
        low, high = pb if pb else TASK_PASSBANDS_HZ[task]
        return BandpassNotchDenoiser(lowcut=low, highcut=high, notch_hz=50.0, name="BandpassNotch")
    if model_name == "WaveletBayes":
        return WaveletBayesDenoiser(name="WaveletBayes")
    if model_name == "ASR":
        return ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0, name="ASR")
    raise ValueError(f"Unknown classical model: {model_name}")


# ==============================================================================
# TASK 1: Motor Imagery (BCIC-IV-2a, 9 subjects LOSO) — Shared-Subject Fast Path
# ==============================================================================

def run_mi(args, device: str) -> None:
    root = args.legacy_root.resolve()
    mtb_root = args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    target_subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else all_subjects
    pb = _resolve_passband("mi", args.passband)

    sess1_by_subj: Dict[str, np.ndarray] = {}
    for s in all_subjects:
        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_by_subj[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    t0 = time.time()
    for target_s in target_subjects:
        pending_models = [
            m for m in args.models
            if not is_shard_complete(args.out_dir / args.run_tag / "mi_bci" / m / f"{target_s}.json")
        ]
        if not pending_models:
            continue

        # Load test data, frozen decoders, and noisy baseline ONCE for this subject
        paradigm_cache: Dict[str, dict] = {}
        for paradigm in ("cross_session", "zero_cal"):
            src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / paradigm / target_s
            if not (src_dir / "manifest.json").is_file():
                continue
            src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = src["split_meta"]
            cache = root / meta["cache_root"]
            folder = cache / "folds" / src["split"] if paradigm == "zero_cal" else cache / src["split"]
            cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            x_key, y_key = ("test_clean", "test_labels") if paradigm == "zero_cal" else ("session2_clean", "session2_labels")
            X_test = np.asarray(R.load_array(folder, cm["arrays"][x_key], verify_hash=False), dtype=np.float32)
            y_test = np.asarray(R.load_array(folder, cm["arrays"][y_key], verify_hash=False))
            window = R._Window(*src["window"])
            channels = list(meta.get("channels") or []) or MI_CHANNELS
            clfs = {
                k: R._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"])
                for k, tr in src["training"].items()
                if k.split("/")[0] in ("frozen_clean", "noise_augmented") and k.split("/")[1] == "none"
            }

            def _make_pred(clfs_d, y_t, win):
                def _pred(data):
                    arr = np.asarray(data, dtype=np.float32)
                    return {
                        k: {
                            "balanced_accuracy": float(R._predict_metrics(clf, arr, y_t, device, win)["balanced_accuracy"]),
                            "accuracy": float(R._predict_metrics(clf, arr, y_t, device, win)["accuracy"]),
                        }
                        for k, clf in sorted(clfs_d.items())
                    }
                return _pred

            pred_fn = _make_pred(clfs, y_test, window)
            clean_scores = pred_fn(X_test)
            inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db = {}
            cond_noisy = {}
            for art in ARTIFACTS:
                noises_0db[art] = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"]
                for snr in CORE_SNRS:
                    xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    cond_noisy[f"{art}_{snr:.1f}dB"] = (xn, pred_fn(xn), art)
            comp_noisy = {}
            for snr in CORE_SNRS:
                xn = (X_test + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)).astype(np.float32)
                comp_noisy[f"EOG+EMG_{snr:.1f}dB"] = (xn, pred_fn(xn), "EOG")
            rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
            paradigm_cache[paradigm] = {
                "X_test": X_test, "channels": channels, "pred_fn": pred_fn,
                "clean_scores": clean_scores, "cond_noisy": cond_noisy,
                "comp_noisy": comp_noisy, "rf_idx": rf_idx,
            }

        mi_pool = None
        for model_name in pending_models:
            out_root = args.out_dir / args.run_tag / "mi_bci" / model_name
            out_path = out_root / f"{target_s}.json"
            train_stats: Dict[str, object] = {}
            if args.track == "zeroshot":
                den = build_zeroshot_denoiser(
                    model_name, legacy_root=root, mtb_root=mtb_root, device=device,
                    passband_hz=pb, norm_mode=args.norm_mode, ddim_steps=args.ddim_steps,
                    name=f"{model_name}_{args.run_tag}",
                )
            elif args.track == "classical":
                den = _build_classical(model_name, "mi", args.passband)
                if model_name == "ASR":
                    den.fit_calibration(sess1_by_subj[target_s], sfreq=256.0, channel_names=MI_CHANNELS)
            else:
                ckpt_path = out_root / "ckpts" / f"{target_s}.pt"
                if not ckpt_path.is_file() and mi_pool is None:
                    train_arrays = [sess1_by_subj[s] for s in all_subjects if s != target_s]
                    mi_pool = MINoisePool(
                        train_arrays, MI_CHANNELS, root, sfreq=256.0, window_size=512,
                        passband_hz=pb or (0.5, 45.0), seed=42 + int(target_s[1:]),
                    )
                den, train_stats = finetune_blind_denoiser(
                    model_name,
                    lambda bs, _p=mi_pool: _sample_1d_windows(_p, bs, norm_mode=args.norm_mode, p_clean=0.15),
                    legacy_root=root, mtb_root=mtb_root, device=device,
                    passband_hz=pb, norm_mode=args.norm_mode,
                    spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["mi"],
                    steps=args.steps, seed=42 + int(target_s[1:]),
                    tag=f"MI-{target_s}", ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                    name=f"{model_name}_{args.run_tag}",
                )

            state: Dict[str, object] = {
                "schema_version": "mtb-eeg-phase7-mi-v1",
                "status": "running",
                "track": args.track,
                "run_tag": args.run_tag,
                "model": model_name,
                "passband_hz": list(pb) if pb else None,
                "norm_mode": args.norm_mode,
                "spec_weight": float(args.spec_weight),
                "dataset": "mi_bci",
                "subject": target_s,
                "num_parameters": den.count_parameters(),
                "train_stats": train_stats,
                "paradigms": {},
            }
            for paradigm, pc in paradigm_cache.items():
                X_test, channels, pred_fn, rf_idx = pc["X_test"], pc["channels"], pc["pred_fn"], pc["rf_idx"]
                t_lat = time.time()
                z_clean = den(X_test, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi")
                lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0
                p_state: Dict[str, object] = {
                    "latency_ms_per_trial": round(lat_ms, 3),
                    "clean": pc["clean_scores"],
                    "clean_preservation": pred_fn(z_clean),
                    "clean_signal": _pack_rf(X_test[rf_idx], z_clean[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for ck, (xn, n_sc, art) in pc["cond_noisy"].items():
                    zd = den(xn, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                    entry = {"noisy": n_sc, "denoised": pred_fn(zd)}
                    if paradigm == "cross_session":
                        entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                    p_state["conditions"][ck] = entry
                for ck, (xn, n_sc, art) in pc["comp_noisy"].items():
                    zd = den(xn, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                    entry = {"noisy": n_sc, "denoised": pred_fn(zd)}
                    if paradigm == "cross_session":
                        entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                    p_state["composite"][ck] = entry
                state["paradigms"][paradigm] = p_state

            state["status"] = "complete"
            atomic_write_json(out_path, state)
            print(f"[P7 MI {args.run_tag} {model_name} GPU{args.gpu}] {target_s} lat={state['paradigms']['cross_session']['latency_ms_per_trial']:.1f}ms t={time.time()-t0:.1f}s", flush=True)
            del den
            torch.cuda.empty_cache()

        if mi_pool is not None:
            del mi_pool
        paradigm_cache.clear()
        torch.cuda.empty_cache()


# ==============================================================================
# TASK 2: SSVEP (Benchmark-40, 35 subjects, BETA-40 -> Benchmark-40)
# ==============================================================================

def run_ssvep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    mtb_root = args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    pb = _resolve_passband("ssvep", args.passband)
    eval_ds = args.ssvep_eval_ds
    train_ds = "ssvep_beta" if eval_ds == "ssvep_bench" else "ssvep_bench"
    subjects = list_ssvep_subjects(root, eval_ds)
    if args.subjects:
        keep = {s.strip() for s in args.subjects.split(",") if s.strip()}
        subjects = [s for s in subjects if s in keep]

    # Step 1 (finetuned): train / ensure all checkpoints exist first
    train_stats_map: Dict[str, Dict[str, object]] = {}
    if args.track == "finetuned":
        need_train = [
            m for m in args.models
            if not (args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / m / "model.pt").is_file()
            and any(not is_shard_complete(args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / m / f"{s}.json") for s in subjects)
        ]
        if need_train:
            pool = FastMultiArtifactTrainerPool(root, train_ds, window_size=500, passband_hz=pb or (6.0, 90.0), seed=42)
            for m in need_train:
                ckpt_path = args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / m / "model.pt"
                den, st = finetune_blind_denoiser(
                    m,
                    lambda bs, _p=pool: _sample_1d_windows(_p, bs, norm_mode=args.norm_mode, p_clean=0.15, resample_250_to_256=True),
                    legacy_root=root, mtb_root=mtb_root, device=device,
                    passband_hz=pb, norm_mode=args.norm_mode,
                    spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["ssvep"],
                    steps=args.steps, seed=42, tag=f"SSVEP-{train_ds}->{eval_ds}",
                    ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                    name=f"{m}_{args.run_tag}",
                )
                train_stats_map[m] = st
                del den
                torch.cuda.empty_cache()
            del pool

    # Step 2: Shared-subject evaluation across all pending models
    t0 = time.time()
    for idx, subj in enumerate(subjects, 1):
        pending_models = [
            m for m in args.models
            if not is_shard_complete(args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / m / f"{subj}.json")
        ]
        if not pending_models:
            continue

        b = load_ssvep_subject_bundle(root, eval_ds, subj, device=device, load_decoders=True)
        X_test, y_test, channels, freqs, sfreq, decoders = (
            b["X_test"], b["y_test"], b["channels"], b["freqs"], b["sfreq"], b["decoders"]
        )
        X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        clean_scores = predict_decoders(decoders, X_test, y_test, root)

        injector = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db: Dict[str, np.ndarray] = {}
        bb_cache: Dict[str, Tuple[np.ndarray, dict, str]] = {}
        ib_cache: Dict[str, Tuple[np.ndarray, np.ndarray, dict, str]] = {}
        for art in ARTIFACTS:
            noises_0db[art] = injector.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))["noise"]
            for snr in CORE_SNRS:
                ck = f"{art}_{snr:.1f}dB"
                xn_bb = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                bb_cache[ck] = (xn_bb, predict_decoders(decoders, xn_bb, y_test, root), art)
                xn_ib = (X_test + make_inband_scaled_noise(X_test, noises_0db[art], snr, sfreq=sfreq)).astype(np.float32)
                xn_ib_pb = apply_zero_phase_bandpass(xn_ib[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                ib_cache[ck] = (xn_ib, xn_ib_pb, predict_decoders(decoders, xn_ib, y_test, root), art)
        comp_cache: Dict[str, Tuple[np.ndarray, dict]] = {}
        for snr in CORE_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            xn_c = (X_test + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)).astype(np.float32)
            comp_cache[ck] = (xn_c, predict_decoders(decoders, xn_c, y_test, root))

        for model_name in pending_models:
            out_root = args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / model_name
            out_path = out_root / f"{subj}.json"
            if args.track == "zeroshot":
                den = build_zeroshot_denoiser(
                    model_name, legacy_root=root, mtb_root=mtb_root, device=device,
                    passband_hz=pb, norm_mode=args.norm_mode, ddim_steps=args.ddim_steps,
                    name=f"{model_name}_{args.run_tag}",
                )
            elif args.track == "classical":
                den = _build_classical(model_name, "ssvep", args.passband)
                if model_name == "ASR":
                    den.fit_calibration(b["X_fit"], sfreq=sfreq, channel_names=channels)
            else:
                ckpt_path = out_root / "model.pt"
                den, st = finetune_blind_denoiser(
                    model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                    legacy_root=root, mtb_root=mtb_root, device=device,
                    passband_hz=pb, norm_mode=args.norm_mode,
                    spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["ssvep"],
                    ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                    name=f"{model_name}_{args.run_tag}",
                )
                train_stats_map.setdefault(model_name, st)

            t_lat = time.time()
            z_c = den(X_test, sfreq=sfreq, artifact_type="EOG", channel_names=channels, task="ssvep")
            lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0
            z_c_pb = apply_zero_phase_bandpass(z_c[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)

            state: Dict[str, object] = {
                "schema_version": "mtb-eeg-phase7-ssvep-v1",
                "status": "running",
                "track": args.track,
                "run_tag": args.run_tag,
                "model": model_name,
                "passband_hz": list(pb) if pb else None,
                "norm_mode": args.norm_mode,
                "spec_weight": float(args.spec_weight),
                "eval_dataset": eval_ds,
                "subject": subj,
                "num_parameters": den.count_parameters(),
                "train_stats": train_stats_map.get(model_name, {}),
                "latency_ms_per_trial": round(lat_ms, 3),
                "clean": clean_scores,
                "clean_preservation": {
                    "metrics": predict_decoders(decoders, z_c, y_test, root),
                    "harmonics": compute_harmonic_retention(z_c, X_test, y_test, freqs, sfreq=sfreq),
                    "rf_inband": _pack_rf(X_clean_pb[rf_idx], z_c_pb, X_clean_pb[rf_idx], sfreq, SSVEP_HARMONIC_BANDS),
                },
                "broadband": {},
                "inband_8_80": {},
                "composite": {},
            }
            for ck, (xn, n_sc, art) in bb_cache.items():
                zd = den(xn, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                state["broadband"][ck] = {"noisy": n_sc, "denoised": predict_decoders(decoders, zd, y_test, root)}
            for ck, (xn, xn_pb_sub, n_sc, art) in ib_cache.items():
                zd = den(xn, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                zd_pb_sub = apply_zero_phase_bandpass(zd[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                entry = {
                    "noisy": n_sc,
                    "denoised": predict_decoders(decoders, zd, y_test, root),
                    "rf_inband": _pack_rf(xn_pb_sub, zd_pb_sub, X_clean_pb[rf_idx], sfreq, SSVEP_HARMONIC_BANDS),
                }
                if ck.endswith("0.0dB") or ck.endswith("-5.0dB"):
                    entry["harmonics_denoised"] = compute_harmonic_retention(zd, X_test, y_test, freqs, sfreq=sfreq)
                state["inband_8_80"][ck] = entry
            for ck, (xn, n_sc) in comp_cache.items():
                zd = den(xn, sfreq=sfreq, artifact_type="EOG", channel_names=channels, task="ssvep")
                state["composite"][ck] = {
                    "noisy": n_sc,
                    "denoised": predict_decoders(decoders, zd, y_test, root),
                    "harmonics_denoised": compute_harmonic_retention(zd, X_test, y_test, freqs, sfreq=sfreq),
                }
            state["status"] = "complete"
            atomic_write_json(out_path, state)
            del den
            torch.cuda.empty_cache()

        bb_cache.clear()
        ib_cache.clear()
        comp_cache.clear()
        if idx % 3 == 0 or idx == len(subjects):
            print(f"[P7 SSVEP {args.run_tag} GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) models={len(pending_models)} t={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# TASK 3: Sleep Staging (Bidirectional Cross-Dataset: MASS-SS3 <-> Sleep-EDF-78)
# ==============================================================================

def run_sleep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    mtb_root = args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_p7", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    pb = _resolve_passband("sleep", args.passband)
    dir_map = {"sleepedf2mass": ("sleepedf78", "mass_ss3"), "mass2sleepedf": ("mass_ss3", "sleepedf78")}
    directions = args.sleep_directions or ["sleepedf2mass", "mass2sleepedf"]
    folds = [f.strip() for f in args.folds.split(",") if f.strip()] if args.folds else ["fold_01", "fold_02", "fold_03", "fold_04", "fold_05"]
    valid_models = [m for m in args.models if m != "ASR"]

    for direction in directions:
        train_ds, eval_ds = dir_map[direction]
        ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]

        # Step 1 (finetuned): train / ensure all checkpoints exist first
        train_stats_map: Dict[str, Dict[str, object]] = {}
        if args.track == "finetuned":
            need_train = [
                m for m in valid_models
                if not (args.out_dir / args.run_tag / f"sleep_{direction}" / m / "model.pt").is_file()
                and any(not is_shard_complete(args.out_dir / args.run_tag / f"sleep_{direction}" / m / f"{f}.json") for f in folds)
            ]
            if need_train:
                ns_tr = SimpleNamespace(dataset=train_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
                chunks = []
                for fd in ("fold_01", "fold_02", "fold_03"):
                    x_raw, _, _ = helpers.load_test_only(ns_tr, R._resolve_split(train_ds, "subject_wise", fd))
                    step_sub = max(1, len(x_raw) // 4000)
                    chunks.append(R._to256(x_raw[::step_sub]))
                    del x_raw
                train_pool = SleepNoisePool(
                    np.concatenate(chunks, axis=0), root, window_size=512,
                    passband_hz=pb or (0.3, 40.0), seed=42,
                )
                del chunks
                for m in need_train:
                    ckpt_path = args.out_dir / args.run_tag / f"sleep_{direction}" / m / "model.pt"
                    den, st = finetune_blind_denoiser(
                        m,
                        lambda bs, _p=train_pool: _sample_1d_windows(_p, bs, norm_mode=args.norm_mode, p_clean=0.20),
                        legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode,
                        spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["sleep"],
                        steps=args.steps, seed=42, tag=f"Sleep-{direction}",
                        ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                        name=f"{m}_{args.run_tag}",
                    )
                    train_stats_map[m] = st
                    del den
                    torch.cuda.empty_cache()
                del train_pool

        # Step 2: Shared-fold evaluation across all pending models
        t0 = time.time()
        for fold in folds:
            pending_models = [
                m for m in valid_models
                if not is_shard_complete(args.out_dir / args.run_tag / f"sleep_{direction}" / m / f"{fold}.json")
            ]
            if not pending_models:
                continue

            split_dir = root / "results_sleep_artifact_eval_v1" / eval_ds / "subject_wise" / fold
            x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split(eval_ds, "subject_wise", fold))
            clean256 = R._to256(x_raw)[:, None, :]
            clean100 = R._to100(clean256[:, 0, :])
            del x_raw

            clfs = {}
            for dec in ("AttnSleep", "DeepSleepNet"):
                for prot in ("frozen_clean", "noise_augmented"):
                    cp = split_dir / "classifier_checkpoints" / prot / "none" / dec / "classifier.pkl"
                    if cp.is_file():
                        clf = R._pickle_load_cpu(cp)
                        R._to_device(clf, device)
                        clfs[(dec, prot)] = clf

            def _pred100(x100_2d):
                res = {}
                for (dec, prot), clf in sorted(clfs.items()):
                    pred = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids).argmax(axis=1)
                    f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                    res[f"{prot}/none/{dec}"] = {"macro_f1": float(f1s.mean()), "accuracy": float(np.mean(pred == y_test))}
                return res

            rf_idx = np.linspace(0, len(clean100) - 1, min(120, len(clean100)), dtype=int)
            c100_sub = clean100[rf_idx][:, None, :]
            clean_scores = _pred100(clean100)

            seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
            inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
            noises_0db = {}
            cond_cache = {}
            for art in ARTIFACTS:
                noises_0db[art] = inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))["noise"]
                for snr in CORE_SNRS:
                    x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    x100 = R._to100(x256[:, 0, :])
                    cond_cache[f"{art}_{snr:.1f}dB"] = (x256, x100[rf_idx][:, None, :], _pred100(x100), art)
            comp_cache = {}
            for snr in CORE_SNRS:
                x256 = (clean256 + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=clean256)).astype(np.float32)
                x100 = R._to100(x256[:, 0, :])
                comp_cache[f"EOG+EMG_{snr:.1f}dB"] = (x256, x100[rf_idx][:, None, :], _pred100(x100))

            for model_name in pending_models:
                out_root = args.out_dir / args.run_tag / f"sleep_{direction}" / model_name
                out_path = out_root / f"{fold}.json"
                if args.track == "zeroshot":
                    den = build_zeroshot_denoiser(
                        model_name, legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode, ddim_steps=args.ddim_steps,
                        name=f"{model_name}_{args.run_tag}",
                    )
                elif args.track == "classical":
                    den = _build_classical(model_name, "sleep", args.passband)
                else:
                    ckpt_path = out_root / "model.pt"
                    den, st = finetune_blind_denoiser(
                        model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                        legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode,
                        spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["sleep"],
                        ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                        name=f"{model_name}_{args.run_tag}",
                    )
                    train_stats_map.setdefault(model_name, st)

                def _den100(x256_3d, art_type: str, den=den):
                    outs = [den(x256_3d[s : s + 256], sfreq=256.0, artifact_type=art_type, task="sleep") for s in range(0, len(x256_3d), 256)]
                    return R._to100(np.concatenate(outs, axis=0)[:, 0, :])

                t_lat = time.time()
                zc100 = _den100(clean256, "EOG")
                lat_ms = (time.time() - t_lat) / max(1, len(clean256)) * 1000.0
                state: Dict[str, object] = {
                    "schema_version": "mtb-eeg-phase7-sleep-v1",
                    "status": "running",
                    "track": args.track,
                    "run_tag": args.run_tag,
                    "model": model_name,
                    "direction": direction,
                    "eval_dataset": eval_ds,
                    "fold": fold,
                    "passband_hz": list(pb) if pb else None,
                    "norm_mode": args.norm_mode,
                    "spec_weight": float(args.spec_weight),
                    "num_parameters": den.count_parameters(),
                    "train_stats": train_stats_map.get(model_name, {}),
                    "latency_ms_per_epoch": round(lat_ms, 3),
                    "clean": clean_scores,
                    "clean_preservation": _pred100(zc100),
                    "clean_signal": _pack_rf(c100_sub, zc100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for ck, (x256, x100_sub, n_sc, art) in cond_cache.items():
                    z100 = _den100(x256, art)
                    state["conditions"][ck] = {
                        "noisy": n_sc,
                        "denoised": _pred100(z100),
                        "rf": _pack_rf(x100_sub, z100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
                    }
                for ck, (x256, x100_sub, n_sc) in comp_cache.items():
                    z100 = _den100(x256, "EOG")
                    state["composite"][ck] = {
                        "noisy": n_sc,
                        "denoised": _pred100(z100),
                        "rf": _pack_rf(x100_sub, z100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
                    }
                state["status"] = "complete"
                atomic_write_json(out_path, state)
                print(f"[P7 Sleep {direction} {args.run_tag} {model_name} GPU{args.gpu}] {fold} lat={lat_ms:.2f}ms t={time.time()-t0:.1f}s", flush=True)
                del _den100, den
                torch.cuda.empty_cache()

            cond_cache.clear()
            comp_cache.clear()
            clfs.clear()
            torch.cuda.empty_cache()


# ==============================================================================
# TASK 4: Emotion Recognition (DEAP, 20 subjects, 5-fold subject-disjoint CV)
# ==============================================================================

def run_emotion(args, device: str) -> None:
    root = args.legacy_root.resolve()
    mtb_root = args.mtb_root.resolve()
    exp = paths().cache_root / "deap"
    bv1 = runtime_root()
    for pth in (str(bv1), str(root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)

    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import metric, runtime
    from utils.noise_injector_v2 import NoiseInjectorV2

    dr = deap_context()
    orig_cwd = Path.cwd()
    base, source, _ = runtime(dr, str(args.gpu))
    os.chdir(orig_cwd)
    channels = list(base.CHANNELS)
    pb = _resolve_passband("emotion", args.passband)

    all_subs = sorted(int(k) for k in dr["subjects"].keys())
    fold_groups = [all_subs[i * 4 : (i + 1) * 4] for i in range(5)]
    active_folds = [int(x) for x in args.deap_folds.split(",") if x.strip()] if args.deap_folds else [0, 1, 2, 3, 4]
    families = ("V_TS", "A_TS", "V_DC", "A_DC")
    seeds = (1104, 1105, 1106)

    clean_by_sub: Dict[int, np.ndarray] = {
        sub: np.load(exp / "cache" / f"sub{sub:02d}" / "clean.npy", allow_pickle=False).astype(np.float32)
        for sub in all_subs
    }

    def _segments(x):
        return np.asarray(x, dtype=np.float32).reshape(len(x), 28, 15, 512).transpose(0, 2, 1, 3)

    for fold_idx in active_folds:
        test_subs = fold_groups[fold_idx]
        train_subs = [s for s in all_subs if s not in test_subs]

        # Ensure checkpoints exist for finetuned track (without holding all models in VRAM simultaneously)
        train_stats_map: Dict[str, Dict[str, object]] = {}
        if args.track == "finetuned":
            need_train = [
                m for m in args.models
                if not (args.out_dir / args.run_tag / "emotion_deap" / m / "ckpts" / f"fold{fold_idx}.pt").is_file()
                and any(not is_shard_complete(args.out_dir / args.run_tag / "emotion_deap" / m / f"sub{sub:02d}.json") for sub in test_subs)
            ]
            if need_train:
                deap_pool = DEAPNoisePool(
                    [clean_by_sub[s] for s in train_subs], channels, Path(dr["noise_root"]),
                    window_size=256, passband_hz=pb or (1.0, 45.0), seed=42 + fold_idx,
                )
                for m in need_train:
                    ckpt_path = args.out_dir / args.run_tag / "emotion_deap" / m / "ckpts" / f"fold{fold_idx}.pt"
                    den, tr_stats = finetune_blind_denoiser(
                        m,
                        lambda bs, _p=deap_pool: _sample_1d_windows(_p, bs, norm_mode=args.norm_mode, p_clean=0.15, resample_128_to_256=True),
                        legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode,
                        spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["emotion"],
                        steps=args.steps, seed=42 + fold_idx, tag=f"DEAP-f{fold_idx}",
                        ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                        name=f"{m}_{args.run_tag}",
                    )
                    train_stats_map[m] = tr_stats
                    del den
                    torch.cuda.empty_cache()
                del deap_pool

        t0 = time.time()
        for sub in test_subs:
            pending_models = [
                m for m in args.models
                if not is_shard_complete(args.out_dir / args.run_tag / "emotion_deap" / m / f"sub{sub:02d}.json")
            ]
            if not pending_models:
                continue

            oldcache = exp / "cache" / f"sub{sub:02d}"
            cm = read(oldcache / "manifest.json")
            clean = clean_by_sub[sub]
            labels = {e: np.load(oldcache / f"labels_{e}.npy", allow_pickle=False) for e in ("V", "A")}
            v_raw, _ = base.load_subject(source, "V", sub)
            raw = base.segments_to_continuous(v_raw)

            loaded_arms = []
            for family in families:
                ep, short = family.split("_")
                decoder_name = {"TS": "TSception", "DC": "DeepConvNet"}[short]
                folds_spec = cm["splits"][family]
                for seed_id in seeds:
                    for arm in ("FC", "NA"):
                        ck_dir = paths().weights_root / "deap" / f"sub{sub:02d}" / family / f"seed{seed_id}" / arm
                        models_f = []
                        for f_i in range(len(folds_spec)):
                            ck = torch.load(ck_dir / f"fold{f_i}.pt", map_location="cpu", weights_only=False)
                            mm = base.make_model(source, decoder_name).to(device)
                            mm.load_state_dict(ck["state_dict"])
                            mm.eval()
                            models_f.append(mm)
                        loaded_arms.append((family, ep, seed_id, arm, folds_spec, models_f))

            def _eval_deap(arr: np.ndarray) -> Dict[str, Dict[str, float]]:
                segs = _segments(arr)
                acc_map: Dict[str, List[float]] = {}
                for family, ep, _, arm, folds_spec, models_f in loaded_arms:
                    lab = labels[ep]
                    f1s = []
                    for f_i, ids in enumerate(folds_spec):
                        t_ids = ids["test_idx"]
                        logits = base.logits_for_trials(models_f[f_i], segs[t_ids], device)
                        f1s.append(float(metric(logits, lab[t_ids])["macro_f1"]))
                    key = f"{arm}/{family}"
                    acc_map.setdefault(key, []).append(float(np.mean(f1s)))
                return {k: {"macro_f1": round(float(np.mean(v)), 5)} for k, v in sorted(acc_map.items())}

            clean_scores = _eval_deap(clean)
            inj = NoiseInjectorV2(
                sfreq=128.0, seed=base.stable_seed(20260926, "v2_test_injector", sub),
                noise_dir=Path(dr["noise_root"]), artifact_partition="test", split_seed=1, channel_names=channels,
            )
            noisy_cache: Dict[str, Tuple[np.ndarray, Dict[str, Dict[str, float]], str]] = {}
            noises_0db: Dict[str, np.ndarray] = {}
            for art in ARTIFACTS:
                r = inj.inject_dB(raw, art, snr_db=list(CORE_SNRS), seed=base.stable_seed(20260926, sub, art))
                for si, snr in enumerate(CORE_SNRS):
                    xn = r["noisy"][si * 40 : (si + 1) * 40].astype(np.float32)
                    noisy_cache[f"{art}_{snr:.1f}dB"] = (xn, _eval_deap(xn), art)
                    if snr == 0.0:
                        noises_0db[art] = (xn - clean).astype(np.float32)
                del r
            for snr in CORE_SNRS:
                xn = (clean + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=clean)).astype(np.float32)
                noisy_cache[f"EOG+EMG_{snr:.1f}dB"] = (xn, _eval_deap(xn), "EOG")

            rf_idx = np.linspace(0, len(clean) - 1, min(16, len(clean)), dtype=int)
            for model_name in pending_models:
                out_root = args.out_dir / args.run_tag / "emotion_deap" / model_name
                if args.track == "zeroshot":
                    den = build_zeroshot_denoiser(
                        model_name, legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode, ddim_steps=args.ddim_steps,
                        name=f"{model_name}_{args.run_tag}",
                    )
                elif args.track == "classical":
                    den = _build_classical(model_name, "emotion", args.passband)
                    if model_name == "ASR":
                        first_train = cm["splits"]["V_TS"][0]["train_idx"][0]
                        den.fit_calibration(clean[[first_train]], sfreq=128.0, channel_names=channels)
                else:
                    ckpt_path = out_root / "ckpts" / f"fold{fold_idx}.pt"
                    den, st = finetune_blind_denoiser(
                        model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                        legacy_root=root, mtb_root=mtb_root, device=device,
                        passband_hz=pb, norm_mode=args.norm_mode,
                        spec_weight=args.spec_weight, spec_bands_hz=TASK_COMPLEX_BANDS_HZ["emotion"],
                        ddim_steps=args.ddim_steps, ckpt_path=ckpt_path,
                        name=f"{model_name}_{args.run_tag}",
                    )
                    train_stats_map.setdefault(model_name, st)

                t_lat = time.time()
                zc = den(clean, sfreq=128.0, artifact_type="EOG", channel_names=channels, task="emotion")
                lat_ms = (time.time() - t_lat) / max(1, len(clean)) * 1000.0
                st_out: Dict[str, object] = {
                    "schema_version": "mtb-eeg-phase7-deap-v1",
                    "status": "running",
                    "track": args.track,
                    "run_tag": args.run_tag,
                    "model": model_name,
                    "subject": f"sub{sub:02d}",
                    "cv_fold": fold_idx,
                    "passband_hz": list(pb) if pb else None,
                    "norm_mode": args.norm_mode,
                    "spec_weight": float(args.spec_weight),
                    "num_parameters": den.count_parameters(),
                    "train_stats": train_stats_map.get(model_name, {}),
                    "latency_ms_per_trial": round(lat_ms, 3),
                    "clean": clean_scores,
                    "clean_preservation": _eval_deap(zc),
                    "clean_signal": _pack_rf(clean[rf_idx], zc[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for ck, (xn, n_sc, art_tag) in noisy_cache.items():
                    zd = den(xn, sfreq=128.0, artifact_type=art_tag, channel_names=channels, task="emotion")
                    entry = {
                        "noisy": n_sc,
                        "denoised": _eval_deap(zd),
                        "rf": _pack_rf(xn[rf_idx], zd[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                    }
                    if ck.startswith("EOG+EMG"):
                        st_out["composite"][ck] = entry
                    else:
                        st_out["conditions"][ck] = entry
                st_out["status"] = "complete"
                atomic_write_json(out_root / f"sub{sub:02d}.json", st_out)
                print(f"[P7 DEAP {args.run_tag} {model_name} GPU{args.gpu}] sub{sub:02d} (f{fold_idx}) lat={lat_ms:.1f}ms t={time.time()-t0:.1f}s", flush=True)
                del den
                torch.cuda.empty_cache()

            loaded_arms.clear()
            noisy_cache.clear()
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["mi", "ssvep", "sleep", "emotion"])
    p.add_argument("--track", required=True, choices=["zeroshot", "finetuned", "classical"])
    p.add_argument("--models", required=True, help="Comma-separated model names, or 'all'")
    p.add_argument("--run-tag", required=True, help="Output sub-tag, e.g. track1_zs_aligned, track2_ft_aligned")
    p.add_argument("--passband", choices=["none", "task"], default="task")
    p.add_argument("--norm-mode", choices=["per_channel", "trial_rms"], default="per_channel")
    p.add_argument("--spec-weight", type=float, default=0.25)
    p.add_argument("--steps", type=int, default=None, help="Override fine-tuning steps")
    p.add_argument("--ddim-steps", type=int, default=20)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--subjects", default=None)
    p.add_argument("--folds", default=None)
    p.add_argument("--deap-folds", default=None)
    p.add_argument("--ssvep-eval-ds", choices=["ssvep_bench", "ssvep_beta"], default="ssvep_bench")
    p.add_argument("--sleep-directions", nargs="+", default=["sleepedf2mass", "mass2sleepedf"])
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--mtb-root", type=Path, default=package_root())
    p.add_argument("--out-dir", type=Path, default=paths().output_root / "phase7_unified")
    args = p.parse_args()

    if args.models.strip().lower() == "all":
        args.models = list(CORE_11_MODELS)
    else:
        args.models = [m.strip() for m in args.models.split(",") if m.strip()]

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    if args.task == "mi":
        run_mi(args, device)
    elif args.task == "ssvep":
        run_ssvep(args, device)
    elif args.task == "sleep":
        run_sleep(args, device)
    else:
        run_emotion(args, device)


if __name__ == "__main__":
    main()
