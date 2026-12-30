"""Phase 9 (MTB-EEG v2.1) Unified 10-Point SNR [-7, +2] dB Four-Task Benchmark Runner.

Upgrades MTB-EEG evaluation to the EEGdenoiseNet field-standard 10-level contamination grid:
  SNR_10 = (-7, -6, -5, -4, -3, -2, -1, 0, +1, +2) dB (mean -2.5 dB)
across all 4 held-out physiological artifacts (EOG, EMG, ECG, motion) + clean preservation
control + blind composite EOG+EMG across all 10 SNRs.

Key v2.1 scientific alignment (Option 2 + SSVEP In-Band Only):
  - Strictly isolated output root: `runs/phase9_snr10_v21/`
    (NEVER mutates v2.0 `runs/phase7_unified/`).
  - Track 1 (`track1_zs_snr10`): Official EEGdenoiseNet 4-artifact pretrained checkpoints
    evaluated across all 10 SNRs (-7..+2 dB) with task-aligned passband & per-channel std.
  - Track 2 (`track2_ft_snr10_cleanreg`): Cross-subject blind fine-tuning strictly aligned
    to [-7, +2] dB + 30% clean samples + explicit clean-identity regularization
    (`clean_reg=1.0` on SSVEP, `0.5` on MI/Sleep/Emotion; memory-disjoint backward;
    BatchNorm-safe EMA for EEGDfus only; MTGNet dropout=0.1).
  - SSVEP: Evaluated strictly on true in-band [8-80 Hz] calibrated SNR (both single
    artifacts and composite EOG+EMG), eliminating broadband EOG dilution and doubling speed.
  - Supports the original all14 selection, published reproductions, DenoFlow_MC and classical methods.
"""
from __future__ import annotations

from mtb_eeg.config import decoder_root, mi_cache, paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
sys.path.insert(0, str(_SCRIPTS_DIR.parent / "src"))
for _sub in ("phase2", "phase3", "phase5_bandroutenet", "phase7_unified_benchmark"):
    _p = str(_SCRIPTS_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from reviewer_options import add_zs_options, configure, metadata, shard_complete
from sleep_v2 import ODD_FOLDS, epoch_persons, person_matrices
from snr10_test_noise import (calibrate_decoder100, calibrate_decoder100_v2, deap_test_noises,
                              noise_dir_kwargs, prepare_conditions, seeded_test_noises)
from common import atomic_write_json
from model_factory import ARTIFACTS, BENCHMARK_21_PUBLISHED_MODELS, TASK_PASSBANDS_HZ, build_zeroshot_denoiser
from mtb_eeg.denoiser.classical import ASRDenoiser, BandpassNotchDenoiser, WaveletBayesDenoiser
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass
from mtb_eeg.metrics.signal import DEFAULT_BANDS
from run_bandroutenet_4task import SLEEP_BANDS, SSVEP_HARMONIC_BANDS, _pack_rf
from run_unified_4task import _load_mod
from snr10_pools import (
    ALL_14_1D_MODELS,
    ANCHOR_RF_SNRS,
    SAFE_INFER_BATCH,
    SNR_10,
    AlignedDEAPNoisePool,
    AlignedMINoisePool,
    AlignedSSVEPNoisePool,
    AlignedSleepNoisePool,
    fast_signal_metrics,
    finetune_v21_clean_reg,
    sample_1d_windows_v21,
    train_denoflow_mc_v21,
)
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    predict_decoders,
)
from train_eval_cross_task_denoflow import MI_CHANNELS

ALL_NEURAL_MODELS = BENCHMARK_21_PUBLISHED_MODELS + ("DenoFlow_1D", "DenoFlow_MC")
CLASSICAL_MODELS = ("BandpassNotch", "WaveletBayes", "ASR")
COMP_SNRS = (-5.0, -2.0, 0.0, 2.0)


def _build_classical(model_name: str, task: str):
    pb = TASK_PASSBANDS_HZ[task]
    if model_name == "BandpassNotch":
        return BandpassNotchDenoiser(lowcut=pb[0], highcut=pb[1], notch_hz=50.0, name="BandpassNotch")
    if model_name == "WaveletBayes":
        return WaveletBayesDenoiser(name="WaveletBayes")
    if model_name == "ASR":
        return ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0, name="ASR")
    raise ValueError(f"Unknown classical model: {model_name}")


def _build_zs(
    model_name: str, task: str, legacy_root: Path, mtb_root: Path, device: str, run_tag: str,
    ddim_steps: int, ddim_eta: float = 1.0, ddim_k_avg: int = 2, fixed_artifact=None,
):
    den = build_zeroshot_denoiser(
        model_name,
        legacy_root=legacy_root,
        mtb_root=mtb_root,
        device=device,
        passband_hz=TASK_PASSBANDS_HZ[task],
        norm_mode="per_channel",
        fixed_artifact=fixed_artifact,
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        ddim_k_avg=ddim_k_avg,
        name=f"{model_name}_{run_tag}",
    )
    den.batch_windows = SAFE_INFER_BATCH.get(model_name, den.batch_windows)
    return den


# ==============================================================================
# TASK 1: Motor Imagery (BCIC-IV-2a, 9 subjects LOSO, cross_session, 10-SNR)
# ==============================================================================

def run_mi(args, device: str, *, flow=None) -> None:
    train_mc = flow.train if flow is not None else train_denoflow_mc_v21
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    pb = TASK_PASSBANDS_HZ["mi"]
    mc_window = flow.window if flow is not None else 256
    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    target_subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else all_subjects

    def output(model):
        return flow.directory if flow is not None else args.out_dir / args.run_tag / "mi_bci" / model

    sess1_by_subj: Dict[str, np.ndarray] = {}
    for s in all_subjects:
        src_dir = decoder_root(root, "results_mi_v2_artifact_eval") / "mi_bci" / "cross_session" / s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        folder = mi_cache(root, src) / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_by_subj[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    t0 = time.time()
    for target_s in target_subjects:
        training = [s for s in all_subjects if s != target_s]
        if flow is not None:
            flow.check_split(training, [target_s])
        pending = [
            m for m in args.models
            if not shard_complete(args, output(m) / f"{target_s}.json")
        ]
        if not pending:
            continue

        src_dir = decoder_root(root, "results_mi_v2_artifact_eval") / "mi_bci" / "cross_session" / target_s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        meta = src["split_meta"]
        folder = mi_cache(root, src) / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
        y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
        window = R._Window(*src["window"])
        channels = list(meta.get("channels") or []) or MI_CHANNELS
        clfs = {
            k: R._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"])
            for k, tr in src["training"].items()
            if k.split("/")[0] in ("frozen_clean", "noise_augmented") and k.split("/")[1] == "none"
        }

        def _pred(data):
            arr = np.asarray(data, dtype=np.float32)
            out = {}
            for k, clf in sorted(clfs.items()):
                res = R._predict_metrics(clf, arr, y_test, device, window)
                out[k] = {"balanced_accuracy": float(res["balanced_accuracy"]), "accuracy": float(res["accuracy"])}
            return out

        clean_scores = _pred(X_test)
        noise_iter = seeded_test_noises(R, X_test, ARTIFACTS, meta["fold_seed"], 256.0, channels,
                                        **noise_dir_kwargs(root))
        noises_0db, noisy_baselines = prepare_conditions(
            X_test, () if args.clean_only else noise_iter, _pred,
            SNR_10, COMP_SNRS,
        )

        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        pool_1d = None
        pool_mc = None

        for model_name in pending:
            out_root = output(model_name)
            out_path = out_root / f"{target_s}.json"
            train_stats: Dict[str, object] = {}
            if args.track == "zeroshot":
                if model_name == "DenoFlow_MC":
                    continue
                den = _build_zs(model_name, "mi", root, mtb_root, device, args.run_tag, args.ddim_steps, args.ddim_eta, args.ddim_k_avg, args.fixed_by_model.get(model_name))
            elif args.track == "classical":
                den = _build_classical(model_name, "mi")
                if model_name == "ASR":
                    den.fit_calibration(sess1_by_subj[target_s], sfreq=256.0, channel_names=MI_CHANNELS)
            else:
                ckpt_path = out_root / "ckpts" / f"{target_s}.pt"
                if flow is not None or model_name == "DenoFlow_MC":
                    if not ckpt_path.is_file() and pool_mc is None:
                        pool_mc = AlignedMINoisePool(
                            [sess1_by_subj[s] for s in training],
                            MI_CHANNELS, root, sfreq=256.0, window_size=mc_window, passband_hz=pb,
                            seed=42 + int(target_s[1:]),
                        )
                    den, train_stats = train_mc(
                        pool_mc, task="mi", n_channels=22, window_size=mc_window, sfreq=256.0,
                        passband_hz=pb, device=device, steps=args.steps,
                        seed=42 + int(target_s[1:]), tag=f"MI-{target_s}", ckpt_path=ckpt_path,
                    )
                else:
                    if not ckpt_path.is_file() and pool_1d is None:
                        pool_1d = AlignedMINoisePool(
                            [sess1_by_subj[s] for s in training],
                            MI_CHANNELS, root, sfreq=256.0, window_size=512, passband_hz=pb,
                            seed=42 + int(target_s[1:]),
                        )
                    den, train_stats = finetune_v21_clean_reg(
                        model_name,
                        lambda bs, _p=pool_1d: sample_1d_windows_v21(_p, bs, p_clean=0.30),
                        task="mi", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                        steps=args.steps, seed=42 + int(target_s[1:]), tag=f"MI-{target_s}",
                        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path,
                    )

            t_lat = time.time()
            z_clean = den(X_test, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi")
            lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0

            p_state: Dict[str, object] = {
                "latency_ms_per_trial": round(lat_ms, 3),
                "clean": clean_scores,
                "clean_preservation": _pred(z_clean),
                "clean_signal": _pack_rf(X_test[rf_idx], z_clean[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS),
                "conditions": {},
                "composite": {},
            }
            for art in args.eval_artifacts:
                for snr in SNR_10:
                    ck = f"{art}_{snr:.1f}dB"
                    xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = den(xn, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                    entry: Dict[str, object] = {
                        "noisy": noisy_baselines[ck],
                        "denoised": _pred(zd),
                        "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                    }
                    if snr in ANCHOR_RF_SNRS:
                        entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                    p_state["conditions"][ck] = entry
            for snr in args.composite_snrs:
                ck = f"EOG+EMG_{snr:.1f}dB"
                xn = (X_test + noises_0db["EOG+EMG"] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = den(xn, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi")
                entry = {
                    "noisy": noisy_baselines[ck],
                    "denoised": _pred(zd),
                    "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                }
                if snr in (-5.0, 2.0):
                    entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                p_state["composite"][ck] = entry

            state = {
                "schema_version": "mtb-eeg-v21-snr10-mi",
                "status": "complete",
                "track": args.track,
                "run_tag": args.run_tag,
                **metadata(args, model_name),
                "model": model_name,
                "dataset": "mi_bci",
                "subject": target_s,
                "snr_grid": [] if args.clean_only else list(SNR_10),
                "num_parameters": den.count_parameters(),
                "train_stats": train_stats,
                "paradigms": {"cross_session": p_state},
            }
            atomic_write_json(out_path, state)
            print(f"[v21 MI {args.run_tag} {model_name} GPU{args.gpu}] {target_s} lat={lat_ms:.1f}ms t={time.time()-t0:.1f}s", flush=True)
            del den
            torch.cuda.empty_cache()

        pool_1d = None
        pool_mc = None
        clfs.clear()
        torch.cuda.empty_cache()


# ==============================================================================
# TASK 2: SSVEP (Benchmark-40, 35 subjects, In-Band [8-80 Hz] ONLY, 10-SNR)
# ==============================================================================

def run_ssvep(args, device: str, *, flow=None) -> None:
    train_mc = flow.train if flow is not None else train_denoflow_mc_v21
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    pb = TASK_PASSBANDS_HZ["ssvep"]
    if getattr(args, "ssvep_eval_dataset", "ssvep_bench") == "ssvep_beta":
        eval_ds, train_ds, direction_tag = "ssvep_beta", "ssvep_bench", "SSVEP-bench2beta"
    else:
        eval_ds, train_ds, direction_tag = "ssvep_bench", "ssvep_beta", "SSVEP-beta2bench"
    native = args.ssvep_no_double_resample
    window, train_hz = (512, 256.0) if native else (500, 250.0)
    checkpoint = "model_fix256.pt" if native else "model.pt"
    subjects = list_ssvep_subjects(root, eval_ds)
    if args.subjects:
        keep = {s.strip() for s in args.subjects.split(",") if s.strip()}
        subjects = [s for s in subjects if s in keep]

    def output(model):
        return flow.directory if flow is not None else args.out_dir / args.run_tag / f"ssvep_{eval_ds}" / model

    if flow is not None:
        if args.subjects and set(subjects) != keep:
            raise ValueError(f"Missing benchmark subjects: {keep - set(subjects)}")
        flow.check_split([(train_ds, s) for s in list_ssvep_subjects(root, train_ds)],
                         [(eval_ds, s) for s in subjects])

    # Step 1 (finetuned): train/verify checkpoints ONCE across all target subjects
    train_stats_map: Dict[str, Dict[str, object]] = {}
    if args.track == "finetuned":
        need_train = [
            m for m in args.models
            if not (output(m) / checkpoint).is_file()
            and any(not shard_complete(args, output(m) / f"{s}.json") for s in subjects)
        ]
        if need_train:
            pool = AlignedSSVEPNoisePool(root, train_ds, window_size=window, passband_hz=pb, seed=42,
                                         expected_sfreq=256.0 if native else None)
            for m in need_train:
                ckpt_path = output(m) / checkpoint
                if flow is not None or m == "DenoFlow_MC":
                    den, st = train_mc(
                        pool, task="ssvep", n_channels=9, window_size=window, sfreq=train_hz,
                        passband_hz=pb, device=device, steps=args.steps,
                        seed=42, tag=direction_tag, ckpt_path=ckpt_path,
                    )
                else:
                    den, st = finetune_v21_clean_reg(
                        m,
                        lambda bs, _p=pool: sample_1d_windows_v21(_p, bs, p_clean=0.35, resample_250_to_256=not native),
                        task="ssvep", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                        steps=args.steps, clean_reg_weight=1.0, seed=42, tag=direction_tag,
                        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path,
                    )
                train_stats_map[m] = st
                del den
                torch.cuda.empty_cache()
            del pool

    # Step 2: Shared-subject evaluation strictly on IN-BAND [8-80 Hz] 10-SNR grid
    t0 = time.time()
    for idx, subj in enumerate(subjects, 1):
        pending = [
            m for m in args.models
            if not shard_complete(args, output(m) / f"{subj}.json")
            and not (args.track == "zeroshot" and m == "DenoFlow_MC")
        ]
        if not pending:
            continue

        b = load_ssvep_subject_bundle(root, eval_ds, subj, device=device, load_decoders=True)
        X_test, y_test, channels, freqs, sfreq, decoders = (
            b["X_test"], b["y_test"], b["channels"], b["freqs"], b["sfreq"], b["decoders"]
        )
        if native and not abs(float(sfreq) - 256.0) < 1e-3:
            raise AssertionError(f"{eval_ds}/{subj}: expected 256 Hz, got {sfreq}")
        X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        clean_scores = predict_decoders(decoders, X_test, y_test, root)

        noise_iter = seeded_test_noises(R, X_test, ARTIFACTS, int(b["fold_seed"]), sfreq, channels, inband=True,
                                        **noise_dir_kwargs(root))
        noises_0db, noisy_baselines = prepare_conditions(
            X_test, () if args.clean_only else noise_iter, lambda x: predict_decoders(decoders, x, y_test, root),
            SNR_10, COMP_SNRS,
        )

        for model_name in pending:
            out_root = output(model_name)
            out_path = out_root / f"{subj}.json"
            if args.track == "zeroshot":
                den = _build_zs(model_name, "ssvep", root, mtb_root, device, args.run_tag, args.ddim_steps, args.ddim_eta, args.ddim_k_avg, args.fixed_by_model.get(model_name))
            elif args.track == "classical":
                den = _build_classical(model_name, "ssvep")
                if model_name == "ASR":
                    den.fit_calibration(b["X_fit"], sfreq=sfreq, channel_names=channels)
            else:
                ckpt_path = out_root / checkpoint
                if flow is not None or model_name == "DenoFlow_MC":
                    den, st = train_mc(
                        None, task="ssvep", n_channels=9, window_size=window, sfreq=train_hz,
                        passband_hz=pb, device=device, ckpt_path=ckpt_path, tag=direction_tag,
                    )
                else:
                    den, st = finetune_v21_clean_reg(
                        model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                        task="ssvep", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path, tag=direction_tag,
                    )
                train_stats_map.setdefault(model_name, st)

            t_lat = time.time()
            z_c = den(X_test, sfreq=sfreq, artifact_type="EOG", channel_names=channels, task="ssvep")
            lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0
            z_c_pb = apply_zero_phase_bandpass(z_c[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)

            state: Dict[str, object] = {
                "schema_version": "mtb-eeg-v21-snr10-ssvep-inband",
                "ssvep_no_double_resample": bool(args.ssvep_no_double_resample),
                "status": "complete",
                "track": args.track,
                "run_tag": args.run_tag,
                **metadata(args, model_name),
                "model": model_name,
                "eval_dataset": eval_ds,
                "subject": subj,
                "snr_grid": [] if args.clean_only else list(SNR_10),
                "snr_calibration": "inband_8_80_only",
                "num_parameters": den.count_parameters(),
                "train_stats": train_stats_map.get(model_name, {}),
                "latency_ms_per_trial": round(lat_ms, 3),
                "clean": clean_scores,
                "clean_preservation": {
                    "metrics": predict_decoders(decoders, z_c, y_test, root),
                    "harmonics": compute_harmonic_retention(z_c, X_test, y_test, freqs, sfreq=sfreq),
                    "rf_inband": _pack_rf(X_clean_pb[rf_idx], z_c_pb, X_clean_pb[rf_idx], sfreq, SSVEP_HARMONIC_BANDS),
                },
                "inband_8_80": {},
                "composite_inband_8_80": {},
            }
            for art in args.eval_artifacts:
                for snr in SNR_10:
                    ck = f"{art}_{snr:.1f}dB"
                    xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = den(xn, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                    xn_pb = apply_zero_phase_bandpass(xn[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                    zd_pb = apply_zero_phase_bandpass(zd[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                    entry: Dict[str, object] = {
                        "noisy": noisy_baselines[ck],
                        "denoised": predict_decoders(decoders, zd, y_test, root),
                        "sig_inband": fast_signal_metrics(xn_pb, zd_pb, X_clean_pb[rf_idx]),
                    }
                    if snr in ANCHOR_RF_SNRS:
                        entry["rf_inband"] = _pack_rf(xn_pb, zd_pb, X_clean_pb[rf_idx], sfreq, SSVEP_HARMONIC_BANDS)
                    if snr in (-5.0, 0.0):
                        entry["harmonics_denoised"] = compute_harmonic_retention(zd, X_test, y_test, freqs, sfreq=sfreq)
                    state["inband_8_80"][ck] = entry

            for snr in args.composite_snrs:
                ck = f"EOG+EMG_{snr:.1f}dB"
                xn = (X_test + noises_0db["EOG+EMG"] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = den(xn, sfreq=sfreq, artifact_type="EOG", channel_names=channels, task="ssvep")
                xn_pb = apply_zero_phase_bandpass(xn[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                zd_pb = apply_zero_phase_bandpass(zd[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                entry = {
                    "noisy": noisy_baselines[ck],
                    "denoised": predict_decoders(decoders, zd, y_test, root),
                    "sig_inband": fast_signal_metrics(xn_pb, zd_pb, X_clean_pb[rf_idx]),
                }
                if snr in (-5.0, 0.0):
                    entry["harmonics_denoised"] = compute_harmonic_retention(zd, X_test, y_test, freqs, sfreq=sfreq)
                state["composite_inband_8_80"][ck] = entry

            atomic_write_json(out_path, state)
            del den
            torch.cuda.empty_cache()

        if idx % 3 == 0 or idx == len(subjects):
            print(f"[v21 SSVEP {args.run_tag} GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) models={len(pending)} t={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# TASK 3: Sleep Staging (Sleep-EDF-78 -> MASS-SS3, 5 folds, 10-SNR)
# ==============================================================================

def run_sleep(args, device: str) -> None:
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader

    helpers = _load_mod("mtb_sleep_v21", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    pb = TASK_PASSBANDS_HZ["sleep"]
    direction, train_ds, eval_ds = "sleepedf2mass", "sleepedf78", "mass_ss3"
    v2 = args.sleep_snr_calib == "decoder100_v2"
    inband = getattr(args, "sleep_train_inband_rms", False)
    folds = ODD_FOLDS if v2 else [f"fold_0{i}" for i in range(1, 6)]
    if args.folds:
        folds = [f.strip() for f in args.folds.split(",") if f.strip()]
        if v2 and not set(folds).issubset(ODD_FOLDS):
            raise ValueError("decoder100_v2 requires odd folds 01 through 29")
    valid_models = [m for m in args.models if m != "ASR" and not (args.track == "zeroshot" and m == "DenoFlow_MC")]

    ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]

    ckpt_root = args.out_dir / (args.ckpt_run_tag or args.run_tag) / f"sleep_{direction}"
    require_existing = args.ckpt_run_tag is not None or args.sleep_snr_calib == "decoder100"

    def checkpoint(model):
        # Do not silently reuse a broadband-trained checkpoint for in-band training.
        path = ckpt_root / model / ("model_inband.pt" if inband else "model.pt")
        if require_existing and not path.is_file():
            raise FileNotFoundError(f"Existing sleep checkpoint required: {path}")
        return path

    train_stats_map: Dict[str, Dict[str, object]] = {}
    if args.track == "finetuned":
        need_train = [
            m for m in valid_models
            if not checkpoint(m).is_file()
            and any(not shard_complete(args, args.out_dir / args.run_tag / f"sleep_{direction}" / m / f"{f}.json") for f in folds)
        ]
        if need_train:
            ns_tr = SimpleNamespace(dataset=train_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
            chunks = []
            for fd in ("fold_01", "fold_02", "fold_03"):
                x_raw, _, _ = helpers.load_test_only(ns_tr, R._resolve_split(train_ds, "subject_wise", fd))
                step_sub = max(1, len(x_raw) // 4000)
                chunks.append(R._to256(x_raw[::step_sub]))
                del x_raw
            pool = AlignedSleepNoisePool(np.concatenate(chunks, axis=0), root, window_size=512,
                                         passband_hz=pb, seed=42, sleep_train_inband_rms=inband)
            del chunks
            for m in need_train:
                ckpt_path = checkpoint(m)
                if m == "DenoFlow_MC":
                    den, st = train_denoflow_mc_v21(
                        pool, task="sleep", n_channels=1, window_size=512, sfreq=256.0,
                        passband_hz=pb, device=device, steps=args.steps,
                        seed=42, tag=f"Sleep-{direction}", ckpt_path=ckpt_path,
                    )
                else:
                    den, st = finetune_v21_clean_reg(
                        m,
                        lambda bs, _p=pool: sample_1d_windows_v21(_p, bs, p_clean=0.30),
                        task="sleep", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                        steps=args.steps, clean_reg_weight=0.5, seed=42, tag=f"Sleep-{direction}",
                        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path,
                    )
                train_stats_map[m] = st
                del den
                torch.cuda.empty_cache()
            del pool

    t0 = time.time()
    for fold in folds:
        pending = [
            m for m in valid_models
            if not shard_complete(args, args.out_dir / args.run_tag / f"sleep_{direction}" / m / f"{fold}.json")
        ]
        if not pending:
            continue

        split_dir = decoder_root(root, "results_sleep_artifact_eval_v1") / eval_ds / "subject_wise" / fold
        spec = R._resolve_split(eval_ds, "subject_wise", fold)
        x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, spec)
        if v2:
            persons = epoch_persons(R, sleep_loader, eval_ds, spec, rec_ids)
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
                score = {"macro_f1": float(f1s.mean()), "accuracy": float(np.mean(pred == y_test))}
                if v2:
                    score["cm_by_person"] = person_matrices(y_test, pred, persons, score["macro_f1"])
                res[f"{prot}/none/{dec}"] = score
            return res

        rf_idx = np.linspace(0, len(clean100) - 1, min(120, len(clean100)), dtype=int)
        c100_sub = clean100[rf_idx][:, None, :]
        clean_scores = _pred100(clean100)

        seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
        noise_iter = seeded_test_noises(R, clean256, ARTIFACTS, seed, 256.0, [ch_name],
                                        **noise_dir_kwargs(root))
        calibrator = calibrate_decoder100_v2 if v2 else calibrate_decoder100
        noises_0db, noisy_baselines = prepare_conditions(
            clean256, () if args.clean_only else noise_iter, lambda x: _pred100(R._to100(x[:, 0, :])),
            SNR_10, COMP_SNRS,
            calibrate=(lambda n: calibrator(clean100, n, R._to100))
            if v2 or args.sleep_snr_calib == "decoder100" else None,
            remix_composite=v2,
        )

        for model_name in pending:
            out_root = args.out_dir / args.run_tag / f"sleep_{direction}" / model_name
            out_path = out_root / f"{fold}.json"
            if args.track == "zeroshot":
                den = _build_zs(model_name, "sleep", root, mtb_root, device, args.run_tag, args.ddim_steps, args.ddim_eta, args.ddim_k_avg, args.fixed_by_model.get(model_name))
            elif args.track == "classical":
                den = _build_classical(model_name, "sleep")
            else:
                ckpt_path = checkpoint(model_name)
                if model_name == "DenoFlow_MC":
                    den, st = train_denoflow_mc_v21(
                        None, task="sleep", n_channels=1, window_size=512, sfreq=256.0,
                        passband_hz=pb, device=device, ckpt_path=ckpt_path, tag=f"Sleep-{direction}",
                    )
                else:
                    den, st = finetune_v21_clean_reg(
                        model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                        task="sleep", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path, tag=f"Sleep-{direction}",
                    )
                train_stats_map.setdefault(model_name, st)

            def _den100(x256_3d, art_type: str, den=den):
                if v2 and args.track == "classical":
                    x100 = R._to100(x256_3d[:, 0, :])[:, None, :]
                    return den(x100, sfreq=100.0, artifact_type=art_type, task="sleep")[:, 0, :]
                outs = [den(x256_3d[s : s + 256], sfreq=256.0, artifact_type=art_type, task="sleep") for s in range(0, len(x256_3d), 256)]
                return R._to100(np.concatenate(outs, axis=0)[:, 0, :])

            t_lat = time.time()
            zc100 = _den100(clean256, "EOG")
            lat_ms = (time.time() - t_lat) / max(1, len(clean256)) * 1000.0
            state: Dict[str, object] = {
                "schema_version": "mtb-eeg-v21-snr10-sleep",
                "status": "complete",
                "track": args.track,
                "run_tag": args.run_tag,
                **metadata(args, model_name),
                "model": model_name,
                "direction": direction,
                "eval_dataset": eval_ds,
                "fold": fold,
                **({"test_persons": np.unique(persons).tolist()} if v2 else {}),
                "snr_grid": [] if args.clean_only else list(SNR_10),
                "num_parameters": den.count_parameters(),
                "train_stats": train_stats_map.get(model_name, {}),
                "latency_ms_per_epoch": round(lat_ms, 3),
                "clean": clean_scores,
                "clean_preservation": _pred100(zc100),
                "clean_signal": _pack_rf(c100_sub, zc100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
                "conditions": {},
                "composite": {},
            }
            for art in args.eval_artifacts:
                for snr in SNR_10:
                    ck = f"{art}_{snr:.1f}dB"
                    x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    x100_sub = R._to100(x256[rf_idx, 0, :])[:, None, :]
                    z100 = _den100(x256, art)
                    z100_sub = z100[rf_idx][:, None, :]
                    entry: Dict[str, object] = {
                        "noisy": noisy_baselines[ck],
                        "denoised": _pred100(z100),
                        "sig": fast_signal_metrics(x100_sub, z100_sub, c100_sub),
                    }
                    if snr in ANCHOR_RF_SNRS:
                        entry["rf"] = _pack_rf(x100_sub, z100_sub, c100_sub, 100.0, SLEEP_BANDS)
                    state["conditions"][ck] = entry
            for snr in args.composite_snrs:
                ck = f"EOG+EMG_{snr:.1f}dB"
                x256 = (clean256 + noises_0db["EOG+EMG"] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                x100_sub = R._to100(x256[rf_idx, 0, :])[:, None, :]
                z100 = _den100(x256, "EOG")
                z100_sub = z100[rf_idx][:, None, :]
                entry = {
                    "noisy": noisy_baselines[ck],
                    "denoised": _pred100(z100),
                    "sig": fast_signal_metrics(x100_sub, z100_sub, c100_sub),
                }
                if snr in (-5.0, 2.0):
                    entry["rf"] = _pack_rf(x100_sub, z100_sub, c100_sub, 100.0, SLEEP_BANDS)
                state["composite"][ck] = entry

            atomic_write_json(out_path, state)
            print(f"[v21 Sleep {args.run_tag} {model_name} GPU{args.gpu}] {fold} lat={lat_ms:.2f}ms t={time.time()-t0:.1f}s", flush=True)
            del _den100, den
            torch.cuda.empty_cache()

        clfs.clear()
        torch.cuda.empty_cache()


# ==============================================================================
# TASK 4: Emotion Recognition (DEAP, 20 subjects, 5-fold CV, 10-SNR)
# ==============================================================================

def run_emotion(args, device: str, *, flow=None) -> None:
    train_mc = flow.train if flow is not None else train_denoflow_mc_v21
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    exp = paths().cache_root / "deap"
    bv1 = runtime_root()
    for pth in (str(bv1), str(root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)

    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import metric, runtime

    dr = deap_context()
    orig_cwd = Path.cwd()
    base, source, _ = runtime(dr, str(args.gpu))
    os.chdir(orig_cwd)
    channels = list(base.CHANNELS)
    pb = TASK_PASSBANDS_HZ["emotion"]

    all_subs = sorted(int(k) for k in dr["subjects"].keys())
    fold_groups = [all_subs[i * 4 : (i + 1) * 4] for i in range(5)]
    active_folds = [int(x) for x in args.deap_folds.split(",") if x.strip()] if args.deap_folds else [0, 1, 2, 3, 4]
    families = ("V_TS", "A_TS", "V_DC", "A_DC")
    seeds = (1104, 1105, 1106)

    def output(model):
        return flow.directory if flow is not None else args.out_dir / args.run_tag / "emotion_deap" / model

    clean_by_sub: Dict[int, np.ndarray] = {
        sub: np.load(exp / "cache" / f"sub{sub:02d}" / "clean.npy", allow_pickle=False).astype(np.float32)
        for sub in all_subs
    }

    def _segments(x):
        return np.asarray(x, dtype=np.float32).reshape(len(x), 28, 15, 512).transpose(0, 2, 1, 3)

    for fold_idx in active_folds:
        test_subs = fold_groups[fold_idx]
        train_subs = [s for s in all_subs if s not in test_subs]

        if flow is not None:
            flow.check_split(train_subs, test_subs)
        train_stats_map: Dict[str, Dict[str, object]] = {}
        if args.track == "finetuned":
            need_train = [
                m for m in args.models
                if not (output(m) / "ckpts" / f"fold{fold_idx}.pt").is_file()
                and any(not shard_complete(args, output(m) / f"sub{sub:02d}.json") for sub in test_subs)
            ]
            if need_train:
                deap_pool = AlignedDEAPNoisePool(
                    [clean_by_sub[s] for s in train_subs], channels, Path(dr["noise_root"]),
                    window_size=256, passband_hz=pb, seed=42 + fold_idx,
                )
                for m in need_train:
                    ckpt_path = output(m) / "ckpts" / f"fold{fold_idx}.pt"
                    if flow is not None or m == "DenoFlow_MC":
                        den, st = train_mc(
                            deap_pool, task="emotion", n_channels=28, window_size=256, sfreq=128.0,
                            passband_hz=pb, device=device, steps=args.steps,
                            seed=42 + fold_idx, tag=f"DEAP-f{fold_idx}", ckpt_path=ckpt_path,
                        )
                    else:
                        den, st = finetune_v21_clean_reg(
                            m,
                            lambda bs, _p=deap_pool: sample_1d_windows_v21(_p, bs, p_clean=0.30, resample_128_to_256=True),
                            task="emotion", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                            steps=args.steps, clean_reg_weight=0.5, seed=42 + fold_idx, tag=f"DEAP-f{fold_idx}",
                            ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path,
                        )
                    train_stats_map[m] = st
                    del den
                    torch.cuda.empty_cache()
                del deap_pool

        t0 = time.time()
        for sub in test_subs:
            pending = [
                m for m in args.models
                if not shard_complete(args, output(m) / f"sub{sub:02d}.json")
                and not (args.track == "zeroshot" and m == "DenoFlow_MC")
            ]
            if not pending:
                continue

            oldcache = exp / "cache" / f"sub{sub:02d}"
            cm = read(oldcache / "manifest.json")
            clean = clean_by_sub[sub]
            labels = {e: np.load(oldcache / f"labels_{e}.npy", allow_pickle=False) for e in ("V", "A")}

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
            noise_iter = deap_test_noises(base, dr, source, sub, clean, ARTIFACTS)
            noises_0db, noisy_baselines = prepare_conditions(
                clean, () if args.clean_only else noise_iter, _eval_deap,
                SNR_10, COMP_SNRS,
            )

            rf_idx = np.linspace(0, len(clean) - 1, min(16, len(clean)), dtype=int)
            for model_name in pending:
                out_root = output(model_name)
                if args.track == "zeroshot":
                    den = _build_zs(model_name, "emotion", root, mtb_root, device, args.run_tag, args.ddim_steps, args.ddim_eta, args.ddim_k_avg, args.fixed_by_model.get(model_name))
                elif args.track == "classical":
                    den = _build_classical(model_name, "emotion")
                    if model_name == "ASR":
                        first_train = cm["splits"]["V_TS"][0]["train_idx"][0]
                        den.fit_calibration(clean[[first_train]], sfreq=128.0, channel_names=channels)
                else:
                    ckpt_path = out_root / "ckpts" / f"fold{fold_idx}.pt"
                    if flow is not None or model_name == "DenoFlow_MC":
                        den, st = train_mc(
                            None, task="emotion", n_channels=28, window_size=256, sfreq=128.0,
                            passband_hz=pb, device=device, ckpt_path=ckpt_path, tag=f"DEAP-f{fold_idx}",
                            seed=42 + fold_idx,
                        )
                    else:
                        den, st = finetune_v21_clean_reg(
                            model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                            task="emotion", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                            ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path, tag=f"DEAP-f{fold_idx}",
                        )
                    train_stats_map.setdefault(model_name, st)

                t_lat = time.time()
                zc = den(clean, sfreq=128.0, artifact_type="EOG", channel_names=channels, task="emotion")
                lat_ms = (time.time() - t_lat) / max(1, len(clean)) * 1000.0
                st_out: Dict[str, object] = {
                    "schema_version": "mtb-eeg-v21-snr10-deap",
                    "status": "complete",
                    "track": args.track,
                    "run_tag": args.run_tag,
                    **metadata(args, model_name),
                    "model": model_name,
                    "subject": f"sub{sub:02d}",
                    "cv_fold": fold_idx,
                    "snr_grid": [] if args.clean_only else list(SNR_10),
                    "num_parameters": den.count_parameters(),
                    "train_stats": train_stats_map.get(model_name, {}),
                    "latency_ms_per_trial": round(lat_ms, 3),
                    "clean": clean_scores,
                    "clean_preservation": _eval_deap(zc),
                    "clean_signal": _pack_rf(clean[rf_idx], zc[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for art in args.eval_artifacts:
                    for snr in SNR_10:
                        ck = f"{art}_{snr:.1f}dB"
                        xn = (clean + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                        zd = den(xn, sfreq=128.0, artifact_type=art, channel_names=channels, task="emotion")
                        entry: Dict[str, object] = {
                            "noisy": noisy_baselines[ck],
                            "denoised": _eval_deap(zd),
                            "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], clean[rf_idx]),
                        }
                        if snr in ANCHOR_RF_SNRS:
                            entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS)
                        st_out["conditions"][ck] = entry
                for snr in args.composite_snrs:
                    ck = f"EOG+EMG_{snr:.1f}dB"
                    xn = (clean + noises_0db["EOG+EMG"] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = den(xn, sfreq=128.0, artifact_type="EOG", channel_names=channels, task="emotion")
                    entry = {
                        "noisy": noisy_baselines[ck],
                        "denoised": _eval_deap(zd),
                        "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], clean[rf_idx]),
                    }
                    if snr in (-5.0, 2.0):
                        entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS)
                    st_out["composite"][ck] = entry

                atomic_write_json(out_root / f"sub{sub:02d}.json", st_out)
                print(f"[v21 DEAP {args.run_tag} {model_name} GPU{args.gpu}] sub{sub:02d} (f{fold_idx}) lat={lat_ms:.1f}ms t={time.time()-t0:.1f}s", flush=True)
                del den
                torch.cuda.empty_cache()

            loaded_arms.clear()
            torch.cuda.empty_cache()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ssvep-eval-dataset", choices=("ssvep_bench", "ssvep_beta"), default="ssvep_bench")
    p.add_argument("--ssvep-no-double-resample", action="store_true",
                   help="Sample native 512-point SSVEP windows at 256 Hz under a separate run tag")
    p.add_argument("--sleep-snr-calib", choices=("nominal256", "decoder100", "decoder100_v2"),
                   help="Sleep test-noise calibration (default: nominal256)")
    p.add_argument("--sleep-train-inband-rms", action="store_true",
                   help="Train sleep models with passband artifact AC RMS (model_inband.pt)")
    p.add_argument("--ckpt-run-tag", help="Load existing sleep checkpoints from this tag (no training)")
    p.add_argument("--task", required=True, choices=["mi", "ssvep", "sleep", "emotion"])
    p.add_argument("--track", required=True, choices=["zeroshot", "finetuned", "classical"])
    p.add_argument("--models", required=True, help="Comma-separated model names, or 'all14'")
    p.add_argument("--run-tag", required=True, help="e.g. track1_zs_snr10, track2_ft_snr10_cleanreg, classical_snr10")
    p.add_argument("--steps", type=int, default=None, help="Optional override for Track-2 steps")
    p.add_argument("--ddim-steps", type=int, default=25)
    p.add_argument("--ddim-eta", type=float, default=1.0)
    p.add_argument("--ddim-k-avg", type=int, default=2)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--subjects", default=None)
    p.add_argument("--folds", default=None)
    p.add_argument("--deap-folds", default=None)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--mtb-root", type=Path, default=package_root())
    p.add_argument("--out-dir", type=Path, default=paths().output_root / "phase9_snr10_v21")
    add_zs_options(p)
    args = p.parse_args(argv)
    if args.ssvep_no_double_resample:
        if args.task != "ssvep":
            p.error("--ssvep-no-double-resample requires --task ssvep")
        if "track2_ft_snr10_cleanreg" in (args.out_dir / args.run_tag).resolve().parts:
            p.error("Use a separate run tag such as track2_ft_snr10_cleanreg_ssvep_fix256")

    if args.models.strip().lower() == "all14":
        args.models = list(ALL_14_1D_MODELS)
    else:
        args.models = [m.strip() for m in args.models.split(",") if m.strip()]

    allowed = CLASSICAL_MODELS if args.track == "classical" else ALL_NEURAL_MODELS
    if not args.models or not set(args.models).issubset(allowed):
        p.error(f"Expected --models from {allowed} for {args.track}")
    configure(args, p)
    args.eval_artifacts = () if args.clean_only else ARTIFACTS
    args.composite_snrs = () if args.clean_only else COMP_SNRS
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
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
