"""Phase 5: 4-GPU Cross-Subject / Cross-Dataset Head-to-Head Benchmark:
Official BandRouteNet (BRAANetV2, TriX-EEG #1) vs. Multi-Channel DenoFlow-ComplexSpec.

Evaluates BOTH:
  Arm A (BandRouteNet_TaskBlind): Official 1D BandRouteNet trained under the EXACT SAME
      zero-target-subject-leakage & zero-test-artifact-leakage blind multi-artifact
      protocols as Phase-3 DenoFlow across ALL 4 MTB-EEG tasks:
        - MI (BCIC-IV-2a, 22-ch LOSO A01..A09, P1 & P2 EEGNetRef/IFNet)
        - SSVEP (Bidirectional beta2bench 35 subj & bench2beta 70 subj, P1/P2 FBCCA/CNNFormer/SSVEPformer)
        - Sleep (Bidirectional sleepedf2mass & mass2sleepedf, 1-ch, ZERO manual alpha, P1/P2 AttnSleep/DeepSleepNet)
        - Emotion (DEAP, 5-fold subject-disjoint CV across all 20 subjects, P1/P2 TSception/DeepConvNet)
          -> On DEAP we train & evaluate BOTH blind 28-ch DenoFlow_MC_ComplexSpec AND blind 1D BandRouteNet_TaskBlind!
  Arm B (BandRouteNet_EEGDN_Oracle): Official 1D BandRouteNet trained strictly on
      EEGdenoiseNet (EEG_all_epochs + train-partition EOG/EMG/ECG/motion, 256 Hz, L=512)
      and evaluated zero-shot across MI, SSVEP-Bench, Sleep MASS-SS3, and Emotion DEAP.

Every shard records BOTH downstream decoding (Clean, Clean Preservation, 4 artifacts x
Core-3-SNR [-5, 0, +5 dB], Composite EOG+EMG) AND Removal Faithfulness (DS, FS, AGE,
CNL, Task-Band CNL, Clean Norm Leakage) + inference latency (ms/trial).
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F

from mtb_eeg.denoiser.bandroutenet import (
    BandRouteLoss,
    BandRouteNet,
    BandRouteNetConfig,
    BandRouteNetDenoiser,
)
from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    MI_COMPLEX_BANDS_HZ,
    RectifiedFlowDenoiser,
    SLEEP_COMPLEX_BANDS_HZ,
    SSVEP_COMPLEX_BANDS_HZ,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.metrics.signal import (
    DEFAULT_BANDS,
    compute_removal_faithfulness,
    compute_signal_validity,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "phase2"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase3"))
from common import atomic_write_json, is_shard_complete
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

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
SSVEP_SNRS = (-7.0, -5.0, 0.0, 5.0)

SSVEP_HARMONIC_BANDS = {
    "f0_8_16": (8.0, 16.0),
    "h2_16_32": (16.0, 32.0),
    "h3_32_48": (32.0, 48.0),
    "h4_48_80": (48.0, 80.0),
}
SLEEP_BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 16.0),
    "beta": (16.0, 30.0),
}
EMOTION_COMPLEX_BANDS_HZ = (
    (1.0, 4.0),
    (4.0, 8.0),
    (8.0, 12.0),
    (12.0, 30.0),
    (30.0, 45.0),
)


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pack_rf(
    x_noisy: np.ndarray,
    x_den: np.ndarray,
    x_clean: np.ndarray,
    sfreq: float,
    bands: Dict[str, Tuple[float, float]],
    extra_bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    sv = compute_signal_validity(x_noisy, x_den, x_clean, sfreq=sfreq, bands=bands)
    rf = compute_removal_faithfulness(x_noisy, x_den, x_clean, sfreq=sfreq, bands=bands)
    out = {
        "CC_sv": sv["CC_sv"],
        "delta_SNR": sv["delta_SNR_trace"],
        "DS": sv["DS"],
        "FS": rf["FS"],
        "AGE": rf["AGE"],
        "CNL": rf["CNL"],
        "U_CNL": rf["U_CNL"],
        "clean_norm_leakage": rf["clean_norm_leakage"],
    }
    for k, v in rf.items():
        if k.startswith("CNL_"):
            out[k] = v
    if extra_bands:
        rf_ex = compute_removal_faithfulness(x_noisy, x_den, x_clean, sfreq=sfreq, bands=extra_bands)
        for k, v in rf_ex.items():
            if k.startswith("CNL_"):
                out[k] = v
    return {k: round(float(v), 5) if np.isfinite(v) else float("nan") for k, v in out.items()}


def _train_bandroutenet_1d(
    sample_1d_batch_fn,
    *,
    fs: float,
    signal_length: int,
    steps: int,
    batch_size: int,
    device: str,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    tag: str = "BRN",
    spec_weight: float = 0.0,
    spec_bands_hz: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[BandRouteNet, Dict[str, float]]:
    """Train official BandRouteNet (BRAANetV2) with official TriX-EEG AdamW + Cosine + MSE (+ optional ComplexSpec) recipe."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = BandRouteNetConfig(fs=float(fs), signal_length=int(signal_length))
    model = BandRouteNet(cfg).to(device)
    criterion = BandRouteLoss(cfg, model.band_decomp)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-6)

    t0 = time.time()
    ema_loss = 0.0
    for step in range(1, steps + 1):
        model.train()
        c_np, n_np = sample_1d_batch_fn(batch_size)
        clean = torch.from_numpy(c_np).to(device, non_blocking=True)
        noisy = torch.from_numpy(n_np).to(device, non_blocking=True)
        out = model(noisy)
        loss = criterion(out, clean)["loss"]
        if spec_weight > 0.0 and spec_bands_hz is not None:
            y_hat = out["y_hat"]
            assert y_hat is not None
            loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                y_hat, clean, sfreq=float(fs), bands_hz=spec_bands_hz
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        val = float(loss.item())
        ema_loss = 0.98 * ema_loss + 0.02 * val if step > 1 else val
        if step % 500 == 0 or step == steps:
            print(f"[{tag}] step {step}/{steps} loss={ema_loss:.5f} elapsed={time.time()-t0:.1f}s", flush=True)

    return model, {
        "train_seconds": round(time.time() - t0, 2),
        "steps": int(steps),
        "spec_weight": float(spec_weight),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "final_ema_loss": round(ema_loss, 5),
    }


def _sample_single_ch_from_mc_pool(pool, batch_size: int, p_clean: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
    """Draw [B, 1, W] per-channel std-normalized 1D pairs from a multi-channel NoisePool."""
    # Sample ceil(B / 4) multi-channel trials and pick 4 random channels each for high diversity & speed
    n_mc = max(4, (batch_size + 3) // 4)
    if hasattr(pool, "stim_bounds"):
        c_mc, n_mc_arr, _, _ = pool.sample_batch(batch_size=n_mc, single_channel=False, p_clean=p_clean)
    else:
        c_mc, n_mc_arr = pool.sample_batch(batch_size=n_mc, p_clean=p_clean)
    # c_mc, n_mc_arr: [n_mc, C, W]
    n_ch = c_mc.shape[1]
    w = c_mc.shape[2]
    c_1d = np.empty((batch_size, 1, w), dtype=np.float32)
    n_1d = np.empty((batch_size, 1, w), dtype=np.float32)
    for i in range(batch_size):
        bi = i % n_mc
        cw = c_mc[bi, 0]
        nw = n_mc_arr[bi, 0]
        std = 1.0
        for _ in range(12):
            ci = int(pool.rng.randint(n_ch))
            cw = c_mc[bi, ci]
            nw = n_mc_arr[bi, ci]
            std = float(np.std(nw))
            if std < 1e-8:
                std = 1.0
            if float(np.std(cw)) / std >= 1e-3:
                break
            bi = int(pool.rng.randint(n_mc))
        if float(np.std(cw)) / std < 1e-3:
            # Fallback to clean=noisy identity pair if an entire sampled trial was flat
            cw = nw
        c_1d[i, 0] = cw / std
        n_1d[i, 0] = nw / std
    return c_1d, n_1d


# ==============================================================================
# MODE 1: MI (BCIC-IV-2a, 22-ch LOSO, BandRouteNet_TaskBlind)
# ==============================================================================


def run_mi(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    target_subjects = (
        [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else all_subjects
    )
    print(f"[Phase5 MI GPU{args.gpu}] subjects={target_subjects}", flush=True)

    sess1_by_subj: Dict[str, np.ndarray] = {}
    for s in all_subjects:
        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_by_subj[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    out_root = args.out_dir / "mi_bci"
    t0 = time.time()
    for target_s in target_subjects:
        out_path = out_root / f"{target_s}.json"
        if is_shard_complete(out_path):
            print(f"[Phase5 MI] skip complete {target_s}", flush=True)
            continue

        ckpt_path = out_root / "ckpts" / f"{target_s}.pt"
        mname = args.method_name
        if ckpt_path.is_file():
            den = BandRouteNetDenoiser.from_checkpoint(ckpt_path, device=device, name=mname)
            train_stats = {"reused_ckpt": True, "num_parameters": den.count_parameters()}
        else:
            train_arrays = [sess1_by_subj[s] for s in all_subjects if s != target_s]
            pool = MINoisePool(
                train_arrays, MI_CHANNELS, root, sfreq=256.0, window_size=256, passband_hz=(0.5, 45.0), seed=42 + int(target_s[1:])
            )
            model, train_stats = _train_bandroutenet_1d(
                lambda bs, _p=pool: _sample_single_ch_from_mc_pool(_p, bs, p_clean=0.15),
                fs=256.0,
                signal_length=256,
                steps=args.mi_steps,
                batch_size=64,
                device=device,
                seed=42 + int(target_s[1:]),
                tag=f"{mname}-MI-{target_s}",
                spec_weight=args.spec_weight,
                spec_bands_hz=MI_COMPLEX_BANDS_HZ,
            )
            den = BandRouteNetDenoiser(
                model,
                name=mname,
                device=device,
                window_size=256,
                hop_size=128,
                norm_mode="per_channel",
                passband_hz=(0.5, 45.0),
                passband_order=4,
            )
            den.save_checkpoint(ckpt_path, extra_meta={"subject": target_s, **train_stats})

        state: Dict[str, object] = {
            "schema_version": "mtb-eeg-phase5-mi-bandroutenet-v1",
            "status": "running",
            "method": mname,
            "dataset": "mi_bci",
            "subject": target_s,
            "train_stats": train_stats,
            "paradigms": {},
        }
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

            clfs = {}
            for key, tr in src["training"].items():
                prot, den_tag, _ = key.split("/")
                if prot in ("frozen_clean", "noise_augmented") and den_tag == "none":
                    clfs[key] = R._load_pickle(src_dir / "classifier_checkpoints" / key, tr["checkpoint"])

            def _pred(data):
                arr = np.asarray(data, dtype=np.float32)
                return {
                    k: {
                        "balanced_accuracy": float(R._predict_metrics(clf, arr, y_test, device, window)["balanced_accuracy"]),
                        "accuracy": float(R._predict_metrics(clf, arr, y_test, device, window)["accuracy"]),
                    }
                    for k, clf in sorted(clfs.items())
                }

            t_lat = time.time()
            z_clean = den(X_test, sfreq=256.0, channel_names=channels, task="mi")
            lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0
            p_state: Dict[str, object] = {
                "latency_ms_per_trial": round(lat_ms, 3),
                "clean": _pred(X_test),
                "clean_preservation": _pred(z_clean),
                "clean_signal": _pack_rf(X_test, z_clean, X_test, 256.0, DEFAULT_BANDS),
                "conditions": {},
                "composite": {},
            }
            inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db = {}
            for art in ARTIFACTS:
                r_inj = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))
                noises_0db[art] = r_inj["noise"]
                for snr in CORE_SNRS:
                    x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    z = den(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                    entry = {
                        "noisy": _pred(x_noisy),
                        "denoised": _pred(z),
                    }
                    if paradigm == "cross_session":
                        entry["rf"] = _pack_rf(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
                    p_state["conditions"][f"{art}_{snr:.1f}dB"] = entry
            for snr in CORE_SNRS:
                comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)
                x_noisy = (X_test + comp).astype(np.float32)
                z = den(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                entry = {"noisy": _pred(x_noisy), "denoised": _pred(z)}
                if paradigm == "cross_session":
                    entry["rf"] = _pack_rf(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
                p_state["composite"][f"EOG+EMG_{snr:.1f}dB"] = entry
            state["paradigms"][paradigm] = p_state

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Phase5 MI GPU{args.gpu}] {target_s} complete elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# MODE 2: SSVEP (Bidirectional Cross-Dataset, BandRouteNet_TaskBlind)
# ==============================================================================


def run_ssvep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    dir_map = {"beta2bench": ("ssvep_beta", "ssvep_bench"), "bench2beta": ("ssvep_bench", "ssvep_beta")}
    for direction in args.directions:
        train_ds, eval_ds = dir_map[direction]
        dir_root = args.out_dir / "ssvep" / direction
        ckpt_path = dir_root / "model.pt"

        mname = args.method_name
        if ckpt_path.is_file():
            den = BandRouteNetDenoiser.from_checkpoint(ckpt_path, device=device, name=mname)
            train_stats = {"reused_ckpt": True, "num_parameters": den.count_parameters()}
        else:
            pool = FastMultiArtifactTrainerPool(root, train_ds, window_size=256, passband_hz=(6.0, 90.0), seed=42)
            model, train_stats = _train_bandroutenet_1d(
                lambda bs, _p=pool: _sample_single_ch_from_mc_pool(_p, bs, p_clean=0.15),
                fs=256.0,
                signal_length=256,
                steps=args.ssvep_steps,
                batch_size=64,
                device=device,
                seed=42,
                tag=f"{mname}-SSVEP-{direction}",
                spec_weight=args.spec_weight,
                spec_bands_hz=SSVEP_COMPLEX_BANDS_HZ,
            )
            den = BandRouteNetDenoiser(
                model,
                name=mname,
                device=device,
                window_size=256,
                hop_size=128,
                norm_mode="per_channel",
                passband_hz=(6.0, 90.0),
                passband_order=4,
            )
            den.save_checkpoint(ckpt_path, extra_meta={"direction": direction, **train_stats})
            del pool

        subjects = list_ssvep_subjects(root, eval_ds)
        if args.subjects:
            keep = {s.strip() for s in args.subjects.split(",") if s.strip()}
            subjects = [s for s in subjects if s in keep]
        eval_dir = dir_root / "eval_subjects"
        t0 = time.time()
        for idx, subj in enumerate(subjects, 1):
            out_path = eval_dir / f"{subj}.json"
            if is_shard_complete(out_path):
                continue
            b = load_ssvep_subject_bundle(root, eval_ds, subj, device=device, load_decoders=True)
            X_test = b["X_test"]
            y_test = b["y_test"]
            channels = b["channels"]
            freqs = b["freqs"]
            sfreq = b["sfreq"]
            decoders = b["decoders"]
            X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)

            t_lat = time.time()
            z_c = den(X_test, sfreq=sfreq, channel_names=channels, task="ssvep")
            lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0

            state: Dict[str, object] = {
                "schema_version": "mtb-eeg-phase5-ssvep-bandroutenet-v1",
                "status": "running",
                "method": mname,
                "direction": direction,
                "eval_dataset": eval_ds,
                "subject": subj,
                "latency_ms_per_trial": round(lat_ms, 3),
                "clean": predict_decoders(decoders, X_test, y_test, root),
                "clean_preservation": {
                    "metrics": predict_decoders(decoders, z_c, y_test, root),
                    "harmonics": compute_harmonic_retention(z_c, X_test, y_test, freqs, sfreq=sfreq),
                    "rf_inband": _pack_rf(X_clean_pb, z_c, X_clean_pb, sfreq, SSVEP_HARMONIC_BANDS),
                },
                "broadband": {},
                "inband_8_80": {},
                "composite": {},
            }

            injector = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db: Dict[str, np.ndarray] = {}
            for art in ARTIFACTS:
                inj = injector.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))
                noises_0db[art] = inj["noise"]
                for mode_name in ("broadband", "inband_8_80"):
                    for snr in SSVEP_SNRS:
                        ck = f"{art}_{snr:.1f}dB"
                        if mode_name == "broadband":
                            x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                        else:
                            x_noisy = (X_test + make_inband_scaled_noise(X_test, noises_0db[art], snr, sfreq=sfreq)).astype(np.float32)
                        z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                        entry: Dict[str, object] = {
                            "noisy": predict_decoders(decoders, x_noisy, y_test, root),
                            "denoised": predict_decoders(decoders, z, y_test, root),
                        }
                        if snr in (-5.0, 0.0):
                            entry["harmonics_denoised"] = compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq)
                        if mode_name == "inband_8_80" and snr in CORE_SNRS:
                            x_in_pb = apply_zero_phase_bandpass(x_noisy, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                            entry["rf_inband"] = _pack_rf(x_in_pb, z, X_clean_pb, sfreq, SSVEP_HARMONIC_BANDS)
                        state[mode_name][ck] = entry

            for snr in CORE_SNRS:
                comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)
                x_noisy = (X_test + comp).astype(np.float32)
                z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                state["composite"][f"EOG+EMG_{snr:.1f}dB"] = {
                    "noisy": predict_decoders(decoders, x_noisy, y_test, root),
                    "denoised": predict_decoders(decoders, z, y_test, root),
                    "harmonics_denoised": compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq),
                }

            state["status"] = "complete"
            atomic_write_json(out_path, state)
            if idx % 5 == 0 or idx == len(subjects):
                print(f"[Phase5 SSVEP {direction} GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# MODE 3: Sleep Staging (Bidirectional Cross-Dataset, 1-ch, ZERO manual alpha)
# ==============================================================================


def run_sleep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_h5", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    dir_map = {"mass2sleepedf": ("mass_ss3", "sleepedf78"), "sleepedf2mass": ("sleepedf78", "mass_ss3")}
    train_ds, eval_ds = dir_map[args.sleep_direction]
    out_root = args.out_dir / "sleep" / args.sleep_direction
    ckpt_path = out_root / "model.pt"

    mname = args.method_name
    if ckpt_path.is_file():
        print(f"[Phase5 Sleep {args.sleep_direction}] loading checkpoint {ckpt_path}", flush=True)
        den = BandRouteNetDenoiser.from_checkpoint(ckpt_path, device=device, name=mname)
    else:
        ns_tr = SimpleNamespace(dataset=train_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        chunks = []
        for fold in ("fold_01", "fold_02", "fold_03"):
            x_raw, _, _ = helpers.load_test_only(ns_tr, R._resolve_split(train_ds, "subject_wise", fold))
            step_sub = max(1, len(x_raw) // 4000)
            chunks.append(R._to256(x_raw[::step_sub]))
            del x_raw
        train_ep = np.concatenate(chunks, axis=0)
        pool = SleepNoisePool(train_ep, root, window_size=512, passband_hz=(0.3, 40.0), seed=42)
        del train_ep

        def _sample_sleep_1d(bs: int) -> Tuple[np.ndarray, np.ndarray]:
            c_np, n_np = pool.sample_batch(batch_size=bs, p_clean=0.20)
            # Per-window std normalization matching BandRouteNetDenoiser(norm_mode="per_channel")
            std = np.std(n_np, axis=-1, keepdims=True)
            std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
            return (c_np / std).astype(np.float32), (n_np / std).astype(np.float32)

        model, train_stats = _train_bandroutenet_1d(
            _sample_sleep_1d,
            fs=256.0,
            signal_length=512,
            steps=args.sleep_steps,
            batch_size=64,
            device=device,
            seed=42,
            tag=f"{mname}-Sleep-{args.sleep_direction}",
            spec_weight=args.spec_weight,
            spec_bands_hz=SLEEP_COMPLEX_BANDS_HZ,
        )
        den = BandRouteNetDenoiser(
            model,
            name=mname,
            device=device,
            window_size=512,
            hop_size=256,
            norm_mode="per_channel",
            passband_hz=(0.3, 40.0),
            passband_order=4,
        )
        den.save_checkpoint(ckpt_path, extra_meta={"direction": args.sleep_direction, **train_stats})

    folds = [f.strip() for f in args.folds.split(",") if f.strip()] if args.folds else ["fold_01", "fold_02", "fold_03", "fold_04", "fold_05"]
    ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]
    t0 = time.time()

    for fold in folds:
        out_path = out_root / "eval_folds" / f"{fold}.json"
        if is_shard_complete(out_path):
            print(f"[Phase5 Sleep {args.sleep_direction}] skip complete {fold}", flush=True)
            continue
        split_dir = root / "results_sleep_artifact_eval_v1" / eval_ds / "subject_wise" / fold
        x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split(eval_ds, "subject_wise", fold))
        clean256 = R._to256(x_raw)[:, None, :]
        clean100 = R._to100(clean256[:, 0, :])
        del x_raw

        clfs = {}
        ckpt_base = split_dir / "classifier_checkpoints"
        for dec in ("AttnSleep", "DeepSleepNet"):
            for prot in ("frozen_clean", "noise_augmented"):
                cp = ckpt_base / prot / "none" / dec / "classifier.pkl"
                if cp.is_file():
                    clf = R._pickle_load_cpu(cp)
                    R._to_device(clf, device)
                    clfs[(dec, prot)] = clf

        def _pred100(x100_2d):
            res = {}
            for (dec, prot), clf in sorted(clfs.items()):
                proba = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids)
                pred = proba.argmax(axis=1)
                f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                res[f"{prot}/none/{dec}"] = {"macro_f1": float(f1s.mean()), "accuracy": float(np.mean(pred == y_test))}
            return res

        def _denoise_sleep(x256_3d):
            outs = []
            for s in range(0, len(x256_3d), 256):
                outs.append(den(x256_3d[s : s + 256], sfreq=256.0, task="sleep"))
            z256 = np.concatenate(outs, axis=0)
            return R._to100(z256[:, 0, :])

        rf_idx = np.linspace(0, len(clean100) - 1, min(160, len(clean100)), dtype=int)
        c100_sub = clean100[rf_idx][:, None, :]

        t_lat = time.time()
        z_clean100 = _denoise_sleep(clean256)
        lat_ms = (time.time() - t_lat) / max(1, len(clean256)) * 1000.0
        state: Dict[str, object] = {
            "schema_version": "mtb-eeg-phase5-sleep-bandroutenet-v1",
            "status": "running",
            "method": mname,
            "direction": args.sleep_direction,
            "eval_dataset": eval_ds,
            "fold": fold,
            "latency_ms_per_epoch": round(lat_ms, 3),
            "clean": _pred100(clean100),
            "clean_preservation": _pred100(z_clean100),
            "clean_signal": _pack_rf(c100_sub, z_clean100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
            "conditions": {},
            "composite": {},
        }
        seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
        inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
        noises_0db = {}
        for art in ARTIFACTS:
            r_inj = inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))
            noises_0db[art] = r_inj["noise"]
            for snr in CORE_SNRS:
                x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                x100 = R._to100(x256[:, 0, :])
                z100 = _denoise_sleep(x256)
                state["conditions"][f"{art}_{snr:.1f}dB"] = {
                    "noisy": _pred100(x100),
                    "denoised": _pred100(z100),
                    "rf": _pack_rf(x100[rf_idx][:, None, :], z100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
                }
        for snr in CORE_SNRS:
            comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=clean256)
            x256 = (clean256 + comp).astype(np.float32)
            x100 = R._to100(x256[:, 0, :])
            z100 = _denoise_sleep(x256)
            state["composite"][f"EOG+EMG_{snr:.1f}dB"] = {
                "noisy": _pred100(x100),
                "denoised": _pred100(z100),
                "rf": _pack_rf(x100[rf_idx][:, None, :], z100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS),
            }

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Phase5 Sleep {args.sleep_direction} GPU{args.gpu}] {eval_ds}/{fold} elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# MODE 4: Emotion DEAP (5-Fold Cross-Subject, ALL 20 Subjects, BOTH DenoFlow-MC & BandRouteNet!)
# ==============================================================================


class DEAPNoisePool:
    """Zero-leakage 28-ch 128 Hz DEAP multi-artifact training pool using artifact_partition='train'."""

    def __init__(
        self,
        trials_list: List[np.ndarray],
        channels: List[str],
        noise_root: Path,
        window_size: int = 256,
        passband_hz: Tuple[float, float] = (1.0, 45.0),
        seed: int = 42,
    ) -> None:
        from utils.noise_injector_v2 import NoiseInjectorV2, _build_artifact_spatial_mixing, _default_source_count

        self.rng = np.random.RandomState(seed)
        self.window_size = int(window_size)
        self.sfreq = 128.0
        self.channels = list(channels)
        self.n_ch = len(channels)
        self.flat_trials = np.concatenate(
            [apply_zero_phase_bandpass(arr, sfreq=128.0, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4) for arr in trials_list],
            axis=0,
        )  # (N_trials, 28, 7680)
        x_bb = apply_zero_phase_bandpass(self.flat_trials, sfreq=128.0, low_hz=1.0, high_hz=45.0, order=3)
        self.raw_rms = np.sqrt(np.mean(np.square(x_bb), axis=(1, 2))).astype(np.float32)

        inj = NoiseInjectorV2(
            sfreq=128.0, seed=seed, noise_dir=noise_root, artifact_partition="train", split_seed=1, channel_names=self.channels
        )
        self.artifact_partition = inj.artifact_partition
        self.art_pb: Dict[str, np.ndarray] = {}
        self.art_bb_rms: Dict[str, np.ndarray] = {}
        self.sp_bank: Dict[str, List[np.ndarray]] = {}
        for art in ARTIFACTS:
            raw_art = inj._preprocess_noise(inj._noise_cache[art].astype(np.float32), art)
            self.art_pb[art] = apply_zero_phase_bandpass(
                raw_art[:, None, :], sfreq=128.0, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4
            )[:, 0, :]
            self.art_bb_rms[art] = np.sqrt(np.mean(np.square(raw_art), axis=-1)).astype(np.float32)
            n_src = _default_source_count(art, self.n_ch)
            self.sp_bank[art] = [
                _build_artifact_spatial_mixing(art, self.n_ch, n_src, self.channels, self.rng)[0].astype(np.float32)
                for _ in range(128)
            ]

    def _sample_mc_noise(self, art: str, w: int) -> Tuple[np.ndarray, float]:
        sp = self.sp_bank[art][self.rng.randint(len(self.sp_bank[art]))]
        k_src = sp.shape[1]
        pool = self.art_pb[art]
        bb = self.art_bb_rms[art]
        idx = self.rng.randint(0, len(pool), size=k_src)
        src_list = []
        for j in range(k_src):
            seg = pool[idx[j]]
            if len(seg) >= w:
                st = self.rng.randint(0, len(seg) - w + 1)
                src_list.append(seg[st : st + w])
            else:
                src_list.append(np.tile(seg, int(np.ceil(w / len(seg))))[:w])
        mc = sp @ np.stack(src_list, axis=0)
        col_rms = np.sqrt(np.mean(np.square(sp), axis=0)) * bb[idx]
        return mc.astype(np.float32), float(np.sqrt(np.sum(np.square(col_rms))) + 1e-8)

    def sample_batch(self, batch_size: int, p_clean: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
        w = self.window_size
        n_trials, n_ch, t_len = self.flat_trials.shape
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            tid = self.rng.randint(n_trials)
            st = self.rng.randint(0, t_len - w + 1)
            c_win = self.flat_trials[tid, :, st : st + w]
            if self.rng.rand() < p_clean:
                n_win = c_win
            else:
                art = arts[self.rng.randint(len(arts))]
                if art == "EOG+EMG":
                    n1, bb1 = self._sample_mc_noise("EOG", w)
                    n2, bb2 = self._sample_mc_noise("EMG", w)
                    mc = 0.7071 * (n1 / max(bb1, 1e-6)) + 0.7071 * (n2 / max(bb2, 1e-6))
                    approx_bb = 1.0
                else:
                    mc, approx_bb = self._sample_mc_noise(art, w)
                snr_db = float(self.rng.uniform(-8.0, 8.0))
                scale = (max(float(self.raw_rms[tid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win
        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


def run_deap(args, device: str) -> None:
    root = args.legacy_root.resolve()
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
    base, source, _ = runtime(dr, str(args.gpu))  # note: chdirs into legacy_root!
    os.chdir(orig_cwd)
    channels = list(base.CHANNELS)
    all_subs = sorted(int(k) for k in dr["subjects"].keys())  # 20 subjects
    # 5 disjoint folds of 4 unseen subjects each (strict zero target-subject leakage!)
    fold_groups = [all_subs[i * 4 : (i + 1) * 4] for i in range(5)]
    active_folds = [int(x) for x in args.deap_folds.split(",") if x.strip()] if args.deap_folds else [0, 1, 2, 3, 4]
    active_models = [m.strip() for m in args.deap_models.split(",") if m.strip()]

    # Pre-load clean.npy for all 20 subjects (20 * 34 MB = 680 MB RAM)
    clean_by_sub: Dict[int, np.ndarray] = {}
    for sub in all_subs:
        oldcache = exp / "cache" / f"sub{sub:02d}"
        clean_by_sub[sub] = np.load(oldcache / "clean.npy", allow_pickle=False).astype(np.float32)

    out_root = args.out_dir / "emotion_deap"
    families = ("V_TS", "A_TS", "V_DC", "A_DC")
    seeds = (1104, 1105, 1106)
    t0 = time.time()

    def _segments(x):
        return np.asarray(x, dtype=np.float32).reshape(len(x), 28, 15, 512).transpose(0, 2, 1, 3)

    for fold_idx in active_folds:
        test_subs = fold_groups[fold_idx]
        train_subs = [s for s in all_subs if s not in test_subs]
        train_arrays = [clean_by_sub[s] for s in train_subs]

        # Build / load models for this subject-disjoint fold
        fold_denoisers: Dict[str, object] = {}
        for mkey in active_models:
            if mkey == "denoflow":
                mname = "DenoFlow_MC_ComplexSpec"
                cp = out_root / "ckpts" / f"fold{fold_idx}_denoflow.pt"
                if cp.is_file():
                    fold_denoisers[mname] = DenoFlowDenoiser.from_checkpoint(cp, device=device, name=mname)
                else:
                    pool = DEAPNoisePool(train_arrays, channels, Path(dr["noise_root"]), window_size=256, passband_hz=(1.0, 45.0), seed=42 + fold_idx)
                    random.seed(42 + fold_idx); np.random.seed(42 + fold_idx); torch.manual_seed(42 + fold_idx)
                    model = RectifiedFlowDenoiser(
                        n_channels=28, window_size=256, steps=4, pre_channels=12, base_channels=48,
                        temporal_kernel=16, temporal_layers=2, num_transformer_layers=3, nhead=8,
                        dim_feedforward=384, dropout=0.15,
                    ).to(device)
                    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.deap_steps, eta_min=1e-5)
                    t_tr = time.time()
                    for step in range(1, args.deap_steps + 1):
                        model.train()
                        c_np, n_np = pool.sample_batch(batch_size=32, p_clean=0.15)
                        clean_t = torch.from_numpy(c_np).unsqueeze(1).to(device, non_blocking=True)
                        noisy_t = torch.from_numpy(n_np).unsqueeze(1).to(device, non_blocking=True)
                        pv, tv = model.velocity_target(clean_t, noisy_t)
                        gen = model.rollout(noisy_t, steps=2)
                        loss = (
                            F.mse_loss(pv, tv)
                            + F.mse_loss(gen, clean_t)
                            + 0.4 * frequency_balanced_complex_spectral_loss(gen, clean_t, sfreq=128.0, bands_hz=EMOTION_COMPLEX_BANDS_HZ)
                        )
                        opt.zero_grad(set_to_none=True); loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step(); sched.step()
                        if step % 500 == 0 or step == args.deap_steps:
                            print(f"[DF-DEAP fold{fold_idx}] step {step}/{args.deap_steps} loss={loss.item():.4f} t={time.time()-t_tr:.1f}s", flush=True)
                    den = DenoFlowDenoiser(
                        model, name=mname, device=device, steps=4, window_size=256, hop_size=128,
                        norm_mode="trial_rms", passband_hz=(1.0, 45.0), passband_order=4, batch_windows=128,
                    )
                    den.save_checkpoint(cp, extra_meta={"fold": fold_idx, "test_subs": test_subs})
                    fold_denoisers[mname] = den
                    del pool

            elif mkey == "bandroutenet":
                mname = "BandRouteNet_TaskBlind"
                cp = out_root / "ckpts" / f"fold{fold_idx}_bandroutenet.pt"
                if cp.is_file():
                    fold_denoisers[mname] = BandRouteNetDenoiser.from_checkpoint(cp, device=device, name=mname)
                else:
                    pool = DEAPNoisePool(train_arrays, channels, Path(dr["noise_root"]), window_size=512, passband_hz=(1.0, 45.0), seed=142 + fold_idx)
                    model, tr_stats = _train_bandroutenet_1d(
                        lambda bs, _p=pool: _sample_single_ch_from_mc_pool(_p, bs, p_clean=0.15),
                        fs=128.0, signal_length=512, steps=args.deap_steps, batch_size=64,
                        device=device, seed=142 + fold_idx, tag=f"BRN-DEAP-f{fold_idx}",
                    )
                    den = BandRouteNetDenoiser(
                        model, name=mname, device=device, window_size=512, hop_size=256,
                        norm_mode="per_channel", passband_hz=(1.0, 45.0), passband_order=4,
                    )
                    den.save_checkpoint(cp, extra_meta={"fold": fold_idx, "test_subs": test_subs, **tr_stats})
                    fold_denoisers[mname] = den
                    del pool

        # Evaluate each unseen test subject in this fold across all frozen FC & NA decoders (4 families x 3 seeds x 5 folds)
        for sub in test_subs:
            oldcache = exp / "cache" / f"sub{sub:02d}"
            cm = read(oldcache / "manifest.json")
            clean = clean_by_sub[sub]
            labels = {e: np.load(oldcache / f"labels_{e}.npy", allow_pickle=False) for e in ("V", "A")}
            v_raw, _ = base.load_subject(source, "V", sub)
            raw = base.segments_to_continuous(v_raw)

            # Check which methods still need evaluation for this subject
            pending = {mname: den for mname, den in fold_denoisers.items() if not is_shard_complete(out_root / mname / f"sub{sub:02d}.json")}
            if not pending:
                print(f"[Phase5 DEAP] skip complete sub{sub:02d}", flush=True)
                continue

            # Load frozen FC & NA decoder ensembles once for this subject
            loaded_arms = []
            for family in families:
                ep, short = family.split("_")
                decoder_name = {"TS": "TSception", "DC": "DeepConvNet"}[short]
                folds_spec = cm["splits"][family]
                for seed_id in seeds:
                    for arm in ("FC", "NA"):
                        ck_dir = paths().weights_root / "deap" / f"sub{sub:02d}" / family / f"seed{seed_id}" / arm
                        fold_models = []
                        for f_i, ids in enumerate(folds_spec):
                            saved = torch.load(ck_dir / f"fold{f_i}.pt", map_location="cpu", weights_only=False)
                            mdl = base.make_model(source, decoder_name).to(device)
                            mdl.load_state_dict(saved["state_dict"])
                            mdl.eval()
                            fold_models.append((ids["test_idx"], mdl))
                        loaded_arms.append((f"{family}/seed{seed_id}/{arm}", ep, fold_models))

            def _eval_deap(arr: np.ndarray) -> Dict[str, float]:
                seg = _segments(arr)
                # Aggregate macro_f1 across 3 seeds per (family, arm) -> clean & compact
                by_fa: Dict[str, List[float]] = {}
                for tag, ep, fold_models in loaded_arms:
                    family, _, arm = tag.split("/")
                    logits = np.empty((len(arr), 15, 2), dtype=np.float32)
                    for t_idx, mdl in fold_models:
                        logits[t_idx] = base.logits_for_trials(mdl, seg[t_idx], device)
                    f1_val = float(metric(logits, labels[ep])["macro_f1"])
                    by_fa.setdefault(f"{arm}/{family}", []).append(f1_val)
                return {k: round(float(np.mean(v)), 5) for k, v in sorted(by_fa.items())}

            clean_scores = _eval_deap(clean)
            injector = NoiseInjectorV2(
                sfreq=128.0, seed=base.stable_seed(20260926, "v2_test_injector", sub),
                noise_dir=Path(dr["noise_root"]), artifact_partition="test", split_seed=1, channel_names=channels,
            )
            noises_0db: Dict[str, np.ndarray] = {}
            noisy_cache: Dict[str, Tuple[np.ndarray, Dict[str, float]]] = {}
            for art in ARTIFACTS:
                noises_0db[art] = injector.inject_dB(raw, art, snr_db=[0.0], seed=base.stable_seed(20260926, sub, art))["noise"]
                for snr in CORE_SNRS:
                    ck = f"{art}_{snr:.1f}dB"
                    xn = (raw + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    noisy_cache[ck] = (xn, _eval_deap(xn))
            for snr in CORE_SNRS:
                ck = f"EOG+EMG_{snr:.1f}dB"
                xn = (raw + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr, raw)).astype(np.float32)
                noisy_cache[ck] = (xn, _eval_deap(xn))

            rf_idx = np.linspace(0, len(clean) - 1, 12, dtype=int)
            for mname, den in pending.items():
                t_lat = time.time()
                zc = den(clean, sfreq=128.0, channel_names=channels, task="emotion")
                lat_ms = (time.time() - t_lat) / max(1, len(clean)) * 1000.0
                st: Dict[str, object] = {
                    "schema_version": "mtb-eeg-phase5-deap-v1",
                    "status": "running",
                    "method": mname,
                    "subject": f"sub{sub:02d}",
                    "cv_fold": fold_idx,
                    "latency_ms_per_trial": round(lat_ms, 3),
                    "clean": clean_scores,
                    "clean_preservation": _eval_deap(zc),
                    "clean_signal": _pack_rf(clean[rf_idx], zc[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for art in ARTIFACTS:
                    for snr in CORE_SNRS:
                        ck = f"{art}_{snr:.1f}dB"
                        xn, n_sc = noisy_cache[ck]
                        zd = den(xn, sfreq=128.0, channel_names=channels, task="emotion")
                        st["conditions"][ck] = {
                            "noisy": n_sc,
                            "denoised": _eval_deap(zd),
                            "rf": _pack_rf(xn[rf_idx], zd[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                        }
                for snr in CORE_SNRS:
                    ck = f"EOG+EMG_{snr:.1f}dB"
                    xn, n_sc = noisy_cache[ck]
                    zd = den(xn, sfreq=128.0, channel_names=channels, task="emotion")
                    st["composite"][ck] = {
                        "noisy": n_sc,
                        "denoised": _eval_deap(zd),
                        "rf": _pack_rf(xn[rf_idx], zd[rf_idx], clean[rf_idx], 128.0, DEFAULT_BANDS),
                    }
                st["status"] = "complete"
                atomic_write_json(out_root / mname / f"sub{sub:02d}.json", st)
                print(f"[Phase5 DEAP GPU{args.gpu}] {mname} sub{sub:02d} (fold{fold_idx}) lat={lat_ms:.1f}ms t={time.time()-t0:.1f}s", flush=True)

            loaded_arms.clear()
            noisy_cache.clear()
            torch.cuda.empty_cache()


# ==============================================================================
# MODE 5 & 6: Official EEGdenoiseNet Zero-Shot BandRouteNet (Arm B)
# ==============================================================================


def run_eegdn_train(args, device: str) -> None:
    """Train official BandRouteNet_EEGDN_Oracle per artifact on EEGdenoiseNet + train-partition artifacts."""
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from utils.noise_injector_v2 import NoiseInjectorV2

    ns_dir = root / "denoisers" / "noise_source"
    eeg_all = np.load(ns_dir / "EEG_all_epochs.npy", allow_pickle=False).astype(np.float32)  # (4514, 512)
    # Match TriX-EEG 80% train split
    n_train = int(0.8 * len(eeg_all))
    eeg_train = eeg_all[:n_train]
    eeg_rms = np.sqrt(np.mean(np.square(eeg_train), axis=-1)).astype(np.float32)

    inj = NoiseInjectorV2(sfreq=256.0, seed=42, artifact_partition="train", channel_names=["Cz"])
    ckpt_dir = args.out_dir / "eegdenoisenet_oracle" / "ckpts"

    for art in ARTIFACTS:
        cp = ckpt_dir / f"{art}.pt"
        if cp.is_file():
            print(f"[EEGDN Train] skip existing {cp}", flush=True)
            continue
        raw_art = inj._preprocess_noise(inj._noise_cache[art].astype(np.float32), art)
        art_rms = np.sqrt(np.mean(np.square(raw_art), axis=-1)).astype(np.float32)
        rng = np.random.RandomState(42 + ARTIFACTS.index(art))

        def _sample_eegdn(bs: int, _art=raw_art, _arms=art_rms, _rng=rng) -> Tuple[np.ndarray, np.ndarray]:
            c_b = np.empty((bs, 1, 512), dtype=np.float32)
            n_b = np.empty((bs, 1, 512), dtype=np.float32)
            for i in range(bs):
                ei = _rng.randint(len(eeg_train))
                ai = _rng.randint(len(_art))
                cw = eeg_train[ei]
                seg = _art[ai]
                if len(seg) >= 512:
                    st = _rng.randint(0, len(seg) - 512 + 1)
                    aw = seg[st : st + 512]
                else:
                    aw = np.tile(seg, int(np.ceil(512 / len(seg))))[:512]
                snr_db = float(_rng.uniform(-7.0, 2.0))  # exact TriX-EEG [-7, +2 dB] range
                scale = (max(float(eeg_rms[ei]), 1e-6) / max(float(_arms[ai]), 1e-8)) * (10.0 ** (-0.05 * snr_db))
                nw = cw + aw * scale
                std = float(np.std(nw))
                if std < 1e-8:
                    std = 1.0
                c_b[i, 0] = cw / std
                n_b[i, 0] = nw / std
            return c_b, n_b

        model, stats = _train_bandroutenet_1d(
            _sample_eegdn, fs=256.0, signal_length=512, steps=args.eegdn_steps, batch_size=64,
            device=device, lr=1e-3, weight_decay=1e-4, seed=42 + ARTIFACTS.index(art), tag=f"BRN-EEGDN-{art}",
        )
        den = BandRouteNetDenoiser(
            model, name=f"BandRouteNet_EEGDN_{art}", device=device, window_size=512, hop_size=256, norm_mode="per_channel", passband_hz=None,
        )
        den.save_checkpoint(cp, extra_meta={"artifact": art, **stats})


def run_eegdn_eval(args, device: str) -> None:
    """Zero-shot evaluation of official EEGdenoiseNet-trained BandRouteNet_EEGDN_Oracle across 4 tasks."""
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    ckpt_dir = args.out_dir / "eegdenoisenet_oracle" / "ckpts"
    dens = {
        art: BandRouteNetDenoiser.from_checkpoint(ckpt_dir / f"{art}.pt", device=device, name=f"BandRouteNet_EEGDN_{art}")
        for art in ARTIFACTS
    }
    tasks = [t.strip() for t in args.eegdn_tasks.split(",") if t.strip()]
    out_base = args.out_dir / "eegdenoisenet_oracle"

    if "mi" in tasks:
        import run_mi_v2_artifact_eval as R
        for subj in [f"A{i:02d}" for i in range(1, 10)]:
            out_path = out_base / "mi_bci" / f"{subj}.json"
            if is_shard_complete(out_path):
                continue
            src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / subj
            src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = src["split_meta"]
            folder = root / meta["cache_root"] / src["split"]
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
            def _pred(arr):
                return {k: {"balanced_accuracy": float(R._predict_metrics(clf, np.asarray(arr, dtype=np.float32), y_test, device, window)["balanced_accuracy"])} for k, clf in sorted(clfs.items())}
            zc = dens["EOG"](X_test, sfreq=256.0, task="mi")
            st = {"status": "running", "method": "BandRouteNet_EEGDN_Oracle", "subject": subj, "clean": _pred(X_test), "clean_preservation": _pred(zc), "clean_signal": _pack_rf(X_test, zc, X_test, 256.0, DEFAULT_BANDS), "conditions": {}, "composite": {}}
            inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
            noises = {}
            for art in ARTIFACTS:
                noises[art] = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"]
                for snr in CORE_SNRS:
                    xn = (X_test + noises[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = dens[art](xn, sfreq=256.0, task="mi")
                    st["conditions"][f"{art}_{snr:.1f}dB"] = {"noisy": _pred(xn), "denoised": _pred(zd), "rf": _pack_rf(xn, zd, X_test, 256.0, DEFAULT_BANDS)}
            for snr in CORE_SNRS:
                xn = (X_test + make_composite_noise(noises["EOG"], noises["EMG"], snr, X_test)).astype(np.float32)
                for ckpt_art in ("EOG", "EMG"):
                    zd = dens[ckpt_art](xn, sfreq=256.0, task="mi")
                    st["composite"][f"EOG+EMG_{snr:.1f}dB_ckpt{ckpt_art}"] = {"noisy": _pred(xn), "denoised": _pred(zd), "rf": _pack_rf(xn, zd, X_test, 256.0, DEFAULT_BANDS)}
            st["status"] = "complete"
            atomic_write_json(out_path, st)
            print(f"[EEGDN Eval MI] {subj} complete", flush=True)

    if "ssvep" in tasks:
        import run_ssvep_artifact_eval as R
        for subj in list_ssvep_subjects(root, "ssvep_bench"):
            out_path = out_base / "ssvep_bench" / f"{subj}.json"
            if is_shard_complete(out_path):
                continue
            b = load_ssvep_subject_bundle(root, "ssvep_bench", subj, device=device, load_decoders=True)
            X_test, y_test, channels, freqs, sfreq, decoders = b["X_test"], b["y_test"], b["channels"], b["freqs"], b["sfreq"], b["decoders"]
            X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            zc = dens["EOG"](X_test, sfreq=sfreq, task="ssvep")
            zc_pb = apply_zero_phase_bandpass(zc, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            st = {
                "status": "running", "method": "BandRouteNet_EEGDN_Oracle", "subject": subj,
                "clean": predict_decoders(decoders, X_test, y_test, root),
                "clean_preservation": {"metrics": predict_decoders(decoders, zc, y_test, root), "harmonics": compute_harmonic_retention(zc, X_test, y_test, freqs, sfreq=sfreq), "rf_inband": _pack_rf(X_clean_pb, zc_pb, X_clean_pb, sfreq, SSVEP_HARMONIC_BANDS)},
                "broadband": {}, "inband_8_80": {},
            }
            inj = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
            for art in ARTIFACTS:
                n0 = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))["noise"]
                for mode_name in ("broadband", "inband_8_80"):
                    for snr in CORE_SNRS:
                        xn = (X_test + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32) if mode_name == "broadband" else (X_test + make_inband_scaled_noise(X_test, n0, snr, sfreq=sfreq)).astype(np.float32)
                        zd = dens[art](xn, sfreq=sfreq, task="ssvep")
                        entry = {"noisy": predict_decoders(decoders, xn, y_test, root), "denoised": predict_decoders(decoders, zd, y_test, root)}
                        if mode_name == "inband_8_80":
                            entry["rf_inband"] = _pack_rf(apply_zero_phase_bandpass(xn, sfreq, 6.0, 90.0), apply_zero_phase_bandpass(zd, sfreq, 6.0, 90.0), X_clean_pb, sfreq, SSVEP_HARMONIC_BANDS)
                        st[mode_name][f"{art}_{snr:.1f}dB"] = entry
            st["status"] = "complete"
            atomic_write_json(out_path, st)
            if subj in ("S10", "S20", "S30", "S35"):
                print(f"[EEGDN Eval SSVEP] {subj} complete", flush=True)

    if "sleep" in tasks:
        import run_sleep_artifact_eval as R
        from tasks.sleep import loader_npz as sleep_loader
        from utils.noise_injector_v2 import NoiseInjectorV2
        helpers = _load_mod("mtb_sleep_h5b", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
        eval_ds = "mass_ss3"
        ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]
        for fold in ("fold_01", "fold_02", "fold_03", "fold_04", "fold_05"):
            out_path = out_base / "sleep_mass_ss3" / f"{fold}.json"
            if is_shard_complete(out_path):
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
                        clf = R._pickle_load_cpu(cp); R._to_device(clf, device); clfs[(dec, prot)] = clf
            def _pred100(x100_2d):
                res = {}
                for (dec, prot), clf in sorted(clfs.items()):
                    pred = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids).argmax(axis=1)
                    res[f"{prot}/none/{dec}"] = {"macro_f1": float(f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0).mean())}
                return res
            def _den100(x256_3d, art):
                outs = [dens[art](x256_3d[s : s + 256], sfreq=256.0, task="sleep") for s in range(0, len(x256_3d), 256)]
                return R._to100(np.concatenate(outs, axis=0)[:, 0, :])
            rf_idx = np.linspace(0, len(clean100) - 1, min(160, len(clean100)), dtype=int)
            c100_sub = clean100[rf_idx][:, None, :]
            zc100 = _den100(clean256, "EOG")
            st = {"status": "running", "method": "BandRouteNet_EEGDN_Oracle", "fold": fold, "clean": _pred100(clean100), "clean_preservation": _pred100(zc100), "clean_signal": _pack_rf(c100_sub, zc100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS), "conditions": {}}
            seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
            inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
            for art in ARTIFACTS:
                n0 = inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))["noise"]
                for snr in CORE_SNRS:
                    x256 = (clean256 + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    x100 = R._to100(x256[:, 0, :])
                    z100 = _den100(x256, art)
                    st["conditions"][f"{art}_{snr:.1f}dB"] = {"noisy": _pred100(x100), "denoised": _pred100(z100), "rf": _pack_rf(x100[rf_idx][:, None, :], z100[rf_idx][:, None, :], c100_sub, 100.0, SLEEP_BANDS)}
            st["status"] = "complete"
            atomic_write_json(out_path, st)
            print(f"[EEGDN Eval Sleep MASS] {fold} complete", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("mi", "ssvep", "sleep", "deap", "eegdn_train", "eegdn_eval"), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--subjects", default=None)
    p.add_argument("--directions", nargs="+", default=["beta2bench", "bench2beta"])
    p.add_argument("--sleep-direction", choices=("sleepedf2mass", "mass2sleepedf"), default="sleepedf2mass")
    p.add_argument("--folds", default=None)
    p.add_argument("--deap-folds", default=None)
    p.add_argument("--deap-models", default="denoflow,bandroutenet")
    p.add_argument("--eegdn-tasks", default="mi,ssvep,sleep")
    p.add_argument("--mi-steps", type=int, default=2000)
    p.add_argument("--ssvep-steps", type=int, default=3000)
    p.add_argument("--sleep-steps", type=int, default=3500)
    p.add_argument("--deap-steps", type=int, default=2200)
    p.add_argument("--eegdn-steps", type=int, default=3000)
    p.add_argument("--spec-weight", type=float, default=0.0)
    p.add_argument("--method-name", default="BandRouteNet_TaskBlind")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase5_bandroutenet"))
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out_dir = args.out_dir.resolve()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    if args.mode == "mi":
        run_mi(args, device)
    elif args.mode == "ssvep":
        run_ssvep(args, device)
    elif args.mode == "sleep":
        run_sleep(args, device)
    elif args.mode == "deap":
        run_deap(args, device)
    elif args.mode == "eegdn_train":
        run_eegdn_train(args, device)
    else:
        run_eegdn_eval(args, device)


if __name__ == "__main__":
    main()
