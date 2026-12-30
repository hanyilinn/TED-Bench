"""Phase 4 (4-GPU): Cross-task TriX-EEG SV (DS), RF (FS/AGE/CNL/CNL_band), black-box BAC & Sanity Checks.

Runs across all 4 MTB-EEG tasks in parallel (1 task per RTX 3080 GPU):
  - GPU 0 (--task mi):      BCIC-IV-2a (9 subj) × 16 models (4 classical + 11 neural + LOSO DenoFlow_MC)
  - GPU 1 (--task ssvep):   ssvep_bench (35 subj) × 19 models (4 classical + 11 neural + V1..V4 DenoFlow)
  - GPU 2 (--task sleep):   MASS-SS3 (5 folds) + Sleep-EDF-78 (5 folds) × 19 models (incl. residual & DenoFlow_1D)
  - GPU 3 (--task emotion): DEAP (20 held-out subj) × 9 models (4 classical + 5 final12 neural) + Sanity Checks
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import importlib.util
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    DenoFlowDenoiser,
    IdentityDenoiser,
    MTBConfig,
    NEURAL_ARCHITECTURES,
    NeuralDenoiser,
    RectifiedFlowDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass
from mtb_eeg.metrics.signal import (
    DEFAULT_BANDS,
    SLEEP_BANDS,
    SSVEP_HARMONIC_BANDS,
    compute_band_artifact_consistency,
    compute_removal_faithfulness,
    compute_signal_validity,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase3"))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import (
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
)

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
CORE_NEURAL = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")
MI_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _pack_metrics(
    noisy: np.ndarray,
    denoised: np.ndarray,
    clean: np.ndarray,
    sfreq: float,
    bands: Dict[str, Tuple[float, float]],
    extra_bands: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Dict[str, float]:
    sv = compute_signal_validity(noisy, denoised, clean, sfreq=sfreq, bands=bands)
    rf = compute_removal_faithfulness(noisy, denoised, clean, sfreq=sfreq, bands=bands)
    out = {**sv, **rf}
    if extra_bands is not None:
        rf_ex = compute_removal_faithfulness(noisy, denoised, clean, sfreq=sfreq, bands=extra_bands)
        for k, v in rf_ex.items():
            if k.startswith("CNL_") or k.startswith("AGE_"):
                out[k] = v
    return out


# ==============================================================================
# GPU 0: Motor Imagery (BCIC-IV-2a, 9 subjects, 16 models)
# ==============================================================================


def run_mi(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R
    from denoisers.inference import clear_cache

    cfg = MTBConfig.from_env(legacy_root=root)
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if getattr(args, "subjects", None) else [f"A{i:02d}" for i in range(1, 10)]
    out_dir = args.out_dir / "mi_bci"
    t0 = time.time()

    for idx, subj in enumerate(subjects, 1):
        out_path = out_dir / f"{subj}.json"
        if is_shard_complete(out_path):
            print(f"[MI] skip complete {subj}", flush=True)
            continue

        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / subj
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        meta = src["split_meta"]
        cache = root / meta["cache_root"]
        folder = cache / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

        X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
        X_cal = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)
        channels = list(meta.get("channels") or []) or MI_CHANNELS

        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(X_cal, sfreq=256.0, channel_names=channels)
        blind_models = [
            IdentityDenoiser(),
            BandpassNotchDenoiser(),
            WaveletBayesDenoiser(),
            asr,
        ]
        df_ckpt = Path("runs/phase3/cross_task_denoflow/mi_bci/ckpts") / f"{subj}.pt"
        if df_ckpt.is_file():
            blind_models.append(DenoFlowDenoiser.from_checkpoint(df_ckpt, device=device, name="DenoFlow_MC_ComplexSpec"))
        neural_models = [NeuralDenoiser(n, config=cfg, device=device) for n in NEURAL_ARCHITECTURES]

        state = {
            "status": "running",
            "task": "mi",
            "dataset": "mi_bci",
            "subject": subj,
            "sfreq": 256.0,
            "clean_identity": {},
            "conditions": {},
            "composite": {},
            "bac": {},
        }

        # 1. Clean identity check
        for m in blind_models:
            z = m(X_test, sfreq=256.0, channel_names=channels, task="mi")
            state["clean_identity"][m.name] = _pack_metrics(X_test, z, X_test, 256.0, DEFAULT_BANDS)
        for m in neural_models:
            per_art = []
            for art in ("EOG", "EMG"):
                z = m(X_test, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                per_art.append(_pack_metrics(X_test, z, X_test, 256.0, DEFAULT_BANDS))
            clear_cache()
            state["clean_identity"][m.name] = {k: float(np.nanmean([d[k] for d in per_art])) for k in per_art[0]}

        # 2. Artifacts x Core-3-SNR + BAC on 0 dB (32 stratified trials)
        injector = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db: Dict[str, np.ndarray] = {}
        bac_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)

        for art in ARTIFACTS:
            inj = injector.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))
            noises_0db[art] = inj["noise"]

            for snr in CORE_SNRS:
                ck = f"{art}_{snr:.1f}dB"
                x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                cell = {}
                for m in blind_models:
                    z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                    cell[m.name] = _pack_metrics(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
                for m in neural_models:
                    z = m(x_noisy, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                    cell[m.name] = _pack_metrics(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
                state["conditions"][ck] = cell

            # Black-box BAC at 0 dB for all models
            x0_sub = (X_test[bac_idx] + noises_0db[art][bac_idx]).astype(np.float32)
            c0_sub = X_test[bac_idx]
            bac_cell = {}
            for m in blind_models:
                bac_cell[m.name] = compute_band_artifact_consistency(
                    lambda inp, _m=m: inp if _m.name == "Identity" else _m(inp, sfreq=256.0, channel_names=channels, task="mi"),
                    x0_sub, c0_sub, sfreq=256.0, bands=DEFAULT_BANDS,
                )
            for m in neural_models:
                if m.name in CORE_NEURAL or m.name in ("GCTNet", "FCNN"):
                    bac_cell[m.name] = compute_band_artifact_consistency(
                        lambda inp, _m=m, _a=art: _m(inp, sfreq=256.0, artifact_type=_a, channel_names=channels, task="mi"),
                        x0_sub, c0_sub, sfreq=256.0, bands=DEFAULT_BANDS,
                    )
            state["bac"][art] = bac_cell
            clear_cache()

        # 3. Composite EOG+EMG (-5, 0, +5 dB)
        for snr in CORE_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            x_noisy = (X_test + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr, X_test)).astype(np.float32)
            cell = {}
            for m in blind_models:
                z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                cell[m.name] = _pack_metrics(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
            for m in neural_models:
                if m.name in CORE_NEURAL:
                    for ckpt_art in ("EOG", "EMG"):
                        z = m(x_noisy, sfreq=256.0, artifact_type=ckpt_art, channel_names=channels, task="mi")
                        cell[f"{m.name}_ckpt{ckpt_art}"] = _pack_metrics(x_noisy, z, X_test, 256.0, DEFAULT_BANDS)
            state["composite"][ck] = cell
        clear_cache()

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[MI GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# GPU 1: SSVEP (ssvep_bench, 35 subjects, 19 models incl. V1..V4 DenoFlow)
# ==============================================================================


def run_ssvep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R
    from denoisers.inference import clear_cache

    cfg = MTBConfig.from_env(legacy_root=root)
    subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if getattr(args, "subjects", None) else list_ssvep_subjects(root, "ssvep_bench")
    out_dir = args.out_dir / "ssvep_bench"
    t0 = time.time()

    df_variants = []
    for vname in ("V1_SingleCh_PB_MSE", "V2_DenoFlow_MC_Flow", "V3_DenoFlow_MC_ComplexSpec", "V4_DenoFlow_MC_CLS"):
        cp = Path("runs/phase3/ssvep_denoflow_cross/beta2bench") / vname / "model.pt"
        if cp.is_file():
            df_variants.append(DenoFlowDenoiser.from_checkpoint(cp, device=device, name=vname))
    neural_models = [NeuralDenoiser(n, config=cfg, device=device) for n in NEURAL_ARCHITECTURES]

    for idx, subj in enumerate(subjects, 1):
        out_path = out_dir / f"{subj}.json"
        if is_shard_complete(out_path):
            continue
        b = load_ssvep_subject_bundle(root, "ssvep_bench", subj, load_decoders=False)
        X_test = b["X_test"]
        X_fit = b["X_fit"]
        channels = b["channels"]
        sfreq = b["sfreq"]
        X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)

        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(X_fit, sfreq=sfreq, channel_names=channels)
        blind_models = [IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser(), asr] + df_variants

        state = {
            "status": "running",
            "task": "ssvep",
            "dataset": "ssvep_bench",
            "subject": subj,
            "sfreq": sfreq,
            "clean_identity": {},
            "clean_identity_inband": {},
            "broadband": {},
            "inband_8_80": {},
            "composite": {},
            "bac": {},
        }

        def _ssvep_ref_metrics(x_in: np.ndarray, z_out: np.ndarray, is_pb: bool) -> Tuple[Dict[str, float], Dict[str, float]]:
            m_raw = _pack_metrics(x_in, z_out, X_test, sfreq, DEFAULT_BANDS, extra_bands=SSVEP_HARMONIC_BANDS)
            # In-band [6, 90 Hz] apples-to-apples view for passband-fronted SSVEP models
            x_in_pb = apply_zero_phase_bandpass(x_in, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            z_pb = z_out if is_pb else apply_zero_phase_bandpass(z_out, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            m_ib = _pack_metrics(x_in_pb, z_pb, X_clean_pb, sfreq, SSVEP_HARMONIC_BANDS)
            return m_raw, m_ib

        # 1. Clean identity
        for m in blind_models:
            z = m(X_test, sfreq=sfreq, channel_names=channels, task="ssvep")
            m_raw, m_ib = _ssvep_ref_metrics(X_test, z, is_pb=m.name.startswith("V"))
            state["clean_identity"][m.name] = m_raw
            state["clean_identity_inband"][m.name] = m_ib
        for m in neural_models:
            r_list, ib_list = [], []
            for art in ("EOG", "EMG"):
                z = m(X_test, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                mr, mib = _ssvep_ref_metrics(X_test, z, is_pb=False)
                r_list.append(mr)
                ib_list.append(mib)
            clear_cache()
            state["clean_identity"][m.name] = {k: float(np.nanmean([d[k] for d in r_list])) for k in r_list[0]}
            state["clean_identity_inband"][m.name] = {k: float(np.nanmean([d[k] for d in ib_list])) for k in ib_list[0]}

        # 2. Artifacts x Core-3-SNR (broadband & in-band)
        injector = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db: Dict[str, np.ndarray] = {}
        do_bac = (int(subj[1:]) <= 12) if (subj.startswith("S") and subj[1:].isdigit()) else (idx <= 12)  # S01..S12 x 40 trials = 480 multi-channel trials for crisp BAC

        for art in ARTIFACTS:
            inj = injector.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))
            noises_0db[art] = inj["noise"]

            for mode_name in ("broadband", "inband_8_80"):
                for snr in CORE_SNRS:
                    ck = f"{art}_{snr:.1f}dB"
                    if mode_name == "broadband":
                        x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    else:
                        x_noisy = (X_test + make_inband_scaled_noise(X_test, noises_0db[art], snr, sfreq=sfreq)).astype(np.float32)
                    cell = {}
                    for m in blind_models:
                        z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                        mr, mib = _ssvep_ref_metrics(x_noisy, z, is_pb=m.name.startswith("V"))
                        cell[m.name] = mib if mode_name == "inband_8_80" else mr
                    for m in neural_models:
                        z = m(x_noisy, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                        mr, mib = _ssvep_ref_metrics(x_noisy, z, is_pb=False)
                        cell[m.name] = mib if mode_name == "inband_8_80" else mr
                    state[mode_name][ck] = cell

            if do_bac:
                x0 = (X_test[:20] + noises_0db[art][:20]).astype(np.float32)
                c0 = X_test[:20]
                bac_cell = {}
                for m in blind_models:
                    bac_cell[m.name] = compute_band_artifact_consistency(
                        lambda inp, _m=m: inp if _m.name == "Identity" else _m(inp, sfreq=sfreq, channel_names=channels, task="ssvep"),
                        x0, c0, sfreq=sfreq, bands=DEFAULT_BANDS,
                    )
                for m in neural_models:
                    if m.name in CORE_NEURAL:
                        bac_cell[m.name] = compute_band_artifact_consistency(
                            lambda inp, _m=m, _a=art: _m(inp, sfreq=sfreq, artifact_type=_a, channel_names=channels, task="ssvep"),
                            x0, c0, sfreq=sfreq, bands=DEFAULT_BANDS,
                        )
                state["bac"][art] = bac_cell
            clear_cache()

        # 3. Composite EOG+EMG
        for snr in CORE_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            x_noisy = (X_test + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr, X_test)).astype(np.float32)
            cell = {}
            for m in blind_models:
                z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                _, mib = _ssvep_ref_metrics(x_noisy, z, is_pb=m.name.startswith("V"))
                cell[m.name] = mib
            for m in neural_models:
                if m.name in CORE_NEURAL:
                    for ckpt_art in ("EOG", "EMG"):
                        z = m(x_noisy, sfreq=sfreq, artifact_type=ckpt_art, channel_names=channels, task="ssvep")
                        _, mib = _ssvep_ref_metrics(x_noisy, z, is_pb=False)
                        cell[f"{m.name}_ckpt{ckpt_art}"] = mib
            state["composite"][ck] = cell
        clear_cache()

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        if idx % 5 == 0 or idx == len(subjects):
            print(f"[SSVEP GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# GPU 2: Sleep Staging (MASS-SS3 5 folds + Sleep-EDF-78 5 folds, 100 Hz native)
# ==============================================================================


def run_sleep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from denoisers.inference import clear_cache
    from tasks.sleep import loader_npz as sleep_loader
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_h4", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    bp = BandpassNotchDenoiser()
    wb = WaveletBayesDenoiser()
    t0 = time.time()

    for eval_ds, df_dir in (("mass_ss3", "sleepedf2mass"), ("sleepedf78", "mass2sleepedf")):
        df_ckpt = Path("runs/phase3/cross_task_denoflow/sleep") / df_dir / "model.pt"
        df_den = DenoFlowDenoiser.from_checkpoint(df_ckpt, device=device, name="DenoFlow_1D_ComplexSpec") if df_ckpt.is_file() else None
        ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]

        for fold in ("fold_01", "fold_02", "fold_03", "fold_04", "fold_05"):
            out_path = args.out_dir / f"sleep_{eval_ds}" / f"{fold}.json"
            if is_shard_complete(out_path):
                continue

            x_raw, _, _ = helpers.load_test_only(ns_ev, R._resolve_split(eval_ds, "subject_wise", fold))
            # 160 evenly-spaced 30s epochs per fold -> 800 epochs/dataset (24,000 s of sleep EEG!)
            sub_idx = np.linspace(0, len(x_raw) - 1, min(160, len(x_raw)), dtype=int)
            clean256 = R._to256(x_raw[sub_idx])[:, None, :]
            clean100 = R._to100(clean256[:, 0, :])[:, None, :]
            del x_raw

            def _run_neural(x256_3d: np.ndarray, arch: str, art: str) -> np.ndarray:
                tbs = 16 if arch in ("GCTNet", "CT_DCENet", "DuoCL", "EEGDiR", "ComplexCNN", "NovelCNN") else 64
                return denoise_overlap_add(x256_3d, arch, art, eval_ds, False, device, trial_batch_size=tbs)

            def _sleep_pack(x256_in: np.ndarray, z256_out: np.ndarray) -> Dict[str, float]:
                x100_in = R._to100(x256_in[:, 0, :])[:, None, :]
                z100_out = R._to100(z256_out[:, 0, :])[:, None, :]
                return _pack_metrics(x100_in, z100_out, clean100, sfreq=100.0, bands=SLEEP_BANDS)

            state = {
                "status": "running",
                "task": "sleep",
                "dataset": eval_ds,
                "fold": fold,
                "sfreq": 100.0,
                "clean_identity": {},
                "conditions": {},
                "composite": {},
                "bac": {},
            }

            # 1. Clean identity
            state["clean_identity"]["Identity"] = _pack_metrics(clean100, clean100, clean100, 100.0, SLEEP_BANDS)
            state["clean_identity"]["BandpassNotch"] = _pack_metrics(clean100, bp(clean100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS)
            state["clean_identity"]["WaveletBayes"] = _pack_metrics(clean100, wb(clean100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS)
            if df_den is not None:
                z_df = df_den(clean256, sfreq=256.0, task="sleep")
                state["clean_identity"][df_den.name] = _sleep_pack(clean256, z_df)

            for arch in NEURAL_ARCHITECTURES:
                g_list, r_list = [], []
                for art in ("EOG", "EMG"):
                    z256 = _run_neural(clean256, arch, art)
                    g_list.append(_sleep_pack(clean256, z256))
                    if arch in CORE_NEURAL:
                        z_res = clean256 + 0.5 * (z256 - clean256)
                        r_list.append(_sleep_pack(clean256, z_res))
                clear_cache()
                state["clean_identity"][arch] = {k: float(np.nanmean([d[k] for d in g_list])) for k in g_list[0]}
                if r_list:
                    state["clean_identity"][f"{arch}_res0.5"] = {k: float(np.nanmean([d[k] for d in r_list])) for k in r_list[0]}

            # 2. Artifacts x Core-3-SNR
            seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
            injector = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
            noises_0db: Dict[str, np.ndarray] = {}

            for art in ARTIFACTS:
                inj = injector.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))
                noises_0db[art] = inj["noise"]
                for snr in CORE_SNRS:
                    ck = f"{art}_{snr:.1f}dB"
                    x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    x100 = R._to100(x256[:, 0, :])[:, None, :]
                    cell = {
                        "Identity": _pack_metrics(x100, x100, clean100, 100.0, SLEEP_BANDS),
                        "BandpassNotch": _pack_metrics(x100, bp(x100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS),
                        "WaveletBayes": _pack_metrics(x100, wb(x100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS),
                    }
                    if df_den is not None:
                        cell[df_den.name] = _sleep_pack(x256, df_den(x256, sfreq=256.0, task="sleep"))
                    for arch in NEURAL_ARCHITECTURES:
                        z256 = _run_neural(x256, arch, art)
                        cell[arch] = _sleep_pack(x256, z256)
                        if arch in CORE_NEURAL:
                            cell[f"{arch}_res0.5"] = _sleep_pack(x256, clean256 + 0.5 * (z256 - clean256))
                    state["conditions"][ck] = cell

                # Black-box BAC on 24 epochs at 0 dB (256 Hz domain for neural/DenoFlow, 100 Hz for classical)
                x0_256 = (clean256[:24] + noises_0db[art][:24]).astype(np.float32)
                c0_256 = clean256[:24]
                x0_100 = R._to100(x0_256[:, 0, :])[:, None, :]
                c0_100 = clean100[:24]
                bac_cell = {
                    "BandpassNotch": compute_band_artifact_consistency(lambda inp: bp(inp, sfreq=100.0, task="sleep"), x0_100, c0_100, sfreq=100.0, bands=SLEEP_BANDS),
                    "WaveletBayes": compute_band_artifact_consistency(lambda inp: wb(inp, sfreq=100.0, task="sleep"), x0_100, c0_100, sfreq=100.0, bands=SLEEP_BANDS),
                }
                if df_den is not None:
                    bac_cell[df_den.name] = compute_band_artifact_consistency(
                        lambda inp: df_den(inp, sfreq=256.0, task="sleep"), x0_256, c0_256, sfreq=256.0, bands=SLEEP_BANDS
                    )
                for arch in CORE_NEURAL:
                    bac_cell[arch] = compute_band_artifact_consistency(
                        lambda inp, _ar=arch, _a=art: _run_neural(inp, _ar, _a), x0_256, c0_256, sfreq=256.0, bands=SLEEP_BANDS
                    )
                state["bac"][art] = bac_cell
                clear_cache()

            # 3. Composite EOG+EMG
            for snr in CORE_SNRS:
                ck = f"EOG+EMG_{snr:.1f}dB"
                x256 = (clean256 + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr, clean256)).astype(np.float32)
                x100 = R._to100(x256[:, 0, :])[:, None, :]
                cell = {
                    "Identity": _pack_metrics(x100, x100, clean100, 100.0, SLEEP_BANDS),
                    "BandpassNotch": _pack_metrics(x100, bp(x100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS),
                    "WaveletBayes": _pack_metrics(x100, wb(x100, sfreq=100.0, task="sleep"), clean100, 100.0, SLEEP_BANDS),
                }
                if df_den is not None:
                    cell[df_den.name] = _sleep_pack(x256, df_den(x256, sfreq=256.0, task="sleep"))
                for arch in CORE_NEURAL:
                    for ckpt_art in ("EOG", "EMG"):
                        z256 = _run_neural(x256, arch, ckpt_art)
                        cell[f"{arch}_ckpt{ckpt_art}"] = _sleep_pack(x256, z256)
                state["composite"][ck] = cell
            clear_cache()

            state["status"] = "complete"
            atomic_write_json(out_path, state)
            print(f"[Sleep GPU{args.gpu}] {eval_ds}/{fold} elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# GPU 3: Emotion (DEAP, 20 subjects) + Controlled Metric Sanity Checks
# ==============================================================================


def run_sanity_checks(args, device: str) -> None:
    """TriX-EEG Fig. 10 / Table XI, XIII, XV controlled sanity checks on MI A01 & SSVEP S01."""
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R_mi
    from denoisers.inference import clear_cache

    out_path = args.out_dir / "sanity_checks.json"
    if is_shard_complete(out_path):
        return

    cfg = MTBConfig.from_env(legacy_root=root)
    src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / "A01"
    src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = src["split_meta"]
    folder = root / meta["cache_root"] / src["split"]
    cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    X_clean = np.asarray(R_mi.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)[:40]
    channels = list(meta.get("channels") or []) or MI_CHANNELS

    inj = R_mi.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
    noises = {}
    for art in ("EOG", "EMG", "motion"):
        noises[art] = inj.inject_dB(X_clean, art, snr_db=[0.0], seed=R_mi._stable_seed(meta["fold_seed"], "test", art))["noise"]

    trained_df = DenoFlowDenoiser.from_checkpoint(
        Path("runs/phase3/cross_task_denoflow/mi_bci/ckpts/A01.pt"), device=device, name="DenoFlow_Trained"
    )
    # Untrained random DenoFlow (randomize final_conv too so it's genuinely random, not identity-init)
    torch.manual_seed(999)
    rand_model = RectifiedFlowDenoiser(
        n_channels=22, window_size=256, steps=4, pre_channels=12, base_channels=48,
        temporal_kernel=16, temporal_layers=2, num_transformer_layers=3, nhead=8, dim_feedforward=384, dropout=0.0
    ).to(device)
    torch.nn.init.normal_(rand_model.net.final_conv.weight, mean=0.0, std=0.2)
    rand_df = DenoFlowDenoiser(rand_model, name="DenoFlow_Untrained", device=device, passband_hz=(0.5, 45.0))
    eegdnet = NeuralDenoiser("EEGDnet", config=cfg, device=device)

    sanity: Dict[str, object] = {"status": "running", "untrained_vs_trained": {}, "wrong_artifact_check": {}, "bac_sign_flip_proof": {}}

    for art in ("EOG", "EMG", "motion"):
        x_noisy = (X_clean + noises[art]).astype(np.float32)
        z_tr = trained_df(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
        z_un = rand_df(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
        z_eg = eegdnet(x_noisy, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")

        m_tr = _pack_metrics(x_noisy, z_tr, X_clean, 256.0, DEFAULT_BANDS)
        m_un = _pack_metrics(x_noisy, z_un, X_clean, 256.0, DEFAULT_BANDS)
        m_eg = _pack_metrics(x_noisy, z_eg, X_clean, 256.0, DEFAULT_BANDS)

        b_tr = compute_band_artifact_consistency(lambda inp: trained_df(inp, sfreq=256.0, channel_names=channels, task="mi"), x_noisy[:20], X_clean[:20], 256.0, DEFAULT_BANDS)
        b_un = compute_band_artifact_consistency(lambda inp: rand_df(inp, sfreq=256.0, channel_names=channels, task="mi"), x_noisy[:20], X_clean[:20], 256.0, DEFAULT_BANDS)
        b_eg = compute_band_artifact_consistency(lambda inp, _a=art: eegdnet(inp, sfreq=256.0, artifact_type=_a, channel_names=channels, task="mi"), x_noisy[:20], X_clean[:20], 256.0, DEFAULT_BANDS)

        sanity["untrained_vs_trained"][art] = {
            "DenoFlow_Trained": {**m_tr, **b_tr},
            "DenoFlow_Untrained": {**m_un, **b_un},
            "EEGDnet_Trained": {**m_eg, **b_eg},
        }

        # Wrong-artifact RMS-matched pairing check (TriX-EEG Table XIII)
        other_art = "EMG" if art == "EOG" else "EOG"
        wrong_a = noises[other_art]
        # Scale wrong_a to match exact RMS of true artifact per trace
        rms_true = np.sqrt(np.mean(noises[art] ** 2, axis=-1, keepdims=True))
        rms_wrong = np.sqrt(np.mean(wrong_a ** 2, axis=-1, keepdims=True)) + 1e-10
        wrong_a_matched = wrong_a * (rms_true / rms_wrong)
        # Fake clean = x_noisy - wrong_a_matched so a_ref = wrong_a_matched
        fake_clean = (x_noisy - wrong_a_matched).astype(np.float32)
        sanity["wrong_artifact_check"][art] = {
            "DenoFlow_true_ref": compute_removal_faithfulness(x_noisy, z_tr, X_clean, 256.0, DEFAULT_BANDS),
            "DenoFlow_wrong_rms_matched": compute_removal_faithfulness(x_noisy, z_tr, fake_clean, 256.0, DEFAULT_BANDS),
            "EEGDnet_true_ref": compute_removal_faithfulness(x_noisy, z_eg, X_clean, 256.0, DEFAULT_BANDS),
            "EEGDnet_wrong_rms_matched": compute_removal_faithfulness(x_noisy, z_eg, fake_clean, 256.0, DEFAULT_BANDS),
        }

    # BAC sign-flip proof on real EOG-contaminated MI EEG: ideal low-band remover vs Identity
    x_eog = (X_clean[:20] + noises["EOG"][:20]).astype(np.float32)
    c_eog = X_clean[:20]
    hp4_fn = lambda inp: apply_zero_phase_bandpass(inp, sfreq=256.0, low_hz=4.0, high_hz=100.0, order=4)
    sanity["bac_sign_flip_proof"] = {
        "Identity": compute_band_artifact_consistency(lambda inp: inp, x_eog, c_eog, 256.0, DEFAULT_BANDS),
        "Highpass4Hz_IdealEOGBand": compute_band_artifact_consistency(hp4_fn, x_eog, c_eog, 256.0, DEFAULT_BANDS),
        "BandpassNotch": compute_band_artifact_consistency(lambda inp: BandpassNotchDenoiser()(inp, sfreq=256.0, task="mi"), x_eog, c_eog, 256.0, DEFAULT_BANDS),
        "DenoFlow_MC_ComplexSpec": compute_band_artifact_consistency(lambda inp: trained_df(inp, sfreq=256.0, channel_names=channels, task="mi"), x_eog, c_eog, 256.0, DEFAULT_BANDS),
        "EEGDnet_EOG": compute_band_artifact_consistency(lambda inp: eegdnet(inp, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi"), x_eog, c_eog, 256.0, DEFAULT_BANDS),
    }
    clear_cache()

    sanity["status"] = "complete"
    atomic_write_json(out_path, sanity)
    print(f"[Sanity Checks GPU{args.gpu}] complete!", flush=True)


def run_emotion(args, device: str) -> None:
    run_sanity_checks(args, device)

    root = args.legacy_root.resolve()
    exp = paths().cache_root / "deap"
    bv1 = runtime_root()
    for pth in (str(bv1), str(root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)

    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import runtime
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    import denoisers.inference_finetuned as ft

    dr = deap_context()
    base, source, _ = runtime(dr, str(args.gpu))  # note: chdirs into legacy root!
    ft_dir_old = root / "experiments" / "emotion_deap_v3_confirmation_20260926" / "checkpoints"
    ft_dir_new = root / "experiments" / "emotion_deap_rescnn_ct_exploratory_20260927" / "checkpoints"

    subjects = sorted(int(k) for k in dr["subjects"].keys())
    out_dir = args.out_dir.resolve() / "emotion_deap"
    t0 = time.time()

    for idx, sub in enumerate(subjects, 1):
        out_path = out_dir / f"sub{sub:02d}.json"
        if is_shard_complete(out_path):
            continue

        oldcache = exp / "cache" / f"sub{sub:02d}"
        clean_all = np.load(oldcache / "clean.npy", allow_pickle=False)
        v_raw, _ = base.load_subject(source, "V", sub)
        raw_all = base.segments_to_continuous(v_raw)
        channels = list(base.CHANNELS)

        # Subsample 12 evenly-spaced 60s trials (12 x 28 x 7680 = 2.58M samples/subject -> crisp & fast)
        sub_idx = np.linspace(0, len(clean_all) - 1, 12, dtype=int)
        clean = np.asarray(clean_all[sub_idx], dtype=np.float32)
        raw = np.asarray(raw_all[sub_idx], dtype=np.float32)

        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(clean[:6], sfreq=128.0, channel_names=channels)
        blind_models = [IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser(), asr]

        def _deap_neural(data: np.ndarray, arch: str, art: str) -> np.ndarray:
            ft._FINETUNED_DIR = ft_dir_new if arch in ("ResCNN", "CT_DCENet") else ft_dir_old
            wb = 16 if arch == "CT_DCENet" else 128
            return denoise_overlap_add(
                data, arch, art, task_name="final12", use_finetuned=True, device=device,
                window_size=512, hop_size=256, trial_batch_size=4, window_batch=wb,
            )

        state = {
            "status": "running",
            "task": "emotion",
            "dataset": "deap",
            "subject": f"sub{sub:02d}",
            "sfreq": 128.0,
            "clean_identity": {},
            "conditions": {},
            "composite": {},
            "bac": {},
        }

        # 1. Clean identity
        for m in blind_models:
            z = clean if m.name == "Identity" else m(clean, sfreq=128.0, channel_names=channels, task="emotion")
            state["clean_identity"][m.name] = _pack_metrics(clean, z, clean, 128.0, DEFAULT_BANDS)
        for arch in CORE_NEURAL:
            r_list = [_pack_metrics(clean, _deap_neural(clean, arch, art), clean, 128.0, DEFAULT_BANDS) for art in ("EOG", "EMG")]
            ft.clear_ft_cache()
            state["clean_identity"][arch] = {k: float(np.nanmean([d[k] for d in r_list])) for k in r_list[0]}

        # 2. Artifacts x Core-3-SNR
        injector = NoiseInjectorV2(
            sfreq=128.0,
            seed=base.stable_seed(20260926, "v2_test_injector", sub),
            noise_dir=Path(dr["noise_root"]),
            artifact_partition="test",
            split_seed=1,
            channel_names=channels,
        )
        noises_0db: Dict[str, np.ndarray] = {}
        do_bac = (idx <= 8)

        for art in ARTIFACTS:
            inj = injector.inject_dB(raw, art, snr_db=[0.0], seed=base.stable_seed(20260926, sub, art))
            noises_0db[art] = inj["noise"]
            for snr in CORE_SNRS:
                ck = f"{art}_{snr:.1f}dB"
                x_noisy = (raw + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                cell = {}
                for m in blind_models:
                    z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=128.0, channel_names=channels, task="emotion")
                    cell[m.name] = _pack_metrics(x_noisy, z, clean, 128.0, DEFAULT_BANDS)
                for arch in CORE_NEURAL:
                    z = _deap_neural(x_noisy, arch, art)
                    cell[arch] = _pack_metrics(x_noisy, z, clean, 128.0, DEFAULT_BANDS)
                state["conditions"][ck] = cell

            if do_bac:
                x0 = (raw[:4] + noises_0db[art][:4]).astype(np.float32)
                c0 = clean[:4]
                bac_cell = {}
                for m in blind_models:
                    bac_cell[m.name] = compute_band_artifact_consistency(
                        lambda inp, _m=m: inp if _m.name == "Identity" else _m(inp, sfreq=128.0, channel_names=channels, task="emotion"),
                        x0, c0, sfreq=128.0, bands=DEFAULT_BANDS,
                    )
                for arch in CORE_NEURAL:
                    bac_cell[arch] = compute_band_artifact_consistency(
                        lambda inp, _ar=arch, _a=art: _deap_neural(inp, _ar, _a),
                        x0, c0, sfreq=128.0, bands=DEFAULT_BANDS,
                    )
                state["bac"][art] = bac_cell
            ft.clear_ft_cache()

        # 3. Composite EOG+EMG
        for snr in CORE_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            x_noisy = (raw + make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr, raw)).astype(np.float32)
            cell = {}
            for m in blind_models:
                z = x_noisy if m.name == "Identity" else m(x_noisy, sfreq=128.0, channel_names=channels, task="emotion")
                cell[m.name] = _pack_metrics(x_noisy, z, clean, 128.0, DEFAULT_BANDS)
            for arch in CORE_NEURAL:
                for ckpt_art in ("EOG", "EMG"):
                    z = _deap_neural(x_noisy, arch, ckpt_art)
                    cell[f"{arch}_ckpt{ckpt_art}"] = _pack_metrics(x_noisy, z, clean, 128.0, DEFAULT_BANDS)
            state["composite"][ck] = cell
        ft.clear_ft_cache()

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Emotion GPU{args.gpu}] {idx}/{len(subjects)} (sub{sub:02d}) elapsed={time.time()-t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("mi", "ssvep", "sleep", "emotion"), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--subjects", default=None, help="Optional comma-separated subject subset (e.g. A09,A08)")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase4_trix_audit"))
    args = p.parse_args()

    torch.set_num_threads(2)
    args.out_dir = args.out_dir.resolve()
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
