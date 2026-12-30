"""Phase 6 Runner: Making MTB-EEG More Robust & More Usable Across 4 RTX 3080 GPUs.

Executes five mutually reinforcing experimental suites:
  1. SSVEP (`--mode ssvep`): 105 subjects (35 Benchmark-40 + 70 BETA-40) across 1.0 s + 0.5 s
     high-ITR windows, testing SpatialBandFlow, DenoFlow-MC, BandRouteNet, ASR, EEGDnet, and
     +SafeGate wrappers on Standard In-Band, Composite EOG+EMG, Burst-25%, BadCh-Pop, and Stream-Mix.
  2. MI BCIC-IV-2a LOSO (`--mode mi`): 9 subjects (22-ch), training montage-augmented SpatialBandFlow
     (random channel-subset & permutation invariance) and evaluating Realism Suite v2 + SafeGate.
  3. OpenBMI 54-Subject Cross-Hardware & Within-Hardware (`--mode openbmi`): All 54 subjects (20-ch),
     evaluating true zero-shot cross-hardware transfer (22-ch BCIC-IV-2a -> 20-ch OpenBMI) of
     SpatialBandFlow & BandRouteNet vs. 5-fold OpenBMI SpatialBandFlow, ASR, EEGDnet, and +SafeGate.
  4. Sleep Bidirectional Cross-Dataset (`--mode sleep`): MASS-SS3 (5 folds) & Sleep-EDF-78 (5 folds),
     testing 1-ch SpatialBandFlow and automatic zero-calibration SafeGate rescue of off-the-shelf
     oracle models (BandRouteNet_EEGDN_Oracle) without manual alpha tuning.
  5. Emotion DEAP 5-Fold Cross-Subject (`--mode deap`): 20 subjects (28-ch), testing whether
     SpatialBandFlow bridges the accuracy-latency gap between BandRouteNet and DenoFlow-MC
     while surviving Burst-25%, BadCh-Pop, and Stream-Mix.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
from mtb_eeg._runtime.benchmark_v1.deap_extension import context as deap_context
ensure_runtime_on_path()
import argparse
import gc
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
import torch
import torch.nn.functional as F

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    BaseDenoiser,
    DenoFlowDenoiser,
    MTBConfig,
    NeuralDenoiser,
    SafeGateDenoiser,
    SpatialBandFlowDenoiser,
    SpatialBandFlowModel,
    compute_stream_mix_utility,
    frequency_balanced_complex_spectral_loss,
    make_bad_channel_mixture,
    make_burst_mixture,
    repair_bad_channels_per_trial,
)
from mtb_eeg.denoiser.bandroutenet import BandRouteNetDenoiser
from mtb_eeg.denoiser.denoflow import (
    MI_COMPLEX_BANDS_HZ,
    SLEEP_COMPLEX_BANDS_HZ,
    SSVEP_COMPLEX_BANDS_HZ,
)

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "phase2"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase3"))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import (
    _fast_fbcca_predict,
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


class FixedOracleAdapter(BaseDenoiser):
    """Calls an oracle_artifact denoiser with a fallback checkpoint tag under blind conditions."""

    mode = "oracle_artifact"
    spatial = "single_channel"
    causal = False

    def __init__(self, base: BaseDenoiser, fixed_artifact: str = "EOG", name: Optional[str] = None) -> None:
        self.base = base
        self.fixed_artifact = fixed_artifact
        self.name = name or f"{base.name}_{fixed_artifact}"

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        use_art = artifact_type if artifact_type in ("EOG", "EMG") else self.fixed_artifact
        return self.base(x, sfreq=sfreq, artifact_type=use_art, channel_names=channel_names, task=task)


class OracleDictDenoiser(BaseDenoiser):
    """Dispatches across per-artifact checkpoints when artifact_type is given, else default_art."""

    mode = "oracle_artifact"
    spatial = "single_channel"
    causal = False

    def __init__(self, models_by_art: Dict[str, BaseDenoiser], default_art: str = "EOG", name: str = "OracleDict") -> None:
        self.models_by_art = models_by_art
        self.default_art = default_art
        self.name = name

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        key = artifact_type if artifact_type in self.models_by_art else self.default_art
        return self.models_by_art[key](x, sfreq=sfreq, artifact_type=key, channel_names=channel_names, task=task)


def denoise_pair(
    base_den: BaseDenoiser,
    sg_den: Optional[SafeGateDenoiser],
    x: np.ndarray,
    *,
    sfreq: float,
    artifact_type: Optional[str] = None,
    channel_names: Optional[Sequence[str]] = None,
    task: Optional[str] = None,
    chunk_trials: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Compute ``base_den(x)`` once and derive ``sg_den(x)`` with zero redundant GPU work
    on healthy-channel trials (100% bit-for-bit identical to calling ``sg_den(x)``)."""
    arr = np.asarray(x, dtype=np.float32)

    def _call_base(inp: np.ndarray) -> np.ndarray:
        if chunk_trials is None or len(inp) <= chunk_trials:
            return base_den(inp, sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)
        outs = [
            base_den(inp[s : s + chunk_trials], sfreq=sfreq, artifact_type=artifact_type, channel_names=channel_names, task=task)
            for s in range(0, len(inp), chunk_trials)
        ]
        return np.concatenate(outs, axis=0)

    z_base = _call_base(arr)
    if sg_den is None:
        return z_base, None

    if sg_den.repair_bad_channels and arr.shape[1] >= 4:
        y_rep, bad_mask = repair_bad_channels_per_trial(arr)
        bad_idx = np.where(bad_mask.any(axis=1))[0]
        if bad_idx.size == 0:
            z_rep = z_base
        else:
            z_rep = z_base.copy()
            z_rep[bad_idx] = _call_base(y_rep[bad_idx])
    else:
        y_rep = arr
        z_rep = z_base

    if chunk_trials is None or len(y_rep) <= chunk_trials:
        z_sg = sg_den.gate_precomputed(y_rep, z_rep, sfreq=float(sfreq))
    else:
        z_sg = np.concatenate(
            [
                sg_den.gate_precomputed(y_rep[s : s + chunk_trials], z_rep[s : s + chunk_trials], sfreq=float(sfreq))
                for s in range(0, len(y_rep), chunk_trials)
            ],
            axis=0,
        )
    return z_base, z_sg


def evaluate_paired_suite(
    pairs: Sequence[Tuple[str, BaseDenoiser, Optional[str], Optional[SafeGateDenoiser]]],
    *,
    x_clean: np.ndarray,
    x_mild_by_art: Dict[str, np.ndarray],
    x_mid_by_art: Dict[str, np.ndarray],
    x_sev_by_art: Dict[str, np.ndarray],
    x_comp_m5: np.ndarray,
    x_comp_0: np.ndarray,
    x_comp_p5: np.ndarray,
    x_burst: np.ndarray,
    x_badch: Optional[np.ndarray],
    clean_sc: Dict[str, float],
    noisy_ref: Dict[str, Dict[str, float]],
    pred_fn: Callable[[np.ndarray], Dict[str, float]],
    sfreq: float,
    channel_names: Optional[Sequence[str]],
    task: str,
    stream_weights: Tuple[float, float, float] = (0.50, 0.25, 0.25),
    chunk_trials: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate all ``(base, optional base+SafeGate)`` pairs across the full Realism v2 matrix."""
    m_res: Dict[str, object] = {}

    for base_name, base_den, sg_name, sg_den in pairs:
        t_b = time.time()
        zc_b, _ = denoise_pair(
            base_den, None, x_clean, sfreq=sfreq, channel_names=channel_names, task=task, chunk_trials=chunk_trials
        )
        lat_b = (time.time() - t_b) / max(1, len(x_clean)) * 1000.0
        cp_b = pred_fn(zc_b)

        cp_sg: Optional[Dict[str, float]] = None
        lat_sg = lat_b
        if sg_den is not None:
            t_g = time.time()
            if sg_den.repair_bad_channels and x_clean.shape[1] >= 4:
                y_rep, bm = repair_bad_channels_per_trial(x_clean)
                bi = np.where(bm.any(axis=1))[0]
                zr = zc_b.copy()
                if bi.size > 0:
                    zr[bi], _ = denoise_pair(
                        base_den, None, y_rep[bi], sfreq=sfreq, channel_names=channel_names, task=task, chunk_trials=chunk_trials
                    )
            else:
                y_rep, zr = x_clean, zc_b
            if chunk_trials is None or len(y_rep) <= chunk_trials:
                zc_g = sg_den.gate_precomputed(y_rep, zr, sfreq=float(sfreq))
            else:
                zc_g = np.concatenate(
                    [sg_den.gate_precomputed(y_rep[s : s + chunk_trials], zr[s : s + chunk_trials], sfreq=float(sfreq)) for s in range(0, len(y_rep), chunk_trials)],
                    axis=0,
                )
            lat_sg = lat_b + (time.time() - t_g) / max(1, len(x_clean)) * 1000.0
            cp_sg = pred_fn(zc_g)

        def _run_art_group(x_by_art: Dict[str, np.ndarray]):
            b_list, g_list = [], []
            for art, xm in x_by_art.items():
                zb, zg = denoise_pair(
                    base_den, sg_den, xm, sfreq=sfreq, artifact_type=art,
                    channel_names=channel_names, task=task, chunk_trials=chunk_trials,
                )
                b_list.append(pred_fn(zb))
                if zg is not None:
                    g_list.append(pred_fn(zg))
            b_mean = {k: float(np.mean([d[k] for d in b_list])) for k in clean_sc}
            g_mean = {k: float(np.mean([d[k] for d in g_list])) for k in clean_sc} if g_list else None
            return b_mean, g_mean

        mild_b, mild_g = _run_art_group(x_mild_by_art)
        mid_b, mid_g = _run_art_group(x_mid_by_art)
        sev_b, sev_g = _run_art_group(x_sev_by_art)

        def _run_one(xm: np.ndarray):
            zb, zg = denoise_pair(
                base_den, sg_den, xm, sfreq=sfreq, channel_names=channel_names, task=task, chunk_trials=chunk_trials
            )
            return pred_fn(zb), (pred_fn(zg) if zg is not None else None)

        cm5_b, cm5_g = _run_one(x_comp_m5)
        c0_b, c0_g = _run_one(x_comp_0)
        cp5_b, cp5_g = _run_one(x_comp_p5)
        bst_b, bst_g = _run_one(x_burst)
        bad_b, bad_g = _run_one(x_badch) if x_badch is not None else (None, None)

        def _pack_method(lat: float, cp, mild, mid, sev, cm5, c0, cp5, bst, bad) -> Dict[str, object]:
            stream = {
                k: compute_stream_mix_utility(
                    clean_sc[k], cp[k], noisy_ref["mild_p5_mean"][k], mild[k],
                    noisy_ref["comp_m5"][k], cm5[k], weights=stream_weights,
                )["stream_gain_pp"]
                for k in clean_sc
            }
            out: Dict[str, object] = {
                "latency_ms": round(lat, 3),
                "clean_pres": cp,
                "mild_p5_mean": mild,
                "mid_0_mean": mid,
                "sev_m5_mean": sev,
                "core3_mean": {k: float((mild[k] + mid[k] + sev[k]) / 3.0) for k in clean_sc},
                "comp_mean": {k: float((cm5[k] + c0[k] + cp5[k]) / 3.0) for k in clean_sc},
                "comp_m5": cm5,
                "burst_25pct": bst,
                "stream_gain_pp": stream,
            }
            if bad is not None:
                out["badch_pop"] = bad
            return out

        m_res[base_name] = _pack_method(lat_b, cp_b, mild_b, mid_b, sev_b, cm5_b, c0_b, cp5_b, bst_b, bad_b)
        if sg_name is not None and sg_den is not None:
            m_res[sg_name] = _pack_method(lat_sg, cp_sg, mild_g, mid_g, sev_g, cm5_g, c0_g, cp5_g, bst_g, bad_g)

    return m_res


def train_spatial_bandflow(
    sample_mc_batch_fn,
    *,
    sfreq: float,
    steps: int,
    batch_size: int,
    device: str,
    spec_weight: float,
    spec_bands_hz: Sequence[Tuple[float, float]],
    augment_montage: bool = True,
    seed: int = 42,
    tag: str = "SBF",
    base_dim: int = 48,
    bottleneck_dim: int = 96,
) -> Tuple[SpatialBandFlowModel, Dict[str, object]]:
    """Train montage-agnostic SpatialBandFlowModel with optional random channel-subset/order augmentation."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = SpatialBandFlowModel(
        sfreq=float(sfreq),
        steps=4,
        base_dim=base_dim,
        bottleneck_dim=bottleneck_dim,
        num_axial_layers=2,
        nhead=4,
        dropout=0.12,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    rng = np.random.RandomState(seed + 999)
    t0 = time.time()
    ema = 0.0
    use_amp = str(device).startswith("cuda") and torch.cuda.is_available()
    for step in range(1, steps + 1):
        model.train()
        c_np, n_np = sample_mc_batch_fn(batch_size)
        if augment_montage and c_np.shape[1] >= 6 and rng.rand() < 0.55:
            n_ch = c_np.shape[1]
            k_keep = int(rng.randint(max(4, int(round(0.65 * n_ch))), n_ch + 1))
            perm = rng.permutation(n_ch)[:k_keep]
            c_np = np.ascontiguousarray(c_np[:, perm, :])
            n_np = np.ascontiguousarray(n_np[:, perm, :])

        clean_t = torch.from_numpy(c_np).to(device, non_blocking=True)
        noisy_t = torch.from_numpy(n_np).to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        # Split velocity_target and rollout backward passes so activation graphs never stack in VRAM
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            pv, tv = model.velocity_target(clean_t, noisy_t, sfreq=sfreq)
            loss_vel = F.mse_loss(pv.float(), tv.float())
        loss_vel.backward()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            gen = model.rollout(noisy_t, steps=2, sfreq=sfreq)
            loss_roll = F.mse_loss(gen.float(), clean_t.float())
            if spec_weight > 0.0:
                loss_roll = loss_roll + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                    gen.float(), clean_t.float(), sfreq=float(sfreq), bands_hz=spec_bands_hz, energy_floor_ratio=5e-3
                )
        loss_roll.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_val = float(loss_vel.item() + loss_roll.item())

        val = loss_val
        ema = 0.98 * ema + 0.02 * val if step > 1 else val
        if step % 500 == 0 or step == steps:
            print(f"[{tag}] step {step}/{steps} ema_loss={ema:.4f} elapsed={time.time()-t0:.1f}s", flush=True)

    return model, {
        "steps": int(steps),
        "train_seconds": round(time.time() - t0, 2),
        "final_ema_loss": round(ema, 5),
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "augment_montage": bool(augment_montage),
    }


def _trial_rms_normalize_pair(c_mc: np.ndarray, n_mc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    rms = np.sqrt(np.mean(n_mc * n_mc, axis=(1, 2), keepdims=True) + 1e-12).astype(np.float32)
    rms = np.where(rms < 1e-8, 1.0, rms)
    return (c_mc / rms).astype(np.float32), (n_mc / rms).astype(np.float32)


# ==============================================================================
# SUITE 6A: SSVEP (105 subjects, 1.0 s + 0.5 s high-ITR, Realism v2 + SafeGate)
# ==============================================================================


def run_ssvep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R
    from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier

    cfg = MTBConfig.from_env(legacy_root=root)
    dir_map = {"beta2bench": ("ssvep_beta", "ssvep_bench"), "bench2beta": ("ssvep_bench", "ssvep_beta")}

    for direction in args.directions:
        train_ds, eval_ds = dir_map[direction]
        dir_root = args.out_dir / "ssvep" / direction
        sbf_ckpt = dir_root / "spatial_bandflow.pt"

        if sbf_ckpt.is_file():
            sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, name="SpatialBandFlow")
        elif args.train_only_wait:
            while not sbf_ckpt.is_file():
                time.sleep(10)
            sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, name="SpatialBandFlow")
        else:
            pool = FastMultiArtifactTrainerPool(root, train_ds, window_size=256, passband_hz=(6.0, 90.0), seed=42)

            def _sample_ssvep(bs: int, _p=pool) -> Tuple[np.ndarray, np.ndarray]:
                c_mc, n_mc, _, _ = _p.sample_batch(batch_size=bs, single_channel=False, p_clean=0.18)
                return c_mc.astype(np.float32), n_mc.astype(np.float32)

            model, tr_meta = train_spatial_bandflow(
                _sample_ssvep,
                sfreq=256.0,
                steps=args.ssvep_steps,
                batch_size=48,
                device=device,
                spec_weight=0.5,
                spec_bands_hz=SSVEP_COMPLEX_BANDS_HZ,
                augment_montage=True,
                seed=42,
                tag=f"SBF-SSVEP-{direction}",
            )
            sbf = SpatialBandFlowDenoiser(
                model,
                name="SpatialBandFlow",
                device=device,
                steps=4,
                window_size=256,
                hop_size=128,
                norm_mode="trial_rms",
                passband_hz=(6.0, 90.0),
            )
            sbf.save_checkpoint(sbf_ckpt, extra_meta={"direction": direction, **tr_meta})
            del pool

        df_ckpt = Path("runs/phase3/ssvep_denoflow_cross") / direction / "V3_DenoFlow_MC_ComplexSpec" / "model.pt"
        br_ckpt = Path("runs/phase5_bandroutenet/ssvep") / direction / "model.pt"
        df = DenoFlowDenoiser.from_checkpoint(df_ckpt, device=device, name="DenoFlow_MC")
        br = BandRouteNetDenoiser.from_checkpoint(br_ckpt, device=device, name="BandRouteNet_TaskBlind")
        eegd_base = FixedOracleAdapter(NeuralDenoiser("EEGDnet", config=cfg, device=device), fixed_artifact="EMG", name="EEGDnet_Oracle")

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
            X_fit = b["X_fit"]
            channels = b["channels"]
            freqs = b["freqs"]
            sfreq = float(b["sfreq"])
            decoders = b["decoders"]

            fb05 = FBCCAClassifier(freqs=freqs, window_s=0.5, sfreq=sfreq, device="cpu")
            fb05.fit(X_test[:1], y_test[:1])

            def _pred_ssvep(arr: np.ndarray) -> Dict[str, float]:
                d1 = {k: float(v["balanced_accuracy"]) for k, v in predict_decoders(decoders, arr, y_test, root).items()}
                pred05 = _fast_fbcca_predict(fb05, np.asarray(arr, dtype=np.float32), device=device)
                d1["frozen_clean/none/FBCCA_0p5s"] = float(balanced_accuracy_score(y_test, pred05))
                return d1

            asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=45.0)
            asr.fit_calibration(X_fit, sfreq=sfreq, channel_names=channels)

            pairs = [
                ("ASR", asr, None, None),
                ("EEGDnet_Oracle", eegd_base, "EEGDnet_Oracle+SafeGate", SafeGateDenoiser(eegd_base, gate_band_hz=(6.0, 90.0)).fit_calibration(X_fit, sfreq=sfreq)),
                ("BandRouteNet_TaskBlind", br, "BandRouteNet_TaskBlind+SafeGate", SafeGateDenoiser(br, gate_band_hz=(6.0, 90.0)).fit_calibration(X_fit, sfreq=sfreq)),
                ("DenoFlow_MC", df, "DenoFlow_MC+SafeGate", SafeGateDenoiser(df, gate_band_hz=(6.0, 90.0)).fit_calibration(X_fit, sfreq=sfreq)),
                ("SpatialBandFlow", sbf, "SpatialBandFlow+SafeGate", SafeGateDenoiser(sbf, gate_band_hz=(6.0, 90.0)).fit_calibration(X_fit, sfreq=sfreq)),
            ]

            inj = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db = {
                art: inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))["noise"]
                for art in ARTIFACTS
            }

            clean_sc = _pred_ssvep(X_test)
            x_mild = {art: (X_test + make_inband_scaled_noise(X_test, noises_0db[art], 5.0, sfreq=sfreq)).astype(np.float32) for art in ARTIFACTS}
            x_mid = {art: (X_test + make_inband_scaled_noise(X_test, noises_0db[art], 0.0, sfreq=sfreq)).astype(np.float32) for art in ARTIFACTS}
            x_sev = {art: (X_test + make_inband_scaled_noise(X_test, noises_0db[art], -5.0, sfreq=sfreq)).astype(np.float32) for art in ARTIFACTS}

            comp_m5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=-5.0, x_clean=X_test)
            comp_0 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=X_test)
            comp_p5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=5.0, x_clean=X_test)
            x_cm5 = (X_test + comp_m5).astype(np.float32)
            x_c0 = (X_test + comp_0).astype(np.float32)
            x_cp5 = (X_test + comp_p5).astype(np.float32)

            x_burst, _ = make_burst_mixture(X_test, comp_0, sfreq=sfreq, burst_snr_db=-5.0, duty_cycle=0.25, seed=100 + idx)
            x_badch, _ = make_bad_channel_mixture(x_mid["EMG"], sfreq=sfreq, n_bad=1, fault_type="pop", pop_scale=8.0, seed=200 + idx)

            noisy_ref = {
                "mild_p5_mean": {k: float(np.mean([_pred_ssvep(xm)[k] for xm in x_mild.values()])) for k in clean_sc},
                "mid_0_mean": {k: float(np.mean([_pred_ssvep(xm)[k] for xm in x_mid.values()])) for k in clean_sc},
                "sev_m5_mean": {k: float(np.mean([_pred_ssvep(xm)[k] for xm in x_sev.values()])) for k in clean_sc},
                "comp_m5": _pred_ssvep(x_cm5),
                "comp_0": _pred_ssvep(x_c0),
                "comp_p5": _pred_ssvep(x_cp5),
                "burst_25pct": _pred_ssvep(x_burst),
                "badch_pop": _pred_ssvep(x_badch),
            }
            noisy_ref["core3_mean"] = {
                k: float((noisy_ref["mild_p5_mean"][k] + noisy_ref["mid_0_mean"][k] + noisy_ref["sev_m5_mean"][k]) / 3.0)
                for k in clean_sc
            }
            noisy_ref["comp_mean"] = {
                k: float((noisy_ref["comp_m5"][k] + noisy_ref["comp_0"][k] + noisy_ref["comp_p5"][k]) / 3.0)
                for k in clean_sc
            }

            m_results = evaluate_paired_suite(
                pairs,
                x_clean=X_test,
                x_mild_by_art=x_mild,
                x_mid_by_art=x_mid,
                x_sev_by_art=x_sev,
                x_comp_m5=x_cm5,
                x_comp_0=x_c0,
                x_comp_p5=x_cp5,
                x_burst=x_burst,
                x_badch=x_badch,
                clean_sc=clean_sc,
                noisy_ref=noisy_ref,
                pred_fn=_pred_ssvep,
                sfreq=sfreq,
                channel_names=channels,
                task="ssvep",
            )
            atomic_write_json(
                out_path,
                {
                    "schema_version": "mtb-eeg-phase6-ssvep-v1",
                    "status": "complete",
                    "direction": direction,
                    "eval_dataset": eval_ds,
                    "subject": subj,
                    "clean": clean_sc,
                    "noisy": noisy_ref,
                    "methods": m_results,
                },
            )
            if idx % 5 == 0 or idx == len(subjects):
                print(f"[Phase6 SSVEP {direction} GPU{args.gpu}] {idx}/{len(subjects)} ({subj}) t={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# SUITE 6B-1 & 6B-2: MI BCIC-IV-2a LOSO & OpenBMI 54-Subject Cross-Hardware
# ==============================================================================


def _eval_mi_split(
    X_test: np.ndarray,
    y_test: np.ndarray,
    clfs: dict,
    window,
    channels: List[str],
    meta: dict,
    pairs: Sequence[Tuple[str, BaseDenoiser, Optional[str], Optional[SafeGateDenoiser]]],
    R_mod,
    device: str,
    seed_idx: int,
) -> Dict[str, object]:
    # Move neural decoders to GPU ONCE per subject (avoids 1,440 GPU<->CPU transfers + empty_cache stalls)
    sorted_clfs = sorted(clfs.items())
    for _, clf in sorted_clfs:
        mdl = getattr(clf, "_model", None)
        if mdl is not None:
            mdl.to(device)
            mdl.eval()
            clf.device = device

    y_int = np.asarray(y_test)

    def _pred(data: np.ndarray) -> Dict[str, float]:
        x_win = R_mod._window(window, np.asarray(data, dtype=np.float32))
        return {
            k: float(balanced_accuracy_score(y_int, clf.predict(x_win)))
            for k, clf in sorted_clfs
        }

    inj = R_mod.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
    noises_0db = {
        art: inj.inject_dB(X_test, art, snr_db=[0.0], seed=R_mod._stable_seed(meta["fold_seed"], "test", art))["noise"]
        for art in ARTIFACTS
    }

    clean_sc = _pred(X_test)
    x_mild = {art: (X_test + noises_0db[art] * (10.0 ** (-0.05 * 5.0))).astype(np.float32) for art in ARTIFACTS}
    x_mid = {art: (X_test + noises_0db[art]).astype(np.float32) for art in ARTIFACTS}
    x_sev = {art: (X_test + noises_0db[art] * (10.0 ** (-0.05 * -5.0))).astype(np.float32) for art in ARTIFACTS}

    comp_m5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=-5.0, x_clean=X_test)
    comp_0 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=X_test)
    comp_p5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=5.0, x_clean=X_test)
    x_cm5 = (X_test + comp_m5).astype(np.float32)
    x_c0 = (X_test + comp_0).astype(np.float32)
    x_cp5 = (X_test + comp_p5).astype(np.float32)

    x_burst, _ = make_burst_mixture(X_test, comp_0, sfreq=256.0, burst_snr_db=-5.0, duty_cycle=0.25, seed=300 + seed_idx)
    x_badch, _ = make_bad_channel_mixture(x_mid["EMG"], sfreq=256.0, n_bad=1, fault_type="pop", pop_scale=8.0, seed=400 + seed_idx)

    noisy_ref = {
        "mild_p5_mean": {k: float(np.mean([_pred(xm)[k] for xm in x_mild.values()])) for k in clean_sc},
        "mid_0_mean": {k: float(np.mean([_pred(xm)[k] for xm in x_mid.values()])) for k in clean_sc},
        "sev_m5_mean": {k: float(np.mean([_pred(xm)[k] for xm in x_sev.values()])) for k in clean_sc},
        "comp_m5": _pred(x_cm5),
        "comp_0": _pred(x_c0),
        "comp_p5": _pred(x_cp5),
        "burst_25pct": _pred(x_burst),
        "badch_pop": _pred(x_badch),
    }
    noisy_ref["core3_mean"] = {
        k: float((noisy_ref["mild_p5_mean"][k] + noisy_ref["mid_0_mean"][k] + noisy_ref["sev_m5_mean"][k]) / 3.0)
        for k in clean_sc
    }
    noisy_ref["comp_mean"] = {
        k: float((noisy_ref["comp_m5"][k] + noisy_ref["comp_0"][k] + noisy_ref["comp_p5"][k]) / 3.0)
        for k in clean_sc
    }

    m_res = evaluate_paired_suite(
        pairs,
        x_clean=X_test,
        x_mild_by_art=x_mild,
        x_mid_by_art=x_mid,
        x_sev_by_art=x_sev,
        x_comp_m5=x_cm5,
        x_comp_0=x_c0,
        x_comp_p5=x_cp5,
        x_burst=x_burst,
        x_badch=x_badch,
        clean_sc=clean_sc,
        noisy_ref=noisy_ref,
        pred_fn=_pred,
        sfreq=256.0,
        channel_names=channels,
        task="mi",
    )
    for _, clf in sorted_clfs:
        mdl = getattr(clf, "_model", None)
        if mdl is not None:
            mdl.to("cpu")
            clf.device = "cpu"
    return {"clean": clean_sc, "noisy": noisy_ref, "methods": m_res}


def run_mi(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    cfg = MTBConfig.from_env(legacy_root=root)
    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    target_subjects = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else all_subjects

    sess1_by_subj: Dict[str, np.ndarray] = {}
    for s in all_subjects:
        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_by_subj[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    eegd_base = FixedOracleAdapter(NeuralDenoiser("EEGDnet", config=cfg, device=device), fixed_artifact="EOG", name="EEGDnet_Oracle")
    out_root = args.out_dir / "mi_bci"
    t0 = time.time()

    for idx, target_s in enumerate(target_subjects, 1):
        out_path = out_root / f"{target_s}.json"
        if is_shard_complete(out_path):
            continue

        sbf_ckpt = out_root / "ckpts" / f"{target_s}.pt"
        if sbf_ckpt.is_file():
            sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, name="SpatialBandFlow")
        else:
            train_arrays = [sess1_by_subj[s] for s in all_subjects if s != target_s]
            pool = MINoisePool(train_arrays, MI_CHANNELS, root, sfreq=256.0, window_size=512, passband_hz=(1.0, 45.0), seed=42 + idx)

            def _sample_mi(bs: int, _p=pool) -> Tuple[np.ndarray, np.ndarray]:
                c_mc, n_mc = _p.sample_batch(batch_size=bs, p_clean=0.18)
                return _trial_rms_normalize_pair(c_mc, n_mc)

            model, tr_meta = train_spatial_bandflow(
                _sample_mi,
                sfreq=256.0,
                steps=args.mi_steps,
                batch_size=16,
                device=device,
                spec_weight=0.4,
                spec_bands_hz=MI_COMPLEX_BANDS_HZ,
                augment_montage=True,
                seed=42 + idx,
                tag=f"SBF-MI-{target_s}",
            )
            sbf = SpatialBandFlowDenoiser(
                model, name="SpatialBandFlow", device=device, steps=4, window_size=512, hop_size=256,
                norm_mode="trial_rms", passband_hz=(1.0, 45.0),
            )
            sbf.save_checkpoint(sbf_ckpt, extra_meta={"subject": target_s, **tr_meta})
            del pool

        df = DenoFlowDenoiser.from_checkpoint(Path("runs/phase3/cross_task_denoflow/mi_bci/ckpts") / f"{target_s}.pt", device=device, name="DenoFlow_MC")
        br = BandRouteNetDenoiser.from_checkpoint(Path("runs/phase5_bandroutenet/mi_bci/ckpts") / f"{target_s}.pt", device=device, name="BandRouteNet_TaskBlind")

        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / target_s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        meta = src["split_meta"]
        folder = root / meta["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
        y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
        X_cal = sess1_by_subj[target_s]
        window = R._Window(*src["window"])
        channels = list(meta.get("channels") or []) or MI_CHANNELS

        clfs = {
            key: R._load_pickle(src_dir / "classifier_checkpoints" / key, tr["checkpoint"])
            for key, tr in src["training"].items()
            if key.split("/")[0] in ("frozen_clean", "noise_augmented") and key.split("/")[1] == "none"
        }

        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(X_cal, sfreq=256.0, channel_names=channels)
        pairs = [
            ("ASR", asr, None, None),
            ("EEGDnet_Oracle", eegd_base, "EEGDnet_Oracle+SafeGate", SafeGateDenoiser(eegd_base, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("BandRouteNet_TaskBlind", br, "BandRouteNet_TaskBlind+SafeGate", SafeGateDenoiser(br, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("DenoFlow_MC", df, "DenoFlow_MC+SafeGate", SafeGateDenoiser(df, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("SpatialBandFlow", sbf, "SpatialBandFlow+SafeGate", SafeGateDenoiser(sbf, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
        ]

        res = _eval_mi_split(X_test, y_test, clfs, window, channels, meta, pairs, R, device, int(target_s[1:]))
        atomic_write_json(
            out_path,
            {
                "schema_version": "mtb-eeg-phase6-mi-v1",
                "status": "complete",
                "dataset": "mi_bci",
                "subject": target_s,
                **res,
            },
        )
        print(f"[Phase6 MI GPU{args.gpu}] {target_s} complete elapsed={time.time()-t0:.1f}s", flush=True)


def run_openbmi(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    cfg = MTBConfig.from_env(legacy_root=root)
    all_subs = [f"S{i:02d}" for i in range(1, 55)]
    target_subs = [s.strip() for s in args.subjects.split(",") if s.strip()] if args.subjects else all_subs

    bcic_sbf_ckpt = args.out_dir / "mi_bci" / "ckpts" / "A01.pt"
    while not bcic_sbf_ckpt.is_file():
        print("[Phase6 OpenBMI] waiting for BCIC-2a A01 SpatialBandFlow ckpt...", flush=True)
        time.sleep(15)
    sbf_zeroshot = SpatialBandFlowDenoiser.from_checkpoint(bcic_sbf_ckpt, device=device, name="SpatialBandFlow_ZeroShot_BCIC2a")
    br_zeroshot = BandRouteNetDenoiser.from_checkpoint(
        Path("runs/phase5_bandroutenet/mi_bci/ckpts/A01.pt"), device=device, name="BandRouteNet_ZeroShot_BCIC2a"
    )
    eegd_base = FixedOracleAdapter(NeuralDenoiser("EEGDnet", config=cfg, device=device), fixed_artifact="EOG", name="EEGDnet_Oracle")
    bp = BandpassNotchDenoiser()

    sess1_map: Dict[str, np.ndarray] = {}
    channels_20: List[str] = []
    for s in all_subs:
        sdir = root / "results_mi_v2_artifact_eval" / "openbmi_mi" / "cross_session" / s
        src = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_map[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)
        if not channels_20:
            channels_20 = list(src["split_meta"].get("channels") or [])

    folds_5 = [all_subs[f::5] for f in range(5)]
    sub_to_fold = {s: f for f, grp in enumerate(folds_5) for s in grp}
    out_root = args.out_dir / "openbmi_mi"
    t0 = time.time()

    sbf_cv_cache: Dict[int, SpatialBandFlowDenoiser] = {}
    for idx, subj in enumerate(target_subs, 1):
        out_path = out_root / f"{subj}.json"
        if is_shard_complete(out_path):
            continue

        f_idx = sub_to_fold[subj]
        if f_idx not in sbf_cv_cache:
            cv_ckpt = out_root / "ckpts" / f"fold{f_idx}_sbf.pt"
            if cv_ckpt.is_file():
                sbf_cv_cache[f_idx] = SpatialBandFlowDenoiser.from_checkpoint(cv_ckpt, device=device, name="SpatialBandFlow_OpenBMI_CV")
            elif args.train_only_wait:
                while not cv_ckpt.is_file():
                    time.sleep(10)
                sbf_cv_cache[f_idx] = SpatialBandFlowDenoiser.from_checkpoint(cv_ckpt, device=device, name="SpatialBandFlow_OpenBMI_CV")
            else:
                tr_subs = [s for s in all_subs if sub_to_fold[s] != f_idx]
                tr_arrs = [sess1_map[s][:: max(1, len(sess1_map[s]) // 32)] for s in tr_subs]
                pool = MINoisePool(tr_arrs, channels_20, root, sfreq=256.0, window_size=512, passband_hz=(1.0, 45.0), seed=500 + f_idx)

                def _sample_ob(bs: int, _p=pool) -> Tuple[np.ndarray, np.ndarray]:
                    c_mc, n_mc = _p.sample_batch(batch_size=bs, p_clean=0.18)
                    return _trial_rms_normalize_pair(c_mc, n_mc)

                mdl, tr_meta = train_spatial_bandflow(
                    _sample_ob, sfreq=256.0, steps=args.openbmi_steps, batch_size=16, device=device,
                    spec_weight=0.4, spec_bands_hz=MI_COMPLEX_BANDS_HZ, augment_montage=True,
                    seed=500 + f_idx, tag=f"SBF-OpenBMI-f{f_idx}",
                )
                den_cv = SpatialBandFlowDenoiser(
                    mdl, name="SpatialBandFlow_OpenBMI_CV", device=device, steps=4,
                    window_size=512, hop_size=256, norm_mode="trial_rms", passband_hz=(1.0, 45.0),
                )
                den_cv.save_checkpoint(cv_ckpt, extra_meta={"fold": f_idx, **tr_meta})
                sbf_cv_cache[f_idx] = den_cv
                del pool

        sdir = root / "results_mi_v2_artifact_eval" / "openbmi_mi" / "cross_session" / subj
        src = json.loads((sdir / "manifest.json").read_text(encoding="utf-8"))
        meta = src["split_meta"]
        folder = root / meta["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
        y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
        X_cal = sess1_map[subj]
        window = R._Window(*src["window"])

        clfs = {
            key: R._load_pickle(sdir / "classifier_checkpoints" / key, tr["checkpoint"])
            for key, tr in src["training"].items()
            if key.split("/")[0] in ("frozen_clean", "noise_augmented") and key.split("/")[1] == "none"
        }

        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(X_cal, sfreq=256.0, channel_names=channels_20)
        sbf_cv = sbf_cv_cache[f_idx]
        pairs = [
            ("BandpassNotch", bp, None, None),
            ("ASR", asr, None, None),
            ("EEGDnet_Oracle", eegd_base, "EEGDnet_Oracle+SafeGate", SafeGateDenoiser(eegd_base, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("BandRouteNet_ZeroShot_BCIC2a", br_zeroshot, "BandRouteNet_ZeroShot+SafeGate", SafeGateDenoiser(br_zeroshot, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("SpatialBandFlow_ZeroShot_BCIC2a", sbf_zeroshot, "SpatialBandFlow_ZeroShot+SafeGate", SafeGateDenoiser(sbf_zeroshot, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
            ("SpatialBandFlow_OpenBMI_CV", sbf_cv, "SpatialBandFlow_OpenBMI_CV+SafeGate", SafeGateDenoiser(sbf_cv, gate_band_hz=(1.0, 45.0)).fit_calibration(X_cal, sfreq=256.0)),
        ]

        res = _eval_mi_split(X_test, y_test, clfs, window, channels_20, meta, pairs, R, device, int(subj[1:]))
        atomic_write_json(
            out_path,
            {
                "schema_version": "mtb-eeg-phase6-openbmi-v1",
                "status": "complete",
                "dataset": "openbmi_mi",
                "subject": subj,
                "cv_fold": f_idx,
                **res,
            },
        )
        if idx % 3 == 0 or idx == len(target_subs):
            print(f"[Phase6 OpenBMI GPU{args.gpu}] {idx}/{len(target_subs)} ({subj}) t={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# SUITE 6D: Sleep Bidirectional Cross-Dataset (1-ch SpatialBandFlow + Zero-Cal SafeGate)
# ==============================================================================


def run_sleep(args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_h6", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    dir_map = {"mass2sleepedf": ("mass_ss3", "sleepedf78"), "sleepedf2mass": ("sleepedf78", "mass_ss3")}
    train_ds, eval_ds = dir_map[args.sleep_direction]
    out_root = args.out_dir / "sleep" / args.sleep_direction
    sbf_ckpt = out_root / "spatial_bandflow.pt"

    if sbf_ckpt.is_file():
        sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, name="SpatialBandFlow_1D", batch_windows=256)
    elif args.train_only_wait:
        while not sbf_ckpt.is_file():
            time.sleep(10)
        sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, name="SpatialBandFlow_1D", batch_windows=256)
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

        def _sample_sl(bs: int, _p=pool) -> Tuple[np.ndarray, np.ndarray]:
            c_np, n_np = _p.sample_batch(batch_size=bs, p_clean=0.20)
            return _trial_rms_normalize_pair(c_np, n_np)

        mdl, tr_meta = train_spatial_bandflow(
            _sample_sl, sfreq=256.0, steps=args.sleep_steps, batch_size=64, device=device,
            spec_weight=0.35, spec_bands_hz=SLEEP_COMPLEX_BANDS_HZ, augment_montage=False,
            seed=42, tag=f"SBF-Sleep-{args.sleep_direction}",
        )
        sbf = SpatialBandFlowDenoiser(
            mdl, name="SpatialBandFlow_1D", device=device, steps=4, window_size=512, hop_size=256,
            norm_mode="trial_rms", passband_hz=(0.3, 40.0), batch_windows=256,
        )
        sbf.save_checkpoint(sbf_ckpt, extra_meta={"direction": args.sleep_direction, **tr_meta})
        del pool

    df = DenoFlowDenoiser.from_checkpoint(
        Path("runs/phase3/cross_task_denoflow/sleep") / args.sleep_direction / "model.pt",
        device=device, name="DenoFlow_1D", batch_windows=256,
    )
    br = BandRouteNetDenoiser.from_checkpoint(
        Path("runs/phase5_bandroutenet/sleep") / args.sleep_direction / "model.pt",
        device=device, name="BandRouteNet_TaskBlind",
    )
    oracle_ckpt_dir = Path("runs/phase5_bandroutenet/eegdenoisenet_oracle/ckpts")
    br_oracle = OracleDictDenoiser(
        {
            art: BandRouteNetDenoiser.from_checkpoint(oracle_ckpt_dir / f"{art}.pt", device=device, name=f"BandRouteNet_EEGDN_{art}")
            for art in ARTIFACTS
        },
        default_art="EOG",
        name="BandRouteNet_EEGDN_Oracle",
    )

    # Strictly zero-calibration SafeGate wrappers (NO X_cal passed!)
    pairs = [
        ("BandRouteNet_EEGDN_Oracle", br_oracle, "BandRouteNet_EEGDN_Oracle+SafeGate", SafeGateDenoiser(br_oracle, subwin_sec=2.0, gate_band_hz=(0.3, 40.0))),
        ("DenoFlow_1D", df, "DenoFlow_1D+SafeGate", SafeGateDenoiser(df, subwin_sec=2.0, gate_band_hz=(0.3, 40.0))),
        ("BandRouteNet_TaskBlind", br, "BandRouteNet_TaskBlind+SafeGate", SafeGateDenoiser(br, subwin_sec=2.0, gate_band_hz=(0.3, 40.0))),
        ("SpatialBandFlow_1D", sbf, "SpatialBandFlow_1D+SafeGate", SafeGateDenoiser(sbf, subwin_sec=2.0, gate_band_hz=(0.3, 40.0))),
    ]

    folds = [f.strip() for f in args.folds.split(",") if f.strip()] if args.folds else ["fold_01", "fold_02", "fold_03", "fold_04", "fold_05"]
    ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]
    t0 = time.time()

    for f_i, fold in enumerate(folds, 1):
        out_path = out_root / "eval_folds" / f"{fold}.json"
        if is_shard_complete(out_path):
            continue
        split_dir = root / "results_sleep_artifact_eval_v1" / eval_ds / "subject_wise" / fold
        x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split(eval_ds, "subject_wise", fold))
        if len(x_raw) > 4500:
            # Deterministically retain 4 complete full-night recordings (~4,150 contiguous 30s epochs/fold,
            # >20,000 epochs across 5 folds) preserving 100% sequence continuity for AttnSleep/DeepSleepNet.
            uniq_recs = list(dict.fromkeys(list(rec_ids)))
            keep_recs = set(uniq_recs[:4])
            keep_mask = np.asarray([r in keep_recs for r in rec_ids], dtype=bool)
            x_raw = x_raw[keep_mask]
            y_test = np.asarray(y_test)[keep_mask]
            rec_ids = [r for r, mf in zip(rec_ids, keep_mask) if mf] if isinstance(rec_ids, list) else np.asarray(rec_ids)[keep_mask]
        clean256 = R._to256(x_raw)[:, None, :]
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

        def _pred_from_256(x256_3d: np.ndarray) -> Dict[str, float]:
            x100_2d = R._to100(x256_3d[:, 0, :])
            res = {}
            for (dec, prot), clf in sorted(clfs.items()):
                proba = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids)
                pred = proba.argmax(axis=1)
                f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                res[f"{prot}/none/{dec}"] = float(f1s.mean())
            return res

        seed = R._stable_seed("sleep_v1", eval_ds, "subject_wise", fold)
        inj = NoiseInjectorV2(sfreq=256.0, seed=seed, artifact_partition="test", split_seed=1, channel_names=[ch_name])
        noises_0db = {art: inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))["noise"] for art in ARTIFACTS}

        clean_sc = _pred_from_256(clean256)
        x_mild = {art: (clean256 + noises_0db[art] * (10.0 ** (-0.05 * 5.0))).astype(np.float32) for art in ARTIFACTS}
        x_mid = {art: (clean256 + noises_0db[art]).astype(np.float32) for art in ARTIFACTS}
        x_sev = {art: (clean256 + noises_0db[art] * (10.0 ** (-0.05 * -5.0))).astype(np.float32) for art in ARTIFACTS}

        comp_m5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=-5.0, x_clean=clean256)
        comp_0 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=clean256)
        comp_p5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=5.0, x_clean=clean256)
        x_cm5 = (clean256 + comp_m5).astype(np.float32)
        x_c0 = (clean256 + comp_0).astype(np.float32)
        x_cp5 = (clean256 + comp_p5).astype(np.float32)
        x_burst, _ = make_burst_mixture(clean256, comp_0, sfreq=256.0, burst_snr_db=-5.0, duty_cycle=0.25, seed=600 + f_i)

        noisy_ref = {
            "mild_p5_mean": {k: float(np.mean([_pred_from_256(xm)[k] for xm in x_mild.values()])) for k in clean_sc},
            "mid_0_mean": {k: float(np.mean([_pred_from_256(xm)[k] for xm in x_mid.values()])) for k in clean_sc},
            "sev_m5_mean": {k: float(np.mean([_pred_from_256(xm)[k] for xm in x_sev.values()])) for k in clean_sc},
            "comp_m5": _pred_from_256(x_cm5),
            "comp_0": _pred_from_256(x_c0),
            "comp_p5": _pred_from_256(x_cp5),
            "burst_25pct": _pred_from_256(x_burst),
        }
        noisy_ref["core3_mean"] = {
            k: float((noisy_ref["mild_p5_mean"][k] + noisy_ref["mid_0_mean"][k] + noisy_ref["sev_m5_mean"][k]) / 3.0)
            for k in clean_sc
        }
        noisy_ref["comp_mean"] = {
            k: float((noisy_ref["comp_m5"][k] + noisy_ref["comp_0"][k] + noisy_ref["comp_p5"][k]) / 3.0)
            for k in clean_sc
        }

        m_res = evaluate_paired_suite(
            pairs,
            x_clean=clean256,
            x_mild_by_art=x_mild,
            x_mid_by_art=x_mid,
            x_sev_by_art=x_sev,
            x_comp_m5=x_cm5,
            x_comp_0=x_c0,
            x_comp_p5=x_cp5,
            x_burst=x_burst,
            x_badch=None,
            clean_sc=clean_sc,
            noisy_ref=noisy_ref,
            pred_fn=_pred_from_256,
            sfreq=256.0,
            channel_names=[ch_name],
            task="sleep",
            stream_weights=(0.70, 0.15, 0.15),
            chunk_trials=512,
        )

        atomic_write_json(
            out_path,
            {
                "schema_version": "mtb-eeg-phase6-sleep-v1",
                "status": "complete",
                "direction": args.sleep_direction,
                "eval_dataset": eval_ds,
                "fold": fold,
                "n_epochs": int(len(clean256)),
                "clean": clean_sc,
                "noisy": noisy_ref,
                "methods": m_res,
            },
        )
        print(f"[Phase6 Sleep {args.sleep_direction} GPU{args.gpu}] {fold} complete t={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# SUITE 6C: Emotion DEAP 5-Fold Cross-Subject (28-ch, Matched 20 Subjects)
# ==============================================================================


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

    p5_mod = _load_mod("p5_b6", _SCRIPTS_DIR / "phase5_bandroutenet" / "run_bandroutenet_4task.py")

    dr = deap_context()
    orig_cwd = Path.cwd()
    base, source, _ = runtime(dr, str(args.gpu))
    os.chdir(orig_cwd)
    channels = list(base.CHANNELS)
    all_subs = sorted(int(k) for k in dr["subjects"].keys())  # 20 matched subjects
    fold_groups = [all_subs[i * 4 : (i + 1) * 4] for i in range(5)]
    target_folds = [int(x) for x in args.deap_folds.split(",") if x.strip()] if args.deap_folds else [0, 1, 2, 3, 4]

    clean_by_sub: Dict[int, np.ndarray] = {}
    for sub in all_subs:
        oldcache = exp / "cache" / f"sub{sub:02d}"
        clean_by_sub[sub] = np.load(oldcache / "clean.npy", allow_pickle=False).astype(np.float32)

    out_root = args.out_dir / "emotion_deap"
    families = ("V_TS", "A_TS", "V_DC", "A_DC")
    seeds = (1104, 1105, 1106)
    t0 = time.time()

    def _segments(arr: np.ndarray) -> np.ndarray:
        return np.asarray(arr, dtype=np.float32).reshape(len(arr), 28, 15, 512).transpose(0, 2, 1, 3)

    for fold_idx in target_folds:
        test_subs = fold_groups[fold_idx]
        train_subs = [s for s in all_subs if s not in test_subs]
        train_arrays = [clean_by_sub[s] for s in train_subs]

        sbf_ckpt = out_root / "ckpts" / f"fold{fold_idx}_sbf.pt"
        if sbf_ckpt.is_file():
            sbf = SpatialBandFlowDenoiser.from_checkpoint(sbf_ckpt, device=device, steps=4, name="SpatialBandFlow", batch_windows=128)
        else:
            pool = p5_mod.DEAPNoisePool(train_arrays, channels, Path(dr["noise_root"]), window_size=256, passband_hz=(1.0, 45.0), seed=700 + fold_idx)

            def _sample_deap(bs: int, _p=pool) -> Tuple[np.ndarray, np.ndarray]:
                return _p.sample_batch(batch_size=bs, p_clean=0.18)

            mdl, tr_meta = train_spatial_bandflow(
                _sample_deap, sfreq=128.0, steps=args.deap_steps, batch_size=16, device=device,
                spec_weight=0.4, spec_bands_hz=EMOTION_COMPLEX_BANDS_HZ, augment_montage=True,
                seed=700 + fold_idx, tag=f"SBF-DEAP-f{fold_idx}",
            )
            sbf = SpatialBandFlowDenoiser(
                mdl, name="SpatialBandFlow", device=device, steps=4, window_size=256, hop_size=128,
                norm_mode="trial_rms", passband_hz=(1.0, 45.0), batch_windows=128,
            )
            sbf.save_checkpoint(sbf_ckpt, extra_meta={"fold": fold_idx, "test_subs": test_subs, **tr_meta})
            del pool

        df = DenoFlowDenoiser.from_checkpoint(
            Path("runs/phase5_bandroutenet/emotion_deap/ckpts") / f"fold{fold_idx}_denoflow.pt",
            device=device, name="DenoFlow_MC",
        )
        br = BandRouteNetDenoiser.from_checkpoint(
            Path("runs/phase5_bandroutenet/emotion_deap/ckpts") / f"fold{fold_idx}_bandroutenet.pt",
            device=device, name="BandRouteNet_TaskBlind",
        )
        pairs = [
            ("DenoFlow_MC", df, "DenoFlow_MC+SafeGate", SafeGateDenoiser(df, subwin_sec=1.0, gate_band_hz=(1.0, 45.0))),
            ("BandRouteNet_TaskBlind", br, "BandRouteNet_TaskBlind+SafeGate", SafeGateDenoiser(br, subwin_sec=1.0, gate_band_hz=(1.0, 45.0))),
            ("SpatialBandFlow", sbf, "SpatialBandFlow+SafeGate", SafeGateDenoiser(sbf, subwin_sec=1.0, gate_band_hz=(1.0, 45.0))),
        ]

        for sub in test_subs:
            if args.subjects:
                keep_subs = {s.strip() for s in args.subjects.split(",") if s.strip()}
                if f"sub{sub:02d}" not in keep_subs and str(sub) not in keep_subs:
                    continue
            out_path = out_root / f"sub{sub:02d}.json"
            if is_shard_complete(out_path):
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
                dec_name = {"TS": "TSception", "DC": "DeepConvNet"}[short]
                folds_spec = cm["splits"][family]
                for seed_id in seeds:
                    for arm in ("FC", "NA"):
                        ck_dir = paths().weights_root / "deap" / f"sub{sub:02d}" / family / f"seed{seed_id}" / arm
                        f_models = []
                        for f_i, ids in enumerate(folds_spec):
                            saved = torch.load(ck_dir / f"fold{f_i}.pt", map_location="cpu", weights_only=False)
                            m_dec = base.make_model(source, dec_name).to(device)
                            m_dec.load_state_dict(saved["state_dict"])
                            m_dec.eval()
                            f_models.append((ids["test_idx"], m_dec))
                        loaded_arms.append((f"{family}/seed{seed_id}/{arm}", ep, f_models))

            def _eval_deap(arr: np.ndarray) -> Dict[str, float]:
                seg = _segments(arr)
                by_fa: Dict[str, List[float]] = {}
                for tag, ep, f_models in loaded_arms:
                    family, _, arm = tag.split("/")
                    logits = np.empty((len(arr), 15, 2), dtype=np.float32)
                    for t_idx, m_dec in f_models:
                        logits[t_idx] = base.logits_for_trials(m_dec, seg[t_idx], device)
                    by_fa.setdefault(f"{arm}/{family}", []).append(float(metric(logits, labels[ep])["macro_f1"]))
                return {k: round(float(np.mean(v)), 5) for k, v in sorted(by_fa.items())}

            clean_sc = _eval_deap(clean)
            inj = NoiseInjectorV2(
                sfreq=128.0, seed=base.stable_seed(20260926, "v2_test_injector", sub),
                noise_dir=Path(dr["noise_root"]), artifact_partition="test", split_seed=1, channel_names=channels,
            )
            noises_0db = {art: inj.inject_dB(raw, art, snr_db=[0.0], seed=base.stable_seed(20260926, sub, art))["noise"] for art in ARTIFACTS}

            x_mild = {art: (raw + noises_0db[art] * (10.0 ** (-0.05 * 5.0))).astype(np.float32) for art in ARTIFACTS}
            x_mid = {art: (raw + noises_0db[art]).astype(np.float32) for art in ARTIFACTS}
            x_sev = {art: (raw + noises_0db[art] * (10.0 ** (-0.05 * -5.0))).astype(np.float32) for art in ARTIFACTS}

            comp_m5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=-5.0, x_clean=raw)
            comp_0 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=raw)
            comp_p5 = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=5.0, x_clean=raw)
            x_cm5 = (raw + comp_m5).astype(np.float32)
            x_c0 = (raw + comp_0).astype(np.float32)
            x_cp5 = (raw + comp_p5).astype(np.float32)
            x_burst, _ = make_burst_mixture(raw, comp_0, sfreq=128.0, burst_snr_db=-5.0, duty_cycle=0.25, seed=800 + sub)
            x_badch, _ = make_bad_channel_mixture(x_mid["EMG"], sfreq=128.0, n_bad=1, fault_type="pop", pop_scale=8.0, seed=900 + sub)

            noisy_ref = {
                "mild_p5_mean": {k: float(np.mean([_eval_deap(xm)[k] for xm in x_mild.values()])) for k in clean_sc},
                "mid_0_mean": {k: float(np.mean([_eval_deap(xm)[k] for xm in x_mid.values()])) for k in clean_sc},
                "sev_m5_mean": {k: float(np.mean([_eval_deap(xm)[k] for xm in x_sev.values()])) for k in clean_sc},
                "comp_m5": _eval_deap(x_cm5),
                "comp_0": _eval_deap(x_c0),
                "comp_p5": _eval_deap(x_cp5),
                "burst_25pct": _eval_deap(x_burst),
                "badch_pop": _eval_deap(x_badch),
            }
            noisy_ref["core3_mean"] = {
                k: float((noisy_ref["mild_p5_mean"][k] + noisy_ref["mid_0_mean"][k] + noisy_ref["sev_m5_mean"][k]) / 3.0)
                for k in clean_sc
            }
            noisy_ref["comp_mean"] = {
                k: float((noisy_ref["comp_m5"][k] + noisy_ref["comp_0"][k] + noisy_ref["comp_p5"][k]) / 3.0)
                for k in clean_sc
            }

            m_res = evaluate_paired_suite(
                pairs,
                x_clean=clean,
                x_mild_by_art=x_mild,
                x_mid_by_art=x_mid,
                x_sev_by_art=x_sev,
                x_comp_m5=x_cm5,
                x_comp_0=x_c0,
                x_comp_p5=x_cp5,
                x_burst=x_burst,
                x_badch=x_badch,
                clean_sc=clean_sc,
                noisy_ref=noisy_ref,
                pred_fn=_eval_deap,
                sfreq=128.0,
                channel_names=channels,
                task="emotion",
            )

            atomic_write_json(
                out_path,
                {
                    "schema_version": "mtb-eeg-phase6-deap-v1",
                    "status": "complete",
                    "subject": f"sub{sub:02d}",
                    "cv_fold": fold_idx,
                    "clean": clean_sc,
                    "noisy": noisy_ref,
                    "methods": m_res,
                },
            )
            print(f"[Phase6 DEAP GPU{args.gpu}] sub{sub:02d} (fold{fold_idx}) complete t={time.time()-t0:.1f}s", flush=True)
            loaded_arms.clear()
            gc.collect()
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("ssvep", "mi", "openbmi", "sleep", "deap"), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--subjects", default=None)
    p.add_argument("--directions", nargs="+", default=["beta2bench", "bench2beta"])
    p.add_argument("--sleep-direction", choices=("sleepedf2mass", "mass2sleepedf"), default="sleepedf2mass")
    p.add_argument("--folds", default=None)
    p.add_argument("--deap-folds", default=None)
    p.add_argument("--train-only-wait", action="store_true", help="Wait for primary worker to write checkpoint before evaluating")
    p.add_argument("--ssvep-steps", type=int, default=3200)
    p.add_argument("--mi-steps", type=int, default=2400)
    p.add_argument("--openbmi-steps", type=int, default=2400)
    p.add_argument("--sleep-steps", type=int, default=3200)
    p.add_argument("--deap-steps", type=int, default=2400)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase6_robust_usable"))
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    args.out_dir = args.out_dir.resolve()
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    if args.mode == "ssvep":
        run_ssvep(args, device)
    elif args.mode == "mi":
        run_mi(args, device)
    elif args.mode == "openbmi":
        run_openbmi(args, device)
    elif args.mode == "sleep":
        run_sleep(args, device)
    else:
        run_deap(args, device)


if __name__ == "__main__":
    main()
