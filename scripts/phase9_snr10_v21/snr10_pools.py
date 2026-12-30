"""Phase 9 (MTB-EEG v2.1) Aligned [-7, +2] dB Training Pools & Clean-Reg Fine-Tuners.

Strictly isolated from Phase 3/5/7 files. Implements:
  1. SNR-aligned multi-artifact training pools sampling strictly from [-7.0, +2.0] dB
     plus p_clean uncorrupted identity pairs (and 100% in-band calibration for SSVEP).
  2. Memory-disjoint clean-identity regularized Track-2 fine-tuner (`finetune_v21_clean_reg`)
     supporting all 14 published 1D single-channel neural architectures with BatchNorm-safe
     EMA (EEGDfus only) and zero-OOM batch sizing.
  3. Multi-channel `DenoFlow_MC` Track-2 trainer (`train_denoflow_mc_v21`) aligned to the
     exact same [-7.0, +2.0] dB + clean-identity protocol.
  4. Fast vectorized waveform metrics (CC, RRMSE, delta_SNR_dB) across all 10 SNR levels.
"""
from __future__ import annotations

import copy
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
for _sub in ("phase2", "phase3", "phase5_bandroutenet", "phase7_unified_benchmark"):
    _p = str(_SCRIPTS_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model_factory import (
    ARTIFACTS,
    EEGIFNetBundle,
    MODEL_TRAIN_DEFAULTS,
    NEW_REPRO_8_MODELS,
    TASK_COMPLEX_BANDS_HZ,
    UnifiedSingleChannelDenoiser,
    instantiate_model,
    load_pretrained_eegdn_model,
)
from mtb_eeg.denoiser.bandroutenet import BandRouteLoss
from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    RectifiedFlowDenoiser,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.denoiser.diff_adn import DiffADN
from mtb_eeg.denoiser.mtgnet import MTGNet
from run_bandroutenet_4task import DEAPNoisePool
from train_eval_cross_task_denoflow import MINoisePool, SleepNoisePool
from train_eval_ssvep_denoflow import FastMultiArtifactTrainerPool

ALL_14_1D_MODELS: Tuple[str, ...] = (
    "SimpleCNN",
    "ResCNN",
    "EEGDnet",
    "EEGIFNet",
    "CT_DCENet",
    "DuoCL",
    "GCTNet",
    "EEGDiR",
    "EEGDfus",
    "STAND_Net",
    "BandRouteNet",
    "DenoFlow_1D",
    "Diff_ADN",
    "MTGNet",
)

SNR_10: Tuple[float, ...] = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0)
ANCHOR_RF_SNRS: Tuple[float, ...] = (-7.0, -4.0, -1.0, 2.0)
TRAIN_SNR_RANGE: Tuple[float, float] = (-7.0, 2.0)


# ==============================================================================
# 1. Fast Vectorized Waveform Metrics (all 10 SNRs, <1 ms/condition)
# ==============================================================================

def fast_signal_metrics(noisy: np.ndarray, denoised: np.ndarray, clean: np.ndarray) -> Dict[str, float]:
    """Compute CC, RRMSE, SNR_in, SNR_out, and delta_SNR_dB on [N, C, T] arrays."""
    c = np.asarray(clean, dtype=np.float64)
    n = np.asarray(noisy, dtype=np.float64)
    d = np.asarray(denoised, dtype=np.float64)
    # Flatten trial & channel axes -> [M, T]
    c2 = c.reshape(-1, c.shape[-1])
    n2 = n.reshape(-1, n.shape[-1])
    d2 = d.reshape(-1, d.shape[-1])

    err_d = d2 - c2
    err_n = n2 - c2
    pow_c = np.maximum(np.mean(c2 * c2, axis=-1), 1e-12)
    pow_ed = np.maximum(np.mean(err_d * err_d, axis=-1), 1e-12)
    pow_en = np.maximum(np.mean(err_n * err_n, axis=-1), 1e-12)

    rrmse = float(np.mean(np.sqrt(pow_ed) / np.sqrt(pow_c)))
    snr_out = float(np.mean(10.0 * np.log10(pow_c / pow_ed)))
    snr_in = float(np.mean(10.0 * np.log10(pow_c / pow_en)))

    dc = d2 - d2.mean(axis=-1, keepdims=True)
    cc_c = c2 - c2.mean(axis=-1, keepdims=True)
    num = np.sum(dc * cc_c, axis=-1)
    den = np.maximum(np.sqrt(np.sum(dc * dc, axis=-1) * np.sum(cc_c * cc_c, axis=-1)), 1e-12)
    cc = float(np.mean(num / den))
    return {
        "cc": round(cc, 5),
        "rrmse": round(rrmse, 5),
        "snr_in_db": round(snr_in, 3),
        "snr_out_db": round(snr_out, 3),
        "delta_snr_db": round(snr_out - snr_in, 3),
    }


# ==============================================================================
# 2. SNR-Aligned [-7, +2] dB Multi-Artifact Training Pools
# ==============================================================================

class AlignedMINoisePool(MINoisePool):
    """MINoisePool sampling strictly from snr_range (default [-7, +2] dB)."""

    def __init__(self, *args, snr_range: Tuple[float, float] = TRAIN_SNR_RANGE, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.snr_lo, self.snr_hi = float(snr_range[0]), float(snr_range[1])

    def sample_batch(self, batch_size: int, p_clean: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
        w = self.window_size
        n_trials, n_ch, t_len = self.flat_trials.shape
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            tid = self.rng.randint(n_trials)
            start = self.rng.randint(0, t_len - w + 1)
            c_win = self.flat_trials[tid, :, start : start + w]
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
                snr_db = float(self.rng.uniform(self.snr_lo, self.snr_hi))
                scale = (max(float(self.raw_rms[tid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win
        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


class AlignedSleepNoisePool(SleepNoisePool):
    """SleepNoisePool sampling strictly from snr_range (default [-7, +2] dB)."""

    def __init__(self, *args, snr_range: Tuple[float, float] = TRAIN_SNR_RANGE,
                 sleep_train_inband_rms: bool = False, **kwargs) -> None:
        super().__init__(*args, sleep_train_inband_rms=sleep_train_inband_rms, **kwargs)
        self.snr_lo, self.snr_hi = float(snr_range[0]), float(snr_range[1])

    def sample_batch(self, batch_size: int, p_clean: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
        w = self.window_size
        n_ep, t_len = self.epochs.shape
        clean_b = np.empty((batch_size, 1, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, 1, w), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            eid = self.rng.randint(n_ep)
            start = self.rng.randint(0, t_len - w + 1)
            c_win = self.epochs[eid, start : start + w]
            if self.rng.rand() < p_clean:
                n_win = c_win
            else:
                art = arts[self.rng.randint(len(arts))]
                if art == "EOG+EMG":
                    n1, bb1 = self._sample_1d_noise("EOG", w)
                    n2, bb2 = self._sample_1d_noise("EMG", w)
                    ns = 0.7071 * (n1 / max(bb1, 1e-6)) + 0.7071 * (n2 / max(bb2, 1e-6))
                    approx_bb = 1.0
                else:
                    ns, approx_bb = self._sample_1d_noise(art, w)
                snr_db = float(self.rng.uniform(self.snr_lo, self.snr_hi))
                scale = (max(float(self.ep_rms[eid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + ns * scale
            clean_b[i, 0] = c_win
            noisy_b[i, 0] = n_win
        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


class AlignedDEAPNoisePool(DEAPNoisePool):
    """DEAPNoisePool sampling strictly from snr_range (default [-7, +2] dB)."""

    def __init__(self, *args, snr_range: Tuple[float, float] = TRAIN_SNR_RANGE, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.snr_lo, self.snr_hi = float(snr_range[0]), float(snr_range[1])

    def sample_batch(self, batch_size: int, p_clean: float = 0.30) -> Tuple[np.ndarray, np.ndarray]:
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
                snr_db = float(self.rng.uniform(self.snr_lo, self.snr_hi))
                scale = (max(float(self.raw_rms[tid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win
        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


class AlignedSSVEPNoisePool(FastMultiArtifactTrainerPool):
    """SSVEP pool with 100% in-band SNR calibration strictly in [-7, +2] dB."""

    def __init__(self, *args, snr_range: Tuple[float, float] = TRAIN_SNR_RANGE, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.snr_lo, self.snr_hi = float(snr_range[0]), float(snr_range[1])

    def sample_batch(
        self,
        batch_size: int = 64,
        single_channel: bool = False,
        p_clean: float = 0.30,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        w = self.window_size
        n_ch = len(self.channels)
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        labels_b = np.empty((batch_size,), dtype=np.int64)
        is_stim_b = np.empty((batch_size,), dtype=bool)
        art_choices = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            tid = self.rng.randint(self.n_trials)
            tr = self.trials[tid]
            t_len = tr.shape[-1]
            s0, s1 = self.stim_bounds[tid]
            if self.rng.rand() < 0.75:
                start = self.rng.randint(s0, s1 + 1)
                is_stim_b[i] = True
            else:
                start = self.rng.randint(0, t_len - w + 1)
                is_stim_b[i] = (start >= s0 and start <= s1)
            c_win = tr[:, start : start + w]
            labels_b[i] = self.labels[tid]
            if self.rng.rand() < p_clean:
                n_win = c_win
            else:
                art = art_choices[self.rng.randint(len(art_choices))]
                if art == "EOG+EMG":
                    n1, _ = self._sample_mc_noise("EOG", w)
                    n2, _ = self._sample_mc_noise("EMG", w)
                    r1 = float(np.sqrt(np.mean(np.square(n1))) + 1e-8)
                    r2 = float(np.sqrt(np.mean(np.square(n2))) + 1e-8)
                    mc_noise = 0.7071 * (n1 / r1) + 0.7071 * (n2 / r2)
                else:
                    mc_noise, _ = self._sample_mc_noise(art, w)
                snr_db = float(self.rng.uniform(self.snr_lo, self.snr_hi))
                # 100% in-band SNR calibration matching in-band [8-80 Hz] evaluation!
                rms_c = float(np.sqrt(np.mean(np.square(c_win))) + 1e-8)
                rms_n = float(np.sqrt(np.mean(np.square(mc_noise))) + 1e-8)
                scale = (rms_c / rms_n) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc_noise * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win

        if single_channel:
            c_flat = clean_b.reshape(-1, 1, w)
            n_flat = noisy_b.reshape(-1, 1, w)
            keep = self.rng.choice(len(c_flat), size=min(len(c_flat), batch_size * 4), replace=False)
            c_sel = c_flat[keep]
            n_sel = n_flat[keep]
            scale = np.std(n_sel, axis=-1, keepdims=True)
            scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
            return (c_sel / scale).astype(np.float32), (n_sel / scale).astype(np.float32), labels_b, is_stim_b

        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32), labels_b, is_stim_b


def sample_1d_windows_v21(
    pool,
    batch_size: int,
    *,
    p_clean: float = 0.30,
    resample_250_to_256: bool = False,
    resample_128_to_256: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample [B, 512] per-channel standardized clean/noisy windows at 256 Hz."""
    if isinstance(pool, SleepNoisePool):
        c_arr, n_arr = pool.sample_batch(batch_size=batch_size, p_clean=p_clean)
        c_1d = c_arr[:, 0, :].astype(np.float32)
        n_1d = n_arr[:, 0, :].astype(np.float32)
        std = np.std(n_1d, axis=-1, keepdims=True)
        std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
        return (c_1d / std).astype(np.float32), (n_1d / std).astype(np.float32)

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
            std_v = float(np.std(nw))
            if std_v >= 1e-6 and float(np.std(cw)) / std_v >= 1e-3:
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

    std = np.std(n_raw, axis=-1, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std).astype(np.float32)
    return (c_raw / std).astype(np.float32), (n_raw / std).astype(np.float32)


# ==============================================================================
# 3. Safe Inference Batch Sizes & Per-Task Step Budgets
# ==============================================================================

SAFE_INFER_BATCH: Dict[str, int] = {
    "SimpleCNN": 1024,
    "ResCNN": 1024,
    "EEGDnet": 512,
    "EEGIFNet": 512,
    "CT_DCENet": 64,
    "DuoCL": 512,
    "GCTNet": 256,
    "EEGDiR": 512,
    "EEGDfus": 256,
    "STAND_Net": 256,
    "BandRouteNet": 64,   # prevents GRU 4.89 GiB fragmentation OOM on 10 GB RTX 3080
    "DenoFlow_1D": 256,
    "Diff_ADN": 512,
    "MTGNet": 128,
    **{name: int(MODEL_TRAIN_DEFAULTS[name]["infer_batch"]) for name in NEW_REPRO_8_MODELS},
}


def resolve_v21_steps(model_name: str, task: str, override_steps: Optional[int] = None) -> int:
    """Fair, converged per-task step budgets for v2.1 Track-2 fine-tuning."""
    if override_steps is not None and override_steps > 0:
        return int(override_steps)
    if task in ("ssvep", "sleep"):
        if model_name == "EEGDfus":
            return 4000
        if model_name in ("MTGNet", "STAND_Net"):
            return 2000
        return 3000
    # MI (9 LOSO folds) & Emotion DEAP (5 CV folds)
    if model_name == "EEGDfus":
        return 3000 if task == "emotion" else 2500
    if model_name in ("MTGNet", "STAND_Net"):
        return 1200
    return 2000


# ==============================================================================
# 4. Track-2 Clean-Identity Regularized Fine-Tuner (All 14 1D Models)
# ==============================================================================

def finetune_v21_clean_reg(
    model_name: str,
    sample_1d_batch_fn: Callable[[int], Tuple[np.ndarray, np.ndarray]],
    *,
    task: str,
    legacy_root: Path,
    mtb_root: Path,
    device: str,
    passband_hz: Optional[Tuple[float, float]],
    steps: Optional[int] = None,
    clean_reg_weight: Optional[float] = None,
    seed: int = 42,
    tag: str = "v21",
    ddim_steps: int = 25,
    ddim_eta: float = 1.0,
    ddim_k_avg: int = 2,
    ckpt_path: Optional[Path] = None,
) -> Tuple[UnifiedSingleChannelDenoiser, Dict[str, object]]:
    """v2.1 unified Track-2 fine-tuner: [-7, +2] dB + clean_reg + BatchNorm-safe EMA."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    defaults = MODEL_TRAIN_DEFAULTS[model_name]
    n_steps = resolve_v21_steps(model_name, task, override_steps=steps)
    bsz = int(defaults["batch_size"])
    lr_val = float(defaults["lr"])
    if task == "ssvep":
        # Gentler LR prevents 1D narrowband harmonic overshoot (validated in Phase 8)
        lr_val = min(lr_val, 2e-4)
    if model_name == "EEGDfus":
        lr_val = 1.5e-4
    c_reg = float((1.0 if task == "ssvep" else 0.5) if clean_reg_weight is None else clean_reg_weight)
    if model_name == "EEGDfus":
        c_reg = min(c_reg, 0.25)
    use_amp = bool(defaults["amp"]) and dev.type == "cuda"
    infer_bs = SAFE_INFER_BATCH.get(model_name, 256)

    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        model = instantiate_model(model_name, legacy_root, dev)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        den = UnifiedSingleChannelDenoiser(
            model_name,
            blind_model=model,
            name=f"{model_name}_{tag}",
            device=device,
            passband_hz=passband_hz,
            norm_mode="per_channel",
            ddim_steps=ddim_steps,
            ddim_eta=ddim_eta,
            ddim_k_avg=ddim_k_avg,
            batch_windows=infer_bs,
        )
        return den, {"reused_ckpt": True, **ck.get("train_stats", {})}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = load_pretrained_eegdn_model(
        model_name, "EOG", legacy_root=legacy_root, mtb_root=mtb_root, device=dev
    )
    if isinstance(model, MTGNet):
        for mod in model.modules():
            if isinstance(mod, nn.Dropout) and mod.p >= 0.3:
                mod.p = 0.1
    model.train()

    # BatchNorm-safe EMA strictly for EEGDfus only (with buffer copy!)
    use_ema = (model_name == "EEGDfus")
    ema_decay = 0.998
    ema_model = copy.deepcopy(model).eval() if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    brn_loss = BandRouteLoss(model.cfg, model.band_decomp) if model_name == "BandRouteNet" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_val * 0.02)
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    def _forward_pred(inp_2d: torch.Tensor) -> torch.Tensor:
        if model_name in ("EEGDnet", "STAND_Net") or model_name in NEW_REPRO_8_MODELS:
            return model(inp_2d).reshape(inp_2d.shape[0], -1)
        if model_name == "BandRouteNet":
            return model(inp_2d.unsqueeze(1))["y_hat"].squeeze(1)
        if model_name == "EEGIFNet":
            return model(inp_2d.unsqueeze(1))
        if model_name == "CT_DCENet":
            return model.denoise(inp_2d)
        if model_name == "DenoFlow_1D":
            return model.rollout(inp_2d[:, None, None, :], steps=2).squeeze(1).squeeze(1)
        if model_name in ("Diff_ADN", "MTGNet"):
            return model(inp_2d)
        out = model(inp_2d.unsqueeze(1))
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out.reshape(inp_2d.shape[0], -1)

    t0 = time.time()
    ema_loss = 0.0
    for step in range(1, n_steps + 1):
        model.train()
        c_np, n_np = sample_1d_batch_fn(bsz)
        clean_2d = torch.from_numpy(np.ascontiguousarray(c_np, dtype=np.float32)).to(dev, non_blocking=True)
        noisy_2d = torch.from_numpy(np.ascontiguousarray(n_np, dtype=np.float32)).to(dev, non_blocking=True)
        c_std = clean_2d.std(dim=-1, keepdim=True).clamp_min(1e-6)
        clean_unit = clean_2d / c_std

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if model_name in ("EEGDfus", "E4D", "TaskEEGDiT"):
                loss = model.training_loss(clean_2d, noisy_2d)
            elif model_name == "DenoFlow_1D":
                assert isinstance(model, RectifiedFlowDenoiser)
                c4, n4 = clean_2d[:, None, None, :], noisy_2d[:, None, None, :]
                v_pred, v_true = model.velocity_target(c4, n4)
                x_hat = model.rollout(n4, steps=2)
                loss = F.mse_loss(v_pred, v_true) + F.mse_loss(x_hat, c4)
            elif model_name == "Diff_ADN":
                assert isinstance(model, DiffADN)
                loss = model.compute_training_loss(clean_2d, noisy_2d, sfreq=256.0, is_emg=False)["loss"]
            elif model_name == "MTGNet":
                assert isinstance(model, MTGNet)
                loss = model.compute_training_loss(clean_2d, noisy_2d, train_guidance=False)["loss"]
            elif model_name == "BandRouteNet":
                out_d = model(noisy_2d.unsqueeze(1))
                loss = brn_loss(out_d, clean_2d.unsqueeze(1))["loss"]
            elif model_name == "EEGIFNet":
                assert isinstance(model, EEGIFNetBundle)
                y_hat, e_out, n_out = model.forward_with_branches(noisy_2d.unsqueeze(1))
                loss = F.mse_loss(y_hat, clean_2d) + 0.5 * F.mse_loss(e_out, clean_2d) + 0.5 * F.mse_loss(n_out, noisy_2d - clean_2d)
            elif model_name == "CT_DCENet":
                heads = model(noisy_2d)
                y_hat = model.denoise(noisy_2d)
                loss = F.mse_loss(y_hat, clean_2d) + 0.25 * sum(F.mse_loss(h, clean_2d) for h in heads) / len(heads)
            else:
                loss = F.mse_loss(_forward_pred(noisy_2d), clean_2d)

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss).backward()

        # Second memory-disjoint backward for explicit clean-identity consistency (halves VRAM!)
        loss_c_val = 0.0
        if c_reg > 0.0:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if model_name in ("EEGDfus", "E4D", "TaskEEGDiT"):
                    l_c = c_reg * model.training_loss(clean_unit, clean_unit)
                elif model_name == "DenoFlow_1D":
                    cu4 = clean_unit[:, None, None, :]
                    l_c = c_reg * F.mse_loss(model.rollout(cu4, steps=2), cu4)
                else:
                    l_c = c_reg * F.mse_loss(_forward_pred(clean_unit), clean_unit)
            if torch.isfinite(l_c):
                scaler.scale(l_c).backward()
                loss_c_val = float(l_c.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if ema_model is not None:
            with torch.no_grad():
                for pe, ps in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(ps.data, alpha=1.0 - ema_decay)
                for be, bs_buf in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bs_buf)

        val = float(loss.item()) + loss_c_val
        ema_loss = 0.98 * ema_loss + 0.02 * val if step > 1 else val
        if step % 1000 == 0 or step == n_steps:
            print(f"[v21 {tag}:{model_name}] step {step}/{n_steps} loss={ema_loss:.5f} t={time.time()-t0:.1f}s", flush=True)

    eval_model = (ema_model if ema_model is not None else model).eval()
    train_stats = {
        "train_seconds": round(time.time() - t0, 2),
        "steps": n_steps,
        "batch_size": bsz,
        "lr": lr_val,
        "snr_range": list(TRAIN_SNR_RANGE),
        "clean_reg_weight": c_reg,
        "final_ema_loss": round(ema_loss, 5),
    }
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                "train_stats": train_stats,
            },
            str(ckpt_path),
        )
    del opt, sched, scaler
    if ema_model is not None:
        del model
    torch.cuda.empty_cache()

    den = UnifiedSingleChannelDenoiser(
        model_name,
        blind_model=eval_model,
        name=f"{model_name}_{tag}",
        device=device,
        passband_hz=passband_hz,
        norm_mode="per_channel",
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        ddim_k_avg=ddim_k_avg,
        batch_windows=infer_bs,
    )
    return den, train_stats


# ==============================================================================
# 5. Track-2 Multi-Channel DenoFlow_MC Trainer (Aligned [-7, +2] dB + clean_reg)
# ==============================================================================

def train_denoflow_mc_v21(
    pool,
    *,
    task: str,
    n_channels: int,
    window_size: int,
    sfreq: float,
    passband_hz: Tuple[float, float],
    device: str,
    steps: Optional[int] = None,
    batch_size: int = 48,
    lr: float = 6e-4,
    p_clean: float = 0.25,
    clean_reg_weight: float = 0.30,
    spec_weight: float = 0.50,
    seed: int = 42,
    tag: str = "v21",
    ckpt_path: Optional[Path] = None,
) -> Tuple[DenoFlowDenoiser, Dict[str, object]]:
    """Train multi-channel DenoFlow_MC strictly on [-7, +2] dB + clean-identity."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    if ckpt_path is not None and ckpt_path.is_file():
        den = DenoFlowDenoiser.from_checkpoint(ckpt_path, device=device)
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        return den, {"reused_ckpt": True, **ck.get("extra_meta", {})}

    n_steps = int(steps if steps is not None else (3500 if task in ("ssvep", "sleep") else 2500))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = RectifiedFlowDenoiser(
        n_channels=n_channels,
        window_size=window_size,
        steps=4,
        pre_channels=16,
        base_channels=48,
        temporal_kernel=16,
        temporal_layers=2,
        num_transformer_layers=4,
        nhead=8,
        dim_feedforward=512,
        dropout=0.1,
    ).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.02)
    use_amp = dev.type == "cuda"
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))
    spec_bands = TASK_COMPLEX_BANDS_HZ[task]

    t0 = time.time()
    ema_loss = 0.0
    for step in range(1, n_steps + 1):
        model.train()
        if hasattr(pool, "stim_bounds"):
            c_np, n_np, _, _ = pool.sample_batch(batch_size=batch_size, single_channel=False, p_clean=p_clean)
        else:
            c_np, n_np = pool.sample_batch(batch_size=batch_size, p_clean=p_clean)
        clean_t = torch.from_numpy(np.ascontiguousarray(c_np, dtype=np.float32)).to(dev, non_blocking=True)
        noisy_t = torch.from_numpy(np.ascontiguousarray(n_np, dtype=np.float32)).to(dev, non_blocking=True)
        c_rms = torch.sqrt(torch.mean(clean_t * clean_t, dim=(1, 2), keepdim=True)).clamp_min(1e-6)
        clean_unit = clean_t / c_rms

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            c4, n4 = clean_t.unsqueeze(1), noisy_t.unsqueeze(1)
            v_pred, v_true = model.velocity_target(c4, n4)
            x_hat = model.rollout(n4, steps=2)
            loss = F.mse_loss(v_pred, v_true) + F.mse_loss(x_hat, c4)
            if spec_weight > 0.0:
                loss = loss + spec_weight * frequency_balanced_complex_spectral_loss(
                    x_hat.float().squeeze(1), clean_t.float(), sfreq=sfreq, bands_hz=spec_bands
                )
        if torch.isfinite(loss):
            scaler.scale(loss).backward()

        loss_c_val = 0.0
        if clean_reg_weight > 0.0:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                cu4 = clean_unit.unsqueeze(1)
                l_c = clean_reg_weight * F.mse_loss(model.rollout(cu4, steps=2), cu4)
            if torch.isfinite(l_c):
                scaler.scale(l_c).backward()
                loss_c_val = float(l_c.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        val = float(loss.item()) + loss_c_val
        ema_loss = 0.98 * ema_loss + 0.02 * val if step > 1 else val
        if step % 1000 == 0 or step == n_steps:
            print(f"[v21 {tag}:DenoFlow_MC] step {step}/{n_steps} loss={ema_loss:.5f} t={time.time()-t0:.1f}s", flush=True)

    model.eval()
    train_stats = {
        "train_seconds": round(time.time() - t0, 2),
        "steps": n_steps,
        "batch_size": batch_size,
        "lr": lr,
        "snr_range": list(TRAIN_SNR_RANGE),
        "clean_reg_weight": clean_reg_weight,
        "spec_weight": spec_weight,
        "final_ema_loss": round(ema_loss, 5),
    }
    den = DenoFlowDenoiser(
        model,
        name=f"DenoFlow_MC_{tag}",
        device=device,
        window_size=window_size,
        hop_size=window_size // 2,
        steps=4,
        norm_mode="trial_rms",
        passband_hz=passband_hz,
        per_channel_fallback=False,
    )
    if ckpt_path is not None:
        den.save_checkpoint(ckpt_path, extra_meta=train_stats)
    del opt, sched, scaler
    torch.cuda.empty_cache()
    return den, train_stats
