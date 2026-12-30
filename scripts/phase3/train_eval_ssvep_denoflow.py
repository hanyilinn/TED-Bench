"""Batch 3.2: Cross-dataset zero-leakage SSVEP DenoFlow ablation ladder (V1..V4).

Bidirectional strict zero-subject-leakage transfer:
  - Direction A (bench2beta): Train ONLY on ssvep_bench fit blocks (35 subj, artifact_partition='train'),
    evaluate zero-shot on ALL 70 unseen ssvep_beta subjects (test block, artifact_partition='test').
  - Direction B (beta2bench): Train ONLY on ssvep_beta fit blocks (70 subj, artifact_partition='train'),
    evaluate zero-shot on ALL 35 unseen ssvep_bench subjects (test block, artifact_partition='test').

Four controlled variants (designed to run 1 variant per RTX 3080 GPU in parallel):
  - V1_SingleCh_PB_MSE:      1D single-channel FieldNet + [6-90 Hz] passband + per-channel std +
                             blind multi-artifact + 15% clean identity + MSE (1 step).
  - V2_DenoFlow_MC_Flow:     9-ch MultiChannelFieldNet + [6-90 Hz] passband + trial-global RMS +
                             rectified flow (K=4 Euler) + rollout MSE (0 class labels).
  - V3_DenoFlow_MC_ComplexSpec: V2 + Label-Free Frequency-Balanced Complex-Spectral Loss on
                             [6-16, 16-32, 32-48, 48-80 Hz] (0 class labels).
  - V4_DenoFlow_MC_CLS:      V3 + DenoFlow-style auxiliary 40-class SSVEP complex-spectrum
                             classifier loss on training dataset's labeled stimulus crops only.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    RectifiedFlowDenoiser,
    SSVEP_COMPLEX_BANDS_HZ,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
    predict_decoders,
)

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-7.0, -5.0, 0.0, 5.0)
PASSBAND_HZ = (6.0, 90.0)

VARIANT_SPECS = {
    "V1_SingleCh_PB_MSE": {
        "n_channels": 1,
        "norm_mode": "per_channel",
        "steps": 1,
        "train_steps": 1,
        "flow_weight": 0.0,
        "sample_weight": 1.0,
        "spec_weight": 0.0,
        "cls_weight": 0.0,
        "per_channel_fallback": True,
    },
    "V2_DenoFlow_MC_Flow": {
        "n_channels": 9,
        "norm_mode": "trial_rms",
        "steps": 4,
        "train_steps": 2,
        "flow_weight": 1.0,
        "sample_weight": 1.0,
        "spec_weight": 0.0,
        "cls_weight": 0.0,
        "per_channel_fallback": False,
    },
    "V3_DenoFlow_MC_ComplexSpec": {
        "n_channels": 9,
        "norm_mode": "trial_rms",
        "steps": 4,
        "train_steps": 2,
        "flow_weight": 1.0,
        "sample_weight": 1.0,
        "spec_weight": 0.5,
        "cls_weight": 0.0,
        "per_channel_fallback": False,
    },
    "V4_DenoFlow_MC_CLS": {
        "n_channels": 9,
        "norm_mode": "trial_rms",
        "steps": 4,
        "train_steps": 2,
        "flow_weight": 1.0,
        "sample_weight": 1.0,
        "spec_weight": 0.5,
        "cls_weight": 0.1,
        "per_channel_fallback": False,
    },
}


class AuxSSVEPSpecClassifier(nn.Module):
    """Differentiable complex-spectrum 40-class SSVEP auxiliary classifier (V4 training only)."""

    def __init__(self, n_channels: int = 9, n_classes: int = 40, sfreq: float = 256.0, nfft: int = 1280) -> None:
        super().__init__()
        self.sfreq = float(sfreq)
        self.nfft = int(nfft)
        freqs = torch.fft.rfftfreq(self.nfft, d=1.0 / self.sfreq)
        mask = (freqs >= 8.0) & (freqs <= 64.0)
        self.register_buffer("freq_mask", mask)
        n_bins = int(mask.sum().item())
        f_dim = 3 * n_bins  # log-power (shift-invariant) + real + imag
        self.net = nn.Sequential(
            nn.Conv1d(n_channels, 24, kernel_size=1),
            nn.LayerNorm(f_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Conv1d(24, 24, kernel_size=15, padding=7),
            nn.LayerNorm(f_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Flatten(),
            nn.Linear(24 * f_dim, 240),
            nn.LayerNorm(240),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(240, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, C, T) or (B, C, T)
        if x.ndim == 4:
            x = x.squeeze(1)
        spec = torch.fft.rfft(x.float(), n=self.nfft, dim=-1)[..., self.freq_mask]
        power = spec.real.pow(2) + spec.imag.pow(2)
        rms = power.mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-6
        log_pow = torch.log1p(power / (rms.pow(2) + 1e-6))
        feat = torch.cat([log_pow, spec.real / rms, spec.imag / rms], dim=-1)
        return self.net(feat)


class FastMultiArtifactTrainerPool:
    """Pre-filtered RAM pool of SSVEP fit trials + train-partition NoiseInjectorV2 artifacts."""

    def __init__(
        self,
        legacy_root: Path,
        train_dataset: str,
        window_size: int = 256,
        passband_hz: Tuple[float, float] = PASSBAND_HZ,
        seed: int = 42,
        expected_sfreq: Optional[float] = None,
    ) -> None:
        root = legacy_root.resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from utils.noise_injector_v2 import NoiseInjectorV2, _build_artifact_spatial_mixing, _default_source_count

        self.window_size = int(window_size)
        self.rng = np.random.RandomState(seed)
        self._build_sp = _build_artifact_spatial_mixing
        self._default_src = _default_source_count

        subjects = list_ssvep_subjects(root, train_dataset)
        self.trials: List[np.ndarray] = []  # each (C, T) passband-filtered float32
        self.raw_rms: List[float] = []      # broadband [1-45 Hz] RMS per trial for SNR calibration
        self.labels: List[int] = []
        self.stim_bounds: List[Tuple[int, int]] = []
        self.channels: List[str] = []
        self.sfreq = 256.0

        for subj in subjects:
            b = load_ssvep_subject_bundle(root, train_dataset, subj, load_decoders=False)
            self.channels = b["channels"]
            self.sfreq = b["sfreq"]
            if expected_sfreq is not None and not abs(float(self.sfreq) - expected_sfreq) < 1e-3:
                raise AssertionError(f"{train_dataset}/{subj}: expected {expected_sfreq} Hz, got {self.sfreq}")
            x_fit = b["X_fit"]  # (N, 9, T)
            y_fit = b["y_fit"]
            x_pb = apply_zero_phase_bandpass(x_fit, sfreq=self.sfreq, low_hz=passband_hz[0], high_hz=passband_hz[1])
            x_bb = apply_zero_phase_bandpass(x_fit, sfreq=self.sfreq, low_hz=1.0, high_hz=45.0, order=3)
            s0 = int(0.64 * self.sfreq)
            s1 = min(x_fit.shape[-1] - self.window_size, int((b["stim_onset_s"] + b["stim_len_s"]) * self.sfreq) - self.window_size)
            s1 = max(s0, s1)
            for i in range(len(x_fit)):
                self.trials.append(x_pb[i])
                self.raw_rms.append(float(np.sqrt(np.mean(np.square(x_bb[i])))))
                self.labels.append(int(y_fit[i]))
                self.stim_bounds.append((s0, s1))

        self.n_trials = len(self.trials)
        # Load strictly train-partition artifacts (zero overlap with test artifacts!)
        noise_dir = root / "denoisers" / "noise_source"
        inj = NoiseInjectorV2(sfreq=self.sfreq, seed=seed, artifact_partition="train", channel_names=self.channels,
                              noise_dir=noise_dir if noise_dir.is_dir() else None)
        self.artifact_partition = inj.artifact_partition
        self.art_pb: Dict[str, np.ndarray] = {}
        self.art_bb_rms: Dict[str, np.ndarray] = {}
        for art in ARTIFACTS:
            raw_art = inj._preprocess_noise(inj._noise_cache[art].astype(np.float32), art)
            # Pre-filter with same passband [6, 90 Hz] so mixing in passband is exact (linear operator!)
            pb_art = apply_zero_phase_bandpass(
                raw_art[:, None, :], sfreq=self.sfreq, low_hz=passband_hz[0], high_hz=passband_hz[1]
            )[:, 0, :]
            self.art_pb[art] = pb_art
            self.art_bb_rms[art] = np.sqrt(np.mean(np.square(raw_art), axis=-1)).astype(np.float32)

        # Precompute a rich bank of spatial mixing matrices per artifact type (256 per type)
        self.sp_bank: Dict[str, List[np.ndarray]] = {}
        n_ch = len(self.channels)
        for art in ARTIFACTS:
            n_src = self._default_src(art, n_ch)
            bank = []
            for _ in range(256):
                sp, _ = self._build_sp(art, n_ch, n_src, self.channels, self.rng)
                bank.append(sp.astype(np.float32))
            self.sp_bank[art] = bank

        print(
            f"[Pool {train_dataset}] loaded {self.n_trials} fit trials ({len(subjects)} subj), "
            f"train artifacts: { {k: len(v) for k, v in self.art_pb.items()} }",
            flush=True,
        )

    def _sample_mc_noise(self, art: str, target_len: int) -> Tuple[np.ndarray, float]:
        """Return (mc_noise_pb [C, W], broadband_to_pb_rms_ratio)."""
        sp_list = self.sp_bank[art]
        sp = sp_list[self.rng.randint(len(sp_list))]  # (C, K)
        k_src = sp.shape[1]
        pool = self.art_pb[art]
        bb_rms_pool = self.art_bb_rms[art]
        n_pool, src_len = pool.shape
        idx = self.rng.randint(0, n_pool, size=k_src)
        starts = self.rng.randint(0, max(1, src_len - target_len + 1), size=k_src)
        src_pb = np.stack([pool[idx[j], starts[j] : starts[j] + target_len] for j in range(k_src)], axis=0)
        mc_pb = sp @ src_pb  # (C, W)
        # Approximate broadband spatial RMS using sp column norms and source broadband RMS
        col_rms = np.sqrt(np.mean(np.square(sp), axis=0)) * bb_rms_pool[idx]
        approx_bb_rms = float(np.sqrt(np.sum(np.square(col_rms))) + 1e-8)
        return mc_pb.astype(np.float32), approx_bb_rms

    def sample_batch(
        self,
        batch_size: int,
        single_channel: bool = False,
        p_clean: float = 0.15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (clean_norm, noisy_norm, labels, is_stim) ready for PyTorch."""
        w = self.window_size
        n_ch = len(self.channels)
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        labels_b = np.empty(batch_size, dtype=np.int64)
        is_stim_b = np.zeros(batch_size, dtype=np.bool_)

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
                    n1, bb1 = self._sample_mc_noise("EOG", w)
                    n2, bb2 = self._sample_mc_noise("EMG", w)
                    # Equalize broadband energy before summing
                    mc_noise = 0.7071 * (n1 / max(bb1, 1e-6)) + 0.7071 * (n2 / max(bb2, 1e-6))
                    approx_bb = 1.0
                else:
                    mc_noise, approx_bb = self._sample_mc_noise(art, w)

                snr_db = float(self.rng.uniform(-9.0, 8.0))
                if self.rng.rand() < 0.55:
                    # In-band [6-90 Hz] SNR calibration (guarantees strong in-band supervision for all artifacts!)
                    rms_c = float(np.sqrt(np.mean(np.square(c_win))) + 1e-8)
                    rms_n = float(np.sqrt(np.mean(np.square(mc_noise))) + 1e-8)
                    scale = (rms_c / rms_n) * (10.0 ** (-0.05 * snr_db))
                else:
                    # Broadband [1-45 Hz] SNR calibration (matches NoiseInjectorV2 native evaluation!)
                    rms_c_bb = max(self.raw_rms[tid], 1e-6)
                    scale = (rms_c_bb / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc_noise * scale

            clean_b[i] = c_win
            noisy_b[i] = n_win

        if single_channel:
            # Flatten across channels and subsample batch_size*4 single-channel traces with per-channel std
            c_flat = clean_b.reshape(-1, 1, w)
            n_flat = noisy_b.reshape(-1, 1, w)
            keep = self.rng.choice(len(c_flat), size=min(len(c_flat), batch_size * 4), replace=False)
            c_sel = c_flat[keep]
            n_sel = n_flat[keep]
            scale = np.std(n_sel, axis=-1, keepdims=True)
            scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
            return (c_sel / scale).astype(np.float32), (n_sel / scale).astype(np.float32), labels_b, is_stim_b

        # Multi-channel trial-global RMS scaling computed STRICTLY from noisy observation!
        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32), labels_b, is_stim_b


def train_variant(
    variant_name: str,
    pool: FastMultiArtifactTrainerPool,
    device: str,
    steps: int = 5000,
    batch_size: int = 64,
    lr: float = 8e-4,
    seed: int = 42,
) -> Tuple[DenoFlowDenoiser, Dict[str, float]]:
    spec = VARIANT_SPECS[variant_name]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = RectifiedFlowDenoiser(
        n_channels=int(spec["n_channels"]),
        window_size=256,
        steps=int(spec["steps"]),
        pre_channels=16,
        base_channels=48,
        temporal_kernel=16,
        temporal_layers=2,
        num_transformer_layers=4,
        nhead=8,
        dim_feedforward=512,
        dropout=0.1,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-5)

    aux_clf: Optional[AuxSSVEPSpecClassifier] = None
    opt_clf = None
    if float(spec["cls_weight"]) > 0.0:
        aux_clf = AuxSSVEPSpecClassifier(n_channels=9, n_classes=40, sfreq=pool.sfreq).to(device)
        opt_clf = torch.optim.AdamW(aux_clf.parameters(), lr=1e-3, weight_decay=1e-3)

    t0 = time.time()
    single_ch = int(spec["n_channels"]) == 1
    flow_w = float(spec["flow_weight"])
    sample_w = float(spec["sample_weight"])
    spec_w = float(spec["spec_weight"])
    cls_w = float(spec["cls_weight"])
    train_steps = int(spec["train_steps"])

    ema_loss = 0.0
    ema_spec = 0.0
    ema_cls = 0.0
    for step in range(1, steps + 1):
        model.train()
        c_np, n_np, y_np, stim_np = pool.sample_batch(batch_size=batch_size, single_channel=single_ch, p_clean=0.15)
        clean = torch.from_numpy(c_np).unsqueeze(1).to(device, non_blocking=True)
        noisy = torch.from_numpy(n_np).unsqueeze(1).to(device, non_blocking=True)

        loss = torch.zeros((), device=device)
        if flow_w > 0.0:
            pred_v, tgt_v = model.velocity_target(clean, noisy)
            loss = loss + flow_w * F.mse_loss(pred_v, tgt_v)

        gen = model.rollout(noisy, steps=train_steps)
        if sample_w > 0.0:
            loss = loss + sample_w * F.mse_loss(gen, clean)

        spec_val = 0.0
        if spec_w > 0.0:
            l_spec = frequency_balanced_complex_spectral_loss(
                gen, clean, sfreq=pool.sfreq, bands_hz=SSVEP_COMPLEX_BANDS_HZ, oob_weight=0.15
            )
            loss = loss + spec_w * l_spec
            spec_val = float(l_spec.item())

        cls_val = 0.0
        if aux_clf is not None and opt_clf is not None:
            stim_mask = torch.from_numpy(stim_np).to(device)
            if bool(stim_mask.any()):
                y_t = torch.from_numpy(y_np).to(device)[stim_mask]
                c_stim = clean[stim_mask]
                g_stim = gen[stim_mask]

                # Update auxiliary classifier on clean + detached denoised stimulus crops
                aux_clf.train()
                opt_clf.zero_grad(set_to_none=True)
                loss_d = F.cross_entropy(aux_clf(c_stim.detach()), y_t) + 0.5 * F.cross_entropy(
                    aux_clf(g_stim.detach()), y_t
                )
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(aux_clf.parameters(), 2.0)
                opt_clf.step()

                # Warm up generator cls loss after first 15% steps so aux classifier is accurate
                if step > int(0.15 * steps):
                    for p_c in aux_clf.parameters():
                        p_c.requires_grad_(False)
                    l_cls = F.cross_entropy(aux_clf(g_stim), y_t)
                    loss = loss + cls_w * l_cls
                    cls_val = float(l_cls.item())
                    for p_c in aux_clf.parameters():
                        p_c.requires_grad_(True)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        ema_loss = 0.98 * ema_loss + 0.02 * float(loss.item()) if step > 1 else float(loss.item())
        ema_spec = 0.98 * ema_spec + 0.02 * spec_val if step > 1 else spec_val
        ema_cls = 0.98 * ema_cls + 0.02 * cls_val if step > 1 else cls_val

        if step % 1000 == 0 or step == steps:
            print(
                f"[{variant_name}] step {step}/{steps} loss={ema_loss:.4f} spec={ema_spec:.4f} "
                f"cls={ema_cls:.4f} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    den = DenoFlowDenoiser(
        model,
        name=variant_name,
        device=device,
        steps=int(spec["steps"]),
        window_size=256,
        hop_size=128,
        norm_mode=str(spec["norm_mode"]),
        passband_hz=PASSBAND_HZ,
        passband_order=4,
        batch_windows=128,
        per_channel_fallback=bool(spec["per_channel_fallback"]),
    )
    train_stats = {
        "train_seconds": round(time.time() - t0, 2),
        "steps": int(steps),
        "num_parameters": den.count_parameters(),
        "final_ema_loss": round(ema_loss, 5),
        "final_ema_spec": round(ema_spec, 5),
        "final_ema_cls": round(ema_cls, 5),
    }
    return den, train_stats


def evaluate_zero_shot(
    den: DenoFlowDenoiser,
    legacy_root: Path,
    eval_dataset: str,
    device: str,
    out_dir: Path,
) -> Dict[str, object]:
    root = legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    subjects = list_ssvep_subjects(root, eval_dataset)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, subj in enumerate(subjects, 1):
        out_path = out_dir / f"{subj}.json"
        if is_shard_complete(out_path):
            continue
        b = load_ssvep_subject_bundle(root, eval_dataset, subj, device=device, load_decoders=True)
        X_test = b["X_test"]
        y_test = b["y_test"]
        channels = b["channels"]
        freqs = b["freqs"]
        sfreq = b["sfreq"]
        decoders = b["decoders"]

        state = {
            "schema_version": "mtb-eeg-phase3-ssvep-denoflow-eval-v1",
            "status": "running",
            "variant": den.name,
            "eval_dataset": eval_dataset,
            "subject": subj,
            "clean": predict_decoders(decoders, X_test, y_test, root),
            "clean_preservation": {},
            "broadband": {},
            "inband_8_80": {},
            "composite": {},
        }

        # Clean preservation + harmonic fidelity
        z_c = den(X_test, sfreq=sfreq, channel_names=channels, task="ssvep")
        state["clean_preservation"] = {
            "metrics": predict_decoders(decoders, z_c, y_test, root),
            "harmonics": compute_harmonic_retention(z_c, X_test, y_test, freqs, sfreq=sfreq),
        }

        injector = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db: Dict[str, np.ndarray] = {}
        for art in ARTIFACTS:
            inj = injector.inject_dB(
                X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art)
            )
            noises_0db[art] = inj["noise"]

            for mode_name in ("broadband", "inband_8_80"):
                for snr in SNRS:
                    ck = f"{art}_{snr:.1f}dB"
                    if mode_name == "broadband":
                        x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    else:
                        x_noisy = (X_test + make_inband_scaled_noise(X_test, noises_0db[art], snr, sfreq=sfreq)).astype(
                            np.float32
                        )
                    z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                    entry = {
                        "noisy": predict_decoders(decoders, x_noisy, y_test, root),
                        "denoised": predict_decoders(decoders, z, y_test, root),
                    }
                    if snr in (-5.0, 0.0):
                        entry["harmonics_noisy"] = compute_harmonic_retention(x_noisy, X_test, y_test, freqs, sfreq=sfreq)
                        entry["harmonics_denoised"] = compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq)
                    state[mode_name][ck] = entry

        # Composite EOG+EMG blind stress test (broadband -5, 0, +5 dB)
        for snr in (-5.0, 0.0, 5.0):
            comp_noise = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)
            x_noisy = (X_test + comp_noise).astype(np.float32)
            z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
            state["composite"][f"EOG+EMG_{snr:.1f}dB"] = {
                "noisy": predict_decoders(decoders, x_noisy, y_test, root),
                "denoised": predict_decoders(decoders, z, y_test, root),
                "harmonics_denoised": compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq),
            }

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        if idx % 10 == 0 or idx == len(subjects):
            print(f"[{den.name} -> {eval_dataset}] {idx}/{len(subjects)} ({subj}) elapsed={time.time()-t0:.1f}s", flush=True)

    return {"eval_dataset": eval_dataset, "n_subjects": len(subjects), "eval_seconds": round(time.time() - t0, 2)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=sorted(VARIANT_SPECS.keys()), required=True)
    p.add_argument("--directions", nargs="+", default=["bench2beta", "beta2bench"], choices=["bench2beta", "beta2bench"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/ssvep_denoflow_cross"))
    args = p.parse_args()

    torch.set_num_threads(4)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    dir_map = {
        "bench2beta": ("ssvep_bench", "ssvep_beta"),
        "beta2bench": ("ssvep_beta", "ssvep_bench"),
    }

    for direction in args.directions:
        train_ds, eval_ds = dir_map[direction]
        run_root = args.out_dir / direction / args.variant
        ckpt_path = run_root / "model.pt"
        summary_path = run_root / "summary.json"

        if ckpt_path.is_file():
            print(f"[{direction}/{args.variant}] loading existing checkpoint {ckpt_path}", flush=True)
            den = DenoFlowDenoiser.from_checkpoint(ckpt_path, device=device)
            train_stats = {"reused_checkpoint": True, "num_parameters": den.count_parameters()}
        else:
            pool = FastMultiArtifactTrainerPool(
                legacy_root=args.legacy_root,
                train_dataset=train_ds,
                window_size=256,
                passband_hz=PASSBAND_HZ,
                seed=args.seed,
            )
            den, train_stats = train_variant(
                variant_name=args.variant,
                pool=pool,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                seed=args.seed,
            )
            den.save_checkpoint(ckpt_path, extra_meta={"direction": direction, "train_stats": train_stats})

        eval_stats = evaluate_zero_shot(
            den=den,
            legacy_root=args.legacy_root,
            eval_dataset=eval_ds,
            device=device,
            out_dir=run_root / "eval_subjects",
        )
        atomic_write_json(
            summary_path,
            {
                "status": "complete",
                "direction": direction,
                "variant": args.variant,
                "train_dataset": train_ds,
                "eval_dataset": eval_ds,
                "train_stats": train_stats,
                "eval_stats": eval_stats,
                "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        print(f"[DONE] {direction}/{args.variant}: {eval_stats}", flush=True)


if __name__ == "__main__":
    main()
