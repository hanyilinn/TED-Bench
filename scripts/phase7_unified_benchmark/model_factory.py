"""Unified model factory, zero-shot wrapper, and task-domain fine-tuner for Phase 7 Benchmark.

Covers all 11 core published single-channel neural EEG denoisers under an identical,
fair, leakage-free interface:
  1. SimpleCNN     (Zhang et al., JNE 2021)
  2. ResCNN        (Zhang et al., JNE 2021)
  3. EEGDnet       (Pu et al., TNSRE 2022)
  4. EEGIFNet      (Cui et al., TIM 2023)
  5. CT_DCENet     (2023)
  6. DuoCL         (2023)
  7. GCTNet        (Yin et al., TNSRE 2023)
  8. EEGDiR        (2024)
  9. EEGDfus       (Huang et al., IEEE JBHI 2025)
 10. STAND_Net     (Zhang et al., IEEE JBHI 2026)
 11. BandRouteNet  (TriX-EEG, 2026)

Supports:
  - Track 1 (Zero-Shot Pretrained): EEGdenoiseNet-trained weights (per-artifact oracle),
    evaluated with configurable task-aligned passband & normalization (`per_channel` vs `trial_rms`).
  - Track 2 (Unified Cross-Subject Task-Domain Fine-Tuned): Blind multi-artifact + clean-preservation
    fine-tuning initialized from EEGdenoiseNet pretrained weights under identical training recipe.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import copy
import importlib
import math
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

from mtb_eeg.denoiser.bandroutenet import (
    BandRouteLoss,
    BandRouteNet,
    BandRouteNetConfig,
)
from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d
from mtb_eeg.denoiser.denoflow import (
    RectifiedFlowDenoiser,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.denoiser.diff_adn import DiffADN
from mtb_eeg.denoiser.eegdfus import EEGDfusDDPM
from mtb_eeg.denoiser.denoisemamba import DenoiseMamba
from mtb_eeg.denoiser.asnet import ASNet
from mtb_eeg.denoiser.eornet import EORNet
from mtb_eeg.denoiser.mstpnet import MSTPNet
from mtb_eeg.denoiser.edgenet import EDGeNet
from mtb_eeg.denoiser.bgmsca import BGMSCA
from mtb_eeg.denoiser.e4d import E4D
from mtb_eeg.denoiser.task_eegdit import TaskEEGDiT
from mtb_eeg.denoiser.mtgnet import MTGNet
from mtb_eeg.denoiser.standnet import STANDNet, load_standnet_state_dict

CORE_11_MODELS: Tuple[str, ...] = (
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
)

NEW_REPRO_6_MODELS: Tuple[str, ...] = (
    "EORNet", "MSTPNet", "EDGeNet", "BGMSCA", "E4D", "TaskEEGDiT",
)
NEW_REPRO_8_MODELS: Tuple[str, ...] = ("DenoiseMamba", "ASNet") + NEW_REPRO_6_MODELS
BENCHMARK_21_PUBLISHED_MODELS: Tuple[str, ...] = (
    CORE_11_MODELS + ("Diff_ADN", "MTGNet") + NEW_REPRO_8_MODELS
)
_NEW_REPRO_CLASSES = {
    cls.__name__: cls for cls in (DenoiseMamba, ASNet, EORNet, MSTPNet, EDGeNet, BGMSCA, E4D, TaskEEGDiT)
}

ARTIFACTS: Tuple[str, ...] = ("EOG", "EMG", "ECG", "motion")

TASK_PASSBANDS_HZ: Dict[str, Tuple[float, float]] = {
    "mi": (0.5, 45.0),
    "emotion": (1.0, 45.0),
    "sleep": (0.3, 40.0),
    "ssvep": (6.0, 90.0),
}

TASK_COMPLEX_BANDS_HZ: Dict[str, Tuple[Tuple[float, float], ...]] = {
    "mi": ((1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)),
    "emotion": ((1.0, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 30.0), (30.0, 45.0)),
    "sleep": ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 30.0)),
    "ssvep": ((8.0, 16.0), (16.0, 32.0), (32.0, 48.0), (48.0, 80.0)),
}

# Per-model training defaults (batch size & AMP tuned safely for 10 GB RTX 3080)
MODEL_TRAIN_DEFAULTS: Dict[str, Dict[str, object]] = {
    "SimpleCNN":    {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 1024},
    "ResCNN":       {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 1024},
    "EEGDnet":      {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "EEGIFNet":     {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "CT_DCENet":    {"batch_size": 32, "lr": 2e-4, "steps": 1200, "amp": False, "infer_batch": 64},
    "DuoCL":        {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "GCTNet":       {"batch_size": 32, "lr": 2e-4, "steps": 1400, "amp": True,  "infer_batch": 256},
    "EEGDiR":       {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "EEGDfus":      {"batch_size": 64, "lr": 2e-4, "steps": 1500, "amp": True,  "infer_batch": 256},
    "STAND_Net":    {"batch_size": 32, "lr": 2e-4, "steps": 1000, "amp": True,  "infer_batch": 256},
    "BandRouteNet": {"batch_size": 64, "lr": 5e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "DenoFlow_1D":  {"batch_size": 64, "lr": 4e-4, "steps": 1600, "amp": True,  "infer_batch": 256},
    "Diff_ADN":     {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": False, "infer_batch": 512},
    "MTGNet":       {"batch_size": 32, "lr": 3e-4, "steps": 1000, "amp": True,  "infer_batch": 128},
    "DenoiseMamba": {"batch_size": 32, "lr": 1e-3, "steps": 1400, "amp": True,  "infer_batch": 256},
    "ASNet":        {"batch_size": 64, "lr": 5e-4, "steps": 1600, "amp": True,  "infer_batch": 256},
    "EORNet":       {"batch_size": 32, "lr": 1e-4, "steps": 1400, "amp": True,  "infer_batch": 256},
    "MSTPNet":      {"batch_size": 32, "lr": 3e-4, "steps": 1200, "amp": True,  "infer_batch": 128},
    "EDGeNet":      {"batch_size": 64, "lr": 5e-4, "steps": 1600, "amp": False, "infer_batch": 256},
    "BGMSCA":       {"batch_size": 64, "lr": 3e-4, "steps": 1600, "amp": True,  "infer_batch": 256},
    "E4D":          {"batch_size": 32, "lr": 3e-4, "steps": 1500, "amp": True,  "infer_batch": 128},
    "TaskEEGDiT":   {"batch_size": 32, "lr": 3e-4, "steps": 1500, "amp": True,  "infer_batch": 128},
}

_LEGACY_MODEL_META: Dict[str, dict] = {
    "SimpleCNN": {"module": "Basic_models", "class": "SimpleCNN", "kwargs": {"data_num": 512}},
    "ResCNN":    {"module": "Basic_models", "class": "ResCNN",    "kwargs": {"data_num": 512}},
    "DuoCL":     {"module": "DuoCL",        "class": "DuoCL",     "kwargs": {"data_num": 512}},
    "GCTNet":    {"module": "GCTNet",       "class": "GCTNet",    "kwargs": {}},
    "EEGDnet":   {"module": "EEGDnet",      "class": "DeT",       "kwargs": {}},
    "CT_DCENet": {"module": "CT_DCENet",    "class": "CT_DCENet", "kwargs": {}},
    "EEGDiR":    {"module": "EEGDiR",       "class": "DiR",       "kwargs": {}},
}


def _ensure_legacy_models_on_path(legacy_root: Path) -> None:
    for sub in (runtime_root() / "denoisers" / "models", runtime_root()):
        s = str(sub.resolve())
        if s not in sys.path:
            sys.path.insert(0, s)


def _resample_last_axis(
    x: np.ndarray, src_sfreq: float, dst_sfreq: float, target_len: Optional[int] = None
) -> np.ndarray:
    if abs(float(src_sfreq) - float(dst_sfreq)) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    src_i = int(round(src_sfreq * 100))
    dst_i = int(round(dst_sfreq * 100))
    g = math.gcd(src_i, dst_i)
    out = resample_poly(np.asarray(x, dtype=np.float64), dst_i // g, src_i // g, axis=-1).astype(np.float32)
    if target_len is not None:
        if out.shape[-1] > target_len:
            out = out[..., :target_len]
        elif out.shape[-1] < target_len:
            out = np.pad(out, ((0, 0), (0, 0), (0, target_len - out.shape[-1])), mode="edge")
    return out


class EEGIFNetBundle(nn.Module):
    """Wraps MA_INet + MA_MNet as one standard nn.Module for clean training & checkpointing."""

    def __init__(self, i_net: nn.Module, m_net: nn.Module) -> None:
        super().__init__()
        self.i_net = i_net
        self.m_net = m_net

    def forward_with_branches(self, x_3d: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = x_3d.shape[0]
        e_out, n_out = self.i_net(x_3d)
        y_hat = self.m_net(x_3d, e_out, n_out).reshape(bsz, -1)
        return y_hat, e_out.reshape(bsz, -1), n_out.reshape(bsz, -1)

    def forward(self, x_3d: torch.Tensor) -> torch.Tensor:
        y_hat, _, _ = self.forward_with_branches(x_3d)
        return y_hat


def instantiate_model(
    model_name: str,
    legacy_root: Path,
    device: torch.device,
    **model_kwargs,
) -> nn.Module:
    """Instantiate an uninitialized architecture matching the exact benchmark definition."""
    if model_name in _NEW_REPRO_CLASSES:
        return _NEW_REPRO_CLASSES[model_name](**model_kwargs).to(device)
    if model_kwargs:
        raise TypeError(f"Unexpected model options for {model_name}: {tuple(model_kwargs)}")
    _ensure_legacy_models_on_path(legacy_root)
    if model_name == "EEGIFNet":
        from EEGIFNet import MA_INet, MA_MNet
        return EEGIFNetBundle(MA_INet(), MA_MNet()).to(device)
    if model_name == "STAND_Net":
        return STANDNet().to(device)
    if model_name == "EEGDfus":
        return EEGDfusDDPM(feats=64, signal_length=512, num_steps=50, beta_start=0.001, beta_end=0.2, schedule="quadratic").to(device)
    if model_name == "BandRouteNet":
        cfg = BandRouteNetConfig(fs=256.0, signal_length=512)
        return BandRouteNet(cfg).to(device)
    if model_name == "DenoFlow_1D":
        return RectifiedFlowDenoiser(
            n_channels=1, window_size=512, steps=4,
            pre_channels=16, base_channels=48, temporal_kernel=16,
            temporal_layers=2, num_transformer_layers=4, nhead=8,
            dim_feedforward=512, dropout=0.1,
        ).to(device)
    if model_name == "Diff_ADN":
        return DiffADN().to(device)
    if model_name == "MTGNet":
        return MTGNet().to(device)
    if model_name in _LEGACY_MODEL_META:
        meta = _LEGACY_MODEL_META[model_name]
        mod = importlib.import_module(meta["module"])
        cls = getattr(mod, meta["class"])
        m = cls(**meta["kwargs"]).to(device)
        if model_name == "CT_DCENet":
            m._INFER_CHUNK = 32
        return m
    raise ValueError(f"Unsupported model_name: {model_name!r}")


def load_pretrained_eegdn_model(
    model_name: str,
    artifact: str,
    *,
    legacy_root: Path,
    mtb_root: Path,
    device: torch.device,
    weights_only: bool = True,
    **model_kwargs,
) -> nn.Module:
    """Load the official EEGdenoiseNet-pretrained model for a given (model_name, artifact)."""
    weights_dir = paths().weights_root if Path(mtb_root).resolve() == package_root() else Path(mtb_root) / "weights"
    model = instantiate_model(model_name, legacy_root, device, **model_kwargs)
    if model_name in NEW_REPRO_8_MODELS:
        p = weights_dir / model_name.lower() / f"{artifact}_{model_name}_best.pt"
        ck = torch.load(str(p), map_location=device, weights_only=weights_only)
        sd = ck.get("ema_state_dict") or ck.get("state_dict") or ck
        if model_name == "ASNet":
            # Author checkpoints include two unused layers in each DCBlock.
            # The top-level PReLU_2 is active and must still load strictly.
            sd = {
                k: v for k, v in sd.items()
                if not (k.startswith("TCBs.") and (".PReLU_2." in k or ".norm_2." in k))
            }
        model.load_state_dict(sd, strict=True)
        return model.eval()
    ckpt_legacy = weights_dir / "denoisers"

    if model_name == "EEGIFNet":
        assert isinstance(model, EEGIFNetBundle)
        p_i = ckpt_legacy / f"{artifact}_INet_best.pkl"
        p_m = ckpt_legacy / f"{artifact}_MNet_best.pkl"
        model.i_net.load_state_dict(torch.load(str(p_i), map_location=device, weights_only=True))
        model.m_net.load_state_dict(torch.load(str(p_m), map_location=device, weights_only=True))
        return model.eval()

    if model_name == "STAND_Net":
        p = weights_dir / "standnet" / f"{artifact}_STAND_Net_best.pt"
        load_standnet_state_dict(model, p, device)
        return model.eval()

    if model_name == "EEGDfus":
        p = weights_dir / "eegdfus" / f"{artifact}_EEGDfus_best.pt"
        ck = torch.load(str(p), map_location=device, weights_only=False)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        model.load_state_dict(sd, strict=True)
        return model.eval()

    if model_name == "BandRouteNet":
        p = weights_dir / "bandroutenet" / f"{artifact}.pt"
        ck = torch.load(str(p), map_location=device, weights_only=False)
        sd = ck.get("state_dict") or ck
        model.load_state_dict(sd, strict=True)
        return model.eval()

    if model_name == "DenoFlow_1D":
        p = weights_dir / "denoflow1d" / f"{artifact}_DenoFlow_1D_best.pt"
        ck = torch.load(str(p), map_location=device, weights_only=False)
        sd = ck.get("state_dict") or ck
        model.load_state_dict(sd, strict=True)
        return model.eval()

    if model_name == "Diff_ADN":
        p = weights_dir / "diff_adn" / f"{artifact}_Diff_ADN_best.pt"
        ck = torch.load(str(p), map_location=device, weights_only=False)
        sd = ck.get("ema_state_dict") or ck.get("state_dict") or ck
        model.load_state_dict(sd, strict=True)
        return model.eval()

    if model_name == "MTGNet":
        p = weights_dir / "mtgnet" / f"{artifact}_MTGNet_best.pt"
        ck = torch.load(str(p), map_location=device, weights_only=False)
        sd = ck.get("state_dict") or ck
        model.load_state_dict(sd, strict=True)
        return model.eval()

    p = ckpt_legacy / f"{artifact}_{model_name}_best.pkl"
    sd = torch.load(str(p), map_location=device, weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    model.load_state_dict(sd, strict=True)
    return model.eval()


def forward_1d_model(
    model: nn.Module,
    model_name: str,
    x_2d: torch.Tensor,
    *,
    ddim_steps: int = 25,
    ddim_eta: float = 1.0,
    ddim_k_avg: int = 2,
    use_amp: bool = False,
    ode_steps: int = 4,
    ode_method: str = "heun",
    task_ddim_steps: Optional[int] = None,
    task_ddim_eta: float = 0.0,
    task_sampler: str = "ddim",
    label: Optional[torch.Tensor] = None,
    seed: int = 0,
) -> torch.Tensor:
    """Unified [B, 512] -> [B, 512] inference forward pass for any of the 11 architectures."""
    bsz = x_2d.shape[0]
    amp_on = bool(use_amp) and x_2d.device.type == "cuda"
    if model_name == "E4D":
        return model.denoise_ode(x_2d, steps=ode_steps, method=ode_method, seed=seed, use_amp=amp_on)
    if model_name == "TaskEEGDiT":
        if task_sampler == "ddpm":
            return model.denoise_ddpm(x_2d, seed=seed, label=label, use_amp=amp_on)
        if task_sampler != "ddim":
            raise ValueError(f"Unsupported TaskEEGDiT sampler: {task_sampler}")
        steps = min(ddim_steps, 10) if task_ddim_steps is None else task_ddim_steps
        return model.denoise_ddim(
            x_2d, ddim_steps=steps, eta=task_ddim_eta, seed=seed, label=label, use_amp=amp_on
        )
    if model_name == "EEGDfus":
        assert isinstance(model, EEGDfusDDPM)
        return model.denoise_ddim(
            x_2d, ddim_steps=ddim_steps, eta=ddim_eta, k_avg=ddim_k_avg, seed=0, use_amp=amp_on
        ).reshape(bsz, -1)
    amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast("cuda", enabled=amp_on, dtype=amp_dtype):
        if model_name == "CT_DCENet":
            out = model.denoise(x_2d)
        elif model_name == "EEGDnet":
            out = model(x_2d)
        elif model_name == "BandRouteNet":
            out = model(x_2d.unsqueeze(1))["y_hat"]
        elif model_name == "EEGIFNet":
            out = model(x_2d.unsqueeze(1))
        elif model_name == "STAND_Net":
            out = model(x_2d)
        elif model_name == "DenoFlow_1D":
            assert isinstance(model, RectifiedFlowDenoiser)
            out = model.sample(x_2d[:, None, None, :], steps=4).squeeze(1).squeeze(1)
        elif model_name in NEW_REPRO_8_MODELS:
            out = model(x_2d)
        elif model_name in ("Diff_ADN", "MTGNet"):
            out = model(x_2d)
        else:
            out = model(x_2d.unsqueeze(1))
            if isinstance(out, (list, tuple)):
                out = out[0]
    return out.float().reshape(bsz, -1)


class UnifiedSingleChannelDenoiser(BaseDenoiser):
    """Single clean plugin wrapper supporting BOTH Zero-Shot (oracle) & Fine-Tuned (blind) for all 11 models."""

    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model_name: str,
        *,
        blind_model: Optional[nn.Module] = None,
        oracle_models: Optional[Dict[str, nn.Module]] = None,
        name: Optional[str] = None,
        device: str = "cuda",
        denoiser_sfreq: float = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        norm_mode: str = "per_channel",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        ddim_steps: int = 25,
        ddim_eta: float = 1.0,
        ddim_k_avg: int = 2,
        use_amp: Optional[bool] = None,
        batch_windows: Optional[int] = None,
    ) -> None:
        if blind_model is None and not oracle_models:
            raise ValueError("Provide either blind_model or oracle_models")
        self.model_name = model_name
        self.name = name or model_name
        self.mode = "blind" if blind_model is not None else "oracle_artifact"
        self.device = device
        self._blind_model = blind_model
        self._oracle_models = oracle_models or {}
        self.denoiser_sfreq = float(denoiser_sfreq)
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.norm_mode = str(norm_mode)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.passband_order = int(passband_order)
        self.ddim_steps = int(ddim_steps)
        self.ddim_eta = float(ddim_eta)
        self.ddim_k_avg = int(ddim_k_avg)
        defaults = MODEL_TRAIN_DEFAULTS.get(model_name, {"amp": False, "infer_batch": 512})
        self.use_amp = bool(defaults["amp"]) if use_amp is None else bool(use_amp)
        self.batch_windows = int(defaults["infer_batch"]) if batch_windows is None else int(batch_windows)

    def _select_model(self, artifact_type: Optional[str]) -> nn.Module:
        if self._blind_model is not None:
            return self._blind_model
        key = artifact_type if (artifact_type in self._oracle_models) else "EOG"
        return self._oracle_models[key]

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del channel_names, task
        arr = np.asarray(x, dtype=np.float32)
        orig_len = arr.shape[-1]
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )

        work = _resample_last_axis(arr, float(sfreq), self.denoiser_sfreq)
        model = self._select_model(artifact_type)
        model.eval()
        dev = next(model.parameters()).device

        if self.norm_mode == "trial_rms":
            scale = np.sqrt(np.mean(np.square(work), axis=(1, 2), keepdims=True))
            scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
            work_in = work / scale
            std_flag = False
        elif self.norm_mode == "per_channel":
            scale = None
            work_in = work
            std_flag = True
        else:
            raise ValueError(f"Unsupported norm_mode: {self.norm_mode!r}")

        def _win_fn(flat_2d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                inp = torch.from_numpy(np.ascontiguousarray(flat_2d, dtype=np.float32)).to(dev)
                out = forward_1d_model(
                    model,
                    self.model_name,
                    inp,
                    ddim_steps=self.ddim_steps,
                    ddim_eta=self.ddim_eta,
                    ddim_k_avg=self.ddim_k_avg,
                    use_amp=self.use_amp,
                )
                return out.detach().cpu().numpy().astype(np.float32)

        out_work = overlap_add_1d(
            work_in,
            _win_fn,
            window_size=self.window_size,
            hop_size=self.hop_size,
            standardize=std_flag,
            batch_windows=self.batch_windows,
        )
        if scale is not None:
            out_work = (out_work * scale).astype(np.float32)

        out = _resample_last_axis(out_work, self.denoiser_sfreq, float(sfreq), target_len=orig_len)
        if self.passband_hz is not None:
            out = apply_zero_phase_bandpass(
                out, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )
        return out.astype(np.float32)

    def count_parameters(self) -> Optional[int]:
        m = self._blind_model or next(iter(self._oracle_models.values()))
        return int(sum(p.numel() for p in m.parameters()))


def build_zeroshot_denoiser(
    model_name: str,
    *,
    legacy_root: Path,
    mtb_root: Path,
    device: str,
    passband_hz: Optional[Tuple[float, float]] = None,
    norm_mode: str = "per_channel",
    ddim_steps: int = 25,
    ddim_eta: float = 1.0,
    ddim_k_avg: int = 2,
    name: Optional[str] = None,
    fixed_artifact: Optional[str] = None,
) -> UnifiedSingleChannelDenoiser:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    oracle = {
        art: load_pretrained_eegdn_model(
            model_name, art, legacy_root=legacy_root, mtb_root=mtb_root, device=dev
        )
        for art in ((fixed_artifact,) if fixed_artifact else ARTIFACTS)
    }
    return UnifiedSingleChannelDenoiser(
        model_name,
        oracle_models=None if fixed_artifact else oracle,
        blind_model=oracle[fixed_artifact] if fixed_artifact else None,
        name=name or f"{model_name}_ZS",
        device=device,
        passband_hz=passband_hz,
        norm_mode=norm_mode,
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        ddim_k_avg=ddim_k_avg,
    )


def finetune_blind_denoiser(
    model_name: str,
    sample_1d_batch_fn: Callable[[int], Tuple[np.ndarray, np.ndarray]],
    *,
    legacy_root: Path,
    mtb_root: Path,
    device: str,
    passband_hz: Optional[Tuple[float, float]],
    norm_mode: str = "per_channel",
    spec_weight: float = 0.25,
    spec_bands_hz: Optional[Sequence[Tuple[float, float]]] = None,
    steps: Optional[int] = None,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    seed: int = 42,
    tag: str = "FT",
    ddim_steps: int = 25,
    ddim_eta: float = 1.0,
    ddim_k_avg: int = 2,
    ckpt_path: Optional[Path] = None,
    name: Optional[str] = None,
) -> Tuple[UnifiedSingleChannelDenoiser, Dict[str, object]]:
    """Fine-tune any of the 11 published architectures from EEGdenoiseNet pretrained init."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    defaults = MODEL_TRAIN_DEFAULTS[model_name]
    n_steps = int(defaults["steps"] if steps is None else steps)
    bsz = int(defaults["batch_size"] if batch_size is None else batch_size)
    lr_val = float(defaults["lr"] if lr is None else lr)
    use_amp = bool(defaults["amp"]) and dev.type == "cuda"

    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        model = instantiate_model(model_name, legacy_root, dev)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        den = UnifiedSingleChannelDenoiser(
            model_name,
            blind_model=model,
            name=name or f"{model_name}_FT",
            device=device,
            passband_hz=passband_hz,
            norm_mode=norm_mode,
            ddim_steps=ddim_steps,
            ddim_eta=ddim_eta,
            ddim_k_avg=ddim_k_avg,
        )
        return den, {"reused_ckpt": True, "num_parameters": den.count_parameters(), **ck.get("train_stats", {})}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Initialize from EEGdenoiseNet pretrained EOG checkpoint (universal EEG prior)
    model = load_pretrained_eegdn_model(
        model_name, "EOG", legacy_root=legacy_root, mtb_root=mtb_root, device=dev
    )
    model.train()

    ema_model = copy.deepcopy(model).eval() if model_name in ("EEGDfus", "E4D", "TaskEEGDiT") else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    brn_loss = BandRouteLoss(model.cfg, model.band_decomp) if model_name == "BandRouteNet" else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr_val, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr_val * 0.02)
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    t0 = time.time()
    ema_loss = 0.0
    for step in range(1, n_steps + 1):
        model.train()
        c_np, n_np = sample_1d_batch_fn(bsz)
        # c_np, n_np: [B, 512]
        clean_2d = torch.from_numpy(np.ascontiguousarray(c_np, dtype=np.float32)).to(dev, non_blocking=True)
        noisy_2d = torch.from_numpy(np.ascontiguousarray(n_np, dtype=np.float32)).to(dev, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if model_name == "EEGDfus":
                assert isinstance(model, EEGDfusDDPM)
                loss = model.training_loss(clean_2d, noisy_2d)
            elif model_name in ("E4D", "TaskEEGDiT"):
                loss = model.training_loss(clean_2d, noisy_2d)
            elif model_name == "DenoFlow_1D":
                assert isinstance(model, RectifiedFlowDenoiser)
                c4 = clean_2d[:, None, None, :]
                n4 = noisy_2d[:, None, None, :]
                v_pred, v_true = model.velocity_target(c4, n4)
                x_hat = model.rollout(n4, steps=2)
                loss = F.mse_loss(v_pred, v_true) + F.mse_loss(x_hat, c4)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        x_hat.float().squeeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "Diff_ADN":
                assert isinstance(model, DiffADN)
                loss = model.compute_training_loss(clean_2d, noisy_2d, sfreq=256.0, is_emg=False)["loss"]
            elif model_name == "MTGNet":
                assert isinstance(model, MTGNet)
                loss = model.compute_training_loss(clean_2d, noisy_2d, train_guidance=False)["loss"]
            elif model_name == "BandRouteNet":
                out_d = model(noisy_2d.unsqueeze(1))
                loss = brn_loss(out_d, clean_2d.unsqueeze(1))["loss"]
                y_hat = out_d["y_hat"].squeeze(1)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "EEGIFNet":
                assert isinstance(model, EEGIFNetBundle)
                y_hat, e_out, n_out = model.forward_with_branches(noisy_2d.unsqueeze(1))
                loss = (
                    F.mse_loss(y_hat, clean_2d)
                    + 0.5 * F.mse_loss(e_out, clean_2d)
                    + 0.5 * F.mse_loss(n_out, noisy_2d - clean_2d)
                )
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "CT_DCENet":
                heads = model(noisy_2d)
                y_hat = model.denoise(noisy_2d)
                loss = F.mse_loss(y_hat, clean_2d) + 0.25 * sum(F.mse_loss(h, clean_2d) for h in heads) / len(heads)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            else:
                if model_name in NEW_REPRO_8_MODELS:
                    y_hat = model(noisy_2d).reshape(bsz, -1)
                elif model_name == "EEGDnet":
                    y_hat = model(noisy_2d).reshape(bsz, -1)
                elif model_name == "STAND_Net":
                    y_hat = model(noisy_2d).reshape(bsz, -1)
                else:
                    raw_out = model(noisy_2d.unsqueeze(1))
                    if isinstance(raw_out, (list, tuple)):
                        raw_out = raw_out[0]
                    y_hat = raw_out.reshape(bsz, -1)
                loss = F.mse_loss(y_hat, clean_2d)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if ema_model is not None:
            with torch.no_grad():
                for pe, ps in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(0.995).add_(ps.data, alpha=0.005)

        val = float(loss.item())
        ema_loss = 0.98 * ema_loss + 0.02 * val if step > 1 else val
        if step % 500 == 0 or step == n_steps:
            print(f"[{tag}:{model_name}] step {step}/{n_steps} loss={ema_loss:.5f} t={time.time()-t0:.1f}s", flush=True)

    eval_model = (ema_model if ema_model is not None else model).eval()
    train_stats: Dict[str, object] = {
        "train_seconds": round(time.time() - t0, 2),
        "steps": n_steps,
        "batch_size": bsz,
        "lr": lr_val,
        "spec_weight": float(spec_weight),
        "norm_mode": norm_mode,
        "passband_hz": list(passband_hz) if passband_hz else None,
        "final_ema_loss": round(ema_loss, 5),
        "num_parameters": int(sum(p.numel() for p in eval_model.parameters())),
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

    den = UnifiedSingleChannelDenoiser(
        model_name,
        blind_model=eval_model,
        name=name or f"{model_name}_FT",
        device=device,
        passband_hz=passband_hz,
        norm_mode=norm_mode,
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        ddim_k_avg=ddim_k_avg,
    )
    return den, train_stats
