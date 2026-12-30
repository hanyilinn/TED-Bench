"""
Unified Denoiser Inference Interface
=====================================
All denoising models behind a single `denoise(signal, model_name, noise_type)` API.

Model catalog (11 distinct architectures x 4 noise types = 44 checkpoints, or
48 files counting EEGIFNet's two sub-networks INet+MNet):
  SimpleCNN, ComplexCNN, NovelCNN, ResCNN, FCNN,
  EEGDiR, EEGDnet, CT_DCENet, DuoCL, GCTNet,
  EEGIFNet (INet + MNet bundled as one denoiser)

Key design decisions:
  - Single-channel inference: each EEG channel is denoised independently
  - Models expect different input lengths (500/512/1000), handled via resampling
  - All models output the same length as input after denoising
"""
import os
import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List

# Add project root
from mtb_eeg.config import paths
_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT / "denoisers" / "models"))
sys.path.insert(0, str(_PROJ_ROOT / "utils"))


# ==============================================================================
# Model Registry — maps (model_name, noise_type) → (model_class, input_length, init_kwargs)
# ==============================================================================

# Lazy imports to avoid loading all models at startup
_MODEL_META: Dict[str, dict] = {
    # All training scripts use data_num=512
    "FCNN":         {"input_len": 512,  "module": "Basic_models", "class": "FCNN",         "kwargs": {"data_num": 512}},
    "SimpleCNN":    {"input_len": 512,  "module": "Basic_models", "class": "SimpleCNN",    "kwargs": {"data_num": 512}},
    "ResCNN":       {"input_len": 512,  "module": "Basic_models", "class": "ResCNN",       "kwargs": {"data_num": 512}},
    "NovelCNN":     {"input_len": 512,  "module": "Basic_models", "class": "NovelCNN",     "kwargs": {"data_num": 512}},
    "ComplexCNN":   {"input_len": 512,  "module": "network",      "class": "Complex_CNN",  "kwargs": {}},
    "DuoCL":        {"input_len": 512,  "module": "DuoCL",        "class": "DuoCL",        "kwargs": {"data_num": 512}},
    "GCTNet":       {"input_len": 512,  "module": "GCTNet",       "class": "GCTNet",        "kwargs": {}},
    "EEGDnet":      {"input_len": 512,  "module": "EEGDnet",      "class": "DeT",           "kwargs": {}},
    "CT_DCENet":    {"input_len": 512,  "module": "CT_DCENet",    "class": "CT_DCENet",    "kwargs": {}},
    "EEGDiR":       {"input_len": 512,  "module": "EEGDiR",       "class": "DiR",           "kwargs": {}},
}

# EEGIFNet requires two sub-networks
_EEGIFNET_META = {
    "input_len": 512,
    "module": "EEGIFNet",
    "i_class": "MA_INet",
    "m_class": "MA_MNet",
}

# Noise types used in checkpoint naming
_NOISE_TYPES = ["motion", "EMG", "EOG", "ECG"]


def _get_checkpoint_path(model_name: str, noise_type: str) -> Path:
    """Map (model_name, noise_type) to checkpoint file."""
    ckpt_dir = paths().weights_root / "denoisers"

    # EEGIFNet has special naming: {noise}_INet_best.pkl + {noise}_MNet_best.pkl
    if model_name == "EEGIFNet":
        i_path = ckpt_dir / f"{noise_type}_INet_best.pkl"
        m_path = ckpt_dir / f"{noise_type}_MNet_best.pkl"
        return i_path, m_path

    # Standard naming: {noise}_{Model}_best.pkl
    ckpt_name = f"{noise_type}_{model_name}_best.pkl"
    return ckpt_dir / ckpt_name


def _load_model(model_name: str, noise_type: str, device: torch.device):
    """Load a single denoising model with trained weights."""
    if model_name == "EEGIFNet":
        return _load_eegifnet(noise_type, device)

    meta = _MODEL_META[model_name]
    # Dynamic import
    mod = __import__(meta["module"], fromlist=[meta["class"]])
    ModelClass = getattr(mod, meta["class"])
    model = ModelClass(**meta["kwargs"])
    model = model.to(device)

    ckpt_path = _get_checkpoint_path(model_name, noise_type)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def _load_eegifnet(noise_type: str, device: torch.device):
    """Load EEGIFNet (I_net + M_net) pair."""
    from EEGIFNet import MA_INet, MA_MNet

    i_path, m_path = _get_checkpoint_path("EEGIFNet", noise_type)
    if not i_path.exists() or not m_path.exists():
        raise FileNotFoundError(f"EEGIFNet checkpoints not found: {i_path}, {m_path}")

    i_net = MA_INet().to(device)
    m_net = MA_MNet().to(device)
    i_net.load_state_dict(torch.load(str(i_path), map_location=device, weights_only=True))
    m_net.load_state_dict(torch.load(str(m_path), map_location=device, weights_only=True))
    i_net.eval()
    m_net.eval()
    return (i_net, m_net)


# ==============================================================================
# Denoiser Cache — load once, reuse
# ==============================================================================

_denoiser_cache: Dict[Tuple[str, str], object] = {}


def get_denoiser(model_name: str, noise_type: str, device: torch.device = None):
    """Get or load a cached denoiser."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    key = (model_name, noise_type)
    if key not in _denoiser_cache:
        _denoiser_cache[key] = _load_model(model_name, noise_type, device)
    return _denoiser_cache[key]


def clear_cache():
    """Clear the denoiser cache to free GPU memory."""
    _denoiser_cache.clear()
    torch.cuda.empty_cache()


# ==============================================================================
# Core Inference API
# ==============================================================================

def _resample_to_model_length(signal: torch.Tensor, target_len: int) -> torch.Tensor:
    """Resample signal from its current length to the model's expected length."""
    # signal: [batch, channels, time] or [batch, time]
    current_len = signal.shape[-1]
    if current_len == target_len:
        return signal

    # Use simple linear interpolation via torch
    if signal.dim() == 3:
        # [B, C, T] → flatten channels into batch for 1D interpolation
        B, C, T = signal.shape
        signal = signal.reshape(B * C, 1, T)  # [B*C, 1, T] — 3D, valid for 'linear' mode
        signal = nn.functional.interpolate(signal, size=target_len, mode="linear", align_corners=False)
        signal = signal.reshape(B, C, target_len)
    else:
        signal = signal.unsqueeze(1)
        signal = nn.functional.interpolate(signal, size=target_len, mode="linear", align_corners=False)
        signal = signal.squeeze(1)
    return signal


@torch.no_grad()
def _denoise_flat_batch(
    signal: torch.Tensor,
    model_name: str,
    noise_type: str,
    device: torch.device = None,
) -> torch.Tensor:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if signal.dim() != 2:
        raise ValueError("single-channel denoiser input must be [batch, time]")

    model = get_denoiser(model_name, noise_type, device)
    original_len = signal.shape[-1]
    signal = signal.float().to(device, non_blocking=True)

    # Get model's expected input length
    if model_name == "EEGIFNet":
        target_len = 512
    else:
        target_len = _MODEL_META[model_name]["input_len"]

    # Resample if needed
    x = _resample_to_model_length(signal, target_len)  # [B, T_target]

    # Prepare input: explicit per-model dispatch (mirrors the validated
    # inference_finetuned._model_forward_ft). A blanket try/except probe is
    # not used here: CT_DCENet.forward returns a list of raw head outputs,
    # so its ensemble denoise() must be called explicitly.
    if isinstance(model, tuple):
        # EEGIFNet: (I_net, M_net)
        i_net, m_net = model
        x_in = x.unsqueeze(1).float().to(device)  # [B, 1, T]
        e_out, n_out = i_net(x_in)
        out = m_net(x_in, e_out, n_out)  # [B, T]
        if out.dim() == 3:
            out = out.squeeze(1)
    elif model_name == "CT_DCENet":
        # forward() returns a list of 4 raw head outputs; the integrated
        # denoising result is produced by the denoise() pipeline.
        x_in = x.float().to(device)  # [B, T]
        out = model.denoise(x_in)
    elif model_name in ("EEGDnet", "FCNN"):
        # Flattened-input models.
        x_in = x.float().to(device)  # [B, T]
        out = model(x_in)
    else:
        # SimpleCNN, ResCNN, NovelCNN, ComplexCNN, DuoCL, GCTNet, EEGDiR.
        x_in = x.unsqueeze(1).float().to(device)  # [B, 1, T]
        out = model(x_in)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 3:
            out = out.squeeze(1)

    # Resample back to original length
    if out.shape[-1] != original_len:
        out = _resample_to_model_length(out, original_len)

    return out


@torch.no_grad()
def denoise_single_channel(
    signal: torch.Tensor,
    model_name: str,
    noise_type: str,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Denoise a single-channel EEG segment.

    Args:
        signal: [batch_size, time_points] — noisy single-channel EEG
        model_name: e.g., "SimpleCNN", "FCNN", "EEGIFNet"
        noise_type: e.g., "EOG", "EMG", "motion", "ECG"

    Returns:
        denoised: [batch_size, time_points] — same length as input
    """
    return _denoise_flat_batch(signal, model_name, noise_type, device).cpu()


@torch.no_grad()
def denoise_multichannel(
    eeg_data: torch.Tensor,
    model_name: str,
    noise_type: str,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Denoise multi-channel EEG with channels flattened into the batch.

    Args:
        eeg_data: [batch_size, n_channels, time_points]
        model_name: denoiser name
        noise_type: noise category

    Returns:
        denoised: [batch_size, n_channels, time_points]
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if eeg_data.dim() != 3:
        raise ValueError("multi-channel denoiser input must be [batch, channel, time]")

    B, C, T = eeg_data.shape
    flat = eeg_data.reshape(B * C, T)
    denoised = _denoise_flat_batch(flat, model_name, noise_type, device)
    return denoised.reshape(B, C, T).cpu()


def list_available_denoisers() -> Dict[str, List[str]]:
    """Return {model_name: [available noise_types]} for all checkpoints."""
    ckpt_dir = paths().weights_root / "denoisers"
    available = {}

    for model in list(_MODEL_META.keys()):
        noises = []
        for noise in _NOISE_TYPES:
            ckpt = _get_checkpoint_path(model, noise)
            if isinstance(ckpt, tuple):
                if all(p.exists() for p in ckpt):
                    noises.append(noise)
            elif ckpt.exists():
                noises.append(noise)
        if noises:
            available[model] = noises

    # Check EEGIFNet
    eegifnet_noises = []
    for noise in _NOISE_TYPES:
        i_path, m_path = _get_checkpoint_path("EEGIFNet", noise)
        if i_path.exists() and m_path.exists():
            eegifnet_noises.append(noise)
    if eegifnet_noises:
        available["EEGIFNet"] = eegifnet_noises

    return available


if __name__ == "__main__":
    print("Available denoisers:")
    for model, noises in list_available_denoisers().items():
        print(f"  {model}: {noises}")

    # Quick smoke test
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.randn(4, 1000)  # 4 trials, 1000 time points
    try:
        out = denoise_single_channel(x, "FCNN", "EOG", device)
        print(f"\nSmoke test FCNN: {x.shape} → {out.shape} ✓")
    except Exception as e:
        print(f"\nSmoke test FCNN: {e}")
