"""
Fine-Tuned Denoiser Inference
==============================

Loads fine-tuned denoisers from checkpoints_finetuned/ (NEVER touches original checkpoints).
Same interface as denoisers/inference.py but task-specific.

Key Function:
    get_finetuned_denoiser(model_name, noise_type, task_name, device)
        -> Returns the fine-tuned model ready for inference.

Usage:
    from denoisers.inference_finetuned import (
        get_finetuned_denoiser,
        denoise_multichannel_ft,
        list_ft_denoisers,
    )

    # Load fine-tuned model
    model = get_finetuned_denoiser("FCNN", "EOG", "mi_bci", device)

    # Denoise multi-channel EEG
    denoised = denoise_multichannel_ft(noisy_eeg, "FCNN", "EOG", "mi_bci", device)

    # List available fine-tuned denoisers for a task
    available = list_ft_denoisers("mi_bci")
"""
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))
sys.path.insert(0, str(_PROJ_ROOT / "denoisers" / "models"))
sys.path.insert(0, str(_PROJ_ROOT / "utils"))

# Reuse metadata and helpers from the original inference module
from denoisers.inference import (
    _MODEL_META,
    _EEGIFNET_META,
    _resample_to_model_length,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_FINETUNED_DIR = _PROJ_ROOT / "denoisers" / "checkpoints_finetuned"
_NOISE_TYPES = ["motion", "EMG", "EOG", "ECG"]


# ==============================================================================
# Checkpoint Path Resolution
# ==============================================================================

def _get_ft_checkpoint_path(
    model_name: str,
    noise_type: str,
    task_name: str,
) -> Path:
    """
    Resolve fine-tuned checkpoint path(s) for a given (task, noise, model).

    Returns:
        Single Path for standard models; (Path, Path) tuple for EEGIFNet.
    """
    ckpt_dir = _FINETUNED_DIR / task_name

    if model_name == "EEGIFNet":
        i_path = ckpt_dir / f"{noise_type}_INet_finetuned.pkl"
        m_path = ckpt_dir / f"{noise_type}_MNet_finetuned.pkl"
        return (i_path, m_path)

    return ckpt_dir / f"{noise_type}_{model_name}_finetuned.pkl"


# ==============================================================================
# Model Loading
# ==============================================================================

def _load_ft_model(
    model_name: str,
    noise_type: str,
    task_name: str,
    device: torch.device,
):
    """
    Load a fine-tuned model from checkpoints_finetuned/{task_name}/.

    Args:
        model_name: Denoiser name.
        noise_type: Noise type (EOG, EMG, ECG, motion).
        task_name: Task identifier (mi_bci, emotion, sleep, epilepsy, erp).
        device: torch device.

    Returns:
        Model instance, or (i_net, m_net) tuple for EEGIFNet.
        Model is set to eval mode.

    Raises:
        FileNotFoundError: if fine-tuned checkpoint does not exist.
    """
    if model_name == "EEGIFNet":
        from EEGIFNet import MA_INet, MA_MNet

        i_path, m_path = _get_ft_checkpoint_path(model_name, noise_type, task_name)
        missing = []
        if not i_path.exists():
            missing.append(str(i_path))
        if not m_path.exists():
            missing.append(str(m_path))
        if missing:
            raise FileNotFoundError(
                f"Fine-tuned EEGIFNet checkpoints not found for "
                f"task={task_name}, noise={noise_type}: {missing}\n"
                f"Run `python denoisers/finetune_all.py --task {task_name}` first.")

        i_net = MA_INet().to(device)
        m_net = MA_MNet().to(device)
        i_net.load_state_dict(torch.load(str(i_path), map_location=device,
                                         weights_only=True))
        m_net.load_state_dict(torch.load(str(m_path), map_location=device,
                                         weights_only=True))
        i_net.eval()
        m_net.eval()
        return (i_net, m_net)

    # Standard models
    if model_name not in _MODEL_META:
        raise ValueError(
            f"Unknown model '{model_name}'. Available: {list(_MODEL_META.keys())} + EEGIFNet")

    meta = _MODEL_META[model_name]
    mod = __import__(meta["module"], fromlist=[meta["class"]])
    ModelClass = getattr(mod, meta["class"])
    model = ModelClass(**meta["kwargs"]).to(device)

    ckpt_path = _get_ft_checkpoint_path(model_name, noise_type, task_name)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Fine-tuned checkpoint not found: {ckpt_path}\n"
            f"Run `python denoisers/finetune_all.py --task {task_name}` first.")

    model.load_state_dict(torch.load(str(ckpt_path), map_location=device,
                                     weights_only=True))
    model.eval()
    return model


# ==============================================================================
# Cache
# ==============================================================================

# Cache key: (model_name, noise_type, task_name, device_str)
_ft_cache: Dict[Tuple, object] = {}


def get_finetuned_denoiser(
    model_name: str,
    noise_type: str,
    task_name: str,
    device: torch.device = None,
):
    """
    Get or load a cached fine-tuned denoiser.

    This is the primary API function for loading fine-tuned models.

    Args:
        model_name: Denoiser name (FCNN, SimpleCNN, ResCNN, NovelCNN, ComplexCNN,
                    DuoCL, GCTNet, EEGDnet, CT_DCENet, EEGDiR, EEGIFNet).
        noise_type: Noise category (EOG, EMG, ECG, motion).
        task_name: Task identifier (mi_bci, emotion, sleep, epilepsy, erp).
        device: torch.device (auto-detect if None).

    Returns:
        Model instance, or (i_net, m_net) tuple for EEGIFNet, in eval mode.

    Raises:
        FileNotFoundError: if no fine-tuned checkpoint exists for this combination.

    Example:
        model = get_finetuned_denoiser("FCNN", "EOG", "mi_bci")
        # Use model for inference...
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device_str = str(device)
    key = (model_name, noise_type, task_name, device_str)

    if key not in _ft_cache:
        _ft_cache[key] = _load_ft_model(model_name, noise_type, task_name, device)

    return _ft_cache[key]


def clear_ft_cache():
    """Clear the fine-tuned denoiser cache to free GPU memory."""
    _ft_cache.clear()
    torch.cuda.empty_cache()


# ==============================================================================
# Model Forward Dispatch (shared by all inference functions)
# ==============================================================================

@torch.no_grad()
def _model_forward_ft(
    model,
    model_name: str,
    x: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """
    Unified forward pass for all fine-tuned denoiser models.

    Args:
        model: model instance or (i_net, m_net) for EEGIFNet.
        model_name: model identifier.
        x: [B, T] input tensor (on CPU, will be moved to device).
        device: target torch device.

    Returns:
        [B, T] denoised output tensor (on CPU).
    """
    if model_name == "EEGIFNet":
        i_net, m_net = model
        x_in = x.unsqueeze(1).float().to(device)   # [B, 1, T]
        e_out, n_out = i_net(x_in)
        out = m_net(x_in, e_out, n_out)             # [B, T]
        if out.dim() == 3:
            out = out.squeeze(1)

    elif model_name == "CT_DCENet":
        # CT_DCENet has a special `denoise` method (forward returns head list)
        x_in = x.float().to(device)                 # [B, T] flat
        out = model.denoise(x_in)

    elif model_name in ("EEGDnet", "FCNN"):
        # DeT and FCNN expect flat [B, T] input
        x_in = x.float().to(device)                 # [B, T] flat
        out = model(x_in)

    else:
        # SimpleCNN, ResCNN, NovelCNN, ComplexCNN, DuoCL, GCTNet, EEGDiR
        # These expect [B, 1, T] input
        x_in = x.unsqueeze(1).float().to(device)    # [B, 1, T]
        out = model(x_in)
        if isinstance(out, (list, tuple)):
            out = out[0]
        if out.dim() == 3:
            out = out.squeeze(1)

    return out.cpu()


# ==============================================================================
# Core Inference -- Single-Channel
# ==============================================================================

@torch.no_grad()
def denoise_single_channel_ft(
    signal: torch.Tensor,
    model_name: str,
    noise_type: str,
    task_name: str,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Denoise a single-channel EEG segment using a fine-tuned model.

    Args:
        signal: [batch_size, time_points] -- noisy single-channel EEG.
        model_name: Denoiser name.
        noise_type: Noise category.
        task_name: Task identifier.
        device: torch.device (auto-detect if None).

    Returns:
        denoised: [batch_size, time_points] -- same length as input.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_finetuned_denoiser(model_name, noise_type, task_name, device)
    original_len = signal.shape[-1]

    # Determine target input length for this model
    if model_name == "EEGIFNet":
        target_len = 512
    else:
        target_len = _MODEL_META[model_name]["input_len"]

    # Resample to model's expected length if needed
    x = _resample_to_model_length(signal, target_len)  # [B, T_target]

    # Forward pass
    out = _model_forward_ft(model, model_name, x, device)

    # Resample back to original length
    if out.shape[-1] != original_len:
        out = _resample_to_model_length(out, original_len)

    return out


# ==============================================================================
# Core Inference -- Multi-Channel
# ==============================================================================

@torch.no_grad()
def denoise_multichannel_ft(
    eeg_data: torch.Tensor,
    model_name: str,
    noise_type: str,
    task_name: str,
    device: torch.device = None,
) -> torch.Tensor:
    """
    Denoise multi-channel EEG by processing each channel independently
    using a fine-tuned model.

    Args:
        eeg_data: [batch_size, n_channels, time_points] -- noisy multi-channel EEG.
        model_name: Denoiser name.
        noise_type: Noise category.
        task_name: Task identifier.
        device: torch.device (auto-detect if None).

    Returns:
        denoised: [batch_size, n_channels, time_points].
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    B, C, T = eeg_data.shape
    denoised = torch.zeros_like(eeg_data)

    for ch in range(C):
        ch_signal = eeg_data[:, ch, :]  # [B, T]
        denoised[:, ch, :] = denoise_single_channel_ft(
            ch_signal, model_name, noise_type, task_name, device
        )

    return denoised


# ==============================================================================
# Utility
# ==============================================================================

def list_ft_denoisers(task_name: str) -> Dict[str, List[str]]:
    """
    List all fine-tuned denoisers available for a task.

    Returns:
        Dict mapping model_name -> list of available noise_types.
        e.g., {"FCNN": ["EOG", "EMG"], "SimpleCNN": ["EOG", "EMG", "ECG", "motion"],
               "EEGIFNet": ["EOG", "EMG"]}
    """
    ckpt_dir = _FINETUNED_DIR / task_name
    if not ckpt_dir.exists():
        return {}

    available: Dict[str, List[str]] = {}

    for ckpt_file in sorted(ckpt_dir.glob("*_finetuned.pkl")):
        name = ckpt_file.stem.replace("_finetuned", "")

        # Try to parse noise_type from filename prefix
        matched = False
        for noise in _NOISE_TYPES:
            prefix = noise + "_"
            if name.startswith(prefix):
                model_part = name[len(prefix):]
                # EEGIFNet sub-network files: {noise}_INet or {noise}_MNet
                if model_part in ("INet", "MNet"):
                    model = "EEGIFNet"
                else:
                    model = model_part
                if model not in available:
                    available[model] = []
                if noise not in available[model]:
                    available[model].append(noise)
                matched = True
                break

        if not matched:
            # Fallback: unknown pattern, skip
            continue

    return available


def list_ft_tasks() -> List[str]:
    """
    List task names that have fine-tuned checkpoints.
    """
    if not _FINETUNED_DIR.exists():
        return []
    return sorted([
        d.name for d in _FINETUNED_DIR.iterdir()
        if d.is_dir() and list(d.glob("*_finetuned.pkl"))
    ])


# ==============================================================================
# CLI Entry Point
# ==============================================================================

if __name__ == "__main__":
    print("Fine-Tuned Denoiser Inference -- available checkpoints:\n")

    tasks = list_ft_tasks()
    if not tasks:
        print("  No fine-tuned checkpoints found.")
        print(f"  Expected location: {_FINETUNED_DIR}")
        print("  Run `python denoisers/finetune_all.py --task <name>` to generate them.")
    else:
        for task in tasks:
            print(f"  Task: {task}")
            denoisers = list_ft_denoisers(task)
            for model, noises in sorted(denoisers.items()):
                print(f"    {model}: {noises}")

    # Smoke test -- only if fine-tuned checkpoints exist
    if tasks:
        task = tasks[0]
        denoisers = list_ft_denoisers(task)
        if denoisers:
            model_name = list(denoisers.keys())[0]
            noise_type = denoisers[model_name][0]

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            x = torch.randn(4, 1000)  # 4 trials, 1000 time points

            try:
                out = denoise_single_channel_ft(
                    x, model_name, noise_type, task, device
                )
                print(f"\n  Smoke test ({task}/{noise_type}/{model_name}): "
                      f"{x.shape} -> {out.shape}")
                print("  Fine-tuned denoiser inference working correctly.")
            except Exception as e:
                print(f"\n  Smoke test failed: {type(e).__name__}: {e}")
