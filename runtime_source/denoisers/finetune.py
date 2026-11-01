"""
Denoiser Fine-Tuning Pipeline.
================================

Fine-tunes pre-trained EEG denoising models on task-specific clean EEG + synthetic noise.
Fine-tuned checkpoints are saved SEPARATELY from original checkpoints.

Protocol (matching /data2/ylhan2026/05_Deep_Learning_EEGDenoising training):
    1. Load pre-trained checkpoint from denoisers/checkpoints/
    2. Mix clean EEG with noise at random SNRs (-5.2 to +5.2 dB)
    3. Fine-tune with MSE loss, RMSprop (lr=1e-5, alpha=0.9), batch_size=256
    4. Save to denoisers/checkpoints_finetuned/{task_name}/
    5. NEVER overwrites original checkpoints

Key Functions:
    finetune_denoiser(model_name, noise_type, clean_eeg, noise_source, epochs, lr, device)
        -> fine-tuned state_dict (or dict of state_dicts for EEGIFNet)

    finetune_one(model_name, noise_type, X_train, X_val, device, epochs, lr, batch_size, save_dir)
        -> fine-tunes one model on pre-split data and saves checkpoint

    finetune_all(task_name, clean_eeg_data, noise_types, denoiser_names, device)
        -> saves all fine-tuned checkpoints

Usage (CLI):
    python denoisers/finetune.py --task mi_bci --model FCNN --noise_type EOG --device cuda:0
    python denoisers/finetune.py --task emotion --model SimpleCNN --noise_type EMG --device cuda:0 --epochs 15

Usage (API):
    from denoisers.finetune import finetune_denoiser, finetune_one, finetune_all

    state_dict = finetune_denoiser("FCNN", "EOG", clean_eeg, device=torch.device("cuda:0"))
    finetune_all("mi_bci", clean_eeg, device=torch.device("cuda:0"))
"""
import os
import sys
import argparse
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))
sys.path.insert(0, str(_PROJ_ROOT / "denoisers" / "models"))
sys.path.insert(0, str(_PROJ_ROOT / "utils"))

from utils.noise_injector_v2 import NoiseInjectorV2, standardize_per_channel

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_CHECKPOINT_DIR = _PROJ_ROOT / "denoisers" / "checkpoints"
_FINETUNED_DIR = _PROJ_ROOT / "denoisers" / "checkpoints_finetuned"
_DEFAULT_NOISE_TYPES = ["EOG", "EMG", "ECG", "motion"]
_DEFAULT_EPOCHS = 15
_DEFAULT_LR = 1e-5
_DEFAULT_BATCH_SIZE = 256
_VAL_SPLIT = 0.1          # fraction held out for validation
_MIN_VAL_SAMPLES = 16     # minimum validation samples

# ==============================================================================
# Model Registry (mirrors denoisers/inference.py)
# ==============================================================================

_MODEL_META: Dict[str, dict] = {
    "FCNN":         {"input_len": 512, "module": "Basic_models", "class": "FCNN",         "kwargs": {"data_num": 512}},
    "SimpleCNN":    {"input_len": 512, "module": "Basic_models", "class": "SimpleCNN",    "kwargs": {"data_num": 512}},
    "ResCNN":       {"input_len": 512, "module": "Basic_models", "class": "ResCNN",       "kwargs": {"data_num": 512}},
    "NovelCNN":     {"input_len": 512, "module": "Basic_models", "class": "NovelCNN",     "kwargs": {"data_num": 512}},
    "ComplexCNN":   {"input_len": 512, "module": "network",      "class": "Complex_CNN",  "kwargs": {}},
    "DuoCL":        {"input_len": 512, "module": "DuoCL",        "class": "DuoCL",        "kwargs": {"data_num": 512}},
    "GCTNet":       {"input_len": 512, "module": "GCTNet",       "class": "GCTNet",        "kwargs": {}},
    "EEGDnet":      {"input_len": 512, "module": "EEGDnet",      "class": "DeT",           "kwargs": {}},
    "CT_DCENet":    {"input_len": 512, "module": "CT_DCENet",    "class": "CT_DCENet",    "kwargs": {}},
    "EEGDiR":       {"input_len": 512, "module": "EEGDiR",       "class": "DiR",           "kwargs": {}},
}

_EEGIFNET_META = {
    "input_len": 512,
    "module": "EEGIFNet",
    "i_class": "MA_INet",
    "m_class": "MA_MNet",
}

_ALL_MODEL_NAMES = list(_MODEL_META.keys()) + ["EEGIFNet"]


# ==============================================================================
# Model Loading Helpers
# ==============================================================================

def _get_model_class(model_name: str):
    """Import and return the model class (or tuple for EEGIFNet)."""
    if model_name == "EEGIFNet":
        mod = __import__(_EEGIFNET_META["module"], fromlist=[_EEGIFNET_META["i_class"],
                                                              _EEGIFNET_META["m_class"]])
        return (getattr(mod, _EEGIFNET_META["i_class"]),
                getattr(mod, _EEGIFNET_META["m_class"]))

    meta = _MODEL_META[model_name]
    mod = __import__(meta["module"], fromlist=[meta["class"]])
    return getattr(mod, meta["class"])


def _load_pretrained(model_name: str, noise_type: str, device: torch.device):
    """
    Load a pre-trained model from the ORIGINAL checkpoints directory.

    Returns:
        model instance, or (i_net, m_net) tuple for EEGIFNet.
    """
    if model_name == "EEGIFNet":
        from EEGIFNet import MA_INet, MA_MNet
        i_path = _CHECKPOINT_DIR / f"{noise_type}_INet_best.pkl"
        m_path = _CHECKPOINT_DIR / f"{noise_type}_MNet_best.pkl"
        if not i_path.exists() or not m_path.exists():
            raise FileNotFoundError(
                f"EEGIFNet pretrained checkpoint not found: {i_path} / {m_path}")
        i_net = MA_INet().to(device)
        m_net = MA_MNet().to(device)
        i_net.load_state_dict(torch.load(str(i_path), map_location=device, weights_only=True))
        m_net.load_state_dict(torch.load(str(m_path), map_location=device, weights_only=True))
        return (i_net, m_net)

    meta = _MODEL_META[model_name]
    ModelClass = _get_model_class(model_name)
    model = ModelClass(**meta["kwargs"]).to(device)
    ckpt_path = _CHECKPOINT_DIR / f"{noise_type}_{model_name}_best.pkl"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
    return model


# ==============================================================================
# Model Forward Dispatch
# ==============================================================================

def _model_forward(model, model_name: str, x: torch.Tensor) -> torch.Tensor:
    """
    Unified forward pass for all denoiser models.

    Args:
        model: model instance, or (i_net, m_net) for EEGIFNet.
        model_name: model identifier string.
        x: [B, 1, T] noisy input tensor (on correct device).

    Returns:
        [B, T] denoised output tensor.
    """
    if model_name == "EEGIFNet":
        i_net, m_net = model
        e_out, n_out = i_net(x)
        out = m_net(x, e_out, n_out)
        if out.dim() == 3:
            out = out.squeeze(1)
        return out

    # CT_DCENet has a special `denoise` method (forward returns head list)
    if model_name == "CT_DCENet":
        return model.denoise(x.squeeze(1))

    # EEGDnet (DeT) and FCNN (Basic_models) expect flat [B, T]
    if model_name in ("EEGDnet", "FCNN"):
        return model(x.squeeze(1))

    # All other models: SimpleCNN, ResCNN, NovelCNN, ComplexCNN, DuoCL, GCTNet, EEGDiR
    out = model(x)
    if isinstance(out, (list, tuple)):
        out = out[0]
    if out.dim() == 3:
        out = out.squeeze(1)
    return out


# ==============================================================================
# Data Preparation
# ==============================================================================

def _split_train_val(clean_eeg: np.ndarray, val_split: float = _VAL_SPLIT
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """Split clean EEG into training and validation sets."""
    n_total = clean_eeg.shape[0]
    n_val = max(int(n_total * val_split), min(_MIN_VAL_SAMPLES, n_total))
    n_train = n_total - n_val

    if n_val == 0:
        # Edge case: very few samples -- duplicate for validation
        warnings.warn(f"Only {n_total} samples; using same data for train & val (no split)")
        return clean_eeg, clean_eeg.copy()

    return clean_eeg[:n_train], clean_eeg[n_train:]


def _safe_inject_dB(
    clean_eeg: np.ndarray,
    noise_injector: NoiseInjectorV2,
    noise_type: str,
    snr_db: List[float],
) -> dict:
    """
    Safely call inject_dB.

    Uses single-source spatial mixing (n_sources=n_channels) to ensure
    compatibility with tasks that have any number of EEG channels.
    """
    n_channels = clean_eeg.shape[1]
    return noise_injector.inject_dB(
        clean_eeg, noise_type, snr_db=snr_db,
        n_sources=n_channels)


def _prepare_batch(
    clean_eeg: np.ndarray,
    noise_injector: NoiseInjectorV2,
    noise_type: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
) -> DataLoader:
    """
    Inject noise at random SNRs, standardize, reshape for model input.

    Data flow (matching data_pre.py pattern):
        1. Inject noise at random SNRs in [-5.2, +5.2] dB
        2. Standardize per-channel (noisy and clean independently)
        3. Reshape [N, C, T] -> [N*C, 1, T] (noisy) / [N*C, T] (clean)

    Args:
        clean_eeg: [n_trials, n_channels, n_timepoints] -- clean task EEG.
        noise_injector: NoiseInjectorV2 instance.
        noise_type: noise category string.
        batch_size: DataLoader batch size.
        shuffle: whether to shuffle the DataLoader.

    Returns:
        DataLoader yielding (noisy_batch, clean_batch) tensors.
    """
    n_trials = clean_eeg.shape[0]

    # Random SNRs per trial in dB, matching data_pre.py range.
    snr_db = np.random.uniform(-5.2, 5.2, size=n_trials)

    # Inject once at 0 dB (unit linear SNR), then re-scale noise per trial.
    # Passing one SNR per trial to inject_dB is quadratic: the injector
    # treats the SNR list as n_snr independent levels and allocates an
    # (n_trials * n_snr, C, T) buffer, i.e. n_trials^2 rows (the recorded
    # 3111^2 x 22 x 512 = 406 GiB OOM). Single injection + numpy rescale is
    # memory-safe and produces the identical SNR. noise_scale = 1/snr_linear
    # = 10^(-0.05 * dB) mirrors the benchmark protocol's re-scaling.
    result = _safe_inject_dB(clean_eeg, noise_injector, noise_type, [0.0])
    clean = result["clean"]          # [n_trials, n_ch, n_t]
    unit_noise = result["noise"]     # [n_trials, n_ch, n_t]
    noise_scale = 10.0 ** (-0.05 * np.asarray(snr_db, dtype=np.float64))
    noisy = clean + unit_noise * noise_scale[:, None, None]

    # Per-channel standardization (matching denoiser training distribution)
    noisy_std, noisy_scale = standardize_per_channel(noisy)
    clean_std = clean / noisy_scale[:, :, np.newaxis]

    # Convert to tensors and reshape for single-channel model input
    # Most models expect [B, 1, T]; some (FCNN, EEGDnet, CT_DCENet) handle internally
    noisy_t = torch.from_numpy(noisy_std).float()   # [N, C, T]
    clean_t = torch.from_numpy(clean_std).float()

    N, C, T = noisy_t.shape
    noisy_t = noisy_t.reshape(N * C, 1, T)   # [N*C, 1, T]
    clean_t = clean_t.reshape(N * C, T)      # [N*C, T]

    dataset = TensorDataset(noisy_t, clean_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=False)


def _prepare_val_loader(
    clean_eeg: np.ndarray,
    noise_injector: NoiseInjectorV2,
    noise_type: str,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> DataLoader:
    """
    Prepare validation loader with FIXED noise (0 dB SNR for reproducibility).
    """
    # Single 0 dB injection: passing n_trials copies of 0.0 would allocate
    # the same quadratic (n_trials^2, C, T) buffer as _prepare_batch.
    result = _safe_inject_dB(clean_eeg, noise_injector, noise_type, [0.0])
    noisy = result["noisy"]
    clean = result["clean"]

    noisy_std, noisy_scale = standardize_per_channel(noisy)
    clean_std = clean / noisy_scale[:, :, np.newaxis]

    noisy_t = torch.from_numpy(noisy_std).float()
    clean_t = torch.from_numpy(clean_std).float()

    N, C, T = noisy_t.shape
    noisy_t = noisy_t.reshape(N * C, 1, T)
    clean_t = clean_t.reshape(N * C, T)

    return DataLoader(TensorDataset(noisy_t, clean_t),
                      batch_size=batch_size, shuffle=False, drop_last=False)


def _validate(model, model_name: str, val_loader: DataLoader, device: torch.device) -> float:
    """Compute average MSE validation loss."""
    if model_name == "EEGIFNet":
        i_net, m_net = model
        was_training = i_net.training or m_net.training
        i_net.eval()
        m_net.eval()
    else:
        was_training = model.training
        model.eval()

    criterion = nn.MSELoss()
    total_loss = 0.0
    n_batches = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.float().to(device)
            y = y.float().to(device)
            out = _model_forward(model, model_name, x)
            total_loss += criterion(out, y).item()
            n_batches += 1

    # Restore training mode
    if model_name == "EEGIFNet":
        if was_training:
            i_net.train()
            m_net.train()
    elif was_training:
        model.train()

    return total_loss / max(n_batches, 1)


# ==============================================================================
# External noise data path (data_pre.py style manual mixing)
# ==============================================================================

def _prepare_batch_external(
    clean_eeg: np.ndarray,
    noise_data: np.ndarray,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    shuffle: bool = True,
) -> DataLoader:
    """
    Prepare training data using external noise array (data_pre.py style).

    Follows the exact data_pre.py pattern:
      - Combine EEG + noise at random SNRs (-5.2 to +5.2 dB)
      - Standardize per-sample (divide by std of noisy sample)
      - Reshape for single-channel model input
    """
    n_trials = clean_eeg.shape[0]
    assert noise_data.shape[0] >= n_trials, \
        f"noise_data needs at least {n_trials} trials, got {noise_data.shape[0]}"

    n_ch, n_t = clean_eeg.shape[1], clean_eeg.shape[2]

    # Match noise to EEG trial count
    if noise_data.shape[0] > n_trials:
        idx = np.random.choice(noise_data.shape[0], size=n_trials, replace=False)
        noise_matched = noise_data[idx]
    else:
        noise_matched = noise_data[:n_trials]

    # Random SNRs in dB
    SNR_dB = np.random.uniform(-5.2, 5.2, size=n_trials)
    SNR_linear = 10.0 ** (0.05 * SNR_dB)  # dB -> amplitude ratio

    noisy_all = []
    clean_all = []

    for i in range(n_trials):
        eeg = clean_eeg[i].astype(np.float64)  # [n_ch, n_t]
        noise_src = noise_matched[i].astype(np.float64)

        # If noise has different n_channels than eeg, broadcast/average
        if noise_src.ndim == 2 and noise_src.shape[0] != n_ch:
            if noise_src.shape[0] == 1:
                noise_src = np.tile(noise_src, (n_ch, 1))
            else:
                noise_src = noise_src[:n_ch] if noise_src.shape[0] > n_ch else \
                    np.tile(noise_src[:1], (n_ch, 1))

        # Scale noise to achieve target SNR
        rms_eeg = np.sqrt(np.mean(eeg ** 2))
        rms_noise = np.sqrt(np.mean(noise_src ** 2))
        if rms_noise < 1e-10:
            coe = 0.0
        else:
            coe = rms_eeg / (rms_noise * SNR_linear[i])
        noise_scaled = noise_src * coe

        # Mix
        neeg = eeg + noise_scaled

        # Per-sample standardization by std of noisy signal
        std_val = np.std(neeg, axis=-1, keepdims=True)
        std_val = np.where(std_val < 1e-10, 1.0, std_val)

        noisy_std = neeg / std_val
        clean_std = eeg / std_val

        noisy_all.append(noisy_std)
        clean_all.append(clean_std)

    noisy_all = np.array(noisy_all, dtype=np.float32)  # [N, C, T]
    clean_all = np.array(clean_all, dtype=np.float32)

    noisy_t = torch.from_numpy(noisy_all).reshape(-1, 1, n_t)
    clean_t = torch.from_numpy(clean_all).reshape(-1, n_t)

    return DataLoader(TensorDataset(noisy_t, clean_t),
                      batch_size=batch_size, shuffle=shuffle, drop_last=False)


def _prepare_val_loader_external(
    clean_eeg: np.ndarray,
    noise_data: np.ndarray,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> DataLoader:
    """Validation loader using external noise at 0 dB SNR."""
    n_trials = clean_eeg.shape[0]
    n_ch, n_t = clean_eeg.shape[1], clean_eeg.shape[2]

    if noise_data.shape[0] > n_trials:
        idx = np.random.choice(noise_data.shape[0], size=n_trials, replace=False)
        noise_matched = noise_data[idx]
    else:
        noise_matched = noise_data[:n_trials]

    SNR_linear = 1.0  # 0 dB
    noisy_all, clean_all = [], []

    for i in range(n_trials):
        eeg = clean_eeg[i].astype(np.float64)
        noise_src = noise_matched[i].astype(np.float64)
        if noise_src.ndim == 2 and noise_src.shape[0] != n_ch:
            if noise_src.shape[0] == 1:
                noise_src = np.tile(noise_src, (n_ch, 1))
            else:
                noise_src = noise_src[:n_ch]

        rms_eeg = np.sqrt(np.mean(eeg ** 2))
        rms_noise = np.sqrt(np.mean(noise_src ** 2))
        coe = rms_eeg / (rms_noise + 1e-10) if rms_noise > 1e-10 else 0.0
        neeg = eeg + noise_src * coe / SNR_linear
        std_val = np.std(neeg, axis=-1, keepdims=True)
        std_val = np.where(std_val < 1e-10, 1.0, std_val)
        noisy_all.append(neeg / std_val)
        clean_all.append(eeg / std_val)

    noisy_t = torch.from_numpy(np.array(noisy_all, dtype=np.float32)).reshape(-1, 1, n_t)
    clean_t = torch.from_numpy(np.array(clean_all, dtype=np.float32)).reshape(-1, n_t)

    return DataLoader(TensorDataset(noisy_t, clean_t),
                      batch_size=batch_size, shuffle=False, drop_last=False)


# ==============================================================================
# Save Helpers
# ==============================================================================

def _save_finetuned(
    model_name: str,
    noise_type: str,
    task_name: str,
    state_dict: dict,
) -> Dict[str, Path]:
    """
    Save fine-tuned checkpoint(s) to disk.

    Args:
        model_name: denoiser name.
        noise_type: noise category.
        task_name: task identifier (e.g., "mi_bci").
        state_dict: either a single state_dict or {"i_state_dict": ..., "m_state_dict": ...}.

    Returns:
        Dict mapping keys to saved file paths.
    """
    save_dir = _FINETUNED_DIR / task_name
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = {}

    if model_name == "EEGIFNet":
        i_path = save_dir / f"{noise_type}_INet_finetuned.pkl"
        m_path = save_dir / f"{noise_type}_MNet_finetuned.pkl"
        torch.save(state_dict["i_state_dict"], str(i_path))
        torch.save(state_dict["m_state_dict"], str(m_path))
        saved["i_state_dict"] = i_path
        saved["m_state_dict"] = m_path
    else:
        ckpt_path = save_dir / f"{noise_type}_{model_name}_finetuned.pkl"
        torch.save(state_dict, str(ckpt_path))
        saved["state_dict"] = ckpt_path

    return saved


def _save_finetuned_to_dir(
    model_name: str,
    noise_type: str,
    state_dict: dict,
    save_dir: Path,
) -> Dict[str, Path]:
    """
    Save fine-tuned checkpoint(s) to an arbitrary directory.

    Args:
        model_name: denoiser name.
        noise_type: noise category.
        state_dict: either a single state_dict or {"i_state_dict": ..., "m_state_dict": ...}.
        save_dir: directory to save checkpoint(s) into.

    Returns:
        Dict mapping keys to saved file paths.
    """
    save_dir.mkdir(parents=True, exist_ok=True)
    saved = {}

    if model_name == "EEGIFNet":
        i_path = save_dir / f"{noise_type}_INet_finetuned.pkl"
        m_path = save_dir / f"{noise_type}_MNet_finetuned.pkl"
        torch.save(state_dict["i_state_dict"], str(i_path))
        torch.save(state_dict["m_state_dict"], str(m_path))
        saved["i_state_dict"] = i_path
        saved["m_state_dict"] = m_path
    else:
        ckpt_path = save_dir / f"{noise_type}_{model_name}_finetuned.pkl"
        torch.save(state_dict, str(ckpt_path))
        saved["state_dict"] = ckpt_path

    return saved


# ==============================================================================
# Core Fine-Tuning Loop (shared by finetune_denoiser and finetune_one)
# ==============================================================================

def _run_finetune_loop(
    model,
    model_name: str,
    train_loader_fn,          # callable(epoch) -> DataLoader
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Run the fine-tuning training loop.

    Args:
        model: model instance or (i_net, m_net) for EEGIFNet.
        model_name: model identifier.
        train_loader_fn: callable that takes epoch index and returns a fresh DataLoader.
        val_loader: fixed validation DataLoader.
        device: torch device.
        epochs: number of epochs.
        lr: learning rate.
        verbose: print progress.

    Returns:
        Dict with "state_dict" (best state) and "best_val_loss".
    """
    # --- Optimizer (RMSprop matching original training) ---
    if model_name == "EEGIFNet":
        i_net, m_net = model
        params = list(i_net.parameters()) + list(m_net.parameters())
    else:
        params = model.parameters()

    optimizer = torch.optim.RMSprop(params, lr=lr, alpha=0.9)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(epochs):
        # Get fresh train loader (new noise each epoch)
        train_loader = train_loader_fn(epoch)

        # Set training mode
        if model_name == "EEGIFNet":
            i_net.train()
            m_net.train()
        else:
            model.train()

        epoch_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.float().to(device)
            y = y.float().to(device)

            optimizer.zero_grad()
            out = _model_forward(model, model_name, x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        avg_train_loss = epoch_loss / max(n_batches, 1)
        val_loss = _validate(model, model_name, val_loader, device)

        if verbose:
            print(f"    Epoch {epoch + 1:3d}/{epochs}  "
                  f"train_loss={avg_train_loss:.6f}  val_loss={val_loss:.6f}"
                  f"{' *' if val_loss < best_val_loss else ''}")

        # Track best
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if model_name == "EEGIFNet":
                best_state = {
                    "i_state_dict": {k: v.cpu().clone() for k, v in i_net.state_dict().items()},
                    "m_state_dict": {k: v.cpu().clone() for k, v in m_net.state_dict().items()},
                }
            else:
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if verbose:
        print(f"    Best val loss: {best_val_loss:.6f}")

    return {"state_dict": best_state, "best_val_loss": best_val_loss}


# ==============================================================================
# Main Fine-Tuning API
# ==============================================================================

def finetune_denoiser(
    model_name: str,
    noise_type: str,
    clean_eeg: np.ndarray,
    noise_source: Union[str, np.ndarray, None] = None,
    epochs: int = _DEFAULT_EPOCHS,
    lr: float = _DEFAULT_LR,
    device: torch.device = None,
    val_split: float = _VAL_SPLIT,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, object]:
    """
    Fine-tune a single pre-trained denoiser on task-specific clean EEG.

    Args:
        model_name: Denoiser name (FCNN, SimpleCNN, ResCNN, NovelCNN, ComplexCNN,
                    DuoCL, GCTNet, EEGDnet, CT_DCENet, EEGDiR, EEGIFNet).
        noise_type: Noise category to fine-tune against (EOG, EMG, ECG, motion).
        clean_eeg: Clean task EEG data [n_trials, n_channels, n_timepoints].
                   Time axis must be 512 samples (2 s at 256 Hz).
        noise_source: If str or None, use built-in NoiseInjectorV2 noise.
                      If str is given, it overrides `noise_type` for the injector.
                      If np.ndarray, use manual mixing (data_pre.py style);
                      must match clean_eeg.shape[0] in number of trials.
        epochs: Number of fine-tuning epochs (default 15).
        lr: Learning rate for RMSprop (default 1e-5, lower than training 5e-5).
        device: torch.device (auto-detect if None).
        val_split: Fraction of clean_eeg to hold out for validation.
        batch_size: Batch size for DataLoader (default 256).
        seed: Random seed for reproducibility.
        verbose: Print progress.

    Returns:
        Dict mapping "state_dict" -> state_dict (or {"i_state_dict": ..., "m_state_dict": ...}
        for EEGIFNet). Also contains "best_val_loss".
    """
    # --- Device ---
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- Reproducibility ---
    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- Resolve noise type ---
    if noise_source is None or isinstance(noise_source, str):
        noise_type_actual = noise_source if isinstance(noise_source, str) else noise_type
        use_external_noise = False

        # Validate noise type is available
        test_injector = NoiseInjectorV2(
            sfreq=256, seed=seed, artifact_partition="train"
        )
        if noise_type_actual not in test_injector.available_noise_types:
            raise ValueError(
                f"Noise type '{noise_type_actual}' not in available: "
                f"{test_injector.available_noise_types}")
    elif isinstance(noise_source, np.ndarray):
        use_external_noise = True
        noise_type_actual = noise_type  # not used for injection, keep for reference
    else:
        raise TypeError(
            f"noise_source must be str, np.ndarray, or None; got {type(noise_source)}")

    # --- Load pretrained model ---
    if verbose:
        print(f"  Loading pretrained {model_name} (noise={noise_type})...")
    model = _load_pretrained(model_name, noise_type, device)

    # --- Split train/val ---
    clean_train, clean_val = _split_train_val(clean_eeg, val_split)

    if verbose:
        print(f"  Data: train={clean_train.shape}, val={clean_val.shape}")

    # --- Prepare validation loader (fixed noise for consistency) ---
    if use_external_noise:
        val_loader = _prepare_val_loader_external(clean_val, noise_source, batch_size)
    else:
        val_injector = NoiseInjectorV2(
            sfreq=256, seed=seed, artifact_partition="validation"
        )
        val_loader = _prepare_val_loader(clean_val, val_injector, noise_type_actual, batch_size)

    # --- Train loader factory: new noise each epoch ---
    def _train_loader_fn(epoch_idx: int) -> DataLoader:
        if use_external_noise:
            return _prepare_batch_external(clean_train, noise_source, batch_size)
        else:
            epoch_injector = NoiseInjectorV2(
                sfreq=256,
                seed=seed + epoch_idx * 1000,
                artifact_partition="train",
            )
            return _prepare_batch(clean_train, epoch_injector, noise_type_actual, batch_size)

    # --- Run training loop ---
    return _run_finetune_loop(
        model, model_name,
        train_loader_fn=_train_loader_fn,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        verbose=verbose,
    )


# ==============================================================================
# finetune_one — Single model on pre-split data (used by finetune_all.py)
# ==============================================================================

def finetune_one(
    model_name: str,
    noise_type: str,
    X_train: np.ndarray,
    X_val: np.ndarray,
    device: torch.device = None,
    epochs: int = _DEFAULT_EPOCHS,
    lr: float = _DEFAULT_LR,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    save_dir: Path = None,
    seed: int = None,
    verbose: bool = True,
) -> Optional[Path]:
    """
    Fine-tune ONE denoiser on pre-split train/val data and save the checkpoint.

    This is the lower-level entry point used by finetune_all.py for per-task
    batch fine-tuning. It differs from finetune_denoiser in that:
      - Data is pre-split into train/val (no internal split).
      - The checkpoint is saved directly to save_dir.

    Args:
        model_name: Denoiser name (FCNN, SimpleCNN, etc.).
        noise_type: Noise category (EOG, EMG, ECG, motion).
        X_train: Clean training EEG [n_trials, n_channels, 512].
        X_val: Clean validation EEG [n_trials, n_channels, 512].
        device: torch.device (auto-detect if None).
        epochs: Number of fine-tuning epochs (default 15).
        lr: Learning rate for RMSprop (default 1e-5).
        batch_size: Batch size (default 256).
        save_dir: Directory to save checkpoint(s) into.
        seed: Random seed (auto-generated from timestamp if None).
        verbose: Print progress.

    Returns:
        Path to the saved checkpoint, or None on failure.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if seed is None:
        seed = int(time.time() * 1000) % (2**31)
    if save_dir is None:
        save_dir = _FINETUNED_DIR / "default"

    # Reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)

    if verbose:
        print(f"\n  [{model_name}/{noise_type}] Fine-tuning on {X_train.shape[0]} train, "
              f"{X_val.shape[0]} val samples")

    # --- Load pretrained model ---
    model = _load_pretrained(model_name, noise_type, device)

    # --- Prepare validation loader (fixed noise at 0 dB) ---
    val_injector = NoiseInjectorV2(
        sfreq=256, seed=seed, artifact_partition="validation"
    )
    val_loader = _prepare_val_loader(X_val, val_injector, noise_type, batch_size)

    # --- Train loader factory ---
    def _train_loader_fn(epoch_idx: int) -> DataLoader:
        epoch_injector = NoiseInjectorV2(
            sfreq=256,
            seed=seed + epoch_idx * 1000,
            artifact_partition="train",
        )
        return _prepare_batch(X_train, epoch_injector, noise_type, batch_size)

    # --- Run training loop ---
    result = _run_finetune_loop(
        model, model_name,
        train_loader_fn=_train_loader_fn,
        val_loader=val_loader,
        device=device,
        epochs=epochs,
        lr=lr,
        verbose=verbose,
    )

    # --- Save ---
    state_dict = result["state_dict"]
    saved = _save_finetuned_to_dir(model_name, noise_type, state_dict, save_dir)
    saved_path = saved.get("state_dict") or saved.get("i_state_dict")

    if verbose and saved_path is not None:
        print(f"    Saved to: {saved_path}")

    return saved_path


# ==============================================================================
# Batch Fine-Tuning API
# ==============================================================================

def finetune_all(
    task_name: str,
    clean_eeg_data: np.ndarray,
    noise_types: List[str] = None,
    denoiser_names: List[str] = None,
    device: torch.device = None,
    epochs: int = _DEFAULT_EPOCHS,
    lr: float = _DEFAULT_LR,
    batch_size: int = _DEFAULT_BATCH_SIZE,
    seed: int = 42,
) -> Dict[str, Path]:
    """
    Fine-tune ALL denoisers on a specific task's training data.

    Saves checkpoints to: denoisers/checkpoints_finetuned/{task_name}/

    Args:
        task_name: Task identifier (mi_bci, emotion, sleep, epilepsy, erp).
        clean_eeg_data: Clean task EEG [n_trials, n_channels, 512] at 256 Hz.
        noise_types: List of noise types to fine-tune on (default: EOG, EMG, ECG, motion).
        denoiser_names: List of denoisers to fine-tune (default: all).
        device: torch.device (auto-detect if None).
        epochs: Fine-tuning epochs per model (default 15).
        lr: Learning rate (default 1e-5).
        batch_size: Batch size (default 256).
        seed: Base random seed.

    Returns:
        Dict mapping "{noise_type}_{model_name}" -> Path of saved checkpoint.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if noise_types is None:
        noise_types = _DEFAULT_NOISE_TYPES
    if denoiser_names is None:
        denoiser_names = _ALL_MODEL_NAMES

    save_dir = _FINETUNED_DIR / task_name
    save_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: Dict[str, Path] = {}
    total = len(noise_types) * len(denoiser_names)
    completed = 0

    print(f"\n{'='*60}")
    print(f"Fine-Tuning ALL Denoisers for task: {task_name}")
    print(f"  Device:     {device}")
    print(f"  Epochs:     {epochs}")
    print(f"  LR:         {lr}")
    print(f"  Batch size: {batch_size}")
    print(f"  Models:     {denoiser_names}")
    print(f"  Noise:      {noise_types}")
    print(f"  Data:       {clean_eeg_data.shape}")
    print(f"  Save dir:   {save_dir}")
    print(f"{'='*60}\n")

    start_time = time.time()

    for noise_type in noise_types:
        for model_name in denoiser_names:
            completed += 1
            print(f"[{completed}/{total}] Fine-tuning {model_name} for {noise_type}...")

            try:
                result = finetune_denoiser(
                    model_name=model_name,
                    noise_type=noise_type,
                    clean_eeg=clean_eeg_data,
                    noise_source=None,   # use NoiseInjectorV2
                    epochs=epochs,
                    lr=lr,
                    device=device,
                    batch_size=batch_size,
                    seed=seed + completed,
                    verbose=True,
                )

                sd = result["state_dict"]
                saved = _save_finetuned(model_name, noise_type, task_name, sd)
                saved_paths[f"{noise_type}_{model_name}"] = (
                    saved.get("state_dict") or saved.get("i_state_dict"))

            except Exception as e:
                print(f"    FAILED: {type(e).__name__}: {e}")
                import traceback
                traceback.print_exc()

    elapsed = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Fine-tuning complete in {elapsed/60:.1f} min")
    print(f"Saved {len(saved_paths)}/{total} checkpoints to {save_dir}")
    for f in sorted(save_dir.glob("*.pkl")):
        print(f"  {f.name}")
    print(f"{'='*60}\n")

    return saved_paths


# ==============================================================================
# CLI Entry Point
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune EEG denoisers on task-specific clean data.")
    parser.add_argument("--task", type=str, default="mi_bci",
                        help="Task name (mi_bci, emotion, sleep, epilepsy, erp)")
    parser.add_argument("--model", type=str, default="FCNN",
                        help="Denoiser model name")
    parser.add_argument("--noise_type", type=str, default="EOG",
                        help="Noise type (EOG, EMG, ECG, motion)")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="Torch device")
    parser.add_argument("--epochs", type=int, default=5,
                        help="Fine-tuning epochs (default 5 for smoke test)")
    parser.add_argument("--lr", type=float, default=1e-5,
                        help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size")
    parser.add_argument("--all", action="store_true",
                        help="Fine-tune ALL denoisers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # --- Load some clean EEG data from the task ---
    # For a proper run, use the finetune_all.py wrapper which loads real data.
    # This CLI path is useful for smoke-testing a single model.
    if args.task == "mi_bci":
        try:
            from tasks.mi_bci.loader import BCIC2aLoader
            from utils.resample import resample_to_256, segment_into_windows

            loader = BCIC2aLoader()
            subjects = loader.list_subjects()
            subj = subjects[0] if subjects else "A01"
            X_train, y_train = loader.load_subject(subj, session="train")
            X_train = resample_to_256(X_train, 250)
            X_train = segment_into_windows(X_train, 512, 512)
            print(f"Loaded BCIC2a data: {X_train.shape}")
        except Exception as e:
            print(f"Could not load BCIC2a: {e}")
            print("Using random synthetic data for smoke test.")
            X_train = np.random.randn(64, 22, 512).astype(np.float32)
    else:
        print("Using random synthetic data for smoke test.")
        X_train = np.random.randn(64, 22, 512).astype(np.float32)

    if args.all:
        saved = finetune_all(
            task_name=args.task,
            clean_eeg_data=X_train,
            noise_types=_DEFAULT_NOISE_TYPES,
            denoiser_names=_ALL_MODEL_NAMES,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        result = finetune_denoiser(
            model_name=args.model,
            noise_type=args.noise_type,
            clean_eeg=X_train,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            batch_size=args.batch_size,
            seed=args.seed,
            verbose=True,
        )
        sd = result["state_dict"]
        saved = _save_finetuned(args.model, args.noise_type, args.task, sd)
        print(f"\nSaved to: {saved}")

    print("Fine-tuning complete.")
