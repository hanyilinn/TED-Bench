"""DEAP v3 trial preprocessing and frozen decoder inference (128 Hz)."""
from pathlib import Path
import hashlib

import numpy as np
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn

CHANNELS = (
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7", "CP5",
    "CP1", "P3", "P7", "PO3", "O1", "Fp2", "AF4", "F4", "F8",
    "FC6", "FC2", "C4", "T8", "CP6", "CP2", "P4", "P8", "PO4", "O2",
)


def stable_seed(*parts: object) -> int:
    raw = "/".join(map(str, parts)).encode()
    return int(hashlib.sha256(raw).hexdigest()[:8], 16)


def source_file(source_root: Path, endpoint: str, subject: int) -> Path:
    return source_root / f"data_raw_DEAP_{endpoint}" / f"sub{subject}.hdf"


def load_subject(source_root: Path, endpoint: str, subject: int):
    import h5py
    path = source_file(source_root, endpoint, subject)
    with h5py.File(path, "r") as handle:
        data = np.asarray(handle["data"], dtype=np.float32)
        label = np.asarray(handle["label"])
    if data.shape != (40, 15, 1, 28, 512):
        raise RuntimeError(f"unexpected DEAP data shape {path}: {data.shape}")
    if label.shape != (40, 15):
        raise RuntimeError(f"unexpected DEAP label shape {path}: {label.shape}")
    if not np.all(label == label[:, :1]):
        raise RuntimeError(f"trial labels vary across segments: {path}")
    data = data[:, :, 0]
    labels = label[:, 0].astype(np.int64)
    if set(np.unique(labels)) != {0, 1}:
        raise RuntimeError(f"non-binary labels in {path}: {np.unique(labels)}")
    if not np.isfinite(data).all():
        raise RuntimeError(f"nonfinite source data in {path}")
    return data, labels


def segments_to_continuous(data: np.ndarray) -> np.ndarray:
    return data.transpose(0, 2, 1, 3).reshape(data.shape[0], data.shape[2], -1)


def continuous_to_segments(data: np.ndarray) -> np.ndarray:
    if data.shape != (40, 28, 7680):
        raise RuntimeError(f"unexpected continuous shape: {data.shape}")
    return data.reshape(40, 28, 15, 512).transpose(0, 2, 1, 3)


def clean_filter(data: np.ndarray) -> np.ndarray:
    continuous = segments_to_continuous(data)
    sos = butter(3, [1.0 / 64.0, 45.0 / 64.0], btype="band", output="sos")
    filtered = sosfiltfilt(sos, continuous, axis=-1).astype(np.float32)
    if not np.isfinite(filtered).all():
        raise RuntimeError("nonfinite data after clean filter")
    return continuous_to_segments(filtered)


def window_global_z(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    mean = data.mean(axis=(-2, -1), keepdims=True)
    std = data.std(axis=(-2, -1), keepdims=True)
    out = (data - mean) / np.maximum(std, 1e-6)
    if not np.isfinite(out).all():
        raise RuntimeError("nonfinite decoder input")
    return out.astype(np.float32, copy=False)


def make_model(source_root: Path, decoder: str) -> nn.Module:
    from .networks import TSception
    from .baselines import deepConvNet
    if decoder == "TSception":
        return TSception(
            num_classes=2, input_size=(1, 28, 512), sampling_rate=128,
            num_T=15, num_S=15, hidden=32, dropout_rate=0.5,
        )
    if decoder == "DeepConvNet":
        return deepConvNet(nChan=28, nTime=512, nClass=2, dropoutP=0.25)
    raise ValueError(decoder)


@torch.no_grad()
def logits_for_trials(model: nn.Module, trials: np.ndarray, device: torch.device,
                      batch_size: int = 128) -> np.ndarray:
    model.eval()
    trials = window_global_z(trials)
    flat = trials.reshape(-1, 28, 512)
    output = []
    for start in range(0, len(flat), batch_size):
        x = torch.from_numpy(flat[start:start + batch_size, None]).to(
            device, non_blocking=True)
        output.append(model(x).detach().cpu().numpy())
    logits = np.concatenate(output, axis=0).reshape(len(trials), 15, 2)
    return logits
