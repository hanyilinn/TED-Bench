"""SSVEPformer 40-class SSVEP decoder -- PyTorch port (inter-subject LOSO branch).

Faithful reproduction of Chen, Zhang, Pan, Xu, Guan, "A Transformer-based deep
neural network model for SSVEP classification", Neural Networks 164 (2023)
521-534 (arXiv:2210.04172). This is NOT the keras-io / okbalefthanded
reconstructions of that paper; it follows the paper's own Table 1 and
Sec. 2.4 verbatim where those ports deviate:

  * complex-spectrum input: the 1 s decode window of each trial (butter(4)
    band-pass 8-64 Hz applied to the full trial first) is zero-padded to
    nfft = round(sfreq / 0.2 Hz) and FFT'd; the bins covering 8-64 Hz of the
    real and imaginary parts (length 281 @ 0.2 Hz / 256 Hz) are concatenated on
    the feature axis -> (C, F=562) per trial.
  * Channel combination:  Conv1d(C -> 2C, k=1) -> LayerNorm(F) -> GELU ->
    Dropout(0.5)                 (paper Table 1: conv first).
  * SSVEPformer encoder = two identical sub-encoders ("x2"). Each sub-encoder =
      - CNN module:        LayerNorm(F) -> Conv1d(2C, k=31, same) ->
                           LayerNorm(F) -> GELU -> Dropout -> residual.
      - Channel MLP module: LayerNorm(F) -> shared Linear(F -> F) applied on
                           each channel separately (the "same operation to each
                           channel, mapping F elements to new F elements") ->
                           GELU -> Dropout -> residual.
  * MLP head: Flatten(2C x F) -> Dropout -> Linear(6N) -> LayerNorm(6N) ->
    GELU -> Dropout -> Linear(N).
  * All conv/linear weights ~ N(0, 0.01), biases 0 (keras-style: LayerNorm
    left at defaults). SGD lr 1e-3, momentum 0.9, weight_decay (L2) 1e-3,
    batch 128, dropout 0.5, exactly 100 epochs, no early stopping.

Layout convention is NCF: [batch, C, F] with the *feature* axis last; torch
Conv1d / LayerNorm / Linear over the last axis is exactly the paper's
per-channel op.

The classifier is trained under the paper's inter-subject leave-one-subject-out
protocol: fit(X, y) receives the FULL trials of every *other* subject (the LOSO
runner assembles that pool); predict() decodes full-length trials with the fixed
single window [crop_start_s, crop_start_s + win_s]. It mirrors the CNN-Former
classifier wrapper so the LOSO runner can pickle checkpoints, move the model
between devices, and report compute_task_metrics on the frozen_clean cells.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from scipy import signal

from classifiers.models import BaseClassifier

# ------------------------------------------------------------------------------
# Fixed recipe (paper Table 1 / Sec. 2.5).
# ------------------------------------------------------------------------------
N_CLASSES = 40
N_CHANNELS = 9

BAND_HZ = (8.0, 64.0)       # butter(4) band-pass applied to full trials first
BAND_ORDER = 4
RESOLUTION_HZ = 0.2         # Dataset 2 (40-class) spectral resolution
SFREQ = 256.0

CROP_START_S = 0.64         # stim onset 0.5 s + visual latency 0.14 s
WIN_S = 1.0                 # single fixed decode window, like CNN-Former

DROPOUT = 0.5
N_SUB_ENCODERS = 2          # paper: two identical and successive sub-encoders
CONV_KERNEL = 31
CHANNEL_MLP_MODE = "per_channel_f2f"

BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-3
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-3

_FILTER_CHUNK = 512         # trials per sosfiltfilt chunk (bounds float64 mem)


def _macro_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recall = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = y_true == c
        if mask.any():
            recall[c] = (y_pred[mask] == c).mean()
    return float(np.nanmean(recall))


def design_band_filter(sfreq: float = SFREQ, band: tuple = BAND_HZ, order: int = BAND_ORDER):
    """Butter(4) 8-64 Hz band-pass SOS (paper preprocessing)."""
    return signal.butter(order, [band[0], band[1]], "bandpass", fs=sfreq, output="sos")


def filter_trials_band(X: np.ndarray, sos, chunk_trials: int = _FILTER_CHUNK) -> np.ndarray:
    """Zero-phase band-pass full trials -> [N, C, T] float64 (chunked, CPU)."""
    X = np.asarray(X, dtype=np.float64)
    n_trial, n_ch, _ = X.shape
    out = np.empty_like(X)
    for start in range(0, n_trial, chunk_trials):
        stop = min(start + chunk_trials, n_trial)
        flat = X[start:stop].reshape((stop - start) * n_ch, -1)
        filt = signal.sosfiltfilt(sos, flat, axis=-1)
        out[start:stop] = filt.reshape(stop - start, n_ch, -1)
    return out


# ==============================================================================
# PyTorch model
# ==============================================================================

class _ChannelCombination(nn.Module):
    """Conv1d(C -> 2C, k=1) -> LayerNorm(F) -> GELU -> Dropout."""

    def __init__(self, n_channels: int, f_features: int, dropout: float):
        super().__init__()
        self.conv = nn.Conv1d(n_channels, 2 * n_channels, 1, padding="same")
        self.ln = nn.LayerNorm(f_features)
        self.gelu = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, C, F] -> [B, 2C, F]
        return self.drop(self.gelu(self.ln(self.conv(x))))


class _CNNModule(nn.Module):
    """LayerNorm -> Conv1d(2C, k=31, same) -> LayerNorm -> GELU -> Dropout -> +input."""

    def __init__(self, n_channels: int, f_features: int, kernel: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(f_features)
        self.conv = nn.Conv1d(n_channels, n_channels, kernel, padding="same")
        self.ln2 = nn.LayerNorm(f_features)
        self.gelu = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, 2C, F] -> [B, 2C, F]
        shortcut = x
        x = self.drop(self.gelu(self.ln2(self.conv(self.ln1(x)))))
        return x + shortcut


class _ChannelMLPModule(nn.Module):
    """LayerNorm -> (per-channel shared Linear) -> GELU -> Dropout -> +input.

    Two implementations of the same paper "channel MLP":
      mode='per_channel_f2f'  (default; paper Table 1) -- one shared Linear(F->F)
        over the feature axis, i.e. each of the 2C channels is mapped F -> F.
      mode='per_column_c2f'   (dev-only ablation) -- keras-io / okbalefthanded
        reconstruction: for each of the first C feature columns, a Linear(C->F)
        mixes the C channel values; only for empirical comparison, NOT used.
    """

    def __init__(
        self, n_channels: int, f_features: int, dropout: float, mode: str = CHANNEL_MLP_MODE
    ):
        super().__init__()
        if mode not in ("per_channel_f2f", "per_column_c2f"):
            raise ValueError(f"unknown channel MLP mode: {mode}")
        self.mode = mode
        self.ln = nn.LayerNorm(f_features)
        if mode == "per_channel_f2f":
            self.mlp = nn.Linear(f_features, f_features)
        else:
            self.mlp = nn.Linear(n_channels, f_features)
        self.gelu = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # [B, 2C, F] -> [B, 2C, F]
        shortcut = x
        x = self.ln(x)
        if self.mode == "per_channel_f2f":
            x = self.mlp(x)                       # Linear over last (F) axis
        else:
            out = []
            for c in range(shortcut.shape[1]):    # mirror keras-io loop (dev only)
                out.append(self.mlp(x[:, :, c]).unsqueeze(1))
            x = torch.cat(out, dim=1)
        return self.drop(self.gelu(x)) + shortcut


class _SubEncoder(nn.Module):
    """One paper sub-encoder = CNN module + Channel MLP module."""

    def __init__(
        self, n_channels: int, f_features: int, kernel: int, dropout: float,
        channel_mlp: str,
    ):
        super().__init__()
        self.cnn = _CNNModule(n_channels, f_features, kernel, dropout)
        self.mlp = _ChannelMLPModule(n_channels, f_features, dropout, mode=channel_mlp)

    def forward(self, x):
        return self.mlp(self.cnn(x))


class _MlpHead(nn.Module):
    """Flatten -> Dropout -> Linear(6N) -> LayerNorm(6N) -> GELU -> Dropout -> Linear(N)."""

    def __init__(self, n_features_flat: int, n_classes: int, dropout: float):
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.linear1 = nn.Linear(n_features_flat, 6 * n_classes)
        self.ln = nn.LayerNorm(6 * n_classes)
        self.gelu = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(6 * n_classes, n_classes)

    def forward(self, x):  # [B, 2C, F] -> [B, N]
        x = x.reshape(x.shape[0], -1)
        return self.linear2(self.drop2(self.gelu(self.ln(self.linear1(self.drop(x))))))


class SSVEPformerNet(nn.Module):
    """Complex-spectrum + CNN/MLP encoder + MLP head. Takes [B, C, win] windows."""

    def __init__(
        self,
        n_channels: int = N_CHANNELS,
        win_points: int = int(round(WIN_S * SFREQ)),
        n_classes: int = N_CLASSES,
        sfreq: float = SFREQ,
        resolution_hz: float = RESOLUTION_HZ,
        band_hz: tuple = BAND_HZ,
        n_sub_encoders: int = N_SUB_ENCODERS,
        kernel: int = CONV_KERNEL,
        dropout: float = DROPOUT,
        channel_mlp: str = CHANNEL_MLP_MODE,
    ):
        super().__init__()
        self.nfft = int(round(sfreq / resolution_hz))
        self.fft_start = int(round(band_hz[0] / resolution_hz))
        self.fft_end = int(round(band_hz[1] / resolution_hz)) + 1
        n_bins = self.fft_end - self.fft_start
        f_features = 2 * n_bins
        out_channels = 2 * n_channels

        self.win_points = int(win_points)
        self.comb = _ChannelCombination(n_channels, f_features, dropout)
        self.encoders = nn.ModuleList(
            [_SubEncoder(out_channels, f_features, kernel, dropout, channel_mlp)
             for _ in range(n_sub_encoders)]
        )
        self.head = _MlpHead(out_channels * f_features, n_classes, dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        """Conv1d/Linear weights ~ N(0, 0.01), biases 0 (paper Sec. 2.5)."""
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def complex_spectrum(self, windows: torch.Tensor) -> torch.Tensor:
        """[B, C, win] windows -> [B, C, 2*n_bins] real||imag spectrum bins."""
        n_win = windows.shape[-1]
        x = torch.fft.fft(windows, n=self.nfft, dim=-1) / n_win
        real = x.real[:, :, self.fft_start:self.fft_end]
        imag = x.imag[:, :, self.fft_start:self.fft_end]
        return torch.cat((real, imag), dim=-1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:  # [B, C, win] -> [B, N]
        x = self.complex_spectrum(windows)  # [B, C, F]
        x = self.comb(x)                    # [B, 2C, F]
        for encoder in self.encoders:
            x = encoder(x)
        return self.head(x)


# ==============================================================================
# BaseClassifier wrapper
# ==============================================================================

class SSVEPformerClassifier(BaseClassifier):
    """SSVEPformer for 40-class SSVEP (torch), inter-subject LOSO training.

    fit(X, y) receives full-length calibration trials (the LOSO pool of all other
    subjects assembled by the runner), butter(4) band-passes [8,64] Hz the whole
    trial and trains exactly `epochs` full shuffled passes at the fixed single
    decode window [crop_start_s, crop_start_s + win_s] (paper recipe: batch 128,
    SGD lr 1e-3 / momentum 0.9 / weight_decay 1e-3, dropout 0.5, 100 epochs, no
    early stopping -- final-epoch weights are kept). predict() classifies
    full-length trials at the same fixed window.
    """

    def __init__(
        self,
        n_channels: int = N_CHANNELS,
        win_points: int = int(round(WIN_S * SFREQ)),
        n_classes: int = N_CLASSES,
        sfreq: float = SFREQ,
        crop_start_s: float = CROP_START_S,
        resolution_hz: float = RESOLUTION_HZ,
        band_hz: tuple = BAND_HZ,
        band_order: int = BAND_ORDER,
        n_sub_encoders: int = N_SUB_ENCODERS,
        kernel: int = CONV_KERNEL,
        dropout: float = DROPOUT,
        channel_mlp: str = CHANNEL_MLP_MODE,
        lr: float = LR,
        momentum: float = MOMENTUM,
        weight_decay: float = WEIGHT_DECAY,
        batch_size: int = BATCH_SIZE,
        epochs: int = EPOCHS,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.win_points = int(win_points)
        self.n_classes = int(n_classes)
        self.sfreq = float(sfreq)
        self.crop_start_s = float(crop_start_s)
        self.resolution_hz = float(resolution_hz)
        self.band_hz = tuple(float(v) for v in band_hz)
        self.band_order = int(band_order)
        self.n_sub_encoders = int(n_sub_encoders)
        self.kernel = int(kernel)
        self.dropout = float(dropout)
        self.channel_mlp = channel_mlp
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model: Optional[SSVEPformerNet] = None
        self.best_epoch_: Optional[int] = None
        self.best_val_score_: Optional[float] = None

        self._crop_start = int(self.crop_start_s * self.sfreq)
        self._sos = design_band_filter(self.sfreq, self.band_hz, self.band_order)

    # ------------------------------------------------------------------
    # data plumbing
    # ------------------------------------------------------------------
    def _to_windows(self, X: np.ndarray) -> np.ndarray:
        """Full-length trials -> [N, C, win_points] float32 fixed decode windows."""
        X = np.asarray(X, dtype=np.float32)
        stop = self._crop_start + self.win_points
        filtered = filter_trials_band(X, self._sos)
        windows = filtered[:, :, self._crop_start:stop]
        return np.ascontiguousarray(windows, dtype=np.float32)

    def _torch_windows(self, windows: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(windows).float().to(self.device)

    def _eval_balanced(self, X: np.ndarray, y: np.ndarray) -> float:
        """Macro balanced accuracy at the fixed decode window."""
        self._model.eval()
        windows = self._to_windows(X)
        preds = []
        with torch.no_grad():
            for i in range(0, len(windows), self.batch_size):
                batch = self._torch_windows(windows[i:i + self.batch_size])
                logits = self._model(batch)
                preds.append(logits.argmax(dim=1).cpu().numpy())
        return _macro_balanced_accuracy(y, np.concatenate(preds), self.n_classes)

    # ------------------------------------------------------------------
    # BaseClassifier API
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose: bool = False, **kwargs):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 3 or X.shape[1] != self.n_channels:
            raise ValueError(f"expected [N, {self.n_channels}, T] trials, got {X.shape}")
        stop = self._crop_start + self.win_points
        if X.shape[2] < stop:
            raise ValueError(
                f"trials too short ({X.shape[2]} < {stop}) for window "
                f"[{self._crop_start}, {stop}) @ {self.sfreq} Hz"
            )

        if self._model is None:
            self._model = SSVEPformerNet(
                n_channels=self.n_channels,
                win_points=self.win_points,
                n_classes=self.n_classes,
                sfreq=self.sfreq,
                resolution_hz=self.resolution_hz,
                band_hz=self.band_hz,
                n_sub_encoders=self.n_sub_encoders,
                kernel=self.kernel,
                dropout=self.dropout,
                channel_mlp=self.channel_mlp,
            ).to(self.device)
        has_val = X_val is not None and y_val is not None and len(y_val) > 0

        train_windows = self._to_windows(X)
        y = np.asarray(y)
        val_windows = self._to_windows(np.asarray(X_val, dtype=np.float32)) if has_val else None
        val_y = np.asarray(y_val, dtype=np.int64) if has_val else None

        optimizer = torch.optim.SGD(
            self._model.parameters(), lr=self.lr, momentum=self.momentum,
            weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        # The runner reseeds the global numpy stream before every fit so each
        # LOSO fold is reproducible for a given (subject, model_seed).
        best_score = -1.0
        best_epoch = 0
        for epoch in range(1, self.epochs + 1):
            perm = np.random.permutation(len(train_windows))
            perm_windows = train_windows[perm]
            perm_y = y[perm]
            self._model.train()
            running_loss = 0.0
            n_batches = 0
            for start in range(0, len(perm_windows), self.batch_size):
                idx = slice(start, min(start + self.batch_size, len(perm_windows)))
                xb = self._torch_windows(perm_windows[idx])
                yb = torch.from_numpy(perm_y[idx]).long().to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())
                n_batches += 1

            val_score = (
                self._eval_balanced(
                    np.asarray(X_val, dtype=np.float32),
                    np.asarray(y_val, dtype=np.int64),
                )
                if has_val
                else -1.0
            )
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
            if verbose and (epoch == 1 or epoch % 10 == 0):
                print(
                    f"  SSVEPformer epoch {epoch}/{self.epochs} "
                    f"loss={running_loss / max(n_batches, 1):.4f} "
                    f"val_BA={val_score:.3f}",
                    flush=True,
                )

        # Paper recipe: exactly `epochs`, no early stopping, final weights kept.
        self.best_epoch_ = best_epoch if has_val else self.epochs
        self.best_val_score_ = best_score if has_val else None
        self._model.eval()
        return self

    def _logits_numpy(self, X: np.ndarray) -> np.ndarray:
        """Full-length trials -> [N, 40] logits at the fixed decode window."""
        self._model.eval()
        windows = self._to_windows(X)
        outs = []
        with torch.no_grad():
            for i in range(0, len(windows), self.batch_size):
                batch = self._torch_windows(windows[i:i + self.batch_size])
                outs.append(self._model(batch).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._logits_numpy(X)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self._logits_numpy(X), axis=1).astype(np.int64)
