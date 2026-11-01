"""IFNet — Interactive Frequency Convolutional Neural Network wrapper.

Based on: J. Wang, L. Yao and Y. Wang, "IFNet: An Interactive Frequency
Convolutional Neural Network for Enhancing Motor Imagery Decoding from EEG,"
IEEE TNSRE, doi: 10.1109/TNSRE.2023.3257319.
Official implementation: https://github.com/Jiaheng-Wang/IFNet

Integration contract (fairness against EEGNetRef/DeepConvNet/FBCNet):
  - Input  : (N, C, T) raw microvolt trials, 4 s @ 256 Hz (T=1024), exactly
             the same arrays every other benchmark classifier receives.
  - Model  : the published IFNet (V1) verbatim, inlined below. Two-band
             filter bank (4-16, 16-40 Hz, 5th-order Butterworth) is part of
             the architecture; the band signals are concatenated on the
             channel axis and scaled by 1/5 as in the official preprocess().
             patch_size=128 so that the 1024-point trial splits into 8
             patches (official code used 125 on 750-point windows; the
             divisible value preserves the same pooling design).
  - Optimizer: AdamW(lr=2**-12, weight_decay=0.01) — the paper's setting.
             CrossEntropyLoss uses the same class-weight convention as the
             other benchmark classifiers.
  - Stopping: benchmark protocol — validation-accuracy early stopping with
             patience and best-state restore, identical to EEGNetRef.
  - No repeated-trial augmentation / CutMix / RandomErasing: the official
             repo applies those in its own pipeline; they are disabled here
             so all benchmark decoders share one training-data protocol.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import BaseClassifier, class_weight_tensor

# ---------------------------------------------------------------------------
# Model (inlined from TEEGM/models/IFNet.py; timm.trunc_normal_ replaced by
# torch.nn.init.trunc_normal_, which is available since torch 1.13)
# ---------------------------------------------------------------------------

class _Conv(nn.Module):
    def __init__(self, conv, activation=None, bn=None):
        nn.Module.__init__(self)
        self.conv = conv
        self.activation = activation
        if bn:
            self.conv.bias = None
        self.bn = bn

    def forward(self, x):
        x = self.conv(x)
        if self.bn:
            x = self.bn(x)
        if self.activation:
            x = self.activation(x)
        return x


class _InterFre(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)

    def forward(self, x):
        out = sum(x)
        out = F.gelu(out)
        return out


class _Stem(nn.Module):
    def __init__(self, in_planes, out_planes=64, kernel_size=63,
                 patch_size=128, radix=2):
        nn.Module.__init__(self)
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.mid_planes = out_planes * radix
        self.kernel_size = kernel_size
        self.radix = radix

        self.sconv = _Conv(
            nn.Conv1d(self.in_planes, self.mid_planes, 1, bias=False,
                      groups=radix),
            bn=nn.BatchNorm1d(self.mid_planes), activation=None,
        )
        self.tconv = nn.ModuleList()
        for _ in range(self.radix):
            self.tconv.append(_Conv(
                nn.Conv1d(self.out_planes, self.out_planes, kernel_size, 1,
                          groups=self.out_planes,
                          padding=kernel_size // 2, bias=False),
                bn=nn.BatchNorm1d(self.out_planes), activation=None,
            ))
            kernel_size //= 2
        self.interFre = _InterFre()
        self.downSampling = nn.AvgPool1d(patch_size, patch_size)
        self.dp = nn.Dropout(0.5)

    def forward(self, x):
        N, C, T = x.shape
        out = self.sconv(x)
        out = torch.split(out, self.out_planes, dim=1)
        out = [m(x) for x, m in zip(out, self.tconv)]
        out = self.interFre(out)
        out = self.downSampling(out)
        out = self.dp(out)
        return out


class IFNetModel(nn.Module):
    """Interactive Frequency Convolutional Neural Network (V1)."""

    def __init__(self, in_planes, out_planes=64, kernel_size=63, radix=2,
                 patch_size=128, time_points=1024, num_classes=4):
        nn.Module.__init__(self)
        if time_points % patch_size != 0:
            raise ValueError(
                f"time_points ({time_points}) must be divisible by "
                f"patch_size ({patch_size})"
            )
        self.in_planes = in_planes * radix
        self.out_planes = out_planes
        self.stem = _Stem(self.in_planes, self.out_planes, kernel_size,
                          patch_size=patch_size, radix=radix)
        self.fc = nn.Sequential(
            nn.Linear(self.out_planes * (time_points // patch_size),
                      num_classes),
        )
        self.apply(self.initParms)

    def initParms(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d)):
            if m.weight is not None:
                nn.init.constant_(m.weight, 1.0)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.Conv1d, nn.Conv2d)):
            torch.nn.init.trunc_normal_(m.weight, std=.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        N, C, T = x.shape
        out = self.stem(x)
        out = self.fc(out.flatten(1))
        return out


# ---------------------------------------------------------------------------
# Classifier wrapper
# ---------------------------------------------------------------------------

FILTER_BANK_HZ = [(4.0, 16.0), (16.0, 40.0)]
INPUT_SCALE = 5.0


class RandomCrop1D:
    """Random temporal crop to `points` samples (RTA transform)."""

    def __init__(self, points: int = 768):
        self.points = points

    def __call__(self, x: torch.Tensor, *args):
        N, C, T = x.shape
        if T <= self.points:
            return x
        s = int(torch.randint(0, T - self.points + 1, (1,)).item())
        return x[..., s:s + self.points]


class CutMix1D:
    """Within-class temporal segment swap (IFNet V2 transform)."""

    def __init__(self, probability=0.5, min_area=0.02, max_area=1 / 3):
        self.probability = probability
        self.min_area = min_area
        self.max_area = max_area

    def __call__(self, x: torch.Tensor, labels: torch.Tensor):
        _, _, width = x.size()
        for c in torch.unique(labels).tolist():
            idxes = torch.where(labels.cpu() == c)[0].tolist()
            for i in range(len(idxes) - 1):
                if torch.rand(1).item() > self.probability:
                    area = (self.min_area + torch.rand(1).item() *
                            (self.max_area - self.min_area)) * width
                    w = int(area)
                    left = int(torch.randint(0, width - w + 1, (1,)).item())
                    x[idxes[i], ..., left:left + w] = \
                        x[idxes[i + 1], ..., left:left + w]
        return x


class RandomErasing1D:
    """Random zeroing of a contiguous temporal segment."""

    def __init__(self, probability=0.5, min_area=0.02, max_area=1 / 3):
        self.probability = probability
        self.min_area = min_area
        self.max_area = max_area

    def __call__(self, x: torch.Tensor, *args):
        N, C, T = x.shape
        for i in range(N):
            if torch.rand(1).item() > self.probability:
                area = (self.min_area + torch.rand(1).item() *
                        (self.max_area - self.min_area)) * T
                w = int(area)
                left = int(torch.randint(0, T - w + 1, (1,)).item())
                x[i, ..., left:left + w] = 0.0
        return x


class RepeatedTrialAugmentation1D:
    """Repeat each batch sample m times with independent transforms."""

    def __init__(self, transforms, m: int = 5):
        self.transforms = transforms
        self.m = m

    def __call__(self, x: torch.Tensor, y: torch.Tensor):
        if self.m <= 1:
            return x, y
        data = torch.cat([self.transforms(x.clone(), y)
                          for _ in range(self.m)], dim=0)
        labels = torch.cat([y] * self.m, dim=0)
        return data, labels


def build_rta(m: int = 5, crop_points: int = 768):
    """Compose the paper's RTA transform stack (RandomCrop + CutMix + Erase)."""
    def transform(x, y):
        x = RandomCrop1D(crop_points)(x)
        x = CutMix1D()(x, y)
        x = RandomErasing1D()(x)
        return x
    return RepeatedTrialAugmentation1D(transform, m=m)


def _filter_bank(X: np.ndarray, sfreq: float) -> np.ndarray:
    """Band-pass filter bank + channel concatenation + 1/5 scaling.

    Mirrors the official preprocess(): each bank signal is filtered with a
    5th-order Butterworth band-pass (causal), concatenated on the channel
    axis ([N, C, T] -> [N, B*C, T]) and scaled by 1/5.  The official code
    uses lfilter with 'ba' coefficients; sosfilt is numerically equivalent
    and avoids high-order stability issues, so it is used here.
    """
    bands = []
    for low, high in FILTER_BANK_HZ:
        sos = signal.butter(5, [low, high], btype="bandpass", fs=sfreq,
                            output="sos")
        filtered = signal.sosfilt(sos, X, axis=-1)
        bands.append(filtered)
    eeg = np.concatenate(bands, axis=1).astype(np.float32)
    return (eeg - 0.0) / INPUT_SCALE


class IFNetClassifier(BaseClassifier):
    """IFNet wrapped in the benchmark BaseClassifier interface.

    Args:
        n_channels, n_timepoints, n_classes: input geometry (256 Hz trials)
        embed_dims: stem output features (default 64)
        kernel_size: temporal depthwise kernel (default 63)
        radix: number of frequency bands (default 2)
        patch_size: temporal pooling size (default 128 for 1024 points)
        lr, weight_decay: paper optimizer settings (2**-12, 0.01)
        epochs, batch_size, patience, min_delta: benchmark training protocol
        sfreq: sampling rate used by the filter bank (default 256)
    """

    def __init__(self, n_channels=22, n_timepoints=1024, n_classes=4,
                 embed_dims=64, kernel_size=63, radix=2, patch_size=128,
                 lr=2.0 ** -12, weight_decay=0.01, epochs=100,
                 batch_size=32, patience=15, min_delta=1e-4, sfreq=256.0,
                 rta_m=0, rta_crop_points=768, device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.embed_dims = embed_dims
        self.kernel_size = kernel_size
        self.radix = radix
        self.patch_size = patch_size
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.sfreq = float(sfreq)
        self.rta_m = int(rta_m)
        self.rta_crop_points = int(rta_crop_points)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _build_model(self):
        return IFNetModel(
            in_planes=self.n_channels, out_planes=self.embed_dims,
            kernel_size=self.kernel_size, radix=self.radix,
            patch_size=self.patch_size, time_points=self.n_timepoints,
            num_classes=self.n_classes,
        )

    def _preprocess(self, X: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            _filter_bank(np.asarray(X, dtype=np.float64), self.sfreq)
        )

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        self._model = self._build_model().to(self.device)
        X_t = self._preprocess(X)
        y_t = torch.from_numpy(np.asarray(y)).long()

        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.AdamW(
            self._model.parameters(), lr=self.lr,
            weight_decay=self.weight_decay,
        )
        rta = build_rta(self.rta_m, self.rta_crop_points) \
            if self.rta_m > 0 else None

        # Filter-bank preprocessing is expensive (two 5th-order passes over
        # the whole trial array), so cache the validation tensors once.
        if X_val is not None and y_val is not None:
            X_val_t = self._preprocess(X_val).to(self.device)
            y_val_ref = np.asarray(y_val)
        else:
            X_val_t, y_val_ref = None, None

        best_score, stale_epochs, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device, non_blocking=True)
                batch_y = batch_y.to(self.device, non_blocking=True)
                if rta:
                    batch_X, batch_y = rta(batch_X, batch_y)
                optimizer.zero_grad()
                loss = criterion(self._model(batch_X), batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            val_str = ""
            if X_val_t is not None:
                self._model.eval()
                with torch.no_grad():
                    logits = self._model(X_val_t)
                val_pred = logits.argmax(dim=1).cpu().numpy()
                val_acc = float(np.mean(val_pred == y_val_ref))
                val_str = f" | Val Acc: {val_acc:.4f}"
                if val_acc > best_score + self.min_delta:
                    best_score, stale_epochs = val_acc, 0
                    best_state = copy.deepcopy(self._model.state_dict())
                    self.best_epoch_ = epoch + 1
                else:
                    stale_epochs += 1
                if stale_epochs >= self.patience:
                    break
            if verbose and (epoch + 1) % 20 == 0:
                print(f"  IFNet Epoch {epoch+1}/{self.epochs} | "
                      f"Loss: {epoch_loss/len(loader):.4f}{val_str}")
        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_val_score_ = best_score
        return self

    def predict(self, X):
        self._model.eval()
        X_t = self._preprocess(X).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        self._model.eval()
        X_t = self._preprocess(X).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    for n_ch, n_cls in ((22, 4), (62, 2)):
        X = rng.randn(64, n_ch, 1024).astype(np.float32) * 10.0
        y = rng.randint(0, n_cls, 64)
        clf = IFNetClassifier(n_channels=n_ch, n_timepoints=1024,
                              n_classes=n_cls, epochs=3, batch_size=16)
        clf.fit(X, y, X[:16], y[:16], verbose=True)
        pred = clf.predict(X)
        proba = clf.predict_proba(X)
        assert pred.shape == (64,)
        assert np.allclose(proba.sum(axis=1), 1.0)
        print(f"OK n_ch={n_ch} n_cls={n_cls} pred={pred.shape} "
              f"proba={proba.shape}")
