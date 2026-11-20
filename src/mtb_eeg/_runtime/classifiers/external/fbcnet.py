"""
FBCNet Classifier Wrapper.

FBCNet: Filter-Bank Convolutional Network for EEG decoding.
Reference: Mane et al., 2021, "FBCNet: A Multi-view CNN for MI-EEG Classification"

Architecture summary:
  - Input: (B, 1, C, T, nBands) — multi-band EEG
  - SCB (Spatial Convolution Block): grouped Conv2d across channels per band,
    producing m spatial filters per band.
  - Temporal variance: time axis split into strideFactor segments, then
    LogVar / Var / Std pooled within each segment.
  - FC + LogSoftmax classifier.

FILTER-BANK PREPROCESSING:
  Nine non-overlapping 4-Hz Butterworth bands from 4 to 40 Hz are computed
  lazily per mini-batch, avoiding the invalid replicated-band placeholder and
  a 9x full-dataset memory expansion.

Self-contained: all FBCNet dependencies (Conv2dWithConstraint,
LinearWithConstraint, VarLayer, LogVarLayer, StdLayer, swish) are inlined.
"""

import sys
from pathlib import Path

# Ensure project root is on sys.path (needed when run as standalone script)
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import BaseClassifier, class_weight_tensor


# ==============================================================================
# Inlined FBCNet building blocks (from the reference repository)
# ==============================================================================

class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with max-norm weight constraint applied after each forward pass."""

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)


class LinearWithConstraint(nn.Linear):
    """Linear layer with max-norm weight constraint applied after each forward pass."""

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(LinearWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(LinearWithConstraint, self).forward(x)


class VarLayer(nn.Module):
    """Variance along a given dimension (keeps dim)."""

    def __init__(self, dim):
        super(VarLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return x.var(dim=self.dim, keepdim=True)


class StdLayer(nn.Module):
    """Standard deviation along a given dimension (keeps dim)."""

    def __init__(self, dim):
        super(StdLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return x.std(dim=self.dim, keepdim=True)


class LogVarLayer(nn.Module):
    """Log-variance along a given dimension (keeps dim). Clamped for numerical safety."""

    def __init__(self, dim):
        super(LogVarLayer, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.log(
            torch.clamp(x.var(dim=self.dim, keepdim=True), 1e-6, 1e6)
        )


class Swish(nn.Module):
    """Swish activation: x * sigmoid(x)."""

    def __init__(self):
        super(Swish, self).__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


# ==============================================================================
# FBCNet model (from the reference repository, exact replica)
# ==============================================================================

class FBCNet(nn.Module):
    """
    Filter-Bank Convolutional Network.

    Input shape:  (B, 1, nChan, nTime, nBands)
    Output shape: (B, nClass) — log-softmax probabilities
    """

    def SCB(self, m, nChan, nBands, doWeightNorm=True):
        """
        Spatial Convolution Block.

        Args:
            m: number of spatial filters per band
            nChan: number of EEG channels
            nBands: number of frequency bands
            doWeightNorm: whether to apply max-norm constraint

        Returns:
            Sequential: Conv2dWithConstraint → BatchNorm2d → Swish
        """
        return nn.Sequential(
            Conv2dWithConstraint(
                nBands, m * nBands, (nChan, 1),
                groups=nBands,
                max_norm=2,
                doWeightNorm=doWeightNorm,
                padding=0,
            ),
            nn.BatchNorm2d(m * nBands),
            Swish(),
        )

    def LastBlock(self, inF, outF, doWeightNorm=True):
        """
        Final classification block.

        Args:
            inF: input features (m * nBands * strideFactor)
            outF: number of classes

        Returns:
            Sequential: LinearWithConstraint → LogSoftmax
        """
        return nn.Sequential(
            LinearWithConstraint(
                inF, outF, max_norm=0.5, doWeightNorm=doWeightNorm
            ),
            nn.LogSoftmax(dim=1),
        )

    def __init__(
        self,
        nChan,
        nTime,
        nClass=2,
        nBands=9,
        m=32,
        temporalLayer="LogVarLayer",
        strideFactor=4,
        doWeightNorm=True,
    ):
        """
        Args:
            nChan: number of EEG channels
            nTime: number of time points per trial
            nClass: number of output classes
            nBands: number of frequency bands
            m: number of spatial filters per band
            temporalLayer: temporal aggregation layer type
                           ("LogVarLayer", "VarLayer", "StdLayer")
            strideFactor: number of temporal segments for variance pooling
            doWeightNorm: whether to apply max-norm weight constraint
        """
        super(FBCNet, self).__init__()

        self.nBands = nBands
        self.m = m
        self.strideFactor = strideFactor

        # Spatial convolution block
        self.scb = self.SCB(m, nChan, self.nBands, doWeightNorm=doWeightNorm)

        # Temporal aggregation layer (looked up by name from module namespace)
        _temporal_registry = {
            "LogVarLayer": LogVarLayer,
            "VarLayer": VarLayer,
            "StdLayer": StdLayer,
        }
        self.temporalLayer = _temporal_registry[temporalLayer](dim=3)

        # FC + LogSoftmax classifier
        fc_in = self.m * self.nBands * self.strideFactor
        self.lastLayer = self.LastBlock(fc_in, nClass, doWeightNorm=doWeightNorm)

    def forward(self, x):
        """
        Args:
            x: (B, 1, nChan, nTime, nBands)

        Returns:
            (B, nClass) log-softmax probabilities
        """
        # Reorder to (B, nBands, nChan, nTime) so grouped conv sees bands as channels
        x = torch.squeeze(x.permute((0, 4, 2, 3, 1)), dim=4)
        # Spatial conv: (B, nBands, nChan, nTime) → (B, m*nBands, 1, nTime)
        x = self.scb(x)
        # Reshape into temporal segments: (B, m*nBands, strideFactor, nTime//strideFactor)
        x = x.reshape(
            [*x.shape[0:2], self.strideFactor, int(x.shape[3] / self.strideFactor)]
        )
        # Variance pooling within each segment → (B, m*nBands, strideFactor, 1)
        x = self.temporalLayer(x)
        # Flatten → (B, m*nBands*strideFactor)
        x = torch.flatten(x, start_dim=1)
        # FC + LogSoftmax → (B, nClass)
        x = self.lastLayer(x)
        return x


# ==============================================================================
# FBCNetClassifier — BaseClassifier wrapper
# ==============================================================================

class FBCNetClassifier(BaseClassifier):
    """
    FBCNet wrapped in the BaseClassifier interface.

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of output classes
        nBands: number of filter banks (default 9)
        m: number of spatial filters per band (default 32)
        strideFactor: number of temporal segments for variance pooling (default 4)
        temporalLayer: variance layer type (default "LogVarLayer")
        doWeightNorm: enable max-norm weight constraint (default True)
        lr: learning rate
        epochs: number of training epochs
        batch_size: mini-batch size
        device: "auto", "cuda", or "cpu"
    """

    def __init__(
        self,
        n_channels=22,
        n_timepoints=1000,
        n_classes=4,
        nBands=9,
        m=32,
        strideFactor=4,
        temporalLayer="LogVarLayer",
        doWeightNorm=True,
        lr=1e-3,
        epochs=100,
        batch_size=64,
        sfreq=256,
        patience=15,
        min_delta=1e-4,
        device="auto",
    ):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.nBands = nBands
        self.m = m
        self.strideFactor = strideFactor
        self.temporalLayer = temporalLayer
        self.doWeightNorm = doWeightNorm
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.sfreq = float(sfreq)
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        if self.nBands != 9:
            raise ValueError("Validated FBCNet preprocessing requires nBands=9")

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self._model = None

    def _build_model(self):
        """Instantiate the FBCNet model."""
        return FBCNet(
            nChan=self.n_channels,
            nTime=self.n_timepoints,
            nClass=self.n_classes,
            nBands=self.nBands,
            m=self.m,
            strideFactor=self.strideFactor,
            temporalLayer=self.temporalLayer,
            doWeightNorm=self.doWeightNorm,
        )

    def _preprocess(self, X):
        """
        Convert (B, C, T) to true filter-bank input (B, 1, C, T, 9).
        """
        from scipy.signal import butter, sosfiltfilt

        if isinstance(X, torch.Tensor):
            X = X.detach().cpu().numpy()
        X = np.asarray(X, dtype=np.float32)
        bands = [(low, low + 4) for low in range(4, 40, 4)]
        filtered = np.empty((*X.shape, self.nBands), dtype=np.float32)
        nyquist = self.sfreq / 2.0
        for band_index, (low, high) in enumerate(bands):
            sos = butter(
                4,
                [low / nyquist, high / nyquist],
                btype="band",
                output="sos",
            )
            filtered[..., band_index] = sosfiltfilt(
                sos, X, axis=-1
            ).astype(np.float32)
        return torch.from_numpy(filtered).unsqueeze(1)

    # ------------------------------------------------------------------
    # BaseClassifier interface
    # ------------------------------------------------------------------

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        """
        Train FBCNet.

        Args:
            X: (n_trials, n_channels, n_timepoints) — float32
            y: (n_trials,) — integer class labels
            X_val, y_val: optional validation set for per-epoch monitoring
            verbose: if True, print progress every 20 epochs
        """
        self._model = self._build_model().to(self.device)

        # Keep raw data in host memory; expand to nine bands per mini-batch.
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        y_t = torch.from_numpy(y).long()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        # FBCNet outputs LogSoftmax → pair with NLLLoss
        criterion = nn.NLLLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        best_score, stale_epochs, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = self._preprocess(batch_X).to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                out = self._model(batch_X)          # (B, n_classes) log-probs
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            val_str = ""
            if X_val is not None and y_val is not None:
                val_pred = np.concatenate([
                    self.predict(X_val[start:start + self.batch_size])
                    for start in range(0, len(X_val), self.batch_size)
                ])
                val_acc = float(np.mean(val_pred == y_val))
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
                print(
                    f"  FBCNet Epoch {epoch + 1}/{self.epochs} | "
                    f"Loss: {epoch_loss / len(loader):.4f}{val_str}"
                )

        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_val_score_ = best_score

        return self

    def predict(self, X):
        """
        Predict class labels.

        Args:
            X: (n_trials, n_channels, n_timepoints)

        Returns:
            (n_trials,) int64 array of predicted class labels.
        """
        self._model.eval()
        X_t = self._preprocess(X).to(self.device)
        with torch.no_grad():
            log_probs = self._model(X_t)        # log-softmax: monotonic, argmax is valid
        return log_probs.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        """
        Predict class probabilities.

        Args:
            X: (n_trials, n_channels, n_timepoints)

        Returns:
            (n_trials, n_classes) float32 array of class probabilities.
        """
        self._model.eval()
        X_t = self._preprocess(X).to(self.device)
        with torch.no_grad():
            log_probs = self._model(X_t)        # LogSoftmax output
            probs = torch.exp(log_probs)        # → proper probabilities
        return probs.cpu().numpy()


# ==============================================================================
# Smoke test
# ==============================================================================

if __name__ == "__main__":
    print("=== FBCNetClassifier Smoke Test ===")

    # Synthetic data: 50 trials, 22 channels, 1000 timepoints, 4 classes
    rng = np.random.RandomState(42)
    n_trials, n_ch, n_tp, n_cls = 50, 22, 1000, 4
    X = rng.randn(n_trials, n_ch, n_tp).astype(np.float32)
    y = rng.randint(0, n_cls, size=n_trials)

    clf = FBCNetClassifier(
        n_channels=n_ch,
        n_timepoints=n_tp,
        n_classes=n_cls,
        nBands=9,
        m=32,
        strideFactor=4,
        epochs=5,          # short for smoke test
        batch_size=16,
        lr=1e-3,
    )

    print(f"Device: {clf.device}")
    print(f"Input  shape: {X.shape}")
    print(f"Labels shape: {y.shape}")

    # Build model and check parameter count
    model = clf._build_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"FBCNet parameters: {n_params:,}")

    # Check forward pass shape
    X_t = clf._preprocess(X[:2])
    with torch.no_grad():
        out = model(X_t)
    print(f"Forward output shape (2 trials): {out.shape}  (expected: (2, {n_cls}))")

    # Train
    clf.fit(X, y, verbose=True)
    print("Training complete.")

    # Predict
    preds = clf.predict(X)
    probs = clf.predict_proba(X)
    acc = np.mean(preds == y)
    print(f"Train accuracy: {acc:.4f}")
    print(f"Predictions shape: {preds.shape}")
    print(f"Probabilities shape: {probs.shape}")
    print(f"Probabilities sum check (first 3): {probs[:3].sum(axis=1)}")

    print("=== Smoke test passed ===")
