"""AttnSleep classifier (single 30s epoch in -> stage out), BaseClassifier adapter.

One epoch is one classification unit (like a trial in the MI/SSVEP branches): the
per-window Transformer in ``vendor/sleep/attnsleep_model.AttnSleep`` sees
``[B,1,3000]`` and emits ``[B,5]``.  Recipe (mirrors the upstream AttnSleep trainer,
weighted for the 5-class imbalance of sleep staging): Adam, weighted cross-entropy
(inverse-frequency, the repo-standard ``class_weight_tensor``), early stopping on
validation macro-F1 with best-state restore.  Input amplitude is z-scored per epoch
on the fly (a pure re-scaling: ``x -= mean; x /= std`` over the 30 s window), which
decouples the decoder from absolute unit and from any global gain a denoiser may
leave on the signal.

Normalization is deliberately *not* a tunable here: raw µV epochs in (n,3000) ->
per-epoch z-score -> (n,1,3000).  See the sleep README for the rationale.
"""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from classifiers.models import BaseClassifier, class_weight_tensor
from classifiers.task_specific.vendor.sleep.attnsleep_model import AttnSleep

# Branch-default recipe (frozen once smoke has calibrated wall-clock).
DEFAULT_EPOCHS = 100
DEFAULT_PATIENCE = 15
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3


def _per_epoch_zscore(x: np.ndarray) -> np.ndarray:
    """(n,1,T) -> z-score along the time axis (in-place-safe)."""
    x = x.astype(np.float32, copy=True)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / (std + 1e-6)


class AttnSleepClassifier(BaseClassifier):
    """AttnSleep single-epoch staging classifier (100 Hz / 3000-pt input)."""

    def __init__(
        self,
        n_channels: int = 1,
        n_timepoints: int = 3000,
        n_classes: int = 5,
        sfreq: int = 100,
        lr: float = DEFAULT_LR,
        batch_size: int = DEFAULT_BATCH_SIZE,
        epochs: int = DEFAULT_EPOCHS,
        patience: int = DEFAULT_PATIENCE,
        device: str = "cuda",
        seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_timepoints = int(n_timepoints)
        self.n_classes = int(n_classes)
        self.sfreq = int(sfreq)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.seed = seed
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model: Optional[AttnSleep] = None
        self.best_epoch_: Optional[int] = None
        self.best_val_score_: Optional[float] = None

    # ------------------------------------------------------------------ #
    # predict
    # ------------------------------------------------------------------ #
    def _predict_logits(self, X: np.ndarray) -> np.ndarray:
        model = self._model
        if model is None:
            raise RuntimeError("AttnSleepClassifier.predict before fit")
        model.eval()
        z = np.asarray(X, dtype=np.float32)
        if z.ndim == 2:                                     # (n, T) -> (n,1,T)
            z = z[:, None, :]
        z = _per_epoch_zscore(z)
        n = len(z)
        out = np.empty((n, self.n_classes), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, n, self.batch_size):
                batch = z[start:start + self.batch_size]
                tensor = torch.from_numpy(batch).to(self.device)
                logits = model(tensor)
                out[start:start + self.batch_size] = logits.cpu().numpy()
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._predict_logits(X)
        proba = np.exp(logits - logits.max(axis=1, keepdims=True))
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self._predict_logits(X)
        return np.argmax(logits, axis=1).astype(np.int64)

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self, X, y, X_val=None, y_val=None, verbose: bool = False, **kwargs):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim == 2:
            X = X[:, None, :]
        X_val = None if X_val is None else np.asarray(X_val, dtype=np.float32)
        if X_val is not None and X_val.ndim == 2:
            X_val = X_val[:, None, :]

        if self.seed is not None:
            torch.manual_seed(self.seed)
            np.random.seed(self.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.seed)

        device = self.device
        self._model = AttnSleep().to(device)
        weight = class_weight_tensor(y, self.n_classes, device)
        criterion = nn.CrossEntropyLoss(weight=weight)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        x_t = torch.from_numpy(_per_epoch_zscore(X))
        y_t = torch.from_numpy(y)
        dataset = torch.utils.data.TensorDataset(x_t, y_t)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=self.batch_size, shuffle=True,
            drop_last=False, generator=torch.Generator().manual_seed(
                self.seed if self.seed is not None else 0),
        )
        has_val = X_val is not None and y_val is not None
        if has_val:
            val_z = _per_epoch_zscore(X_val)
            val_y = np.asarray(y_val, dtype=np.int64)

        best_score, stale, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            running = 0.0
            n_batches = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = self._model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running += float(loss.item())
                n_batches += 1
            if has_val:
                preds = self.predict(val_z)
                score = float(f1_score(val_y, preds, average="macro", zero_division=0))
            else:
                score = -float(running / max(n_batches, 1))
            if verbose:
                print(f"  [AttnSleep] ep {epoch+1}/{self.epochs} "
                      f"loss {running/max(n_batches,1):.3f} val_macroF1 {score:.4f}")
            if score > best_score + 1e-4:
                best_score, stale = score, 0
                best_state = copy.deepcopy(self._model.state_dict())
                self.best_epoch_ = epoch + 1
                self.best_val_score_ = score
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self._model.load_state_dict(best_state)
        self._model.to("cpu")
        self.device = "cpu"
        return self
