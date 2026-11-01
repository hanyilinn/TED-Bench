"""
EEGNet — Reference Implementation with Max-Norm Regularization.

Based on: Lawhern et al., 2018, "EEGNet: A Compact Convolutional Neural
Network for EEG-based Brain-Computer Interfaces", J. Neural Engineering.

This version uses Conv2dWithConstraint (max-norm=1 on spatial filters),
matching the published specification. Input shape: (B, 1, C, T).

Key differences from the simplified EEGNet in classifiers/models.py:
  - Conv2dWithConstraint with max_norm=1 on the depthwise spatial conv
  - Temporal kernel C1 = sampling_rate // 2 (e.g., 125 at 250 Hz)
  - Dynamic FC output size computation (calculateOutSize)
  - ELU activation (not ReLU)
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import BaseClassifier, class_weight_tensor


# ==============================================================================
# Max-Norm Constrained Layers (inlined from reference)
# ==============================================================================

class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with max-norm weight renormalization on every forward pass."""
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class LinearWithConstraint(nn.Linear):
    """Linear with max-norm weight renormalization."""
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super().__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


# ==============================================================================
# EEGNet Model
# ==============================================================================

class EEGNetRef(nn.Module):
    """
    EEGNet — reference architecture with max-norm constraints.

    Args:
        nChan: number of EEG channels (default 22)
        nTime: number of time samples (default 1000)
        nClass: number of classes (default 4)
        dropoutP: dropout probability (default 0.25)
        F1: number of temporal filters (default 8)
        D: depth multiplier for spatial filters (default 2)
        C1: temporal kernel size = sampling_rate // 2 (default 64 for 125 Hz-ish)
            At 250 Hz, this should be 125 for the published 0.5s kernel.
    """

    def __init__(self, nChan=22, nTime=1000, nClass=4,
                 dropoutP=0.25, F1=8, D=2, C1=64):
        super().__init__()
        self.F2 = D * F1
        self.F1 = F1
        self.D = D
        self.nChan = nChan
        self.nTime = nTime
        self.nClass = nClass

        # Block 1: Temporal Conv → Spatial Depthwise Conv (with max-norm)
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, C1), padding=(0, C1 // 2), bias=False),
            nn.BatchNorm2d(F1),
            Conv2dWithConstraint(F1, F1 * D, (nChan, 1),
                                 padding=0, bias=False, max_norm=1,
                                 groups=F1),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d((1, 4), stride=4),
            nn.Dropout(p=dropoutP),
        )

        # Block 2: Separable Convolution (depthwise temporal + pointwise)
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 22),
                      padding=(0, 22 // 2), bias=False,
                      groups=F1 * D),
            nn.Conv2d(F1 * D, self.F2, (1, 1),
                      stride=1, bias=False, padding=0),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8), stride=8),
            nn.Dropout(p=dropoutP),
        )

        # Compute output size dynamically
        self._fSize = self._calculate_out_size(nChan, nTime)

        # Classifier
        self.classifier = nn.Conv2d(self.F2, nClass, (1, self._fSize[1]))

    def _calculate_out_size(self, nChan, nTime):
        """Compute the spatial dimension after all conv+pool blocks."""
        dummy = torch.rand(1, 1, nChan, nTime)
        with torch.no_grad():
            out = self.block2(self.block1(dummy))
        return out.shape[2:]  # (1, remaining_time)

    def forward(self, x):
        # x: (B, 1, C, T) or (B, C, T) — handle both
        if x.dim() == 3:
            x = x.unsqueeze(1)
        x = self.block1(x)
        x = self.block2(x)
        x = self.classifier(x)
        x = x.squeeze(3).squeeze(2)  # (B, nClass)
        return x


# ==============================================================================
# Benchmark Wrapper
# ==============================================================================

class EEGNetRefClassifier(BaseClassifier):
    """
    EEGNet (reference) wrapped in BaseClassifier interface.

    Uses the published architecture with Conv2dWithConstraint (max-norm=1)
    spatial regularization.

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of classes
        dropoutP: dropout rate (default 0.25)
        F1: temporal filters (default 8)
        D: depth multiplier (default 2)
        C1: temporal kernel size. Set to sampling_rate//2 for published spec.
            At 250 Hz: C1=125 (0.5s kernel). Default 64 for backwards compat.
        lr, epochs, batch_size: training params
    """

    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 dropoutP=0.25, F1=8, D=2, C1=64,
                 lr=1e-3, epochs=100, batch_size=64,
                 patience=15, min_delta=1e-4, device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.dropoutP = dropoutP
        self.F1 = F1
        self.D = D
        self.C1 = C1
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _build_model(self):
        return EEGNetRef(
            nChan=self.n_channels, nTime=self.n_timepoints,
            nClass=self.n_classes, dropoutP=self.dropoutP,
            F1=self.F1, D=self.D, C1=self.C1,
        )

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        self._model = self._build_model().to(self.device)

        # X: (n_trials, n_channels, n_timepoints) → (B, 1, C, T)
        X_t = torch.from_numpy(X).float().unsqueeze(1)
        y_t = torch.from_numpy(y).long()

        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        best_score, stale_epochs, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._model(batch_X), batch_y)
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
                print(f"  EEGNetRef Epoch {epoch+1}/{self.epochs} | "
                      f"Loss: {epoch_loss/len(loader):.4f}{val_str}")
        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_val_score_ = best_score
        return self

    def predict(self, X):
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


if __name__ == "__main__":
    X = np.random.randn(16, 22, 1000).astype(np.float32)
    y = np.random.randint(0, 4, 16)
    clf = EEGNetRefClassifier(n_channels=22, n_timepoints=1000, n_classes=4,
                               epochs=5, C1=125)  # C1=125 matches 250Hz paper spec
    clf.fit(X, y, verbose=True)
    pred = clf.predict(X)
    proba = clf.predict_proba(X)
    print(f"Pred: {pred.shape}, Proba: {proba.shape}, sum={proba.sum(axis=1)[:4]}")
    print("✓ EEGNetRef smoke test passed")
