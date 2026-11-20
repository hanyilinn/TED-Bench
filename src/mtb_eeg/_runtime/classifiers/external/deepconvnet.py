"""
DeepConvNet Classifier -- Self-Contained Implementation.

Reference:
  Schirrmeister et al., 2017, "Deep learning with convolutional neural networks
  for EEG decoding and visualization" (Human Brain Mapping).

Based on the TSception baselines implementation (TSception-main/code/baselines.py).
This file is fully self-contained: deepConvNet, Conv2dWithConstraint, and
LinearWithConstraint are copied inline.  No imports from reference repos.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
from classifiers.models import BaseClassifier, class_weight_tensor


# ==============================================================================
# Core Layers -- Weight-Normalised Conv2d and Linear
# ==============================================================================

class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d with max-norm weight constraint applied on every forward pass.

    After each forward, weights are renormalised so that the L2 norm of each
    filter (across dim=0) does not exceed ``max_norm``.
    """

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
    """Linear with max-norm weight constraint applied on every forward pass.

    After each forward, weights are renormalised so that the L2 norm of each
    output unit (across dim=0) does not exceed ``max_norm``.
    """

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


# ==============================================================================
# DeepConvNet Architecture  (Schirrmeister et al., 2017)
# ==============================================================================

class DeepConvNet(nn.Module):
    """Deep Convolutional Network for EEG decoding.

    Architecture
    ------------
    * First block: temporal conv (1,5) -> spatial conv (C,1) -> BN -> ELU
                   -> MaxPool (1,3)
    * Four middle blocks: each [Dropout -> Conv(1,5) -> BN -> ELU -> MaxPool(1,3)]
      with filter progression 25 -> 50 -> 100 -> 200.
    * Last block: Conv(1, T') projecting to n_classes.

    Input shape  : (B, 1, nChan, nTime)
    Output shape : (B, nClass)  -- raw logits
    """

    # ------------------------------------------------------------------
    # Block builders
    # ------------------------------------------------------------------
    def convBlock(self, inF, outF, dropoutP, kernalSize, *args, **kwargs):
        return nn.Sequential(
            nn.Dropout(p=dropoutP),
            Conv2dWithConstraint(inF, outF, kernalSize, bias=False,
                                 max_norm=2, *args, **kwargs),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    def firstBlock(self, outF, dropoutP, kernalSize, nChan, *args, **kwargs):
        return nn.Sequential(
            Conv2dWithConstraint(1, outF, kernalSize, padding=0,
                                 max_norm=2, *args, **kwargs),
            Conv2dWithConstraint(25, 25, (nChan, 1), padding=0,
                                 bias=False, max_norm=2),
            nn.BatchNorm2d(outF),
            nn.ELU(),
            nn.MaxPool2d((1, 3), stride=(1, 3)),
        )

    def lastBlock(self, inF, outF, kernalSize, *args, **kwargs):
        return nn.Sequential(
            Conv2dWithConstraint(inF, outF, kernalSize,
                                 max_norm=0.5, *args, **kwargs))

    # ------------------------------------------------------------------
    # Output-size calculator
    # ------------------------------------------------------------------
    def calculateOutSize(self, model, nChan, nTime):
        """Feed a dummy tensor through *model* and return spatial dims."""
        data = torch.rand(1, 1, nChan, nTime)
        model.eval()
        with torch.no_grad():
            out = model(data).shape
        return out[2:]  # (H, W) after convs

    # ------------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------------
    def __init__(self, nChan, nTime, nClass=2, dropoutP=0.25,
                 *args, **kwargs):
        super(DeepConvNet, self).__init__()

        # Kernel (1, 5): the original paper uses (1, 10), but (1, 5) gives
        # slightly better accuracy for shorter segments (<4 s) with a smaller
        # model footprint.
        kernalSize = (1, 5)
        nFilt_FirstLayer = 25
        nFiltLaterLayer = [25, 50, 100, 200]

        firstLayer = self.firstBlock(nFilt_FirstLayer, dropoutP,
                                     kernalSize, nChan)
        middleLayers = nn.Sequential(*[
            self.convBlock(inF, outF, dropoutP, kernalSize)
            for inF, outF in zip(nFiltLaterLayer, nFiltLaterLayer[1:])
        ])

        self.allButLastLayers = nn.Sequential(firstLayer, middleLayers)

        self.fSize = self.calculateOutSize(self.allButLastLayers,
                                           nChan, nTime)
        self.lastLayer = self.lastBlock(nFiltLaterLayer[-1], nClass,
                                        (1, self.fSize[1]))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------
    def forward(self, x):
        # x: (B, 1, C, T)
        x = self.allButLastLayers(x)
        x = self.lastLayer(x)
        x = torch.squeeze(x, 3)   # remove H dim (size 1)
        x = torch.squeeze(x, 2)   # remove W dim after last conv
        return x                  # (B, nClass)


# ==============================================================================
# DeepConvNetClassifier -- BaseClassifier wrapper
# ==============================================================================

class DeepConvNetClassifier(BaseClassifier):
    """DeepConvNet wrapped in the :class:`BaseClassifier` interface.

    Parameters
    ----------
    n_channels : int
        Number of EEG channels.
    n_timepoints : int
        Number of time samples per trial.
    n_classes : int
        Number of output classes.
    dropoutP : float
        Dropout probability (default 0.5, following Schirrmeister et al.).
    lr : float
        Learning rate for Adam optimiser.
    epochs : int
        Number of training epochs.
    batch_size : int
        Mini-batch size.
    device : str
        ``"cpu"``, ``"cuda"``, or ``"auto"`` (default).
    """

    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 dropoutP=0.5, lr=1e-3, epochs=100, batch_size=64,
                 patience=15, min_delta=1e-4, device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.dropoutP = dropoutP
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model = None  # built lazily in fit()

    # ------------------------------------------------------------------
    # Model builder
    # ------------------------------------------------------------------
    def _build_model(self):
        """Instantiate the raw DeepConvNet architecture."""
        return DeepConvNet(
            nChan=self.n_channels,
            nTime=self.n_timepoints,
            nClass=self.n_classes,
            dropoutP=self.dropoutP,
        )

    # ------------------------------------------------------------------
    # fit / predict / predict_proba
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        """Train DeepConvNet.

        Parameters
        ----------
        X : np.ndarray, shape ``(n_trials, n_channels, n_timepoints)``
        y : np.ndarray, shape ``(n_trials,)`` -- integer labels
        X_val, y_val : optional validation arrays (same shape convention).
        verbose : bool
            If True, print loss (and val accuracy when provided) every
            ``max(1, epochs // 5)`` epochs.
        """
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).float()
        y_t = torch.from_numpy(np.asarray(y, dtype=np.int64)).long()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size,
                            shuffle=True)

        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        report_every = max(1, self.epochs // 5)

        best_score, stale_epochs, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                # X arrives as (B, C, T) -- add singleton channel dim
                batch_X = batch_X.to(self.device).unsqueeze(1)   # -> (B,1,C,T)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                out = self._model(batch_X)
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
            if verbose and (epoch + 1) % report_every == 0:
                print(f"  Epoch {epoch + 1:3d}/{self.epochs} "
                      f"| Loss: {epoch_loss / len(loader):.4f}{val_str}")

        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_val_score_ = best_score

        return self

    def _predict_logits(self, X):
        """Return raw logits as a GPU/CPU tensor (no grad)."""
        self._model.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32)).float()
        X_t = X_t.to(self.device).unsqueeze(1)   # (B,C,T) -> (B,1,C,T)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits

    def predict(self, X):
        """Predict class labels.

        Parameters
        ----------
        X : np.ndarray, shape ``(n_trials, n_channels, n_timepoints)``

        Returns
        -------
        np.ndarray, shape ``(n_trials,)`` -- integer class labels.
        """
        logits = self._predict_logits(X)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        """Predict class probabilities via softmax.

        Parameters
        ----------
        X : np.ndarray, shape ``(n_trials, n_channels, n_timepoints)``

        Returns
        -------
        np.ndarray, shape ``(n_trials, n_classes)``
        """
        logits = self._predict_logits(X)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ==============================================================================
# Smoke Test
# ==============================================================================
if __name__ == "__main__":
    print("=== DeepConvNetClassifier Smoke Test ===\n")

    rng = np.random.RandomState(42)
    n_trials, n_channels, n_timepoints = 120, 22, 500
    n_classes = 3

    X = rng.randn(n_trials, n_channels, n_timepoints).astype(np.float32)
    y = rng.randint(0, n_classes, size=n_trials)

    print(f"Data:  X={X.shape}, y={y.shape}, classes={n_classes}")

    clf = DeepConvNetClassifier(
        n_channels=n_channels,
        n_timepoints=n_timepoints,
        n_classes=n_classes,
        dropoutP=0.5,
        lr=1e-3,
        epochs=5,
        batch_size=16,
        device="cpu",
    )

    print(f"Device: {clf.device}")
    n_params = sum(p.numel() for p in clf._build_model().parameters())
    print(f"Parameters: {n_params:,}")

    print("\nTraining for 5 epochs ...")
    clf.fit(X, y, verbose=True)

    print("\nInference:")
    preds = clf.predict(X)
    proba = clf.predict_proba(X)
    acc = np.mean(preds == y)
    print(f"  Accuracy:           {acc:.4f}")
    print(f"  Predictions (10):   {preds[:10].tolist()}")
    print(f"  Proba shape:        {proba.shape}")
    print(f"  Proba row-sum (5):  {proba.sum(axis=1)[:5].tolist()}")

    print("\n=== Smoke Test PASSED ===")
