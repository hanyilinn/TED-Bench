"""
TSception Classifier for EEG-based Emotion Recognition.

TSception is a deep learning framework designed for emotion detection from EEG,
published at IJCNN 2020. It uses a multi-scale temporal convolutional layer
(Tception) followed by an asymmetric spatial convolutional layer (Sception) to
capture both temporal dynamics and spatial asymmetries in emotional EEG.

This file is self-contained — it includes the full TSception and TSceptionIJCNN
model definitions (adapted from the official implementation) plus a
scikit-learn-style wrapper that follows the BaseClassifier interface.

Reference:
    Y. Ding et al., "TSception: A Deep Learning Framework for Emotion Detection
    Using EEG," 2020 International Joint Conference on Neural Networks (IJCNN),
    Glasgow, UK, 2020, pp. 1-7, doi: 10.1109/IJCNN48605.2020.9206750.

Target Dataset: DEAP
    - 32 EEG channels, 128 Hz sampling rate
    - Emotion dimensions: valence, arousal (binary classification per dimension)

Usage:
    from classifiers.task_specific.tsception import TSceptionClassifier

    clf = TSceptionClassifier(
        n_channels=32, n_timepoints=8064, n_classes=2,
        sampling_rate=128, num_T=15, num_S=15, hidden=32,
        dropout_rate=0.5, lr=1e-3, epochs=100, batch_size=64,
        device='cuda'
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)
"""

import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import BaseClassifier, class_weight_tensor


# ==============================================================================
# Model Definitions (self-contained copy from official TSception repository)
# ==============================================================================

class _TSception(nn.Module):
    """Original TSception model — used by default."""

    def conv_block(self, in_chan, out_chan, kernel, step, pool):
        return nn.Sequential(
            nn.Conv2d(in_channels=in_chan, out_channels=out_chan,
                      kernel_size=kernel, stride=step),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool), stride=(1, pool)))

    def __init__(self, num_classes, input_size, sampling_rate, num_T, num_S,
                 hidden, dropout_rate):
        # input_size: (1, n_channels, n_timepoints)
        super().__init__()
        self.inception_window = [0.5, 0.25, 0.125]
        self.pool = 8

        # Temporal inception: three branches with different kernel widths
        self.Tception1 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[0] * sampling_rate)), 1, self.pool)
        self.Tception2 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[1] * sampling_rate)), 1, self.pool)
        self.Tception3 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[2] * sampling_rate)), 1, self.pool)

        # Spatial convolution: two branches (full and half channel span)
        self.Sception1 = self.conv_block(
            num_T, num_S, (int(input_size[1]), 1), 1, int(self.pool * 0.25))
        self.Sception2 = self.conv_block(
            num_T, num_S, (int(input_size[1] * 0.5), 1),
            (int(input_size[1] * 0.5), 1), int(self.pool * 0.25))

        # Fusion layer
        self.fusion_layer = self.conv_block(num_S, num_S, (3, 1), 1, 4)

        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_s = nn.BatchNorm2d(num_S)
        self.BN_fusion = nn.BatchNorm2d(num_S)

        self.fc = nn.Sequential(
            nn.Linear(num_S, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        # x: (B, 1, C, T)
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)

        z = self.Sception1(out)
        out_ = z
        z = self.Sception2(out)
        out_ = torch.cat((out_, z), dim=2)
        out = self.BN_s(out_)

        out = self.fusion_layer(out)
        out = self.BN_fusion(out)
        out = torch.squeeze(torch.mean(out, dim=-1), dim=-1)
        out = self.fc(out)
        return out


class _TSceptionIJCNN(nn.Module):
    """TSceptionIJCNN variant — flattens instead of using a fusion layer."""

    def conv_block(self, in_chan, out_chan, kernel, step, pool):
        return nn.Sequential(
            nn.Conv2d(in_channels=in_chan, out_channels=out_chan,
                      kernel_size=kernel, stride=step, padding=0),
            nn.LeakyReLU(),
            nn.AvgPool2d(kernel_size=(1, pool), stride=(1, pool)))

    def __init__(self, num_classes, input_size, sampling_rate, num_T, num_S,
                 hidden, dropout_rate):
        # input_size: (1, n_channels, n_timepoints)
        super().__init__()
        self.inception_window = [0.5, 0.25, 0.125]
        self.pool = 8

        self.Tception1 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[0] * sampling_rate)), 1, self.pool)
        self.Tception2 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[1] * sampling_rate)), 1, self.pool)
        self.Tception3 = self.conv_block(
            1, num_T,
            (1, int(self.inception_window[2] * sampling_rate)), 1, self.pool)

        self.Sception1 = self.conv_block(
            num_T, num_S, (int(input_size[-2]), 1), 1, int(self.pool * 0.25))
        self.Sception2 = self.conv_block(
            num_T, num_S, (int(input_size[-2] * 0.5), 1),
            (int(input_size[-2] * 0.5), 1), int(self.pool * 0.25))

        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_s = nn.BatchNorm2d(num_S)

        size = self.get_size(input_size)
        self.fc = nn.Sequential(
            nn.Linear(size[1], hidden),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, x):
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)

        z = self.Sception1(out)
        out_ = z
        z = self.Sception2(out)
        out_ = torch.cat((out_, z), dim=2)
        out = self.BN_s(out_)

        out = out.view(out.size()[0], -1)
        out = self.fc(out)
        return out

    def get_size(self, input_size):
        # input_size: (1, n_channels, n_timepoints)
        data = torch.ones((1, 1, input_size[-2], int(input_size[-1])))
        y = self.Tception1(data)
        out = y
        y = self.Tception2(data)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(data)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)
        z = self.Sception1(out)
        out_final = z
        z = self.Sception2(out)
        out_final = torch.cat((out_final, z), dim=2)
        out = self.BN_s(out_final)
        out = out.view(out.size()[0], -1)
        return out.size()


# ==============================================================================
# Scikit-learn-style Wrapper
# ==============================================================================

class TSceptionClassifier(BaseClassifier):
    """
    TSception classifier for EEG-based emotion recognition.

    Designed for the DEAP dataset (32 channels, 128 Hz, valence/arousal
    binary classification). Can be adapted to other datasets by adjusting
    n_channels, n_timepoints, and n_classes.

    Architecture:
      - Multi-scale temporal convolution (three branches at 500ms, 250ms, 125ms
        windows) to capture dynamics at different time scales.
      - Asymmetric spatial convolution (full and half hemisphere) to model
        lateralization patterns in emotional EEG.
      - Fusion layer or flatten + MLP for classification.

    Parameters
    ----------
    n_channels : int
        Number of EEG channels. Default 32 (DEAP).
    n_timepoints : int
        Number of time samples per trial. For DEAP: 128 Hz * 63 s = 8064
        (official 60 s + 3 s baseline), or 128 Hz * 60 s = 7680 (clean).
    n_classes : int
        Number of output classes. For DEAP emotion dimensions: 2 (low vs high
        valence, or low vs high arousal).
    sampling_rate : int
        EEG sampling rate in Hz. Default 128 (DEAP).
    num_T : int
        Number of temporal filters per inception branch. Default 15.
    num_S : int
        Number of spatial filters. Default 15.
    hidden : int
        Size of the hidden FC layer. Default 32.
    dropout_rate : float
        Dropout probability applied before the final FC layer. Default 0.5.
    lr : float
        Learning rate for Adam optimizer. Default 1e-3.
    epochs : int
        Number of training epochs. Default 100.
    batch_size : int
        Training batch size. Default 64.
    device : str
        Device for training/inference ('cuda', 'cpu', or 'auto').
        Default 'auto' selects CUDA if available.
    variant : str
        Model variant: 'TSception' (default, with fusion layer) or
        'TSceptionIJCNN' (flatten variant, published at IJCNN 2020).
    """

    def __init__(self, n_channels: int = 32, n_timepoints: int = 8064,
                 n_classes: int = 2, sampling_rate: int = 128,
                 num_T: int = 15, num_S: int = 15, hidden: int = 32,
                 dropout_rate: float = 0.5, lr: float = 1e-3,
                 epochs: int = 100, batch_size: int = 64,
                 patience: int = 15, min_delta: float = 1e-4,
                 device: str = "auto", variant: str = "TSception"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.sampling_rate = sampling_rate
        self.num_T = num_T
        self.num_S = num_S
        self.hidden = hidden
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")
        self.variant = variant
        self._model = None

    def _build_model(self):
        """Instantiate the underlying TSception model."""
        input_size = (1, self.n_channels, self.n_timepoints)
        if self.variant == "TSceptionIJCNN":
            return _TSceptionIJCNN(
                num_classes=self.n_classes, input_size=input_size,
                sampling_rate=self.sampling_rate, num_T=self.num_T,
                num_S=self.num_S, hidden=self.hidden,
                dropout_rate=self.dropout_rate)
        else:
            return _TSception(
                num_classes=self.n_classes, input_size=input_size,
                sampling_rate=self.sampling_rate, num_T=self.num_T,
                num_S=self.num_S, hidden=self.hidden,
                dropout_rate=self.dropout_rate)

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            verbose: bool = False):
        """
        Train the TSception model.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_timepoints)
            EEG trials. Internally reshaped to (n_trials, 1, n_channels,
            n_timepoints) before feeding to the TSception model.
        y : np.ndarray, shape (n_trials,)
            Class labels (integer-encoded).
        X_val : np.ndarray, optional
            Validation data for monitoring.
        y_val : np.ndarray, optional
            Validation labels for monitoring.
        verbose : bool
            If True, print training progress every 20 epochs.
        """
        self._model = self._build_model().to(self.device)

        # Our data: (n_trials, n_channels, n_timepoints)
        # TSception expects: (B, 1, C, T) — add singleton channel dim
        X_t = torch.from_numpy(X).float().unsqueeze(1)
        y_t = torch.from_numpy(y).long()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size,
                            shuffle=True)

        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        best_score, stale_epochs, best_state = -np.inf, 0, None
        for epoch in range(self.epochs):
            self._model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                out = self._model(batch_X)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            val_str = ""
            if X_val is not None and y_val is not None:
                val_acc = float(np.mean(self.predict(X_val) == y_val))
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
                print(f"  Epoch {epoch + 1}/{self.epochs} | "
                      f"Loss: {epoch_loss / len(loader):.4f}{val_str}")

        if best_state is not None:
            self._model.load_state_dict(best_state)
            self.best_val_score_ = best_score

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class labels.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_timepoints)

        Returns
        -------
        np.ndarray, shape (n_trials,)
            Predicted class labels.
        """
        logits = self._predict_logits_batched(X)
        return logits.argmax(dim=1).numpy()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities (softmax).

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_timepoints)

        Returns
        -------
        np.ndarray, shape (n_trials, n_classes)
            Softmax class probabilities.
        """
        logits = self._predict_logits_batched(X)
        return torch.softmax(logits, dim=1).numpy()

    def _predict_logits_batched(self, X: np.ndarray) -> torch.Tensor:
        """Run inference in bounded mini-batches and return CPU logits."""
        if self._model is None:
            raise RuntimeError("TSceptionClassifier must be fitted before prediction")
        self._model.eval()
        logits = []
        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                batch = np.array(
                    X[start:start + self.batch_size], dtype=np.float32, copy=True,
                )
                tensor = torch.from_numpy(batch).unsqueeze(1).to(self.device)
                logits.append(self._model(tensor).cpu())
        if not logits:
            return torch.empty((0, self.n_classes), dtype=torch.float32)
        return torch.cat(logits, dim=0)


# ==============================================================================
# Smoke Test
# ==============================================================================

if __name__ == "__main__":
    print("=== TSceptionClassifier Smoke Test ===")

    # Simulate a small DEAP-like dataset
    n_trials = 16
    n_channels = 32
    n_timepoints = 128 * 5   # 5 seconds at 128 Hz
    n_classes = 2

    np.random.seed(42)
    torch.manual_seed(42)

    X = np.random.randn(n_trials, n_channels, n_timepoints).astype(np.float32)
    y = (np.random.rand(n_trials) > 0.5).astype(np.int64)

    print(f"  Data shape: {X.shape}, labels: {y.shape}")
    print(f"  Classes: {np.unique(y)}")

    for variant in ["TSception", "TSceptionIJCNN"]:
        print(f"\n  --- Testing variant: {variant} ---")
        clf = TSceptionClassifier(
            n_channels=n_channels, n_timepoints=n_timepoints,
            n_classes=n_classes, sampling_rate=128,
            num_T=15, num_S=15, hidden=32, dropout_rate=0.5,
            lr=1e-3, epochs=5, batch_size=8, device="cpu",
            variant=variant
        )
        clf.fit(X, y, verbose=True)

        preds = clf.predict(X)
        probs = clf.predict_proba(X)

        print(f"  Predictions:  {preds}")
        print(f"  Probabilities shape: {probs.shape}")
        print(f"  Accuracy (train): {np.mean(preds == y):.4f}")
        assert preds.shape == (n_trials,), "Bad predict shape"
        assert probs.shape == (n_trials, n_classes), "Bad predict_proba shape"
        assert np.allclose(probs.sum(axis=1), 1.0), "Probabilities don't sum to 1"

    print("\n  All smoke tests passed!")
