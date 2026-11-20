"""
EEG Conformer: Convolutional Transformer for EEG Decoding.

Reference: DBConformer-main/models/Conformer.py (cleaner API version)
Paper: Song et al., 2022

Architecture: Shallow CNN (spatial+temporal Conv2d) → PatchEmbedding →
              TransformerEncoder → ClassificationHead.

Input:  (B, C, T) — our benchmark standard
Output: (B, n_classes) — logits
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

_CONF_DIR = Path(__file__).resolve().parents[2] / "github_reference" / \
            "DBConformer-main" / "DBConformer-main" / "models"
sys.path.insert(0, str(_CONF_DIR))

from classifiers.models import BaseClassifier, class_weight_tensor


class ConformerClassifier(BaseClassifier):
    """
    EEG Conformer wrapped in BaseClassifier interface.

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of output classes
        emb_size: embedding dimension (default 40)
        depth: transformer layers (default 6)
    """

    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 emb_size=40, depth=6, lr=1e-3, epochs=100, batch_size=64,
                 device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.emb_size = emb_size
        self.depth = depth
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _build_model(self):
        import argparse
        from Conformer import Conformer

        # Compute feature_deep_dim from input shape.
        # PatchEmbedding pipeline: Conv2d(1,40,25,s1) → T-24, Conv2d(ch) → T-24,
        #   AvgPool2d((1,75),(1,15)) → floor((T-24-75)/15 + 1)
        # For 22ch × 1000tp → 61 patches → 40*61 = 2440
        # For 22ch × 500tp  → 28 patches → 40*28 = 1120
        t_after_conv = self.n_timepoints - 24  # kernel(25) - 1
        n_patches = max((t_after_conv - 75) // 15 + 1, 1)
        feature_dim = self.emb_size * n_patches

        args = argparse.Namespace(feature_deep_dim=feature_dim)
        model = Conformer(args, emb_size=self.emb_size, depth=self.depth,
                          chn=self.n_channels, n_classes=self.n_classes)
        return model

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        # Conformer expects (B, 1, C, T)
        X_t = torch.from_numpy(X).float().unsqueeze(1)
        y_t = torch.from_numpy(y).long()

        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                _, out = self._model(batch_X)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if verbose and (epoch + 1) % 20 == 0:
                val_str = ""
                if X_val is not None:
                    val_acc = np.mean(self.predict(X_val) == y_val)
                    val_str = f" | Val Acc: {val_acc:.4f}"
                print(f"  Conformer Epoch {epoch+1}/{self.epochs} | Loss: {epoch_loss/len(loader):.4f}{val_str}")
        return self

    def predict(self, X):
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            _, logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            _, logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()
