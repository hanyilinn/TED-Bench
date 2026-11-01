"""
DBConformer: Dual-Branch Convolutional Transformer for EEG Decoding.

Reference: DBConformer-main/models/DBConformer.py
Paper: Wang et al., 2025

Architecture: Two parallel branches —
  - Temporal Transformer: patches time dimension, applies self-attention
  - Spatial Transformer: transposes to treat channels as sequence, applies self-attention
  The two branches are fused before the final classifier.

Input:  (B, C, T) — our benchmark standard
Output: (B, n_classes) — logits
"""
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
import sys

# Add the DBConformer models directory to path for imports
_DBCONF_DIR = Path(__file__).resolve().parents[2] / "github_reference" / \
              "DBConformer-main" / "DBConformer-main" / "models"
sys.path.insert(0, str(_DBCONF_DIR))

from classifiers.models import BaseClassifier


class DBConformerClassifier(BaseClassifier):
    """
    DBConformer wrapped in the benchmark BaseClassifier interface.

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of output classes
        emb_size: transformer embedding dimension (default 40)
        tem_depth: temporal branch depth (default 5)
        chn_depth: spatial/channel branch depth (default 5)
        lr, epochs, batch_size: training hyperparameters
    """

    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 emb_size=40, tem_depth=5, chn_depth=5,
                 lr=1e-3, epochs=100, batch_size=64,
                 device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.emb_size = emb_size
        self.tem_depth = tem_depth
        self.chn_depth = chn_depth
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _build_model(self):
        from DBConformer import DBConformer
        import argparse
        # DBConformer requires an args namespace
        args = argparse.Namespace(
            data_name='MI1-7',     # 'MI1-7' skips the "remove last timepoint" hack
            chn=self.n_channels,
            time_sample_num=self.n_timepoints,
            class_num=self.n_classes,
            patch_size=125,   # 1000/125 = 8 patches (matching paper default)
            spa_dim=16,
            gate_flag=False,
            posemb_flag=True,
            branch='all',       # 'all' = both temporal + spatial branches fused
            chn_atten_flag=True,
        )
        model = DBConformer(
            args, emb_size=self.emb_size, tem_depth=self.tem_depth,
            chn_depth=self.chn_depth, chn=self.n_channels,
            n_classes=self.n_classes
        )
        return model

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        """Train DBConformer."""
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        # X: [n_trials, n_channels, n_timepoints] → model expects [B, 1, C, T]
        X_t = torch.from_numpy(X).float().unsqueeze(1)  # add singleton dim
        y_t = torch.from_numpy(y).long()

        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=0.01)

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
                print(f"  DBConformer Epoch {epoch+1}/{self.epochs} | Loss: {epoch_loss/len(loader):.4f}{val_str}")
        return self

    def predict(self, X):
        """Predict class labels."""
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            _, logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        """Predict class probabilities."""
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            _, logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()
