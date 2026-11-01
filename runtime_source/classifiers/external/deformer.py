"""
EEG-Deformer: Deformer Classifier for EEG Decoding.

Reference: EEG-Deformer-main/models/EEGDeformer.py
Paper: "EEG-Deformer: A Dense-Fine-Grained Convolutional Transformer for EEG Decoding"

Architecture: Conv2dWithConstraint CNN encoder -> Patch Embedding -> Positional
              Embedding -> Dense-Fine-Grained Transformer -> MLP Head.

Input:  (B, C, T) — our benchmark standard (no singleton dim; model handles it)
Output: (B, n_classes) — logits

All model code is self-contained (inlined from the reference repo). No imports
from the reference repo are needed.
"""
import sys
from pathlib import Path

# Ensure the classifiers package root is importable (needed when run as a script)
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch
import torch.nn as nn

from einops import rearrange
from einops.layers.torch import Rearrange

from classifiers.models import BaseClassifier


# ==============================================================================
# Inlined from EEG-Deformer-main/models/EEGDeformer.py
# ==============================================================================

def pair(t):
    return t if isinstance(t, tuple) else (t, t)


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)

        self.heads = heads
        self.scale = dim_head ** -0.5

        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout)
        ) if project_out else nn.Identity()

    def forward(self, x):
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)

        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale

        attn = self.attend(dots)

        out = torch.matmul(attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def cnn_block(self, in_chan, kernel_size, dp):
        return nn.Sequential(
            nn.Dropout(p=dp),
            nn.Conv1d(in_channels=in_chan, out_channels=in_chan,
                      kernel_size=kernel_size, padding=self.get_padding_1D(kernel=kernel_size)),
            nn.BatchNorm1d(in_chan),
            nn.ELU(),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )

    def __init__(self, dim, depth, heads, dim_head, mlp_dim, in_chan, fine_grained_kernel=11, dropout=0.):
        super().__init__()
        self.layers = nn.ModuleList([])
        for i in range(depth):
            dim = int(dim * 0.5)
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dim_head=dim_head, dropout=dropout),
                FeedForward(dim, mlp_dim, dropout=dropout),
                self.cnn_block(in_chan=in_chan, kernel_size=fine_grained_kernel, dp=dropout)
            ]))
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x):
        dense_feature = []
        for attn, ff, cnn in self.layers:
            x_cg = self.pool(x)
            x_cg = attn(x_cg) + x_cg
            x_fg = cnn(x)
            x_info = self.get_info(x_fg)  # (b, in_chan)
            dense_feature.append(x_info)
            x = ff(x_cg) + x_fg
        x_dense = torch.cat(dense_feature, dim=-1)  # b, in_chan*depth
        x = x.view(x.size(0), -1)   # b, in_chan*d_hidden_last_layer
        emd = torch.cat((x, x_dense), dim=-1)  # b, in_chan*(depth + d_hidden_last_layer)
        return emd

    def get_info(self, x):
        # x: b, k, l
        x = torch.log(torch.mean(x.pow(2), dim=-1))
        return x

    def get_padding_1D(self, kernel):
        return int(0.5 * (kernel - 1))


class Conv2dWithConstraint(nn.Conv2d):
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


class Deformer(nn.Module):
    def cnn_block(self, out_chan, kernel_size, num_chan):
        return nn.Sequential(
            Conv2dWithConstraint(1, out_chan, kernel_size, padding=self.get_padding(kernel_size[-1]), max_norm=2),
            Conv2dWithConstraint(out_chan, out_chan, (num_chan, 1), padding=0, max_norm=2),
            nn.BatchNorm2d(out_chan),
            nn.ELU(),
            nn.MaxPool2d((1, 2), stride=(1, 2))
        )

    def __init__(self, *, num_chan, num_time, temporal_kernel, num_kernel=64,
                 num_classes, depth=4, heads=16,
                 mlp_dim=16, dim_head=16, dropout=0.):
        super().__init__()

        self.cnn_encoder = self.cnn_block(out_chan=num_kernel, kernel_size=(1, temporal_kernel), num_chan=num_chan)

        dim = int(0.5 * num_time)  # embedding size after the first cnn encoder

        self.to_patch_embedding = Rearrange('b k c f -> b k (c f)')

        self.pos_embedding = nn.Parameter(torch.randn(1, num_kernel, dim))

        self.transformer = Transformer(
            dim=dim, depth=depth, heads=heads, dim_head=dim_head,
            mlp_dim=mlp_dim, dropout=dropout,
            in_chan=num_kernel, fine_grained_kernel=temporal_kernel,
        )

        L = self.get_hidden_size(input_size=dim, num_layer=depth)

        out_size = int(num_kernel * L[-1]) + int(num_kernel * depth)

        self.mlp_head = nn.Sequential(
            nn.Linear(out_size, num_classes)
        )

    def forward(self, eeg):
        # eeg: (b, chan, time)
        eeg = torch.unsqueeze(eeg, dim=1)  # (b, 1, chan, time)
        x = self.cnn_encoder(eeg)  # (b, num_kernel, 1, 0.5*num_time)

        x = self.to_patch_embedding(x)

        b, n, _ = x.shape
        x += self.pos_embedding
        x = self.transformer(x)
        return self.mlp_head(x)

    def get_padding(self, kernel):
        return (0, int(0.5 * (kernel - 1)))

    def get_hidden_size(self, input_size, num_layer):
        return [int(input_size * (0.5 ** i)) for i in range(num_layer + 1)]


# ==============================================================================
# DeformerClassifier — BaseClassifier wrapper
# ==============================================================================

class DeformerClassifier(BaseClassifier):
    """
    EEG-Deformer wrapped in the BaseClassifier interface.

    Architecture: Conv2dWithConstraint CNN encoder -> Patch Embedding ->
                  Positional Embedding -> Dense-Fine-Grained Transformer ->
                  MLP Head.

    Args:
        n_channels: number of EEG channels
        n_timepoints: number of time samples per trial
        n_classes: number of output classes
        temporal_kernel: kernel size for temporal convolution (default 11)
        num_kernel: number of convolutional kernels (default 64)
        depth: number of transformer layers (default 4)
        heads: number of attention heads (default 16)
        dim_head: dimension per attention head (default 16)
        mlp_dim: hidden dimension in feedforward (default 16)
        dropout: dropout rate (default 0.0)
        lr: learning rate
        epochs: number of training epochs
        batch_size: batch size for DataLoader
        device: "cpu", "cuda", or "auto"
    """

    def __init__(self, n_channels=22, n_timepoints=1000, n_classes=4,
                 temporal_kernel=11, num_kernel=64, depth=4, heads=16,
                 dim_head=16, mlp_dim=16, dropout=0.0,
                 lr=1e-3, epochs=100, batch_size=64, device="auto"):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.temporal_kernel = temporal_kernel
        self.num_kernel = num_kernel
        self.depth = depth
        self.heads = heads
        self.dim_head = dim_head
        self.mlp_dim = mlp_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None

    def _build_model(self):
        model = Deformer(
            num_chan=self.n_channels,
            num_time=self.n_timepoints,
            temporal_kernel=self.temporal_kernel,
            num_kernel=self.num_kernel,
            num_classes=self.n_classes,
            depth=self.depth,
            heads=self.heads,
            mlp_dim=self.mlp_dim,
            dim_head=self.dim_head,
            dropout=self.dropout,
        )
        return model

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        """Train Deformer on EEG trials.

        Args:
            X: ndarray of shape (n_trials, n_channels, n_timepoints)
            y: ndarray of shape (n_trials,) — integer class labels
            X_val, y_val: optional validation set
            verbose: print progress every 20 epochs
        """
        from torch.utils.data import DataLoader, TensorDataset

        self._model = self._build_model().to(self.device)

        # Deformer expects (B, C, T) — no singleton dim needed; model adds it.
        X_t = torch.from_numpy(X).float()
        y_t = torch.from_numpy(y).long()

        loader = DataLoader(TensorDataset(X_t, y_t),
                            batch_size=self.batch_size, shuffle=True)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        self._model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                batch_X, batch_y = batch_X.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                out = self._model(batch_X)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if verbose and (epoch + 1) % 20 == 0:
                val_str = ""
                if X_val is not None and y_val is not None:
                    val_acc = np.mean(self.predict(X_val) == y_val)
                    val_str = f" | Val Acc: {val_acc:.4f}"
                print(f"  Deformer Epoch {epoch + 1}/{self.epochs} | Loss: {epoch_loss / len(loader):.4f}{val_str}")
        return self

    def predict(self, X):
        """Predict class labels.

        Args:
            X: ndarray of shape (n_trials, n_channels, n_timepoints)

        Returns:
            ndarray of shape (n_trials,) — predicted class indices
        """
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

    def predict_proba(self, X):
        """Predict class probabilities.

        Args:
            X: ndarray of shape (n_trials, n_channels, n_timepoints)

        Returns:
            ndarray of shape (n_trials, n_classes) — softmax probabilities
        """
        self._model.eval()
        X_t = torch.from_numpy(X).float().to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ==============================================================================
# Smoke test
# ==============================================================================

if __name__ == "__main__":
    print("=== EEG-Deformer Smoke Test ===")

    # --- Test 1: Raw Deformer forward pass (sanity check) ---
    print("\n[1] Raw Deformer forward pass...")
    n_ch, n_t, n_cls = 8, 256, 3
    batch = 4

    raw_model = Deformer(
        num_chan=n_ch, num_time=n_t, temporal_kernel=11, num_kernel=64,
        num_classes=n_cls, depth=4, heads=16, mlp_dim=16, dim_head=16, dropout=0.1,
    )
    dummy = torch.randn(batch, n_ch, n_t)
    with torch.no_grad():
        out = raw_model(dummy)
    assert out.shape == (batch, n_cls), f"Expected ({batch}, {n_cls}), got {out.shape}"
    n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    print(f"  OK — input: {dummy.shape} -> output: {out.shape}, params: {n_params:,}")

    # --- Test 2: DeformerClassifier fit / predict / predict_proba ---
    print("\n[2] DeformerClassifier fit/predict...")
    n_trials = 32
    X = np.random.randn(n_trials, n_ch, n_t).astype(np.float32)
    y = np.random.randint(0, n_cls, size=n_trials)

    clf = DeformerClassifier(
        n_channels=n_ch, n_timepoints=n_t, n_classes=n_cls,
        temporal_kernel=11, num_kernel=16, depth=2, heads=4,
        dim_head=8, mlp_dim=8, dropout=0.0,
        lr=1e-3, epochs=3, batch_size=8, device="cpu",
    )
    clf.fit(X, y)

    preds = clf.predict(X)
    assert preds.shape == (n_trials,), f"Expected ({n_trials},), got {preds.shape}"
    assert preds.dtype in (np.int64, np.int32), f"Expected int, got {preds.dtype}"
    print(f"  predict OK — shape: {preds.shape}, labels: {preds[:8]}")

    proba = clf.predict_proba(X)
    assert proba.shape == (n_trials, n_cls), f"Expected ({n_trials}, {n_cls}), got {proba.shape}"
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5), "Probabilities don't sum to 1"
    print(f"  predict_proba OK — shape: {proba.shape}, row sums: {proba.sum(axis=1)[:4]}")

    # --- Test 3: Single-trial inference ---
    print("\n[3] Single-trial inference...")
    single = X[:1]
    pred_single = clf.predict(single)
    proba_single = clf.predict_proba(single)
    assert pred_single.shape == (1,)
    assert proba_single.shape == (1, n_cls)
    print(f"  OK — prediction: {pred_single[0]}, probs: {proba_single[0]}")

    print("\n=== All smoke tests passed ===")
