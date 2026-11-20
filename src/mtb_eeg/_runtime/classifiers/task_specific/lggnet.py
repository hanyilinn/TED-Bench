"""
LGGNet Classifier for EEG-based Emotion Recognition.

LGGNet (Local-Global-Graph Network) is a deep learning model that learns from
both local and global graph-structured representations of EEG. It groups
channels by brain region, applies temporal convolution (multi-scale Tception),
a local graph filter within each region, and a graph convolutional network
(GCN) across regions to capture inter-regional dynamics.

This file is self-contained — it includes the full LGGNet model, PowerLayer,
Aggregator, and GraphConvolution definitions (adapted from the official
implementation) plus a scikit-learn-style wrapper that follows the
BaseClassifier interface.

Reference:
    Y. Ding et al., "LGGNet: Learning from Local-Global-Graph Representations
    for Brain-Computer Interface," IEEE Transactions on Neural Networks and
    Learning Systems, 2022, doi: 10.1109/TNNLS.2022.3154391.

Target Dataset: DEAP
    - 32 EEG channels, 128 Hz sampling rate
    - Emotion dimensions: valence, arousal (binary classification per dimension)

IMPORTANT — Channel-to-Region Mapping (idx_graph):
    LGGNet requires knowledge of how EEG channels map to brain regions. The
    ``idx_graph`` parameter is a list where each entry is the number of channels
    in one brain region. For the DEAP 32-channel montage the default is:

        [3, 4, 3, 3, 3, 3, 4, 4, 3, 2]   (10 brain regions, 32 channels total)

    For any non-DEAP dataset you MUST supply the correct ``idx_graph`` for your
    montage. The sum of idx_graph must equal n_channels.

Usage:
    from classifiers.task_specific.lggnet import LGGNetClassifier

    # DEAP 32-channel (default idx_graph)
    clf = LGGNetClassifier(
        n_channels=32, n_timepoints=8064, n_classes=2,
        sampling_rate=128, num_T=64, out_graph=64,
        dropout_rate=0.5, pool=16, pool_step_rate=0.25,
        lr=1e-3, epochs=100, batch_size=64, device='cuda'
    )

    # Custom montage: you MUST specify idx_graph
    clf = LGGNetClassifier(
        n_channels=62, n_timepoints=1280, n_classes=2,
        idx_graph=[...],  # channel counts per region for your montage
        ...
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
from torch.utils.data import DataLoader, TensorDataset

from classifiers.models import BaseClassifier, class_weight_tensor


# ==============================================================================
# Helper Classes (self-contained copies from the official LGGNet repository)
# ==============================================================================

class _GraphConvolution(Module):
    """
    Simple GCN layer.
    Adapted from: https://github.com/tkipf/pygcn
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        torch.nn.init.xavier_uniform_(self.weight, gain=1.414)
        if bias:
            self.bias = Parameter(
                torch.zeros((1, 1, out_features), dtype=torch.float32))
        else:
            self.register_parameter('bias', None)

    def reset_parameters(self):
        import math
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        output = torch.matmul(x, self.weight) - self.bias
        output = F.relu(torch.matmul(adj, output))
        return output


class _PowerLayer(nn.Module):
    """
    Calculates the log-transformed power of the data.
    Applies average pooling then log(x^2).
    """

    def __init__(self, dim, length, step):
        super().__init__()
        self.dim = dim
        self.pooling = nn.AvgPool2d(kernel_size=(1, length), stride=(1, step))

    def forward(self, x):
        return torch.log(self.pooling(x.pow(2)))


class _Aggregator:
    """
    Aggregates channel-wise features within each brain region via mean pooling.
    """

    def __init__(self, idx_area):
        # idx_area: list of channel counts per brain region
        self.chan_in_area = idx_area
        self.idx = self._get_idx(idx_area)
        self.area = len(idx_area)

    def forward(self, x):
        # x: (batch, n_channels, n_features)
        data = []
        for i, area in enumerate(range(self.area)):
            if i < self.area - 1:
                data.append(self._aggr_fun(
                    x[:, self.idx[i]:self.idx[i + 1], :], dim=1))
            else:
                data.append(self._aggr_fun(
                    x[:, self.idx[i]:, :], dim=1))
        return torch.stack(data, dim=1)

    @staticmethod
    def _get_idx(chan_in_area):
        idx = [0] + chan_in_area
        idx_ = [0]
        for i in idx:
            idx_.append(idx_[-1] + i)
        return idx_[1:]

    @staticmethod
    def _aggr_fun(x, dim):
        return torch.mean(x, dim=dim)


# ==============================================================================
# LGGNet Model Definition
# ==============================================================================

class _LGGNet(nn.Module):
    """
    Local-Global-Graph Network for EEG decoding.

    Input shape: (B, F, C, T) where
        F = frequency bands (set to 1 for raw EEG),
        C = EEG channels,
        T = timepoints.
    """

    def temporal_learner(self, in_chan, out_chan, kernel, pool,
                         pool_step_rate):
        return nn.Sequential(
            nn.Conv2d(in_chan, out_chan, kernel_size=kernel, stride=(1, 1)),
            _PowerLayer(dim=-1, length=pool,
                        step=int(pool_step_rate * pool))
        )

    def __init__(self, num_classes, input_size, sampling_rate, num_T,
                 out_graph, dropout_rate, pool, pool_step_rate, idx_graph,
                 device="cuda"):
        # input_size: (F, C, T) — frequency bands x channels x datapoints
        super().__init__()
        self.device = device
        self.idx = idx_graph
        self.window = [0.5, 0.25, 0.125]
        self.pool = pool
        self.channel = input_size[1]
        self.brain_area = len(self.idx)
        self.F_in = input_size[0]

        # Multi-scale temporal convolution (Tception)
        self.Tception1 = self.temporal_learner(
            input_size[0], num_T,
            (1, int(self.window[0] * sampling_rate)), self.pool, pool_step_rate)
        self.Tception2 = self.temporal_learner(
            input_size[0], num_T,
            (1, int(self.window[1] * sampling_rate)), self.pool, pool_step_rate)
        self.Tception3 = self.temporal_learner(
            input_size[0], num_T,
            (1, int(self.window[2] * sampling_rate)), self.pool, pool_step_rate)

        self.BN_t = nn.BatchNorm2d(num_T)
        self.BN_t_ = nn.BatchNorm2d(num_T)
        self.OneXOneConv = nn.Sequential(
            nn.Conv2d(num_T, num_T, kernel_size=(1, 1), stride=(1, 1)),
            nn.LeakyReLU(),
            nn.AvgPool2d((1, 2)))

        # Local filter: per-channel learned weight
        size = self._get_size_temporal(input_size)
        self.local_filter_weight = nn.Parameter(
            torch.FloatTensor(self.channel, size[-1]), requires_grad=True)
        nn.init.xavier_uniform_(self.local_filter_weight)
        self.local_filter_bias = nn.Parameter(
            torch.zeros((1, self.channel, 1), dtype=torch.float32),
            requires_grad=True)

        # Aggregator: pools channels within each brain region
        self.aggregate = _Aggregator(self.idx)

        # Trainable adjacency weight for the global graph
        self.global_adj = nn.Parameter(
            torch.FloatTensor(self.brain_area, self.brain_area),
            requires_grad=True)
        nn.init.xavier_uniform_(self.global_adj)

        self.bn = nn.BatchNorm1d(self.brain_area)
        self.bn_ = nn.BatchNorm1d(self.brain_area)

        # Global GCN
        self.GCN = _GraphConvolution(size[-1], out_graph)

        self.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(int(self.brain_area * out_graph), num_classes))

    def forward(self, x):
        # x: (B, F, C, T)
        y = self.Tception1(x)
        out = y
        y = self.Tception2(x)
        out = torch.cat((out, y), dim=-1)
        y = self.Tception3(x)
        out = torch.cat((out, y), dim=-1)
        out = self.BN_t(out)
        out = self.OneXOneConv(out)
        out = self.BN_t_(out)
        out = out.permute(0, 2, 1, 3)               # (B, C, num_T, T')
        out = torch.reshape(out, (out.size(0), out.size(1), -1))  # (B, C, F')
        out = self._local_filter_fun(out, self.local_filter_weight)
        out = self.aggregate.forward(out)            # (B, n_regions, F')
        adj = self._get_adj(out)
        out = self.bn(out)
        out = self.GCN(out, adj)
        out = self.bn_(out)
        out = out.view(out.size()[0], -1)
        out = self.fc(out)
        return out

    def _get_size_temporal(self, input_size):
        # Dummy forward pass to compute the feature dimension
        data = torch.ones(
            (1, input_size[0], input_size[1], int(input_size[2])))
        z = self.Tception1(data)
        out = z
        z = self.Tception2(data)
        out = torch.cat((out, z), dim=-1)
        z = self.Tception3(data)
        out = torch.cat((out, z), dim=-1)
        out = self.BN_t(out)
        out = self.OneXOneConv(out)
        out = self.BN_t_(out)
        out = out.permute(0, 2, 1, 3)
        out = torch.reshape(out, (out.size(0), out.size(1), -1))
        return out.size()

    def _local_filter_fun(self, x, w):
        w = w.unsqueeze(0).repeat(x.size()[0], 1, 1)
        x = F.relu(torch.mul(x, w) - self.local_filter_bias)
        return x

    def _get_adj(self, x, self_loop=True):
        # x: (B, n_nodes, n_features)
        adj = self._self_similarity(x)  # (B, n, n)
        num_nodes = adj.shape[-1]
        adj = F.relu(adj * (self.global_adj + self.global_adj.transpose(1, 0)))
        if self_loop:
            adj = adj + torch.eye(num_nodes, device=self.device)
        rowsum = torch.sum(adj, dim=-1)
        mask = torch.zeros_like(rowsum)
        mask[rowsum == 0] = 1
        rowsum += mask
        d_inv_sqrt = torch.pow(rowsum, -0.5)
        d_mat_inv_sqrt = torch.diag_embed(d_inv_sqrt)
        adj = torch.bmm(torch.bmm(d_mat_inv_sqrt, adj), d_mat_inv_sqrt)
        return adj

    @staticmethod
    def _self_similarity(x):
        x_ = x.permute(0, 2, 1)
        s = torch.bmm(x, x_)
        return s


# ==============================================================================
# Scikit-learn-style Wrapper
# ==============================================================================

class LGGNetClassifier(BaseClassifier):
    """
    LGGNet classifier for EEG-based emotion recognition.

    Designed for the DEAP dataset (32 channels, 128 Hz, valence/arousal
    binary classification). Can be adapted to other datasets by adjusting
    n_channels, n_timepoints, n_classes, and — critically — idx_graph.

    Architecture:
      - Multi-scale temporal convolution (Tception) to capture dynamics at
        different time scales (500ms, 250ms, 125ms).
      - Local graph filter: learns a per-channel weight to emphasize
        informative channels within each brain region.
      - Aggregation: pools channel features within each predefined brain region.
      - Global GCN: models inter-region interactions via a graph convolutional
        network with a trainable adjacency matrix.

    .. warning::

        LGGNet requires a channel-to-brain-region mapping (``idx_graph``).
        For DEAP's 32-channel montage, the default is provided. **For any
        other dataset, you MUST supply the correct ``idx_graph`` for your
        montage** — otherwise the model architecture will be mismatched.

    Parameters
    ----------
    n_channels : int
        Number of EEG channels. Default 32 (DEAP).
    n_timepoints : int
        Number of time samples per trial. For DEAP: 128 Hz * 60 s = 7680
        (or 8064 with 3 s baseline).
    n_classes : int
        Number of output classes. For DEAP emotion dimensions: 2 (low vs high
        valence, or low vs high arousal).
    sampling_rate : int
        EEG sampling rate in Hz. Default 128 (DEAP).
    num_T : int
        Number of temporal filters per inception branch. Default 64.
    out_graph : int
        Output feature dimension of the GCN layer. Default 64.
    dropout_rate : float
        Dropout probability before the final FC layer. Default 0.5.
    pool : int
        Pooling size for the PowerLayer (in samples). Default 16.
    pool_step_rate : float
        Step rate for the PowerLayer pooling, as a fraction of pool size.
        Default 0.25.
    lr : float
        Learning rate for Adam optimizer. Default 1e-3.
    epochs : int
        Number of training epochs. Default 100.
    batch_size : int
        Training batch size. Default 64.
    device : str
        Device for training/inference ('cuda', 'cpu', or 'auto').
        Default 'auto' selects CUDA if available.
    idx_graph : list of int, optional
        Number of EEG channels per brain region. Must sum to n_channels.
        Default is the DEAP 32-channel mapping:
        [3, 4, 3, 3, 3, 3, 4, 4, 3, 2] (10 regions, 32 channels).
        **For non-DEAP datasets, this parameter is required.**
    """

    # DEAP 32-channel montage: channel counts per brain region
    DEAP_IDX_GRAPH = [3, 4, 3, 3, 3, 3, 4, 4, 3, 2]

    def __init__(self, n_channels: int = 32, n_timepoints: int = 8064,
                 n_classes: int = 2, sampling_rate: int = 128,
                 num_T: int = 64, out_graph: int = 64,
                 dropout_rate: float = 0.5, pool: int = 16,
                 pool_step_rate: float = 0.25, lr: float = 1e-3,
                 epochs: int = 100, batch_size: int = 64,
                 device: str = "auto", idx_graph: list = None):
        self.n_channels = n_channels
        self.n_timepoints = n_timepoints
        self.n_classes = n_classes
        self.sampling_rate = sampling_rate
        self.num_T = num_T
        self.out_graph = out_graph
        self.dropout_rate = dropout_rate
        self.pool = pool
        self.pool_step_rate = pool_step_rate
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu")

        # Channel-to-region mapping
        if idx_graph is None:
            if n_channels == 32:
                self.idx_graph = list(self.DEAP_IDX_GRAPH)
            else:
                raise ValueError(
                    f"idx_graph is required for n_channels={n_channels}. "
                    f"The DEAP default (sum={sum(self.DEAP_IDX_GRAPH)}) only "
                    f"works for n_channels=32. Provide idx_graph as a list of "
                    f"channel counts per brain region.")
        else:
            self.idx_graph = list(idx_graph)

        # Validate idx_graph
        if sum(self.idx_graph) != n_channels:
            raise ValueError(
                f"Sum of idx_graph ({sum(self.idx_graph)}) must equal "
                f"n_channels ({n_channels}).")

        self._model = None

    def _build_model(self):
        """Instantiate the underlying LGGNet model."""
        # LGGNet expects input_size = (F, C, T) where F is frequency bands.
        # We set F=1 for raw EEG.
        input_size = (1, self.n_channels, self.n_timepoints)
        return _LGGNet(
            num_classes=self.n_classes, input_size=input_size,
            sampling_rate=self.sampling_rate, num_T=self.num_T,
            out_graph=self.out_graph, dropout_rate=self.dropout_rate,
            pool=self.pool, pool_step_rate=self.pool_step_rate,
            idx_graph=self.idx_graph, device=self.device)

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray = None, y_val: np.ndarray = None,
            verbose: bool = False):
        """
        Train the LGGNet model.

        Parameters
        ----------
        X : np.ndarray, shape (n_trials, n_channels, n_timepoints)
            EEG trials. Internally reshaped to (n_trials, 1, n_channels,
            n_timepoints) where the second dimension (F=1) represents a single
            frequency band (raw EEG). For multi-band inputs, reshape your data
            to (n_trials, n_channels, n_timepoints) and LGGNet treats it as
            a single band.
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
        # LGGNet expects: (B, F, C, T) — add F=1 dimension for raw EEG
        X_t = torch.from_numpy(X).float().unsqueeze(1)
        y_t = torch.from_numpy(y).long()

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size,
                            shuffle=True)

        criterion = nn.CrossEntropyLoss(
            weight=class_weight_tensor(y, self.n_classes, self.device)
        )
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)

        self._model.train()
        for epoch in range(self.epochs):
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

            if verbose and (epoch + 1) % 20 == 0:
                val_str = ""
                if X_val is not None and y_val is not None:
                    val_acc = np.mean(self.predict(X_val) == y_val)
                    val_str = f" | Val Acc: {val_acc:.4f}"
                print(f"  Epoch {epoch + 1}/{self.epochs} | "
                      f"Loss: {epoch_loss / len(loader):.4f}{val_str}")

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
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return logits.argmax(dim=1).cpu().numpy()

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
        self._model.eval()
        X_t = torch.from_numpy(X).float().unsqueeze(1).to(self.device)
        with torch.no_grad():
            logits = self._model(X_t)
        return torch.softmax(logits, dim=1).cpu().numpy()


# ==============================================================================
# Smoke Test
# ==============================================================================

if __name__ == "__main__":
    print("=== LGGNetClassifier Smoke Test ===")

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

    # Test 1: Default DEAP idx_graph
    print("\n  --- Test 1: Default DEAP idx_graph ---")
    clf = LGGNetClassifier(
        n_channels=n_channels, n_timepoints=n_timepoints,
        n_classes=n_classes, sampling_rate=128,
        num_T=64, out_graph=64, dropout_rate=0.5,
        pool=16, pool_step_rate=0.25,
        lr=1e-3, epochs=5, batch_size=8, device="cpu"
    )
    print(f"  idx_graph: {clf.idx_graph} (sum={sum(clf.idx_graph)})")
    clf.fit(X, y, verbose=True)

    preds = clf.predict(X)
    probs = clf.predict_proba(X)

    print(f"  Predictions:  {preds}")
    print(f"  Probabilities shape: {probs.shape}")
    print(f"  Accuracy (train): {np.mean(preds == y):.4f}")
    assert preds.shape == (n_trials,), "Bad predict shape"
    assert probs.shape == (n_trials, n_classes), "Bad predict_proba shape"
    assert np.allclose(probs.sum(axis=1), 1.0), "Probabilities don't sum to 1"

    # Test 2: Custom idx_graph (different split, same sum)
    print("\n  --- Test 2: Custom idx_graph ---")
    custom_idx = [4, 4, 4, 4, 4, 4, 4, 4]  # 8 regions, 32 channels
    clf2 = LGGNetClassifier(
        n_channels=n_channels, n_timepoints=n_timepoints,
        n_classes=n_classes, sampling_rate=128,
        num_T=64, out_graph=64, dropout_rate=0.5,
        pool=16, pool_step_rate=0.25,
        lr=1e-3, epochs=5, batch_size=8, device="cpu",
        idx_graph=custom_idx
    )
    print(f"  idx_graph: {clf2.idx_graph} (sum={sum(clf2.idx_graph)})")
    clf2.fit(X, y)

    preds2 = clf2.predict(X)
    probs2 = clf2.predict_proba(X)
    assert preds2.shape == (n_trials,), "Bad predict shape (custom idx)"
    assert probs2.shape == (n_trials, n_classes), "Bad predict_proba shape (custom idx)"

    # Test 3: Error on missing idx_graph for non-DEAP channels
    print("\n  --- Test 3: Error for missing idx_graph with non-DEAP channels ---")
    try:
        LGGNetClassifier(n_channels=64, n_timepoints=1280, n_classes=2,
                         device="cpu")
        print("  ERROR: Should have raised ValueError!")
    except ValueError as e:
        print(f"  Correctly raised ValueError: {e}")

    # Test 4: Error on mismatched idx_graph sum
    print("\n  --- Test 4: Error for mismatched idx_graph sum ---")
    try:
        LGGNetClassifier(n_channels=32, n_timepoints=1280, n_classes=2,
                         idx_graph=[3, 4, 3], device="cpu")
        print("  ERROR: Should have raised ValueError!")
    except ValueError as e:
        print(f"  Correctly raised ValueError: {e}")

    print("\n  All smoke tests passed!")
