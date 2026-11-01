"""DeepSleepNet model definitions (torch), single-epoch window vocabulary.

Faithful port of the PyTorch DeepSleepNet reference provided by the project owner
(CNN feature net ``DeepFeatureNet`` + residual two-layer BiLSTM ``DeepSleepNet``),
itself a torch rendering of Supratak et al.'s original DeepSleepNet (2017).  The
reference code is SHHS-oriented (``sampling_rate=125``, hard-coded 3584-d features);
here the CNN geometry is scaled by ``sampling_rate`` exactly as in the reference
(``kernel_size = sampling_rate // 2`` / ``sampling_rate * 4``, ``stride = sr // 16`` /
``sr // 2``, ``padding = sr // 4`` / ``sr * 2``) and the linear input dimension is
*probed* at construction instead of hard-coded, so the same module runs at our
100 Hz / 3000-point protocol (feature dim 3456).

Component semantics (unchanged from reference):
  * ``DeepFeatureNet``: the two-branch CNN.  ``forward`` returns
    ``(logits, features)`` where ``features`` is the flatten-concatenated 128-d
    branch outputs run through the reference's post-head dropout.  The ``logits``
    head is used only by the per-epoch CNN pre-training stage.
  * ``DeepSleepNetSeq``: residual + 2-layer bidirectional LSTM (+ a second stacked
    BiLSTM) sequence model.  ``forward(input(b,s,l), hidden, cell) -> (b,s,C)``
    adds the per-position MLP residual (``res``) to the recurrent output before
    the final linear head, so a prediction at position ``t`` is a direct function
    of that epoch's CNN features plus the ``s``-long sequence context.

The two-stage training (per-epoch CNN pre-train, then joint sequence fine-tune) is
implemented by the BaseClassifier adapter ``deepsleepnet_torch.py``.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class DeepFeatureNet(nn.Module):
    """Two-branch CNN encoder producing per-epoch logits + flattened features.

    Reference geometry (100 Hz / 3000 points):
      branch small : conv k=50 s=6 p=25, pool 8/8/p4, conv 8/p4 x3, pool 4/4/p2
      branch large : conv k=400 s=50 p=200, pool 4/4/p2, conv 6/p3 x3, pool 2/2/p1
    """

    def __init__(self, sampling_rate: int = 100, n_classes: int = 5,
                 feature_dim: int | None = None):
        super().__init__()
        sr = sampling_rate
        self.sampling_rate = sr
        # -- small-time-scale branch (50-ms-level features) --
        self.conv1d_s = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=sr // 2, stride=sr // 16,
                      padding=sr // 4, bias=False),
            nn.BatchNorm1d(64, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=4),
            nn.Dropout(),
            nn.Conv1d(64, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=8, stride=1, padding=4, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
        )
        # -- large-time-scale branch (sleep-graphology 4-s features) --
        self.conv1d_l = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=sr * 4, stride=sr // 2,
                      padding=sr * 2, bias=False),
            nn.BatchNorm1d(64, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
            nn.Dropout(),
            nn.Conv1d(64, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.Conv1d(128, 128, kernel_size=6, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(128, momentum=0.001, eps=1e-5), nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        if feature_dim is None:
            feature_dim = DeepFeatureNet._probe_feature_dim(sr)
        self.feature_dim = int(feature_dim)
        self.fc = nn.Linear(self.feature_dim, n_classes, bias=False)
        self.dropout = nn.Dropout()          # p=0.5, applied to features (reference)

    @staticmethod
    def _probe_feature_dim(sr: int, points: int = 3000) -> int:
        net = DeepFeatureNet.__new__(DeepFeatureNet)   # skip full __init__
        # forward-probe geometry without allocating a second full net
        small = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=sr // 2, stride=sr // 16, padding=sr // 4),
            nn.MaxPool1d(kernel_size=8, stride=8, padding=4),
            nn.Conv1d(1, 1, kernel_size=8, stride=1, padding=4),
            nn.Conv1d(1, 1, kernel_size=8, stride=1, padding=4),
            nn.Conv1d(1, 1, kernel_size=8, stride=1, padding=4),
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
        )
        large = nn.Sequential(
            nn.Conv1d(1, 1, kernel_size=sr * 4, stride=sr // 2, padding=sr * 2),
            nn.MaxPool1d(kernel_size=4, stride=4, padding=2),
            nn.Conv1d(1, 1, kernel_size=6, stride=1, padding=3),
            nn.Conv1d(1, 1, kernel_size=6, stride=1, padding=3),
            nn.Conv1d(1, 1, kernel_size=6, stride=1, padding=3),
            nn.MaxPool1d(kernel_size=2, stride=2, padding=1),
        )
        with torch.no_grad():
            x = torch.zeros(1, 1, points)
            d_s = small(x).numel()
            d_l = large(x).numel()
        return 128 * (d_s + d_l)

    def forward(self, data: torch.Tensor):
        """data (b,1,T) -> (logits (b,C), features (b, feature_dim))."""
        x1 = self.conv1d_s(data)
        x2 = self.conv1d_l(data)
        features = torch.cat((x1.flatten(1), x2.flatten(1)), dim=1)
        logits = self.fc(features)
        features = self.dropout(features)
        return logits, features


class DeepSleepNetSeq(nn.Module):
    """Residual + two-layer bidirectional LSTM sequence model (reference).

    forward(input (b,s,l), hidden, cell) -> (b,s,C).  The per-position MLP
    residual uses the same feature dimension ``input_size``; its BatchNorm is
    applied over the (b*s) flattened leading axis exactly as in the reference.
    """

    def __init__(self, input_size: int = 3456, hidden_size: int = 512,
                 n_rnn_layers: int = 2, n_classes: int = 5, bidirectional: bool = True):
        super().__init__()
        self.n_rnn_layers = n_rnn_layers
        self.n_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_size
        self.input_size = int(input_size)
        self.res = nn.Sequential(
            nn.Linear(self.input_size, 1024, bias=False),
            nn.BatchNorm1d(1024, momentum=0.001, eps=1e-5), nn.ReLU(),
        )
        self.dropout = nn.Dropout()
        self.lstm = nn.LSTM(self.input_size, hidden_size, n_rnn_layers,
                            dropout=0.5, bidirectional=bidirectional, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size * self.n_directions, hidden_size,
                             n_rnn_layers, dropout=0.5, bidirectional=bidirectional,
                             batch_first=True)
        self.output = nn.Linear(hidden_size * self.n_directions, n_classes, bias=False)

    def forward(self, input, hidden, cell):
        b, s, l = input.shape
        res = self.res(input.reshape(-1, l)).reshape(b, s, -1)
        x, state = self.lstm(input, (hidden, cell))
        x, state = self.lstm2(x, state)
        result = x + res
        result = self.dropout(result)
        result = self.output(result)
        return result

    def init_state(self, batch_size: int, device):
        hidden = torch.zeros(self.n_rnn_layers * self.n_directions, batch_size,
                             self.hidden_size, device=device)
        cell = torch.zeros_like(hidden)
        return hidden, cell


def build_deepsleepnet(sampling_rate: int = 100, n_classes: int = 5):
    """Return (feature_net, seq_net) with probed, consistent feature dimension."""
    feature_net = DeepFeatureNet(sampling_rate=sampling_rate, n_classes=n_classes)
    seq_net = DeepSleepNetSeq(input_size=feature_net.feature_dim, n_classes=n_classes)
    return feature_net, seq_net
