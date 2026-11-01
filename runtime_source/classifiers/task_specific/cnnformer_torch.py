"""CNN-Former 40-class SSVEP decoder -- PyTorch port for the artifact-eval branch.

Layer-by-layer port of the Keras CNN-Former used by the offline SSVEP study
(Analyze_SSVEP/cnnformer.py + train.py + data_generator.py; provenance in
paper_baselines/ssvep/README.md). The Keras model takes a (9, win, 3) tensor
[channel, time, band] built from three 6th-order Butterworth band-passed copies
of the trial (6-50, 14-50, 22-50 Hz). The torch equivalent input is
[3 bands, 9 ch, win] and the ported forward path is:

  spatial Conv2d(3->8, kernel (9,1)) + BN + ELU          (mix 9 posterior ch.)
  squeeze -> [B, 8, win]; multi_scale_1D into 32 ch      (dropout .5)
  downsampling Conv1d(32->128, kernel=win, stride=5, keras-'same' zero pad)
  Transformer encoder (d_model 128, 4 heads, dff 64, 2 Post-LN layers, drop .1)
      with the Keras-TF positional encoding
  Flatten -> Dropout(.95) -> Linear(40)

The classifier trains on *full-length* calibration trials (the runner feeds the
same pre-cache slices the FBCCA sees) and does its own 3-band filtering and
random-window cropping internally; prediction uses one deterministic fixed
window [crop_start, crop_start + win_s]. This matches the benchmark decode rule
(a single fixed window per trial) rather than the offline Monte-Carlo window
average, which was only a diagnostic.

MPCR (masked-principal-component-reconstruction) channel augmentation from
data_generator.py is applied per training sample when use_mpcr=True.
"""
from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal

from classifiers.models import BaseClassifier

# ------------------------------------------------------------------------------
# Fixed architecture constants (from the Keras source).
# ------------------------------------------------------------------------------
N_CLASSES = 40
N_CHANNELS = 9
N_BANDS = 3
SUB_BAND_EDGES_HZ = ((6.0, 50.0), (14.0, 50.0), (22.0, 50.0))
SUB_BAND_ORDER = 6

D_MODEL = 128
N_HEADS = 4
DFF = D_MODEL // 2
N_ENCODER_LAYERS = 2
POS_ENCODING_MAX = 5000
DROP_1 = 0.5    # conv blocks (multi-scale + downsampling)
DROP_2 = 0.1    # transformer
DROP_3 = 0.95   # pre-classifier

MPCR_K_MAX = 5  # k sampled from [1, 4] as in data_generator (range(1, K_max))

# Decode geometry (seconds). crop_end_s is the absolute stimulus end
# (onset + stim_len); valid training-window starts lie in [crop_start_s,
# crop_end_s - win_s].
CROP_START_S = 0.64  # stim onset 0.5 s + visual latency 0.14 s


def design_sub_band_filters(sfreq: float):
    """Return the three butter(6) SOS band-passes used to build the band input."""
    return [
        signal.butter(SUB_BAND_ORDER, [lo, hi], "bandpass", fs=sfreq, output="sos")
        for lo, hi in SUB_BAND_EDGES_HZ
    ]


def filter_sub_bands(X: np.ndarray, sos_list) -> np.ndarray:
    """Zero-phase filter full trials into a [N_BANDS, N, 9, T] float32 stack.

    sosfiltfilt is applied along the time axis, vectorised over (trial, channel).
    """
    X = np.asarray(X, dtype=np.float64)
    n_trial, n_ch, n_time = X.shape
    flat = X.reshape(n_trial * n_ch, n_time)
    bands = np.stack(
        [signal.sosfiltfilt(sos, flat, axis=-1) for sos in sos_list]
    ).reshape(N_BANDS, n_trial, n_ch, n_time)
    return np.ascontiguousarray(bands, dtype=np.float32)


def _positional_encoding(position: int, d_model: int) -> np.ndarray:
    """Keras-TF positional encoding (sin even / cos odd dims); [position, d_model]."""
    angle_rates = 1.0 / np.power(
        10000.0, (2 * (np.arange(d_model) // 2)) / np.float32(d_model)
    )
    angles = np.arange(position)[:, np.newaxis] * angle_rates[np.newaxis, :]
    pe = np.zeros((position, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe


def _keras_same_padding(L_in: int, L_out: int, stride: int, kernel: int):
    """Left/right zero-padding reproducing Keras Conv1D 'same' (stride>=1)."""
    total = max((L_out - 1) * stride + kernel - L_in, 0)
    return total // 2, total - total // 2


def _macro_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recall = np.zeros(n_classes, dtype=np.float64)
    for c in range(n_classes):
        mask = y_true == c
        if mask.any():
            recall[c] = (y_pred[mask] == c).mean()
    return float(np.nanmean(recall))


# ==============================================================================
# PyTorch model
# ==============================================================================

class _Conv1DBlock(nn.Module):
    """Dropout -> padded Conv1d -> BN -> ELU  (mirrors keras conv1D_block_).

    When ``pad_len`` is None and stride == 1, Keras-'same' length-preserving
    padding is derived from the kernel (this is how the multi-scale convs keep the
    time axis fixed). The downsampling block passes an explicit pad_len computed
    for its kernel=win / stride=5 convolution.
    """

    def __init__(self, in_ch, out_ch, kernel, stride, drop, pad_len=None):
        super().__init__()
        self.drop = nn.Dropout(drop)
        self.conv = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, bias=True)
        self.bn = nn.BatchNorm1d(out_ch, momentum=0.01, eps=1e-3)
        self.elu = nn.ELU()
        if pad_len is None:
            if stride != 1:
                raise ValueError("stride>1 needs an explicit pad_len")
            # keras Conv1D 'same' with stride 1 keeps L_out == L_in.
            pad_len = ((kernel - 1) // 2, (kernel - 1) - (kernel - 1) // 2)
        self.pad_len = pad_len  # (left, right)

    def forward(self, x):
        x = self.drop(x)
        left, right = self.pad_len
        x = F.pad(x, (left, right), value=0.0)
        return self.elu(self.bn(self.conv(x)))


class _MultiScale1D(nn.Module):
    """4x 1x1 convs into 32 ch, then cascaded residual convs (32/16/11)."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.branch1 = _Conv1DBlock(in_ch, out_ch, 1, 1, DROP_1)
        self.branch2 = _Conv1DBlock(in_ch, out_ch, 1, 1, DROP_1)
        self.branch3 = _Conv1DBlock(in_ch, out_ch, 1, 1, DROP_1)
        self.branch4 = _Conv1DBlock(in_ch, out_ch, 1, 1, DROP_1)
        # stride-1 padded convs keep the time axis length fixed.
        self.conv2_2 = _Conv1DBlock(out_ch, out_ch, 32, 1, DROP_1)
        self.conv3_3 = _Conv1DBlock(out_ch, out_ch, 16, 1, DROP_1)
        self.conv4_4 = _Conv1DBlock(out_ch, out_ch, 11, 1, DROP_1)

    def forward(self, x):
        x1 = self.branch1(x)
        x2 = self.branch2(x)
        x3 = self.branch3(x)
        x4 = self.branch4(x)
        x2_2 = self.conv2_2(x2)
        x3_2 = x3 + x2_2
        x3_3 = self.conv3_3(x3_2)
        x4_3 = x4 + x3_3
        x4_4 = self.conv4_4(x4_3)
        return x1 + x2_2 + x3_3 + x4_4


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)

    @staticmethod
    def _split(x: torch.Tensor, num_heads: int, depth: int):
        b, l, _ = x.shape
        return x.view(b, l, num_heads, depth).transpose(1, 2)

    def forward(self, x):
        q = self._split(self.wq(x), self.num_heads, self.depth)
        k = self._split(self.wk(x), self.num_heads, self.depth)
        v = self._split(self.wv(x), self.num_heads, self.depth)
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.depth)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)                     # [B, h, L, depth]
        b, _, l, _ = out.shape
        out = out.transpose(1, 2).contiguous().view(b, l, self.d_model)
        return self.dense(out)


class _EncoderLayer(nn.Module):
    """Post-LN encoder layer (Keras EncoderLayer): MHA + FFN, both dropout(rate)."""

    def __init__(self, d_model: int, num_heads: int, dff: int, rate: float):
        super().__init__()
        self.mha = _MultiHeadAttention(d_model, num_heads)
        self.drop1 = nn.Dropout(rate)
        self.ln1 = nn.LayerNorm(d_model, eps=1e-6)
        self.ffn = nn.Sequential(nn.Linear(d_model, dff), nn.ELU(), nn.Linear(dff, d_model))
        self.drop2 = nn.Dropout(rate)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x):
        out1 = self.ln1(x + self.drop1(self.mha(x)))
        out2 = self.ln2(out1 + self.drop2(self.ffn(out1)))
        return out2


class CNNFormerNet(nn.Module):
    """Full CNN-Former: takes [B, 3, 9, win], returns logits [B, 40]."""

    def __init__(self, win_points: int, n_classes: int = N_CLASSES):
        super().__init__()
        # spatial conv kernel (9, 1) over the (ch, time) grid -> [B, 8, 1, win]
        self.spatial = nn.Conv2d(N_BANDS, 8, kernel_size=(N_CHANNELS, 1))
        self.bn_spatial = nn.BatchNorm2d(8, momentum=0.01, eps=1e-3)
        self.elu = nn.ELU()

        self.multi_scale = _MultiScale1D(in_ch=8, out_ch=32)

        # downsampling Conv1d: keras 'same', kernel=win, stride=5 -> L_out tokens.
        l_out = int(np.ceil(win_points / 5))
        pad = _keras_same_padding(win_points, l_out, 5, win_points)
        self.downsample = _Conv1DBlock(32, D_MODEL, win_points, 5, DROP_1, pad_len=pad)
        self.l_out = l_out

        pe = torch.from_numpy(_positional_encoding(POS_ENCODING_MAX, D_MODEL))[:l_out]
        self.register_buffer("pos_encoding", pe.float(), persistent=False)

        self.drop_pre = nn.Dropout(DROP_2)
        self.encoder_layers = nn.ModuleList(
            [_EncoderLayer(D_MODEL, N_HEADS, DFF, DROP_2) for _ in range(N_ENCODER_LAYERS)]
        )
        self.drop_final = nn.Dropout(DROP_3)
        self.head = nn.Linear(D_MODEL * l_out, n_classes)

    def forward(self, x):  # x: [B, 3, 9, win]
        x = self.spatial(x)                 # [B, 8, 1, win]
        x = self.elu(self.bn_spatial(x))
        x = x.squeeze(2)                    # [B, 8, win]
        x = self.multi_scale(x)             # [B, 32, win]
        x = self.downsample(x)              # [B, 128, l_out]
        x = x.transpose(1, 2)               # [B, l_out, 128]
        # positional encoding is added once (Keras former_encoder), then each of
        # the num_layers encoder layers is preceded by a Dropout(rate) call.
        x = x + self.pos_encoding.unsqueeze(0)
        for layer in self.encoder_layers:
            x = self.drop_pre(x)
            x = layer(x)
        x = x.reshape(x.shape[0], -1)       # flatten tokens (row-major like Keras)
        x = self.drop_final(x)
        return self.head(x)


# ==============================================================================
# MPCR augmentation (data_generator.py)
# ==============================================================================

def _mpcr_recon(sample: np.ndarray) -> np.ndarray:
    """Masked-PCA reconstruction of one (9, win, 3) sample (in place of random).

    Faithful to data_generator.train_datagenerator: channel-wise z-norm, 9x9
    covariance over the C-flattened (9, win*3) rows, eigenvectors from
    np.linalg.eig, principal representation masked on k random components
    (k ~ 1..4), then reconstruction.
    """
    n_time_flat = sample.shape[1] * sample.shape[2]
    data = sample.reshape(sample.shape[0], n_time_flat)  # (9, win*3)
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True)
    norm = (data - mean) / std
    cov = norm @ norm.T / (n_time_flat - 1)
    _, vec = np.linalg.eig(cov)          # real symmetric: vec columns are eigvecs
    pcr = vec.T @ norm                   # (9, win*3) principal representation
    n_mask = int(np.random.randint(1, MPCR_K_MAX))       # 1..4
    components = np.random.choice(N_CHANNELS, size=n_mask, replace=False)
    pcr[components, :] = 0.0
    recon = vec @ pcr * std + mean
    return recon.reshape(sample.shape[0], sample.shape[1], sample.shape[2])


# ==============================================================================
# BaseClassifier wrapper
# ==============================================================================

class CNNFormerClassifier(BaseClassifier):
    """CNN-Former for 40-class SSVEP (torch), single deterministic decode window.

    fit(X, y, X_val, y_val) receives full-length calibration trials, filters each
    into the 3-band representation and trains each epoch on steps_per_epoch fresh
    batches of batch_size random windows drawn with replacement (each window a
    new random crop start; MPCR augmentation applied per window when use_mpcr),
    early-stopping on validation macro balanced accuracy (best state restored).
    predict() classifies full trials with the fixed window starting at
    crop_start_s.
    """

    def __init__(
        self,
        n_channels: int = N_CHANNELS,
        win_points: int = 256,
        n_classes: int = N_CLASSES,
        sfreq: float = 256.0,
        crop_start_s: float = CROP_START_S,
        crop_end_s: Optional[float] = None,
        lr: float = 1e-3,
        batch_size: int = 256,
        steps_per_epoch: int = 10,
        epochs: int = 400,
        patience: int = 60,
        use_mpcr: bool = False,
        device: str = "cuda",
        **kwargs,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.win_points = int(win_points)
        self.n_classes = int(n_classes)
        self.sfreq = float(sfreq)
        self.crop_start_s = float(crop_start_s)
        self.crop_end_s = None if crop_end_s is None else float(crop_end_s)
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.use_mpcr = bool(use_mpcr)
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model: Optional[CNNFormerNet] = None
        self.best_epoch_: Optional[int] = None
        self.best_val_score_: Optional[float] = None

        self._sub_band_filters = design_sub_band_filters(self.sfreq)
        self._crop_start = int(self.crop_start_s * self.sfreq)
        self._fit_high = None  # set in fit from crop_end_s / trial length

    # ------------------------------------------------------------------
    # data plumbing
    # ------------------------------------------------------------------
    def _fixed_window(self, banded: np.ndarray) -> np.ndarray:
        """Crop [B, 9, T] banded trials (one band) to the fixed decode window."""
        stop = self._crop_start + self.win_points
        return banded[:, :, self._crop_start:stop]

    def _torch_inputs(self, crops: np.ndarray) -> torch.Tensor:
        """(N, ch, win, band=3) numpy crops -> [N, 3, ch, win] torch tensor."""
        moved = np.ascontiguousarray(np.transpose(crops, (0, 3, 1, 2)))
        return torch.from_numpy(moved).float().to(self.device)

    def _eval_batch(self, X: np.ndarray, y: np.ndarray) -> float:
        """Macro balanced accuracy on full trials (fixed decode window)."""
        self._model.eval()
        banded = filter_sub_bands(X, self._sub_band_filters)
        crops = np.stack(
            [self._fixed_window(banded[b]) for b in range(N_BANDS)], axis=-1
        )  # (N, ch, win, band)
        preds = []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                batch = self._torch_inputs(crops[i:i + self.batch_size])
                logits = self._model(batch)
                preds.append(logits.argmax(dim=1).cpu().numpy())
        pred = np.concatenate(preds)
        return _macro_balanced_accuracy(y, pred, self.n_classes)

    # ------------------------------------------------------------------
    # BaseClassifier API
    # ------------------------------------------------------------------
    def fit(self, X, y, X_val=None, y_val=None, verbose: bool = False, **kwargs):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        n_trial = X.shape[0]
        if self.crop_end_s is None:
            raise ValueError("CNNFormerClassifier.fit requires crop_end_s (stimulus end s).")
        high_s = self.crop_end_s - self.win_points / self.sfreq
        low, high = self._crop_start, int(high_s * self.sfreq)
        if high < low:
            raise ValueError(
                f"crop range empty: start {self._crop_start} > high {high} "
                f"(crop_end_s={self.crop_end_s}, win {self.win_points})."
            )
        self._fit_high = high

        if self._model is None:
            self._model = CNNFormerNet(self.win_points, self.n_classes).to(self.device)
        has_val = X_val is not None and y_val is not None and len(y_val) > 0

        train_banded = filter_sub_bands(X, self._sub_band_filters)   # [3, N, 9, T]
        val_banded = (
            filter_sub_bands(np.asarray(X_val, dtype=np.float32), self._sub_band_filters)
            if has_val else None
        )

        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()
        best_state = None
        best_score = -1.0
        best_epoch = 0
        patience_count = 0

        # Draws come from the global numpy stream (batch indices, crop starts,
        # MPCR components); the runner reseeds it before every fit so training is
        # reproducible for a given (classifier, protocol, fold_seed).
        #
        # Each epoch is steps_per_epoch optimizer updates, each on a batch of
        # batch_size windows drawn *with replacement* from the fit pool (each draw
        # gets a freshly random crop start, MPCR optional). This mirrors the Keras
        # original's infinite data generator under `batchsize=256, steps_per_epoch
        # =10` (2560 fresh windows/epoch). A full shuffled pass in fixed batches is
        # NOT used: with only 160 (bench) or 80 (BETA) fit trials it either cannot
        # fill a 256-batch or re-cycles too few fresh windows per epoch, which we
        # observed to diverge. With-replacement sampling also makes batch_size
        # independent of the fit-pool size.
        for epoch in range(1, self.epochs + 1):
            self._model.train()
            running_loss = 0.0
            for _ in range(self.steps_per_epoch):
                idx = np.random.randint(0, n_trial, size=self.batch_size)
                crops = np.empty(
                    (self.batch_size, self.n_channels, self.win_points, N_BANDS),
                    dtype=np.float32,
                )
                for j, t in enumerate(idx):
                    win_start = np.random.randint(low, high + 1)
                    raw = np.empty(
                        (self.n_channels, self.win_points, N_BANDS), dtype=np.float32
                    )
                    for b in range(N_BANDS):
                        raw[:, :, b] = train_banded[b, t, :, win_start:win_start + self.win_points]
                    crops[j] = _mpcr_recon(raw) if self.use_mpcr else raw
                xb = self._torch_inputs(crops)
                yb = torch.from_numpy(y[idx]).long().to(self.device)
                optimizer.zero_grad()
                loss = criterion(self._model(xb), yb)
                loss.backward()
                optimizer.step()
                running_loss += float(loss.item())

            val_score = (
                self._eval_batch(
                    np.asarray(X_val, dtype=np.float32),
                    np.asarray(y_val, dtype=np.int64),
                )
                if has_val
                else -1.0
            )

            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                best_state = copy.deepcopy(self._model.state_dict())
                patience_count = 0
            else:
                patience_count += 1
            if verbose and epoch % 50 == 0:
                print(
                    f"  CNNFormer epoch {epoch}/{self.epochs} "
                    f"loss={running_loss / max(self.steps_per_epoch, 1):.4f} "
                    f"val_BA={val_score:.3f}",
                    flush=True,
                )
            if has_val and patience_count >= self.patience:
                break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        self.best_epoch_ = best_epoch
        self.best_val_score_ = best_score
        self._model.eval()
        if has_val:
            # Release VRAM and keep classifier self-consistent for eval: the
            # runner re-moves the model + device before each predict call.
            self._model.to("cpu")
            self.device = "cpu"
        return self

    def _logits_numpy(self, X: np.ndarray) -> np.ndarray:
        """Full-length trials -> [N, 40] logits at the fixed decode window."""
        self._model.eval()
        banded = filter_sub_bands(np.asarray(X, dtype=np.float32), self._sub_band_filters)
        crops = np.stack(
            [self._fixed_window(banded[b]) for b in range(N_BANDS)], axis=-1
        )  # (N, ch, win, band)
        outs = []
        with torch.no_grad():
            for i in range(0, len(crops), self.batch_size):
                batch = self._torch_inputs(crops[i:i + self.batch_size])
                outs.append(self._model(batch).cpu().numpy())
        return np.concatenate(outs, axis=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self._logits_numpy(X)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self._logits_numpy(X), axis=1).astype(np.int64)
