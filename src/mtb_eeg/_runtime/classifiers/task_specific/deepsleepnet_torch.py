"""DeepSleepNet classifier (sequence two-stage), BaseClassifier adapter.

Follows the user-supplied PyTorch DeepSleepNet reference semantics on top of the
vendored modules in ``vendor/sleep/deepsleepnet_model.py``:

  stage 1 (CNN pre-train): the two-branch ``DeepFeatureNet`` is trained per epoch
      (one 30 s window = one sample) with its logits head under weighted CE and
      early stopping on validation macro-F1.
  stage 2 (sequence fine-tune): the best stage-1 CNN is kept and jointly trained
      with the residual-BiLSTM ``DeepSleepNetSeq`` on windows of ``seq_len``
      consecutive epochs.  Windows never cross a recording boundary, so the
      sequence context always stays within one night (recording membership is
      passed in as ``rec_ids`` / ``val_rec_ids``).
  prediction: each test epoch receives a softmax mean over every ``seq_len``
      window that contains it (stride 1 inside each recording) --- the per-epoch
      protocol the sleep branch reports.  Because whole recordings are treated per
      condition, all windows covering an epoch share the same noise/denoiser state,
      so cross-condition comparisons stay clean.

Amplitude handling: epochs are z-scored per 30 s window on the fly (unit-free),
as for AttnSleep.  ``fit(..., init=...)`` can warm-start from a saved two-stage
state dict and skip stage 1 (``skip_stage1=True``) --- the mechanism the runner
uses for the within-person cross-night paradigm (init from the fold checkpoint of
the subject held out, fine-tune on night 1).
"""
from __future__ import annotations

import copy
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from classifiers.models import BaseClassifier, class_weight_tensor
from classifiers.task_specific.vendor.sleep.deepsleepnet_model import (
    DeepFeatureNet,
    DeepSleepNetSeq,
)

# Branch-default recipe (frozen once smoke has calibrated wall-clock).
DEFAULT_CNN_EPOCHS = 30
DEFAULT_SEQ_EPOCHS = 25
DEFAULT_PATIENCE = 6
DEFAULT_CNN_BATCH = 256
DEFAULT_SEQ_BATCH = 16          # windows per seq batch
DEFAULT_LR = 1e-3
DEFAULT_SEQ_LEN = 20            # akaraspt DeepSleepNet sequence length (sleepEDF)
SEQ_LEN = DEFAULT_SEQ_LEN


def _class_weights(y: np.ndarray, n_classes: int, device: str) -> torch.Tensor:
    return class_weight_tensor(y, n_classes, device)


def _zscore(x: torch.Tensor) -> torch.Tensor:
    """Per-epoch z-score along the last axis (x: (..., T))."""
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True)
    return (x - mean) / (std + 1e-6)


def _segments(rec_ids: Optional[np.ndarray], n: int) -> List[Tuple[int, int]]:
    """Contiguous (start, end) row ranges per recording id (None -> one segment)."""
    if rec_ids is None:
        return [(0, n)] if n > 0 else []
    ids = np.asarray(rec_ids, dtype=np.int64)
    assert len(ids) == n
    segments: List[Tuple[int, int]] = []
    start = 0
    for i in range(1, n):
        if ids[i] != ids[i - 1]:
            segments.append((start, i))
            start = i
    segments.append((start, n))
    return segments


def _centered_window(idx: int, seg: Tuple[int, int], seq_len: int) -> Tuple[int, int]:
    """Window (w0, w1) of length seq_len within seg whose centre is as near idx."""
    start, end = seg
    length = end - start
    half = seq_len // 2
    left = min(max(idx - half, start), end - seq_len)
    return left, left + seq_len


class DeepSleepNetClassifier(BaseClassifier):
    """Two-stage DeepSleepNet staging classifier (100 Hz / 3000-pt epochs)."""

    def __init__(
        self,
        n_channels: int = 1,
        n_timepoints: int = 3000,
        n_classes: int = 5,
        sfreq: int = 100,
        seq_len: int = DEFAULT_SEQ_LEN,
        lr: float = DEFAULT_LR,
        cnn_batch_size: int = DEFAULT_CNN_BATCH,
        seq_batch_size: int = DEFAULT_SEQ_BATCH,
        cnn_epochs: int = DEFAULT_CNN_EPOCHS,
        seq_epochs: int = DEFAULT_SEQ_EPOCHS,
        patience: int = DEFAULT_PATIENCE,
        seq_batches_per_epoch: Optional[int] = None,
        val_eval_stride: int = 4,
        device: str = "cuda",
        seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_timepoints = int(n_timepoints)
        self.n_classes = int(n_classes)
        self.sfreq = int(sfreq)
        self.seq_len = int(seq_len)
        self.lr = float(lr)
        self.cnn_batch_size = int(cnn_batch_size)
        self.seq_batch_size = int(seq_batch_size)
        self.cnn_epochs = int(cnn_epochs)
        self.seq_epochs = int(seq_epochs)
        self.patience = int(patience)
        self.seq_batches_per_epoch = seq_batches_per_epoch
        self.val_eval_stride = int(val_eval_stride)
        self.seed = seed
        self.device = device if device != "auto" else (
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._model: Optional[Tuple[DeepFeatureNet, DeepSleepNetSeq]] = None
        self.best_epoch_: Optional[int] = None
        self.best_val_score_: Optional[float] = None
        self.feature_dim_: Optional[int] = None
        self._cnn_epochs_run = 0

    # ------------------------------------------------------------------ #
    # prediction (per-epoch, softmax-mean over covering windows)
    # ------------------------------------------------------------------ #
    def predict(self, X: np.ndarray, rec_ids: Optional[np.ndarray] = None) -> np.ndarray:
        proba = self.predict_proba(X, rec_ids)
        return np.argmax(proba, axis=1).astype(np.int64)

    def predict_proba(
        self, X: np.ndarray, rec_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        model = self._model
        if model is None:
            raise RuntimeError("DeepSleepNetClassifier.predict before fit")
        feature_net, seq_net = model
        feature_net.eval()
        seq_net.eval()
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 2:
            X = X[:, None, :]
        n = len(X)
        device = self.device
        segments = _segments(rec_ids, n)
        with torch.no_grad():
            # cache per-epoch CNN features once
            feats = np.empty((n, self.feature_dim_), dtype=np.float32)
            for start in range(0, n, self.cnn_batch_size):
                rows = slice(start, min(start + self.cnn_batch_size, n))
                xb = _zscore(torch.from_numpy(X[rows]).to(device))
                _, f = feature_net(xb)
                feats[rows] = f.cpu().numpy()
            f_t = torch.from_numpy(feats).to(device)
            acc = np.zeros((n, self.n_classes), dtype=np.float64)
            cnt = np.zeros(n, dtype=np.int64)
            seq_len = self.seq_len
            for w0, w1 in segments:
                length = w1 - w0
                if length < seq_len:
                    continue
                nw = length - seq_len + 1
                # contiguous blocks of windows (each block = 512 covering windows);
                # block width must equal the stride so no window is double-counted
                for block_start in range(0, nw, 512):
                    block_end = min(block_start + 512, nw)
                    # gather (W, seq_len, D) rows via indexing
                    idx = (np.arange(block_start, block_end)[:, None]
                           + np.arange(seq_len)[None, :]) + w0   # (W,S) epoch ids
                    win = f_t[idx.reshape(-1)].reshape(
                        idx.shape[0], seq_len, self.feature_dim_)
                    hidden, cell = seq_net.init_state(win.shape[0], device)
                    out = seq_net(win, hidden, cell)             # (W,S,C)
                    probs = torch.softmax(out, dim=-1).cpu().numpy()
                    for p, e in zip(probs.reshape(-1, self.n_classes),
                                    idx.reshape(-1)):
                        acc[e] += p
                        cnt[e] += 1
        cnt = np.maximum(cnt, 1)
        return (acc / cnt[:, None]).astype(np.float32)

    # ------------------------------------------------------------------ #
    # data plumbing for fit
    # ------------------------------------------------------------------ #
    def _seed_all(self, seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(
        self, X, y, X_val=None, y_val=None, verbose: bool = False,
        rec_ids: Optional[np.ndarray] = None,
        val_rec_ids: Optional[np.ndarray] = None,
        init: Optional[Dict[str, Any]] = None,
        skip_stage1: bool = False,
        **kwargs,
    ):
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim == 2:
            X = X[:, None, :]
        n = len(X)
        segments = _segments(rec_ids, n)
        X_val = None if X_val is None else np.asarray(X_val, dtype=np.float32)
        if X_val is not None and X_val.ndim == 2:
            X_val = X_val[:, None, :]
        has_val = X_val is not None and y_val is not None
        y_val = np.asarray(y_val, dtype=np.int64) if has_val else None
        val_segments = _segments(val_rec_ids, 0 if X_val is None else len(X_val)) \
            if has_val else []

        device = self.device
        base_seed = self.seed if self.seed is not None else 0
        rng = np.random.RandomState(base_seed)
        self._seed_all(base_seed)

        feature_net = DeepFeatureNet(
            sampling_rate=self.sfreq, n_classes=self.n_classes,
        ).to(device)
        self.feature_dim_ = feature_net.feature_dim

        # ---------- stage 1: per-epoch CNN pre-train ----------
        if not skip_stage1:
            self._cnn_epochs_run = self._stage1_cnn(
                feature_net, X, y, segments, X_val, y_val,
                has_val=has_val, verbose=verbose, seed=base_seed,
            )
        elif init is not None and "feature_net" in init:
            feature_net.load_state_dict(init["feature_net"])

        # ---------- stage 2: sequence fine-tune ----------
        seq_net = DeepSleepNetSeq(
            input_size=self.feature_dim_, n_classes=self.n_classes,
        ).to(device)
        if init is not None and "seq_net" in init:
            seq_net.load_state_dict(init["seq_net"])

        self._fit_seq(
            feature_net, seq_net, X, y, segments, X_val, y_val,
            val_segments, has_val=has_val, verbose=verbose, rng=rng,
        )

        feature_net.to("cpu")
        seq_net.to("cpu")
        self.device = "cpu"
        self._model = (feature_net, seq_net)
        return self

    # ------------------------------------------------------------------ #
    def _stage1_cnn(
        self, feature_net, X, y, segments, X_val, y_val,
        has_val: bool, verbose: bool, seed: int,
    ) -> int:
        device = self.device
        criterion = nn.CrossEntropyLoss(
            weight=_class_weights(y, self.n_classes, device))
        optimizer = torch.optim.Adam(feature_net.parameters(), lr=self.lr)
        n = len(X)
        order = np.arange(n)
        rng = np.random.RandomState(seed + 1)
        x_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)
        n_batches_per_epoch = max(1, n // self.cnn_batch_size)
        best_score = -np.inf if has_val else np.inf
        stale, best_state = 0, None
        best_epoch = 0
        for epoch in range(self.cnn_epochs):
            feature_net.train()
            rng.shuffle(order)
            running = 0.0
            for bi in range(n_batches_per_epoch):
                idx = order[bi * self.cnn_batch_size: (bi + 1) * self.cnn_batch_size]
                xb = _zscore(x_t[idx].to(device))
                yb = y_t[idx].to(device)
                optimizer.zero_grad()
                logits, _ = feature_net(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                running += float(loss.item())
            score = running / max(n_batches_per_epoch, 1)
            if has_val:
                preds = self._cnn_predict_val(feature_net, X_val)
                score = float(f1_score(y_val, preds, average="macro", zero_division=0))
            if verbose:
                print(f"  [DSN cnn] ep {epoch+1}/{self.cnn_epochs} "
                      f"loss {running/max(n_batches_per_epoch,1):.3f} "
                      f"val_macroF1 {score:.4f}")
            improved = (score > best_score + 1e-4) if has_val else (score < best_score)
            if improved:
                best_score, stale, best_epoch = score, 0, epoch + 1
                best_state = copy.deepcopy(feature_net.state_dict())
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            feature_net.load_state_dict(best_state)
        if has_val:
            self.best_val_score_ = best_score
        return best_epoch

    def _cnn_predict_val(self, feature_net, X_val) -> np.ndarray:
        feature_net.eval()
        n = len(X_val)
        preds = np.empty(n, dtype=np.int64)
        with torch.no_grad():
            for s in range(0, n, self.cnn_batch_size):
                xb = _zscore(torch.from_numpy(X_val[s:s + self.cnn_batch_size])
                             .to(self.device))
                logits, _ = feature_net(xb)
                preds[s:s + self.cnn_batch_size] = (
                    logits.argmax(dim=-1).cpu().numpy())
        feature_net.train()
        return preds

    # ------------------------------------------------------------------ #
    def _fit_seq(
        self, feature_net, seq_net, X, y, segments, X_val, y_val,
        val_segments, has_val: bool, verbose: bool, rng,
    ) -> None:
        device = self.device
        seq_len = self.seq_len
        n = len(X)
        criterion = nn.CrossEntropyLoss(
            weight=_class_weights(y, self.n_classes, device))
        optimizer = torch.optim.Adam(
            list(feature_net.parameters()) + list(seq_net.parameters()), lr=self.lr)
        x_t = torch.from_numpy(X)
        y_t = torch.from_numpy(y)
        usable = [(s, e) for (s, e) in segments if e - s >= seq_len]
        if not usable:
            raise RuntimeError("DeepSleepNet sequence fit needs >=seq_len epochs "
                               "in one recording")
        total_windows = sum(e - s - seq_len + 1 for s, e in usable)
        batches_per_epoch = (
            self.seq_batches_per_epoch
            if self.seq_batches_per_epoch is not None
            else max(1, total_windows // self.seq_batch_size // 2)
        )
        batches_per_epoch = max(1, min(batches_per_epoch, 4000))

        best_score = -np.inf if has_val else np.inf
        stale, best_state = 0, None
        best_epoch = 0
        for epoch in range(self.seq_epochs):
            feature_net.train()
            seq_net.train()
            running = 0.0
            for _ in range(batches_per_epoch):
                # sample B windows (random recording, random start)
                pick = usable[int(rng.randint(len(usable)))]
                lefts = pick[0] + rng.randint(pick[1] - pick[0] - seq_len + 1,
                                              size=self.seq_batch_size)
                idx = (lefts[:, None] + np.arange(seq_len)[None, :])  # (B,S)
                flat = idx.reshape(-1)
                xw = _zscore(x_t[flat].to(device))        # (B*S,1,T)
                yw = y_t[flat].to(device)
                _, feats = feature_net(xw)                # (B*S,D)
                feats = feats.reshape(self.seq_batch_size, seq_len, -1)
                hidden, cell = seq_net.init_state(self.seq_batch_size, device)
                out = seq_net(feats, hidden, cell)        # (B,S,C)
                loss = criterion(out.reshape(-1, self.n_classes), yw)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running += float(loss.item())
            avg_loss = running / batches_per_epoch
            score = avg_loss
            if has_val:
                preds, true = self._seq_predict_val(feature_net, seq_net,
                                                    X_val, y_val, val_segments)
                score = float(f1_score(true, preds, average="macro", zero_division=0))
            if verbose:
                print(f"  [DSN seq] ep {epoch+1}/{self.seq_epochs} "
                      f"loss {avg_loss:.3f} val_macroF1 {score:.4f}")
            improved = (score > best_score + 1e-4) if has_val else (score < best_score)
            if improved:
                best_score, stale = score, 0
                best_epoch = epoch + 1
                best_state = {
                    "feature_net": copy.deepcopy(feature_net.state_dict()),
                    "seq_net": copy.deepcopy(seq_net.state_dict()),
                }
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            feature_net.load_state_dict(best_state["feature_net"])
            seq_net.load_state_dict(best_state["seq_net"])
        if has_val:
            self.best_val_score_ = best_score
        self.best_epoch_ = best_epoch

    def _seq_predict_val(self, feature_net, seq_net, X_val, y_val, val_segments):
        """Per-epoch macro-F1 signal on the val set via centre windows."""
        feature_net.eval()
        seq_net.eval()
        n = len(X_val)
        stride = self.val_eval_stride
        device = self.device
        seq_len = self.seq_len
        chosen = [i for seg in val_segments if seg[1] - seg[0] >= seq_len
                  for i in range(seg[0], seg[1], stride)]
        if not chosen:
            chosen = list(range(0, n, max(1, stride)))
        # cache features for the windows' epochs
        need = sorted({e for i in chosen for e in range(*_centered_window(
            i, _segment_of(i, val_segments), seq_len))})
        feat_map = {e: k for k, e in enumerate(need)}
        x_t = torch.from_numpy(X_val)
        cache = np.empty((len(need), self.feature_dim_), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(need), self.cnn_batch_size):
                rows = need[s:s + self.cnn_batch_size]
                xb = _zscore(x_t[rows].to(device))
                _, f = feature_net(xb)
                cache[s:s + len(rows)] = f.cpu().numpy()
        f_t = torch.from_numpy(cache).to(device)
        preds = np.empty(len(chosen), dtype=np.int64)
        with torch.no_grad():
            for bi in range(0, len(chosen), 256):
                chunk = chosen[bi:bi + 256]
                idx = np.stack([
                    [feat_map[e] for e in
                     range(*_centered_window(i, _segment_of(i, val_segments), seq_len))]
                    for i in chunk])
                win = f_t[idx.reshape(-1)].reshape(len(chunk), seq_len,
                                                   self.feature_dim_)
                hidden, cell = seq_net.init_state(len(chunk), device)
                out = seq_net(win, hidden, cell)             # (W,S,C)
                # centre position of each window
                centres = np.array([
                    i - _centered_window(i, _segment_of(i, val_segments),
                                         seq_len)[0] for i in chunk])
                logits = out[torch.arange(len(chunk)), centres]
                preds[bi:bi + len(chunk)] = logits.argmax(dim=-1).cpu().numpy()
        feature_net.train()
        seq_net.train()
        chosen_arr = np.asarray(chosen, dtype=np.int64)
        return preds, y_val[chosen_arr]


def _segment_of(idx: int, segments: List[Tuple[int, int]]) -> Tuple[int, int]:
    for s, e in segments:
        if s <= idx < e:
            return (s, e)
    return (0, 0)
