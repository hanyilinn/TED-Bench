"""Tests for window, trial, and subject-level SEED evaluation."""
import numpy as np
import torch

from run_seed_emotion_v5 import _metrics


class _ConstantModel(torch.nn.Module):
    def forward(self, value):
        return torch.zeros((len(value), 3), dtype=value.dtype, device=value.device)


class _Classifier:
    def __init__(self):
        self._model = _ConstantModel()
        self.device = "cpu"


def test_hierarchical_metrics_contract() -> None:
    X = np.zeros((12, 62, 1024), dtype=np.float32)
    labels = np.tile(np.repeat(np.arange(3), 2), 2).astype(np.int64)
    uid = []
    for subject in ("S01", "S02"):
        for trial, _label in enumerate(range(3), start=1):
            for window in range(2):
                uid.append(
                    f"seed-emotion:v1:{subject}:session01:trial{trial:02d}:"
                    f"window{window:04d}"
                )
    metrics = _metrics(
        "EEGNetRef", _Classifier(), X, labels, "cpu",
        np.asarray(uid, dtype="<U96"), batch_size=4,
    )
    assert metrics["n_windows"] == 12
    assert metrics["n_trials"] == 6
    assert metrics["n_subjects"] == 2
    assert set(metrics["subject_level"]) == {"S01", "S02"}
    assert all(
        entry["n_trials"] == 3
        for entry in metrics["subject_level"].values()
    )
