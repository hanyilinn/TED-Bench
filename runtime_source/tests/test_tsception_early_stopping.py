import copy

import numpy as np
import torch
import torch.nn as nn

from classifiers.task_specific.tsception import TSceptionClassifier


class _TinyTSception(TSceptionClassifier):
    def __init__(self):
        super().__init__(
            n_channels=2,
            n_timepoints=4,
            n_classes=2,
            epochs=10,
            batch_size=4,
            patience=2,
            min_delta=1e-4,
            device="cpu",
        )
        self.validation_states = []

    def _build_model(self):
        return nn.Sequential(nn.Flatten(), nn.Linear(8, 2))

    def predict(self, X):
        self.validation_states.append(copy.deepcopy(self._model.state_dict()))
        prediction = np.ones(len(X), dtype=np.int64)
        if len(self.validation_states) == 1:
            prediction.fill(0)
        return prediction


class _BatchTrackingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.max_batch_size = 0

    def forward(self, X):
        self.max_batch_size = max(self.max_batch_size, int(X.shape[0]))
        score = X.flatten(1).mean(dim=1)
        return torch.stack((-score, score), dim=1)


def test_tsception_restores_best_validation_epoch_and_stops_early():
    rng = np.random.RandomState(7)
    X = rng.randn(8, 2, 4).astype(np.float32)
    y = np.asarray([0, 1] * 4, dtype=np.int64)
    X_val = rng.randn(4, 2, 4).astype(np.float32)
    y_val = np.zeros(4, dtype=np.int64)

    classifier = _TinyTSception().fit(X, y, X_val, y_val)

    assert len(classifier.validation_states) == 3
    assert classifier.best_epoch_ == 1
    assert classifier.best_val_score_ == 1.0
    for name, value in classifier._model.state_dict().items():
        torch.testing.assert_close(value, classifier.validation_states[0][name])


def test_tsception_prediction_respects_configured_batch_size():
    classifier = TSceptionClassifier(
        n_channels=2,
        n_timepoints=4,
        n_classes=2,
        batch_size=3,
        device="cpu",
    )
    classifier._model = _BatchTrackingModel()
    X = np.arange(10 * 2 * 4, dtype=np.float32).reshape(10, 2, 4)

    prediction = classifier.predict(X)
    probability = classifier.predict_proba(X)

    assert prediction.shape == (10,)
    assert probability.shape == (10, 2)
    assert classifier._model.max_batch_size == 3
    np.testing.assert_allclose(probability.sum(axis=1), 1.0, atol=1e-6)
