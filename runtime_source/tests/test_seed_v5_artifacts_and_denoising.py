import numpy as np
import pytest
import torch

import denoisers.inference as denoiser_inference
import run_seed_emotion_v5 as seed_v5
from protocols.experiment_v3 import _fit_classifier


def test_seed_v5_prediction_artifact_round_trip(tmp_path, monkeypatch):
    y = np.asarray([0, 0, 1, 1], dtype=np.int64)
    uid = np.asarray([
        "seed-emotion:v1:S01:session01:trial01:window0000",
        "seed-emotion:v1:S01:session01:trial01:window0001",
        "seed-emotion:v1:S02:session01:trial02:window0000",
        "seed-emotion:v1:S02:session01:trial02:window0001",
    ])
    X = np.zeros((4, 2, 8), dtype=np.float32)
    proba = np.asarray([
        [0.8, 0.2],
        [0.7, 0.3],
        [0.1, 0.9],
        [0.4, 0.6],
    ], dtype=np.float32)
    pred = proba.argmax(axis=1)
    calls = {"n": 0}

    def fake_predict_once(*args, **kwargs):
        calls["n"] += 1
        return pred, proba

    monkeypatch.setattr(seed_v5, "_predict_once", fake_predict_once)
    metrics, artifact = seed_v5._evaluate_with_predictions(
        output_dir=tmp_path,
        evaluation_key="clean/EEGNetRef/frozen_clean",
        classifier_name="EEGNetRef",
        classifier=object(),
        X=X,
        y=y,
        uid=uid,
        input_sha256=seed_v5.sha256_array(X),
        label_sha256=seed_v5.sha256_array(y),
        uid_sha256=seed_v5.sha256_array(uid),
        device="cpu",
        batch_size=2,
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["trial_level"]["accuracy"] == 1.0
    assert calls["n"] == 1

    manifest = seed_v5._read_json(tmp_path / artifact["manifest_path"])
    assert set(manifest["arrays"]) == {
        "window_uid", "window_y_true", "window_y_pred", "window_probability",
        "trial_uid", "trial_y_true", "trial_y_pred", "trial_probability",
    }

    cached_metrics, cached_artifact = seed_v5._evaluate_with_predictions(
        output_dir=tmp_path,
        evaluation_key="clean/EEGNetRef/frozen_clean",
        classifier_name="EEGNetRef",
        classifier=object(),
        X=X,
        y=y,
        uid=uid,
        input_sha256=seed_v5.sha256_array(X),
        label_sha256=seed_v5.sha256_array(y),
        uid_sha256=seed_v5.sha256_array(uid),
        device="cpu",
        batch_size=2,
    )
    assert cached_metrics == metrics
    assert cached_artifact == artifact
    assert calls["n"] == 1


def test_seed_v5_utility_summary_uses_task_metrics_only():
    clean = {"accuracy": 0.9, "balanced_accuracy": 0.8, "n_windows": 100}
    noisy = {"accuracy": 0.5, "balanced_accuracy": 0.4, "n_windows": 100}
    denoised = {"accuracy": 0.7, "balanced_accuracy": 0.6, "n_windows": 100}
    utility = seed_v5._utility_summary(clean, noisy, denoised)
    assert utility["window_level"]["TUG"]["accuracy"] == pytest.approx(0.2)
    assert utility["window_level"]["CGR"]["accuracy"] == pytest.approx(0.5)
    assert "n_windows" not in utility["window_level"]["TUG"]


def test_fit_classifier_does_not_swallow_internal_typeerror():
    class BrokenValidationClassifier:
        def fit(self, X, y, X_val=None, y_val=None, verbose=False):
            raise TypeError("internal model bug")

    with pytest.raises(TypeError, match="internal model bug"):
        _fit_classifier(
            BrokenValidationClassifier(),
            np.zeros((2, 1, 4)),
            np.asarray([0, 1]),
            np.zeros((1, 1, 4)),
            np.asarray([0]),
        )


def test_fit_classifier_falls_back_only_for_train_only_signature():
    class TrainOnlyClassifier:
        def __init__(self):
            self.called = False

        def fit(self, X, y):
            self.called = True

    classifier = TrainOnlyClassifier()
    _fit_classifier(
        classifier,
        np.zeros((2, 1, 4)),
        np.asarray([0, 1]),
        np.zeros((1, 1, 4)),
        np.asarray([0]),
    )
    assert classifier.called


def test_denoise_multichannel_batches_channels_once(monkeypatch):
    calls = []

    class FakeFlatModel:
        def __call__(self, x):
            calls.append(tuple(x.shape))
            return x + 1.0

    monkeypatch.setattr(
        denoiser_inference,
        "get_denoiser",
        lambda model_name, noise_type, device: FakeFlatModel(),
    )
    x = torch.arange(2 * 3 * 512, dtype=torch.float32).reshape(2, 3, 512)
    out = denoiser_inference.denoise_multichannel(
        x, "FCNN", "EOG", torch.device("cpu"),
    )
    assert calls == [(6, 512)]
    torch.testing.assert_close(out, x + 1.0)
