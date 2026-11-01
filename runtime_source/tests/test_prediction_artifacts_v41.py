import numpy as np

from run_benchmark_v41 import _evaluate_with_predictions
from utils.prepared_cache_v4 import sha256_array


class _FakeLDA:
    def predict(self, X):
        return (X[:, 0] > 0).astype(np.int64)

    def predict_proba(self, X):
        positive = np.where(X[:, 0] > 0, 0.8, 0.2)
        return np.column_stack([1.0 - positive, positive])


class _FakeCSP:
    _lda = _FakeLDA()

    def _bandpass_filter(self, X):
        return X

    def _extract_features(self, X):
        return X.mean(axis=(1, 2), keepdims=False)[:, None]


def test_trial_predictions_and_subject_metrics_are_durable(tmp_path):
    X = np.asarray([
        np.full((2, 8), -1.0), np.full((2, 8), 1.0),
        np.full((2, 8), -2.0), np.full((2, 8), 2.0),
    ], dtype=np.float32)
    y = np.asarray([0, 1, 0, 1], dtype=np.int64)
    uid = np.asarray([
        "bcic2a:v1:A01:evaluation:trial000",
        "bcic2a:v1:A01:evaluation:trial001",
        "bcic2a:v1:A02:evaluation:trial000",
        "bcic2a:v1:A02:evaluation:trial001",
    ])
    kwargs = dict(
        output_dir=tmp_path,
        evaluation_key="clean/CSP_LDA/frozen_clean",
        classifier_name="CSP_LDA",
        classifier=_FakeCSP(),
        X=X,
        y=y,
        trial_uid=uid,
        input_sha256=sha256_array(X),
        label_sha256=sha256_array(y),
        trial_uid_sha256=sha256_array(uid),
        device="cpu",
        batch_size=2,
    )
    metrics, artifact = _evaluate_with_predictions(**kwargs)
    assert metrics["balanced_accuracy"] == 1.0
    manifest_path = tmp_path / artifact["manifest_path"]
    assert manifest_path.is_file()

    cached_metrics, cached_artifact = _evaluate_with_predictions(**kwargs)
    assert cached_metrics == metrics
    assert cached_artifact == artifact

