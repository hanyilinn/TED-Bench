import numpy as np
import pytest

from prepare_classical_cache_v41 import (
    _asr_transform,
    _round_robin_calibration_indices,
    _wavelet_transform,
)


class _StatefulFakeASR:
    def transform(self, X):
        offsets = np.arange(len(X), dtype=np.float64)[:, None, None]
        return X + offsets


def test_asr_calibration_is_round_robin_across_fit_subjects():
    uid = np.asarray([
        f"bcic2a:v1:{subject}:training:trial{trial:03d}"
        for subject in ("A01", "A02", "A03")
        for trial in range(10)
    ])
    selected = _round_robin_calibration_indices(
        uid, n_timepoints=1024, sfreq=256.0, target_seconds=60.0,
    )
    selected_subjects = [uid[index].split(":")[2] for index in selected]
    assert len(selected) == 15
    assert selected_subjects[:6] == ["A01", "A02", "A03"] * 2
    assert set(selected_subjects) == {"A01", "A02", "A03"}


def test_asr_calibration_rejects_too_short_reference():
    uid = np.asarray(["bcic2a:v1:A01:training:trial000"])
    with pytest.raises(ValueError, match="at least 30 seconds"):
        _round_robin_calibration_indices(
            uid, n_timepoints=1024, sfreq=256.0, target_seconds=20.0,
        )


def test_wavelet_reference_preserves_epoch_contract():
    pytest.importorskip("skimage")
    rng = np.random.RandomState(7)
    X = rng.randn(3, 2, 128).astype(np.float32)
    output = _wavelet_transform(X, workers=1)
    assert output.shape == X.shape
    assert output.dtype == np.float32
    assert np.isfinite(output).all()


def test_asr_online_state_is_reset_at_subject_boundaries():
    X = np.zeros((4, 2, 8), dtype=np.float32)
    uid = np.asarray([
        "bcic2a:v1:A01:training:trial000",
        "bcic2a:v1:A01:training:trial001",
        "bcic2a:v1:A02:training:trial000",
        "bcic2a:v1:A02:training:trial001",
    ])
    output = _asr_transform(X, _StatefulFakeASR(), uid)
    assert np.array_equal(output[:, 0, 0], [0.0, 1.0, 0.0, 1.0])
