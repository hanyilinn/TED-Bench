"""Contract tests for the SEED raw-waveform loader."""
import numpy as np

from tasks.seed_emotion.loader import SeedEmotionLoader


def test_seed_subject_contract() -> None:
    loader = SeedEmotionLoader()
    assert loader.list_subjects() == [f"S{index:02d}" for index in range(1, 16)]
    X, y, uid, sources = loader.load_subject_256hz_windows(
        "S01", max_windows_per_trial=2,
    )
    assert X.shape == (90, 62, 1024)
    assert X.dtype == np.float32
    assert y.dtype == np.int64
    assert set(y.tolist()) == {0, 1, 2}
    assert len(uid) == len(set(uid.tolist())) == 90
    assert all(value.startswith("seed-emotion:v1:S01:") for value in uid)
    assert len(sources) == 3
    assert [entry["n_windows"] for entry in sources] == [30, 30, 30]
    assert np.isfinite(X).all()
    # Values are volts, not the source files' microvolt-scale numbers.
    assert float(np.quantile(np.abs(X), 0.999)) < 0.05
