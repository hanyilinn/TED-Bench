"""Technical tests for feature parity and teacher fold isolation; no outcome data."""

import numpy as np

from run_emotion_faced_v1_bandpower_diagnostic import EXPECTED_CHANNELS, features
from run_emotion_faced_v1_spectral_teacher_dev import spectral_matrix, out_of_fold_teacher


def main() -> None:
    rng = np.random.default_rng(20260927)
    clean = rng.normal(size=(28, 8, 30, 512)).astype(np.float32)
    old, old_names = features(clean, EXPECTED_CHANNELS)
    new, new_names = spectral_matrix(clean, EXPECTED_CHANNELS)
    assert old_names == new_names
    assert np.allclose(old, new, atol=1e-12, rtol=1e-12)
    labels = np.asarray([0, 1] * 10 + [0], dtype=np.int64)
    prob, names, folds, seed = out_of_fold_teacher(
        clean[:21], labels, EXPECTED_CHANNELS, 'V', 'sub-000', 0)
    assert names == old_names and isinstance(seed, int)
    assert prob.shape == (21, 2)
    assert np.isfinite(prob).all()
    assert np.allclose(prob.sum(axis=1), 1, atol=1e-6)
    seen = []
    for fold in folds:
        fit = set(fold['fit_local_idx'])
        target = set(fold['target_local_idx'])
        assert not fit & target
        assert fit | target == set(range(21))
        seen.extend(target)
    assert sorted(seen) == list(range(21))
    print('PASS: exact feature parity and 3-fold OOF teacher isolation')


if __name__ == '__main__':
    main()
