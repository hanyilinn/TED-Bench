#!/usr/bin/env python3
"""Check training-only fitting and 30-channel normalization geometry."""
import numpy as np

from run_emotion_faced_v1_channel_fold_norm_dev import fit_channel_statistics, transform


def main() -> None:
    rng = np.random.default_rng(20260927)
    train = rng.normal(size=(3, 8, 30, 512)).astype(np.float32)
    scales = np.linspace(1.0, 6.0, 30, dtype=np.float32)
    offsets = np.linspace(-2.0, 2.0, 30, dtype=np.float32)
    train = train * scales[None, None, :, None] + offsets[None, None, :, None]
    mean, std = fit_channel_statistics(train)
    fitted = transform(train, mean, std)
    assert fitted.shape == train.shape
    assert np.max(np.abs(fitted.mean(axis=(0, 1, 3)))) < 1e-5
    assert np.max(np.abs(fitted.std(axis=(0, 1, 3)) - 1.0)) < 1e-5
    test = np.full((1, 8, 30, 512), 100.0, dtype=np.float32)
    mean_after, std_after = fit_channel_statistics(train)
    assert np.array_equal(mean, mean_after) and np.array_equal(std, std_after)
    assert np.all(np.isfinite(transform(test, mean, std)))
    print("PASS: 30-channel train-only fit, unit transformed train statistics and finite held-out transform")


if __name__ == "__main__":
    main()
