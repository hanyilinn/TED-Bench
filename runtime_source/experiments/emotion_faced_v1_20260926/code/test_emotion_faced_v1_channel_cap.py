#!/usr/bin/env python3
"""Technical unit checks for fold-fitted FACED channel capping."""
import numpy as np

from run_emotion_faced_v1_decoder_pilot import norm
from run_emotion_faced_v1_channel_cap_dev import fit_channel_gains, transform


def main() -> None:
    rng = np.random.default_rng(20260928)
    train = rng.normal(size=(3, 8, 30, 512)).astype(np.float32)
    train[:, :, 0] *= 8.0
    rms, median, gains = fit_channel_gains(train)
    assert rms.shape == gains.shape == (30,)
    assert 0 < gains[0] < 1 and np.all(gains[1:] == 1.0)
    assert np.allclose(gains, np.minimum(1.0, 2 * median / rms), atol=1e-7)
    capped = train * gains.reshape(1, 1, 30, 1)
    capped_rms = np.sqrt(np.mean(capped.astype(np.float64) ** 2, axis=(0, 1, 3)))
    assert capped_rms.max() <= 2 * median + 1e-5
    assert np.allclose(transform(train, gains), norm(capped), atol=0, rtol=0)
    test = rng.normal(size=(1, 8, 30, 512)).astype(np.float32) * 100
    test[:, :, 0] *= 30
    held_out = transform(test, gains)
    assert np.isfinite(held_out).all()
    assert np.array_equal(gains, fit_channel_gains(train)[2])
    uncapped = rng.normal(size=(2, 8, 30, 512)).astype(np.float32)
    assert np.array_equal(transform(uncapped, np.ones(30, dtype=np.float32)), norm(uncapped))
    print("PASS: train-only gains, 2x median cap, no amplification, original-z parity")


if __name__ == "__main__":
    main()
