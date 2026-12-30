"""Run with ted-bench evaluate --plugin examples/evaluate_custom_denoiser.py:MyCustomDenoiser."""

import numpy as np
from mtb_eeg import BaseDenoiser


class MyCustomDenoiser(BaseDenoiser):
    """Toy linear shrinkage. Replace __init__ and denoise with your own network."""

    name = "MyCustomDenoiser"
    mode = "blind"

    def __init__(self):
        self.scale = 0.85

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        return (self.scale * x).astype(np.float32)

    def count_parameters(self):
        return 1

    def fit(self, train_noisy, train_clean, sfreq):
        """Optional Track 2 hook, called once per disjoint training partition."""
        denominator = float(np.sum(train_noisy**2, dtype=np.float64))
        self.scale = float(np.sum(train_noisy * train_clean, dtype=np.float64)) / max(
            denominator, 1e-12
        )
