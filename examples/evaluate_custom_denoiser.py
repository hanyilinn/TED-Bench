"""Minimal 25-line example: plug your own EEG denoising model into MTB-EEG."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.signal import butter, sosfiltfilt

from mtb_eeg import BaseDenoiser, IdentityDenoiser, WaveletBayesDenoiser, evaluate
from mtb_eeg.reporting import render_markdown_leaderboard
from mtb_eeg.tasks.synthetic import SyntheticTaskAdapter


class MyCustomDenoiser(BaseDenoiser):
    """Replace `denoise()` with your PyTorch / signal-processing model."""

    name = "MyCustomDenoiser"
    mode = "blind"            # "blind" (recommended) or "oracle_artifact"
    spatial = "single_channel"  # or "multi_channel"
    causal = False

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, channel_names, task
        nyq = 0.5 * sfreq
        sos = butter(4, [1.0 / nyq, min(40.0, nyq * 0.95) / nyq], btype="band", output="sos")
        return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


if __name__ == "__main__":
    report = evaluate(
        denoisers=[IdentityDenoiser(), WaveletBayesDenoiser(), MyCustomDenoiser()],
        adapters=[SyntheticTaskAdapter("mi", n_subjects=3), SyntheticTaskAdapter("ssvep", n_subjects=3)],
        output_dir=Path("runs/example_custom"),
        bootstrap_resamples=500,
    )
    print(render_markdown_leaderboard(report["summary"]))
