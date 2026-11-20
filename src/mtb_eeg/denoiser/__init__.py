"""Denoiser plugin API and built-in classical / neural baselines."""
from __future__ import annotations

from mtb_eeg.denoiser.base import (
    BaseDenoiser,
    FunctionDenoiser,
    ResidualBlendDenoiser,
    overlap_add_1d,
    restore_amplitude,
    standardize_per_channel,
)
from mtb_eeg.denoiser.classical import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    IdentityDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.denoiser.neural import NEURAL_ARCHITECTURES, NeuralDenoiser

__all__ = [
    "BaseDenoiser",
    "FunctionDenoiser",
    "ResidualBlendDenoiser",
    "overlap_add_1d",
    "standardize_per_channel",
    "restore_amplitude",
    "IdentityDenoiser",
    "BandpassNotchDenoiser",
    "WaveletBayesDenoiser",
    "ASRDenoiser",
    "ICAICLabelDenoiser",
    "NeuralDenoiser",
    "NEURAL_ARCHITECTURES",
]
