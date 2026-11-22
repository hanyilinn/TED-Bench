"""MTB-EEG: Multi-Task Downstream Evaluation Benchmark for EEG Denoising Models."""
from __future__ import annotations

__version__ = "0.1.0"

from mtb_eeg.config import MTBConfig, load_protocol
from mtb_eeg.denoiser.base import BaseDenoiser, FunctionDenoiser, ResidualBlendDenoiser
from mtb_eeg.denoiser.classical import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    IdentityDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    MultiChannelFieldNet,
    RectifiedFlowDenoiser,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.denoiser.neural import NEURAL_ARCHITECTURES, NeuralDenoiser
from mtb_eeg.evaluation.runner import evaluate

__all__ = [
    "__version__",
    "MTBConfig",
    "load_protocol",
    "BaseDenoiser",
    "FunctionDenoiser",
    "ResidualBlendDenoiser",
    "IdentityDenoiser",
    "BandpassNotchDenoiser",
    "WaveletBayesDenoiser",
    "ASRDenoiser",
    "ICAICLabelDenoiser",
    "NeuralDenoiser",
    "NEURAL_ARCHITECTURES",
    "MultiChannelFieldNet",
    "RectifiedFlowDenoiser",
    "DenoFlowDenoiser",
    "frequency_balanced_complex_spectral_loss",
    "evaluate",
]
