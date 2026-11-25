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
from mtb_eeg.denoiser.safegate import SafeGateDenoiser, repair_bad_channels_per_trial
from mtb_eeg.denoiser.spatial_bandflow import (
    SpatialBandFlowDenoiser,
    SpatialBandFlowModel,
    SpatialBandFlowNet,
)
from mtb_eeg.evaluation.runner import evaluate
from mtb_eeg.stress_v2 import (
    compute_stream_mix_utility,
    make_bad_channel_mixture,
    make_burst_mixture,
)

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
    "SafeGateDenoiser",
    "repair_bad_channels_per_trial",
    "SpatialBandFlowNet",
    "SpatialBandFlowModel",
    "SpatialBandFlowDenoiser",
    "make_burst_mixture",
    "make_bad_channel_mixture",
    "compute_stream_mix_utility",
    "evaluate",
]
