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
from mtb_eeg.denoiser.bandroutenet import (
    BRAALossV2,
    BRAANetV2,
    BRAANetV2Config,
    BandRouteLoss,
    BandRouteNet,
    BandRouteNetConfig,
    BandRouteNetDenoiser,
)
from mtb_eeg.denoiser.classical import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    IdentityDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    MI_COMPLEX_BANDS_HZ,
    MultiChannelFieldNet,
    RectifiedFlowDenoiser,
    SLEEP_COMPLEX_BANDS_HZ,
    SSVEP_COMPLEX_BANDS_HZ,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
    overlap_add_multichannel,
)
from mtb_eeg.denoiser.diff_adn import (
    DiffADN,
    DiffADNDenoiser,
    SeverityEstimator,
)
from mtb_eeg.denoiser.eegdfus import (
    EEGDfusBackbone,
    EEGDfusDDPM,
    EEGDfusDenoiser,
)
from mtb_eeg.denoiser.mtgnet import (
    GuidanceNetwork,
    MTGNet,
    MTGNetDenoiser,
)
from mtb_eeg.denoiser.neural import NEURAL_ARCHITECTURES, NeuralDenoiser
from mtb_eeg.denoiser.standnet import (
    PureLIFNode,
    STANDNet,
    STANDNetDenoiser,
    load_standnet_state_dict,
)
from mtb_eeg.denoiser.safegate import SafeGateDenoiser, repair_bad_channels_per_trial
from mtb_eeg.denoiser.spatial_bandflow import (
    CANONICAL_6BANDS_HZ,
    SpatialBandFlowDenoiser,
    SpatialBandFlowModel,
    SpatialBandFlowNet,
)

__all__ = [
    "BaseDenoiser",
    "FunctionDenoiser",
    "ResidualBlendDenoiser",
    "overlap_add_1d",
    "overlap_add_multichannel",
    "standardize_per_channel",
    "restore_amplitude",
    "IdentityDenoiser",
    "BandpassNotchDenoiser",
    "WaveletBayesDenoiser",
    "ASRDenoiser",
    "ICAICLabelDenoiser",
    "NeuralDenoiser",
    "NEURAL_ARCHITECTURES",
    "DiffADN",
    "DiffADNDenoiser",
    "SeverityEstimator",
    "EEGDfusBackbone",
    "EEGDfusDDPM",
    "EEGDfusDenoiser",
    "GuidanceNetwork",
    "MTGNet",
    "MTGNetDenoiser",
    "PureLIFNode",
    "STANDNet",
    "STANDNetDenoiser",
    "load_standnet_state_dict",
    "BandRouteNet",
    "BandRouteNetConfig",
    "BandRouteNetDenoiser",
    "BandRouteLoss",
    "BRAANetV2",
    "BRAANetV2Config",
    "BRAALossV2",
    "MultiChannelFieldNet",
    "RectifiedFlowDenoiser",
    "DenoFlowDenoiser",
    "frequency_balanced_complex_spectral_loss",
    "apply_zero_phase_bandpass",
    "SSVEP_COMPLEX_BANDS_HZ",
    "MI_COMPLEX_BANDS_HZ",
    "SLEEP_COMPLEX_BANDS_HZ",
    "SafeGateDenoiser",
    "repair_bad_channels_per_trial",
    "CANONICAL_6BANDS_HZ",
    "SpatialBandFlowNet",
    "SpatialBandFlowModel",
    "SpatialBandFlowDenoiser",
]
