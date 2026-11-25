"""BandRouteNet (BRAANetV2) adaptive band-routing EEG denoiser plugin for MTB-EEG.

Faithful self-contained PyTorch port of the official BandRouteNet (BRAANetV2)
architecture from ``Analytics-Everywhere-Lab/TriX-EEG`` (Lam et al., arXiv:2604.24428 /
arXiv:2611.21781) wrapped under MTB-EEG's ``BaseDenoiser`` interface for head-to-head
cross-subject and cross-dataset benchmarking alongside multi-channel ``DenoFlow``.

Architecture highlights (verbatim from official ``model.py`` & ``modules/``):
  - ``FFTBandDecomposition``: exact spectral sub-band decomposition into K=6 EEG bands.
  - ``FullBandConditioner``: 1D Inception encoder + BiGRU temporal block producing FiLM
    modulation ``(gamma, beta)`` for band latents and a gated full-band residual
    ``alpha_t * df``.
  - ``ArtifactRoutingGateV2``: local depthwise-conv + global GAP-MLP dynamic routing
    gate ``zk = ek + gk * (fk - ek)`` per band.
  - ``CrossBandFusionV2``: dual-path within-band BiGRU + cross-band MultiheadAttention.
  - Strictly channel-independent (``[B, C, T] -> [B*C, 1, T]``), matching TriX-EEG.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.base import BaseDenoiser
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass, overlap_add_multichannel


def default_band_defs_for_fs(fs: float) -> Tuple[Tuple[float, float], ...]:
    """Return K=6 physiological band boundaries valid for sampling frequency ``fs``."""
    nyq = float(fs) / 2.0
    if nyq > 85.0:
        # Verbatim TriX-EEG / BRAANetV2Config default_band_defs (256 Hz -> nyq=128 Hz)
        return (
            (0.5, 4.0),
            (4.0, 8.0),
            (8.0, 12.0),
            (12.0, 30.0),
            (30.0, 80.0),
            (80.0, nyq),
        )
    if nyq > 48.0:
        # 128 Hz (DEAP, nyq=64 Hz): 6 non-empty physiological bands covering [0.5, nyq]
        return (
            (0.5, 4.0),
            (4.0, 8.0),
            (8.0, 12.0),
            (12.0, 30.0),
            (30.0, 45.0),
            (45.0, nyq),
        )
    # 100 Hz fallback (nyq=50 Hz)
    return (
        (0.5, 4.0),
        (4.0, 8.0),
        (8.0, 12.0),
        (12.0, 20.0),
        (20.0, 35.0),
        (35.0, nyq),
    )


@dataclasses.dataclass
class BandRouteNetConfig:
    """Configuration mirroring official ``BRAANetV2Config``."""

    fs: float = 256.0
    signal_length: int = 512
    band_defs: Optional[Tuple[Tuple[float, float], ...]] = None

    base_channels: int = 32
    latent_channels: int = 64
    routing_hidden: int = 64

    num_encoder_blocks: int = 2
    num_decoder_blocks: int = 2
    num_denoiser_blocks: int = 2
    fullband_num_blocks: int = 2
    num_fusion_layers: int = 1
    num_fusion_heads: int = 4
    fusion_ff_mult: int = 2

    dropout: float = 0.1

    encoder_type: str = "inception"  # "residual" | "inception"
    decoder_type: str = "inception"  # "residual" | "inception"
    temporal_model_type: str = "gru"  # "tcn" | "gru"

    use_fullband_branch: bool = True
    use_fullband_conditioning: bool = True
    use_artifact_routing: bool = True
    use_cross_band_fusion: bool = True
    use_band_embedding: bool = True

    # Official BRAALossV2 default weights (pure time-domain MSE by default)
    lambda_time: float = 1.0
    lambda_diff: float = 0.0
    lambda_spec: float = 0.0
    lambda_logspec: float = 0.0
    lambda_band: float = 0.0
    lambda_cbc: float = 0.0
    lambda_ratio: float = 0.0
    lambda_cov: float = 0.0
    lambda_route: float = 0.0
    lambda_route_tv: float = 0.0
    lambda_route_entropy: float = 0.0
    route_target_mean: float = 0.30
    lambda_alpha: float = 0.0
    lambda_alpha_smooth: float = 0.0
    lambda_alpha_sparse: float = 0.0
    lambda_fullband_res: float = 0.0
    eps: float = 1e-8

    def resolved_band_defs(self) -> Tuple[Tuple[float, float], ...]:
        if self.band_defs is not None:
            return tuple((float(lo), float(hi)) for lo, hi in self.band_defs)
        return default_band_defs_for_fs(self.fs)


# ==============================================================================
# Core Building Blocks (verbatim from TriX-EEG modules/)
# ==============================================================================


class FFTBandDecomposition(nn.Module):
    def __init__(
        self,
        fs: float,
        signal_length: int,
        band_defs: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> None:
        super().__init__()
        self.fs = float(fs)
        self.signal_length = int(signal_length)
        self.band_defs = (
            tuple((float(lo), float(hi)) for lo, hi in band_defs)
            if band_defs is not None
            else default_band_defs_for_fs(self.fs)
        )
        self.num_bands = len(self.band_defs)

        freqs = torch.fft.rfftfreq(self.signal_length, d=1.0 / self.fs)
        nyq = self.fs / 2.0
        masks = []
        for low, high in self.band_defs:
            high_eff = min(high, nyq)
            if math.isclose(high_eff, nyq):
                mask = (freqs >= low) & (freqs <= high_eff)
            else:
                mask = (freqs >= low) & (freqs < high_eff)
            masks.append(mask.float())
        self.register_buffer("freq_masks", torch.stack(masks, dim=0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3 or x.size(1) != 1:
            raise ValueError(f"Expected [B, 1, T], got {tuple(x.shape)}")
        t = x.size(-1)
        if t != self.signal_length:
            raise ValueError(f"Expected signal_length={self.signal_length}, got T={t}")
        x_fft = torch.fft.rfft(x.squeeze(1).float(), dim=-1)
        xk = x_fft.unsqueeze(1) * self.freq_masks.unsqueeze(0).to(x_fft.dtype)
        bands = torch.fft.irfft(xk, n=t, dim=-1)
        return bands.to(x.dtype)


class ConvNormAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, dilation: int = 1, groups: int = 1) -> None:
        super().__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, groups=groups)
        self.norm = nn.GroupNorm(num_groups=1, num_channels=out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class ResidualDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1, dropout: float = 0.1) -> None:
        super().__init__()
        self.block = nn.Sequential(
            ConvNormAct(channels, channels, kernel_size=3, dilation=dilation),
            nn.Dropout(dropout),
            ConvNormAct(channels, channels, kernel_size=3, dilation=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bottleneck_ch: Optional[int] = None) -> None:
        super().__init__()
        mid = bottleneck_ch or max(out_ch // 4, 8)
        self.pre = nn.Conv1d(in_ch, mid, kernel_size=1)
        branch_out = out_ch // 4
        self.b1 = ConvNormAct(mid, branch_out, kernel_size=3)
        self.b2 = ConvNormAct(mid, branch_out, kernel_size=5)
        self.b3 = ConvNormAct(mid, branch_out, kernel_size=7)
        self.b4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            ConvNormAct(in_ch, branch_out, kernel_size=1),
        )
        self.post = ConvNormAct(branch_out * 4, out_ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xp = self.pre(x)
        y = torch.cat([self.b1(xp), self.b2(xp), self.b3(xp), self.b4(x)], dim=1)
        return self.post(y)


class TemporalTCNBlock(nn.Module):
    def __init__(self, channels: int, num_blocks: int, dropout: float = 0.1) -> None:
        super().__init__()
        dilations = [1, 2, 4, 8]
        self.net = nn.Sequential(
            *[ResidualDilatedBlock(channels, dilation=dilations[i % len(dilations)], dropout=dropout) for i in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalGRUBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.gru = nn.GRU(input_size=channels, hidden_size=channels // 2, batch_first=True, bidirectional=True)
        self.proj = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x).transpose(1, 2)
        h, _ = self.gru(h)
        h = self.proj(h.transpose(1, 2))
        return x + h


class ResidualEncoder1D(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = [ConvNormAct(in_ch, hidden_ch, kernel_size=5)]
        dilations = [1, 2, 4, 8]
        for i in range(num_blocks):
            layers.append(ResidualDilatedBlock(hidden_ch, dilation=dilations[i % len(dilations)], dropout=dropout))
        layers.append(nn.Conv1d(hidden_ch, out_ch, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ResidualDecoder1D(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = [ConvNormAct(in_ch, hidden_ch, kernel_size=3)]
        dilations = [1, 2, 4, 8]
        for i in range(num_blocks):
            layers.append(ResidualDilatedBlock(hidden_ch, dilation=dilations[i % len(dilations)], dropout=dropout))
        layers.append(nn.Conv1d(hidden_ch, out_ch, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InceptionEncoder1D(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = [ConvNormAct(in_ch, hidden_ch, kernel_size=5)]
        for _ in range(num_blocks):
            layers += [InceptionBlock1D(hidden_ch, hidden_ch), nn.Dropout(dropout)]
        layers.append(nn.Conv1d(hidden_ch, out_ch, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class InceptionDecoder1D(nn.Module):
    def __init__(self, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> None:
        super().__init__()
        layers: List[nn.Module] = [ConvNormAct(in_ch, hidden_ch, kernel_size=3)]
        for _ in range(num_blocks):
            layers += [InceptionBlock1D(hidden_ch, hidden_ch), nn.Dropout(dropout)]
        layers.append(nn.Conv1d(hidden_ch, out_ch, kernel_size=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_encoder(kind: str, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> nn.Module:
    if kind == "residual":
        return ResidualEncoder1D(in_ch, hidden_ch, out_ch, num_blocks, dropout)
    if kind == "inception":
        return InceptionEncoder1D(in_ch, hidden_ch, out_ch, num_blocks, dropout)
    raise ValueError(f"Unsupported encoder_type: {kind}")


def _make_decoder(kind: str, in_ch: int, hidden_ch: int, out_ch: int, num_blocks: int, dropout: float) -> nn.Module:
    if kind == "residual":
        return ResidualDecoder1D(in_ch, hidden_ch, out_ch, num_blocks, dropout)
    if kind == "inception":
        return InceptionDecoder1D(in_ch, hidden_ch, out_ch, num_blocks, dropout)
    raise ValueError(f"Unsupported decoder_type: {kind}")


def _make_temporal(kind: str, channels: int, num_blocks: int, dropout: float) -> nn.Module:
    if kind == "tcn":
        return TemporalTCNBlock(channels, num_blocks=num_blocks, dropout=dropout)
    if kind == "gru":
        return TemporalGRUBlock(channels)
    raise ValueError(f"Unsupported temporal_model_type: {kind}")


class ArtifactRoutingGateV2(nn.Module):
    def __init__(self, channels: int, hidden: int, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.local_dw = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=padding, groups=channels)
        self.local_pw = nn.Conv1d(channels, channels, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.global_mlp = nn.Sequential(
            nn.Conv1d(channels, hidden, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden, channels, kernel_size=1),
        )
        self.out = nn.Sequential(nn.Conv1d(channels, channels, kernel_size=1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_ctx = self.local_pw(self.local_dw(x))
        global_ctx = self.global_mlp(self.global_pool(x))
        return self.out(local_ctx + global_ctx)


class RoutedDenoiserBlockV2(nn.Module):
    def __init__(self, channels: int, num_blocks: int, temporal_model_type: str, dropout: float) -> None:
        super().__init__()
        self.pre = ConvNormAct(channels, channels, kernel_size=3)
        self.temporal = _make_temporal(temporal_model_type, channels, num_blocks, dropout)
        self.post = ConvNormAct(channels, channels, kernel_size=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.post(self.temporal(self.pre(x)))


class FullBandConditioner(nn.Module):
    def __init__(self, cfg: BandRouteNetConfig) -> None:
        super().__init__()
        self.encoder = _make_encoder(
            cfg.encoder_type, 1, cfg.base_channels, cfg.latent_channels, cfg.fullband_num_blocks, cfg.dropout
        )
        self.temporal = _make_temporal(
            cfg.temporal_model_type, cfg.latent_channels, max(2, cfg.fullband_num_blocks // 2), cfg.dropout
        )
        self.decoder = _make_decoder(
            cfg.decoder_type, cfg.latent_channels, cfg.base_channels, 1, cfg.fullband_num_blocks, cfg.dropout
        )
        self.alpha_head = nn.Sequential(
            ConvNormAct(cfg.latent_channels, cfg.latent_channels, kernel_size=3),
            nn.Conv1d(cfg.latent_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.cond_proj = nn.Conv1d(cfg.latent_channels, 2 * cfg.latent_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        zf = self.temporal(self.encoder(x))
        df = self.decoder(zf)
        alpha_t = self.alpha_head(zf)
        gamma, beta = torch.chunk(self.cond_proj(zf), chunks=2, dim=1)
        return {"zf": zf, "df": df, "alpha_t": alpha_t, "gamma": gamma, "beta": beta}


class _TemporalMixer(nn.Module):
    def __init__(self, channels: int, temporal_model_type: str, dropout: float) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(1, channels)
        self.temporal = _make_temporal(temporal_model_type, channels, num_blocks=2, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.temporal(self.norm(x))


class _BandMixer(nn.Module):
    def __init__(self, channels: int, num_heads: int, ff_mult: int = 2) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        hidden = channels * ff_mult
        self.ff = nn.Sequential(nn.Linear(channels, hidden), nn.GELU(), nn.Linear(hidden, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, c, t = x.shape
        xt = x.permute(0, 3, 1, 2).contiguous().view(b * t, k, c)
        h = self.norm1(xt)
        if h.size(0) <= 56000:
            attn_out, _ = self.attn(h, h, h, need_weights=False)
        else:
            chunks = [self.attn(h[s : s + 56000], h[s : s + 56000], h[s : s + 56000], need_weights=False)[0] for s in range(0, h.size(0), 56000)]
            attn_out = torch.cat(chunks, dim=0)
        xt = xt + attn_out
        xt = xt + self.ff(self.norm2(xt))
        return xt.view(b, t, k, c).permute(0, 2, 3, 1).contiguous()


class _DualPathFusionLayer(nn.Module):
    def __init__(self, channels: int, num_heads: int, ff_mult: int, temporal_model_type: str, dropout: float) -> None:
        super().__init__()
        self.temporal_mixer = _TemporalMixer(channels, temporal_model_type, dropout)
        self.band_mixer = _BandMixer(channels, num_heads=num_heads, ff_mult=ff_mult)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, k, c, t = x.shape
        xt = self.temporal_mixer(x.view(b * k, c, t)).view(b, k, c, t)
        return self.band_mixer(xt)


class CrossBandFusionV2(nn.Module):
    def __init__(
        self,
        channels: int,
        num_heads: int,
        num_layers: int,
        ff_mult: int,
        temporal_model_type: str,
        dropout: float,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [_DualPathFusionLayer(channels, num_heads, ff_mult, temporal_model_type, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class BandRouteNet(nn.Module):
    """Official BandRouteNet (BRAANetV2) adaptive band-routing EEG denoiser."""

    def __init__(self, cfg: Optional[BandRouteNetConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else BandRouteNetConfig()
        band_defs = self.cfg.resolved_band_defs()
        self.band_decomp = FFTBandDecomposition(self.cfg.fs, self.cfg.signal_length, band_defs)
        self.num_bands = len(band_defs)

        self.band_encoder = _make_encoder(
            self.cfg.encoder_type, 1, self.cfg.base_channels, self.cfg.latent_channels, self.cfg.num_encoder_blocks, self.cfg.dropout
        )
        self.band_decoder = _make_decoder(
            self.cfg.decoder_type, self.cfg.latent_channels, self.cfg.base_channels, 1, self.cfg.num_decoder_blocks, self.cfg.dropout
        )

        self.use_band_embedding = self.cfg.use_band_embedding
        if self.use_band_embedding:
            self.band_embed = nn.Parameter(torch.randn(self.num_bands, self.cfg.latent_channels, 1) * 0.02)
        else:
            self.register_parameter("band_embed", None)

        self.use_artifact_routing = self.cfg.use_artifact_routing
        if self.use_artifact_routing:
            self.routing_gate = ArtifactRoutingGateV2(
                channels=self.cfg.latent_channels, hidden=self.cfg.routing_hidden, kernel_size=7
            )
        else:
            self.routing_gate = None

        self.band_denoiser = RoutedDenoiserBlockV2(
            channels=self.cfg.latent_channels,
            num_blocks=self.cfg.num_denoiser_blocks,
            temporal_model_type=self.cfg.temporal_model_type,
            dropout=self.cfg.dropout,
        )

        self.use_cross_band_fusion = self.cfg.use_cross_band_fusion
        if self.use_cross_band_fusion:
            self.cross_band_fusion = CrossBandFusionV2(
                channels=self.cfg.latent_channels,
                num_heads=self.cfg.num_fusion_heads,
                num_layers=self.cfg.num_fusion_layers,
                ff_mult=self.cfg.fusion_ff_mult,
                temporal_model_type=self.cfg.temporal_model_type,
                dropout=self.cfg.dropout,
            )
        else:
            self.cross_band_fusion = nn.Identity()

        self.use_fullband_branch = self.cfg.use_fullband_branch
        self.use_fullband_conditioning = self.cfg.use_fullband_conditioning
        self.fullband = FullBandConditioner(self.cfg) if self.use_fullband_branch else None

    @staticmethod
    def condition_band_latent(z: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        return z * (1.0 + torch.tanh(gamma)) + beta

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        if x.dim() != 3:
            raise ValueError(f"Expected [B, C, T], got {tuple(x.shape)}")
        b, input_channels, t = x.shape
        if t != self.cfg.signal_length:
            raise ValueError(f"Expected T={self.cfg.signal_length}, got {t}")

        # Channel-independent processing verbatim from TriX-EEG model.py line 96
        x_flat = x.reshape(b * input_channels, 1, t)
        x_bands = self.band_decomp(x_flat)  # [B*C, K, T]

        if self.fullband is not None:
            full_out = self.fullband(x_flat)
            zf, df, alpha_t, gamma, beta = (
                full_out["zf"],
                full_out["df"],
                full_out["alpha_t"],
                full_out["gamma"],
                full_out["beta"],
            )
        else:
            zf = df = alpha_t = gamma = beta = None

        band_latents: List[torch.Tensor] = []
        routing_gates: List[torch.Tensor] = []
        for k in range(self.num_bands):
            ek = self.band_encoder(x_bands[:, k : k + 1, :])
            if self.band_embed is not None:
                ek = ek + self.band_embed[k : k + 1]
            if self.fullband is not None and self.use_fullband_conditioning and gamma is not None and beta is not None:
                ek = self.condition_band_latent(ek, gamma, beta)
            fk = self.band_denoiser(ek)
            if self.routing_gate is not None:
                gk = self.routing_gate(ek)
                zk = ek + gk * (fk - ek)
            else:
                gk = torch.ones_like(ek)
                zk = fk
            band_latents.append(zk)
            routing_gates.append(gk)

        z = self.cross_band_fusion(torch.stack(band_latents, dim=1))
        rg = torch.stack(routing_gates, dim=1)

        y_hat_bands = torch.cat([self.band_decoder(z[:, k, :, :]) for k in range(self.num_bands)], dim=1)
        y_hat_band = y_hat_bands.sum(dim=1, keepdim=True)
        y_hat = y_hat_band + alpha_t * df if (self.fullband is not None and alpha_t is not None and df is not None) else y_hat_band

        def _restore(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            if tensor is None:
                return None
            if tensor.dim() == 3 and tensor.size(1) == 1:
                return tensor.reshape(b, input_channels, tensor.size(-1))
            if tensor.dim() in (3, 4):
                return tensor.reshape(b, input_channels, *tensor.shape[1:])
            return tensor

        y_hat = y_hat.reshape(b, input_channels, t)
        y_hat_band = y_hat_band.reshape(b, input_channels, t)
        if input_channels > 1:
            y_hat_bands = y_hat_bands.reshape(b, input_channels, self.num_bands, t)
            x_bands = x_bands.reshape(b, input_channels, self.num_bands, t)
            rg = rg.reshape(b, input_channels, self.num_bands, *rg.shape[2:])

        return {
            "y_hat": y_hat,
            "y_hat_band": y_hat_band,
            "y_hat_bands": y_hat_bands,
            "x_bands": x_bands,
            "routing_gates": rg,
            "alpha_t": _restore(alpha_t),
            "zf": _restore(zf),
            "df": _restore(df),
        }


class BandRouteLoss(nn.Module):
    """Official BRAALossV2 (defaults to pure time-domain MSE matching TriX-EEG)."""

    def __init__(self, cfg: BandRouteNetConfig, band_decomp: FFTBandDecomposition) -> None:
        super().__init__()
        self.cfg = cfg
        self.band_decomp = band_decomp

    def forward(self, model_out: Dict[str, Optional[torch.Tensor]], y: torch.Tensor) -> Dict[str, torch.Tensor]:
        y_hat = model_out["y_hat"]
        assert y_hat is not None
        l_time = F.mse_loss(y_hat, y)
        if self.cfg.lambda_diff > 0.0:
            l_time = self.cfg.lambda_time * l_time + self.cfg.lambda_diff * F.l1_loss(
                y_hat[..., 1:] - y_hat[..., :-1], y[..., 1:] - y[..., :-1]
            )
        else:
            l_time = self.cfg.lambda_time * l_time

        total = self.cfg.lambda_time * l_time
        if self.cfg.lambda_band > 0.0:
            y_hat_bands = model_out["y_hat_bands"]
            assert y_hat_bands is not None
            yb = y_hat_bands.reshape(-1, y_hat_bands.size(-2), y_hat_bands.size(-1)) if y_hat_bands.dim() == 4 else y_hat_bands
            yt = y.reshape(-1, 1, y.size(-1)) if (y.dim() == 3 and y.size(1) != 1) else y
            total = total + self.cfg.lambda_band * F.l1_loss(yb, self.band_decomp(yt))

        return {"loss": total, "loss_time": l_time}


BRAANetV2 = BandRouteNet
BRAANetV2Config = BandRouteNetConfig
BRAALossV2 = BandRouteLoss


class BandRouteNetDenoiser(BaseDenoiser):
    """MTB-EEG ``BaseDenoiser`` plugin wrapping ``BandRouteNet`` with overlap-add."""

    mode = "blind"
    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model: BandRouteNet,
        *,
        name: str = "BandRouteNet",
        device: str = "cpu",
        window_size: Optional[int] = None,
        hop_size: Optional[int] = None,
        norm_mode: str = "per_channel",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        chunk_1d: int = 192,
    ) -> None:
        self.name = str(name)
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.window_size = int(window_size or model.cfg.signal_length)
        self.hop_size = int(hop_size or max(1, self.window_size // 2))
        self.norm_mode = str(norm_mode)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.passband_order = int(passband_order)
        self.chunk_1d = int(chunk_1d)

    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    @torch.no_grad()
    def _denoise_windows(self, windows_np: np.ndarray) -> np.ndarray:
        # windows_np: [B, C, W] -> flatten channels and run chunked 1D inference.
        # _BandMixer slices its own (B*T) attention dimension internally at 56,000.
        b, c, w = windows_np.shape
        flat = windows_np.reshape(b * c, 1, w)
        out = np.empty_like(flat, dtype=np.float32)
        safe_chunk = max(1, min(self.chunk_1d, 655360 // max(1, w)))
        self.model.eval()
        for start in range(0, len(flat), safe_chunk):
            end = min(len(flat), start + safe_chunk)
            inp = torch.from_numpy(np.ascontiguousarray(flat[start:end])).to(self.device, dtype=torch.float32)
            pred = self.model(inp)["y_hat"]
            assert pred is not None
            out[start:end] = pred.detach().cpu().numpy().astype(np.float32)
        return out.reshape(b, c, w)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, channel_names, task
        arr = np.asarray(x, dtype=np.float32)
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr,
                sfreq=float(sfreq),
                low_hz=self.passband_hz[0],
                high_hz=self.passband_hz[1],
                order=self.passband_order,
            )
        return overlap_add_multichannel(
            arr,
            self._denoise_windows,
            window_size=self.window_size,
            hop_size=self.hop_size,
            norm_mode=self.norm_mode,
            batch_windows=max(1, self.chunk_1d // max(1, arr.shape[1])),
        )

    def save_checkpoint(self, path: Union[str, Path], extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = dataclasses.asdict(self.model.cfg)
        cfg_dict["band_defs"] = [list(b) for b in self.model.cfg.resolved_band_defs()]
        payload: Dict[str, Any] = {
            "schema_version": "mtb-eeg-bandroutenet-v1",
            "name": self.name,
            "model_config": cfg_dict,
            "wrapper_config": {
                "window_size": self.window_size,
                "hop_size": self.hop_size,
                "norm_mode": self.norm_mode,
                "passband_hz": list(self.passband_hz) if self.passband_hz is not None else None,
                "passband_order": self.passband_order,
            },
            "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
            "extra_meta": extra_meta or {},
        }
        tmp = dest.with_suffix(dest.suffix + ".tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)
        return dest

    @classmethod
    def from_checkpoint(
        cls,
        path: Union[str, Path],
        *,
        device: str = "cpu",
        name: Optional[str] = None,
        chunk_1d: int = 192,
    ) -> "BandRouteNetDenoiser":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        mc = dict(ckpt["model_config"])
        if mc.get("band_defs") is not None:
            mc["band_defs"] = tuple((float(lo), float(hi)) for lo, hi in mc["band_defs"])
        cfg = BandRouteNetConfig(**mc)
        model = BandRouteNet(cfg)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        wc = ckpt.get("wrapper_config", {})
        pb = wc.get("passband_hz")
        return cls(
            model,
            name=name or ckpt.get("name", "BandRouteNet"),
            device=device,
            window_size=wc.get("window_size", cfg.signal_length),
            hop_size=wc.get("hop_size", cfg.signal_length // 2),
            norm_mode=wc.get("norm_mode", "per_channel"),
            passband_hz=(float(pb[0]), float(pb[1])) if pb is not None else None,
            passband_order=int(wc.get("passband_order", 4)),
            chunk_1d=chunk_1d,
        )
