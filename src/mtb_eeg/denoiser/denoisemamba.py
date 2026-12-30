"""DenoiseMamba (IEEE JBHI 2025, doi:10.1109/JBHI.2025.3573042).

Paper reconstruction with pure PyTorch blockwise structured state-space
duality. The two scan directions share a mixer within each axis. Spatial
tokens use fixed-width time patches so the scan is independent of EEG length.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F


class PureMamba2SSD(nn.Module):
    """Causal [batch, length, d_model] mixer with one scalar decay per head."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        n_heads: int = 4,
        d_conv: int = 3,
        expand: int = 1,
    ):
        super().__init__()
        self.d_inner = inner = d_model * expand
        self.d_state = d_state
        self.n_heads = n_heads
        if n_heads < 1 or inner % n_heads:
            raise ValueError("d_model * expand must be divisible by n_heads")
        # One group of input-dependent B and C vectors shared across heads.
        xbc = inner + 2 * d_state
        self.in_proj = nn.Linear(d_model, inner + xbc + n_heads, bias=False)
        self.conv1d = nn.Conv1d(xbc, xbc, d_conv, padding=d_conv - 1, groups=xbc)
        dt = torch.empty(n_heads).uniform_(math.log(0.001), math.log(0.1)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(n_heads).uniform_(1, 16).log())
        self.D = nn.Parameter(torch.ones(n_heads))
        self.out_proj = nn.Linear(inner, d_model, bias=False)

    @staticmethod
    def _ssd(drive, log_a, b, c):
        """Evaluate h[t] = a[t] h[t-1] + B[t] drive[t], y[t] = C[t] h[t].

        Use Eq. 5 within blocks and carry only boundary states between them.
        The leading axes of each block are batch, head, block index, time.
        """
        length = drive.size(1)
        size = min(32, length)
        pad = -length % size

        def blocks(t):
            t = t.transpose(1, 2)
            if pad:
                t = F.pad(t, (0, 0, 0, pad))
            return t.unflatten(2, (-1, size))

        x = blocks(drive)
        b = blocks(b.unsqueeze(2))
        c = blocks(c.unsqueeze(2))
        prefix = blocks(log_a.unsqueeze(-1)).squeeze(-1).cumsum(-1)
        # Token j contributes at i with decay prod(a[j+1:i+1]).
        log_decay = prefix.unsqueeze(-1) - prefix.unsqueeze(-2)
        future = torch.ones(size, size, device=x.device, dtype=torch.bool).triu(1)
        decay = log_decay.masked_fill(future, -torch.inf).exp()
        y = ((c @ b.transpose(-1, -2)) * decay) @ x

        if x.size(2) > 1:
            end = prefix[..., -1:]
            updates = b.transpose(-1, -2) @ (x * (end - prefix).exp().unsqueeze(-1))
            carry = end.exp().unsqueeze(-1)
            states = [torch.zeros_like(updates[:, :, 0])]
            for i in range(x.size(2) - 1):
                states.append(carry[:, :, i] * states[-1] + updates[:, :, i])
            y = y + (c @ torch.stack(states, 2)) * prefix.exp().unsqueeze(-1)
        return y.flatten(2, 3)[:, :, :length].transpose(1, 2)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch, length, _ = u.shape
        inner, n, heads = self.d_inner, self.d_state, self.n_heads
        z, xbc, delta = self.in_proj(u).split((inner, inner + 2 * n, heads), -1)
        xbc = F.silu(self.conv1d(xbc.transpose(1, 2))[..., :length]).transpose(1, 2)
        x, b, c = xbc.split((inner, n, n), -1)
        with torch.autocast(u.device.type, enabled=False):
            x = x.float().reshape(batch, length, heads, -1)
            dt = F.softplus(delta.float() + self.dt_bias.float())
            log_a = -dt * self.A_log.float().exp()
            y = self._ssd(x * dt.unsqueeze(-1), log_a, b.float(), c.float())
            y = y + x * self.D.float().view(1, 1, heads, 1)
            y = y.flatten(2) * F.silu(z.float())
        return self.out_proj(y.to(self.out_proj.weight.dtype)).to(u.dtype)


class _BidirectionalSSD(nn.Module):
    """Apply the axis-specific depthwise convolution before both scans."""

    def __init__(self, width: int, d_state: int):
        super().__init__()
        self.dw = nn.Conv1d(width, width, 3, padding=1, groups=width)
        self.mixer = PureMamba2SSD(width, d_state=d_state)
        self.mix = nn.Parameter(torch.full((2,), 0.5))

    def forward(self, x):
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        forward, reverse = self.mixer(torch.cat((x, x.flip(1)), 0)).chunk(2, 0)
        return self.mix[0] * forward + self.mix[1] * reverse.flip(1)


class ConvSSD(nn.Module):
    """Local convolution and spatiotemporal SSD with feature fusion (Eqs. 6–10)."""

    def __init__(self, channels: int, d_state: int = 16, dropout: float = 0.2):
        super().__init__()
        if channels % 8:
            raise ValueError("ConvSSD needs channels divisible by 8 for the four heads")
        half = channels // 2
        self.conv = nn.Sequential(
            nn.Conv1d(half, half, 3, padding=1), nn.BatchNorm1d(half), nn.PReLU(),
            nn.Conv1d(half, half, 3, padding=1), nn.BatchNorm1d(half), nn.PReLU(),
            nn.Dropout(dropout),
        )
        self.skip = nn.Linear(half, half)
        self.linear = nn.Linear(half, half)
        self.temporal = _BidirectionalSSD(half, d_state)
        self.patch_size = 32
        self.spatial = _BidirectionalSSD(self.patch_size, d_state)
        self.norm = nn.RMSNorm(half, eps=1e-6)
        self.project = nn.Linear(half, half)
        self.r1 = nn.Parameter(torch.ones(1, half, 1))
        self.r2 = nn.Parameter(torch.ones(1, half, 1))
        self.fusion = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv1d(channels, channels, 1),
        )

    def _spatial_scan(self, x):
        # [B, L, C] -> [B * patches, C, patch_size]. Every time sample
        # participates, with independent channel scans for each time patch.
        batch, length, channels = x.shape
        size = self.patch_size
        if length % size:
            x = F.pad(x, (0, 0, 0, -length % size))
        tokens = x.reshape(-1, size, channels).transpose(1, 2)
        y = self.spatial(tokens).transpose(1, 2)
        return y.reshape(batch, -1, channels)[:, :length]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local, global_features = x.chunk(2, dim=1)
        tokens = global_features.transpose(1, 2)
        skip = F.silu(self.skip(tokens))
        projected = self.linear(tokens)
        y = self._spatial_scan(projected) + self.temporal(projected) + skip
        ssd = self.project(self.norm(y.float())).transpose(1, 2)
        return self.fusion(torch.cat((self.conv(local) * self.r1, ssd * self.r2), dim=1))


class SignalEmbedding(nn.Sequential):
    def __init__(self, channels: int):
        super().__init__(
            nn.Conv1d(1, channels, 3, padding=1),
            nn.PReLU(),
            nn.BatchNorm1d(channels),
            nn.Conv1d(channels, channels, 3, padding=1),
        )


class LinearProjection(nn.Module):
    """Channel GAP and full-window projection (Fig. 1)."""

    def __init__(self, length: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(length, length // 2),
            nn.PReLU(),
            nn.LayerNorm(length // 2),
            nn.Linear(length // 2, length),
        )

    def forward(self, x):
        return self.layers(x.mean(dim=1))


class DenoiseMamba(nn.Module):
    """Three-scale single-channel encoder/decoder with a ConvSSD bottleneck."""

    def __init__(
        self,
        signal_length: int = 512,
        base_channels: int = 64,
        d_state: int = 16,
        dropout: float = 0.2,
    ):
        super().__init__()
        if signal_length < 8 or signal_length % 8:
            raise ValueError("signal_length must be a positive multiple of 8")
        self.signal_length = signal_length
        self.embedding = SignalEmbedding(base_channels)
        widths = [base_channels * 2**i for i in range(3)]
        self.encoders = nn.ModuleList(ConvSSD(w, d_state, dropout) for w in widths)
        self.downs = nn.ModuleList(
            nn.Sequential(nn.AvgPool1d(2, stride=2), nn.Conv1d(w, 2 * w, 1))
            for w in widths
        )
        self.bottleneck = ConvSSD(8 * base_channels, d_state, dropout)
        self.ups = nn.ModuleList(
            nn.Sequential(nn.Conv1d(2 * w, w, 1), nn.Upsample(scale_factor=2, mode="nearest"))
            for w in reversed(widths)
        )
        self.decoders = nn.ModuleList(
            nn.Sequential(nn.Conv1d(2 * w, w, 1), ConvSSD(w, d_state, dropout))
            for w in reversed(widths)
        )
        self.head = LinearProjection(signal_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.ndim == 2
        if flat:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.size(1) != 1 or x.size(-1) != self.signal_length:
            raise ValueError(f"Expected [B, {self.signal_length}] or [B, 1, {self.signal_length}]")
        x = self.embedding(x)
        skips = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            skips.append(x)
            x = down(x)
        x = self.bottleneck(x)
        for up, decoder, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = decoder(torch.cat((up(x), skip), dim=1))
        out = self.head(torch.cat((skips[0], x), dim=1))
        return out if flat else out.unsqueeze(1)
