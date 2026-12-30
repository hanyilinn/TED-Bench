# MIT License
#
# Copyright (c) 2026 Xiangsen Liu and Xiao Zhang
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""E4D conditional flow matching from e4d_model.py and e4d_backbone.py."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from .mamba_pure import PureMamba1


class TimeModulationBlock(nn.Module):
    def __init__(self, n_feats, n_channels):
        super(TimeModulationBlock, self).__init__()
        self.fc1 = nn.Linear(1, n_feats * 2)
        self.fc2 = nn.Linear(1, n_channels)

        self.norm = nn.LayerNorm(n_channels)

    def forward(self, x, t):
        t_emb = F.gelu(self.fc1(t)).unsqueeze(-1)
        t_emb = F.gelu(self.fc2(t_emb))
        scale, shift = t_emb.chunk(2, dim=-2)
        x = self.norm(x) * (1 + scale) + shift
        return x


class EncoderLayer(nn.Module):
    """Bidirectional mixer from layers/Mamba_EncDec.py, with GELU feed-forward."""

    def __init__(self, d_model, d_ff, dropout, d_state, d_conv, expand):
        super().__init__()
        self.attention = PureMamba1(d_model, d_state, d_conv, expand)
        self.attention_r = PureMamba1(d_model, d_state, d_conv, expand)
        self.conv1 = nn.Conv1d(d_model, d_ff, 1)
        self.conv2 = nn.Conv1d(d_ff, d_model, 1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        mixed = self.attention(x) + self.attention_r(x.flip(1)).flip(1)
        x = self.norm1(x + mixed)
        y = self.dropout(F.gelu(self.conv1(x.transpose(1, 2))))
        return self.norm2(x + self.dropout(self.conv2(y).transpose(1, 2)))


class Encoder(nn.Module):
    def __init__(self, e_layers, d_model, d_ff, dropout, d_state, d_conv, expand):
        super().__init__()
        self.attn_layers = nn.ModuleList(
            EncoderLayer(d_model, d_ff, dropout, d_state, d_conv, expand) for _ in range(e_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.attn_layers:
            x = layer(x)
        return self.norm(x)


class E4DBackbone(nn.Module):
    def __init__(
        self,
        e_layers=3,
        d_model=512,
        d_ff=512,
        n_feats=64,
        n_channels=512,
        kernel_size=3,
        dropout=0.1,
        d_state=32,
        d_conv=4,
        expand=2,
    ):
        super().__init__()
        if n_channels != d_model:
            raise ValueError("The inverted mixer requires d_model == n_channels")

        def projection(kernel):
            return nn.Sequential(
                nn.Conv1d(1, n_feats, kernel, padding="same"),
                nn.GELU(),
                nn.Conv1d(n_feats, n_feats, 1, groups=n_feats),
            )

        self.x_proj = projection(kernel_size)
        self.cond_proj = projection(3)
        self.noise_proj = TimeModulationBlock(n_feats, n_channels)
        self.encoder = Encoder(e_layers, d_model, d_ff, dropout, d_state, d_conv, expand)
        self.projector = nn.Sequential(
            nn.Conv1d(n_feats, n_feats, kernel_size, padding="same"),
            nn.GELU(),
            nn.Conv1d(n_feats, 1, kernel_size, padding="same"),
        )

    def forward(self, x, x_cond, t_noise):
        # Scan the feature axis; all 512 time samples form one token.
        x = self.noise_proj(self.x_proj(x), t_noise.reshape(-1, 1))
        return self.projector(self.encoder(x + self.cond_proj(x_cond)))


def _channel(x):
    return x.unsqueeze(1) if x.ndim == 2 else x


class E4D(nn.Module):
    def __init__(self, sigma_min=0.0001, sigma_max=1.0, **backbone_kwargs):
        super().__init__()
        self.model = E4DBackbone(**backbone_kwargs)
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max

    def training_loss(self, clean_2d, noisy_2d) -> torch.Tensor:
        clean = _channel(clean_2d).float()
        t = torch.rand(clean.size(0), 1, 1, device=clean.device)
        sigma = (1 - t) * self.sigma_max + t * self.sigma_min
        z = torch.randn_like(clean)
        x_t = sigma * z + (1 - sigma) * clean
        velocity = self.model(x_t, _channel(noisy_2d).float(), t.flatten(1))
        return F.l1_loss(velocity.float(), clean - z, reduction="mean")

    @torch.no_grad()
    def denoise_ode(self, noisy_2d, steps=4, method="heun", seed=0, use_amp=False) -> torch.Tensor:
        if steps < 1 or method not in ("euler", "heun", "rk4"):
            raise ValueError("Expected positive steps and method euler, heun, or rk4")
        cond = _channel(noisy_2d).float()
        gen = torch.Generator(device=cond.device).manual_seed(seed)
        x = torch.randn(cond.shape, device=cond.device, generator=gen)
        dt = 1.0 / steps
        amp = use_amp and cond.is_cuda
        dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16

        def velocity(state, time):
            t = state.new_full((state.size(0), 1), time)
            with torch.autocast("cuda", enabled=amp, dtype=dtype):
                return self.model(state, cond, t).float()

        training = self.model.training
        self.model.eval()
        try:
            for i in range(steps):
                t = i * dt
                k1 = velocity(x, t)
                if method == "euler":
                    x = x + dt * k1
                elif method == "heun":
                    k2 = velocity(x + dt * k1, t + dt)
                    x = x + 0.5 * dt * (k1 + k2)
                else:
                    k2 = velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
                    k3 = velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
                    k4 = velocity(x + dt * k3, t + dt)
                    x = x + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6
        finally:
            self.model.train(training)
        return x.reshape_as(noisy_2d)

    def forward(self, x, noisy=None, t=None):
        if noisy is None and t is None:
            return self.denoise_ode(x)
        if noisy is None or t is None:
            raise ValueError("Velocity prediction requires both noisy and t")
        return self.model(_channel(x), _channel(noisy), t).reshape_as(x)
