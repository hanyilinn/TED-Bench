"""Mamba-1 with a sequential, float32 PyTorch selective scan."""
from __future__ import annotations

import math
from typing import Union

import torch
from torch import nn
import torch.nn.functional as F


class PureMamba1(nn.Module):
    """State-dict compatible with the Mamba-1 mixer (no inference cache)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dt_rank: Union[str, int] = "auto",
        bias: bool = False,
        conv_bias: bool = True,
    ):
        super().__init__()
        self.d_model, self.d_state, self.d_conv = d_model, d_state, d_conv
        self.expand = expand
        self.d_inner = inner = int(expand * d_model)
        self.dt_rank = rank = math.ceil(d_model / 16) if dt_rank == "auto" else int(dt_rank)
        self.in_proj = nn.Linear(d_model, 2 * inner, bias=bias)
        self.conv1d = nn.Conv1d(inner, inner, d_conv, padding=d_conv - 1, groups=inner, bias=conv_bias)
        self.x_proj = nn.Linear(inner, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, inner)
        bound = rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -bound, bound)
        # The reference samples log(dt) uniformly, then inverts softplus.
        dt = (torch.rand(inner) * math.log(100.0) + math.log(0.001)).exp()
        with torch.no_grad():
            self.dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.dt_proj.bias._no_reinit = True

        modes = torch.arange(1, d_state + 1, dtype=torch.float32)
        self.A_log = nn.Parameter(modes.repeat(inner, 1).log())
        self.D = nn.Parameter(torch.ones(inner))
        self.A_log._no_weight_decay = self.D._no_weight_decay = True
        self.out_proj = nn.Linear(inner, d_model, bias=bias)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch, length, _ = u.shape
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv1d(x.transpose(1, 2))[..., :length]).transpose(1, 2)
        delta, b, c = self.x_proj(x).split((self.dt_rank, self.d_state, self.d_state), -1)
        dt = F.softplus(self.dt_proj(delta))
        # Stream the discretization so inference never materializes [B,L,inner,state].
        with torch.autocast(u.device.type, enabled=False):
            a = -self.A_log.float().exp()
            x, dt, b, c = x.float(), dt.float(), b.float(), c.float()
            state = x.new_zeros((batch, self.d_inner, self.d_state))
            drive = dt * x
            outputs = []
            for t in range(length):
                da = (dt[:, t, :, None] * a).exp()
                db_u = drive[:, t, :, None] * b[:, t, None, :]
                state = da * state + db_u
                outputs.append((state * c[:, t, None, :]).sum(-1))
            y = (torch.stack(outputs, dim=1) + self.D.float() * x) * F.silu(z.float())
        return self.out_proj(y.to(self.out_proj.weight.dtype)).to(u.dtype)
