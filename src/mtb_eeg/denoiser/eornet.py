"""EORNet, adapted from EORNet.py (FeatureExtractor)."""
from __future__ import annotations

import torch
from torch import nn

from .mamba_pure import PureMamba1


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.1):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or not self.drop_prob:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        return x.div(keep) * (keep + torch.rand(shape, dtype=x.dtype, device=x.device)).floor()


class PatchEmbedding(nn.Module):
    def __init__(self, chan, emb_size):
        super().__init__()
        self.projection = nn.Sequential(nn.Conv1d(chan, emb_size, 7, padding=3))

    def forward(self, x):
        return self.projection(x)


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x) + x


class MambaBlock(nn.Sequential):
    def __init__(self, data_num, e_size, d_state, d_conv, drop_path):
        branch = nn.Sequential(
            nn.LayerNorm(data_num),
            PureMamba1(data_num, d_state, d_conv, e_size),
            nn.Linear(data_num, data_num),
            DropPath(drop_path),
        )
        super().__init__(ResidualAdd(branch))


class MambaBlockEncoder(nn.Sequential):
    def __init__(self, depth, data_num, e_size, d_state, d_conv, drop_path):
        super().__init__(*(MambaBlock(data_num, e_size, d_state, d_conv, drop_path) for _ in range(depth)))


class OutputHead(nn.Sequential):
    def __init__(self, emb_size, chan):
        super().__init__()
        self.outputhead = nn.Sequential(
            nn.Conv1d(emb_size, emb_size, 9, padding="same"),
            nn.Conv1d(emb_size, chan, 9, padding="same"),
        )


class EORNet(nn.Module):
    def __init__(
        self, chan=1, data_num=512, emb_size=64, depth=4, e_size=2, d_state=32, d_conv=3, drop_path=0.1
    ):
        super().__init__()
        self.embedding = PatchEmbedding(chan, emb_size)
        self.MEncoder = MambaBlockEncoder(depth, data_num, e_size, d_state, d_conv, drop_path)
        self.out = OutputHead(emb_size, chan)

    def forward(self, x):
        features = self.embedding(x.unsqueeze(1) if x.ndim == 2 else x)
        return self.out(self.MEncoder(features)).reshape_as(x)
