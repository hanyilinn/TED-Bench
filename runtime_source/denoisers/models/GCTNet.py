"""
GCTNet: Generator CNN-Transformer Network for EEG Denoising
Reference: github-reference/GCTNet-main/models/GCTNet.py

Hybrid architecture with dual pathways:
  - CNN path: 7 blocks of Conv1D + AvgPool
  - Transformer path: 6 blocks of TransformerEncoder + Conv (stride=2)
  - Feature Fusion Modules (FFM): concatenate CNN + Transformer outputs at each stage

Parameters: ~55M (Generator only)
"""

import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)
        return x + res


class Swish(nn.Module):
    def forward(self, inputs: Tensor) -> Tensor:
        return inputs * inputs.sigmoid()


class FeedForwardBlock(nn.Sequential):
    def __init__(self, emb_size, expansion, drop_p):
        super().__init__(
            nn.Linear(emb_size, expansion * emb_size),
            Swish(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size),
        )


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size, num_heads, dropout):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.keys = nn.Linear(emb_size, emb_size)
        self.queries = nn.Linear(emb_size, emb_size)
        self.values = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x: Tensor, mask: Tensor = None) -> Tensor:
        queries = rearrange(self.queries(x), "b t (h d) -> b h t d", h=self.num_heads)
        keys = rearrange(self.keys(x), "b t (h d) -> b h d t", h=self.num_heads)
        values = rearrange(self.values(x), "b t (h d) -> b h t d", h=self.num_heads)
        energy = torch.matmul(queries, keys)
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min
            energy.mask_fill(~mask, fill_value)
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)
        out = torch.einsum('bhal, bhlv -> bhav ', att, values)
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.projection(out)


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size, num_heads=8, drop_p=0.1,
                 forward_expansion=1, forward_drop_p=0.1):
        super().__init__(
            nn.Sequential(Rearrange('n (h) (w) -> n (w) (h)')),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, num_heads, drop_p),
                nn.Dropout(drop_p),
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p),
            )),
            nn.Sequential(Rearrange('n (w) (h) -> n (h) (w)')),
        )


class GCTNet(nn.Module):
    """GCTNet: Generator CNN-Transformer for EEG Denoising.

    Args:
        data_num: EEG segment length (default: 512)
    """
    def __init__(self, data_num=512):
        super().__init__()

        # ---- Block 1 ----
        self.block1 = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, 1), nn.BatchNorm1d(32), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, 3, 1, 1), nn.BatchNorm1d(32), nn.LeakyReLU(0.2))
        self.pool1 = nn.AvgPool1d(2, stride=2)

        # ---- Block 2 ----
        self.block2 = nn.Sequential(
            nn.Conv1d(32, 64, 3, 1, 1), nn.BatchNorm1d(64), nn.LeakyReLU(0.2),
            nn.Conv1d(64, 64, 3, 1, 1), nn.BatchNorm1d(64), nn.LeakyReLU(0.2))
        self.s2 = nn.Sequential(
            TransformerEncoderBlock(emb_size=32),
            nn.Conv1d(32, 64, 3, 2, 1), nn.BatchNorm1d(64), nn.LeakyReLU(0.2))
        self.pool2 = nn.AvgPool1d(2, stride=2)
        self.ffm2 = nn.Sequential(nn.Conv1d(128, 64, 3, 1, 1), nn.BatchNorm1d(64))

        # ---- Block 3 ----
        self.block3 = nn.Sequential(
            nn.Conv1d(64, 128, 3, 1, 1), nn.BatchNorm1d(128), nn.LeakyReLU(0.2),
            nn.Conv1d(128, 128, 3, 1, 1), nn.BatchNorm1d(128), nn.LeakyReLU(0.2))
        self.s3 = nn.Sequential(
            TransformerEncoderBlock(emb_size=64),
            nn.Conv1d(64, 128, 3, 2, 1), nn.BatchNorm1d(128), nn.LeakyReLU(0.2))
        self.pool3 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.ffm3 = nn.Sequential(nn.Conv1d(256, 128, 3, 1, 1), nn.BatchNorm1d(128))

        # ---- Block 4 ----
        self.block4 = nn.Sequential(
            nn.Conv1d(128, 256, 3, 1, 1), nn.BatchNorm1d(256), nn.LeakyReLU(0.2),
            nn.Conv1d(256, 256, 3, 1, 1), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))
        self.s4 = nn.Sequential(
            TransformerEncoderBlock(emb_size=128),
            nn.Conv1d(128, 256, 3, 2, 1), nn.BatchNorm1d(256), nn.LeakyReLU(0.2))
        self.pool4 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.ffm4 = nn.Sequential(nn.Conv1d(512, 256, 3, 1, 1), nn.BatchNorm1d(256))

        # ---- Block 5 ----
        self.block5 = nn.Sequential(
            nn.Conv1d(256, 512, 3, 1, 1), nn.BatchNorm1d(512), nn.LeakyReLU(0.2),
            nn.Conv1d(512, 512, 3, 1, 1), nn.BatchNorm1d(512), nn.LeakyReLU(0.2))
        self.s5 = nn.Sequential(
            TransformerEncoderBlock(emb_size=256),
            nn.Conv1d(256, 512, 3, 2, 1), nn.BatchNorm1d(512), nn.LeakyReLU(0.2))
        self.pool5 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.ffm5 = nn.Sequential(nn.Conv1d(1024, 512, 3, 1, 1), nn.BatchNorm1d(512))

        # ---- Block 6 ----
        self.block6 = nn.Sequential(
            nn.Conv1d(512, 1024, 3, 1, 1), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2),
            nn.Conv1d(1024, 1024, 3, 1, 1), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))
        self.s6 = nn.Sequential(
            TransformerEncoderBlock(emb_size=512),
            nn.Conv1d(512, 1024, 3, 2, 1), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))
        self.pool6 = nn.AvgPool1d(2, stride=2, ceil_mode=True)
        self.ffm6 = nn.Sequential(nn.Conv1d(2048, 1024, 3, 1, 1), nn.BatchNorm1d(1024))

        # ---- Block 7 ----
        self.block7 = nn.Sequential(
            nn.Conv1d(1024, 1024, 3, 1, 1), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2),
            nn.Conv1d(1024, 1024, 3, 1, 1), nn.BatchNorm1d(1024), nn.LeakyReLU(0.2))
        self.linear = nn.Linear(16 * 512, data_num)

    def forward(self, x):
        """
        Args:
            x: [B, 1, L] — noisy EEG
        Returns:
            [B, L] — denoised EEG
        """
        # Block 1
        x_cnn = self.pool1(self.block1(x))  # [B, 32, L/2]

        # Block 2
        cnn_out = self.pool2(self.block2(x_cnn))   # [B, 64, L/4]
        trans_out = self.s2(x_cnn)                  # [B, 64, L/4]
        x = self.ffm2(torch.cat((cnn_out, trans_out), dim=1))  # [B, 64, L/4]

        # Block 3
        cnn_out = self.pool3(self.block3(x))        # [B, 128, L/8]
        trans_out = self.s3(x)                      # [B, 128, L/8]
        x = self.ffm3(torch.cat((cnn_out, trans_out), dim=1))  # [B, 128, L/8]

        # Block 4
        cnn_out = self.pool4(self.block4(x))        # [B, 256, L/16]
        trans_out = self.s4(x)                      # [B, 256, L/16]
        x = self.ffm4(torch.cat((cnn_out, trans_out), dim=1))  # [B, 256, L/16]

        # Block 5
        cnn_out = self.pool5(self.block5(x))        # [B, 512, L/32]
        trans_out = self.s5(x)                      # [B, 512, L/32]
        x = self.ffm5(torch.cat((cnn_out, trans_out), dim=1))  # [B, 512, L/32]

        # Block 6
        cnn_out = self.pool6(self.block6(x))        # [B, 1024, L/64]
        trans_out = self.s6(x)                      # [B, 1024, L/64]
        x = self.ffm6(torch.cat((cnn_out, trans_out), dim=1))  # [B, 1024, L/64]

        # Block 7
        x = self.block7(x).reshape(x.shape[0], -1)  # [B, 1024*8]
        return self.linear(x)                       # [B, 512]


if __name__ == '__main__':
    import time
    model = GCTNet(data_num=512)
    x = torch.randn(4, 1, 512)
    start = time.time()
    out = model(x)
    print(f'Output: {out.shape}')
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Time: {(time.time()-start)*1000:.2f} ms')
