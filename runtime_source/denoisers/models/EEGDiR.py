"""
EEGDiR: EEG Denoising with Retention Network
Reference: github-reference/EEGDiR-master

The DiR model processes EEG segments through:
  1. patchfiy: MLP transforms [B, L] -> [B, mini_seq, hidden_dim]
  2. RetNet: Multi-Scale Retention + FFN layers (Transformer alternative)
  3. outNet: Linear projection back to [B, L]

Based on "Retentive Network: A Successor to Transformer for LLMs" (https://arxiv.org/pdf/2307.08621.pdf)
"""

import math
import torch
import torch.nn as nn


# ==============================================================================
# XPOS — Rotary Position Encoding
# ==============================================================================

def fixed_pos_embedding(x):
    seq_len, dim = x.shape
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, device=x.device) / dim))
    sinusoid_inp = torch.einsum("i , j -> i j", torch.arange(0, seq_len, dtype=torch.float, device=x.device), inv_freq)
    return torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)


def rotate_every_two(x):
    x1 = x[:, :, ::2]
    x2 = x[:, :, 1::2]
    x = torch.stack((-x2, x1), dim=-1)
    if x.shape[-1] % 2 == 1:
        x2 = torch.concat((x2, torch.zeros_like(x2[:, :, :1])), dim=-1)
    return x.flatten(-2)


def duplicate_interleave(m):
    dim0 = m.shape[0]
    m = m.view(-1, 1)
    m = m.repeat(1, 2)
    m = m.view(dim0, -1)
    return m


def apply_rotary_pos_emb(x, sin, cos, scale=1):
    sin, cos = map(lambda t: duplicate_interleave(t * scale), (sin, cos))
    return (x * cos[:, :x.shape[-1]]) + (rotate_every_two(x) * sin)[:, :, :x.shape[-1]]


class XPOS(nn.Module):
    def __init__(self, head_dim, scale_base=512):
        super().__init__()
        self.head_dim = head_dim
        self.scale_base = scale_base
        self.register_buffer("scale", (torch.arange(0, head_dim, 2, dtype=torch.float) + 0.4 * head_dim) / (1.4 * head_dim))

    def forward(self, x, offset=0, downscale=False):
        length = x.shape[1]
        min_pos = 0
        max_pos = length + offset + min_pos
        scale = self.scale ** torch.arange(min_pos, max_pos, 1, device=self.scale.device).to(self.scale.dtype).div(self.scale_base)[:, None]
        sin, cos = fixed_pos_embedding(scale)
        if scale.shape[0] > length:
            scale = scale[-length:]
            sin = sin[-length:]
            cos = cos[-length:]
        if downscale:
            scale = 1 / scale
        x = apply_rotary_pos_emb(x, sin, cos, scale)
        return x


# ==============================================================================
# SimpleRetention — Core retention mechanism
# ==============================================================================

class SimpleRetention(nn.Module):
    def __init__(self, hidden_size, gamma, head_size=None, double_v_dim=False):
        super(SimpleRetention, self).__init__()
        self.hidden_size = hidden_size
        if head_size is None:
            head_size = hidden_size
        self.head_size = head_size
        self.v_dim = head_size * 2 if double_v_dim else head_size
        self.gamma = gamma

        self.W_Q = nn.Parameter(torch.randn(hidden_size, head_size) / hidden_size)
        self.W_K = nn.Parameter(torch.randn(hidden_size, head_size) / hidden_size)
        self.W_V = nn.Parameter(torch.randn(hidden_size, self.v_dim) / hidden_size)
        self.xpos = XPOS(head_size)

    def forward(self, X):
        sequence_length = X.shape[1]
        D = self._get_D(sequence_length).to(self.W_Q.device)

        Q = (X @ self.W_Q)
        K = (X @ self.W_K)
        Q = self.xpos(Q)
        K = self.xpos(K, downscale=True)
        V = X @ self.W_V
        ret = (Q @ K.permute(0, 2, 1)) * D.unsqueeze(0)
        return ret @ V

    def _get_D(self, sequence_length):
        n = torch.arange(sequence_length).unsqueeze(1)
        m = torch.arange(sequence_length).unsqueeze(0)
        D = (self.gamma ** (n - m)) * (n >= m).float()
        D[D != D] = 0
        return D


# ==============================================================================
# MultiScaleRetention — Multi-head retention with varying decay rates
# ==============================================================================

class MultiScaleRetention(nn.Module):
    def __init__(self, hidden_size, heads, double_v_dim=False):
        super(MultiScaleRetention, self).__init__()
        self.hidden_size = hidden_size
        self.v_dim = hidden_size * 2 if double_v_dim else hidden_size
        self.heads = heads
        assert hidden_size % heads == 0, "hidden_size must be divisible by heads"
        self.head_size = hidden_size // heads

        self.gammas = (1 - torch.exp(
            torch.linspace(math.log(1 / 32), math.log(1 / 512), heads)
        )).detach().cpu().tolist()

        self.swish = lambda x: x * torch.sigmoid(x)
        self.W_G = nn.Parameter(torch.randn(hidden_size, self.v_dim) / hidden_size)
        self.W_O = nn.Parameter(torch.randn(self.v_dim, hidden_size) / hidden_size)
        self.group_norm = nn.GroupNorm(heads, self.v_dim)

        self.retentions = nn.ModuleList([
            SimpleRetention(self.hidden_size, gamma, self.head_size, double_v_dim)
            for gamma in self.gammas
        ])

    def forward(self, X):
        Y = []
        for i in range(self.heads):
            Y.append(self.retentions[i](X))
        Y = torch.cat(Y, dim=2)
        Y_shape = Y.shape
        Y = self.group_norm(Y.reshape(-1, self.v_dim)).reshape(Y_shape)
        return (self.swish(X @ self.W_G) * Y) @ self.W_O


# ==============================================================================
# RetNet — Stacked retention + FFN layers
# ==============================================================================

class RetNet(nn.Module):
    def __init__(self, layers, hidden_dim, ffn_size, heads, double_v_dim=False, drop_out=0.0):
        super(RetNet, self).__init__()
        self.retentions = nn.ModuleList([
            MultiScaleRetention(hidden_dim, heads, double_v_dim)
            for _ in range(layers)
        ])
        self.ffns = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, ffn_size),
                nn.GELU(),
                nn.Dropout(p=drop_out),
                nn.Linear(ffn_size, hidden_dim),
            )
            for _ in range(layers)
        ])
        self.layer_norms_1 = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(layers)
        ])
        self.layer_norms_2 = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(layers)
        ])

    def forward(self, X):
        for i in range(len(self.retentions)):
            Y = self.retentions[i](self.layer_norms_1[i](X)) + X
            X = self.ffns[i](self.layer_norms_2[i](Y)) + Y
        return X


# ==============================================================================
# DiR — EEG Denoising with Retention
# ==============================================================================

class DiR(nn.Module):
    """EEG Denoising with Retention Network.

    Args:
        layers:     number of RetNet layers (default: 2)
        hidden_dim: hidden dimension for retention (default: 128)
        ffn_size:   FFN intermediate size (default: 256)
        heads:      number of retention heads (default: 4)
        seq_len:    EEG segment length (default: 512)
        mini_seq:   number of mini-sequences to split into (default: 16)
        drop_out:   dropout rate (default: 0.1)
    """
    def __init__(self, layers=2, hidden_dim=128, ffn_size=256, heads=4,
                 seq_len=512, mini_seq=16, drop_out=0.1):
        super(DiR, self).__init__()
        if seq_len % mini_seq != 0:
            raise ValueError(f"seq_len({seq_len}) must be divisible by mini_seq({mini_seq})")

        self.mini_seq = mini_seq
        self.seq_len = seq_len
        self.hidden_dim = hidden_dim

        # patchfiy: MLP-based patch embedding
        patch_dim = mini_seq * hidden_dim
        self.patchfiy = nn.Sequential(
            nn.Linear(seq_len, patch_dim),
            nn.GELU(),
            nn.Dropout(p=drop_out),
            nn.Linear(patch_dim, patch_dim),
            nn.GELU(),
        )

        self.retnet = RetNet(layers, hidden_dim, ffn_size, heads,
                             double_v_dim=False, drop_out=drop_out)

        # outNet: project back to original length
        self.outNet = nn.Sequential(
            nn.Linear(hidden_dim, seq_len // mini_seq),
            nn.Flatten(start_dim=1),
        )

    def forward(self, x):
        """
        Args:
            x: [B, 1, L]  — noisy EEG (compatible with project data format)
        Returns:
            out: [B, L]   — denoised EEG
        """
        # squeeze channel dim: [B, 1, L] -> [B, L]
        if x.dim() == 3 and x.shape[1] == 1:
            x = x.squeeze(1)

        # patchfiy: [B, L] -> [B, mini_seq * hidden_dim]
        x = self.patchfiy(x)
        # reshape: [B, mini_seq * hidden_dim] -> [B, mini_seq, hidden_dim]
        x = x.view(x.size(0), self.mini_seq, self.hidden_dim)

        # RetNet
        x = self.retnet(x)

        # outNet: [B, mini_seq, hidden_dim] -> [B, L]
        out = self.outNet(x)
        return out


# ==============================================================================
# Test
# ==============================================================================

if __name__ == '__main__':
    import time

    model = DiR(layers=2, hidden_dim=128, ffn_size=256, heads=4, seq_len=512, mini_seq=16)
    x = torch.randn(32, 1, 512)

    start = time.time()
    out = model(x)
    elapsed = time.time() - start

    params = sum(p.numel() for p in model.parameters())
    print(f'Input:  {x.shape}')
    print(f'Output: {out.shape}')
    print(f'Params: {params:,}')
    print(f'Time:   {elapsed*1000:.2f} ms ({elapsed/32*1000:.2f} ms/sample)')
