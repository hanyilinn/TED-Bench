"""
EEGDnet: EEG Denoising Transformer (DeT)
Reference: github-reference/EEGDnet-main

A lightweight Transformer for EEG denoising:
  1. Patch embedding: split 512-sample EEG into 8 patches of 64 samples
  2. Learnable position embedding
  3. Transformer encoder (self-attention + FFN) × depth
  4. Linear projection back to 512-sample output
"""

import torch
from torch import nn, einsum
from einops import rearrange
from einops.layers.torch import Rearrange


class FeedForward(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        hidden_dim = 2 * dim
        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.PReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=1, dropout=0.1):
        super().__init__()
        dim_head = dim
        inner_dim = dim_head * heads
        project_out = not (heads == 1)

        self.heads = heads
        self.scale = dim_head ** -0.5
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)

        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim),
            nn.Dropout(dropout),
        ) if project_out else nn.Identity()

    def forward(self, x):
        b, n, _ = x.shape
        h = self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=h), qkv)
        dots = einsum('b h i d, b h j d -> b h i j', q, k) * self.scale
        attn = self.attend(dots)
        out = einsum('b h i j, b h j d -> b h i d', attn, v)
        out = rearrange(out, 'b h n d -> b n (h d)')
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([])
        self.norm = nn.LayerNorm(dim)
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim, heads=heads, dropout=dropout),
                FeedForward(dim, dropout=dropout),
            ]))

    def forward(self, x):
        for attn, ff in self.layers:
            x = self.norm(attn(x) + x)
            x = self.norm(ff(x) + x)
        return x


class DeT(nn.Module):
    """Decomposition Transformer for EEG Denoising.

    Args:
        seq_len:   EEG segment length (default: 512)
        patch_len: size of each patch in samples (default: 64, gives 8 patches)
        depth:     number of Transformer layers (default: 6)
        heads:     number of attention heads (default: 1)
        dropout:   dropout rate (default: 0.1)
    """
    def __init__(self, seq_len=512, patch_len=64, depth=6, heads=1, dropout=0.1):
        super().__init__()
        assert seq_len % patch_len == 0, 'seq_len must be divisible by patch_len'
        num_patches = seq_len // patch_len
        patch_dim = patch_len
        dim = patch_dim

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b (p1 p2) -> b p1 p2', p1=num_patches, p2=patch_dim),
            nn.Linear(patch_dim, dim),
        )
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches, dim))
        self.dropout = nn.Dropout(dropout)
        self.transformer = Transformer(dim, depth, heads, dropout)
        self.to_seq_embedding = nn.Sequential(
            nn.Linear(dim, patch_dim),
            Rearrange('b p1 p2 -> b (p1 p2)', p1=num_patches, p2=patch_dim),
        )

    def forward(self, seq):
        """
        Args:
            seq: [B, L]  — noisy EEG (flat, no channel dim)
        Returns:
            [B, L]       — denoised EEG
        """
        x = self.to_patch_embedding(seq)
        x += self.pos_embedding
        x = self.dropout(x)
        x = self.transformer(x)
        return self.to_seq_embedding(x)


# ==============================================================================
# Test
# ==============================================================================

if __name__ == '__main__':
    import time

    model = DeT(seq_len=512, patch_len=64, depth=6, heads=1)
    x = torch.randn(32, 512)

    start = time.time()
    out = model(x)
    elapsed = time.time() - start

    print(f'Input:  {x.shape}')
    print(f'Output: {out.shape}')
    print(f'Params: {sum(p.numel() for p in model.parameters()):,}')
    print(f'Time:   {elapsed*1000:.2f} ms ({elapsed/32*1000:.2f} ms/sample)')
