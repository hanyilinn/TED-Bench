"""
CT-DCENet: Collaborative Training Deep Convolutional Encoder-Decoder Network
Reference: github-reference/CT-DCENet-master

Architecture:
  1. FeatureLearner: Conv1D → Transformer blocks → multi-scale features [B, C, L']
  2. Multiple Heads (type 0/1): different denoising strategies on shared features
  3. I_Operator: gradient scaling (÷4) for stable training
  4. Ensemble: Linear fusion of heads + supplement network + learnable beta

Simplified training: end-to-end with denoise() forward pass.
"""

import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F
from torch.autograd import Function
from einops.layers.torch import Rearrange


# ==============================================================================
# I_Operator — Gradient scaling
# ==============================================================================

class I_Operator(Function):
    """Custom autograd function that scales backward gradients by 1/4."""
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output / 4


# ==============================================================================
# FeatureLearner — Conv + Transformer cascade
# ==============================================================================

class FeatureLearner(nn.Module):
    """Multi-scale feature extractor: Conv1D → repeated Transformer + Conv blocks.

    Args:
        block_num: number of Transformer+Conv blocks (default: 3)
                   Output channels: 32 * 2^block_num
                   Output length: ceil(L / 2^(block_num+1))
    """
    def __init__(self, block_num=3):
        super().__init__()
        # Initial Conv block
        block = nn.Sequential(
            nn.Conv1d(1, 32, 3, 1, 1), nn.GroupNorm(32, 32), nn.LeakyReLU(0.2),
            nn.Conv1d(32, 32, 3, 1, 1), nn.GroupNorm(32, 32), nn.LeakyReLU(0.2),
            nn.AvgPool1d(2, stride=2),
        )
        block_list = [block]
        in_channels = 32
        for i in range(block_num):
            block = nn.Sequential(
                Rearrange('N C L -> N L C'),
                nn.TransformerEncoderLayer(
                    d_model=in_channels, nhead=8,
                    dim_feedforward=in_channels, batch_first=True
                ),
                Rearrange('N L C -> N C L'),
                nn.Conv1d(in_channels, 2 * in_channels, 3, 2, 1),
                nn.GroupNorm(32, 2 * in_channels),
                nn.LeakyReLU(0.2),
            )
            block_list.append(block)
            in_channels = 2 * in_channels
        self.block_list = nn.Sequential(*block_list)

    def forward(self, x):
        """
        Args:
            x: [N, L]
        Returns:
            [N, C_out, L_out]
        """
        x = torch.unsqueeze(x, dim=1)  # [N, 1, L]
        return self.block_list(x)


# ==============================================================================
# Head — Denoising head (two types)
# ==============================================================================

class Head(nn.Module):
    """Denoising head operating on FeatureLearner output.

    Args:
        signal_len: original EEG segment length (e.g. 512)
        feature_shape: [C, L] output shape from FeatureLearner
        head_type: 0 = depthwise conv + MLP, 1 = standard conv + Linear
    """
    def __init__(self, signal_len, feature_shape, head_type=0):
        super().__init__()
        self.head_type = head_type
        c, l = feature_shape

        if head_type == 0:
            self.process_block = nn.Sequential(
                nn.Conv1d(c, c, l, 1, 0, groups=c),
                nn.GroupNorm(32, c), nn.LeakyReLU(0.2),
                nn.Conv1d(c, c, 1),
                nn.GroupNorm(32, c), nn.LeakyReLU(0.2),
                nn.Flatten()
            )
            self.head = nn.Sequential(
                nn.Linear(c, c),
                nn.GroupNorm(32, c), nn.LeakyReLU(0.2),
                nn.Linear(c, c // 2),
                nn.GroupNorm(32, c // 2), nn.LeakyReLU(0.2),
                nn.Linear(c // 2, signal_len),
            )
        else:
            self.process_block = nn.Sequential(
                nn.Conv1d(c, c, 3, 1, 1), nn.GroupNorm(32, c), nn.LeakyReLU(0.2),
                nn.Conv1d(c, c, 3, 1, 1), nn.GroupNorm(32, c), nn.LeakyReLU(0.2),
                nn.Flatten()
            )
            self.head = nn.Linear(c * l, signal_len)

    def forward(self, x):
        """
        Args:
            x: [N, C, L]
        Returns:
            [N, signal_len]
        """
        h_f = self.process_block(x)
        y = self.head(h_f)
        return y


# ==============================================================================
# CT_DCENet — Full denoising model
# ==============================================================================

class CT_DCENet(nn.Module):
    """CT-DCENet: Collaborative Training Deep Convolutional Encoder-Decoder Network.

    Args:
        signal_len:   EEG segment length (default: 512)
        head_type_list: list of head types, 0=depthwise-MLP, 1=conv-Linear
                        (default: [0, 0, 1, 1])
        block_num:    number of Transformer+Conv blocks in FeatureLearner (default: 3)
    """
    def __init__(self, signal_len=512, head_type_list=None, block_num=3):
        super().__init__()
        if head_type_list is None:
            head_type_list = [0, 0, 1, 1]

        self.signal_len = signal_len
        self.head_num = len(head_type_list)
        self.block_num = block_num

        # Shared feature extractor
        self.feature_learner = FeatureLearner(block_num=block_num)

        # Feature shape after FeatureLearner
        feature_shape = [
            32 * (2 ** block_num),
            math.ceil(signal_len / (2 ** (block_num + 1)))
        ]

        # Multiple denoising heads
        head_list = []
        for head_type in head_type_list:
            head = Head(signal_len, feature_shape, head_type)
            head_list.append(head)
        self.heads = nn.ModuleList(head_list)

        # Fusion layer: learnable linear combination of head outputs
        self.sl = nn.Sequential(
            nn.Linear(self.head_num, 1),
            nn.Flatten()
        )

        # Supplement network: residual correction
        self.supplement = nn.Sequential(
            FeatureLearner(block_num=block_num),
            Head(signal_len, feature_shape, 0)
        )

        # Learnable blend weight
        self.beta = nn.Parameter(torch.randn(size=(1,)))

    def forward(self, x):
        """
        Args:
            x: [N, L]  — noisy EEG
        Returns:
            list of [N, L] — individual head outputs
        """
        # Input normalization (per-sample std)
        if self.training:
            std = x.std(dim=1, keepdim=True).detach()
            x = x / (std + 1e-8)

        feature = self.feature_learner(x)
        fl_out_list = []
        for i in range(self.head_num):
            head_out = self.heads[i](feature)
            fl_out_list.append(I_Operator.apply(head_out))
        return fl_out_list

    def denoise(self, x):
        """
        Full denoising pipeline: heads → fusion → supplement → blend.

        ``x`` is split into row-chunks of ``_INFER_CHUNK`` before running the
        pipeline. The first TransformerEncoderLayer in FeatureLearner attends
        over a length-256 sequence, so one flat batch of many windows
        materializes a giant attention matrix (~2.3 MiB per row); a 128-row
        batch alone peaked >10 GiB and OOM'd on the shared 10 GB cards. Every
        stage of the pipeline (per-sample normalization, heads, fusion,
        supplement, scalar blend) operates strictly per-row, so chunking is
        numerically exact and changes only memory, not the result.

        Args:
            x: [N, L] — noisy EEG (raw, without per-sample normalization)
        Returns:
            [N, L] — denoised EEG
        """
        chunk = getattr(self, "_INFER_CHUNK", 128)
        if x.size(0) <= chunk:
            return self._denoise_rows(x)
        return torch.cat(
            [self._denoise_rows(x[i : i + chunk]) for i in range(0, x.size(0), chunk)],
            dim=0,
        )

    def _denoise_rows(self, x):
        # Per-sample normalization (same as forward)
        std = x.std(dim=1, keepdim=True).detach()
        x_norm = x / (std + 1e-8)

        # Get individual head outputs
        fl_out_list = self.forward(x_norm)

        # Fusion: stack heads → linear combination
        fl_out = torch.stack(fl_out_list, dim=-1)  # [N, L, head_num]
        sl_out = self.sl(fl_out)  # [N, L]

        # Supplement: residual correction
        sup = self.supplement(x_norm - sl_out.detach())

        # Learnable blend
        w = torch.sigmoid(self.beta)
        eegr = sl_out + w * sup

        return eegr


# ==============================================================================
# Test
# ==============================================================================

if __name__ == '__main__':
    import time

    model = CT_DCENet(signal_len=512, head_type_list=[0, 0, 1, 1], block_num=3)
    x = torch.randn(32, 512)

    # Test forward (individual heads)
    head_outs = model(x)
    print(f'Forward: {len(head_outs)} heads, each shape: {head_outs[0].shape}')

    # Test denoise (full pipeline)
    model.eval()
    with torch.no_grad():
        denoised = model.denoise(x)
    print(f'Denoise output: {denoised.shape}')

    params = sum(p.numel() for p in model.parameters())
    print(f'Parameters: {params:,}')

    # Timing
    start = time.time()
    for _ in range(10):
        model.eval()
        with torch.no_grad():
            model.denoise(x)
    elapsed = time.time() - start
    print(f'Inference time: {elapsed / 10 * 1000:.2f} ms/batch ({elapsed / 320 * 1000:.2f} ms/sample)')
