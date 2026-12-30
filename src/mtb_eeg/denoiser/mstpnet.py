"""MSTP-Net from models/proposed_net.py, noncausal EEGdenoiseNet presets."""
from __future__ import annotations

import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, kernel_size, out_channels, stride):
        super().__init__()
        self.conv1d = nn.Conv1d(1, out_channels, kernel_size, stride=stride, bias=False)

    def forward(self, x):
        return self.conv1d(x).relu()


class Decoder(nn.ConvTranspose1d):
    def forward(self, x):
        return super().forward(x).squeeze(1)


def _norm(channels):
    # Both author presets use "ln", implemented as one-group GroupNorm.
    return nn.GroupNorm(1, channels, eps=1e-8)


class DepthConv1d(nn.Module):
    def __init__(self, channels, kernel, dilation):
        super().__init__()
        hidden = 4 * channels
        self.conv1d = nn.Conv1d(channels, hidden, 1)
        self.dconv1d = nn.Conv1d(
            hidden, hidden, kernel, groups=hidden, dilation=dilation, padding=dilation * (kernel // 2)
        )
        self.res_out = nn.Conv1d(hidden, channels, 1)
        self.nonlinearity1 = nn.PReLU()
        self.nonlinearity2 = nn.PReLU()
        self.reg1 = _norm(hidden)
        self.reg2 = _norm(hidden)

    def forward(self, x):
        x = self.reg1(self.nonlinearity1(self.conv1d(x)))
        return self.res_out(self.reg2(self.nonlinearity2(self.dconv1d(x))))


class TCN(nn.Module):
    def __init__(self, features, hidden, layers, kernel):
        super().__init__()
        self.LN = _norm(features)
        self.BN = nn.Conv1d(features, hidden, 1)
        self.TCN = nn.ModuleList(DepthConv1d(hidden, kernel, 2**i) for i in range(layers))
        self.output = nn.Sequential(nn.PReLU(), nn.Conv1d(hidden, features, 1))

    def forward(self, x):
        x = self.BN(self.LN(x))
        for layer in self.TCN:
            x = x + layer(x)
        return self.output(x)


class Intra_and_Inter_Block(nn.Module):
    def __init__(self, features, hidden, local_layers, global_layers, kernel):
        super().__init__()
        self.TCN_local = TCN(features, hidden, local_layers, kernel)
        self.TCN_global = TCN(features, hidden, global_layers, kernel)
        self.intra_norm = _norm(features)
        self.inter_norm = _norm(features)

    def forward(self, x):
        b, f, k, s = x.shape
        intra = self.TCN_local(x.permute(0, 3, 1, 2).reshape(b * s, f, k))
        intra = intra.view(b, s, f, k).permute(0, 2, 3, 1).contiguous()
        intra = self.intra_norm(intra) + x
        inter = self.TCN_global(intra.transpose(1, 2).reshape(b * k, f, s))
        inter = inter.view(b, k, f, s).transpose(1, 2).contiguous()
        return self.inter_norm(inter) + intra


class Mask_Generator(nn.Module):
    def __init__(self, N, K, stack_num, local_layers, global_layers, F, H, kernel_size):
        super().__init__()
        self.K = K
        self.norm = _norm(N)
        self.conv1d = nn.Conv1d(N, F, 1, bias=False)
        self.dual_tas = nn.ModuleList(
            Intra_and_Inter_Block(F, H, local_layers, global_layers, kernel_size)
            for _ in range(stack_num)
        )
        self.conv2d = nn.Conv2d(F, F, 1)
        self.end_conv1x1 = nn.Conv1d(F, N, 1, bias=False)
        self.prelu = nn.PReLU()
        self.activation = nn.ReLU()
        self.output_gate = nn.Sequential(nn.Conv1d(F, F, 1), nn.Sigmoid())

    def _segmentation(self, x, K):
        b, n, length = x.shape
        hop = K // 2
        gap = K - (hop + length % K) % K
        pad = x.new_zeros((b, n, hop))
        x = torch.cat((pad, x, x.new_zeros((b, n, gap)), pad), dim=2)
        left = x[:, :, :-hop].reshape(b, n, -1, K)
        right = x[:, :, hop:].reshape(b, n, -1, K)
        pairs = torch.cat((left, right), dim=3).view(b, n, -1, K)
        return pairs.transpose(2, 3).contiguous(), gap

    def _over_add(self, x, gap):
        b, n, k, _ = x.shape
        hop = k // 2
        pairs = x.transpose(2, 3).reshape(b, n, -1, 2 * k)
        left = pairs[..., :k].reshape(b, n, -1)[..., hop:]
        right = pairs[..., k:].reshape(b, n, -1)[..., :-hop]
        # The reference sums both halves without an averaging factor.
        return (left + right)[..., :-gap] if gap else left + right

    def forward(self, x):
        x, gap = self._segmentation(self.conv1d(self.norm(x)), self.K)
        for block in self.dual_tas:
            x = block(x)
        x = self._over_add(self.conv2d(self.prelu(x)), gap)
        return self.activation(self.end_conv1x1(self.output_gate(x)))


class MSTPNet(nn.Module):
    def __init__(
        self,
        enc_kernel=30,
        N=256,
        K=20,
        stack_num=4,
        local_layers=6,
        global_layers=3,
        F=256,
        H=256,
        kernel_size=3,
        norm_type="ln",
        preset="emg_eog",
    ):
        super().__init__()
        if preset.lower() == "eog":
            enc_kernel, stack_num = 10, 3
        elif preset.lower() != "emg_eog":
            raise ValueError("Expected emg_eog or eog preset")
        if norm_type != "ln" or K % 2 or enc_kernel % 2 or kernel_size % 2 == 0:
            raise ValueError("Expected ln, even chunk and encoder sizes, and odd TCN kernel")
        self.encoder_kernel_size = enc_kernel
        self.encoder_stride = stride = enc_kernel // 2
        self.encoder = Encoder(enc_kernel, N, stride)
        self.separation = Mask_Generator(N, K, stack_num, local_layers, global_layers, F, H, kernel_size)
        self.decoder = Decoder(N, 1, enc_kernel, stride=stride, bias=False)

    def pad_signal(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)
        k, hop = self.encoder_kernel_size, self.encoder_stride
        rest = k - (hop + x.size(2) % k) % k
        pad = x.new_zeros((x.size(0), 1, hop))
        return torch.cat((pad, x, x.new_zeros((x.size(0), 1, rest)), pad), dim=2), rest

    def forward(self, x):
        padded, rest = self.pad_signal(x)
        features = self.encoder(padded)
        out = self.decoder(self.separation(features) * features)
        hop = self.encoder_stride
        return out[:, hop : -(rest + hop)].contiguous().reshape_as(x)
