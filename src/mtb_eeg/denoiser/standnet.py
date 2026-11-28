"""Pure-PyTorch implementation of STAND-Net (Spiking Temporal Attention Autoencoder).

Faithfully reproduces the official STAND-Net architecture:
  Zhang et al., "STAND-Net: A Spiking Temporal Attention autoeNcoDer Network for
  Efficient EEG Artifact Removal", IEEE JBHI, 2026.

Uses a bit-equivalent pure-PyTorch LIF neuron with ATan surrogate gradient matching
``spikingjelly.clock_driven.neuron.LIFNode(tau=2.0, v_threshold=1.0, v_reset=0.0,
decay_input=True, detach_reset=True)`` so STAND-Net runs in any standard PyTorch
environment without external spikingjelly installation while loading official
``stand_unified`` checkpoints with ``strict=True``.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn

from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass


class _ATanSurrogate(torch.autograd.Function):
    """ATan surrogate spike function matching spikingjelly.clock_driven.surrogate.ATan."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.alpha = float(alpha)
        return (x >= 0.0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (x,) = ctx.saved_tensors
        alpha = ctx.alpha
        denom = 1.0 + (math.pi / 2.0 * alpha * x).pow(2)
        grad_x = grad_output * (alpha / 2.0) / denom
        return grad_x, None


class PureLIFNode(nn.Module):
    """Pure-PyTorch Leaky Integrate-and-Fire node matching spikingjelly clock_driven.LIFNode."""

    def __init__(
        self,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        v_reset: float = 0.0,
        detach_reset: bool = True,
        alpha: float = 2.0,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.v_threshold = float(v_threshold)
        self.v_reset = float(v_reset)
        self.detach_reset = bool(detach_reset)
        self.alpha = float(alpha)
        self.v: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.v = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.v is None:
            v = torch.zeros_like(x)
        else:
            v = self.v
        # decay_input=True, v_reset=0.0 matches spikingjelly default:
        v = v + (x - v) / self.tau
        spike = _ATanSurrogate.apply(v - self.v_threshold, self.alpha)
        spike_d = spike.detach() if self.detach_reset else spike
        self.v = (1.0 - spike_d) * v
        return spike


class SNNSpikeAttention(nn.Module):
    """Spike-rate temporal attention block (official STAND-Net)."""

    def __init__(self, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        del channels
        self.conv = nn.Conv1d(
            1, 1, kernel_size=kernel_size, padding=(kernel_size - 1) // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor, spike_rates: torch.Tensor) -> torch.Tensor:
        avg_spike = torch.mean(spike_rates, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(avg_spike))
        return x * attn.expand_as(x)


class SNNConvBlock(nn.Module):
    """Conv1d + BatchNorm1d + T-step static-current LIF rate coding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.2,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            padding=self.padding,
            dilation=dilation,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.lif = PureLIFNode(
            tau=tau, v_threshold=v_threshold, detach_reset=detach_reset
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, T: int = 8, return_spike_rates: bool = False
    ):
        conv_out = self.bn(self.conv(x))
        # Exact closed-form static-current LIF spike rate in eval mode for default
        # (T=8, tau=2.0, v_threshold=1.0, v_reset=0.0): bit-identical to the 8-step loop
        # while avoiding 8x temporal tensor allocations (~3-4x faster GPU inference).
        if (
            not self.training
            and T == 8
            and self.lif.tau == 2.0
            and self.lif.v_threshold == 1.0
            and self.lif.v_reset == 0.0
        ):
            c = conv_out.float()
            rate = (
                (c >= (256.0 / 255.0)).to(conv_out.dtype)
                + (c >= (16.0 / 15.0)).to(conv_out.dtype)
                + 2.0 * (c >= (4.0 / 3.0)).to(conv_out.dtype)
                + 4.0 * (c >= 2.0).to(conv_out.dtype)
            ) * 0.125
            out = self.dropout(rate)
            if return_spike_rates:
                return out, rate
            return out

        self.lif.reset()
        spk_sum = torch.zeros_like(conv_out)
        for _ in range(T):
            spk_sum = spk_sum + self.lif(conv_out)
        self.lif.reset()
        rate = spk_sum / float(T)
        out = self.dropout(rate)
        if return_spike_rates:
            return out, rate
        return out


class SNNResidualBlock(nn.Module):
    """Decoder residual block without spike attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.2,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        self.snn_conv1 = SNNConvBlock(
            in_channels, out_channels, kernel_size, dilation, dropout, tau, v_threshold, detach_reset
        )
        self.snn_conv2 = SNNConvBlock(
            out_channels, out_channels, kernel_size, dilation, dropout, tau, v_threshold, detach_reset
        )
        self.downsample: Optional[nn.Sequential] = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor, T: int = 8) -> torch.Tensor:
        residual = x
        out = self.snn_conv1(x, T)
        out = self.snn_conv2(out, T)
        if self.downsample is not None:
            residual = self.downsample(residual)
        return out + residual

    def reset(self) -> None:
        self.snn_conv1.lif.reset()
        self.snn_conv2.lif.reset()


class SNNResidualBlockWithSpikeAttention(nn.Module):
    """Encoder residual block with spike-rate attention."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        dropout: float = 0.2,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        detach_reset: bool = True,
    ) -> None:
        super().__init__()
        self.snn_conv1 = SNNConvBlock(
            in_channels, out_channels, kernel_size, dilation, dropout, tau, v_threshold, detach_reset
        )
        self.snn_conv2 = SNNConvBlock(
            out_channels, out_channels, kernel_size, dilation, dropout, tau, v_threshold, detach_reset
        )
        self.attention = SNNSpikeAttention(out_channels)
        self.downsample: Optional[nn.Sequential] = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor, T: int = 8) -> torch.Tensor:
        residual = x
        out = self.snn_conv1(x, T)
        out, spike_rates = self.snn_conv2(out, T, return_spike_rates=True)
        out = self.attention(out, spike_rates)
        if self.downsample is not None:
            residual = self.downsample(residual)
        return out + residual

    def reset(self) -> None:
        self.snn_conv1.lif.reset()
        self.snn_conv2.lif.reset()


class STANDNet(nn.Module):
    """Official STAND-Net SNN Autoencoder (48.48M parameters at default config)."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_channels: Sequence[int] = (64, 128, 256, 512, 1024, 512, 256, 128, 64),
        kernel_size: int = 15,
        tau: float = 2.0,
        v_threshold: float = 1.0,
        detach_reset: bool = True,
        T: int = 8,
    ) -> None:
        super().__init__()
        self.T = int(T)
        self.hidden_channels = tuple(int(c) for c in hidden_channels)
        self.kernel_size = int(kernel_size)
        self.tau = float(tau)
        self.v_threshold = float(v_threshold)

        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()
        num_levels = len(self.hidden_channels)

        in_ch = int(input_size)
        for i in range(num_levels // 2 + 1):
            out_ch = self.hidden_channels[i]
            dilation = 2 ** i
            self.encoder_layers.append(
                SNNResidualBlockWithSpikeAttention(
                    in_ch, out_ch, self.kernel_size, dilation,
                    tau=self.tau, v_threshold=self.v_threshold, detach_reset=detach_reset,
                )
            )
            in_ch = out_ch

        for i in range(num_levels // 2 + 1, num_levels):
            out_ch = self.hidden_channels[i]
            dilation = 2 ** (num_levels - i - 1)
            self.decoder_layers.append(
                SNNResidualBlock(
                    in_ch, out_ch, self.kernel_size, dilation,
                    tau=self.tau, v_threshold=self.v_threshold, detach_reset=detach_reset,
                )
            )
            in_ch = out_ch

        self.output_layer = nn.Conv1d(self.hidden_channels[-1], int(input_size), kernel_size=1)

    def forward(self, x: torch.Tensor, T: Optional[int] = None) -> torch.Tensor:
        steps = self.T if T is None else int(T)
        squeeze_out = False
        if x.ndim == 2:
            x = x.unsqueeze(1)
            squeeze_out = True
        for layer in self.encoder_layers:
            x = layer(x, steps)
        for layer in self.decoder_layers:
            x = layer(x, steps)
        out = self.output_layer(x)
        return out.squeeze(1) if squeeze_out else out

    def reset(self) -> None:
        for layer in self.encoder_layers:
            layer.reset()
        for layer in self.decoder_layers:
            layer.reset()


def load_standnet_state_dict(model: STANDNet, ckpt_path: Path, device: torch.device) -> STANDNet:
    """Load either raw STANDNet state_dict or wrapped ``stand_unified`` checkpoint."""
    ck = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if isinstance(ck, dict):
        sd = ck.get("state_dict", ck.get("model_state_dict", ck))
    else:
        sd = ck
    cleaned = {}
    for k, v in sd.items():
        if k.startswith("network."):
            cleaned[k[len("network."):]] = v
        elif k.startswith("module."):
            cleaned[k[len("module."):]] = v
        else:
            cleaned[k] = v
    model.load_state_dict(cleaned, strict=True)
    return model


def _resample_last_axis(
    x: np.ndarray, src_sfreq: float, dst_sfreq: float, target_len: Optional[int] = None
) -> np.ndarray:
    if abs(float(src_sfreq) - float(dst_sfreq)) < 1e-6:
        return np.asarray(x, dtype=np.float32)
    src_i = int(round(src_sfreq * 100))
    dst_i = int(round(dst_sfreq * 100))
    g = math.gcd(src_i, dst_i)
    out = resample_poly(np.asarray(x, dtype=np.float64), dst_i // g, src_i // g, axis=-1).astype(np.float32)
    if target_len is not None:
        if out.shape[-1] > target_len:
            out = out[..., :target_len]
        elif out.shape[-1] < target_len:
            out = np.pad(out, ((0, 0), (0, 0), (0, target_len - out.shape[-1])), mode="edge")
    return out


class STANDNetDenoiser(BaseDenoiser):
    """MTB-EEG plugin wrapper for STAND-Net (supports both oracle-artifact and blind modes)."""

    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model: Optional[STANDNet] = None,
        *,
        checkpoint_map: Optional[Dict[str, Path]] = None,
        name: str = "STAND_Net",
        device: str = "cuda",
        denoiser_sfreq: Optional[float] = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        norm_mode: str = "per_channel",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        batch_windows: int = 128,
        use_amp: bool = True,
    ) -> None:
        if model is None and not checkpoint_map:
            raise ValueError("Provide either a blind STANDNet model or an oracle checkpoint_map")
        self.name = name
        self.device = device
        self.mode = "blind" if model is not None else "oracle_artifact"
        self._blind_model = model
        self._checkpoint_map = {k: Path(v) for k, v in checkpoint_map.items()} if checkpoint_map else {}
        self._cache: Dict[str, STANDNet] = {}
        self.denoiser_sfreq = float(denoiser_sfreq) if denoiser_sfreq is not None else None
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.norm_mode = str(norm_mode)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.passband_order = int(passband_order)
        self.batch_windows = int(batch_windows)
        self.use_amp = bool(use_amp)

    def _get_model(self, artifact_type: Optional[str]) -> STANDNet:
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        if self._blind_model is not None:
            self._blind_model.to(dev).eval()
            return self._blind_model
        if not artifact_type or artifact_type not in self._checkpoint_map:
            raise ValueError(
                f"STANDNetDenoiser oracle mode requires artifact_type in {sorted(self._checkpoint_map)}, got {artifact_type!r}"
            )
        if artifact_type not in self._cache:
            m = STANDNet().to(dev)
            load_standnet_state_dict(m, self._checkpoint_map[artifact_type], dev)
            m.eval()
            self._cache[artifact_type] = m
        return self._cache[artifact_type]

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del channel_names, task
        arr = np.asarray(x, dtype=np.float32)
        orig_len = arr.shape[-1]
        if self.passband_hz is not None:
            arr = apply_zero_phase_bandpass(
                arr, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )

        work_sfreq = self.denoiser_sfreq or float(sfreq)
        work = _resample_last_axis(arr, float(sfreq), work_sfreq)
        model = self._get_model(artifact_type)
        dev = next(model.parameters()).device
        amp_enabled = self.use_amp and dev.type == "cuda"

        if self.norm_mode == "trial_rms":
            scale = np.sqrt(np.mean(np.square(work), axis=(1, 2), keepdims=True))
            scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
            work_in = work / scale
            std_flag = False
        elif self.norm_mode == "per_channel":
            scale = None
            work_in = work
            std_flag = True
        else:
            raise ValueError(f"Unsupported norm_mode: {self.norm_mode!r}")

        def _win_fn(flat_2d: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                inp = torch.from_numpy(np.ascontiguousarray(flat_2d, dtype=np.float32)).to(dev)
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=torch.float16):
                    out = model(inp)
                return out.float().detach().cpu().numpy().astype(np.float32)

        out_work = overlap_add_1d(
            work_in,
            _win_fn,
            window_size=self.window_size,
            hop_size=self.hop_size,
            standardize=std_flag,
            batch_windows=self.batch_windows,
        )
        if scale is not None:
            out_work = (out_work * scale).astype(np.float32)

        out = _resample_last_axis(out_work, work_sfreq, float(sfreq), target_len=orig_len)
        if self.passband_hz is not None:
            out = apply_zero_phase_bandpass(
                out, sfreq=float(sfreq), low_hz=self.passband_hz[0], high_hz=self.passband_hz[1], order=self.passband_order
            )
        return out.astype(np.float32)

    def count_parameters(self) -> Optional[int]:
        if self._blind_model is not None:
            return int(sum(p.numel() for p in self._blind_model.parameters()))
        if self._cache:
            m = next(iter(self._cache.values()))
            return int(sum(p.numel() for p in m.parameters()))
        return 48_483_300

    def save_checkpoint(self, path: Path, extra_meta: Optional[Dict[str, object]] = None) -> None:
        if self._blind_model is None:
            raise RuntimeError("save_checkpoint is only supported for blind STANDNetDenoiser instances")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self._blind_model.state_dict(),
            "model_kwargs": {
                "hidden_channels": list(self._blind_model.hidden_channels),
                "kernel_size": self._blind_model.kernel_size,
                "tau": self._blind_model.tau,
                "v_threshold": self._blind_model.v_threshold,
                "T": self._blind_model.T,
            },
            "wrapper": {
                "denoiser_sfreq": self.denoiser_sfreq,
                "window_size": self.window_size,
                "hop_size": self.hop_size,
                "norm_mode": self.norm_mode,
                "passband_hz": list(self.passband_hz) if self.passband_hz else None,
                "passband_order": self.passband_order,
                "batch_windows": self.batch_windows,
            },
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    def from_checkpoint(
        cls, path: Path, device: str = "cuda", name: Optional[str] = None
    ) -> "STANDNetDenoiser":
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(path), map_location=dev, weights_only=False)
        mk = ck.get("model_kwargs", {})
        model = STANDNet(**mk).to(dev)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        w = ck.get("wrapper", {})
        pb = tuple(w["passband_hz"]) if w.get("passband_hz") is not None else None
        return cls(
            model,
            name=name or "STAND_Net",
            device=device,
            denoiser_sfreq=w.get("denoiser_sfreq", 256.0),
            window_size=int(w.get("window_size", 512)),
            hop_size=int(w.get("hop_size", 256)),
            norm_mode=str(w.get("norm_mode", "per_channel")),
            passband_hz=pb,
            passband_order=int(w.get("passband_order", 4)),
            batch_windows=int(w.get("batch_windows", 128)),
        )

    def clear_cache(self) -> None:
        self._cache.clear()
