"""Faithful PyTorch implementation of EEGDfus (Conditional Diffusion EEG Denoiser).

Ported directly from the official repository https://github.com/XYH0118/EEGDfus:
  Xiao-Yang Huang, Chang Li, Aiping Liu, and Xun Chen,
  "EEGDfus: A Conditional Diffusion Model for Fine-Grained EEG Denoising",
  IEEE Journal of Biomedical and Health Informatics (JBHI), 2025.

Supports both official stochastic DDPM reverse sampling and deterministic DDIM
sampling (fixed RNG seed) for reproducible, fast downstream benchmarking.
"""
from __future__ import annotations

import math
from math import log as ln
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F

from mtb_eeg.denoiser.base import BaseDenoiser, overlap_add_1d
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass


class _KaimingConv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)


class PositionalEncoding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, noise_level: torch.Tensor) -> torch.Tensor:
        noise_level = noise_level.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=noise_level.dtype, device=noise_level.device) / float(count)
        encoding = noise_level.unsqueeze(1) * torch.exp(-ln(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)


class _MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 512, d_k: int = 64, n_heads: int = 1) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_k = int(d_k)
        self.n_heads = int(n_heads)
        self.W_Q = nn.Linear(self.d_model, self.d_k * self.n_heads, bias=False)
        self.W_K = nn.Linear(self.d_model, self.d_k * self.n_heads, bias=False)
        self.W_V = nn.Linear(self.d_model, self.d_k * self.n_heads, bias=False)
        self.fc = nn.Linear(self.n_heads * self.d_k, self.d_model, bias=False)
        self.ln = nn.LayerNorm(self.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        bsz = x.size(0)
        q = self.W_Q(x).view(bsz, -1, self.n_heads, self.d_k).transpose(1, 2)
        k = self.W_K(x).view(bsz, -1, self.n_heads, self.d_k).transpose(1, 2)
        v = self.W_V(x).view(bsz, -1, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.d_k)
        attn = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, -1, self.n_heads * self.d_k)
        return self.ln(self.fc(ctx) + residual)


class _PoswiseFFN(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 512) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.ln = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ln(self.fc(x) + x)


class _EncoderLayer(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 512, d_k: int = 64, n_heads: int = 1) -> None:
        super().__init__()
        self.enc_self_attn = _MultiHeadAttention(d_model=d_model, d_k=d_k, n_heads=n_heads)
        self.pos_ffn = _PoswiseFFN(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos_ffn(self.enc_self_attn(x))


class _FiLM(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int = 1) -> None:
        super().__init__()
        self.fc_gamma = nn.Linear(condition_dim, input_dim)
        self.fc_beta = nn.Linear(condition_dim, input_dim)

    def forward(self, x: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        gamma = self.fc_gamma(condition)
        beta = self.fc_beta(condition)
        return gamma * x + beta


class EEGDfusBackbone(nn.Module):
    """Official EEGDfus Dual-Branch CNN-Transformer noise-prediction backbone."""

    def __init__(self, feats: int = 64, signal_length: int = 512, d_ff: int = 512, d_k: int = 64, n_heads: int = 1) -> None:
        super().__init__()
        self.feats = int(feats)
        self.signal_length = int(signal_length)
        self.stream_x = nn.ModuleList([
            nn.Sequential(
                _KaimingConv1d(1, self.feats, 3, padding=1),
                _KaimingConv1d(self.feats, self.feats, 3, padding=1),
            ),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
        ])
        self.stream_cond = nn.ModuleList([
            nn.Sequential(
                _KaimingConv1d(1, self.feats, 3, padding=1),
                _KaimingConv1d(self.feats, self.feats, 3, padding=1),
            ),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
            _EncoderLayer(d_model=self.signal_length, d_ff=d_ff, d_k=d_k, n_heads=n_heads),
        ])
        self.embed = PositionalEncoding(self.feats)
        self.bridge = nn.ModuleList([
            _FiLM(self.signal_length, 1) for _ in range(4)
        ])
        self.conv_out = nn.Sequential(
            _KaimingConv1d(self.feats, self.feats, 3, padding=1),
            _KaimingConv1d(self.feats, 1, 3, padding=1),
        )

    def forward(self, x: torch.Tensor, cond: torch.Tensor, noise_scale: torch.Tensor) -> torch.Tensor:
        noise_embed = self.embed(noise_scale)
        xs = []
        for layer, br in zip(self.stream_x, self.bridge):
            x = layer(x)
            xs.append(br(x, noise_embed))
        for feat_x, layer in zip(xs, self.stream_cond):
            cond = layer(cond) + feat_x
        return self.conv_out(cond)


def _make_beta_schedule(
    schedule: str = "quadratic",
    n_timesteps: int = 50,
    start: float = 0.001,
    end: float = 0.2,
) -> np.ndarray:
    if schedule == "linear":
        betas = np.linspace(start, end, n_timesteps, dtype=np.float64)
    elif schedule in ("quadratic", "quad"):
        betas = np.linspace(start ** 0.5, end ** 0.5, n_timesteps, dtype=np.float64) ** 2
    elif schedule == "cosine":
        t = np.linspace(0.0, n_timesteps, n_timesteps + 1, dtype=np.float64)
        ac = np.cos((t / n_timesteps + 0.008) * np.pi / 2.0) ** 2
        betas = 1.0 - ac[1:] / ac[:-1]
        betas = betas / betas.max() * (end - start) + start
    elif schedule == "sigmoid":
        s = np.linspace(-6.0, 6.0, n_timesteps, dtype=np.float64)
        betas = (1.0 / (1.0 + np.exp(-s))) * (end - start) + start
    else:
        raise ValueError(f"Unsupported diffusion schedule: {schedule!r}")
    return betas.astype(np.float32)


class EEGDfusDDPM(nn.Module):
    """Conditional DDPM / DDIM wrapper for EEGDfus."""

    def __init__(
        self,
        feats: int = 64,
        signal_length: int = 512,
        num_steps: int = 50,
        beta_start: float = 0.001,
        beta_end: float = 0.2,
        schedule: str = "quadratic",
    ) -> None:
        super().__init__()
        self.feats = int(feats)
        self.signal_length = int(signal_length)
        self.num_steps = int(num_steps)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.schedule = str(schedule)

        self.model = EEGDfusBackbone(feats=self.feats, signal_length=self.signal_length)

        betas = _make_beta_schedule(self.schedule, self.num_steps, self.beta_start, self.beta_end)
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])
        sqrt_alphas_cumprod_prev = np.sqrt(np.append(1.0, alphas_cumprod))

        self.register_buffer("betas", torch.tensor(betas, dtype=torch.float32))
        self.register_buffer("alphas_cumprod", torch.tensor(alphas_cumprod, dtype=torch.float32))
        self.register_buffer("alphas_cumprod_prev", torch.tensor(alphas_cumprod_prev, dtype=torch.float32))
        self.register_buffer("sqrt_alphas_cumprod_prev", torch.tensor(sqrt_alphas_cumprod_prev, dtype=torch.float32))
        self.register_buffer("sqrt_alphas_cumprod", torch.tensor(np.sqrt(alphas_cumprod), dtype=torch.float32))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.tensor(np.sqrt(1.0 - alphas_cumprod), dtype=torch.float32))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.tensor(np.sqrt(1.0 / alphas_cumprod), dtype=torch.float32))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.tensor(np.sqrt(1.0 / alphas_cumprod - 1.0), dtype=torch.float32))

        post_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_log_variance_clipped", torch.tensor(np.log(np.maximum(post_var, 1e-20)), dtype=torch.float32))
        self.register_buffer("posterior_mean_coef1", torch.tensor(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod), dtype=torch.float32))
        self.register_buffer("posterior_mean_coef2", torch.tensor((1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod), dtype=torch.float32))

    def training_loss(
        self,
        clean: torch.Tensor,
        noisy: torch.Tensor,
        return_x0_hat: bool = False,
    ):
        """Official EEGDfus continuous-noise-level conditional L1 diffusion loss."""
        if clean.ndim == 2:
            clean = clean.unsqueeze(1)
        if noisy.ndim == 2:
            noisy = noisy.unsqueeze(1)
        bsz = clean.size(0)
        device = clean.device
        t = torch.randint(1, self.num_steps + 1, (bsz,), device=device)
        lo = self.sqrt_alphas_cumprod_prev[t - 1]
        hi = self.sqrt_alphas_cumprod_prev[t]
        u = torch.rand(bsz, device=device, dtype=clean.dtype)
        sqrt_alpha = (lo + u * (hi - lo)).view(bsz, 1)

        eps = torch.randn_like(clean)
        sa = sqrt_alpha.view(bsz, 1, 1)
        x_t = sa * clean + torch.sqrt(torch.clamp(1.0 - sa * sa, min=1e-12)) * eps
        eps_pred = self.model(x_t, noisy, sqrt_alpha)
        loss = F.l1_loss(eps_pred, eps)
        if return_x0_hat:
            x0_hat = (x_t - torch.sqrt(torch.clamp(1.0 - sa * sa, min=1e-12)) * eps_pred) / torch.clamp(sa, min=1e-4)
            return loss, x0_hat
        return loss

    @torch.no_grad()
    def denoise_ddpm(
        self,
        noisy: torch.Tensor,
        seed: Optional[int] = 0,
        use_amp: bool = True,
    ) -> torch.Tensor:
        """Official stochastic DDPM reverse sampling."""
        squeeze = noisy.ndim == 2
        if squeeze:
            noisy = noisy.unsqueeze(1)
        dev = noisy.device
        bsz = noisy.size(0)
        gen = None
        if seed is not None:
            gen = torch.Generator(device=dev)
            gen.manual_seed(int(seed))
        cur_x = torch.randn(noisy.shape, device=dev, dtype=noisy.dtype, generator=gen)
        amp_on = use_amp and dev.type == "cuda"
        amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16
        for t in range(self.num_steps - 1, -1, -1):
            noise_level = self.sqrt_alphas_cumprod_prev[t + 1].expand(bsz, 1)
            with torch.amp.autocast("cuda", enabled=amp_on, dtype=amp_dtype):
                eps = self.model(cur_x, noisy, noise_level)
            eps = eps.float()
            x0 = self.sqrt_recip_alphas_cumprod[t] * cur_x - self.sqrt_recipm1_alphas_cumprod[t] * eps
            x0 = x0.clamp(-25.0, 25.0)
            mean = self.posterior_mean_coef1[t] * x0 + self.posterior_mean_coef2[t] * cur_x
            if t > 0:
                z = torch.randn(noisy.shape, device=dev, dtype=cur_x.dtype, generator=gen)
                cur_x = mean + z * torch.exp(0.5 * self.posterior_log_variance_clipped[t])
            else:
                cur_x = mean
        return cur_x.squeeze(1) if squeeze else cur_x

    @torch.no_grad()
    def denoise_ddim(
        self,
        noisy: torch.Tensor,
        ddim_steps: int = 25,
        eta: float = 1.0,
        k_avg: int = 2,
        seed: Optional[int] = 0,
        use_amp: bool = True,
    ) -> torch.Tensor:
        """Generalized DDIM reverse sampling (Song et al., ICLR 2021 Eq. 12) with K-sample MMSE averaging.

        Defaults to 25-step stochastic DDIM (``eta=1.0``) averaged over ``k_avg=2`` independent
        reverse draws (50 total NFEs, matching the official 50-step DDPM compute budget while
        avoiding deterministic ODE manifold drift under L1 diffusion training and reducing
        per-channel posterior variance).
        """
        squeeze = noisy.ndim == 2
        if squeeze:
            noisy = noisy.unsqueeze(1)
        dev = noisy.device
        bsz = noisy.size(0)
        k_draws = max(1, int(k_avg))
        gens = None
        if seed is not None:
            gens = []
            for d in range(k_draws):
                g = torch.Generator(device=dev)
                g.manual_seed(int(seed) + d * 1000)
                gens.append(g)

        def _sample_noise() -> torch.Tensor:
            if gens is None:
                return torch.randn((k_draws * bsz, 1, noisy.shape[-1]), device=dev, dtype=noisy.dtype)
            return torch.cat(
                [torch.randn(noisy.shape, device=dev, dtype=noisy.dtype, generator=g) for g in gens],
                dim=0,
            )

        cur_x = _sample_noise()
        cond = noisy.repeat(k_draws, 1, 1) if k_draws > 1 else noisy
        amp_on = use_amp and dev.type == "cuda"
        amp_dtype = torch.bfloat16 if (amp_on and torch.cuda.is_bf16_supported()) else torch.float16

        n_steps = max(1, min(int(ddim_steps), self.num_steps))
        idx = np.linspace(self.num_steps - 1, 0, n_steps, dtype=int).tolist()
        eta_val = float(eta)
        for k, t in enumerate(idx):
            noise_level = self.sqrt_alphas_cumprod_prev[t + 1].expand(k_draws * bsz, 1)
            with torch.amp.autocast("cuda", enabled=amp_on, dtype=amp_dtype):
                eps = self.model(cur_x, cond, noise_level)
            eps = eps.float()
            at = self.alphas_cumprod[t]
            sqrt_at = self.sqrt_alphas_cumprod[t]
            sqrt_1m_at = self.sqrt_one_minus_alphas_cumprod[t]
            x0 = (cur_x - sqrt_1m_at * eps) / torch.clamp(sqrt_at, min=1e-6)
            x0 = x0.clamp(-25.0, 25.0)
            if k == len(idx) - 1:
                cur_x = x0
            else:
                t_prev = idx[k + 1]
                if eta_val > 0.0:
                    at_prev = self.alphas_cumprod[t_prev]
                    sigma = eta_val * torch.sqrt(
                        torch.clamp((1.0 - at_prev) / (1.0 - at) * (1.0 - at / at_prev), min=0.0)
                    )
                    dir_xt = torch.sqrt(torch.clamp(1.0 - at_prev - sigma * sigma, min=0.0)) * eps
                    cur_x = torch.sqrt(at_prev) * x0 + dir_xt + sigma * _sample_noise()
                else:
                    cur_x = self.sqrt_alphas_cumprod[t_prev] * x0 + self.sqrt_one_minus_alphas_cumprod[t_prev] * eps
        if k_draws > 1:
            cur_x = cur_x.view(k_draws, bsz, 1, noisy.shape[-1]).mean(dim=0)
        return cur_x.squeeze(1) if squeeze else cur_x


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


class EEGDfusDenoiser(BaseDenoiser):
    """MTB-EEG plugin wrapper for EEGDfus (supports both oracle-artifact and blind modes)."""

    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        model: Optional[EEGDfusDDPM] = None,
        *,
        checkpoint_map: Optional[Dict[str, Path]] = None,
        name: str = "EEGDfus",
        device: str = "cuda",
        denoiser_sfreq: Optional[float] = 256.0,
        window_size: int = 512,
        hop_size: int = 256,
        norm_mode: str = "per_channel",
        passband_hz: Optional[Tuple[float, float]] = None,
        passband_order: int = 4,
        sampler: str = "ddim",
        ddim_steps: int = 25,
        ddim_eta: float = 1.0,
        ddim_k_avg: int = 2,
        sample_seed: int = 0,
        batch_windows: int = 256,
        use_amp: bool = True,
    ) -> None:
        if model is None and not checkpoint_map:
            raise ValueError("Provide either a blind EEGDfusDDPM model or an oracle checkpoint_map")
        self.name = name
        self.device = device
        self.mode = "blind" if model is not None else "oracle_artifact"
        self._blind_model = model
        self._checkpoint_map = {k: Path(v) for k, v in checkpoint_map.items()} if checkpoint_map else {}
        self._cache: Dict[str, EEGDfusDDPM] = {}
        self.denoiser_sfreq = float(denoiser_sfreq) if denoiser_sfreq is not None else None
        self.window_size = int(window_size)
        self.hop_size = int(hop_size)
        self.norm_mode = str(norm_mode)
        self.passband_hz = tuple(passband_hz) if passband_hz is not None else None
        self.passband_order = int(passband_order)
        self.sampler = str(sampler)
        self.ddim_steps = int(ddim_steps)
        self.ddim_eta = float(ddim_eta)
        self.ddim_k_avg = int(ddim_k_avg)
        self.sample_seed = int(sample_seed)
        self.batch_windows = int(batch_windows)
        self.use_amp = bool(use_amp)

    def _get_model(self, artifact_type: Optional[str]) -> EEGDfusDDPM:
        dev = torch.device(self.device if torch.cuda.is_available() else "cpu")
        if self._blind_model is not None:
            self._blind_model.to(dev).eval()
            return self._blind_model
        if not artifact_type or artifact_type not in self._checkpoint_map:
            raise ValueError(
                f"EEGDfusDenoiser oracle mode requires artifact_type in {sorted(self._checkpoint_map)}, got {artifact_type!r}"
            )
        if artifact_type not in self._cache:
            ck = torch.load(str(self._checkpoint_map[artifact_type]), map_location=dev, weights_only=False)
            mk = ck.get("model_kwargs", {})
            m = EEGDfusDDPM(**mk).to(dev)
            sd = ck.get("ema_state_dict") or ck.get("state_dict") or ck
            m.load_state_dict(sd, strict=True)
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
                if self.sampler == "ddpm":
                    out = model.denoise_ddpm(inp, seed=self.sample_seed, use_amp=self.use_amp)
                else:
                    out = model.denoise_ddim(
                        inp,
                        ddim_steps=self.ddim_steps,
                        eta=self.ddim_eta,
                        k_avg=self.ddim_k_avg,
                        seed=self.sample_seed,
                        use_amp=self.use_amp,
                    )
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
        return int(sum(p.numel() for p in EEGDfusDDPM().parameters()))

    def save_checkpoint(
        self,
        path: Path,
        ema_state_dict: Optional[Dict[str, torch.Tensor]] = None,
        extra_meta: Optional[Dict[str, object]] = None,
    ) -> None:
        if self._blind_model is None:
            raise RuntimeError("save_checkpoint is only supported for blind EEGDfusDenoiser instances")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self._blind_model.state_dict(),
            "ema_state_dict": ema_state_dict,
            "model_kwargs": {
                "feats": self._blind_model.feats,
                "signal_length": self._blind_model.signal_length,
                "num_steps": self._blind_model.num_steps,
                "beta_start": self._blind_model.beta_start,
                "beta_end": self._blind_model.beta_end,
                "schedule": self._blind_model.schedule,
            },
            "wrapper": {
                "denoiser_sfreq": self.denoiser_sfreq,
                "window_size": self.window_size,
                "hop_size": self.hop_size,
                "norm_mode": self.norm_mode,
                "passband_hz": list(self.passband_hz) if self.passband_hz else None,
                "passband_order": self.passband_order,
                "sampler": self.sampler,
                "ddim_steps": self.ddim_steps,
                "ddim_eta": self.ddim_eta,
                "ddim_k_avg": self.ddim_k_avg,
                "sample_seed": self.sample_seed,
                "batch_windows": self.batch_windows,
            },
            "extra_meta": extra_meta or {},
        }
        torch.save(payload, str(path))

    @classmethod
    def from_checkpoint(
        cls,
        path: Path,
        device: str = "cuda",
        name: Optional[str] = None,
        sampler: Optional[str] = None,
        ddim_steps: Optional[int] = None,
        ddim_eta: Optional[float] = None,
        ddim_k_avg: Optional[int] = None,
    ) -> "EEGDfusDenoiser":
        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        ck = torch.load(str(path), map_location=dev, weights_only=False)
        mk = ck.get("model_kwargs", {})
        model = EEGDfusDDPM(**mk).to(dev)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        w = ck.get("wrapper", {})
        pb = tuple(w["passband_hz"]) if w.get("passband_hz") is not None else None
        return cls(
            model,
            name=name or "EEGDfus",
            device=device,
            denoiser_sfreq=w.get("denoiser_sfreq", 256.0),
            window_size=int(w.get("window_size", 512)),
            hop_size=int(w.get("hop_size", 256)),
            norm_mode=str(w.get("norm_mode", "per_channel")),
            passband_hz=pb,
            passband_order=int(w.get("passband_order", 4)),
            sampler=sampler or str(w.get("sampler", "ddim")),
            ddim_steps=int(ddim_steps if ddim_steps is not None else w.get("ddim_steps", 25)),
            ddim_eta=float(ddim_eta if ddim_eta is not None else w.get("ddim_eta", 1.0)),
            ddim_k_avg=int(ddim_k_avg if ddim_k_avg is not None else w.get("ddim_k_avg", 2)),
            sample_seed=int(w.get("sample_seed", 0)),
            batch_windows=int(w.get("batch_windows", 256)),
        )

    def clear_cache(self) -> None:
        self._cache.clear()
