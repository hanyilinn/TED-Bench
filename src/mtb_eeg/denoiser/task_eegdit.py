"""TaskEEGDiT DDPM with the short-term forecast path from the bundled TimeMixer.

The predictor uses five scales, channel mixing, and no calendar features.
Only the task-conditioned variant constructs the prototype FiLM branch.
"""
from __future__ import annotations

from math import log

import torch
from torch import nn
import torch.nn.functional as F


class Normalize(nn.Module):
    """Affine RevIN from StandardNorm.py, keeping statistics local to each call."""

    def __init__(self, channels):
        super().__init__()
        self.eps = 1e-5
        self.affine_weight = nn.Parameter(torch.ones(channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        x = x.float()
        mean = x.mean(1, keepdim=True).detach()
        std = (x.var(1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
        return (x - mean) / std * self.affine_weight + self.affine_bias, (mean, std)

    def denormalize(self, x, stats):
        mean, std = stats
        x = (x - self.affine_bias) / (self.affine_weight + self.eps**2)
        return x * std + mean


class TokenEmbedding(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.tokenConv = nn.Conv1d(channels, width, 3, padding=1, padding_mode="circular", bias=False)
        nn.init.kaiming_normal_(self.tokenConv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x):
        return self.tokenConv(x.transpose(1, 2)).transpose(1, 2)


class DataEmbedding(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.value_embedding = TokenEmbedding(channels, width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.dropout(self.value_embedding(x))


def _decompose(x):
    # Autoformer series_decomp, with two copies of each endpoint.
    padded = F.pad(x.transpose(1, 2), (2, 2), mode="replicate")
    trend = F.avg_pool1d(padded, 5, stride=1).transpose(1, 2)
    return x - trend, trend


def _scale_mlp(source, target):
    return nn.Sequential(nn.Linear(source, target), nn.GELU(), nn.Linear(target, target))


class MultiScaleSeasonMixing(nn.Module):
    def __init__(self, lengths):
        super().__init__()
        self.down_sampling_layers = nn.ModuleList(_scale_mlp(a, b) for a, b in zip(lengths, lengths[1:]))

    def forward(self, season):
        out = [season[0]]
        for layer, low in zip(self.down_sampling_layers, season[1:]):
            out.append(low + layer(out[-1]))
        return out


class MultiScaleTrendMixing(nn.Module):
    def __init__(self, lengths):
        super().__init__()
        self.up_sampling_layers = nn.ModuleList(
            _scale_mlp(a, b) for a, b in zip(lengths[::-1], lengths[-2::-1])
        )

    def forward(self, trend):
        out = [trend[-1]]
        for layer, high in zip(self.up_sampling_layers, trend[-2::-1]):
            out.append(high + layer(out[-1]))
        return out[::-1]


class PastDecomposableMixing(nn.Module):
    def __init__(self, lengths, width):
        super().__init__()
        self.cross_layer = nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, width))
        self.mixing_multi_scale_season = MultiScaleSeasonMixing(lengths)
        self.mixing_multi_scale_trend = MultiScaleTrendMixing(lengths)

    def forward(self, scales):
        seasons, trends = [], []
        for x in scales:
            season, trend = _decompose(x)
            seasons.append(self.cross_layer(season).transpose(1, 2))
            trends.append(self.cross_layer(trend).transpose(1, 2))
        seasons = self.mixing_multi_scale_season(seasons)
        trends = self.mixing_multi_scale_trend(trends)
        return [(s + t).transpose(1, 2) for s, t in zip(seasons, trends)]


class TimeMixer(nn.Module):
    def __init__(self, feats):
        super().__init__()
        lengths = (512, 256, 128, 64, 32)
        width = 128
        self.pdm_blocks = nn.ModuleList(PastDecomposableMixing(lengths, width) for _ in range(3))
        self.enc_embedding = DataEmbedding(feats, width)
        self.normalize_layers = nn.ModuleList(Normalize(feats) for _ in lengths)
        self.predict_layers = nn.ModuleList(nn.Linear(n, 512) for n in lengths)
        self.projection_layer = nn.Linear(width, feats)
        self.out_res_layers = nn.ModuleList(nn.Linear(n, n) for n in lengths)
        self.regression_layers = nn.ModuleList(nn.Linear(n, 512) for n in lengths)

    def forward(self, x):
        scales, residuals = [], []
        for i, norm in enumerate(self.normalize_layers):
            if i:
                x = F.avg_pool1d(x.transpose(1, 2), 2).transpose(1, 2)
            normalized, stats = norm(x)
            if i == 0:
                original_stats = stats
            season, trend = _decompose(normalized)
            scales.append(self.enc_embedding(season))
            residuals.append(trend.transpose(1, 2))
        for block in self.pdm_blocks:
            scales = block(scales)
        forecasts = []
        for i, encoded in enumerate(scales):
            y = self.predict_layers[i](encoded.transpose(1, 2)).transpose(1, 2)
            residual = self.regression_layers[i](self.out_res_layers[i](residuals[i]))
            forecasts.append(self.projection_layer(y) + residual.transpose(1, 2))
        out = torch.stack(forecasts, dim=-1).sum(-1)
        return self.normalize_layers[0].denormalize(out, original_stats)


class Fusion1(nn.Module):
    """Original local-global feature fusion used by the TimeMixer predictor."""

    def __init__(self, dim, r=2):
        super(Fusion1, self).__init__()
        self.local_att = nn.Sequential(
            nn.Conv1d(dim, dim // r, kernel_size=1),
            nn.GroupNorm(1, dim // r, eps=1e-08),
            nn.ReLU(inplace=True),
        )
        self.global_att = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(dim, dim // r, kernel_size=1),
            nn.GroupNorm(1, dim // r, eps=1e-08),
            nn.ReLU(inplace=True),
        )

        self.p1 = nn.Sequential(
            nn.Conv1d(dim // r, dim, kernel_size=1),
            nn.GroupNorm(1, dim, eps=1e-08),
        )
        self.p2 = nn.Sequential(
            nn.Conv1d(dim // r, dim, kernel_size=1),
            nn.GroupNorm(1, dim, eps=1e-08),
        )

    def forward(self, x, residual):
        xa = x + residual
        xl = self.local_att(xa)
        xg = self.global_att(xa)
        xlg = xl + xg
        return x * self.p1(xlg) + residual * self.p2(xlg)


class TimestepEncoding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t_scale):
        t_scale = t_scale.view(-1)
        count = self.dim // 2
        step = torch.arange(count, dtype=t_scale.dtype, device=t_scale.device) / count
        encoding = t_scale.unsqueeze(1) * torch.exp(-log(1e4) * step.unsqueeze(0))
        encoding = torch.cat([torch.sin(encoding), torch.cos(encoding)], dim=-1)
        return encoding.unsqueeze(-1)


class Conv1d(nn.Conv1d):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        nn.init.zeros_(self.bias)


class TimeMixerNoisePredictor(nn.Module):
    def __init__(
        self,
        feats=64,
        task_condition=False,
        num_classes=2,
        spectral_prototypes=None,
        condition_residual_scale=0.1,
    ):
        super().__init__()
        self.task_condition = task_condition
        self.num_classes = num_classes
        self.condition_residual_scale = condition_residual_scale
        self.gamma = nn.Linear(feats, feats)
        self.beta = nn.Linear(feats, feats)
        self.time_embed = TimestepEncoding(feats)

        if task_condition:
            if spectral_prototypes is None:
                raise ValueError("Task conditioning requires spectral_prototypes")
            prototypes = torch.as_tensor(spectral_prototypes, dtype=torch.float32).detach().clone()
            if (
                prototypes.ndim != 2
                or prototypes.size(0) != num_classes
                or not prototypes.size(1)
                or not torch.isfinite(prototypes).all()
            ):
                raise ValueError("Expected finite prototypes with shape [num_classes, frequencies]")
            self.register_buffer("spectral_prototypes", prototypes)
            self.cond_fuse = nn.Sequential(nn.Linear(feats * 2, feats), nn.SiLU())
            self.task_norm = nn.LayerNorm(feats)
            self.condition_gamma = nn.Linear(feats, feats)
            self.condition_beta = nn.Linear(feats, feats)
            for layer in (self.condition_gamma, self.condition_beta):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
            self.prototype_mlp = nn.Sequential(
                nn.Linear(prototypes.size(1), feats),
                nn.SiLU(),
                nn.Linear(feats, feats),
            )

        self.x_encode = nn.Sequential(
            Conv1d(1, feats, 3, padding=1),
            Conv1d(feats, feats, 3, padding=1),
        )
        self.noisy_eeg_encode = nn.Sequential(
            Conv1d(1, feats, 3, padding=1),
            Conv1d(feats, feats, 3, padding=1),
        )

        self.fusion = Fusion1(feats)
        self.timemixer = TimeMixer(feats)
        self.norm = nn.LayerNorm(feats)
        self.proj = nn.Sequential(
            nn.Linear(feats, feats * 2),
            nn.ReLU(),
            nn.Linear(feats * 2, 1),
        )

    def forward(self, x, noisy_eeg, label, t_scale):
        time_emb = self.time_embed(t_scale).squeeze(2)
        if self.task_condition:
            if label is None:
                raise ValueError("Task conditioning requires one label per window")
            label = torch.as_tensor(label, device=x.device).reshape(-1)
            if label.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64):
                raise TypeError("Labels must be integers")
            label = label.long()
            if label.numel() != x.size(0) or ((label < 0) | (label >= self.num_classes)).any():
                raise ValueError("Expected one valid class index per window")
            task_emb = self.prototype_mlp(self.spectral_prototypes[label])

        gamma = self.gamma(time_emb)
        beta = self.beta(time_emb)
        if self.task_condition:
            task_emb = self.task_norm(task_emb)
            task_context = self.cond_fuse(torch.cat([time_emb, task_emb], dim=-1))
            gamma = gamma + self.condition_residual_scale * torch.tanh(
                self.condition_gamma(task_context)
            )
            beta = beta + self.condition_residual_scale * torch.tanh(self.condition_beta(task_context))

        x = self.x_encode(x)
        noisy_eeg = self.noisy_eeg_encode(noisy_eeg)
        x = self.fusion(x, noisy_eeg).permute(0, 2, 1)
        x = x * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        x = self.timemixer(x)
        x = self.norm(x)
        return self.proj(x).permute(0, 2, 1)


def _windows(x):
    if x.ndim == 2:
        x = x.unsqueeze(1)
    if x.ndim != 3 or x.shape[1:] != (1, 512):
        raise ValueError("Expected [B, 512] or [B, 1, 512]")
    return x.float()


class DDPM(nn.Module):
    """Condition on the contaminated EEG at every reverse step."""

    def __init__(self, model, q_num_steps=1000, schedule="linear", beta_start=1e-4, beta_end=0.02):
        super().__init__()
        if schedule != "linear" or q_num_steps < 1 or not 0 < beta_start <= beta_end < 1:
            raise ValueError("Expected a positive linear schedule with betas in (0, 1)")
        self.model = model
        self.q_num_steps = q_num_steps
        betas = torch.linspace(beta_start, beta_end, q_num_steps)
        alphas = 1 - betas
        cumulative = alphas.cumprod(0)
        prev = F.pad(cumulative[:-1], (1, 0), value=1.0)
        variance = betas * (1 - prev) / (1 - cumulative)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", cumulative)
        self.register_buffer("alphas_cumprod_prev", prev)
        self.register_buffer("sqrt_alphas_cumprod", cumulative.sqrt())
        self.register_buffer(
            "sqrt_alphas_cumprod_prev", F.pad(cumulative.sqrt(), (1, 0), value=1.0), persistent=False
        )
        self.register_buffer("sqrt_one_minus_alphas_cumprod", (1 - cumulative).sqrt())
        self.register_buffer("log_one_minus_alphas_cumprod", (1 - cumulative).log())
        self.register_buffer("sqrt_recip_alphas_cumprod", (1 / cumulative).sqrt())
        self.register_buffer("sqrt_recipm1_alphas_cumprod", (1 / cumulative - 1).sqrt())
        self.register_buffer("posterior_variance", variance)
        self.register_buffer("posterior_log_variance_clipped", variance.clamp_min(1e-20).log())
        self.register_buffer("posterior_mean_coef1", betas * prev.sqrt() / (1 - cumulative))
        self.register_buffer("posterior_mean_coef2", (1 - prev) * alphas.sqrt() / (1 - cumulative))

    def sample_continuous_noise_level(self, batch_size, device):
        # Stratify across diffusion steps, then interpolate within each interval.
        n = self.q_num_steps
        edges = torch.linspace(1, n + 1, batch_size + 1, device=device)
        low = edges[:-1].floor().long().clamp(1, n)
        high = (edges[1:].ceil().long() - 1).clamp(1, n).maximum(low)
        t = low + (torch.rand(batch_size, device=device) * (high - low + 1)).long()
        t = t[torch.randperm(batch_size, device=device)]
        table = self.sqrt_alphas_cumprod_prev
        level = table[t] + torch.rand(batch_size, device=device) * (table[t - 1] - table[t])
        return t, level[:, None]

    @staticmethod
    def normalized_power_spectrum(eeg):
        psd = torch.fft.rfft(eeg.float(), dim=-1).abs().square()
        return psd / (psd.sum(dim=-1, keepdim=True) + 1e-8)

    def training_loss(
        self, clean_2d, noisy_2d, label=None, lambda_style=0.001, lambda_content=0.0
    ) -> torch.Tensor:
        if lambda_content != 0:
            raise ValueError("Content loss requires the unavailable frozen OneDResCNN encoder")
        if lambda_style < 0:
            raise ValueError("lambda_style must be nonnegative")
        clean, cond = _windows(clean_2d), _windows(noisy_2d)
        _, level = self.sample_continuous_noise_level(clean.size(0), clean.device)
        alpha = level.unsqueeze(-1)
        sigma = (1 - alpha.square()).sqrt()
        eps = torch.randn_like(clean)
        x_t = alpha * clean + sigma * eps
        pred = self.model(x_t, cond, label, level).float()
        loss = F.l1_loss(eps, pred)
        if lambda_style:
            with torch.autocast(clean.device.type, enabled=False):
                x0_hat = (x_t - sigma * pred) / alpha
                style = F.mse_loss(
                    self.normalized_power_spectrum(x0_hat), self.normalized_power_spectrum(clean)
                )
                loss = loss + lambda_style * style
        return loss

    @torch.no_grad()
    def _sample(self, noisy, timesteps, eta, seed, label, use_amp):
        cond = _windows(noisy)
        gen = torch.Generator(device=cond.device).manual_seed(seed)

        def noise():
            return torch.randn(cond.shape, device=cond.device, generator=gen)

        x = noise()
        amp = use_amp and cond.is_cuda
        dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
        training = self.model.training
        self.model.eval()
        try:
            for i in reversed(range(len(timesteps))):
                t = timesteps[i]
                level = self.sqrt_alphas_cumprod[t].expand(x.size(0), 1)
                with torch.autocast("cuda", enabled=amp, dtype=dtype):
                    eps = self.model(x, cond, label, level).float()
                x0 = self.sqrt_recip_alphas_cumprod[t] * x - self.sqrt_recipm1_alphas_cumprod[t] * eps
                if eta is None:  # DDPM posterior
                    x = self.posterior_mean_coef1[t] * x0 + self.posterior_mean_coef2[t] * x
                    if t:
                        x = x + (0.5 * self.posterior_log_variance_clipped[t]).exp() * noise()
                elif i == 0:
                    x = x0
                else:
                    a = self.alphas_cumprod[t]
                    prev = self.alphas_cumprod[timesteps[i - 1]]
                    sigma = eta * ((1 - prev) / (1 - a) * (1 - a / prev)).clamp_min(0).sqrt()
                    x = prev.sqrt() * x0 + (1 - prev - sigma.square()).clamp_min(0).sqrt() * eps
                    if eta > 0:
                        x = x + sigma * noise()
        finally:
            self.model.train(training)
        return x.squeeze(1)

    def denoise_ddim(
        self, noisy_2d, ddim_steps=10, eta=0.0, seed=0, label=None, use_amp=False
    ) -> torch.Tensor:
        steps = max(1, min(int(ddim_steps), self.q_num_steps))
        indices = torch.linspace(0, self.q_num_steps - 1, steps, dtype=torch.float64).long().tolist()
        return self._sample(noisy_2d, indices, eta, seed, label, use_amp)

    def denoise_ddpm(self, noisy_2d, seed=0, label=None, use_amp=False) -> torch.Tensor:
        return self._sample(noisy_2d, range(self.q_num_steps), None, seed, label, use_amp)

    def forward(self, x, label=None):
        return self.denoise_ddim(x, label=label).reshape_as(x)


class TaskEEGDiT(DDPM):
    def __init__(
        self,
        task_condition=False,
        num_classes=2,
        spectral_prototypes=None,
        q_num_steps=1000,
        schedule="linear",
        beta_start=1e-4,
        beta_end=0.02,
        feats=64,
        condition_residual_scale=0.1,
    ):
        predictor = TimeMixerNoisePredictor(
            feats,
            task_condition,
            num_classes,
            spectral_prototypes,
            condition_residual_scale,
        )
        super().__init__(predictor, q_num_steps, schedule, beta_start, beta_end)
