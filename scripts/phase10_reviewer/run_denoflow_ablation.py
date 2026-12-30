"""Train and score a single controlled DenoFlow variant using the v2.1 task loops."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path
import random
import tempfile
import time

import numpy as np
from filelock import FileLock
from scipy.signal import resample_poly
import torch
import torch.nn.functional as F

from stage23_common import (ARTIFACTS, COMP_SNRS, SSVEP_ONLY, TASK_META, VARIANTS,
                            add_paths, isolated, paths, setup_device)
from train_ssvep_p2_decoders import parse_subjects
from mtb_eeg.denoiser.denoflow import (DenoFlowDenoiser, RectifiedFlowDenoiser,
                                      apply_zero_phase_bandpass,
                                      frequency_balanced_complex_spectral_loss,
                                      overlap_add_multichannel)

CHANNELS = {"ssvep": 9, "mi": 22, "emotion": 28}
ACCUMULATION = {"ssvep": 2, "mi": 4, "emotion": 6}
SAVE_INTERVAL = 250


def normalize_windows(clean_t, noisy_t, norm_mode):
    """Scale the supervised pair together, then form the clean-only regularizer."""
    if clean_t.ndim != 3 or clean_t.shape != noisy_t.shape:
        raise ValueError("Expected matching [B,C,W] tensors")
    if norm_mode == "per_channel":
        scale = noisy_t.std(dim=-1, keepdim=True).clamp_min(1e-6)
        clean_t, noisy_t = clean_t / scale, noisy_t / scale
        clean_unit = clean_t / clean_t.std(dim=-1, keepdim=True).clamp_min(1e-6)
    elif norm_mode == "trial_rms":
        scale = noisy_t.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
        clean_t, noisy_t = clean_t / scale, noisy_t / scale
        clean_unit = clean_t / clean_t.square().mean((1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    else:
        raise ValueError(norm_mode)
    return clean_t, noisy_t, clean_unit


def resample_deap(arr, source_hz, target_hz):
    if (source_hz, target_hz) not in ((128, 256), (256, 128)):
        raise ValueError("Expected 128 ↔ 256 Hz")
    return resample_poly(np.asarray(arr, dtype=np.float64), int(target_hz), int(source_hz),
                         axis=-1).astype(np.float32)


def matched_1d_overlap_add(x, model, *, device="cpu", norm_mode="trial_rms", steps=4):
    """Normalize and restore [B,C,W] as a unit around independent 1D predictions."""
    if model.n_channels != 1:
        raise ValueError("Expected a single-channel flow")
    model.eval()
    width = model.window_size

    @torch.no_grad()
    def _run_1d_over_mc_window(batch_np):
        flat = torch.from_numpy(batch_np.reshape(-1, 1, 1, width))
        outputs = [model.sample(chunk.to(device), steps=steps).float().cpu()
                   for chunk in flat.split(256)]
        return torch.cat(outputs).numpy().reshape(batch_np.shape)

    return overlap_add_multichannel(x, _run_1d_over_mc_window, window_size=width,
                                    hop_size=width // 2, norm_mode=norm_mode)


class AblationDenoiser(DenoFlowDenoiser):
    """A single native passband before optional DEAP rate conversion and overlap-add."""

    resample = False

    def denoise(self, x, sfreq, artifact_type=None, channel_names=None, task=None):
        arr = np.asarray(x, dtype=np.float32)
        if self.passband_hz is not None:
            lo, hi = self.passband_hz
            arr = apply_zero_phase_bandpass(arr, sfreq=sfreq, low_hz=lo, high_hz=hi,
                                            order=self.passband_order)
        if self.resample:
            arr = resample_deap(arr, sfreq, 256)
        if self.model.n_channels == 1:
            out = matched_1d_overlap_add(arr, self.model, device=self.device,
                                         norm_mode=self.norm_mode, steps=self.steps)
        else:
            if arr.shape[1] != self.model.n_channels:
                raise ValueError("Unexpected channel count")
            out = overlap_add_multichannel(arr, self._run_batch, self.window_size,
                                           self.hop_size, self.norm_mode, self.batch_windows)
        if self.resample:
            out = resample_deap(out, 256, sfreq)[..., :x.shape[-1]]
        return out


@contextmanager
def atomic_checkpoint(path):
    path = isolated(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as fh:
        tmp = Path(fh.name)
    try:
        yield tmp
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


class Ablation:
    def __init__(self, variant, task, out_dir):
        if variant not in VARIANTS or (variant in SSVEP_ONLY and task != "ssvep"):
            raise ValueError(f"Unsupported variant {variant} for {task}")
        self.variant, self.task = variant, task
        task_key = "ssvep_deep" if task == "ssvep" else task
        self.directory = isolated(out_dir / "ablation_denoflow" / variant / TASK_META[task_key]["dir"])
        self.one_d = variant.startswith(("A4", "A5"))
        self.bridge = variant.startswith("A5")
        self.norm = "per_channel" if variant.startswith(("A2", "A4c", "A5")) else "trial_rms"
        self.spec = 0.0 if variant.startswith(("A1", "A4b", "A5")) else 0.5
        convert = variant.startswith("A3")
        self.resample = convert and task == "emotion"
        self.window = 512 if convert or (self.bridge and task != "emotion") else (
            500 if task == "ssvep" else 256)
        self.hz = 250. if self.window == 500 else (128. if task == "emotion" and not convert else 256.)
        self.accum = ACCUMULATION[task] if variant.startswith("A4") else 1
        self.batch = 64 if self.bridge else 48
        self.split = None

    def check_split(self, train_subjects, eval_subjects):
        train_subjects, eval_subjects = set(train_subjects), set(eval_subjects)
        if not train_subjects or not eval_subjects or not train_subjects.isdisjoint(eval_subjects):
            raise AssertionError("Empty or overlapping train and evaluation subjects")
        # SSVEP training always uses all beta fit blocks, irrespective of the requested bench subset.
        self.split = dict(train_subjects=sorted(map(str, train_subjects)),
                          eval_subjects=["ssvep_bench"] if self.task == "ssvep"
                          else sorted(map(str, eval_subjects)))

    def batch_tensors(self, pool, device):
        if self.bridge:
            from snr10_pools import sample_1d_windows_v21
            c, n = sample_1d_windows_v21(pool, self.batch, p_clean=.25)
            c, n = c[:, None], n[:, None]
        else:
            c, n = pool.sample_batch(batch_size=self.batch, p_clean=.25)[:2]
            if self.resample:
                c, n = resample_deap(c, 128, 256), resample_deap(n, 128, 256)
        if c.shape != (self.batch, 1 if self.bridge else CHANNELS[self.task], self.window):
            raise ValueError(f"Unexpected training batch {c.shape}")
        tensors = normalize_windows(torch.as_tensor(c, device=device, dtype=torch.float32),
                                    torch.as_tensor(n, device=device, dtype=torch.float32), self.norm)
        if self.one_d:
            return tuple(t.reshape(-1, 1, 1, self.window) for t in tensors)
        return tuple(t.unsqueeze(1) for t in tensors)

    def train(self, pool, *, task, n_channels, window_size, sfreq, passband_hz, device,
              ckpt_path, tag, seed=42, steps=None):
        """Interface used by the existing MI, beta-to-bench and DEAP fold runners."""
        if self.split is None or self.task != task or n_channels != CHANNELS[task]:
            raise AssertionError("Missing split or mismatched task")
        if (window_size, sfreq) != ((256, 128.) if self.resample else (self.window, self.hz)):
            raise AssertionError("Unexpected native pool geometry")
        if pool is not None and pool.artifact_partition != "train":
            raise AssertionError("Only train-partition artifacts are allowed")
        ckpt_path = isolated(ckpt_path)
        if self.directory not in ckpt_path.parents:
            raise ValueError("Checkpoint outside variant directory")
        n_steps = steps or (3500 if task == "ssvep" else 2500)
        stats = dict(variant=self.variant, task=task, split=self.split, seed=seed,
                     artifact_partition="train", eval_artifact_partition="test", steps=n_steps,
                     batch_size=self.batch, grad_accum=self.accum, norm_mode=self.norm,
                     channel_windows=self.batch * (1 if self.bridge else n_channels),
                     lr=6e-4, clean_reg_weight=.30, p_clean=.25, spec_weight=self.spec,
                     snr_range=[-7., 2.], window_size=self.window, sfreq=self.hz)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # Subject workers can share a beta or fold checkpoint. Check again under the lock.
        with FileLock(str(ckpt_path) + ".lock"):
            return self._train_or_load(pool, ckpt_path, device, passband_hz, tag, stats)

    def _train_or_load(self, pool, ckpt_path, device, passband_hz, tag, stats):
        task = self.task
        n_steps, seed = stats["steps"], stats["seed"]
        if ckpt_path.is_file():
            meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)["extra_meta"]
            if any(meta.get(key) != value for key, value in stats.items()):
                raise ValueError(f"Checkpoint mismatch at {ckpt_path}")
            den = AblationDenoiser.from_checkpoint(ckpt_path, device=device)
            den.resample = self.resample
            return den, dict(meta, reused_ckpt=True)
        if pool is None:
            raise FileNotFoundError(ckpt_path)

        dev = torch.device(device)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = RectifiedFlowDenoiser(n_channels=1 if self.one_d else CHANNELS[task],
                                     window_size=self.window, steps=4, dropout=.1).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=stats["lr"], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=6e-4 * .02)
        progress = ckpt_path.with_suffix(".progress.pt")
        start, ema = 1, 0.
        if progress.is_file():
            saved = torch.load(progress, map_location="cpu", weights_only=False)
            if saved["config"] != stats:
                raise ValueError(f"Resume configuration mismatch: {progress}")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            sched.load_state_dict(saved["scheduler"])
            pool.rng.set_state(saved["pool_rng"])
            torch.set_rng_state(saved["rng"])
            if dev.type == "cuda":
                torch.cuda.set_rng_state(saved["cuda_rng"], dev)
            start, ema = saved["step"] + 1, saved["ema"]
            del saved

        from snr10_pools import TASK_COMPLEX_BANDS_HZ
        bands = TASK_COMPLEX_BANDS_HZ[task]
        bf16 = dev.type == "cuda" and torch.cuda.is_bf16_supported()
        t0 = time.monotonic()
        model.train()
        for step in range(start, n_steps + 1):
            tensors = self.batch_tensors(pool, dev)
            opt.zero_grad(set_to_none=True)
            total = 0.
            for c, n, cu in zip(*(x.chunk(self.accum) for x in tensors)):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                    v, target = model.velocity_target(c, n)
                    pred = model.rollout(n, steps=2)
                    loss = F.mse_loss(v, target) + F.mse_loss(pred, c)
                    if self.spec:
                        loss = loss + self.spec * frequency_balanced_complex_spectral_loss(
                            pred.float(), c.float(), sfreq=self.hz, bands_hz=bands)
                (loss / self.accum).backward()
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16):
                    reg = .30 * F.mse_loss(model.rollout(cu, steps=2), cu)
                (reg / self.accum).backward()
                total += (loss.detach() + reg.detach()).item() / self.accum
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            ema = .98 * ema + .02 * total if step > 1 else total
            if step % SAVE_INTERVAL == 0 or step == n_steps:
                print(f"[{tag} {self.variant}] {step}/{n_steps} loss={ema:.5f}", flush=True)
                if step < n_steps:
                    with atomic_checkpoint(progress) as tmp:
                        torch.save(dict(config=stats, step=step, ema=ema, model=model.state_dict(),
                                        optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                                        pool_rng=pool.rng.get_state(), rng=torch.get_rng_state(),
                                        cuda_rng=torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None), tmp)

        stats.update(final_ema_loss=ema, train_seconds=time.monotonic() - t0)
        den = AblationDenoiser(model, name=self.variant, device=device, norm_mode=self.norm,
                               passband_hz=passband_hz, per_channel_fallback=False)
        den.resample = self.resample
        with atomic_checkpoint(ckpt_path) as tmp:
            den.save_checkpoint(tmp, extra_meta=stats)
        progress.unlink(missing_ok=True)
        return den, stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser, runner=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--task", choices=CHANNELS, required=True)
    parser.add_argument("--subjects", help="S01-S35 or comma-separated MI subjects A01,...,A09")
    parser.add_argument("--deap-folds", help="Comma-separated fold numbers 0 through 4")
    args = paths(parser.parse_args(argv))
    if args.variant in SSVEP_ONLY and args.task != "ssvep":
        parser.error("A4b and A4c require SSVEP")
    if args.task == "ssvep":
        args.subjects = ",".join(parse_subjects(args.subjects or "S01-S35"))
    elif args.task == "mi" and args.subjects:
        if not {s.strip() for s in args.subjects.split(",")} <= {f"A{i:02d}" for i in range(1, 10)}:
            parser.error("Expected MI subjects A01 through A09")
    elif args.task == "emotion" and args.subjects:
        parser.error("Use --deap-folds for emotion")
    if args.deap_folds and (args.task != "emotion" or
                            not {s.strip() for s in args.deap_folds.split(",")} <= set("01234")):
        parser.error("Expected DEAP folds 0 through 4")
    flow = Ablation(args.variant, args.task, args.out_dir)
    args.track, args.models, args.run_tag = "finetuned", [args.variant], args.variant
    args.steps, args.clean_only, args.fixed_by_model = None, False, {}
    args.eval_artifacts, args.composite_snrs = ARTIFACTS, COMP_SNRS
    args.ssvep_no_double_resample = args.task == "ssvep" and flow.window == 512
    device = setup_device(args)
    import run_snr10_benchmark as v21
    runners = {"ssvep": v21.run_ssvep, "mi": v21.run_mi, "emotion": v21.run_emotion}
    runners[args.task](args, device, flow=flow)


if __name__ == "__main__":
    main()
