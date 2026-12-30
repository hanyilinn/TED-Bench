"""Phase 8 First-Principles Pipeline Rescue & Diagnostic Experiments.

Runs cleanly into `runs/phase8_exploration/` (zero mutation of v2.0 `runs/phase7_unified/`).
Supports four orthogonal first-principles hypotheses:
  1. `ssvep_rescue`: Fixes SSVEP Track 2 clean-preservation collapse & under-training via
     longer budget (4000 steps), p_clean=0.30, explicit clean-identity loss (0.5 * MSE(f(x), x)),
     per_channel standardization, and gentle complex-spectral preservation (spec_weight=0.10).
  2. `eegdfus_budget`: Gives 50-step DDPM EEGDfus a fair diffusion fine-tuning budget
     (10,000 steps = 200 updates/timestep, lr=1e-4, EMA 0.999, p_clean=0.25) across Sleep, MI, SSVEP.
  3. `sleep_clean_reg`: Adds clean-identity regularization + 4000 steps on Sleep MASS-SS3 to
     rescue residual EOG slow-wave stripping and clean distortion across 1D models.
  4. `mtgnet_lora`: Evaluates MTGNet's official paper LoRA adaptation (freeze backbone, train 46K
     LoRA params, dropout=0.1) vs full fine-tuning on SSVEP and MI.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "phase2"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase3"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase5_bandroutenet"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase7_unified_benchmark"))

from common import atomic_write_json, is_shard_complete
from model_factory import (
    ARTIFACTS,
    MODEL_TRAIN_DEFAULTS,
    TASK_COMPLEX_BANDS_HZ,
    TASK_PASSBANDS_HZ,
    UnifiedSingleChannelDenoiser,
    EEGIFNetBundle,
    instantiate_model,
    load_pretrained_eegdn_model,
)
from mtb_eeg.denoiser.bandroutenet import BandRouteLoss
from mtb_eeg.denoiser.denoflow import (
    RectifiedFlowDenoiser,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)
from mtb_eeg.denoiser.diff_adn import DiffADN
from mtb_eeg.denoiser.eegdfus import EEGDfusDDPM
from mtb_eeg.denoiser.mtgnet import MTGNet
from run_unified_4task import (
    CORE_SNRS,
    _load_mod,
    _sample_1d_windows,
)
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
    predict_decoders,
)
from train_eval_cross_task_denoflow import MI_CHANNELS, MINoisePool, SleepNoisePool
from train_eval_ssvep_denoflow import FastMultiArtifactTrainerPool


def finetune_v3_clean_reg(
    model_name: str,
    sample_1d_batch_fn: Callable[[int], Tuple[np.ndarray, np.ndarray]],
    *,
    legacy_root: Path,
    mtb_root: Path,
    device: str,
    passband_hz: Optional[Tuple[float, float]],
    steps: int = 4000,
    batch_size: Optional[int] = None,
    lr: Optional[float] = None,
    clean_reg_weight: float = 0.5,
    spec_weight: float = 0.10,
    spec_bands_hz: Optional[Sequence[Tuple[float, float]]] = None,
    ema_decay: float = 0.995,
    lora_only: bool = False,
    seed: int = 42,
    tag: str = "P8",
    ddim_steps: int = 20,
    ckpt_path: Optional[Path] = None,
) -> Tuple[UnifiedSingleChannelDenoiser, Dict[str, object]]:
    """Improved Track-2 fine-tuner with explicit clean-identity regularization and fair step budgets."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    defaults = MODEL_TRAIN_DEFAULTS[model_name]
    bsz = int(defaults["batch_size"] if batch_size is None else batch_size)
    lr_val = float(defaults["lr"] if lr is None else lr)
    use_amp = bool(defaults["amp"]) and dev.type == "cuda"

    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(str(ckpt_path), map_location=dev, weights_only=False)
        model = instantiate_model(model_name, legacy_root, dev)
        sd = ck.get("ema_state_dict") or ck["state_dict"]
        model.load_state_dict(sd, strict=True)
        model.eval()
        den = UnifiedSingleChannelDenoiser(
            model_name,
            blind_model=model,
            name=f"{model_name}_{tag}",
            device=device,
            passband_hz=passband_hz,
            norm_mode="per_channel",
            ddim_steps=ddim_steps,
        )
        return den, {"reused_ckpt": True, **ck.get("train_stats", {})}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model = load_pretrained_eegdn_model(
        model_name, "EOG", legacy_root=legacy_root, mtb_root=mtb_root, device=dev
    )
    if lora_only and isinstance(model, MTGNet):
        n_lora = model.freeze_backbone_for_lora()
        print(f"[{tag}:{model_name}] LoRA-only mode enabled: {n_lora:,} trainable params", flush=True)
    # Lower excessive dropout on MTGNet during fine-tuning so 1D SSVEP doesn't underfit
    if isinstance(model, MTGNet):
        for mod in model.modules():
            if isinstance(mod, nn.Dropout) and mod.p >= 0.3:
                mod.p = 0.1
    model.train()

    use_ema = (model_name == "EEGDfus")
    ema_model = copy.deepcopy(model).eval() if use_ema else None
    if ema_model is not None:
        for p in ema_model.parameters():
            p.requires_grad_(False)

    brn_loss = BandRouteLoss(model.cfg, model.band_decomp) if model_name == "BandRouteNet" else None
    train_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train_params, lr=lr_val, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_val * 0.02)
    use_bf16 = use_amp and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not use_bf16))

    t0 = time.time()
    ema_loss = 0.0

    def _forward_pred(inp_2d: torch.Tensor) -> torch.Tensor:
        if model_name == "EEGDnet" or model_name == "STAND_Net":
            return model(inp_2d).reshape(inp_2d.shape[0], -1)
        if model_name == "BandRouteNet":
            return model(inp_2d.unsqueeze(1))["y_hat"].squeeze(1)
        if model_name == "EEGIFNet":
            return model(inp_2d.unsqueeze(1))
        if model_name == "CT_DCENet":
            return model.denoise(inp_2d)
        if model_name == "DenoFlow_1D":
            return model.rollout(inp_2d[:, None, None, :], steps=2).squeeze(1).squeeze(1)
        if model_name in ("Diff_ADN", "MTGNet"):
            return model(inp_2d)
        out = model(inp_2d.unsqueeze(1))
        if isinstance(out, (list, tuple)):
            out = out[0]
        return out.reshape(inp_2d.shape[0], -1)

    for step in range(1, steps + 1):
        model.train()
        c_np, n_np = sample_1d_batch_fn(bsz)
        clean_2d = torch.from_numpy(np.ascontiguousarray(c_np, dtype=np.float32)).to(dev, non_blocking=True)
        noisy_2d = torch.from_numpy(np.ascontiguousarray(n_np, dtype=np.float32)).to(dev, non_blocking=True)
        # Re-standardize clean_2d to unit variance for clean-identity consistency term
        c_std = clean_2d.std(dim=-1, keepdim=True).clamp_min(1e-6)
        clean_unit = clean_2d / c_std

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            if model_name == "EEGDfus":
                assert isinstance(model, EEGDfusDDPM)
                loss = model.training_loss(clean_2d, noisy_2d)
            elif model_name == "DenoFlow_1D":
                assert isinstance(model, RectifiedFlowDenoiser)
                c4, n4 = clean_2d[:, None, None, :], noisy_2d[:, None, None, :]
                v_pred, v_true = model.velocity_target(c4, n4)
                x_hat = model.rollout(n4, steps=2)
                loss = F.mse_loss(v_pred, v_true) + F.mse_loss(x_hat, c4)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        x_hat.float().squeeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "Diff_ADN":
                assert isinstance(model, DiffADN)
                loss = model.compute_training_loss(clean_2d, noisy_2d, sfreq=256.0, is_emg=False)["loss"]
            elif model_name == "MTGNet":
                assert isinstance(model, MTGNet)
                loss = model.compute_training_loss(clean_2d, noisy_2d, train_guidance=False)["loss"]
            elif model_name == "BandRouteNet":
                out_d = model(noisy_2d.unsqueeze(1))
                loss = brn_loss(out_d, clean_2d.unsqueeze(1))["loss"]
                y_hat = out_d["y_hat"].squeeze(1)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "EEGIFNet":
                assert isinstance(model, EEGIFNetBundle)
                y_hat, e_out, n_out = model.forward_with_branches(noisy_2d.unsqueeze(1))
                loss = F.mse_loss(y_hat, clean_2d) + 0.5 * F.mse_loss(e_out, clean_2d) + 0.5 * F.mse_loss(n_out, noisy_2d - clean_2d)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            elif model_name == "CT_DCENet":
                heads = model(noisy_2d)
                y_hat = model.denoise(noisy_2d)
                loss = F.mse_loss(y_hat, clean_2d) + 0.25 * sum(F.mse_loss(h, clean_2d) for h in heads) / len(heads)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )
            else:
                y_hat = _forward_pred(noisy_2d)
                loss = F.mse_loss(y_hat, clean_2d)
                if spec_weight > 0.0 and spec_bands_hz:
                    loss = loss + float(spec_weight) * frequency_balanced_complex_spectral_loss(
                        y_hat.float().unsqueeze(1), clean_2d.float().unsqueeze(1), sfreq=256.0, bands_hz=spec_bands_hz
                    )

        if not torch.isfinite(loss):
            opt.zero_grad(set_to_none=True)
            continue
        scaler.scale(loss).backward()

        # Second memory-disjoint backward for explicit clean-identity consistency (halves peak VRAM!)
        loss_clean_val = 0.0
        if clean_reg_weight > 0.0:
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if model_name == "EEGDfus":
                    l_c = float(clean_reg_weight) * model.training_loss(clean_unit, clean_unit)
                elif model_name == "DenoFlow_1D":
                    cu4 = clean_unit[:, None, None, :]
                    l_c = float(clean_reg_weight) * F.mse_loss(model.rollout(cu4, steps=2), cu4)
                else:
                    l_c = float(clean_reg_weight) * F.mse_loss(_forward_pred(clean_unit), clean_unit)
            if torch.isfinite(l_c):
                scaler.scale(l_c).backward()
                loss_clean_val = float(l_c.item())

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if ema_model is not None:
            with torch.no_grad():
                for pe, ps in zip(ema_model.parameters(), model.parameters()):
                    pe.data.mul_(ema_decay).add_(ps.data, alpha=1.0 - ema_decay)
                for be, bs_buf in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bs_buf)

        val = float(loss.item()) + loss_clean_val
        ema_loss = 0.98 * ema_loss + 0.02 * val if step > 1 else val
        if step % 1000 == 0 or step == steps:
            print(f"[{tag}:{model_name}] step {step}/{steps} loss={ema_loss:.5f} t={time.time()-t0:.1f}s", flush=True)

    eval_model = (ema_model if ema_model is not None else model).eval()
    train_stats = {
        "train_seconds": round(time.time() - t0, 2),
        "steps": steps,
        "batch_size": bsz,
        "lr": lr_val,
        "clean_reg_weight": float(clean_reg_weight),
        "spec_weight": float(spec_weight),
        "lora_only": bool(lora_only),
        "final_ema_loss": round(ema_loss, 5),
    }
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_name": model_name,
                "state_dict": model.state_dict(),
                "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                "train_stats": train_stats,
            },
            str(ckpt_path),
        )
    del opt, sched, scaler
    torch.cuda.empty_cache()
    den = UnifiedSingleChannelDenoiser(
        model_name,
        blind_model=eval_model,
        name=f"{model_name}_{tag}",
        device=device,
        passband_hz=passband_hz,
        norm_mode="per_channel",
        ddim_steps=ddim_steps,
        batch_windows=(256 if model_name == "BandRouteNet" else None),
    )
    return den, train_stats


def eval_ssvep_suite(args, device: str) -> None:
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    pb = TASK_PASSBANDS_HZ["ssvep"]
    subjects = list_ssvep_subjects(root, "ssvep_bench")
    if args.max_subjects:
        subjects = subjects[: args.max_subjects]

    pool = FastMultiArtifactTrainerPool(root, "ssvep_beta", window_size=500, passband_hz=pb, seed=42)
    models_out: Dict[str, dict] = {}
    for m in args.models:
        out_dir = args.out_dir / args.exp_name / "ssvep_bench" / m
        ckpt = out_dir / "model.pt"
        steps_m = args.steps
        if m == "MTGNet" and not args.lora_only:
            steps_m = min(steps_m, 2500)
        den, tr_stats = finetune_v3_clean_reg(
            m,
            lambda bs, _p=pool: _sample_1d_windows(_p, bs, norm_mode="per_channel", p_clean=args.p_clean, resample_250_to_256=True),
            legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
            steps=steps_m, lr=args.lr, clean_reg_weight=args.clean_reg, spec_weight=args.spec_weight,
            spec_bands_hz=TASK_COMPLEX_BANDS_HZ["ssvep"], ema_decay=args.ema_decay,
            lora_only=args.lora_only, tag=args.exp_name, ckpt_path=ckpt,
        )
        # Evaluate across subjects
        gains_deep, cleans_deep, gains_fbcca = [], [], []
        per_art_deep: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
        per_snr_deep: Dict[float, List[float]] = {s: [] for s in CORE_SNRS}
        for idx, subj in enumerate(subjects, 1):
            sp = out_dir / f"{subj}.json"
            if is_shard_complete(sp):
                st = json.loads(sp.read_text(encoding="utf-8"))
            else:
                b = load_ssvep_subject_bundle(root, "ssvep_bench", subj, device=device, load_decoders=True)
                X_test, y_test, channels, sfreq, decoders = b["X_test"], b["y_test"], b["channels"], b["sfreq"], b["decoders"]
                clean_sc = predict_decoders(decoders, X_test, y_test, root)
                zc = den(X_test, sfreq=sfreq, artifact_type="EOG", channel_names=channels, task="ssvep")
                pres_sc = predict_decoders(decoders, zc, y_test, root)
                inj = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
                ib_res = {}
                for art in ARTIFACTS:
                    n0 = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))["noise"]
                    for snr in CORE_SNRS:
                        xn = (X_test + make_inband_scaled_noise(X_test, n0, snr, sfreq=sfreq)).astype(np.float32)
                        n_sc = predict_decoders(decoders, xn, y_test, root)
                        zd = den(xn, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                        d_sc = predict_decoders(decoders, zd, y_test, root)
                        ib_res[f"{art}_{snr:.1f}dB"] = {"noisy": n_sc, "denoised": d_sc}
                st = {
                    "status": "complete", "model": m, "subject": subj, "exp": args.exp_name,
                    "train_stats": tr_stats, "clean": clean_sc, "clean_preservation": pres_sc, "inband_8_80": ib_res,
                }
                atomic_write_json(sp, st)

            # Aggregate P1 deep (CNNFormer, SSVEPformer) & FBCCA
            deep_keys = [k for k in st["clean"] if k.startswith("frozen_clean/") and ("CNNFormer" in k or "SSVEPformer" in k)]
            fb_keys = [k for k in st["clean"] if k.startswith("frozen_clean/") and "FBCCA" in k]
            c_d = np.mean([st["clean"][k]["balanced_accuracy"] for k in deep_keys])
            p_d = np.mean([st["clean_preservation"][k]["balanced_accuracy"] for k in deep_keys])
            cleans_deep.append((p_d - c_d) * 100.0)
            sub_d, sub_f = [], []
            for art in ARTIFACTS:
                a_vals = []
                for snr in CORE_SNRS:
                    e = st["inband_8_80"][f"{art}_{snr:.1f}dB"]
                    gd = (np.mean([e["denoised"][k]["balanced_accuracy"] for k in deep_keys]) - np.mean([e["noisy"][k]["balanced_accuracy"] for k in deep_keys])) * 100.0
                    gf = (np.mean([e["denoised"][k]["balanced_accuracy"] for k in fb_keys]) - np.mean([e["noisy"][k]["balanced_accuracy"] for k in fb_keys])) * 100.0
                    sub_d.append(gd)
                    sub_f.append(gf)
                    a_vals.append(gd)
                    per_snr_deep[snr].append(gd)
                per_art_deep[art].append(float(np.mean(a_vals)))
            gains_deep.append(float(np.mean(sub_d)))
            gains_fbcca.append(float(np.mean(sub_f)))
        summary = {
            "model": m, "n_subj": len(subjects),
            "deep_gain_pp": round(float(np.mean(gains_deep)), 2),
            "deep_clean_pp": round(float(np.mean(cleans_deep)), 2),
            "fbcca_gain_pp": round(float(np.mean(gains_fbcca)), 2),
            "by_art": {a: round(float(np.mean(v)), 2) for a, v in per_art_deep.items()},
            "by_snr": {str(s): round(float(np.mean(v)), 2) for s, v in per_snr_deep.items()},
        }
        models_out[m] = summary
        print(f"[P8 SSVEP {args.exp_name}] {json.dumps(summary)}", flush=True)
        del den
        torch.cuda.empty_cache()
    (args.out_dir / args.exp_name / "ssvep_summary.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")


def eval_sleep_suite(args, device: str) -> None:
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2
    from sklearn.metrics import f1_score
    from types import SimpleNamespace

    helpers = _load_mod("mtb_sleep_p8", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    pb = TASK_PASSBANDS_HZ["sleep"]
    ns_tr = SimpleNamespace(dataset="sleepedf78", cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    chunks = []
    for fd in ("fold_01", "fold_02", "fold_03"):
        x_raw, _, _ = helpers.load_test_only(ns_tr, R._resolve_split("sleepedf78", "subject_wise", fd))
        step_sub = max(1, len(x_raw) // 4000)
        chunks.append(R._to256(x_raw[::step_sub]))
        del x_raw
    pool = SleepNoisePool(np.concatenate(chunks, axis=0), root, window_size=512, passband_hz=pb, seed=42)
    del chunks

    ns_ev = SimpleNamespace(dataset="mass_ss3", cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL["mass_ss3"]["name"]
    folds = ["fold_01", "fold_02", "fold_03", "fold_04", "fold_05"]

    models_out: Dict[str, dict] = {}
    for m in args.models:
        out_dir = args.out_dir / args.exp_name / "sleep_mass" / m
        ckpt = out_dir / "model.pt"
        den, tr_stats = finetune_v3_clean_reg(
            m,
            lambda bs, _p=pool: _sample_1d_windows(_p, bs, norm_mode="per_channel", p_clean=args.p_clean),
            legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
            steps=args.steps, lr=args.lr, clean_reg_weight=args.clean_reg, spec_weight=args.spec_weight,
            spec_bands_hz=TASK_COMPLEX_BANDS_HZ["sleep"], ema_decay=args.ema_decay,
            lora_only=args.lora_only, tag=args.exp_name, ckpt_path=ckpt,
        )
        gains, cleans = [], []
        per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
        _den100 = None
        for fold in folds:
            sp = out_dir / f"{fold}.json"
            if is_shard_complete(sp):
                st = json.loads(sp.read_text(encoding="utf-8"))
            else:
                split_dir = root / "results_sleep_artifact_eval_v1" / "mass_ss3" / "subject_wise" / fold
                x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split("mass_ss3", "subject_wise", fold))
                clean256 = R._to256(x_raw)[:, None, :]
                clean100 = R._to100(clean256[:, 0, :])
                del x_raw
                clfs = {}
                for dec in ("AttnSleep", "DeepSleepNet"):
                    cp = split_dir / "classifier_checkpoints" / "frozen_clean" / "none" / dec / "classifier.pkl"
                    if cp.is_file():
                        clf = R._pickle_load_cpu(cp)
                        R._to_device(clf, device)
                        clfs[dec] = clf

                def _pred(x100_2d):
                    res = {}
                    for dec, clf in sorted(clfs.items()):
                        pred = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids).argmax(axis=1)
                        res[dec] = float(f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0).mean())
                    return res

                def _den100(x256_3d, art_t, den=den):
                    outs = [den(x256_3d[s : s + 256], sfreq=256.0, artifact_type=art_t, task="sleep") for s in range(0, len(x256_3d), 256)]
                    return R._to100(np.concatenate(outs, axis=0)[:, 0, :])

                clean_sc = _pred(clean100)
                pres_sc = _pred(_den100(clean256, "EOG"))
                seed_f = R._stable_seed(R.BASE_SPLIT_SEED, "mass_ss3", "subject_wise", fold)
                inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
                conds = {}
                for art in ARTIFACTS:
                    n0 = inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed_f, "test", art))["noise"]
                    for snr in CORE_SNRS:
                        x256 = (clean256 + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32)
                        x100 = R._to100(x256[:, 0, :])
                        conds[f"{art}_{snr:.1f}dB"] = {"noisy": _pred(x100), "denoised": _pred(_den100(x256, art))}
                st = {"status": "complete", "model": m, "fold": fold, "train_stats": tr_stats, "clean": clean_sc, "clean_preservation": pres_sc, "conditions": conds}
                atomic_write_json(sp, st)
                clfs.clear()
                torch.cuda.empty_cache()

            c_m = np.mean(list(st["clean"].values()))
            p_m = np.mean(list(st["clean_preservation"].values()))
            cleans.append((p_m - c_m) * 100.0)
            f_all = []
            for art in ARTIFACTS:
                av = []
                for snr in CORE_SNRS:
                    e = st["conditions"][f"{art}_{snr:.1f}dB"]
                    g = (np.mean(list(e["denoised"].values())) - np.mean(list(e["noisy"].values()))) * 100.0
                    av.append(g)
                    f_all.append(g)
                per_art[art].append(float(np.mean(av)))
            gains.append(float(np.mean(f_all)))
        summary = {
            "model": m, "n_folds": len(folds),
            "gain_pp": round(float(np.mean(gains)), 2),
            "clean_pp": round(float(np.mean(cleans)), 2),
            "by_art": {a: round(float(np.mean(v)), 2) for a, v in per_art.items()},
        }
        models_out[m] = summary
        print(f"[P8 Sleep {args.exp_name}] {json.dumps(summary)}", flush=True)
        del _den100, den
        torch.cuda.empty_cache()
    (args.out_dir / args.exp_name / "sleep_summary.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")


def eval_mi_suite(args, device: str) -> None:
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    pb = TASK_PASSBANDS_HZ["mi"]
    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    sess1 = {}
    for s in all_subjects:
        src = json.loads((root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    models_out: Dict[str, dict] = {}
    for m in args.models:
        out_dir = args.out_dir / args.exp_name / "mi_bci" / m
        gains, cleans = [], []
        per_art: Dict[str, List[float]] = {a: [] for a in ARTIFACTS}
        for target_s in all_subjects:
            sp = out_dir / f"{target_s}.json"
            if is_shard_complete(sp):
                st = json.loads(sp.read_text(encoding="utf-8"))
            else:
                src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / target_s
                src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
                meta = src["split_meta"]
                folder = root / meta["cache_root"] / src["split"]
                cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
                X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
                y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
                window = R._Window(*src["window"])
                channels = list(meta.get("channels") or []) or MI_CHANNELS
                clfs = {
                    k: R._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"])
                    for k, tr in src["training"].items()
                    if k.split("/")[0] == "frozen_clean" and k.split("/")[1] == "none"
                }

                def _pred(arr):
                    a = np.asarray(arr, dtype=np.float32)
                    return {k: float(R._predict_metrics(clf, a, y_test, device, window)["balanced_accuracy"]) for k, clf in sorted(clfs.items())}

                pool = MINoisePool([sess1[s] for s in all_subjects if s != target_s], MI_CHANNELS, root, sfreq=256.0, window_size=512, passband_hz=pb, seed=42 + int(target_s[1:]))
                ckpt = out_dir / "ckpts" / f"{target_s}.pt"
                den, tr_stats = finetune_v3_clean_reg(
                    m,
                    lambda bs, _p=pool: _sample_1d_windows(_p, bs, norm_mode="per_channel", p_clean=args.p_clean),
                    legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                    steps=args.steps, lr=args.lr, clean_reg_weight=args.clean_reg, spec_weight=args.spec_weight,
                    spec_bands_hz=TASK_COMPLEX_BANDS_HZ["mi"], ema_decay=args.ema_decay,
                    lora_only=args.lora_only, seed=42 + int(target_s[1:]), tag=f"{args.exp_name}-{target_s}", ckpt_path=ckpt,
                )
                del pool
                clean_sc = _pred(X_test)
                pres_sc = _pred(den(X_test, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi"))
                inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
                conds = {}
                for art in ARTIFACTS:
                    n0 = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"]
                    for snr in CORE_SNRS:
                        xn = (X_test + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32)
                        zd = den(xn, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                        conds[f"{art}_{snr:.1f}dB"] = {"noisy": _pred(xn), "denoised": _pred(zd)}
                st = {"status": "complete", "model": m, "subject": target_s, "train_stats": tr_stats, "clean": clean_sc, "clean_preservation": pres_sc, "conditions": conds}
                atomic_write_json(sp, st)
                del den
                torch.cuda.empty_cache()

            c_m = np.mean(list(st["clean"].values()))
            p_m = np.mean(list(st["clean_preservation"].values()))
            cleans.append((p_m - c_m) * 100.0)
            s_all = []
            for art in ARTIFACTS:
                av = []
                for snr in CORE_SNRS:
                    e = st["conditions"][f"{art}_{snr:.1f}dB"]
                    g = (np.mean(list(e["denoised"].values())) - np.mean(list(e["noisy"].values()))) * 100.0
                    av.append(g)
                    s_all.append(g)
                per_art[art].append(float(np.mean(av)))
            gains.append(float(np.mean(s_all)))
        summary = {
            "model": m, "n_subj": len(all_subjects),
            "gain_pp": round(float(np.mean(gains)), 2),
            "clean_pp": round(float(np.mean(cleans)), 2),
            "by_art": {a: round(float(np.mean(v)), 2) for a, v in per_art.items()},
        }
        models_out[m] = summary
        print(f"[P8 MI {args.exp_name}] {json.dumps(summary)}", flush=True)
    (args.out_dir / args.exp_name / "mi_summary.json").write_text(json.dumps(models_out, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", required=True, choices=["ssvep", "sleep", "mi"])
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--p-clean", type=float, default=0.30)
    ap.add_argument("--clean-reg", type=float, default=0.5)
    ap.add_argument("--spec-weight", type=float, default=0.10)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--lora-only", action="store_true")
    ap.add_argument("--max-subjects", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    ap.add_argument("--mtb-root", type=Path, default=package_root())
    ap.add_argument("--out-dir", type=Path, default=paths().output_root / "phase8_exploration")
    args = ap.parse_args()
    args.models = [m.strip() for m in args.models.split(",") if m.strip()]

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    if args.task == "ssvep":
        eval_ssvep_suite(args, device)
    elif args.task == "sleep":
        eval_sleep_suite(args, device)
    else:
        eval_mi_suite(args, device)


if __name__ == "__main__":
    main()
