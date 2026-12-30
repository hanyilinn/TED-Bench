"""Hypothesis 4: Clean-Aware Wide-SNR Blind Pretraining on EEGdenoiseNet ONLY (Zero Downstream Data!).

Tests whether fixing legacy EEGdenoiseNet's three pretraining flaws:
  (1) 0% clean-identity samples -> 25% clean-identity + explicit clean consistency loss
  (2) narrow [-7, +2] dB SNR range -> wide [-7, +10] dB SNR range
  (3) single-artifact oracle -> single blind multi-artifact (EOG + EMG + ECG + motion + EOG+EMG)
eliminates the catastrophic Track 1 zero-shot Sleep (-46..-68 pp clean) and SSVEP (-10..-38 pp)
collapse WITHOUT touching a single sample of downstream task data!
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

_SCRIPTS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SCRIPTS_DIR / "phase2"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase3"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase5_bandroutenet"))
sys.path.insert(0, str(_SCRIPTS_DIR / "phase7_unified_benchmark"))

from model_factory import (
    ARTIFACTS,
    MODEL_TRAIN_DEFAULTS,
    TASK_PASSBANDS_HZ,
    UnifiedSingleChannelDenoiser,
    EEGIFNetBundle,
    instantiate_model,
    load_pretrained_eegdn_model,
)
from mtb_eeg.denoiser.diff_adn import DiffADN
from ssvep_metrics_utils import list_ssvep_subjects, load_ssvep_subject_bundle, make_inband_scaled_noise, predict_decoders
from run_unified_4task import CORE_SNRS, _load_mod


class WideSNRCleanAwareEEGdnPool:
    """Synthesizes blind multi-artifact + clean-identity windows strictly from EEGdenoiseNet train splits."""

    def __init__(self, data_root: Path, seed: int = 42) -> None:
        self.rng = np.random.RandomState(seed)
        self.clean_bank: List[np.ndarray] = []
        self.noise_bank: Dict[str, np.ndarray] = {}
        for art in ARTIFACTS:
            x_in = np.load(data_root / f"{art}_train_input.npy").astype(np.float32)
            y_cl = np.load(data_root / f"{art}_train_output.npy").astype(np.float32)
            # Extract pure artifact residual (x_in - y_cl) and unit-variance normalize
            n_pure = x_in - y_cl
            n_std = np.std(n_pure, axis=-1, keepdims=True)
            keep = (n_std[:, 0] > 1e-4)
            self.noise_bank[art] = (n_pure[keep] / n_std[keep]).astype(np.float32)
            c_std = np.std(y_cl, axis=-1, keepdims=True)
            keep_c = (c_std[:, 0] > 1e-4)
            self.clean_bank.append((y_cl[keep_c] / c_std[keep_c]).astype(np.float32))
        self.clean_all = np.concatenate(self.clean_bank, axis=0)
        # Also include slow-wave (0.5-3 Hz) synthetic/time-stretched clean EEG augmentation (20%)
        # by 2x stretching real EEGdenoiseNet clean EEG so delta slow waves are represented!
        n_sw = min(8000, len(self.clean_all))
        idx_sw = self.rng.choice(len(self.clean_all), size=n_sw, replace=False)
        sw_src = self.clean_all[idx_sw, :256]
        t_old = np.linspace(0.0, 1.0, 256)
        t_new = np.linspace(0.0, 1.0, 512)
        sw = np.stack([np.interp(t_new, t_old, row) for row in sw_src], axis=0).astype(np.float32)
        sw_std = np.std(sw, axis=-1, keepdims=True)
        self.slow_wave_clean = (sw / np.maximum(sw_std, 1e-6)).astype(np.float32)
        print(f"[WideSNR EEGdnPool] clean={len(self.clean_all)} slow_wave_aug={len(self.slow_wave_clean)} noises={{k: len(v) for k, v in self.noise_bank.items()}}", flush=True)

    def sample_batch(self, batch_size: int, p_clean: float = 0.25) -> tuple:
        c_out = np.empty((batch_size, 512), dtype=np.float32)
        n_out = np.empty((batch_size, 512), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            if self.rng.rand() < 0.25:
                c = self.slow_wave_clean[self.rng.randint(len(self.slow_wave_clean))]
            else:
                c = self.clean_all[self.rng.randint(len(self.clean_all))]
            if self.rng.rand() < p_clean:
                n_w = c
            else:
                art = arts[self.rng.randint(len(arts))]
                if art == "EOG+EMG":
                    a1 = self.noise_bank["EOG"][self.rng.randint(len(self.noise_bank["EOG"]))]
                    a2 = self.noise_bank["EMG"][self.rng.randint(len(self.noise_bank["EMG"]))]
                    a = 0.7071 * a1 + 0.7071 * a2
                else:
                    bank = self.noise_bank[art]
                    a = bank[self.rng.randint(len(bank))]
                snr_db = float(self.rng.uniform(-7.0, 10.0))
                scale = 10.0 ** (-0.05 * snr_db)
                n_w = c + a * scale
            std_n = float(np.std(n_w))
            if std_n < 1e-6:
                std_n = 1.0
            c_out[i] = c / std_n
            n_out[i] = n_w / std_n
        return c_out, n_out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default="ResCNN,EEGDnet,GCTNet,Diff_ADN")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--data-root", type=Path, default=paths().data_root / "pretraining")
    ap.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    ap.add_argument("--mtb-root", type=Path, default=package_root())
    ap.add_argument("--out-dir", type=Path, default=paths().output_root / "phase8_exploration/zeroshot_clean_aware")
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    pool = WideSNRCleanAwareEEGdnPool(args.data_root, seed=42)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Import evaluators for Sleep (MASS-SS3 5 folds) & SSVEP (Bench-40 35 subj) & MI (9 subj)
    import run_mi_v2_artifact_eval as RMI
    import run_sleep_artifact_eval as RSL
    import run_ssvep_artifact_eval as RSS
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2
    from sklearn.metrics import f1_score
    from types import SimpleNamespace

    helpers_sl = _load_mod("mtb_sleep_p8zs", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    results_all = {}

    for m in [x.strip() for x in args.models.split(",") if x.strip()]:
        ckpt = args.out_dir / f"{m}_wide_clean_aware.pt"
        defaults = MODEL_TRAIN_DEFAULTS[m]
        bsz = int(defaults["batch_size"])
        lr = float(defaults["lr"])
        use_amp = bool(defaults["amp"]) and dev.type == "cuda"

        if ckpt.is_file():
            model = instantiate_model(m, root, dev)
            model.load_state_dict(torch.load(str(ckpt), map_location=dev, weights_only=False)["state_dict"], strict=True)
            model.eval()
        else:
            model = load_pretrained_eegdn_model(m, "EOG", legacy_root=root, mtb_root=args.mtb_root, device=dev)
            model.train()
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=lr * 0.02)
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            t0 = time.time()
            for step in range(1, args.steps + 1):
                c_np, n_np = pool.sample_batch(bsz, p_clean=0.25)
                c_t = torch.from_numpy(c_np).to(dev)
                n_t = torch.from_numpy(n_np).to(dev)
                c_u = c_t / c_t.std(dim=-1, keepdim=True).clamp_min(1e-6)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    if m == "Diff_ADN":
                        assert isinstance(model, DiffADN)
                        loss = model.compute_training_loss(c_t, n_t, sfreq=256.0, is_emg=False)["loss"] + 0.5 * F.mse_loss(model(c_u), c_u)
                    elif m == "EEGDnet":
                        loss = F.mse_loss(model(n_t).reshape(bsz, -1), c_t) + 0.5 * F.mse_loss(model(c_u).reshape(bsz, -1), c_u)
                    else:
                        y_h = model(n_t.unsqueeze(1))
                        if isinstance(y_h, (list, tuple)):
                            y_h = y_h[0]
                        y_c = model(c_u.unsqueeze(1))
                        if isinstance(y_c, (list, tuple)):
                            y_c = y_c[0]
                        loss = F.mse_loss(y_h.reshape(bsz, -1), c_t) + 0.5 * F.mse_loss(y_c.reshape(bsz, -1), c_u)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
                if step % 1500 == 0 or step == args.steps:
                    print(f"[ZS-WideClean {m}] step {step}/{args.steps} loss={float(loss):.4f} t={time.time()-t0:.1f}s", flush=True)
            model.eval()
            torch.save({"model": m, "state_dict": model.state_dict()}, str(ckpt))

        # Eval 1: Sleep MASS-SS3 (5 folds) ZERO-SHOT
        den_sl = UnifiedSingleChannelDenoiser(m, blind_model=model, device=device, passband_hz=TASK_PASSBANDS_HZ["sleep"], norm_mode="per_channel")
        ns_ev = SimpleNamespace(dataset="mass_ss3", cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        ch_name = sleep_loader.DECODE_CHANNEL["mass_ss3"]["name"]
        sl_gains, sl_cleans = [], []
        for fold in ["fold_01", "fold_02", "fold_03", "fold_04", "fold_05"]:
            split_dir = root / "results_sleep_artifact_eval_v1" / "mass_ss3" / "subject_wise" / fold
            x_raw, y_test, rec_ids = helpers_sl.load_test_only(ns_ev, RSL._resolve_split("mass_ss3", "subject_wise", fold))
            clean256 = RSL._to256(x_raw)[:, None, :]
            clean100 = RSL._to100(clean256[:, 0, :])
            clfs = {}
            for dec in ("AttnSleep", "DeepSleepNet"):
                cp = split_dir / "classifier_checkpoints" / "frozen_clean" / "none" / dec / "classifier.pkl"
                if cp.is_file():
                    clf = RSL._pickle_load_cpu(cp)
                    RSL._to_device(clf, device)
                    clfs[dec] = clf
            def _p100(a):
                return float(np.mean([f1_score(y_test, RSL._predict_proba(clf, dec, np.asarray(a, np.float32), rec_ids).argmax(1), labels=np.arange(5), average=None, zero_division=0).mean() for dec, clf in clfs.items()]))
            def _d100(x256):
                return RSL._to100(np.concatenate([den_sl(x256[s:s+256], sfreq=256.0, task="sleep") for s in range(0, len(x256), 256)], axis=0)[:, 0, :])
            c_sc = _p100(clean100)
            sl_cleans.append((_p100(_d100(clean256)) - c_sc) * 100.0)
            seed_f = RSL._stable_seed(RSL.BASE_SPLIT_SEED, "mass_ss3", "subject_wise", fold)
            inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
            fg = []
            for art in ARTIFACTS:
                n0 = inj.inject_dB(clean256, art, snr_db=[0.0], seed=RSL._stable_seed(seed_f, "test", art))["noise"]
                for snr in CORE_SNRS:
                    x256 = (clean256 + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    fg.append((_p100(_d100(x256)) - _p100(RSL._to100(x256[:, 0, :]))) * 100.0)
            sl_gains.append(float(np.mean(fg)))
            clfs.clear()

        # Eval 2: SSVEP Benchmark-40 (35 subj) ZERO-SHOT
        den_sv = UnifiedSingleChannelDenoiser(m, blind_model=model, device=device, passband_hz=TASK_PASSBANDS_HZ["ssvep"], norm_mode="per_channel")
        sv_gains, sv_cleans = [], []
        for subj in list_ssvep_subjects(root, "ssvep_bench"):
            b = load_ssvep_subject_bundle(root, "ssvep_bench", subj, device=device, load_decoders=True)
            X_t, y_t, chs, sf, decs = b["X_test"], b["y_test"], b["channels"], b["sfreq"], b["decoders"]
            dkeys = [k for k in decs if k.startswith("frozen_clean/") and ("CNNFormer" in k or "SSVEPformer" in k)]
            cs = predict_decoders(decs, X_t, y_t, root)
            ps = predict_decoders(decs, den_sv(X_t, sfreq=sf, channel_names=chs, task="ssvep"), y_t, root)
            sv_cleans.append((np.mean([ps[k]["balanced_accuracy"] for k in dkeys]) - np.mean([cs[k]["balanced_accuracy"] for k in dkeys])) * 100.0)
            inj = RSS.NoiseInjectorV2(sfreq=sf, seed=43, artifact_partition="test", channel_names=chs)
            sg = []
            for art in ARTIFACTS:
                n0 = inj.inject_dB(X_t, art, snr_db=[0.0], seed=RSS._stable_seed(int(b["fold_seed"]), "test", art))["noise"]
                for snr in CORE_SNRS:
                    xn = (X_t + make_inband_scaled_noise(X_t, n0, snr, sfreq=sf)).astype(np.float32)
                    ns_s = predict_decoders(decs, xn, y_t, root)
                    ds_s = predict_decoders(decs, den_sv(xn, sfreq=sf, channel_names=chs, task="ssvep"), y_t, root)
                    sg.append((np.mean([ds_s[k]["balanced_accuracy"] for k in dkeys]) - np.mean([ns_s[k]["balanced_accuracy"] for k in dkeys])) * 100.0)
            sv_gains.append(float(np.mean(sg)))

        # Eval 3: MI BCIC-IV-2a (9 subj) ZERO-SHOT
        den_mi = UnifiedSingleChannelDenoiser(m, blind_model=model, device=device, passband_hz=TASK_PASSBANDS_HZ["mi"], norm_mode="per_channel")
        mi_gains, mi_cleans = [], []
        for s in [f"A{i:02d}" for i in range(1, 10)]:
            src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s
            src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = src["split_meta"]
            folder = root / meta["cache_root"] / src["split"]
            cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            X_t = np.asarray(RMI.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
            y_t = np.asarray(RMI.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
            win = RMI._Window(*src["window"])
            chs = list(meta.get("channels") or [])
            clfs = {k: RMI._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"]) for k, tr in src["training"].items() if k.split("/")[0] == "frozen_clean" and k.split("/")[1] == "none"}
            def _pm(a):
                return float(np.mean([RMI._predict_metrics(c, np.asarray(a, np.float32), y_t, device, win)["balanced_accuracy"] for c in clfs.values()]))
            c_sc = _pm(X_t)
            mi_cleans.append((_pm(den_mi(X_t, sfreq=256.0, channel_names=chs, task="mi")) - c_sc) * 100.0)
            inj = RMI.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=chs)
            mg = []
            for art in ARTIFACTS:
                n0 = inj.inject_dB(X_t, art, snr_db=[0.0], seed=RMI._stable_seed(meta["fold_seed"], "test", art))["noise"]
                for snr in CORE_SNRS:
                    xn = (X_t + n0 * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    mg.append((_pm(den_mi(xn, sfreq=256.0, channel_names=chs, task="mi")) - _pm(xn)) * 100.0)
            mi_gains.append(float(np.mean(mg)))

        res = {
            "model": m,
            "sleep_zs_gain_pp": round(float(np.mean(sl_gains)), 2),
            "sleep_zs_clean_pp": round(float(np.mean(sl_cleans)), 2),
            "ssvep_deep_zs_gain_pp": round(float(np.mean(sv_gains)), 2),
            "ssvep_deep_zs_clean_pp": round(float(np.mean(sv_cleans)), 2),
            "mi_zs_gain_pp": round(float(np.mean(mi_gains)), 2),
            "mi_zs_clean_pp": round(float(np.mean(mi_cleans)), 2),
        }
        results_all[m] = res
        print(f"[ZS-WideClean RESULT {m}] {json.dumps(res)}", flush=True)
        del model
        torch.cuda.empty_cache()

    (args.out_dir / "summary_wide_clean_aware_zs.json").write_text(json.dumps(results_all, indent=2), encoding="utf-8")
    print("[ZS-WideClean ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
