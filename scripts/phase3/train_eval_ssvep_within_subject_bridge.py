"""Batch 3.3: Within-subject DenoFlow bridge on ssvep_bench (35 subjects, 4-GPU sharded).

Cleanly bridges DenoFlow (He, Wang & Wu, KBS 2027)'s within-subject protocol to MTB-EEG's
exact held-out test block and held-out test-partition artifacts on all 35 ssvep_bench subjects:
  1. WithinSubj_DenoFlow_ComplexSpec: trained strictly on target subject's fit blocks (blocks 1-4,
     artifact_partition='train') with ZERO class labels (label-free per-subject calibration).
  2. WithinSubj_DenoFlow_FLOW_CLS: trained strictly on target subject's fit blocks + y_fit
     auxiliary 40-class classifier loss (DenoFlow KBS 2027 FLOW_CLS protocol).

Evaluated on identical test block 5 + test-partition artifacts (EOG, EMG, ECG, motion, EOG+EMG)
across frozen P1 FBCCA, CNNFormer, SSVEPformer, and P2 CNNFormer.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    RectifiedFlowDenoiser,
    SSVEP_COMPLEX_BANDS_HZ,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
    predict_decoders,
)
from train_eval_ssvep_denoflow import ARTIFACTS, AuxSSVEPSpecClassifier, PASSBAND_HZ, SNRS


class SingleSubjectNoisePool:
    """Fast per-subject training pool using only X_fit + train-partition artifacts."""

    def __init__(
        self,
        x_fit: np.ndarray,
        y_fit: np.ndarray,
        channels: List[str],
        sfreq: float,
        stim_onset_s: float,
        stim_len_s: float,
        art_pb: Dict[str, np.ndarray],
        art_bb_rms: Dict[str, np.ndarray],
        sp_bank: Dict[str, List[np.ndarray]],
        window_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.rng = np.random.RandomState(seed)
        self.window_size = int(window_size)
        self.sfreq = float(sfreq)
        self.n_ch = len(channels)
        self.trials = apply_zero_phase_bandpass(x_fit, sfreq=sfreq, low_hz=PASSBAND_HZ[0], high_hz=PASSBAND_HZ[1])
        x_bb = apply_zero_phase_bandpass(x_fit, sfreq=sfreq, low_hz=1.0, high_hz=45.0, order=3)
        self.raw_rms = np.sqrt(np.mean(np.square(x_bb), axis=(1, 2))).astype(np.float32)
        self.labels = np.asarray(y_fit, dtype=np.int64)
        self.s0 = int(0.64 * sfreq)
        self.s1 = max(self.s0, min(x_fit.shape[-1] - window_size, int((stim_onset_s + stim_len_s) * sfreq) - window_size))
        self.art_pb = art_pb
        self.art_bb_rms = art_bb_rms
        self.sp_bank = sp_bank

    def _sample_mc_noise(self, art: str, w: int) -> Tuple[np.ndarray, float]:
        sp_list = self.sp_bank[art]
        sp = sp_list[self.rng.randint(len(sp_list))]
        k_src = sp.shape[1]
        pool = self.art_pb[art]
        bb_rms = self.art_bb_rms[art]
        idx = self.rng.randint(0, len(pool), size=k_src)
        starts = self.rng.randint(0, max(1, pool.shape[1] - w + 1), size=k_src)
        src = np.stack([pool[idx[j], starts[j] : starts[j] + w] for j in range(k_src)], axis=0)
        mc_pb = sp @ src
        col_rms = np.sqrt(np.mean(np.square(sp), axis=0)) * bb_rms[idx]
        return mc_pb.astype(np.float32), float(np.sqrt(np.sum(np.square(col_rms))) + 1e-8)

    def sample_batch(self, batch_size: int, p_clean: float = 0.15):
        w = self.window_size
        n_trials, n_ch, t_len = self.trials.shape
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        labels_b = np.empty(batch_size, dtype=np.int64)
        is_stim = np.zeros(batch_size, dtype=np.bool_)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")

        for i in range(batch_size):
            tid = self.rng.randint(n_trials)
            if self.rng.rand() < 0.75:
                start = self.rng.randint(self.s0, self.s1 + 1)
                is_stim[i] = True
            else:
                start = self.rng.randint(0, t_len - w + 1)
                is_stim[i] = (self.s0 <= start <= self.s1)
            c_win = self.trials[tid, :, start : start + w]
            labels_b[i] = self.labels[tid]
            if self.rng.rand() < p_clean:
                n_win = c_win
            else:
                art = arts[self.rng.randint(len(arts))]
                if art == "EOG+EMG":
                    n1, bb1 = self._sample_mc_noise("EOG", w)
                    n2, bb2 = self._sample_mc_noise("EMG", w)
                    mc = 0.7071 * (n1 / max(bb1, 1e-6)) + 0.7071 * (n2 / max(bb2, 1e-6))
                    approx_bb = 1.0
                else:
                    mc, approx_bb = self._sample_mc_noise(art, w)
                snr_db = float(self.rng.uniform(-9.0, 8.0))
                if self.rng.rand() < 0.55:
                    rms_c = float(np.sqrt(np.mean(np.square(c_win))) + 1e-8)
                    rms_n = float(np.sqrt(np.mean(np.square(mc))) + 1e-8)
                    scale = (rms_c / rms_n) * (10.0 ** (-0.05 * snr_db))
                else:
                    scale = (max(float(self.raw_rms[tid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win

        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32), labels_b, is_stim


def fit_subject_denoflow(
    pool: SingleSubjectNoisePool,
    *,
    name: str,
    use_cls: bool,
    device: str,
    steps: int = 900,
    batch_size: int = 32,
    seed: int = 42,
) -> DenoFlowDenoiser:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Compact per-subject architecture to avoid overfitting 160 fit trials
    model = RectifiedFlowDenoiser(
        n_channels=pool.n_ch,
        window_size=256,
        steps=4,
        pre_channels=12,
        base_channels=32,
        temporal_kernel=16,
        temporal_layers=2,
        num_transformer_layers=2,
        nhead=8,
        dim_feedforward=256,
        dropout=0.2,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)

    aux_clf = AuxSSVEPSpecClassifier(n_channels=pool.n_ch, n_classes=40, sfreq=pool.sfreq).to(device) if use_cls else None
    opt_clf = torch.optim.AdamW(aux_clf.parameters(), lr=1.5e-3, weight_decay=2e-3) if aux_clf is not None else None

    for step in range(1, steps + 1):
        model.train()
        c_np, n_np, y_np, stim_np = pool.sample_batch(batch_size=batch_size, p_clean=0.15)
        clean = torch.from_numpy(c_np).unsqueeze(1).to(device, non_blocking=True)
        noisy = torch.from_numpy(n_np).unsqueeze(1).to(device, non_blocking=True)

        pred_v, tgt_v = model.velocity_target(clean, noisy)
        gen = model.rollout(noisy, steps=2)
        loss = (
            F.mse_loss(pred_v, tgt_v)
            + F.mse_loss(gen, clean)
            + 0.5 * frequency_balanced_complex_spectral_loss(gen, clean, sfreq=pool.sfreq, bands_hz=SSVEP_COMPLEX_BANDS_HZ)
        )

        if aux_clf is not None and opt_clf is not None:
            stim_mask = torch.from_numpy(stim_np).to(device)
            if bool(stim_mask.any()):
                y_t = torch.from_numpy(y_np).to(device)[stim_mask]
                c_s = clean[stim_mask]
                g_s = gen[stim_mask]
                aux_clf.train()
                opt_clf.zero_grad(set_to_none=True)
                loss_d = F.cross_entropy(aux_clf(c_s.detach()), y_t) + 0.5 * F.cross_entropy(aux_clf(g_s.detach()), y_t)
                loss_d.backward()
                torch.nn.utils.clip_grad_norm_(aux_clf.parameters(), 2.0)
                opt_clf.step()

                if step > int(0.2 * steps):
                    for p_c in aux_clf.parameters():
                        p_c.requires_grad_(False)
                    loss = loss + 0.1 * F.cross_entropy(aux_clf(g_s), y_t)
                    for p_c in aux_clf.parameters():
                        p_c.requires_grad_(True)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    return DenoFlowDenoiser(
        model,
        name=name,
        device=device,
        steps=4,
        window_size=256,
        hop_size=128,
        norm_mode="trial_rms",
        passband_hz=PASSBAND_HZ,
        passband_order=4,
        batch_windows=128,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="ssvep_bench", choices=["ssvep_bench", "ssvep_beta"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--steps", type=int, default=900)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/ssvep_within_subject_bridge"))
    args = p.parse_args()

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R
    from utils.noise_injector_v2 import NoiseInjectorV2, _build_artifact_spatial_mixing, _default_source_count

    subjects = list_ssvep_subjects(root, args.dataset)
    my_subjects = [s for i, s in enumerate(subjects) if i % args.num_shards == args.shard_idx]
    print(f"[Batch3.3 GPU{args.gpu} shard {args.shard_idx}/{args.num_shards}] {len(my_subjects)} subjects", flush=True)

    # Pre-load shared train-partition artifact pool once
    sample_b = load_ssvep_subject_bundle(root, args.dataset, my_subjects[0], load_decoders=False)
    channels = sample_b["channels"]
    sfreq = sample_b["sfreq"]
    inj_train = NoiseInjectorV2(sfreq=sfreq, seed=101, artifact_partition="train", channel_names=channels)
    art_pb, art_bb_rms, sp_bank = {}, {}, {}
    sp_rng = np.random.RandomState(101)
    for art in ARTIFACTS:
        raw_art = inj_train._preprocess_noise(inj_train._noise_cache[art].astype(np.float32), art)
        art_pb[art] = apply_zero_phase_bandpass(raw_art[:, None, :], sfreq=sfreq, low_hz=PASSBAND_HZ[0], high_hz=PASSBAND_HZ[1])[:, 0, :]
        art_bb_rms[art] = np.sqrt(np.mean(np.square(raw_art), axis=-1)).astype(np.float32)
        n_src = _default_source_count(art, len(channels))
        sp_bank[art] = [_build_artifact_spatial_mixing(art, len(channels), n_src, channels, sp_rng)[0].astype(np.float32) for _ in range(256)]

    t0 = time.time()
    for idx, subj in enumerate(my_subjects, 1):
        out_path = args.out_dir / args.dataset / f"{subj}.json"
        if is_shard_complete(out_path):
            continue
        b = load_ssvep_subject_bundle(root, args.dataset, subj, device=device, load_decoders=True)
        X_test, y_test = b["X_test"], b["y_test"]
        decoders = b["decoders"]
        freqs = b["freqs"]

        pool = SingleSubjectNoisePool(
            b["X_fit"],
            b["y_fit"],
            channels=channels,
            sfreq=sfreq,
            stim_onset_s=b["stim_onset_s"],
            stim_len_s=b["stim_len_s"],
            art_pb=art_pb,
            art_bb_rms=art_bb_rms,
            sp_bank=sp_bank,
            seed=int(b["fold_seed"]) + 7,
        )
        den_spec = fit_subject_denoflow(
            pool, name="WithinSubj_DenoFlow_ComplexSpec", use_cls=False, device=device, steps=args.steps, seed=int(b["fold_seed"]) + 11
        )
        den_cls = fit_subject_denoflow(
            pool, name="WithinSubj_DenoFlow_FLOW_CLS", use_cls=True, device=device, steps=args.steps, seed=int(b["fold_seed"]) + 23
        )
        denoisers = [den_spec, den_cls]

        state = {
            "schema_version": "mtb-eeg-phase3-ssvep-within-bridge-v1",
            "status": "running",
            "dataset": args.dataset,
            "subject": subj,
            "clean": predict_decoders(decoders, X_test, y_test, root),
            "clean_preservation": {},
            "broadband": {},
            "inband_8_80": {},
            "composite": {},
        }
        for den in denoisers:
            z_c = den(X_test, sfreq=sfreq, channel_names=channels, task="ssvep")
            state["clean_preservation"][den.name] = {
                "metrics": predict_decoders(decoders, z_c, y_test, root),
                "harmonics": compute_harmonic_retention(z_c, X_test, y_test, freqs, sfreq=sfreq),
            }

        inj_test = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db = {}
        for art in ARTIFACTS:
            inj = inj_test.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))
            noises_0db[art] = inj["noise"]
            for mode_name in ("broadband", "inband_8_80"):
                for snr in SNRS:
                    ck = f"{art}_{snr:.1f}dB"
                    if mode_name == "broadband":
                        x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    else:
                        x_noisy = (X_test + make_inband_scaled_noise(X_test, noises_0db[art], snr, sfreq=sfreq)).astype(np.float32)
                    entry = {"noisy": predict_decoders(decoders, x_noisy, y_test, root), "methods": {}}
                    for den in denoisers:
                        z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                        m_entry = {"metrics": predict_decoders(decoders, z, y_test, root)}
                        if snr in (-5.0, 0.0):
                            m_entry["harmonics"] = compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq)
                        entry["methods"][den.name] = m_entry
                    state[mode_name][ck] = entry

        for snr in (-5.0, 0.0, 5.0):
            comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)
            x_noisy = (X_test + comp).astype(np.float32)
            entry = {"noisy": predict_decoders(decoders, x_noisy, y_test, root), "methods": {}}
            for den in denoisers:
                z = den(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep")
                entry["methods"][den.name] = {
                    "metrics": predict_decoders(decoders, z, y_test, root),
                    "harmonics": compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq),
                }
            state["composite"][f"EOG+EMG_{snr:.1f}dB"] = entry

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Batch3.3 GPU{args.gpu}] {idx}/{len(my_subjects)} ({subj}) elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
