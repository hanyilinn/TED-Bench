"""Batch 3.4: Cross-task validation of blind DenoFlow-ComplexSpec on MI (22-ch) and Sleep (1-ch).

Strictly zero-subject-leakage & zero-artifact-leakage cross-task validation:
  1. Motor Imagery (mi_bci, BCIC-IV-2a, 22 channels, 256 Hz):
     For each target subject s in {A01..A09}, trains a blind 22-ch DenoFlow-MC+ComplexSpec
     strictly on the OTHER 8 subjects' session1_clean + artifact_partition='train', and evaluates
     zero-shot on BOTH cross_session/s (session2_clean) and zero_cal/s (test_clean) across
     frozen P1 & P2 EEGNetRef and IFNet decoders on clean, 4 artifacts (-5, 0, +5 dB), and
     composite EOG+EMG blind stress tests.
  2. Sleep Staging (mass_ss3 <-> sleepedf78, 1 channel, 256 Hz denoiser -> 100 Hz decoder):
     Cross-dataset zero-shot transfer:
       - mass2sleepedf: trains blind 1D DenoFlow-1D+ComplexSpec strictly on MASS-SS3 +
         artifact_partition='train' -> evaluates ZERO-SHOT (NO manual alpha-blending!) on
         all 5 subject_wise folds of Sleep-EDF-78 across P1/P2 AttnSleep & DeepSleepNet.
       - sleepedf2mass: trains strictly on Sleep-EDF-78 + artifact_partition='train' ->
         evaluates ZERO-SHOT on all 5 subject_wise folds of MASS-SS3.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn.functional as F

from mtb_eeg.denoiser.denoflow import (
    DenoFlowDenoiser,
    MI_COMPLEX_BANDS_HZ,
    RectifiedFlowDenoiser,
    SLEEP_COMPLEX_BANDS_HZ,
    apply_zero_phase_bandpass,
    frequency_balanced_complex_spectral_loss,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import make_composite_noise

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
MI_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ==============================================================================
# Motor Imagery (BCIC-IV-2a, 22-ch LOSO)
# ==============================================================================


class MINoisePool:
    def __init__(
        self,
        trials_list: List[np.ndarray],
        channels: List[str],
        legacy_root: Path,
        sfreq: float = 256.0,
        window_size: int = 256,
        passband_hz: Tuple[float, float] = (0.5, 45.0),
        seed: int = 42,
    ) -> None:
        root = legacy_root.resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from utils.noise_injector_v2 import NoiseInjectorV2, _build_artifact_spatial_mixing, _default_source_count

        self.rng = np.random.RandomState(seed)
        self.window_size = int(window_size)
        self.sfreq = float(sfreq)
        self.channels = list(channels)
        self.n_ch = len(channels)
        self.passband_hz = passband_hz

        self.trials = [
            apply_zero_phase_bandpass(arr, sfreq=sfreq, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4)
            for arr in trials_list
        ]
        self.flat_trials = np.concatenate(self.trials, axis=0)  # (N, 22, T)
        x_bb = apply_zero_phase_bandpass(self.flat_trials, sfreq=sfreq, low_hz=1.0, high_hz=45.0, order=3)
        self.raw_rms = np.sqrt(np.mean(np.square(x_bb), axis=(1, 2))).astype(np.float32)

        noise_dir = root / "denoisers" / "noise_source"
        inj = NoiseInjectorV2(sfreq=sfreq, seed=seed, artifact_partition="train", channel_names=self.channels,
                              noise_dir=noise_dir if noise_dir.is_dir() else None)
        self.artifact_partition = inj.artifact_partition
        self.art_pb: Dict[str, np.ndarray] = {}
        self.art_bb_rms: Dict[str, np.ndarray] = {}
        self.sp_bank: Dict[str, List[np.ndarray]] = {}
        for art in ARTIFACTS:
            raw_art = inj._preprocess_noise(inj._noise_cache[art].astype(np.float32), art)
            self.art_pb[art] = apply_zero_phase_bandpass(
                raw_art[:, None, :], sfreq=sfreq, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4
            )[:, 0, :]
            self.art_bb_rms[art] = np.sqrt(np.mean(np.square(raw_art), axis=-1)).astype(np.float32)
            n_src = _default_source_count(art, self.n_ch)
            self.sp_bank[art] = [
                _build_artifact_spatial_mixing(art, self.n_ch, n_src, self.channels, self.rng)[0].astype(np.float32)
                for _ in range(128)
            ]

    def _sample_mc_noise(self, art: str, w: int) -> Tuple[np.ndarray, float]:
        sp_list = self.sp_bank[art]
        sp = sp_list[self.rng.randint(len(sp_list))]
        k_src = sp.shape[1]
        pool = self.art_pb[art]
        bb = self.art_bb_rms[art]
        idx = self.rng.randint(0, len(pool), size=k_src)
        starts = self.rng.randint(0, max(1, pool.shape[1] - w + 1), size=k_src)
        src = np.stack([pool[idx[j], starts[j] : starts[j] + w] for j in range(k_src)], axis=0)
        mc = sp @ src
        col_rms = np.sqrt(np.mean(np.square(sp), axis=0)) * bb[idx]
        return mc.astype(np.float32), float(np.sqrt(np.sum(np.square(col_rms))) + 1e-8)

    def sample_batch(self, batch_size: int, p_clean: float = 0.15) -> Tuple[np.ndarray, np.ndarray]:
        w = self.window_size
        n_trials, n_ch, t_len = self.flat_trials.shape
        clean_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, n_ch, w), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            tid = self.rng.randint(n_trials)
            start = self.rng.randint(0, t_len - w + 1)
            c_win = self.flat_trials[tid, :, start : start + w]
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
                snr_db = float(self.rng.uniform(-8.0, 8.0))
                scale = (max(float(self.raw_rms[tid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + mc * scale
            clean_b[i] = c_win
            noisy_b[i] = n_win

        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


def run_mi_loso(args) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    all_subjects = [f"A{i:02d}" for i in range(1, 10)]
    my_subjects = [s for i, s in enumerate(all_subjects) if i % args.num_shards == args.shard_idx]
    print(f"[Batch3.4 MI GPU{args.gpu} shard {args.shard_idx}/{args.num_shards}] subjects={my_subjects}", flush=True)

    # Pre-load all 9 subjects' session1_clean once for LOSO training pools
    sess1_by_subj: Dict[str, np.ndarray] = {}
    for s in all_subjects:
        src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session" / s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        cache = root / src["split_meta"]["cache_root"]
        folder = cache / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        sess1_by_subj[s] = np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    t0 = time.time()
    for target_s in my_subjects:
        out_path = args.out_dir / "mi_bci" / f"{target_s}.json"
        if is_shard_complete(out_path):
            continue

        # Train blind 22-ch DenoFlow strictly on OTHER 8 subjects' session1_clean
        train_arrays = [sess1_by_subj[s] for s in all_subjects if s != target_s]
        pool = MINoisePool(train_arrays, MI_CHANNELS, root, sfreq=256.0, window_size=256, passband_hz=(0.5, 45.0), seed=42 + int(target_s[1:]))

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = RectifiedFlowDenoiser(
            n_channels=22,
            window_size=256,
            steps=4,
            pre_channels=12,
            base_channels=48,
            temporal_kernel=16,
            temporal_layers=2,
            num_transformer_layers=3,
            nhead=8,
            dim_feedforward=384,
            dropout=0.15,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.mi_steps, eta_min=1e-5)

        for step in range(1, args.mi_steps + 1):
            model.train()
            c_np, n_np = pool.sample_batch(batch_size=32, p_clean=0.15)
            clean = torch.from_numpy(c_np).unsqueeze(1).to(device, non_blocking=True)
            noisy = torch.from_numpy(n_np).unsqueeze(1).to(device, non_blocking=True)
            pred_v, tgt_v = model.velocity_target(clean, noisy)
            gen = model.rollout(noisy, steps=2)
            loss = (
                F.mse_loss(pred_v, tgt_v)
                + F.mse_loss(gen, clean)
                + 0.4 * frequency_balanced_complex_spectral_loss(gen, clean, sfreq=256.0, bands_hz=MI_COMPLEX_BANDS_HZ)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        den = DenoFlowDenoiser(
            model,
            name="DenoFlow_MC_ComplexSpec",
            device=device,
            steps=4,
            window_size=256,
            hop_size=128,
            norm_mode="trial_rms",
            passband_hz=(0.5, 45.0),
            passband_order=4,
            batch_windows=64,
        )
        den.save_checkpoint(args.out_dir / "mi_bci" / "ckpts" / f"{target_s}.pt")

        # Evaluate zero-shot on BOTH cross_session and zero_cal for target_s
        state = {
            "schema_version": "mtb-eeg-phase3-mi-denoflow-v1",
            "status": "running",
            "dataset": "mi_bci",
            "subject": target_s,
            "num_parameters": den.count_parameters(),
            "paradigms": {},
        }
        for paradigm in ("cross_session", "zero_cal"):
            src_dir = root / "results_mi_v2_artifact_eval" / "mi_bci" / paradigm / target_s
            if not (src_dir / "manifest.json").is_file():
                continue
            src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = src["split_meta"]
            cache = root / meta["cache_root"]
            folder = cache / "folds" / src["split"] if paradigm == "zero_cal" else cache / src["split"]
            cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            x_key, y_key = ("test_clean", "test_labels") if paradigm == "zero_cal" else ("session2_clean", "session2_labels")
            X_test = np.asarray(R.load_array(folder, cm["arrays"][x_key], verify_hash=False), dtype=np.float32)
            y_test = np.asarray(R.load_array(folder, cm["arrays"][y_key], verify_hash=False))
            window = R._Window(*src["window"])
            channels = list(meta.get("channels") or []) or MI_CHANNELS

            clfs = {}
            for key, tr in src["training"].items():
                prot, den_tag, _ = key.split("/")
                if prot in ("frozen_clean", "noise_augmented") and den_tag == "none":
                    clfs[key] = R._load_pickle(src_dir / "classifier_checkpoints" / key, tr["checkpoint"])

            def _pred(data):
                arr = np.asarray(data, dtype=np.float32)
                return {
                    k: {
                        "balanced_accuracy": float(R._predict_metrics(clf, arr, y_test, device, window)["balanced_accuracy"]),
                        "accuracy": float(R._predict_metrics(clf, arr, y_test, device, window)["accuracy"]),
                    }
                    for k, clf in sorted(clfs.items())
                }

            p_state = {
                "clean": _pred(X_test),
                "clean_preservation": _pred(den(X_test, sfreq=256.0, channel_names=channels, task="mi")),
                "conditions": {},
                "composite": {},
            }
            inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db = {}
            for art in ARTIFACTS:
                r_inj = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))
                noises_0db[art] = r_inj["noise"]
                for snr in CORE_SNRS:
                    x_noisy = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    z = den(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                    p_state["conditions"][f"{art}_{snr:.1f}dB"] = {
                        "noisy": _pred(x_noisy),
                        "denoised": _pred(z),
                    }
            for snr in CORE_SNRS:
                comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=X_test)
                x_noisy = (X_test + comp).astype(np.float32)
                z = den(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                p_state["composite"][f"EOG+EMG_{snr:.1f}dB"] = {
                    "noisy": _pred(x_noisy),
                    "denoised": _pred(z),
                }
            state["paradigms"][paradigm] = p_state

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Batch3.4 MI GPU{args.gpu}] {target_s} complete elapsed={time.time()-t0:.1f}s", flush=True)


# ==============================================================================
# Sleep Staging (Cross-Dataset Zero-Shot: mass_ss3 <-> sleepedf78, 1-ch)
# ==============================================================================


class SleepNoisePool:
    def __init__(
        self,
        epochs256: np.ndarray,
        legacy_root: Path,
        window_size: int = 512,
        passband_hz: Tuple[float, float] = (0.3, 40.0),
        seed: int = 42,
        sleep_train_inband_rms: bool = False,
    ) -> None:
        root = legacy_root.resolve()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        from utils.noise_injector_v2 import NoiseInjectorV2

        self.rng = np.random.RandomState(seed)
        self.window_size = int(window_size)
        self.sfreq = 256.0
        # Pre-filter clean training epochs to [0.3, 40 Hz]
        self.epochs = apply_zero_phase_bandpass(
            epochs256[:, None, :], sfreq=256.0, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4
        )[:, 0, :]
        self.ep_rms = np.sqrt(np.mean(np.square(self.epochs), axis=-1)).astype(np.float32)

        noise_dir = root / "denoisers" / "noise_source"
        inj = NoiseInjectorV2(sfreq=256.0, seed=seed, artifact_partition="train", channel_names=["Fpz-Cz"],
                              noise_dir=noise_dir if noise_dir.is_dir() else None)
        self.art_pb: Dict[str, np.ndarray] = {}
        self.art_bb_rms: Dict[str, np.ndarray] = {}
        for art in ARTIFACTS:
            raw = inj._preprocess_noise(inj._noise_cache[art].astype(np.float32), art)
            self.art_pb[art] = apply_zero_phase_bandpass(
                raw[:, None, :], sfreq=256.0, low_hz=passband_hz[0], high_hz=passband_hz[1], order=4
            )[:, 0, :]
            self.art_bb_rms[art] = np.sqrt(np.mean(np.square(raw), axis=-1)).astype(np.float32)

        self.art_rms = self.art_bb_rms
        if sleep_train_inband_rms:
            self.art_rms = {art: np.std(pb, axis=-1, dtype=np.float64).astype(np.float32)
                            for art, pb in self.art_pb.items()}

    def _sample_1d_noise(self, art: str, w: int) -> Tuple[np.ndarray, float]:
        pool = self.art_pb[art]
        bb = self.art_rms[art]
        idx = self.rng.randint(len(pool))
        seg = pool[idx]
        if seg.shape[0] >= w:
            s = self.rng.randint(0, seg.shape[0] - w + 1)
            return seg[s : s + w], float(bb[idx])
        reps = int(np.ceil(w / seg.shape[0]))
        tiled = np.tile(seg, reps)[:w]
        return tiled, float(bb[idx])

    def sample_batch(self, batch_size: int, p_clean: float = 0.20) -> Tuple[np.ndarray, np.ndarray]:
        w = self.window_size
        n_ep, t_len = self.epochs.shape
        clean_b = np.empty((batch_size, 1, w), dtype=np.float32)
        noisy_b = np.empty((batch_size, 1, w), dtype=np.float32)
        arts = ("EOG", "EMG", "ECG", "motion", "EOG+EMG")
        for i in range(batch_size):
            eid = self.rng.randint(n_ep)
            start = self.rng.randint(0, t_len - w + 1)
            c_win = self.epochs[eid, start : start + w]
            if self.rng.rand() < p_clean:
                n_win = c_win
            else:
                art = arts[self.rng.randint(len(arts))]
                if art == "EOG+EMG":
                    n1, bb1 = self._sample_1d_noise("EOG", w)
                    n2, bb2 = self._sample_1d_noise("EMG", w)
                    ns = 0.7071 * (n1 / max(bb1, 1e-6)) + 0.7071 * (n2 / max(bb2, 1e-6))
                    approx_bb = 1.0
                else:
                    ns, approx_bb = self._sample_1d_noise(art, w)
                snr_db = float(self.rng.uniform(-8.0, 8.0))
                scale = (max(float(self.ep_rms[eid]), 1e-6) / max(approx_bb, 1e-8)) * (10.0 ** (-0.05 * snr_db))
                n_win = c_win + ns * scale
            clean_b[i, 0] = c_win
            noisy_b[i, 0] = n_win

        scale = np.sqrt(np.mean(np.square(noisy_b), axis=(1, 2), keepdims=True))
        scale = np.where(scale < 1e-8, 1.0, scale).astype(np.float32)
        return (clean_b / scale).astype(np.float32), (noisy_b / scale).astype(np.float32)


def run_sleep_cross_dataset(args) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    helpers = _load_mod("mtb_sleep_h", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")

    dir_map = {
        "mass2sleepedf": ("mass_ss3", "sleepedf78"),
        "sleepedf2mass": ("sleepedf78", "mass_ss3"),
    }
    train_ds, eval_ds = dir_map[args.sleep_direction]
    out_root = args.out_dir / "sleep" / args.sleep_direction
    ckpt_path = out_root / "model.pt"

    if ckpt_path.is_file():
        print(f"[Batch3.4 Sleep {args.sleep_direction}] loading checkpoint {ckpt_path}", flush=True)
        den = DenoFlowDenoiser.from_checkpoint(ckpt_path, device=device)
    else:
        # Load clean epochs from fold_01..fold_03 of train_ds (strictly different dataset from eval_ds!)
        ns_tr = SimpleNamespace(dataset=train_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
        chunks = []
        for fold in ("fold_01", "fold_02", "fold_03"):
            x_raw, _, _ = helpers.load_test_only(ns_tr, R._resolve_split(train_ds, "subject_wise", fold))
            # Subsample up to 4000 epochs per fold to keep RAM tiny (~12k 30s epochs = ~180k 2s windows!)
            step_sub = max(1, len(x_raw) // 4000)
            chunks.append(R._to256(x_raw[::step_sub]))
            del x_raw
        train_ep = np.concatenate(chunks, axis=0)
        print(f"[Batch3.4 Sleep {args.sleep_direction}] loaded {len(train_ep)} train epochs from {train_ds}", flush=True)

        pool = SleepNoisePool(train_ep, root, window_size=512, passband_hz=(0.3, 40.0), seed=42)
        del train_ep

        random.seed(42)
        np.random.seed(42)
        torch.manual_seed(42)
        model = RectifiedFlowDenoiser(
            n_channels=1,
            window_size=512,
            steps=4,
            pre_channels=16,
            base_channels=48,
            temporal_kernel=16,
            temporal_layers=2,
            num_transformer_layers=4,
            nhead=8,
            dim_feedforward=512,
            dropout=0.1,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.sleep_steps, eta_min=1e-5)

        t0 = time.time()
        for step in range(1, args.sleep_steps + 1):
            model.train()
            c_np, n_np = pool.sample_batch(batch_size=64, p_clean=0.20)
            clean = torch.from_numpy(c_np).unsqueeze(1).to(device, non_blocking=True)
            noisy = torch.from_numpy(n_np).unsqueeze(1).to(device, non_blocking=True)
            pred_v, tgt_v = model.velocity_target(clean, noisy)
            gen = model.rollout(noisy, steps=2)
            loss = (
                F.mse_loss(pred_v, tgt_v)
                + F.mse_loss(gen, clean)
                + 0.4 * frequency_balanced_complex_spectral_loss(gen, clean, sfreq=256.0, bands_hz=SLEEP_COMPLEX_BANDS_HZ)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if step % 1000 == 0 or step == args.sleep_steps:
                print(f"[Sleep {args.sleep_direction}] step {step}/{args.sleep_steps} loss={loss.item():.4f} t={time.time()-t0:.1f}s", flush=True)

        den = DenoFlowDenoiser(
            model,
            name="DenoFlow_1D_ComplexSpec",
            device=device,
            steps=4,
            window_size=512,
            hop_size=256,
            norm_mode="trial_rms",
            passband_hz=(0.3, 40.0),
            passband_order=4,
            batch_windows=256,
        )
        den.save_checkpoint(ckpt_path, extra_meta={"direction": args.sleep_direction})

    # Zero-shot evaluation on ALL 5 subject_wise folds of eval_ds (NO manual alpha-blending!)
    ns_ev = SimpleNamespace(dataset=eval_ds, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL[eval_ds]["name"]
    for fold in ("fold_01", "fold_02", "fold_03", "fold_04", "fold_05"):
        out_path = out_root / "eval_folds" / f"{fold}.json"
        if is_shard_complete(out_path):
            continue
        split_dir = root / "results_sleep_artifact_eval_v1" / eval_ds / "subject_wise" / fold
        if not split_dir.is_dir():
            continue
        x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split(eval_ds, "subject_wise", fold))
        clean256 = R._to256(x_raw)[:, None, :]
        clean100 = R._to100(clean256[:, 0, :])
        del x_raw

        clfs = {}
        ckpt_base = split_dir / "classifier_checkpoints"
        for dec in ("AttnSleep", "DeepSleepNet"):
            for prot in ("frozen_clean", "noise_augmented"):
                cp = ckpt_base / prot / "none" / dec / "classifier.pkl"
                if cp.is_file():
                    clf = R._pickle_load_cpu(cp)
                    R._to_device(clf, device)
                    clfs[(dec, prot)] = clf

        def _pred100(x100_2d):
            res = {}
            for (dec, prot), clf in sorted(clfs.items()):
                proba = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids)
                pred = proba.argmax(axis=1)
                f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                res[f"{prot}/none/{dec}"] = {
                    "macro_f1": float(f1s.mean()),
                    "accuracy": float(np.mean(pred == y_test)),
                }
            return res

        def _denoise_sleep(x256_3d):
            # Chunk over epochs to keep GPU memory low
            outs = []
            for s in range(0, len(x256_3d), 256):
                outs.append(den(x256_3d[s : s + 256], sfreq=256.0, task="sleep"))
            z256 = np.concatenate(outs, axis=0)
            return R._to100(z256[:, 0, :])

        state = {
            "schema_version": "mtb-eeg-phase3-sleep-denoflow-v1",
            "status": "running",
            "direction": args.sleep_direction,
            "eval_dataset": eval_ds,
            "fold": fold,
            "clean": _pred100(clean100),
            "clean_preservation": _pred100(_denoise_sleep(clean256)),
            "conditions": {},
            "composite": {},
        }
        seed = R._stable_seed(R.BASE_SPLIT_SEED, eval_ds, "subject_wise", fold)
        inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
        noises_0db = {}
        for art in ARTIFACTS:
            r_inj = inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))
            noises_0db[art] = r_inj["noise"]
            for snr in CORE_SNRS:
                x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                x100 = R._to100(x256[:, 0, :])
                z100 = _denoise_sleep(x256)
                state["conditions"][f"{art}_{snr:.1f}dB"] = {
                    "noisy": _pred100(x100),
                    "denoised": _pred100(z100),
                }
        for snr in CORE_SNRS:
            comp = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=snr, x_clean=clean256)
            x256 = (clean256 + comp).astype(np.float32)
            state["composite"][f"EOG+EMG_{snr:.1f}dB"] = {
                "noisy": _pred100(R._to100(x256[:, 0, :])),
                "denoised": _pred100(_denoise_sleep(x256)),
            }

        state["status"] = "complete"
        atomic_write_json(out_path, state)
        print(f"[Batch3.4 Sleep {args.sleep_direction}] {eval_ds}/{fold} complete", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("mi", "sleep"), required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--mi-steps", type=int, default=1800)
    p.add_argument("--sleep-steps", type=int, default=3500)
    p.add_argument("--sleep-direction", choices=("mass2sleepedf", "sleepedf2mass"), default="mass2sleepedf")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/cross_task_denoflow"))
    args = p.parse_args()

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if args.task == "mi":
        run_mi_loso(args)
    else:
        run_sleep_cross_dataset(args)


if __name__ == "__main__":
    main()
