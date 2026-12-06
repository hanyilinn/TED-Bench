"""Public Plug-and-Play Evaluation Entry Point for New EEG Denoisers (MTB-EEG v2.1 Benchmark).

Allows any researcher to benchmark a custom EEG denoising model on the exact same
10-point SNR (-7..+2 dB) 5-dataset multi-decoder protocol used by all 18 published baselines,
and automatically compare against the MTB-EEG v2.1 reference leaderboard.

Quick-Start Usage:
  1. Implement a subclass of `mtb_eeg.denoiser.base.BaseDenoiser` (or any callable class
     providing `denoise(self, x: np.ndarray, sfreq: float, artifact_type=None, channel_names=None, task=None) -> np.ndarray`,
     where `x` has shape `(N_trials, N_channels, N_samples)` in float32).
  2. Run:
     PYTHONPATH=src python3 scripts/phase9_snr10_v21/evaluate_new_denoiser.py \
         --plugin path/to/my_denoiser.py:MyDenoiserClass \
         --name MyNewModel \
         --tasks mi,openbmi,emotion,sleep,ssvep \
         --gpu 0 \
         --out-dir runs/custom_eval/MyNewModel

  Outputs:
    - Per-subject/fold JSON shards matching the exact MTB-EEG v2.1 schema
    - `custom_leaderboard_comparison.md` showing your model ranked side-by-side against
      all 18 published baselines across the 10-point SNR (-7..+2 dB) grid.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch

_THIS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _THIS_DIR.parent
for _sub in ("phase2", "phase3", "phase5_bandroutenet", "phase7_unified_benchmark"):
    _p = str(_SCRIPTS_DIR / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from common import atomic_write_json, is_shard_complete
from model_factory import ARTIFACTS
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass
from mtb_eeg.metrics.signal import DEFAULT_BANDS
from run_bandroutenet_4task import SLEEP_BANDS, SSVEP_HARMONIC_BANDS, _pack_rf
from run_unified_4task import _load_mod
from snr10_pools import ANCHOR_RF_SNRS, SNR_10, fast_signal_metrics
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_composite_noise,
    make_inband_scaled_noise,
    predict_decoders,
)
from train_eval_cross_task_denoflow import MI_CHANNELS

COMP_SNRS = (-5.0, -2.0, 0.0, 2.0)


def load_plugin_denoiser(spec: str, init_kwargs: Dict[str, Any]):
    """Load denoiser from `file.py:ClassName` or `module.path:ClassName`."""
    if ":" not in spec:
        raise ValueError(f"--plugin must be 'path/to/file.py:ClassName' or 'pkg.mod:ClassName', got {spec!r}")
    mod_ref, attr = spec.rsplit(":", 1)
    p = Path(mod_ref)
    if p.suffix == ".py" or p.is_file():
        mspec = importlib.util.spec_from_file_location("mtb_custom_plugin", str(p.resolve()))
        if mspec is None or mspec.loader is None:
            raise ImportError(f"Cannot load plugin module from {p}")
        mod = importlib.util.module_from_spec(mspec)
        mspec.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_ref)
    cls_or_fn = getattr(mod, attr)
    inst = cls_or_fn(**init_kwargs)
    if not hasattr(inst, "denoise") and not callable(inst):
        raise TypeError(f"Plugin {spec!r} must provide a .denoise(x, sfreq, ...) method or be callable")
    return inst


def _call_denoiser(den, x: np.ndarray, sfreq: float, artifact_type: str, channels: Optional[List[str]], task: str) -> np.ndarray:
    if hasattr(den, "denoise"):
        out = den.denoise(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channels, task=task)
    else:
        out = den(x, sfreq=sfreq, artifact_type=artifact_type, channel_names=channels, task=task)
    arr = np.asarray(out, dtype=np.float32)
    if arr.shape != x.shape:
        raise ValueError(f"Denoiser output shape {arr.shape} != input shape {x.shape}")
    return arr


def eval_custom_mi(den, name: str, args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    subjects = [s.strip() for s in args.subjects.split(",")] if args.subjects else [f"A{i:02d}" for i in range(1, 10)]
    out_root = args.out_dir / "custom_eval" / "mi_bci" / name
    for target_s in subjects:
        out_path = out_root / f"{target_s}.json"
        if is_shard_complete(out_path):
            continue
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
            if k.split("/")[0] in ("frozen_clean", "noise_augmented") and k.split("/")[1] == "none"
        }

        def _pred(data):
            arr = np.asarray(data, dtype=np.float32)
            return {
                k: {
                    "balanced_accuracy": float(res["balanced_accuracy"]),
                    "accuracy": float(res["accuracy"]),
                }
                for k, clf in sorted(clfs.items())
                for res in [R._predict_metrics(clf, arr, y_test, device, window)]
            }

        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        t0 = time.time()
        z_clean = _call_denoiser(den, X_test, 256.0, "EOG", channels, "mi")
        lat_ms = (time.time() - t0) / max(1, len(X_test)) * 1000.0
        inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db = {art: inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"] for art in ARTIFACTS}
        comp_0db = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=X_test)

        p_state: Dict[str, Any] = {
            "latency_ms_per_trial": round(lat_ms, 3),
            "clean": _pred(X_test),
            "clean_preservation": _pred(z_clean),
            "conditions": {},
            "composite": {},
        }
        for art in ARTIFACTS:
            for snr in SNR_10:
                ck = f"{art}_{snr:.1f}dB"
                xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = _call_denoiser(den, xn, 256.0, art, channels, "mi")
                p_state["conditions"][ck] = {
                    "noisy": _pred(xn),
                    "denoised": _pred(zd),
                    "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                }
        for snr in COMP_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            xn = (X_test + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
            zd = _call_denoiser(den, xn, 256.0, "EOG", channels, "mi")
            p_state["composite"][ck] = {
                "noisy": _pred(xn),
                "denoised": _pred(zd),
                "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
            }
        atomic_write_json(out_path, {
            "schema_version": "mtb-eeg-v21-snr10-mi",
            "status": "complete",
            "track": "custom_eval",
            "model": name,
            "subject": target_s,
            "snr_grid": list(SNR_10),
            "paradigms": {"cross_session": p_state},
        })
        print(f"[MTB-EEG Custom MI {name}] {target_s} done (lat={lat_ms:.1f}ms)", flush=True)


def eval_custom_ssvep(den, name: str, args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R

    subjects = list_ssvep_subjects(root, "ssvep_bench")
    if args.subjects:
        keep = {s.strip() for s in args.subjects.split(",")}
        subjects = [s for s in subjects if s in keep]
    out_root = args.out_dir / "custom_eval" / "ssvep_ssvep_bench" / name
    for subj in subjects:
        out_path = out_root / f"{subj}.json"
        if is_shard_complete(out_path):
            continue
        b = load_ssvep_subject_bundle(root, "ssvep_bench", subj, device=device, load_decoders=True)
        X_test, y_test, channels, freqs, sfreq, decoders = b["X_test"], b["y_test"], b["channels"], b["freqs"], b["sfreq"], b["decoders"]
        X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        t0 = time.time()
        z_c = _call_denoiser(den, X_test, sfreq, "EOG", channels, "ssvep")
        lat_ms = (time.time() - t0) / max(1, len(X_test)) * 1000.0
        inj = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
        ib_0db = {
            art: make_inband_scaled_noise(X_test, inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(int(b["fold_seed"]), "test", art))["noise"], 0.0, sfreq=sfreq)
            for art in ARTIFACTS
        }
        comp_ib_0db = make_inband_scaled_noise(X_test, 0.7071 * ib_0db["EOG"] + 0.7071 * ib_0db["EMG"], 0.0, sfreq=sfreq)
        state: Dict[str, Any] = {
            "schema_version": "mtb-eeg-v21-snr10-ssvep-inband",
            "status": "complete",
            "track": "custom_eval",
            "model": name,
            "subject": subj,
            "snr_grid": list(SNR_10),
            "latency_ms_per_trial": round(lat_ms, 3),
            "clean": predict_decoders(decoders, X_test, y_test, root),
            "clean_preservation": {"metrics": predict_decoders(decoders, z_c, y_test, root)},
            "inband_8_80": {},
            "composite_inband_8_80": {},
        }
        for art in ARTIFACTS:
            for snr in SNR_10:
                ck = f"{art}_{snr:.1f}dB"
                xn = (X_test + ib_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = _call_denoiser(den, xn, sfreq, art, channels, "ssvep")
                xn_pb = apply_zero_phase_bandpass(xn[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                zd_pb = apply_zero_phase_bandpass(zd[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
                state["inband_8_80"][ck] = {
                    "noisy": predict_decoders(decoders, xn, y_test, root),
                    "denoised": predict_decoders(decoders, zd, y_test, root),
                    "sig_inband": fast_signal_metrics(xn_pb, zd_pb, X_clean_pb[rf_idx]),
                }
        for snr in COMP_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            xn = (X_test + comp_ib_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
            zd = _call_denoiser(den, xn, sfreq, "EOG", channels, "ssvep")
            xn_pb = apply_zero_phase_bandpass(xn[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            zd_pb = apply_zero_phase_bandpass(zd[rf_idx], sfreq=sfreq, low_hz=6.0, high_hz=90.0)
            state["composite_inband_8_80"][ck] = {
                "noisy": predict_decoders(decoders, xn, y_test, root),
                "denoised": predict_decoders(decoders, zd, y_test, root),
                "sig_inband": fast_signal_metrics(xn_pb, zd_pb, X_clean_pb[rf_idx]),
            }
        atomic_write_json(out_path, state)
        print(f"[MTB-EEG Custom SSVEP {name}] {subj} done (lat={lat_ms:.1f}ms)", flush=True)


def eval_custom_sleep(den, name: str, args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_custom", root / "run_sleep_attnsleep_residual_grid_v1.py")
    ns_ev = SimpleNamespace(dataset="mass_ss3", cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=False)
    ch_name = sleep_loader.DECODE_CHANNEL["mass_ss3"]["name"]
    folds = [f.strip() for f in args.folds.split(",")] if args.folds else [f"fold_0{i}" for i in range(1, 6)]
    out_root = args.out_dir / "custom_eval" / "sleep_sleepedf2mass" / name

    for fold in folds:
        out_path = out_root / f"{fold}.json"
        if is_shard_complete(out_path):
            continue
        split_dir = root / "results_sleep_artifact_eval_v1" / "mass_ss3" / "subject_wise" / fold
        x_raw, y_test, rec_ids = helpers.load_test_only(ns_ev, R._resolve_split("mass_ss3", "subject_wise", fold))
        clean256 = R._to256(x_raw)[:, None, :]
        clean100 = R._to100(clean256[:, 0, :])
        clfs = {}
        for dec in ("AttnSleep", "DeepSleepNet"):
            for prot in ("frozen_clean", "noise_augmented"):
                cp = split_dir / "classifier_checkpoints" / prot / "none" / dec / "classifier.pkl"
                if cp.is_file():
                    clf = R._pickle_load_cpu(cp)
                    R._to_device(clf, device)
                    clfs[(dec, prot)] = clf

        def _pred100(x100_2d):
            res = {}
            for (dec, prot), clf in sorted(clfs.items()):
                pred = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids).argmax(axis=1)
                f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
                res[f"{prot}/none/{dec}"] = {"macro_f1": float(f1s.mean()), "accuracy": float(np.mean(pred == y_test))}
            return res

        def _den100(x256_3d, art_type: str):
            outs = [_call_denoiser(den, x256_3d[s : s + 256], 256.0, art_type, [ch_name], "sleep") for s in range(0, len(x256_3d), 256)]
            return R._to100(np.concatenate(outs, axis=0)[:, 0, :])

        rf_idx = np.linspace(0, len(clean100) - 1, min(120, len(clean100)), dtype=int)
        c100_sub = clean100[rf_idx][:, None, :]
        t0 = time.time()
        zc100 = _den100(clean256, "EOG")
        lat_ms = (time.time() - t0) / max(1, len(clean256)) * 1000.0
        seed = R._stable_seed(R.BASE_SPLIT_SEED, "mass_ss3", "subject_wise", fold)
        inj = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
        noises_0db = {art: inj.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))["noise"] for art in ARTIFACTS}
        comp_0db = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=clean256)

        state: Dict[str, Any] = {
            "schema_version": "mtb-eeg-v21-snr10-sleep",
            "status": "complete",
            "track": "custom_eval",
            "model": name,
            "fold": fold,
            "snr_grid": list(SNR_10),
            "latency_ms_per_epoch": round(lat_ms, 3),
            "clean": _pred100(clean100),
            "clean_preservation": _pred100(zc100),
            "conditions": {},
            "composite": {},
        }
        for art in ARTIFACTS:
            for snr in SNR_10:
                ck = f"{art}_{snr:.1f}dB"
                x256 = (clean256 + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                x100_sub = R._to100(x256[rf_idx, 0, :])[:, None, :]
                z100 = _den100(x256, art)
                state["conditions"][ck] = {
                    "noisy": _pred100(R._to100(x256[:, 0, :])),
                    "denoised": _pred100(z100),
                    "sig": fast_signal_metrics(x100_sub, z100[rf_idx][:, None, :], c100_sub),
                }
        for snr in COMP_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            x256 = (clean256 + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
            x100_sub = R._to100(x256[rf_idx, 0, :])[:, None, :]
            z100 = _den100(x256, "EOG")
            state["composite"][ck] = {
                "noisy": _pred100(R._to100(x256[:, 0, :])),
                "denoised": _pred100(z100),
                "sig": fast_signal_metrics(x100_sub, z100[rf_idx][:, None, :], c100_sub),
            }
        atomic_write_json(out_path, state)
        print(f"[MTB-EEG Custom Sleep {name}] {fold} done (lat={lat_ms:.2f}ms)", flush=True)


def eval_custom_openbmi(den, name: str, args, device: str) -> None:
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    openbmi_ch = [
        "FC5", "FC1", "FC2", "FC6", "FC3", "FC4",
        "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
        "CP5", "CP1", "CP2", "CP6", "CP3", "CPz", "CP4",
    ]
    subjects = [s.strip() for s in args.subjects.split(",")] if args.subjects else [f"S{i:02d}" for i in range(1, 55)]
    out_root = args.out_dir / "custom_eval" / "openbmi_mi" / name
    for target_s in subjects:
        out_path = out_root / f"{target_s}.json"
        if is_shard_complete(out_path):
            continue
        src_dir = root / "results_mi_v2_artifact_eval" / "openbmi_mi" / "cross_session" / target_s
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        meta = src["split_meta"]
        folder = root / meta["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
        y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
        window = R._Window(*src["window"])
        channels = list(meta.get("channels") or []) or openbmi_ch
        clfs = {
            k: R._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"])
            for k, tr in src["training"].items()
            if k.split("/")[0] in ("frozen_clean", "noise_augmented") and k.split("/")[1] == "none"
        }

        def _pred(data):
            arr = np.asarray(data, dtype=np.float32)
            return {
                k: {"balanced_accuracy": float(res["balanced_accuracy"]), "accuracy": float(res["accuracy"])}
                for k, clf in sorted(clfs.items())
                for res in [R._predict_metrics(clf, arr, y_test, device, window)]
            }

        rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
        t0 = time.time()
        z_clean = _call_denoiser(den, X_test, 256.0, "EOG", channels, "mi")
        lat_ms = (time.time() - t0) / max(1, len(X_test)) * 1000.0
        inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
        noises_0db = {art: inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"] for art in ARTIFACTS}
        comp_0db = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=X_test)

        p_state: Dict[str, Any] = {
            "latency_ms_per_trial": round(lat_ms, 3),
            "clean": _pred(X_test),
            "clean_preservation": _pred(z_clean),
            "conditions": {},
            "composite": {},
        }
        for art in ARTIFACTS:
            for snr in SNR_10:
                ck = f"{art}_{snr:.1f}dB"
                xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = _call_denoiser(den, xn, 256.0, art, channels, "mi")
                p_state["conditions"][ck] = {
                    "noisy": _pred(xn),
                    "denoised": _pred(zd),
                    "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                }
        for snr in COMP_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            xn = (X_test + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
            zd = _call_denoiser(den, xn, 256.0, "EOG", channels, "mi")
            p_state["composite"][ck] = {
                "noisy": _pred(xn),
                "denoised": _pred(zd),
                "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
            }
        atomic_write_json(out_path, {
            "schema_version": "mtb-eeg-v21-snr10-openbmi",
            "status": "complete",
            "track": "custom_eval",
            "model": name,
            "subject": target_s,
            "snr_grid": list(SNR_10),
            "paradigms": {"cross_session": p_state},
        })
        print(f"[MTB-EEG Custom OpenBMI {name}] {target_s} done (lat={lat_ms:.1f}ms)", flush=True)


def eval_custom_emotion(den, name: str, args, device: str) -> None:
    root = args.legacy_root.resolve()
    exp = root / "experiments" / "benchmark_deap_matched_20261104"
    bv1 = root / "experiments" / "benchmark_snr_m7_p2_20261105" / "signal_review_code_r1"
    for pth in (str(bv1), str(root)):
        if pth not in sys.path:
            sys.path.insert(0, pth)
    from benchmark_v1.control_common import read
    from benchmark_v1.deap_extension import metric, runtime
    from utils.noise_injector_v2 import NoiseInjectorV2

    dr = read(exp / "asset_registry.json")
    orig_cwd = Path.cwd()
    base, source, _ = runtime(dr, str(args.gpu))
    os.chdir(orig_cwd)
    channels = list(base.CHANNELS)
    all_subs = sorted(int(k) for k in dr["subjects"].keys())
    if args.subjects:
        keep = {s.strip() for s in args.subjects.split(",")}
        all_subs = [s for s in all_subs if f"sub{s:02d}" in keep or str(s) in keep]
    families = ("V_TS", "A_TS", "V_DC", "A_DC")
    seeds = (1104, 1105, 1106)
    out_root = args.out_dir / "custom_eval" / "emotion_deap" / name

    def _segments(x):
        return np.asarray(x, dtype=np.float32).reshape(len(x), 28, 15, 512).transpose(0, 2, 1, 3)

    for sub in all_subs:
        out_path = out_root / f"sub{sub:02d}.json"
        if is_shard_complete(out_path):
            continue
        oldcache = exp / "run_r1" / "cache" / f"sub{sub:02d}"
        cm = read(oldcache / "manifest.json")
        clean = np.load(oldcache / "clean.npy", allow_pickle=False).astype(np.float32)
        labels = {e: np.load(oldcache / f"labels_{e}.npy", allow_pickle=False) for e in ("V", "A")}
        v_raw, _ = base.load_subject(source, "V", sub)
        raw = base.segments_to_continuous(v_raw)

        loaded_arms = []
        for family in families:
            ep, short = family.split("_")
            decoder_name = {"TS": "TSception", "DC": "DeepConvNet"}[short]
            folds_spec = cm["splits"][family]
            for seed_id in seeds:
                for arm in ("FC", "NA"):
                    ck_dir = exp / "run_r1" / "full" / f"sub{sub:02d}" / family / f"seed{seed_id}" / arm
                    models_f = []
                    for f_i in range(len(folds_spec)):
                        ck = torch.load(ck_dir / f"fold{f_i}.pt", map_location="cpu", weights_only=False)
                        mm = base.make_model(source, decoder_name).to(device)
                        mm.load_state_dict(ck["state_dict"])
                        mm.eval()
                        models_f.append(mm)
                    loaded_arms.append((family, ep, seed_id, arm, folds_spec, models_f))

        def _eval_deap(arr: np.ndarray) -> Dict[str, Dict[str, float]]:
            segs = _segments(arr)
            acc_map: Dict[str, List[float]] = {}
            for family, ep, _, arm, folds_spec, models_f in loaded_arms:
                lab = labels[ep]
                f1s = []
                for f_i, ids in enumerate(folds_spec):
                    t_ids = ids["test_idx"]
                    logits = base.logits_for_trials(models_f[f_i], segs[t_ids], device)
                    f1s.append(float(metric(logits, lab[t_ids])["macro_f1"]))
                acc_map.setdefault(f"{arm}/{family}", []).append(float(np.mean(f1s)))
            return {k: {"macro_f1": round(float(np.mean(v)), 5)} for k, v in sorted(acc_map.items())}

        rf_idx = np.linspace(0, len(clean) - 1, min(16, len(clean)), dtype=int)
        t0 = time.time()
        zc = _call_denoiser(den, clean, 128.0, "EOG", channels, "emotion")
        lat_ms = (time.time() - t0) / max(1, len(clean)) * 1000.0
        inj = NoiseInjectorV2(
            sfreq=128.0, seed=base.stable_seed(20260926, "v2_test_injector", sub),
            noise_dir=Path(dr["noise_root"]), artifact_partition="test", split_seed=1, channel_names=channels,
        )
        noises_0db = {
            art: (inj.inject_dB(raw, art, snr_db=[0.0], seed=base.stable_seed(20260926, sub, art))["noisy"][: len(clean)].astype(np.float32) - clean).astype(np.float32)
            for art in ARTIFACTS
        }
        comp_0db = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=clean)
        state: Dict[str, Any] = {
            "schema_version": "mtb-eeg-v21-snr10-deap",
            "status": "complete",
            "track": "custom_eval",
            "model": name,
            "subject": f"sub{sub:02d}",
            "snr_grid": list(SNR_10),
            "latency_ms_per_trial": round(lat_ms, 3),
            "clean": _eval_deap(clean),
            "clean_preservation": _eval_deap(zc),
            "conditions": {},
            "composite": {},
        }
        for art in ARTIFACTS:
            for snr in SNR_10:
                ck = f"{art}_{snr:.1f}dB"
                xn = (clean + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                zd = _call_denoiser(den, xn, 128.0, art, channels, "emotion")
                state["conditions"][ck] = {
                    "noisy": _eval_deap(xn),
                    "denoised": _eval_deap(zd),
                    "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], clean[rf_idx]),
                }
        for snr in COMP_SNRS:
            ck = f"EOG+EMG_{snr:.1f}dB"
            xn = (clean + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
            zd = _call_denoiser(den, xn, 128.0, "EOG", channels, "emotion")
            state["composite"][ck] = {
                "noisy": _eval_deap(xn),
                "denoised": _eval_deap(zd),
                "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], clean[rf_idx]),
            }
        atomic_write_json(out_path, state)
        print(f"[MTB-EEG Custom Emotion {name}] sub{sub:02d} done (lat={lat_ms:.1f}ms)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plugin", required=True, help="file.py:ClassName or module:ClassName")
    ap.add_argument("--init-json", default="{}", help="JSON dict of kwargs passed to plugin constructor")
    ap.add_argument("--name", required=True, help="Model display name in leaderboard")
    ap.add_argument("--tasks", default="mi,openbmi,emotion,sleep,ssvep", help="Comma-separated subset of mi,openbmi,emotion,sleep,ssvep")
    ap.add_argument("--subjects", default=None)
    ap.add_argument("--folds", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--legacy-root", type=Path, default=Path("/data2/ylhan2026/09_Benchmark_EEGDenoise"))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/custom_benchmark_eval"))
    args = ap.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    init_kwargs = json.loads(args.init_json)
    den = load_plugin_denoiser(args.plugin, init_kwargs)
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    if "mi" in tasks:
        eval_custom_mi(den, args.name, args, device)
    if "openbmi" in tasks:
        eval_custom_openbmi(den, args.name, args, device)
    if "emotion" in tasks:
        eval_custom_emotion(den, args.name, args, device)
    if "sleep" in tasks:
        eval_custom_sleep(den, args.name, args, device)
    if "ssvep" in tasks:
        eval_custom_ssvep(den, args.name, args, device)
    print(f"[MTB-EEG Custom Eval COMPLETE] Results saved under {args.out_dir / 'custom_eval'}")


if __name__ == "__main__":
    main()
