"""Phase 9 (MTB-EEG v2.1) OpenBMI Motor Imagery (54 Subjects, 20-ch sm20) 10-Point SNR [-7..+2 dB] Runner.

Strictly standalone script (zero interference with running `run_snr10_benchmark.py` processes).
Evaluates all 18 published methods across all 54 subjects (`S01..S54`, cross_session S1->S2)
under the exact MTB-EEG v2.1 protocol:
  - 10-point SNR grid: (-7, -6, -5, -4, -3, -2, -1, 0, +1, +2) dB across EOG, EMG, ECG, motion
  - Clean preservation control + blind composite EOG+EMG at (-5, -2, 0, +2) dB
  - Both P1 (`frozen_clean`) and P2 (`noise_augmented`) EEGNetRef & IFNet decoders
  - Track 1 (`track1_zs_snr10`): Official EEGdenoiseNet 4-artifact pretrained checkpoints
  - Track 2 (`track2_ft_snr10_cleanreg`): Strict 5-fold cross-subject zero-leakage CV
    (43-44 subjects' session1_clean -> 10-11 unseen subjects' session2_clean, aligned to
    [-7, +2] dB + 30% clean + clean_reg=0.5), covering all 14 1D models + 20-ch DenoFlow_MC.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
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
from model_factory import ARTIFACTS, TASK_PASSBANDS_HZ, build_zeroshot_denoiser
from mtb_eeg.denoiser.classical import ASRDenoiser, BandpassNotchDenoiser, WaveletBayesDenoiser
from mtb_eeg.metrics.signal import DEFAULT_BANDS
from run_bandroutenet_4task import _pack_rf
from snr10_pools import (
    ALL_14_1D_MODELS,
    ANCHOR_RF_SNRS,
    SAFE_INFER_BATCH,
    SNR_10,
    AlignedMINoisePool,
    fast_signal_metrics,
    finetune_v21_clean_reg,
    sample_1d_windows_v21,
    train_denoflow_mc_v21,
)
from ssvep_metrics_utils import make_composite_noise

COMP_SNRS = (-5.0, -2.0, 0.0, 2.0)
OPENBMI_SM20_CHANNELS: List[str] = [
    "FC5", "FC1", "FC2", "FC6", "FC3", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP5", "CP1", "CP2", "CP6", "CP3", "CPz", "CP4",
]


def _build_classical(model_name: str):
    pb = TASK_PASSBANDS_HZ["mi"]
    if model_name == "BandpassNotch":
        return BandpassNotchDenoiser(lowcut=pb[0], highcut=pb[1], notch_hz=50.0, name="BandpassNotch")
    if model_name == "WaveletBayes":
        return WaveletBayesDenoiser(name="WaveletBayes")
    if model_name == "ASR":
        return ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0, name="ASR")
    raise ValueError(f"Unknown classical model: {model_name}")


def _build_zs(
    model_name: str, legacy_root: Path, mtb_root: Path, device: str, run_tag: str,
    ddim_steps: int, ddim_eta: float = 1.0, ddim_k_avg: int = 2,
):
    den = build_zeroshot_denoiser(
        model_name,
        legacy_root=legacy_root,
        mtb_root=mtb_root,
        device=device,
        passband_hz=TASK_PASSBANDS_HZ["mi"],
        norm_mode="per_channel",
        ddim_steps=ddim_steps,
        ddim_eta=ddim_eta,
        ddim_k_avg=ddim_k_avg,
        name=f"{model_name}_{run_tag}",
    )
    den.batch_windows = SAFE_INFER_BATCH.get(model_name, den.batch_windows)
    return den


def run_openbmi(args, device: str) -> None:
    root, mtb_root = args.legacy_root.resolve(), args.mtb_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_mi_v2_artifact_eval as R

    pb = TASK_PASSBANDS_HZ["mi"]
    all_subjects = [f"S{i:02d}" for i in range(1, 55)]  # S01..S54 (54 subjects)
    # Deterministic 5-fold cross-subject CV (11, 11, 11, 11, 10 subjects)
    fold_groups: List[List[str]] = [all_subjects[i::5] for i in range(5)]
    active_folds = [int(x) for x in args.cv_folds.split(",") if x.strip()] if args.cv_folds else [0, 1, 2, 3, 4]
    filter_subs = {s.strip() for s in args.subjects.split(",") if s.strip()} if args.subjects else None

    def _load_sess1(subj: str) -> np.ndarray:
        src_dir = root / "results_mi_v2_artifact_eval" / "openbmi_mi" / "cross_session" / subj
        src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
        folder = root / src["split_meta"]["cache_root"] / src["split"]
        cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        return np.asarray(R.load_array(folder, cm["arrays"]["session1_clean"], verify_hash=False), dtype=np.float32)

    t0 = time.time()
    for fold_idx in active_folds:
        test_subs = [s for s in fold_groups[fold_idx] if (filter_subs is None or s in filter_subs)]
        if not test_subs:
            continue
        train_subs = [s for s in all_subjects if s not in fold_groups[fold_idx]]

        # Step 1 (Track 2 finetuned): train/verify fold checkpoint ONCE across all test_subs in this fold
        train_stats_map: Dict[str, Dict[str, object]] = {}
        if args.track == "finetuned":
            need_train = [
                m for m in args.models
                if not (args.out_dir / args.run_tag / "openbmi_mi" / m / "ckpts" / f"fold{fold_idx}.pt").is_file()
                and any(not is_shard_complete(args.out_dir / args.run_tag / "openbmi_mi" / m / f"{s}.json") for s in test_subs)
            ]
            if need_train:
                # Subsample 80 trials/subject across 43-44 subjects (~3,500 trials -> compact RAM & rich diversity)
                rng_sub = np.random.RandomState(100 + fold_idx)
                tr_chunks = []
                for s in train_subs:
                    arr = _load_sess1(s)
                    pick = rng_sub.choice(len(arr), size=min(80, len(arr)), replace=False)
                    tr_chunks.append(arr[pick])
                pool_1d = None
                pool_mc = None
                for m in need_train:
                    ckpt_path = args.out_dir / args.run_tag / "openbmi_mi" / m / "ckpts" / f"fold{fold_idx}.pt"
                    if m == "DenoFlow_MC":
                        if pool_mc is None:
                            pool_mc = AlignedMINoisePool(
                                tr_chunks, OPENBMI_SM20_CHANNELS, root, sfreq=256.0,
                                window_size=256, passband_hz=pb, seed=142 + fold_idx,
                            )
                        den, st = train_denoflow_mc_v21(
                            pool_mc, task="mi", n_channels=20, window_size=256, sfreq=256.0,
                            passband_hz=pb, device=device, steps=args.steps,
                            seed=142 + fold_idx, tag=f"OpenBMI-f{fold_idx}", ckpt_path=ckpt_path,
                        )
                    else:
                        if pool_1d is None:
                            pool_1d = AlignedMINoisePool(
                                tr_chunks, OPENBMI_SM20_CHANNELS, root, sfreq=256.0,
                                window_size=512, passband_hz=pb, seed=142 + fold_idx,
                            )
                        den, st = finetune_v21_clean_reg(
                            m,
                            lambda bs, _p=pool_1d: sample_1d_windows_v21(_p, bs, p_clean=0.30),
                            task="mi", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                            steps=args.steps, clean_reg_weight=0.5, seed=142 + fold_idx,
                            tag=f"OpenBMI-f{fold_idx}", ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path,
                        )
                    train_stats_map[m] = st
                    del den
                    torch.cuda.empty_cache()
                del tr_chunks, pool_1d, pool_mc

        # Step 2: Shared-subject evaluation across all pending models in this fold
        for target_s in test_subs:
            pending = [
                m for m in args.models
                if not is_shard_complete(args.out_dir / args.run_tag / "openbmi_mi" / m / f"{target_s}.json")
                and not (args.track == "zeroshot" and m == "DenoFlow_MC")
            ]
            if not pending:
                continue

            src_dir = root / "results_mi_v2_artifact_eval" / "openbmi_mi" / "cross_session" / target_s
            src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
            meta = src["split_meta"]
            folder = root / meta["cache_root"] / src["split"]
            cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
            X_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_clean"], verify_hash=False), dtype=np.float32)
            y_test = np.asarray(R.load_array(folder, cm["arrays"]["session2_labels"], verify_hash=False))
            window = R._Window(*src["window"])
            channels = list(meta.get("channels") or []) or OPENBMI_SM20_CHANNELS
            clfs = {
                k: R._load_pickle(src_dir / "classifier_checkpoints" / k, tr["checkpoint"])
                for k, tr in src["training"].items()
                if k.split("/")[0] in ("frozen_clean", "noise_augmented") and k.split("/")[1] == "none"
            }

            def _pred(data):
                arr = np.asarray(data, dtype=np.float32)
                out = {}
                for k, clf in sorted(clfs.items()):
                    res = R._predict_metrics(clf, arr, y_test, device, window)
                    out[k] = {"balanced_accuracy": float(res["balanced_accuracy"]), "accuracy": float(res["accuracy"])}
                return out

            clean_scores = _pred(X_test)
            inj = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
            noises_0db: Dict[str, np.ndarray] = {}
            noisy_scores_cond: Dict[str, dict] = {}
            for art in ARTIFACTS:
                noises_0db[art] = inj.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))["noise"]
                for snr in SNR_10:
                    xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    noisy_scores_cond[f"{art}_{snr:.1f}dB"] = _pred(xn)
            comp_0db = make_composite_noise(noises_0db["EOG"], noises_0db["EMG"], snr_db=0.0, x_clean=X_test)
            noisy_scores_comp: Dict[str, dict] = {}
            for snr in COMP_SNRS:
                xn = (X_test + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
                noisy_scores_comp[f"EOG+EMG_{snr:.1f}dB"] = _pred(xn)

            rf_idx = np.linspace(0, len(X_test) - 1, min(32, len(X_test)), dtype=int)
            sess1_cal = None
            for model_name in pending:
                out_root = args.out_dir / args.run_tag / "openbmi_mi" / model_name
                out_path = out_root / f"{target_s}.json"
                if args.track == "zeroshot":
                    den = _build_zs(model_name, root, mtb_root, device, args.run_tag, args.ddim_steps, args.ddim_eta, args.ddim_k_avg)
                elif args.track == "classical":
                    den = _build_classical(model_name)
                    if model_name == "ASR":
                        if sess1_cal is None:
                            sess1_cal = _load_sess1(target_s)
                        den.fit_calibration(sess1_cal, sfreq=256.0, channel_names=channels)
                else:
                    ckpt_path = out_root / "ckpts" / f"fold{fold_idx}.pt"
                    if model_name == "DenoFlow_MC":
                        den, st = train_denoflow_mc_v21(
                            None, task="mi", n_channels=20, window_size=256, sfreq=256.0,
                            passband_hz=pb, device=device, ckpt_path=ckpt_path, tag=f"OpenBMI-f{fold_idx}",
                        )
                    else:
                        den, st = finetune_v21_clean_reg(
                            model_name, lambda bs: (np.zeros((1, 512), np.float32), np.zeros((1, 512), np.float32)),
                            task="mi", legacy_root=root, mtb_root=mtb_root, device=device, passband_hz=pb,
                            ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg, ckpt_path=ckpt_path, tag=f"OpenBMI-f{fold_idx}",
                        )
                    train_stats_map.setdefault(model_name, st)

                t_lat = time.time()
                z_clean = den(X_test, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi")
                lat_ms = (time.time() - t_lat) / max(1, len(X_test)) * 1000.0

                p_state: Dict[str, object] = {
                    "latency_ms_per_trial": round(lat_ms, 3),
                    "clean": clean_scores,
                    "clean_preservation": _pred(z_clean),
                    "clean_signal": _pack_rf(X_test[rf_idx], z_clean[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS),
                    "conditions": {},
                    "composite": {},
                }
                for art in ARTIFACTS:
                    for snr in SNR_10:
                        ck = f"{art}_{snr:.1f}dB"
                        xn = (X_test + noises_0db[art] * (10.0 ** (-0.05 * snr))).astype(np.float32)
                        zd = den(xn, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
                        entry: Dict[str, object] = {
                            "noisy": noisy_scores_cond[ck],
                            "denoised": _pred(zd),
                            "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                        }
                        if snr in ANCHOR_RF_SNRS:
                            entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                        p_state["conditions"][ck] = entry
                for snr in COMP_SNRS:
                    ck = f"EOG+EMG_{snr:.1f}dB"
                    xn = (X_test + comp_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = den(xn, sfreq=256.0, artifact_type="EOG", channel_names=channels, task="mi")
                    entry = {
                        "noisy": noisy_scores_comp[ck],
                        "denoised": _pred(zd),
                        "sig": fast_signal_metrics(xn[rf_idx], zd[rf_idx], X_test[rf_idx]),
                    }
                    if snr in (-5.0, 2.0):
                        entry["rf"] = _pack_rf(xn[rf_idx], zd[rf_idx], X_test[rf_idx], 256.0, DEFAULT_BANDS)
                    p_state["composite"][ck] = entry

                atomic_write_json(out_path, {
                    "schema_version": "mtb-eeg-v21-snr10-openbmi",
                    "status": "complete",
                    "track": args.track,
                    "run_tag": args.run_tag,
                    "model": model_name,
                    "dataset": "openbmi_mi",
                    "subject": target_s,
                    "cv_fold": fold_idx,
                    "snr_grid": list(SNR_10),
                    "num_parameters": den.count_parameters(),
                    "train_stats": train_stats_map.get(model_name, {}),
                    "paradigms": {"cross_session": p_state},
                })
                print(f"[v21 OpenBMI {args.run_tag} {model_name} GPU{args.gpu}] {target_s} (f{fold_idx}) lat={lat_ms:.1f}ms t={time.time()-t0:.1f}s", flush=True)
                del den
                torch.cuda.empty_cache()

            clfs.clear()
            torch.cuda.empty_cache()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--track", required=True, choices=["zeroshot", "finetuned", "classical"])
    p.add_argument("--models", required=True, help="Comma-separated model names, or 'all14'")
    p.add_argument("--run-tag", required=True)
    p.add_argument("--cv-folds", default=None, help="Comma-separated subset of 0,1,2,3,4")
    p.add_argument("--subjects", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--ddim-steps", type=int, default=25)
    p.add_argument("--ddim-eta", type=float, default=1.0)
    p.add_argument("--ddim-k-avg", type=int, default=2)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--legacy-root", type=Path, default=Path("/data2/ylhan2026/09_Benchmark_EEGDenoise"))
    p.add_argument("--mtb-root", type=Path, default=Path("/data2/ylhan2026/MTB-EEG"))
    p.add_argument("--out-dir", type=Path, default=Path("/data2/ylhan2026/MTB-EEG/runs/phase9_snr10_v21"))
    args = p.parse_args()

    if args.models.strip().lower() == "all14":
        args.models = list(ALL_14_1D_MODELS)
    else:
        args.models = [m.strip() for m in args.models.split(",") if m.strip()]

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    run_openbmi(args, device)


if __name__ == "__main__":
    main()
