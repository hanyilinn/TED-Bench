#!/usr/bin/env python3
"""Validation-selected delta-protected residual denoising for frozen DeepSleepNet.

Exploratory mechanism test: scale correction in 0.5-4 Hz by (1-beta).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--dataset", choices=("mass_ss3", "sleepedf78"), required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--denoiser", default="EEGDnet")
    ap.add_argument("--noise", default="EOG")
    ap.add_argument("--snr", type=float, default=0.0)
    ap.add_argument("--alphas", nargs="+", type=float,
                    default=[0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--betas", nargs="+", type=float, default=[0.0, 0.5, 1.0])
    ap.add_argument("--reference-alpha", type=float, default=0.0)
    ap.add_argument("--target-adapted", action="store_true")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"refusing non-empty output directory: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.project))
    import run_sleep_artifact_eval as R
    from scipy.signal import butter, sosfiltfilt
    from tasks.sleep import loader_npz as sleep
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array, sha256_file

    source_dir = args.project / "results_sleep_artifact_eval_v1" / args.dataset / "subject_wise" / args.split
    source_path = source_dir / "manifest.json"
    source = json.loads(source_path.read_text())
    if source.get("status") != "complete":
        raise RuntimeError("source checkpoint shard incomplete")
    spec = R._resolve_split(args.dataset, "subject_wise", args.split)
    key = R._training_key("DeepSleepNet")
    ckpt = R._classifier_ckpt_path(source_dir, "DeepSleepNet")
    actual_ckpt_hash = sha256_file(ckpt)
    expected_ckpt_hash = source["training"][key]["checkpoint"]["sha256"]
    if actual_ckpt_hash != expected_ckpt_hash:
        raise RuntimeError("DeepSleepNet checkpoint hash mismatch")
    clf = R._load_ckpt(source_dir, "DeepSleepNet")
    denoise_dataset = args.dataset
    denoiser_checkpoint_sha256 = None
    if args.target_adapted:
        if args.dataset != "sleepedf78" or args.noise != "EOG" or args.denoiser != "EEGDnet":
            raise ValueError("target-adapted pilot requires SleepEDF/EOG/EEGDnet")
        fold = int(args.split.split("_")[-1])
        denoise_dataset = f"sleep_sleepedf78_fold{fold:02d}_shared_domainall_v1"
        den_ckpt = args.project / "denoisers" / "checkpoints_finetuned" / denoise_dataset / "EOG_EEGDnet_finetuned.pkl"
        if not den_ckpt.is_file():
            raise FileNotFoundError(den_ckpt)
        denoiser_checkpoint_sha256 = sha256_file(den_ckpt)
    split_seed = R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, "subject_wise", args.split)

    def partition_data(which: str):
        people = spec["entry"]["val_persons" if which == "validation" else "test_persons"]
        recs = R._recordings_of_persons(args.dataset, people)
        return R._assemble(args.dataset, recs, args.project / "prepared_cache_sleep_v1", True)

    def evaluate_partition(which: str, pairs: list[tuple[float, float]]) -> dict:
        data = partition_data(which)
        x256 = R._to256(data["X"])[:, None, :]
        clean100 = R._to100(x256[:, 0, :])
        seed = (R._stable_seed(split_seed, "dsn_alpha_pilot_v1", "validation", args.noise)
                if which == "validation" else R._stable_seed(split_seed, "test", args.noise))
        injector = NoiseInjectorV2(sfreq=R.RT_SFREQ, seed=seed,
                                   artifact_partition=which,
                                   channel_names=[sleep.DECODE_CHANNEL[args.dataset]["name"]])
        injected = injector.inject_dB(x256, args.noise, snr_db=[0.0], seed=seed)
        noisy256 = x256 + injected["noise"] * (10.0 ** (-0.05 * args.snr))
        noisy100 = R._to100(noisy256[:, 0, :])
        print(f"{which} n={len(data['y'])} noisy_hash={sha256_array(noisy100)}", flush=True)
        den256 = denoise_overlap_add(noisy256, args.denoiser, args.noise,
                                    denoise_dataset, args.target_adapted, args.device,
                                    trial_batch_size=128 if args.target_adapted else 16,
                                    window_batch=512 if args.target_adapted else 128)
        clear_cache()
        den100 = R._to100(den256[:, 0, :])
        correction = den256 - noisy256
        sos = butter(4, [0.5, 4.0], btype="bandpass", fs=R.RT_SFREQ, output="sos")
        delta_correction = np.asarray(sosfiltfilt(sos, correction, axis=-1), dtype=np.float32)
        result = {
            "n_epochs": int(len(data["y"])), "noise_seed": int(seed),
            "clean_sha256": sha256_array(clean100),
            "noisy_sha256": sha256_array(noisy100),
            "generic_denoised_sha256": sha256_array(den100),
            "clean": R._predict_metrics(clf, "DeepSleepNet", clean100,
                                        data["y"], data["rec_ids"], args.device),
            "noisy": R._predict_metrics(clf, "DeepSleepNet", noisy100,
                                        data["y"], data["rec_ids"], args.device),
            "alphas": {},
        }
        for alpha, beta in pairs:
            mixed256 = noisy256 + float(alpha) * (correction - float(beta) * delta_correction)
            mixed100 = R._to100(mixed256[:, 0, :])
            metrics = R._predict_metrics(clf, "DeepSleepNet", mixed100,
                                         data["y"], data["rec_ids"], args.device)
            result["alphas"][f"{alpha:.3f}_{beta:.2f}"] = {
                "metrics": metrics,
                "waveform_sha256": sha256_array(mixed100),
            }
            print(f"{which} alpha={alpha:.3f} beta={beta:.2f} macro_f1={metrics['macro_f1']:.6f}", flush=True)
        return result

    candidates = [(0.0, 0.0)] + [(float(a), float(b)) for a in args.alphas if a > 0 for b in args.betas]
    validation = evaluate_partition("validation", candidates)
    score = {(float(k.split("_")[0]), float(k.split("_")[1])): v["metrics"]["macro_f1"]
             for k, v in validation["alphas"].items()}
    best = max(score.values())
    selected = min(pair for pair, v in score.items() if v >= best - 0.002)
    print(f"selected_alpha={selected[0]:.3f} selected_beta={selected[1]:.2f}", flush=True)
    test_pairs = sorted(set(((0.0, 0.0), selected, (selected[0], 0.0),
                             (float(args.reference_alpha), 0.0), (1.0, 0.0))))
    test = evaluate_partition("test", test_pairs)
    source_cond = source["conditions"].get(f"{args.noise}_{args.snr:.1f}dB", {})
    test["historical_noisy_sha256"] = source_cond.get("noisy_sha256")
    test["historical_noisy_hash_matches"] = test["noisy_sha256"] == test["historical_noisy_sha256"]
    test["historical_denoised_sha256"] = source_cond.get("denoisers", {}).get(args.denoiser, {}).get("denoised_sha256")
    test["historical_denoised_hash_matches"] = test["generic_denoised_sha256"] == test["historical_denoised_sha256"]
    payload = {
        "schema_version": 1, "status": "complete", "finished_at": datetime.now().isoformat(),
        "protocol": "exploratory_dsn_delta_protection_v1",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_manifest_sha256": sha256_file(source_path),
        "classifier_checkpoint_sha256": actual_ckpt_hash,
        "dataset": args.dataset, "paradigm": "subject_wise", "split": args.split,
        "denoiser": args.denoiser, "noise": args.noise, "snr_db": args.snr,
        "denoise_dataset": denoise_dataset, "target_adapted": args.target_adapted,
        "denoiser_checkpoint_sha256": denoiser_checkpoint_sha256,
        "candidate_alphas": args.alphas, "candidate_betas": args.betas,
        "selection_rule": "validation max macro_f1; smallest (alpha,beta) within 0.002 of max",
        "selected_alpha": selected[0], "selected_beta": selected[1],
        "reference_alpha": args.reference_alpha, "validation": validation, "test": test,
        "test_gain_macro_f1": test["alphas"][f"{selected[0]:.3f}_{selected[1]:.2f}"]["metrics"]["macro_f1"] - test["noisy"]["macro_f1"],
        "test_gain_vs_same_alpha_beta0": test["alphas"][f"{selected[0]:.3f}_{selected[1]:.2f}"]["metrics"]["macro_f1"] - test["alphas"][f"{selected[0]:.3f}_0.00"]["metrics"]["macro_f1"],
    }
    (args.out_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"complete {args.out_dir / 'summary.json'} gain={payload['test_gain_macro_f1']:.6f}", flush=True)


if __name__ == "__main__":
    main()
