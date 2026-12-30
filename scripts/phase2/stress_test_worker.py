"""Batch 2.4a: Composite Multi-Artifact (EOG+EMG) & Oracle-Mismatch (Blind) Stress Test Worker."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict

import numpy as np

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    IdentityDenoiser,
    MTBConfig,
    NeuralDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.metrics.signal import compute_all_signal_metrics
from mtb_eeg.tasks import EmotionDEAPTaskAdapter, MITaskAdapter, SleepTaskAdapter, SSVEPTaskAdapter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

CORE_NEURAL = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")
STRESS_SNRS = (-5.0, 0.0, 5.0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("mi", "ssvep", "sleep", "emotion"), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--paradigm", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    if is_shard_complete(args.output):
        print(f"skip complete {args.output}", flush=True)
        return

    import torch

    torch.set_num_threads(2)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    cfg = MTBConfig.from_env(legacy_root=args.legacy_root)

    if args.task == "mi":
        adapter = MITaskAdapter(config=cfg)
    elif args.task == "ssvep":
        adapter = SSVEPTaskAdapter(config=cfg)
    elif args.task == "sleep":
        adapter = SleepTaskAdapter(config=cfg)
    else:
        adapter = EmotionDEAPTaskAdapter(config=cfg, endpoint="V", seeds=(1104,))

    bundle = adapter.load_split(
        dataset=args.dataset,
        paradigm=args.paradigm,
        split_id=args.split,
        protocols=("frozen_clean", "noise_augmented"),
        device=device,
    )

    def _eval_all(arr: np.ndarray) -> Dict[str, float]:
        return {f"{dec}/{prot}": float(fn(arr)) for (dec, prot), fn in sorted(bundle.evaluators.items())}

    clean_scores = _eval_all(bundle.X_clean)

    # Build blind classical baselines
    blind_denoisers = [IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser()]
    if bundle.X_clean.shape[1] >= 2 and bundle.X_calibration is not None:
        asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
        asr.fit_calibration(bundle.X_calibration, sfreq=bundle.sfreq, channel_names=bundle.channel_names)
        blind_denoisers.append(asr)

    neural_denoisers = [NeuralDenoiser(m, config=cfg, device=device) for m in CORE_NEURAL]

    # Build composite EOG+EMG (50/50 power mixture) + pure EOG & EMG for mismatch comparison
    # Extract 0 dB noise fields from bundle.corrupt_fn so mixing matches exact anatomical topographies!
    eog_noise_0 = bundle.corrupt_fn("EOG", 0.0) - bundle.X_clean
    emg_noise_0 = bundle.corrupt_fn("EMG", 0.0) - bundle.X_clean
    comp_raw = eog_noise_0 / np.sqrt(2.0) + emg_noise_0 / np.sqrt(2.0)
    # Normalize composite noise RMS to match clean RMS at 0 dB
    sig_rms = float(np.sqrt(np.mean(np.square(bundle.X_clean, dtype=np.float64))))
    comp_rms = max(float(np.sqrt(np.mean(np.square(comp_raw, dtype=np.float64)))), 1e-12)
    comp_noise_0 = (comp_raw * (sig_rms / comp_rms)).astype(np.float32)

    scenarios = [
        # (scenario_name, base_noise_0db, true_label, oracle_weights_to_test)
        ("composite_EOG_EMG", comp_noise_0, "EOG+EMG", ("EOG", "EMG", "EOG_then_EMG")),
        ("mismatch_trueEOG_ckptEMG", eog_noise_0, "EOG", ("EOG", "EMG")),
        ("mismatch_trueEMG_ckptEOG", emg_noise_0, "EMG", ("EMG", "EOG")),
    ]

    results = {
        "schema_version": "mtb-eeg-stress-v1",
        "status": "running",
        "task": args.task,
        "dataset": args.dataset,
        "paradigm": args.paradigm,
        "split": args.split,
        "sfreq": bundle.sfreq,
        "clean": clean_scores,
        "scenarios": {},
    }

    for sc_name, noise0, true_lbl, ckpt_modes in scenarios:
        sc_dict = results["scenarios"].setdefault(sc_name, {})
        for snr in STRESS_SNRS:
            x_noisy = (bundle.X_clean + noise0 * (10.0 ** (-0.05 * float(snr)))).astype(np.float32)
            noisy_scores = _eval_all(x_noisy)
            entry = {"snr_db": float(snr), "true_artifact": true_lbl, "noisy": noisy_scores, "methods": {}}

            # Blind classical baselines
            for den in blind_denoisers:
                if den.name == "Identity":
                    entry["methods"]["Identity"] = {"metrics": noisy_scores}
                    continue
                z = den(x_noisy, sfreq=bundle.sfreq, artifact_type=None, channel_names=bundle.channel_names, task=args.task)
                entry["methods"][den.name] = {
                    "metrics": _eval_all(z),
                    "signal_metrics": compute_all_signal_metrics(
                        x_noisy, z, bundle.X_clean, sfreq=bundle.sfreq, measurement_domain=bundle.measurement_domain
                    ),
                }

            # Oracle neural models (matched, mismatched, and cascaded EOG->EMG on composite)
            for den in neural_denoisers:
                for mode_tag in ckpt_modes:
                    if mode_tag == "EOG_then_EMG":
                        z1 = den(x_noisy, sfreq=bundle.sfreq, artifact_type="EOG", channel_names=bundle.channel_names, task=args.task)
                        z = den(z1, sfreq=bundle.sfreq, artifact_type="EMG", channel_names=bundle.channel_names, task=args.task)
                    else:
                        z = den(x_noisy, sfreq=bundle.sfreq, artifact_type=mode_tag, channel_names=bundle.channel_names, task=args.task)
                    entry["methods"][f"{den.name}@ckpt_{mode_tag}"] = {
                        "metrics": _eval_all(z),
                        "signal_metrics": compute_all_signal_metrics(
                            x_noisy, z, bundle.X_clean, sfreq=bundle.sfreq, measurement_domain=bundle.measurement_domain
                        ),
                    }
                den.clear_cache()

            sc_dict[f"{float(snr):.1f}dB"] = entry
        atomic_write_json(args.output, results)

    results["status"] = "complete"
    results["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, results)


if __name__ == "__main__":
    main()
