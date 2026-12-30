"""Batch 3.1: SSVEP interface, passband pre-filter, residual blend, in-band SNR & harmonic audit.

Evaluates existing zero-shot MTB-EEG baselines (Identity, Passband_6_90, ASR, ASR_pb6_90,
and 5 core neural models EEGDnet, EEGIFNet, SimpleCNN, ResCNN, CT_DCENet in raw, pb6_90,
and pb6_90_res0.5 modes) under:
  1. Broadband SNR (-7, -5, 0, +5 dB);
  2. True in-band [8, 80 Hz] calibrated SNR (-7, -5, 0, +5 dB);
  3. Per-harmonic retention (f0, 2f0, 3f0, 4f0 amplitude & complex phase coherence) on
     clean EEG and -5 dB EMG across all 105 SSVEP subjects.
"""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from mtb_eeg import ASRDenoiser, MTBConfig, NeuralDenoiser
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase2"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete
from ssvep_metrics_utils import (
    compute_harmonic_retention,
    list_ssvep_subjects,
    load_ssvep_subject_bundle,
    make_inband_scaled_noise,
    predict_decoders,
)

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-7.0, -5.0, 0.0, 5.0)
CORE_NEURAL = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")


def run_subject(
    dataset: str,
    subject: str,
    legacy_root: Path,
    out_path: Path,
    device: str,
) -> None:
    if is_shard_complete(out_path):
        return

    root = legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import run_ssvep_artifact_eval as R
    from denoisers.inference import clear_cache

    cfg = MTBConfig.from_env(legacy_root=root)
    bundle = load_ssvep_subject_bundle(root, dataset, subject, device=device, load_decoders=True)
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    X_fit = bundle["X_fit"]
    channels = bundle["channels"]
    freqs = bundle["freqs"]
    sfreq = bundle["sfreq"]
    decoders = bundle["decoders"]

    asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
    asr.fit_calibration(X_fit, sfreq=sfreq, channel_names=channels)
    asr_pb = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
    X_fit_pb = apply_zero_phase_bandpass(X_fit, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
    asr_pb.fit_calibration(X_fit_pb, sfreq=sfreq, channel_names=channels)
    neural_map = {n: NeuralDenoiser(n, config=cfg, device=device) for n in CORE_NEURAL}

    state = {
        "schema_version": "mtb-eeg-phase3-ssvep-interface-v1",
        "status": "running",
        "dataset": dataset,
        "subject": subject,
        "sfreq": sfreq,
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "clean": predict_decoders(decoders, X_test, y_test, root),
        "clean_preservation": {},
        "broadband": {},
        "inband_8_80": {},
    }

    def _eval_entry(z: np.ndarray, do_harm: bool) -> Dict[str, object]:
        e: Dict[str, object] = {"metrics": predict_decoders(decoders, z, y_test, root)}
        if do_harm:
            e["harmonics"] = compute_harmonic_retention(z, X_test, y_test, freqs, sfreq=sfreq)
        return e

    # 1. Clean preservation + clean harmonic retention
    X_clean_pb = apply_zero_phase_bandpass(X_test, sfreq=sfreq, low_hz=6.0, high_hz=90.0)
    state["clean_preservation"]["Identity/all"] = _eval_entry(X_test, True)
    state["clean_preservation"]["Passband_6_90/all"] = _eval_entry(X_clean_pb, True)
    state["clean_preservation"]["ASR/all"] = _eval_entry(
        asr(X_test, sfreq=sfreq, channel_names=channels, task="ssvep"), True
    )
    state["clean_preservation"]["ASR_pb6_90/all"] = _eval_entry(
        asr_pb(X_clean_pb, sfreq=sfreq, channel_names=channels, task="ssvep"), True
    )

    for art in ("EOG", "EMG"):
        for nname, nd in neural_map.items():
            z_raw = nd(X_test, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
            z_pb = nd(X_clean_pb, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
            z_blend = (0.5 * X_clean_pb + 0.5 * z_pb).astype(np.float32)
            state["clean_preservation"][f"{nname}/{art}"] = _eval_entry(z_raw, True)
            state["clean_preservation"][f"{nname}_pb6_90/{art}"] = _eval_entry(z_pb, True)
            state["clean_preservation"][f"{nname}_pb6_90_res0.5/{art}"] = _eval_entry(z_blend, True)
        clear_cache()

    # 2. Broadband & in-band [8, 80 Hz] evaluations (keep 5 neural checkpoints cached across SNRs per artifact!)
    injector = R.NoiseInjectorV2(sfreq=sfreq, seed=43, artifact_partition="test", channel_names=channels)
    for art in ARTIFACTS:
        inj = injector.inject_dB(
            X_test, art, snr_db=[0.0], seed=R._stable_seed(int(bundle["fold_seed"]), "test", art)
        )
        noise_0db = inj["noise"]

        for mode_name in ("broadband", "inband_8_80"):
            for snr in SNRS:
                ck = f"{art}_{snr:.1f}dB"
                do_harm = (art == "EMG" and snr == -5.0)
                if mode_name == "broadband":
                    x_noisy = (X_test + noise_0db * (10.0 ** (-0.05 * snr))).astype(np.float32)
                else:
                    x_noisy = (X_test + make_inband_scaled_noise(X_test, noise_0db, snr_db=snr, sfreq=sfreq)).astype(
                        np.float32
                    )
                x_pb = apply_zero_phase_bandpass(x_noisy, sfreq=sfreq, low_hz=6.0, high_hz=90.0)

                cell: Dict[str, object] = {
                    "Identity": _eval_entry(x_noisy, do_harm),
                    "Passband_6_90": _eval_entry(x_pb, do_harm),
                    "ASR": _eval_entry(asr(x_noisy, sfreq=sfreq, channel_names=channels, task="ssvep"), do_harm),
                    "ASR_pb6_90": _eval_entry(asr_pb(x_pb, sfreq=sfreq, channel_names=channels, task="ssvep"), do_harm),
                }
                for nname, nd in neural_map.items():
                    z_raw = nd(x_noisy, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                    z_pb = nd(x_pb, sfreq=sfreq, artifact_type=art, channel_names=channels, task="ssvep")
                    z_blend = (0.5 * x_pb + 0.5 * z_pb).astype(np.float32)
                    cell[nname] = _eval_entry(z_raw, do_harm)
                    cell[f"{nname}_pb6_90"] = _eval_entry(z_pb, do_harm)
                    cell[f"{nname}_pb6_90_res0.5"] = _eval_entry(z_blend, do_harm)
                state[mode_name][ck] = cell
        clear_cache()

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(out_path, state)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", default=["ssvep_bench", "ssvep_beta"])
    p.add_argument("--gpu", default="0")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--out-dir", type=Path, default=Path("runs/phase3/ssvep_interface_audit"))
    args = p.parse_args()

    import torch

    torch.set_num_threads(2)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    tasks = []
    for ds in args.datasets:
        for subj in list_ssvep_subjects(args.legacy_root, ds):
            tasks.append((ds, subj))

    my_tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_idx]
    print(f"[Batch3.1 GPU{args.gpu} shard {args.shard_idx}/{args.num_shards}] {len(my_tasks)} subjects", flush=True)
    t0 = time.time()
    for idx, (ds, subj) in enumerate(my_tasks, 1):
        out_path = args.out_dir / ds / f"{subj}.json"
        run_subject(ds, subj, args.legacy_root, out_path, device)
        if idx % 5 == 0 or idx == len(my_tasks):
            print(
                f"[Batch3.1 GPU{args.gpu}] {idx}/{len(my_tasks)} ({ds}/{subj}) elapsed={time.time()-t0:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
