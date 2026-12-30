"""Single-split MI Phase 2 worker: BandpassNotch, ASR, ICA_ICLabel + 6 extended neural models across 11 SNRs."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    MTBConfig,
    NeuralDenoiser,
)
from mtb_eeg.metrics.signal import compute_all_signal_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
ALL_SNRS = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)
CORE_SNRS = (-5.0, 0.0, 5.0)
EXTENDED_NEURAL = ("EEGDiR", "GCTNet", "DuoCL", "ComplexCNN", "NovelCNN", "FCNN")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("mi_bci", "openbmi_mi"), required=True)
    p.add_argument("--paradigm", choices=("cross_session", "zero_cal"), required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snrs", nargs="+", type=float, default=list(ALL_SNRS))
    p.add_argument("--ica-snrs", nargs="+", type=float, default=list(CORE_SNRS))
    p.add_argument("--extended-snrs", nargs="+", type=float, default=list(CORE_SNRS))
    args = p.parse_args()

    if is_shard_complete(args.output):
        print(f"skip complete {args.output}", flush=True)
        return

    import torch

    torch.set_num_threads(2)
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import run_mi_v2_artifact_eval as R
    from denoisers.inference import clear_cache

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    cfg = MTBConfig.from_env(legacy_root=root)

    src_dir = root / "results_mi_v2_artifact_eval" / args.dataset / args.paradigm / args.split
    src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = src["split_meta"]
    cache = root / meta["cache_root"]
    folder = cache / "folds" / src["split"] if src["paradigm"] == "zero_cal" else cache / src["split"]
    cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    if src["paradigm"] == "zero_cal":
        x_key, y_key = "test_clean", "test_labels"
        cal_key = "fit_clean" if "fit_clean" in cm["arrays"] else "train_clean"
    else:
        x_key, y_key = "session2_clean", "session2_labels"
        cal_key = "session1_clean"

    X_test = np.asarray(R.load_array(folder, cm["arrays"][x_key], verify_hash=True), dtype=np.float32)
    y_test = np.asarray(R.load_array(folder, cm["arrays"][y_key], verify_hash=True))
    X_cal = np.asarray(R.load_array(folder, cm["arrays"][cal_key], verify_hash=False), dtype=np.float32)
    window = R._Window(*src["window"])
    channels = list(meta.get("channels") or []) or None

    # Load frozen P1 & P2 decoders (EEGNetRef, IFNet)
    clfs = {}
    for key, tr in src["training"].items():
        prot, den_tag, clf_name = key.split("/")
        if prot in ("frozen_clean", "noise_augmented") and den_tag == "none":
            clfs[key] = R._load_pickle(src_dir / "classifier_checkpoints" / key, tr["checkpoint"])
    clf_keys = sorted(clfs.keys())

    def _predict_all(data: np.ndarray) -> Dict[str, dict]:
        arr = np.asarray(data, dtype=np.float32)
        out_m = {}
        for k in clf_keys:
            m = R._predict_metrics(clfs[k], arr, y_test, device, window)
            out_m[k] = {
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "accuracy": float(m["accuracy"]),
                "macro_f1": float(m["macro_f1"]),
            }
        return out_m

    if args.output.is_file():
        state = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        state = {
            "schema_version": "mtb-eeg-mi-extended-v1",
            "status": "running",
            "task": "mi",
            "dataset": args.dataset,
            "paradigm": args.paradigm,
            "split": args.split,
            "sfreq": 256.0,
            "channels": channels,
            "snrs": [float(s) for s in args.snrs],
            "ica_snrs": [float(s) for s in args.ica_snrs],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "parity": {},
            "clean": {},
            "clean_preservation": {},
            "conditions": {},
        }

    if not state["clean"]:
        state["clean"] = _predict_all(X_test)
        for k in clf_keys:
            prot, _, clf_name = k.split("/")
            exp = float(src["clean"][clf_name][prot]["balanced_accuracy"])
            got = state["clean"][k]["balanced_accuracy"]
            if abs(got - exp) > 1e-6:
                raise ValueError(f"MI clean parity mismatch {k}: got={got} exp={exp}")
        state["parity"]["clean_exact"] = True
        atomic_write_json(args.output, state)

    # Instantiate denoisers
    asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
    asr.fit_calibration(X_cal, sfreq=256.0, channel_names=channels)
    bp = BandpassNotchDenoiser()
    ica_ch = channels
    if ica_ch is None and args.dataset == "mi_bci" and X_test.shape[1] == 22:
        ica_ch = [
            "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
            "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
            "CP3", "CP1", "CPz", "CP2", "CP4",
            "P1", "Pz", "P2", "POz",
        ]
    ica = ICAICLabelDenoiser() if (ica_ch is not None and len(ica_ch) >= 16) else None
    neural_denoisers = [NeuralDenoiser(n, config=cfg, device=device) for n in EXTENDED_NEURAL]

    # Clean preservation
    for den in [bp, asr] + ([ica] if ica is not None else []):
        cp_key = f"{den.name}/all"
        if cp_key not in state["clean_preservation"]:
            try:
                z_c = den(X_test, sfreq=256.0, artifact_type=None, channel_names=ica_ch, task="mi")
                state["clean_preservation"][cp_key] = _predict_all(z_c)
            except Exception as exc:
                state["clean_preservation"][cp_key] = {"error": str(exc)}
            atomic_write_json(args.output, state)

    for den in neural_denoisers:
        for art in ARTIFACTS:
            cp_key = f"{den.name}/{art}"
            if cp_key in state["clean_preservation"]:
                continue
            z_c = den(X_test, sfreq=256.0, artifact_type=art, channel_names=channels, task="mi")
            state["clean_preservation"][cp_key] = _predict_all(z_c)
            clear_cache()
            atomic_write_json(args.output, state)

    # Conditions
    injector = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
    ica_snr_set = {float(s) for s in args.ica_snrs}
    ext_snr_set = {float(s) for s in args.extended_snrs}

    for art in ARTIFACTS:
        inj = injector.inject_dB(X_test, art, snr_db=[0.0], seed=R._stable_seed(meta["fold_seed"], "test", art))
        x0 = X_test + inj["noise"] * 1.0
        if R.sha256_array(x0) != src["conditions"][f"{art}_0.0dB"]["noisy_sha256"]:
            raise ValueError(f"MI 0dB noisy SHA mismatch {args.dataset}/{args.paradigm}/{args.split}/{art}")
        state["parity"][f"noisy_0db_{art}"] = True

        for snr in args.snrs:
            ck = f"{art}_{float(snr):.1f}dB"
            x_noisy = X_test + inj["noise"] * (10.0 ** (-0.05 * float(snr)))
            cell = state["conditions"].setdefault(
                ck,
                {"noise_type": art, "snr_db": float(snr), "noisy_sha256": R.sha256_array(x_noisy), "methods": {}},
            )
            if "noisy" not in cell:
                cell["noisy"] = _predict_all(x_noisy)
                atomic_write_json(args.output, state)

            active_dens = [bp, asr]
            if float(snr) in ext_snr_set:
                active_dens.extend(neural_denoisers)
            if ica is not None and float(snr) in ica_snr_set:
                active_dens.append(ica)

            for den in active_dens:
                if den.name in cell["methods"]:
                    continue
                try:
                    z = den(
                        x_noisy,
                        sfreq=256.0,
                        artifact_type=art if den.mode == "oracle_artifact" else None,
                        channel_names=ica_ch if den.name == "ICA_ICLabel" else channels,
                        task="mi",
                    )
                    cell["methods"][den.name] = {
                        "metrics": _predict_all(z),
                        "signal_metrics": compute_all_signal_metrics(
                            x_noisy, z, X_test, sfreq=256.0, measurement_domain="mi_native_256hz"
                        ),
                    }
                except Exception as exc:
                    cell["methods"][den.name] = {"error": str(exc)}
                if den.mode == "oracle_artifact":
                    clear_cache()
            atomic_write_json(args.output, state)
        print(f"[MI-EXT] {args.dataset}/{args.paradigm}/{args.split} {art} done", flush=True)

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)


if __name__ == "__main__":
    main()
