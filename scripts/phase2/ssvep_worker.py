"""Single-subject SSVEP Phase 2 worker: 11 SNRs, clean preservation, classical/spatial + 11 neural denoisers."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import numpy as np

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    IdentityDenoiser,
    MTBConfig,
    NEURAL_ARCHITECTURES,
    NeuralDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.metrics.signal import compute_all_signal_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
ALL_SNRS = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)
CORE_NEURAL = ("EEGDnet", "EEGIFNet", "SimpleCNN", "ResCNN", "CT_DCENet")
EXTENDED_NEURAL = ("EEGDiR", "GCTNet", "DuoCL", "ComplexCNN", "NovelCNN", "FCNN")


def _load_ckpt(manifest_dir: Path, tr_key: str, tr_entry: dict):
    ckpt_meta = tr_entry.get("checkpoint")
    if not isinstance(ckpt_meta, dict) or "path" not in ckpt_meta:
        return None
    fname = str(ckpt_meta["path"])
    for c in (
        manifest_dir / "classifier_checkpoints" / tr_key / fname,
        manifest_dir / "classifier_checkpoints" / fname,
        manifest_dir / fname,
    ):
        if c.is_file():
            with c.open("rb") as handle:
                return pickle.load(handle)
    return None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("ssvep_bench", "ssvep_beta"), required=True)
    p.add_argument("--subject", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snrs", nargs="+", type=float, default=list(ALL_SNRS))
    p.add_argument("--extended-snrs", nargs="+", type=float, default=list(CORE_SNRS))
    p.add_argument("--include-extended", action="store_true", default=True)
    p.add_argument("--no-extended", dest="include_extended", action="store_false")
    args = p.parse_args()

    if is_shard_complete(args.output):
        print(f"skip complete {args.output}", flush=True)
        return

    import torch

    torch.set_num_threads(2)
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import run_ssvep_artifact_eval as R
    from classifiers.task_specific.ssvep_fbcca import FBCCAClassifier
    from denoisers.inference import clear_cache

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    cfg = MTBConfig.from_env(legacy_root=root)

    win_dir = root / "results_ssvep_artifact_eval_win1p0" / args.dataset / "cross_block" / args.subject
    loso_dir = root / "results_ssvep_artifact_eval_win1p0_loso" / args.dataset / "cross_block" / args.subject
    prot_dir = root / "results_ssvep_artifact_eval_win1p0_protocols" / args.dataset / "cross_block" / args.subject

    src_win = json.loads((win_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = src_win["split_meta"]
    ns = SimpleNamespace(
        task=args.dataset,
        subject=args.subject,
        cache_dir=root / "prepared_cache_ssvep_v1",
        verify_cache_hashes=True,
    )
    data, _ = R._load_split(ns)
    X_test = np.asarray(data["X_test"], dtype=np.float32)
    y_test = np.asarray(data["y_test"])
    X_cal = np.asarray(data["X_fit"], dtype=np.float32) if "X_fit" in data else np.asarray(data["X_train"], dtype=np.float32)
    channels = list(meta["channels"])

    # Load all frozen decoders: FBCCA(P1), CNNFormer(P1, P2, 5x P3), SSVEPformer(P1)
    decoders = {}
    fbcca = FBCCAClassifier(freqs=meta["freqs"], window_s=1.0, sfreq=float(meta["sfreq"]), device="cpu")
    fbcca.fit(X_test[:1], y_test[:1])
    decoders["frozen_clean/none/FBCCA"] = (fbcca, "cpu")

    for key, tr in src_win.get("training", {}).items():
        if "CNNFormer" in key:
            clf = _load_ckpt(win_dir, key, tr)
            if clf is not None:
                decoders["frozen_clean/none/CNNFormer"] = (clf, device)

    if (loso_dir / "manifest.json").is_file():
        src_loso = json.loads((loso_dir / "manifest.json").read_text(encoding="utf-8"))
        for key, tr in src_loso.get("training", {}).items():
            clf = _load_ckpt(loso_dir, key, tr)
            if clf is not None:
                decoders["frozen_clean/none/SSVEPformer"] = (clf, device)

    if (prot_dir / "manifest.json").is_file():
        src_prot = json.loads((prot_dir / "manifest.json").read_text(encoding="utf-8"))
        for key, tr in src_prot.get("training", {}).items():
            clf = _load_ckpt(prot_dir, key, tr)
            if clf is not None:
                prot = tr.get("protocol", key.split("/")[0])
                den_tag = tr.get("denoiser", "none")
                decoders[f"{prot}/{den_tag}/CNNFormer"] = (clf, device)

    def _predict_all(x_arr: np.ndarray, keys: List[str]) -> Dict[str, dict]:
        out_m: Dict[str, dict] = {}
        x_f32 = np.asarray(x_arr, dtype=np.float32)
        for k in keys:
            clf, dev = decoders[k]
            m = R._predict_metrics(clf, x_f32, y_test, dev)
            out_m[k] = {
                "balanced_accuracy": float(m["balanced_accuracy"]),
                "accuracy": float(m["accuracy"]),
                "macro_f1": float(m["macro_f1"]),
            }
        return out_m

    all_keys = sorted(decoders.keys())
    p12_keys = [k for k in all_keys if not k.startswith("denoiser_aware/")]

    # Resume partial state if present
    if args.output.is_file():
        state = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        state = {
            "schema_version": "mtb-eeg-ssvep-phase2-v1",
            "status": "running",
            "task": "ssvep",
            "dataset": args.dataset,
            "paradigm": "cross_block",
            "split": args.subject,
            "window_s": 1.0,
            "sfreq": float(meta["sfreq"]),
            "channels": channels,
            "snrs": [float(s) for s in args.snrs],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "parity": {},
            "clean": {},
            "clean_preservation": {},
            "conditions": {},
        }

    # 1. Clean baseline + historical parity check
    if not state["clean"]:
        state["clean"] = _predict_all(X_test, all_keys)
        for dec_name in ("FBCCA", "CNNFormer"):
            got = state["clean"][f"frozen_clean/none/{dec_name}"]["balanced_accuracy"]
            exp = float(src_win["clean"][dec_name]["frozen_clean"]["balanced_accuracy"])
            if abs(got - exp) > 1e-6:
                raise ValueError(f"SSVEP clean parity mismatch {dec_name}: got={got} exp={exp}")
        state["parity"]["clean_exact"] = True
        atomic_write_json(args.output, state)

    # Instantiate denoisers
    asr = ASRDenoiser(cutoff=5.0, win_len=0.5, win_overlap=0.66, calibration_seconds=60.0)
    asr.fit_calibration(X_cal, sfreq=float(meta["sfreq"]), channel_names=channels)

    classical_denoisers = [
        IdentityDenoiser(),
        BandpassNotchDenoiser(),
        WaveletBayesDenoiser(),
        asr,
    ]
    neural_names = list(CORE_NEURAL) + (list(EXTENDED_NEURAL) if args.include_extended else [])
    core_neural_set = set(CORE_NEURAL)
    ext_snr_set = {float(s) for s in args.extended_snrs}
    neural_denoisers = [NeuralDenoiser(n, config=cfg, device=device) for n in neural_names]
    all_denoisers = classical_denoisers + neural_denoisers

    def _keys_for(den_name: str) -> List[str]:
        return [k for k in all_keys if not k.startswith("denoiser_aware/") or k.split("/")[1] == den_name]

    # 2. Clean preservation (X_clean -> denoiser -> decoders)
    for den in all_denoisers:
        if den.mode == "blind":
            cp_key = f"{den.name}/all"
            if cp_key not in state["clean_preservation"]:
                z_c = den(X_test, sfreq=float(meta["sfreq"]), artifact_type=None, channel_names=channels, task="ssvep")
                state["clean_preservation"][cp_key] = _predict_all(z_c, _keys_for(den.name))
                atomic_write_json(args.output, state)
        else:
            for art in ARTIFACTS:
                cp_key = f"{den.name}/{art}"
                if cp_key in state["clean_preservation"]:
                    continue
                z_c = den(X_test, sfreq=float(meta["sfreq"]), artifact_type=art, channel_names=channels, task="ssvep")
                state["clean_preservation"][cp_key] = _predict_all(z_c, _keys_for(den.name))
                clear_cache()
                atomic_write_json(args.output, state)

    # 3. Evaluate all (artifact, snr) conditions
    injector = R.NoiseInjectorV2(
        sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels
    )
    for art in ARTIFACTS:
        inj = injector.inject_dB(
            X_test, art, snr_db=[0.0], seed=R._stable_seed(int(meta["fold_seed"]), "test", art)
        )
        # Verify exact 0.0 dB noisy hash parity with historical win1p0 manifest
        x0 = X_test + inj["noise"] * 1.0
        old_sha = src_win["conditions"][f"{art}_0.0dB"]["noisy_sha256"]
        if R.sha256_array(x0) != old_sha:
            raise ValueError(f"SSVEP 0dB noisy SHA mismatch for {args.dataset}/{args.subject}/{art}")
        state["parity"][f"noisy_0db_{art}"] = True

        for snr in args.snrs:
            ck = f"{art}_{float(snr):.1f}dB"
            x_noisy = X_test + inj["noise"] * (10.0 ** (-0.05 * float(snr)))
            cell = state["conditions"].setdefault(
                ck,
                {
                    "noise_type": art,
                    "snr_db": float(snr),
                    "noisy_sha256": R.sha256_array(x_noisy),
                    "methods": {},
                },
            )
            if "noisy" not in cell:
                cell["noisy"] = _predict_all(x_noisy, all_keys)
                atomic_write_json(args.output, state)

            for den in all_denoisers:
                if den.mode == "oracle_artifact" and den.name not in core_neural_set and float(snr) not in ext_snr_set:
                    continue
                if den.name in cell["methods"]:
                    continue
                if den.name == "Identity":
                    cell["methods"]["Identity"] = {
                        "metrics": {k: cell["noisy"][k] for k in p12_keys},
                        "signal_metrics": compute_all_signal_metrics(
                            x_noisy, x_noisy, X_test, sfreq=float(meta["sfreq"]), measurement_domain="ssvep_native_256hz"
                        ),
                    }
                    continue
                z = den(
                    x_noisy,
                    sfreq=float(meta["sfreq"]),
                    artifact_type=art if den.mode == "oracle_artifact" else None,
                    channel_names=channels,
                    task="ssvep",
                )
                keys = _keys_for(den.name)
                cell["methods"][den.name] = {
                    "metrics": _predict_all(z, keys),
                    "signal_metrics": compute_all_signal_metrics(
                        x_noisy, z, X_test, sfreq=float(meta["sfreq"]), measurement_domain="ssvep_native_256hz"
                    ),
                }
                if den.mode == "oracle_artifact":
                    clear_cache()
            atomic_write_json(args.output, state)
        print(f"[SSVEP] {args.dataset}/{args.subject} {art} done", flush=True)

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)


if __name__ == "__main__":
    main()
