"""Single-split Sleep Phase 2 worker: BandpassNotch + 6 extended neural models (generic & residual) across 11 SNRs."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import numpy as np
from sklearn.metrics import f1_score

from mtb_eeg import BandpassNotchDenoiser, MTBConfig, NeuralDenoiser
from mtb_eeg.metrics.signal import compute_all_signal_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
CORE_SNRS = (-5.0, 0.0, 5.0)
ALL_SNRS = (-7.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 5.0)
EXTENDED_NEURAL = ("EEGDiR", "GCTNet", "DuoCL", "ComplexCNN", "NovelCNN", "FCNN")
RESIDUAL_ALPHA = {"AttnSleep": 0.5, "DeepSleepNet": 0.2}


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=("mass_ss3", "sleepedf78"), required=True)
    p.add_argument("--paradigm", choices=("subject_wise", "cross_night"), required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snrs", nargs="+", type=float, default=list(ALL_SNRS))
    p.add_argument("--extended-snrs", nargs="+", type=float, default=list(CORE_SNRS))
    p.add_argument("--include-extended", action="store_true", default=False)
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

    import run_sleep_artifact_eval as R
    from denoisers.inference import clear_cache
    from tasks.sleep import loader_npz as sleep_loader
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    helpers = _load_mod("mtb_sleep_h", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")

    split_dir = root / "results_sleep_artifact_eval_v1" / args.dataset / args.paradigm / args.split
    ns = SimpleNamespace(dataset=args.dataset, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=True)
    x_raw, y_test, rec_ids = helpers.load_test_only(ns, R._resolve_split(args.dataset, args.paradigm, args.split))
    clean256 = R._to256(x_raw)[:, None, :]
    clean100 = R._to100(clean256[:, 0, :])
    del x_raw

    # Load frozen P1 & P2 checkpoints for both AttnSleep and DeepSleepNet (kept resident on device)
    clfs = {}
    ckpt_base = split_dir / "classifier_checkpoints"
    for dec in ("AttnSleep", "DeepSleepNet"):
        for prot in ("frozen_clean", "noise_augmented"):
            cp = ckpt_base / prot / "none" / dec / "classifier.pkl"
            if cp.is_file():
                clf = R._pickle_load_cpu(cp)
                R._to_device(clf, device)
                clfs[(dec, prot)] = clf

    def _predict_one(dec: str, prot: str, x100_2d: np.ndarray) -> dict:
        clf = clfs[(dec, prot)]
        proba = R._predict_proba(clf, dec, np.asarray(x100_2d, dtype=np.float32), rec_ids)
        pred = proba.argmax(axis=1)
        f1s = f1_score(y_test, pred, labels=np.arange(5), average=None, zero_division=0)
        return {
            "macro_f1": float(f1s.mean()),
            "accuracy": float(np.mean(pred == y_test)),
            **{f"f1_class_{i}": float(v) for i, v in enumerate(f1s)},
        }

    def _predict_all_for_decoders(x100_by_dec: Dict[str, np.ndarray]) -> Dict[str, dict]:
        out_m = {}
        for (dec, prot) in sorted(clfs.keys()):
            if dec in x100_by_dec:
                out_m[f"{prot}/none/{dec}"] = _predict_one(dec, prot, x100_by_dec[dec])
        return out_m

    if args.output.is_file():
        state = json.loads(args.output.read_text(encoding="utf-8"))
    else:
        state = {
            "schema_version": "mtb-eeg-sleep-extended-v1",
            "status": "running",
            "task": "sleep",
            "dataset": args.dataset,
            "paradigm": args.paradigm,
            "split": args.split,
            "sfreq": 100.0,
            "snrs": [float(s) for s in args.snrs],
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "clean": {},
            "clean_preservation": {},
            "conditions": {},
        }

    if not state["clean"]:
        state["clean"] = _predict_all_for_decoders({"AttnSleep": clean100, "DeepSleepNet": clean100})
        atomic_write_json(args.output, state)

    bp = BandpassNotchDenoiser()

    # Clean preservation
    if "BandpassNotch/all" not in state["clean_preservation"]:
        z_bp = bp(clean100[:, None, :], sfreq=100.0, task="sleep")[:, 0, :]
        state["clean_preservation"]["BandpassNotch/all"] = {
            "generic": _predict_all_for_decoders({"AttnSleep": z_bp, "DeepSleepNet": z_bp}),
            "residual": _predict_all_for_decoders(
                {
                    dec: clean100 + RESIDUAL_ALPHA[dec] * (z_bp - clean100)
                    for dec in ("AttnSleep", "DeepSleepNet")
                }
            ),
        }
        atomic_write_json(args.output, state)

    if args.include_extended:
        for arch in EXTENDED_NEURAL:
            for art in ARTIFACTS:
                cp_key = f"{arch}/{art}"
                if cp_key in state["clean_preservation"]:
                    continue
                tbs = 16 if arch in ("GCTNet", "CT_DCENet", "DuoCL", "EEGDiR", "ComplexCNN", "NovelCNN") else 64
                z256 = denoise_overlap_add(clean256, arch, art, args.dataset, False, device, trial_batch_size=tbs)
                clear_cache()
                z100 = R._to100(z256[:, 0, :])
                state["clean_preservation"][cp_key] = {
                    "generic": _predict_all_for_decoders({"AttnSleep": z100, "DeepSleepNet": z100}),
                    "residual": _predict_all_for_decoders(
                        {
                            dec: R._to100((clean256 + RESIDUAL_ALPHA[dec] * (z256 - clean256))[:, 0, :])
                            for dec in ("AttnSleep", "DeepSleepNet")
                        }
                    ),
                }
                del z256, z100
                atomic_write_json(args.output, state)

    # Conditions
    ch_name = sleep_loader.DECODE_CHANNEL[args.dataset]["name"]
    seed = R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, args.paradigm, args.split)
    injector = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])
    ext_snr_set = {float(s) for s in args.extended_snrs}

    for art in ARTIFACTS:
        inj = injector.inject_dB(clean256, art, snr_db=[0.0], seed=R._stable_seed(seed, "test", art))
        for snr in args.snrs:
            ck = f"{art}_{float(snr):.1f}dB"
            x256 = clean256 + inj["noise"] * (10.0 ** (-0.05 * float(snr)))
            x100 = R._to100(x256[:, 0, :])
            cell = state["conditions"].setdefault(
                ck,
                {"noise_type": art, "snr_db": float(snr), "noisy_sha256": R.sha256_array(x100), "methods": {}},
            )
            if "noisy" not in cell:
                cell["noisy"] = _predict_all_for_decoders({"AttnSleep": x100, "DeepSleepNet": x100})
                atomic_write_json(args.output, state)

            # BandpassNotch (native 100 Hz)
            if "BandpassNotch" not in cell["methods"]:
                z_bp = bp(x100[:, None, :], sfreq=100.0, task="sleep")[:, 0, :]
                res_dict = {
                    dec: x100 + RESIDUAL_ALPHA[dec] * (z_bp - x100) for dec in ("AttnSleep", "DeepSleepNet")
                }
                cell["methods"]["BandpassNotch"] = {
                    "generic": {
                        "metrics": _predict_all_for_decoders({"AttnSleep": z_bp, "DeepSleepNet": z_bp}),
                        "signal_metrics": compute_all_signal_metrics(
                            x100[:, None, :], z_bp[:, None, :], clean100[:, None, :], sfreq=100.0, measurement_domain="sleep_decoder_100hz"
                        ),
                    },
                    "residual": {
                        "metrics": _predict_all_for_decoders(res_dict),
                        "signal_metrics_by_decoder": {
                            dec: compute_all_signal_metrics(
                                x100[:, None, :], res_dict[dec][:, None, :], clean100[:, None, :], sfreq=100.0, measurement_domain="sleep_decoder_100hz"
                            )
                            for dec in ("AttnSleep", "DeepSleepNet")
                        },
                    },
                }

            # Extended 6 neural denoisers (only when --include-extended and on core SNRs)
            if args.include_extended and float(snr) in ext_snr_set:
                for arch in EXTENDED_NEURAL:
                    if arch in cell["methods"]:
                        continue
                    tbs = 16 if arch in ("GCTNet", "CT_DCENet", "DuoCL", "EEGDiR", "ComplexCNN", "NovelCNN") else 64
                    z256 = denoise_overlap_add(x256, arch, art, args.dataset, False, device, trial_batch_size=tbs)
                    clear_cache()
                    z100 = R._to100(z256[:, 0, :])
                    res_dict = {
                        dec: R._to100((x256 + RESIDUAL_ALPHA[dec] * (z256 - x256))[:, 0, :])
                        for dec in ("AttnSleep", "DeepSleepNet")
                    }
                    cell["methods"][arch] = {
                        "generic": {
                            "metrics": _predict_all_for_decoders({"AttnSleep": z100, "DeepSleepNet": z100}),
                            "signal_metrics": compute_all_signal_metrics(
                                x100[:, None, :], z100[:, None, :], clean100[:, None, :], sfreq=100.0, measurement_domain="sleep_decoder_100hz"
                            ),
                        },
                        "residual": {
                            "metrics": _predict_all_for_decoders(res_dict),
                            "signal_metrics_by_decoder": {
                                dec: compute_all_signal_metrics(
                                    x100[:, None, :], res_dict[dec][:, None, :], clean100[:, None, :], sfreq=100.0, measurement_domain="sleep_decoder_100hz"
                                )
                                for dec in ("AttnSleep", "DeepSleepNet")
                            },
                        },
                    }
                    del z256, z100, res_dict
            atomic_write_json(args.output, state)
        print(f"[SLEEP-EXT] {args.dataset}/{args.paradigm}/{args.split} {art} done", flush=True)

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)


if __name__ == "__main__":
    main()
