"""Single-split WaveletBayes backfill worker for MI (256 Hz) and Sleep (100 Hz) at +5.0 dB."""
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

from mtb_eeg import WaveletBayesDenoiser
from mtb_eeg.metrics.signal import compute_all_signal_metrics

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import atomic_write_json, is_shard_complete

ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
RESIDUAL_ALPHA = {"AttnSleep": 0.5, "DeepSleepNet": 0.2}


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _run_mi(args: argparse.Namespace, root: Path, device: str) -> None:
    import run_mi_v2_artifact_eval as R

    src_dir = root / "results_mi_v2_artifact_eval" / args.dataset / args.paradigm / args.split
    src = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    meta = src["split_meta"]
    cache = root / meta["cache_root"]
    folder = cache / "folds" / src["split"] if src["paradigm"] == "zero_cal" else cache / src["split"]
    cm = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))

    x_key, y_key = ("test_clean", "test_labels") if src["paradigm"] == "zero_cal" else ("session2_clean", "session2_labels")
    X_test = np.asarray(R.load_array(folder, cm["arrays"][x_key], verify_hash=True), dtype=np.float32)
    y_test = np.asarray(R.load_array(folder, cm["arrays"][y_key], verify_hash=True))
    window = R._Window(*src["window"])
    channels = list(meta.get("channels") or []) or None

    clfs = {}
    for key, tr in src["training"].items():
        prot, den_tag, _ = key.split("/")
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

    state = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {
        "schema_version": "mtb-eeg-mi-extended-v1",
        "status": "running",
        "task": "mi",
        "dataset": args.dataset,
        "paradigm": args.paradigm,
        "split": args.split,
        "sfreq": 256.0,
        "channels": channels,
        "snrs": [float(s) for s in args.snrs],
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

    wb = WaveletBayesDenoiser()
    if "WaveletBayes/all" not in state["clean_preservation"]:
        z_c = wb(X_test, sfreq=256.0, channel_names=channels, task="mi")
        state["clean_preservation"]["WaveletBayes/all"] = _predict_all(z_c)
        atomic_write_json(args.output, state)

    injector = R.NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=channels)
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
            if "WaveletBayes" not in cell["methods"]:
                z = wb(x_noisy, sfreq=256.0, channel_names=channels, task="mi")
                cell["methods"]["WaveletBayes"] = {
                    "metrics": _predict_all(z),
                    "signal_metrics": compute_all_signal_metrics(
                        x_noisy, z, X_test, sfreq=256.0, measurement_domain="mi_native_256hz"
                    ),
                }
                atomic_write_json(args.output, state)

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)


def _run_sleep(args: argparse.Namespace, root: Path, device: str) -> None:
    import run_sleep_artifact_eval as R
    from tasks.sleep import loader_npz as sleep_loader
    from utils.noise_injector_v2 import NoiseInjectorV2

    helpers = _load_mod("mtb_sleep_wb_h", runtime_root() / "run_sleep_attnsleep_residual_grid_v1.py")
    split_dir = root / "results_sleep_artifact_eval_v1" / args.dataset / args.paradigm / args.split
    ns = SimpleNamespace(dataset=args.dataset, cache_dir=root / "prepared_cache_sleep_v1", verify_cache_hashes=True)
    x_raw, y_test, rec_ids = helpers.load_test_only(ns, R._resolve_split(args.dataset, args.paradigm, args.split))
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
        for dec, prot in sorted(clfs.keys()):
            if dec in x100_by_dec:
                out_m[f"{prot}/none/{dec}"] = _predict_one(dec, prot, x100_by_dec[dec])
        return out_m

    state = json.loads(args.output.read_text(encoding="utf-8")) if args.output.is_file() else {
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

    wb = WaveletBayesDenoiser()
    if "WaveletBayes/all" not in state["clean_preservation"]:
        z_wb = wb(clean100[:, None, :], sfreq=100.0, task="sleep")[:, 0, :]
        state["clean_preservation"]["WaveletBayes/all"] = {
            "generic": _predict_all_for_decoders({"AttnSleep": z_wb, "DeepSleepNet": z_wb}),
            "residual": _predict_all_for_decoders(
                {dec: clean100 + RESIDUAL_ALPHA[dec] * (z_wb - clean100) for dec in ("AttnSleep", "DeepSleepNet")}
            ),
        }
        atomic_write_json(args.output, state)

    ch_name = sleep_loader.DECODE_CHANNEL[args.dataset]["name"]
    seed = R._stable_seed(R.BASE_SPLIT_SEED, args.dataset, args.paradigm, args.split)
    injector = NoiseInjectorV2(sfreq=256.0, seed=43, artifact_partition="test", channel_names=[ch_name])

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

            if "WaveletBayes" not in cell["methods"]:
                z_wb = wb(x100[:, None, :], sfreq=100.0, task="sleep")[:, 0, :]
                res_dict = {
                    dec: x100 + RESIDUAL_ALPHA[dec] * (z_wb - x100) for dec in ("AttnSleep", "DeepSleepNet")
                }
                cell["methods"]["WaveletBayes"] = {
                    "generic": {
                        "metrics": _predict_all_for_decoders({"AttnSleep": z_wb, "DeepSleepNet": z_wb}),
                        "signal_metrics": compute_all_signal_metrics(
                            x100[:, None, :], z_wb[:, None, :], clean100[:, None, :], sfreq=100.0, measurement_domain="sleep_decoder_100hz"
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
                atomic_write_json(args.output, state)

    state["status"] = "complete"
    state["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    atomic_write_json(args.output, state)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("mi", "sleep"), required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--paradigm", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--gpu", default="0")
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--snrs", nargs="+", type=float, default=[5.0])
    args = p.parse_args()

    if is_shard_complete(args.output):
        print(f"skip complete {args.output}", flush=True)
        return

    import torch

    torch.set_num_threads(2)
    root = args.legacy_root.resolve()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    if args.task == "mi":
        _run_mi(args, root, device)
    else:
        _run_sleep(args, root, device)


if __name__ == "__main__":
    main()
