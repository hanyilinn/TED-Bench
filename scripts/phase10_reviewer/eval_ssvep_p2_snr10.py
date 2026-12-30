"""Score selected frozen decoders on each v2.1 SSVEP realization once."""
from __future__ import annotations

from mtb_eeg.config import ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import hashlib
import json
import pickle
import sys
import time

import numpy as np
from filelock import FileLock

from stage23_common import (ARTIFACTS, BASE, CLASSICAL, COMPOSITE, COMP_SNRS, ROOT, SINGLES,
                            SNR_10, SSVEP, add_paths, isolated, noise_dir_kwargs, paths, setup_device)
from train_ssvep_p2_decoders import ARMS, DATASET, DATASET_SPECS, SUBJECTS, parse_subjects

sys.path.insert(0, str(ROOT / "scripts/phase7_unified_benchmark"))
from model_factory import BENCHMARK_21_PUBLISHED_MODELS

CLASSICS = ("BandpassNotch", "WaveletBayes", "ASR")
MODELS = ("SimpleCNN", "ResCNN", "EEGDnet", "EEGIFNet", "CT_DCENet", "DuoCL", "GCTNet",
          "EEGDiR", "EEGDfus", "STAND_Net", "BandRouteNet", "DenoFlow_1D", "Diff_ADN",
          "MTGNet", "DenoFlow_MC", *CLASSICS)
DEFAULT_MODELS = MODELS
MODELS = tuple(dict.fromkeys(MODELS + BENCHMARK_21_PUBLISHED_MODELS))
HISTORICAL = {"p1_SSVEPformer": "frozen_clean/none/SSVEPformer",
              "p1_CNNFormer": "frozen_clean/none/CNNFormer",
              "legacy_p2_CNNFormer": "noise_augmented/none/CNNFormer"}
ARM_NAMES = {"primary_inband_5_0_5": "p2_primary", "c1_legacy_broadband": "p2_c1",
             "c2_inband_snr10": "p2_c2"}


def active_arms(dataset, arms):
    if arms is None:
        return tuple(ARMS) if dataset == DATASET else ("primary_inband_5_0_5",)
    return tuple(arms)


def decoder_names(dataset=DATASET, arms=None):
    selected = active_arms(dataset, arms)
    historical = tuple(HISTORICAL) if dataset == DATASET else ()
    return historical + tuple(f"{ARM_NAMES[arm]}_{name}" for arm in selected for name in ARMS[arm].models)


DECODERS = decoder_names()
METRICS = ("balanced_accuracy", "accuracy", "macro_f1")


def task_dir(dataset):
    return SSVEP if dataset == DATASET else f"ssvep_{dataset}"


def shard_path(directory, model, subject, dataset=DATASET, *, historical=False, arms=None):
    tag = CLASSICAL if model in CLASSICS else BASE
    if not historical:
        tag += "_ssvep_p2full"
        selected = active_arms(dataset, arms)
        if set(selected) != set(active_arms(dataset, None)):
            tag += "_" + "_".join(ARMS[a].suffix for a in ARMS if a in selected)
    path = directory / tag / task_dir(dataset) / model / f"{subject}.json"
    return path if historical else isolated(path)


def score_panels(data):
    yield "clean", data["clean"]
    yield "clean_preservation", data["clean_preservation"]["metrics"]
    for group, keys in (("inband_8_80", SINGLES), ("composite_inband_8_80", COMPOSITE)):
        if set(data[group]) != set(keys):
            raise ValueError(f"Incomplete grid in {group}")
        for key in keys:
            for side in ("noisy", "denoised"):
                yield f"{key}/{side}", data[group][key][side]


def validate(data, model, subject, dataset=DATASET, arms=None):
    expected = set(decoder_names(dataset, arms))
    if (data["status"] != "complete" or data["model"] != model or data["subject"] != subject
            or data["eval_dataset"] != dataset or tuple(data["snr_grid"]) != SNR_10
            or data["snr_calibration"] != "inband_8_80_only"):
        raise ValueError("Shard identity or SNR mismatch")
    for label, scores in score_panels(data):
        if set(scores) != expected:
            raise ValueError(f"Decoder mismatch at {label}")
        for decoder, metrics in scores.items():
            if any(not 0 <= metrics[k] <= 1 for k in METRICS):
                raise ValueError(f"Invalid score at {label}/{decoder}")


def complete(path, model, subject, ddim, dataset=DATASET, arms=None):
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        json.dumps(data, allow_nan=False)
        validate(data, model, subject, dataset, arms)
    except (ValueError, KeyError, TypeError):
        return False
    if model == "EEGDfus" and data.get("ddim") != ddim:
        raise ValueError(f"DDIM settings changed for {path}. Use another --out-dir.")
    return True


def load_decoders(root, subject, device, dataset=DATASET, arms=None):
    """Follow the Phase 3 manifest search order, omitting FBCCA entirely."""
    decoders = {}

    def load(suffix, name, matches, arm=None):
        folder = (root / ("results_ssvep_artifact_eval_win1p0" + suffix)
                  / dataset / "cross_block" / subject)
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if arm and (manifest["arm"] != arm or manifest["subject"] != subject
                    or manifest["dataset"] != dataset or manifest["status"] != "complete"):
            raise ValueError(f"Wrong training manifest in {folder}")
        for key, record in manifest["training"].items():
            if not matches(key, record):
                continue
            ck = record.get("checkpoint") or {}
            if not ck.get("path"):
                continue
            base = folder / "classifier_checkpoints"
            for parent in (base / key, base, folder):
                path = parent / ck["path"]
                if path.is_file():
                    if arm and hashlib.sha256(path.read_bytes()).hexdigest() != ck["sha256"]:
                        raise ValueError(f"P2 checkpoint hash mismatch: {path}")
                    with path.open("rb") as handle:
                        clf = pickle.load(handle)
                    clf._model.to(device).eval()
                    clf.device = device
                    decoders[name] = clf
                    break
        if name not in decoders:
            raise FileNotFoundError(f"Missing {name} in {folder}")

    if dataset == DATASET:
        load("", "p1_CNNFormer", lambda k, r: "CNNFormer" in k)
        load("_loso", "p1_SSVEPformer", lambda k, r: True)
        load("_protocols", "legacy_p2_CNNFormer",
             lambda k, r: r.get("protocol") == "noise_augmented" or k.startswith("noise_augmented/"))
    for arm in active_arms(dataset, arms):
        prefix = ARM_NAMES[arm]
        for model in ARMS[arm].models:
            load("_p2_" + ARMS[arm].suffix, f"{prefix}_{model}",
                 lambda k, r: k == f"noise_augmented/none/{model}", arm)
    return decoders


def cached_logits(decoders, trials):
    """One device tensor per architecture, scoped to this array only."""
    import torch
    from classifiers.task_specific.cnnformer_torch import filter_sub_bands

    trials = np.asarray(trials, dtype=np.float32)
    cache, logits = {}, {}
    with torch.no_grad():
        for key, clf in decoders.items():
            family = key.rsplit("_", 1)[-1]
            if family not in ("CNNFormer", "SSVEPformer") or (clf.sfreq, clf.win_points) != (256., 256):
                raise ValueError(f"Unexpected decoder or window for {key}")
            cnn = family == "CNNFormer"
            if not cnn and tuple(clf.band_hz) != (8., 64.):
                raise ValueError(f"Expected 8–64 Hz for {key}")
            filters = clf._sub_band_filters if cnn else (clf._sos,)
            signature = (str(clf.device), clf.sfreq, clf._crop_start, clf.win_points,
                         tuple(np.asarray(sos).tobytes() for sos in filters))
            if family not in cache:
                if cnn:
                    bands = filter_sub_bands(trials, filters)
                    crops = np.stack([clf._fixed_window(b) for b in bands], axis=-1)
                    xb = clf._torch_inputs(crops)
                else:
                    xb = clf._torch_windows(clf._to_windows(trials))
                cache[family] = signature, xb
            expected, xb = cache[family]
            if signature != expected:
                raise ValueError(f"Incompatible crop settings for {key}")
            # Phase 3 sends CNNFormer the entire 40-trial tensor.
            batch = len(xb) if cnn else clf.batch_size
            logits[key] = torch.cat([clf._model(x) for x in xb.split(batch)]).cpu().numpy()
    return logits


def predict_cached(decoders, trials, labels):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    result = {}
    for key, logits in cached_logits(decoders, trials).items():
        if not np.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits for {key}")
        pred = logits.argmax(axis=1)
        result[key] = dict(balanced_accuracy=float(balanced_accuracy_score(labels, pred)),
                           accuracy=float(accuracy_score(labels, pred)),
                           macro_f1=float(f1_score(labels, pred, average="macro", zero_division=0)))
    return result


def frozen_model(args, v21, model, bundle, device):
    if model in CLASSICS:
        den = v21._build_classical(model, "ssvep")
        if model == "ASR":
            den.fit_calibration(bundle["X_fit"], sfreq=bundle["sfreq"], channel_names=bundle["channels"])
        return den
    # Load directly so a missing file can never trigger fine-tuning.
    import torch
    from snr10_pools import (DenoFlowDenoiser, SAFE_INFER_BATCH, UnifiedSingleChannelDenoiser,
                             instantiate_model)

    # Phase 9 keys Track 2 by evaluation dataset, even for reverse transfer.
    dataset = getattr(args, "dataset", DATASET)
    direction = "SSVEP-beta2bench" if dataset == DATASET else "SSVEP-bench2beta"
    path = args.history / BASE / task_dir(dataset) / model / "model.pt"
    if model == "DenoFlow_MC":
        return DenoFlowDenoiser.from_checkpoint(path, device=device)
    ck = torch.load(path, map_location=device, weights_only=False)
    net = instantiate_model(model, args.legacy_root, torch.device(device))
    net.load_state_dict(ck.get("ema_state_dict") or ck["state_dict"], strict=True)
    # model_factory runs EEGDfus DDIM with seed=0 on each batch.
    return UnifiedSingleChannelDenoiser(
        model, blind_model=net.eval(), name=f"{model}_{direction}", device=device,
        passband_hz=v21.TASK_PASSBANDS_HZ["ssvep"], norm_mode="per_channel",
        ddim_steps=args.ddim_steps, ddim_eta=args.ddim_eta, ddim_k_avg=args.ddim_k_avg,
        batch_windows=SAFE_INFER_BATCH.get(model, 256))


def evaluate_subject(args, v21, runtime, subject, device):
    dataset = getattr(args, "dataset", DATASET)
    train_ds = "ssvep_beta" if dataset == DATASET else "ssvep_bench"
    arms = getattr(args, "arms", None)
    spec = DATASET_SPECS[dataset]
    ddim = dict(steps=args.ddim_steps, eta=args.ddim_eta, k_avg=args.ddim_k_avg, seed=0)
    pending = {m: shard_path(args.out_dir, m, subject, dataset, arms=arms) for m in args.models}
    pending = {m: p for m, p in pending.items() if not complete(p, m, subject, ddim, dataset, arms)}
    if not pending:
        return
    b = v21.load_ssvep_subject_bundle(args.legacy_root, dataset, subject, load_decoders=False)
    x = b["X_test"]
    if (x.ndim != 3 or x.shape[:2] != (spec["test_n"], 9) or x.shape[-1] not in spec["valid_lengths"]
            or b["sfreq"] != 256.0 or b["y_test"].shape != (spec["test_n"],)):
        raise ValueError(f"Unexpected test geometry for {subject}")
    decoders = load_decoders(args.legacy_root, subject, device, dataset, arms)

    def score(arr):
        return predict_cached(decoders, arr, b["y_test"])

    clean = score(x)
    noise_iter = v21.seeded_test_noises(runtime, x, ARTIFACTS, int(b["fold_seed"]),
                                        b["sfreq"], b["channels"], inband=True,
                                        **noise_dir_kwargs(args.legacy_root))
    noises, baselines = v21.prepare_conditions(x, noise_iter, score, SNR_10, COMP_SNRS)
    for model, path in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(path) + ".lock"):
            if complete(path, model, subject, ddim, dataset, arms):
                continue
            den = frozen_model(args, v21, model, b, device)
            kwargs = dict(sfreq=b["sfreq"], channel_names=b["channels"], task="ssvep")
            start = time.perf_counter()
            z = den(x, artifact_type="EOG", **kwargs)
            latency = (time.perf_counter() - start) * 1000 / len(x)
            state = dict(schema_version="mtb-eeg-v21-snr10-ssvep-p2full", status="complete",
                         track="classical" if model in CLASSICS else "finetuned",
                         run_tag=path.parents[2].name, model=model, subject=subject, eval_dataset=dataset,
                         train_dataset=None if model in CLASSICS else train_ds,
                         snr_grid=list(SNR_10), snr_calibration="inband_8_80_only", ddim=ddim,
                         num_parameters=den.count_parameters(), latency_ms_per_trial=round(latency, 3),
                         clean=clean, clean_preservation={"metrics": score(z)},
                         inband_8_80={}, composite_inband_8_80={})
            for art, noise in noises.items():
                composite = art == "EOG+EMG"
                group = "composite_inband_8_80" if composite else "inband_8_80"
                for snr in COMP_SNRS if composite else SNR_10:
                    key = f"{art}_{snr:.1f}dB"
                    xn = (x + noise * (10.0 ** (-0.05 * snr))).astype(np.float32)
                    zd = den(xn, artifact_type="EOG" if composite else art, **kwargs)
                    state[group][key] = dict(noisy=baselines[key], denoised=score(zd))
            validate(state, model, subject, dataset, arms)
            v21.atomic_write_json(path, state)
            print(f"Completed {model}/{subject}", flush=True)
            del den


run_subject = evaluate_subject


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser, runner=True)
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--dataset", choices=DATASET_SPECS, default=DATASET)
    parser.add_argument("--arms", help="Comma-separated P2 arms")
    parser.add_argument("--subjects")
    args = paths(parser.parse_args(argv))
    try:
        args.subjects = parse_subjects(args.subjects, args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    if args.arms is not None:
        args.arms = tuple(dict.fromkeys(a.strip() for a in args.arms.split(",")))
        if not set(args.arms).issubset(ARMS):
            parser.error("Unknown arm in --arms")
    args.arms = active_arms(args.dataset, args.arms)
    args.models = list(dict.fromkeys(m.strip() for m in args.models.split(",")))
    if not set(args.models) <= set(MODELS):
        parser.error("Unknown model in --models")
    return args


def main(argv=None):
    args = parse_args(argv)
    device = setup_device(args)
    import run_snr10_benchmark as v21
    import run_ssvep_artifact_eval as runtime

    for subject in args.subjects:
        evaluate_subject(args, v21, runtime, subject, device)


if __name__ == "__main__":
    main()
