"""Train static, noise-augmented SSVEP decoders from scratch on the v1 cache."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

SUBJECTS = tuple(f"S{i:02d}" for i in range(1, 36))
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
MODELS = ("SSVEPformer", "CNNFormer")
SNR3 = (-5.0, 0.0, 5.0)
DATASET = "ssvep_bench"
DATASET_SPECS = {
    DATASET: dict(subjects=SUBJECTS, fit_blocks=[0, 1, 2, 3], val_block=4, test_block=5,
                  fit_n=160, val_n=40, test_n=40, loso_len=1536, valid_lengths=(1536,)),
    "ssvep_beta": dict(subjects=tuple(f"S{i:02d}" for i in range(1, 71)),
                       fit_blocks=[0, 1], val_block=2, test_block=3, fit_n=80,
                       val_n=40, test_n=40, loso_len=768, valid_lengths=(768, 1024)),
}


def roster(dataset):
    return SUBJECTS if dataset == DATASET else DATASET_SPECS[dataset]["subjects"]


@dataclass(frozen=True)
class Arm:
    suffix: str
    snrs: tuple
    inband: bool = True
    models: tuple = MODELS


ARMS = {
    "primary_inband_5_0_5": Arm("primary", SNR3),
    "c1_legacy_broadband": Arm("c1_broadband", SNR3, False, ("SSVEPformer",)),
    "c2_inband_snr10": Arm("c2_snr10", tuple(map(float, range(-7, 3)))),
}


def parse_subjects(value, dataset=DATASET):
    """Expand inclusive ranges, preserving the requested order without duplicates."""
    available = roster(dataset)
    if value is None:
        return list(available)
    subjects = []
    for token in value.split(","):
        match = re.fullmatch(r"(S\d{2})(?:-(S\d{2}))?", token.strip())
        if not match:
            raise ValueError(f"Invalid subject or range: {token}")
        start, end = match.groups()
        end = end or start
        if start not in available or end not in available or start > end:
            raise ValueError(f"Expected ascending subjects S01..{available[-1]}: {token}")
        subjects.extend(available[available.index(start):available.index(end) + 1])
    return list(dict.fromkeys(subjects))


def train_subjects(target, model, dataset=DATASET):
    available = roster(dataset)
    if target not in available or model not in MODELS:
        raise ValueError((target, model))
    return [s for s in available if s != target] if model == "SSVEPformer" else [target]


def build_injector(root, channels):
    from utils.noise_injector_v2 import NoiseInjectorV2

    kwargs = dict(sfreq=256.0, seed=42, split_seed=1, channel_names=channels,
                  noise_dir=root / "denoisers" / "noise_source")
    train = NoiseInjectorV2(artifact_partition="train", **kwargs)
    test = NoiseInjectorV2(artifact_partition="test", **kwargs)
    # partition_manifest only contains counts. Check actual source row identities.
    indices = {}
    for art in ARTIFACTS:
        a, b = train._artifact_indices[art], test._artifact_indices[art]
        if not len(a) or not len(b) or not set(a).isdisjoint(b):
            raise AssertionError(f"Empty or overlapping artifact partitions for {art}")
        indices[art] = a.tolist()
    digest = hashlib.sha256(json.dumps(indices, sort_keys=True).encode()).hexdigest()
    return train, digest


def assignments(n, arm, seed):
    """Partition exactly half the trials. Balance joint cells to within one trial."""
    if n % 8:
        raise ValueError("Equal clean/noisy and four equal artifact counts require a multiple of 8")
    rng = np.random.RandomState(seed)
    selected = rng.permutation(n)[:n // 2].reshape(4, -1)
    levels = np.resize(rng.permutation(arm.snrs), selected.shape)
    for art, rows, snrs in zip(ARTIFACTS, selected, levels):
        for snr in arm.snrs:
            idx = rows[snrs == snr]
            if len(idx):
                yield art, snr, idx, rng.randint(2**31 - 1)


def mix_subject(clean, injector, arm, seed):
    """Calibrate each subject's artifact/SNR cells before concatenating subjects."""
    from ssvep_metrics_utils import make_inband_scaled_noise

    mixed = np.array(clean, dtype=np.float32, copy=True)
    counts = Counter()
    for art, snr, idx, noise_seed in assignments(len(clean), arm, seed):
        x = clean[idx]
        # Legacy calibration uses the injector's 1-45 Hz EEG RMS and full noise
        # RMS. Add only the scaled component to the original cached signal.
        noise = injector.inject_dB(x, art, snr_db=[0.0 if arm.inband else snr], seed=noise_seed)["noise"]
        if arm.inband:
            noise = make_inband_scaled_noise(x, noise, snr, sfreq=256.0, band_hz=(8.0, 80.0))
        if not np.isfinite(noise).all() or not np.any(noise, axis=(1, 2)).all():
            raise ValueError(f"Invalid {art} noise at {snr} dB")
        mixed[idx] += noise
        counts[art, snr] += len(idx)
    return mixed, counts


def mix_summary(counts, size):
    noisy = sum(counts.values())
    if noisy * 2 != size:
        raise AssertionError(f"Expected half of {size} trials to be noisy, got {noisy}")
    return dict(clean_count=size - noisy, noisy_count=noisy,
                artifact_counts={a: sum(n for (art, _), n in counts.items() if art == a)
                                 for a in ARTIFACTS},
                condition_counts={f"{a}_{s:.1f}dB": n for (a, s), n in counts.items()})


def training_data(runtime, root, target, model, arm, seed, dataset=DATASET):
    """Use all blocks only for non-target LOSO subjects."""
    spec = DATASET_SPECS[dataset]
    subjects = train_subjects(target, model, dataset)
    loso = model == "SSVEPformer"
    counts = Counter()
    channels = None
    x_val = y_val = val_summary = None
    n = spec["fit_n"]
    if loso:
        n = (n + spec["val_n"] + spec["test_n"]) * len(subjects)
    y_train = np.empty(n, np.int64)
    for i, subject in enumerate(subjects):
        data, meta = runtime._load_split(SimpleNamespace(
            task=dataset, subject=subject, cache_dir=root / "prepared_cache_ssvep_v1",
            verify_cache_hashes=True))
        if (meta["cache_identity"]["subject"] != subject
                or any(meta[k] != spec[k] for k in ("fit_blocks", "val_block", "test_block"))
                or not abs(float(meta["sfreq"]) - 256.0) < 1e-3):
            raise ValueError(f"Invalid SSVEP split for {subject}")
        length = data["X_fit"].shape[-1]
        if length not in spec["valid_lengths"]:
            raise ValueError(f"Unexpected {subject} trial length {length}")
        for split in ("fit", "val", "test"):
            size = spec[split + "_n"]
            if data[f"X_{split}"].shape != (size, 9, length) or len(data[f"y_{split}"]) != size:
                raise ValueError(f"Unexpected {subject} {split} geometry")
        if channels is None:
            trial_samples = spec["loso_len"] if loso else length
            x_train = np.empty((n, 9, trial_samples), np.float32)
            channels = meta["channels"]
            injector, index_hash = build_injector(root, channels)
        elif channels != meta["channels"]:
            raise ValueError(f"Channel order mismatch for {subject}")

        if loso:
            parts = ("fit", "val", "test")
            x = np.concatenate([data["X_" + p][..., :trial_samples] for p in parts])
            y = np.concatenate([data["y_" + p] for p in parts])
        else:
            x, y = data["X_fit"], data["y_fit"]
            x_val, val_counts = mix_subject(data["X_val"], injector, arm,
                                            runtime._stable_seed(seed, subject, "val"))
            y_val, val_summary = data["y_val"], mix_summary(val_counts, len(x_val))
        rows = slice(i * len(y), (i + 1) * len(y))
        x_train[rows], batch_counts = mix_subject(x, injector, arm,
                                                  runtime._stable_seed(seed, subject, "fit"))
        y_train[rows] = y
        counts.update(batch_counts)

    info = dict(train_subjects=subjects, excluded_subject=target if loso else None,
                train_blocks=list(range(spec["test_block"] + 1)) if loso else spec["fit_blocks"],
                val_block=None if loso else spec["val_block"], trial_samples=trial_samples,
                target_test_block=spec["test_block"], train_count=n, validation=val_summary, channels=channels,
                train_artifact_indices_hash=index_hash, **mix_summary(counts, n))
    return (x_train, y_train, x_val, y_val), info


def train_one(runtime, args, target, model, device):
    from classifiers.task_specific.cnnformer_torch import CNNFormerClassifier
    from classifiers.task_specific.ssvepformer_torch import SSVEPformerClassifier

    arm = ARMS[args.arm]
    dataset = getattr(args, "dataset", DATASET)
    seed = runtime._stable_seed(42, dataset, target, model)
    (x, y, x_val, y_val), info = training_data(runtime, args.legacy_root, target, model, arm, seed, dataset)
    runtime._reset_seed(seed)
    crop_end_s = min(5.5, x.shape[-1] / 256.0 - 0.5)
    clf = (SSVEPformerClassifier(device=device) if model == "SSVEPformer" else
           CNNFormerClassifier(device=device, crop_end_s=crop_end_s, use_mpcr=False))
    started = time.time()
    clf.fit(x, y, X_val=x_val, y_val=y_val)
    clf._model.to("cpu")
    clf.device = "cpu"
    record = dict(subject=target, dataset=dataset, crop_end_s=crop_end_s if model == "CNNFormer" else None,
                  classifier=model, protocol="noise_augmented", denoiser="none",
                  arm=args.arm, snr_grid=arm.snrs, sfreq=256.0, window_s=1.0,
                  calibration="inband_8_80" if arm.inband else "legacy_broadband_1_45",
                  from_scratch=True, seed=seed, artifact_partition="train", split_seed=1,
                  injector_seed=42, epochs=clf.epochs, best_epoch=clf.best_epoch_,
                  best_validation_score=clf.best_val_score_, training_seconds=time.time() - started,
                  **info)
    return clf, record


def run_subject(runtime, args, target, device):
    from utils.prepared_cache_v4 import exclusive_lock

    result_root = args.legacy_root / f"results_ssvep_artifact_eval_win1p0_p2_{ARMS[args.arm].suffix}"
    dataset = getattr(args, "dataset", DATASET)
    folder = result_root / dataset / "cross_block" / target
    manifest_path = folder / "manifest.json"
    # Serialize the read/modify/write of the shared subject training index as
    # well as the model files. A crash between writes leaves a detectable hash mismatch.
    with exclusive_lock(folder / ".training.lock", wait=True):
        manifest = dict(subject=target, arm=args.arm, dataset=dataset, training={})
        if manifest_path.is_file() and manifest_path.stat().st_size:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["dataset"] != dataset or manifest["arm"] != args.arm or manifest["subject"] != target:
                raise ValueError(f"Inconsistent manifest: {manifest_path}")
        for model in args.models:
            key = f"noise_augmented/none/{model}"
            path = folder / "classifier_checkpoints" / key / "classifier.pkl"
            saved = manifest["training"].get(key, {}).get("checkpoint", {})
            if (args.skip_existing and path.is_file() and path.stat().st_size
                    and saved.get("sha256") == runtime.sha256_file(path)):
                print(f"Skipping {target} {model}", flush=True)
                continue
            print(f"Training {args.arm} {target} {model} on {device}", flush=True)
            clf, record = train_one(runtime, args, target, model, device)
            record["checkpoint"] = runtime._atomic_pickle_dump(clf, path)
            manifest["training"][key] = record
            manifest["status"] = "complete"
            runtime.atomic_json_dump(manifest, manifest_path)
            del clf


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, default="primary_inband_5_0_5")
    parser.add_argument("--models", help="Comma-separated subset of SSVEPformer,CNNFormer")
    parser.add_argument("--dataset", choices=DATASET_SPECS, default=DATASET)
    parser.add_argument("--subjects")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    parser.add_argument("--mtb-root", type=Path, default=package_root())
    parser.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    args = parser.parse_args(argv)
    try:
        args.subjects = parse_subjects(args.subjects, args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    args.models = (ARMS[args.arm].models if args.models is None else
                   tuple(dict.fromkeys(m.strip() for m in args.models.split(","))))
    if not set(args.models).issubset(MODELS):
        parser.error("Unknown decoder in --models")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Use the same top-level module names as the existing classifier pickles.
    sys.path[:0] = [str(args.mtb_root / "src"), str(args.mtb_root / "scripts" / "phase3"),
                    str(args.mtb_root / "src" / "mtb_eeg" / "_runtime"), str(args.legacy_root)]
    import torch
    import run_ssvep_artifact_eval as runtime

    torch.set_num_threads(4)
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    for subject in args.subjects:
        run_subject(runtime, args, subject, device)


if __name__ == "__main__":
    main()
