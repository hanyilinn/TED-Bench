#!/usr/bin/env python3
"""Motor-imagery EEG-denoising benchmark with three downstream protocols."""
import argparse
from datetime import datetime
from pathlib import Path

from run_benchmark_v2 import (
    DEFAULT_DENOISERS,
    DEFAULT_NOISE_TYPES,
    DEFAULT_SNR_LEVELS,
    TASK_REGISTRY,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["mi_bci", "openbmi_mi"], default="mi_bci")
    parser.add_argument("--classifier", nargs="+", default=["all"])
    parser.add_argument("--denoisers", nargs="+", default=["all"])
    parser.add_argument("--noise-types", nargs="+", default=DEFAULT_NOISE_TYPES)
    parser.add_argument("--snr", nargs="+", type=float, default=[0.0])
    parser.add_argument("--snr-all", action="store_true")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument(
        "--folds", nargs="+", type=int,
        help="Zero-based folds to run; completed folds resume from the same run id",
    )
    parser.add_argument("--max-train-windows", type=int, default=20000)
    parser.add_argument("--max-test-windows", type=int, default=5000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--run-id")
    parser.add_argument("--save-dir", default="./results_v3")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = TASK_REGISTRY[args.task]
    device = f"cuda:{args.gpu}"
    classifier_names = (
        list(cfg["classifiers"]) if args.classifier == ["all"] else args.classifier
    )
    unsupported = sorted(set(classifier_names) - set(cfg["classifiers"]))
    if unsupported:
        raise ValueError(f"Unsupported classifiers for {args.task}: {unsupported}")

    from denoisers.inference import list_available_denoisers
    available = list_available_denoisers()
    candidates = DEFAULT_DENOISERS if args.denoisers == ["all"] else args.denoisers
    denoiser_names = [
        name for name in candidates
        if name in available
        and all(noise in available[name] for noise in args.noise_types)
    ]
    if not denoiser_names:
        raise ValueError("No requested denoiser has all requested artifact checkpoints")

    loader_module = __import__(cfg["loader_module"], fromlist=[cfg["loader_class"]])
    Loader = getattr(loader_module, cfg["loader_class"])
    loader = (
        Loader(subjects=range(1, 6))
        if args.task == "openbmi_mi" and args.smoke_test else Loader()
    )

    from utils.noise_injector_v2 import NoiseInjectorV2
    common = {
        "sfreq": 256,
        "seed": args.seed,
        "channel_names": loader.channel_names,
    }
    train_injector = NoiseInjectorV2(artifact_partition="train", **common)
    test_injector = NoiseInjectorV2(artifact_partition="test", **common)
    missing = sorted(set(args.noise_types) - set(test_injector.available_noise_types))
    if missing:
        raise ValueError(f"Missing artifact sources: {missing}")

    snr_levels = DEFAULT_SNR_LEVELS if args.snr_all else sorted(args.snr)
    epochs = 2 if args.smoke_test else args.epochs
    kwargs = {
        "CSP_LDA": {"sfreq": 256},
        "EEGNetRef": {"C1": 128, "epochs": epochs, "lr": 1e-3,
                      "batch_size": 128, "patience": args.patience},
        "DeepConvNet": {"epochs": epochs, "lr": 1e-3,
                        "batch_size": 128, "patience": args.patience},
        "FBCNet": {"epochs": epochs, "lr": 1e-3, "batch_size": 64,
                   "sfreq": 256, "patience": args.patience},
    }
    if args.smoke_test:
        classifier_names = classifier_names[:1]
        denoiser_names = denoiser_names[:1]
        noise_types = args.noise_types[:1]
        snr_levels = [0.0]
        max_folds, max_train, max_test = 1, 128, 32
    else:
        noise_types = args.noise_types
        max_folds = args.max_folds
        max_train, max_test = args.max_train_windows, args.max_test_windows

    run_id = args.run_id or f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir = Path(args.save_dir) / args.task / run_id
    from protocols.experiment_v3 import run_protocols_v3
    results = run_protocols_v3(
        task_loader=loader,
        test_injector=test_injector,
        train_injector=train_injector,
        denoiser_names=denoiser_names,
        noise_types=noise_types,
        snr_levels=snr_levels,
        classifier_names=classifier_names,
        classifier_kwargs=kwargs,
        task_name=args.task,
        device=device,
        save_dir=save_dir,
        split_method=cfg["split_method"],
        cv=cfg["cv"],
        seed=args.seed,
        max_folds=max_folds,
        max_train_windows=max_train,
        max_test_windows=max_test,
        fold_indices=args.folds,
    )
    print(f"v3 status={results['status']} results={save_dir}")


if __name__ == "__main__":
    main()
