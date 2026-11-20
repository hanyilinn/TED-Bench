#!/usr/bin/env python3
"""
EEG Denoising Benchmark v2 -- Multi-Task, Multi-GPU, Fine-Tuned Support.
=========================================================================

6 tasks: mi_bci | openbmi_mi | emotion | sleep | epilepsy | erp
4 GPUs max (cuda:0-3), distributed round-robin across GPU pool.
256 Hz unified sampling, 512-sample (2s) denoiser input.
Supports original + fine-tuned checkpoints, subprocess-based multi-GPU.

Architecture:
  Parent process: parses --task all, distributes across GPUs via subprocess.
  Worker subprocess: runs a single-task benchmark on its assigned GPU.

Usage:
  # Single task, single GPU
  python run_benchmark_v2.py --task mi_bci --gpu 0

  # All tasks, 4 GPUs
  python run_benchmark_v2.py --task all --gpu 0,1,2,3 --protocol A --snr_all

  # Fine-tuned
  python run_benchmark_v2.py --task emotion --gpu 0 --use_finetuned --snr_all

  # Smoke test
  python run_benchmark_v2.py --task mi_bci --gpu 0 --smoke_test

  # Specific noise types
  python run_benchmark_v2.py --task mi_bci --gpu 0 --noise_types EOG EMG --snr_all
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------
_PROJ_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_PROJ_ROOT))

# ---------------------------------------------------------------------------
# Task Registry
# ---------------------------------------------------------------------------
TASK_REGISTRY: Dict[str, dict] = {
    "mi_bci": {
        "loader_module": "tasks.mi_bci.loader",
        "loader_class": "BCIC2aLoader",
        "classifiers": ["CSP_LDA", "EEGNetRef", "DeepConvNet", "FBCNet"],
        "native_sfreq": 250,
        "n_channels": 22,
        "n_classes": 4,
        "n_timepoints": 1024,
        "split_method": "loso_splits_256hz_trials",
        "cv": "loso",
        "channel_names": [
            "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1",
            "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4",
            "P1", "Pz", "P2", "POz",
        ],
    },
    "openbmi_mi": {
        "loader_module": "tasks.openbmi_mi.loader",
        "loader_class": "OpenBMIMILoader",
        "classifiers": ["CSP_LDA", "EEGNetRef", "DeepConvNet", "FBCNet"],
        "native_sfreq": 1000,
        "n_channels": 62,
        "n_classes": 2,
        "n_timepoints": 1024,
        "split_method": "subject_kfold_splits",
        "cv": "kfold",
        "channel_names": [
            "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2",
            "FC6", "T7", "C3", "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2",
            "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz",
            "O2", "PO10", "FC3", "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz",
            "CP4", "P1", "P2", "POz", "FT9", "FTT9h", "TTP7h", "TP7", "TPP9h",
            "FT10", "FTT10h", "TPP8h", "TP8", "TPP10h", "F9", "F10", "AF7",
            "AF3", "AF4", "AF8", "PO3", "PO4",
        ],
    },
    "emotion": {
        "loader_module": "tasks.emotion.loader",
        "loader_class": "DEAPLoader",
        "classifiers": ["EEGNetRef", "DeepConvNet", "Conformer",
                        "TSception", "LGGNet"],
        "native_sfreq": 128,
        "n_channels": 32,
        "n_classes": 2,
        "cv": "loso",
    },
    "sleep": {
        "loader_module": "tasks.sleep.loader",
        "loader_class": "SleepEDFxLoader",
        "classifiers": ["EEGNetRef", "DeepConvNet", "Conformer"],
        "native_sfreq": 100,
        "n_channels": 2,
        "n_classes": 5,
        "n_timepoints": 7680,   # 30s @ 256 Hz (AASM standard)
        "max_train_windows": 5000,
        "max_test_windows": 1000,
        "cv": "kfold",
    },
    "epilepsy": {
        "loader_module": "tasks.epilepsy.loader",
        "loader_class": "CHBMITLoader",
        "classifiers": ["EEGNetRef", "DeepConvNet", "FBCNet"],
        "native_sfreq": 256,
        "n_channels": 18,
        "n_classes": 2,
        "cv": "kfold",
    },
    "erp": {
        "loader_module": "tasks.erp.loader",
        "loader_class": "ERPBciLoader",
        "classifiers": ["EEGNetRef", "DeepConvNet", "Conformer"],
        "native_sfreq": 2048,
        "n_channels": 40,
        "n_classes": 2,
        "cv": "loso",
    },
}

# Default denoisers for "all" shortcut. The six fastest single-channel
# architectures (measured forward time on the benchmark GPU). The very slow
# models (GCTNet, DuoCL, NovelCNN, ComplexCNN, CT_DCENet) are excluded
# because per-fold runtime grows ~linearly with denoiser count and the full
# 11-model matrix made the benchmark take many weeks on this hardware.
# EEGIFNet bundles the INet+MNet sub-networks.
DEFAULT_DENOISERS = [
    "FCNN", "SimpleCNN", "ResCNN", "EEGDnet",
    "EEGDiR", "EEGIFNet",
]

# Default noise types
DEFAULT_NOISE_TYPES = ["EOG", "EMG", "ECG", "motion"]

# Default 11 SNR levels: -5 to +5 dB
DEFAULT_SNR_LEVELS = [round(x, 1) for x in np.linspace(-5.0, 5.0, 11)]


# ==============================================================================
# Argument Parsing
# ==============================================================================

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EEG Denoising Benchmark v2 — Multi-Task, Multi-GPU",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # --- Task ---
    parser.add_argument(
        "--task", type=str, nargs="+", default=["mi_bci"],
        choices=[
            "mi_bci", "openbmi_mi", "emotion", "sleep", "epilepsy", "erp", "all"
        ],
        help="Tasks to run. Use 'all' for all 6. (default: mi_bci)",
    )

    # --- Protocol ---
    parser.add_argument(
        "--protocol", type=str, default="A",
        choices=["A"],
        help="Leakage-safe fixed-classifier evaluation protocol",
    )

    # --- Classifiers ---
    parser.add_argument(
        "--classifier", type=str, nargs="+", default=["all"],
        help="Classifiers. 'all' = task defaults. "
             "(default: all)",
    )

    # --- Noise ---
    parser.add_argument(
        "--noise_types", type=str, nargs="+",
        default=DEFAULT_NOISE_TYPES,
        help=f"Noise types (default: {' '.join(DEFAULT_NOISE_TYPES)})",
    )

    # --- Denoisers ---
    parser.add_argument(
        "--denoisers", type=str, nargs="+", default=["all"],
        help="Denoisers. 'all' = all with checkpoints. "
             "(default: all)",
    )

    # --- SNR ---
    parser.add_argument(
        "--snr", type=float, nargs="+", default=[0.0],
        help="SNR levels in dB. (default: 0)",
    )
    parser.add_argument(
        "--snr_all", action="store_true",
        help=f"Use all 11 SNR levels: {DEFAULT_SNR_LEVELS}",
    )

    # --- Fine-tuned ---
    parser.add_argument(
        "--use_finetuned", action="store_true",
        help="Use fine-tuned denoiser checkpoints from "
             "denoisers/checkpoints_finetuned/{task}/",
    )

    # --- GPU ---
    parser.add_argument(
        "--gpu", type=str, default="0",
        help="GPU(s): '0' or '0,1,2,3' (default: 0)",
    )

    # --- Output ---
    parser.add_argument(
        "--save_dir", type=str, default="./results",
        help="Results save directory (default: ./results)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--run_id", type=str, default=None,
        help="Optional unique run identifier (generated by default)",
    )

    # --- Smoke test ---
    parser.add_argument(
        "--smoke_test", action="store_true",
        help="Minimal smoke test: 1 subject, 1 SNR, 1 denoiser, 1 classifier",
    )

    # --- Internal flags ---
    parser.add_argument(
        "--no_parallel", action="store_true",
        help=argparse.SUPPRESS,  # hidden: prevents recursive subprocess forking
    )
    parser.add_argument(
        "--_single_task_mode", type=str, default=None,
        help=argparse.SUPPRESS,  # hidden: single-task worker: task_name
    )

    args = parser.parse_args(argv)
    return args


# ==============================================================================
# Single-Task Runner  (Worker Mode)
# ==============================================================================

def run_single_task(
    task: str,
    device: str,
    args: argparse.Namespace,
) -> int:
    """
    Run a complete benchmark for a single task on an assigned GPU.

    Called directly in single-GPU mode, or inside a subprocess in multi-GPU mode.
    Returns 0 on success, 1 on failure.
    """
    cfg = TASK_REGISTRY[task]
    run_started_at = datetime.now().isoformat()

    if args.use_finetuned:
        raise ValueError(
            "--use_finetuned is disabled because existing task-global "
            "checkpoints leak test subjects. Use fold-specific checkpoints."
        )

    # ---------- Resolve classifiers ----------
    if args.classifier == ["all"]:
        classifiers = list(cfg["classifiers"])
    else:
        invalid = [c for c in args.classifier if c not in cfg["classifiers"]]
        if invalid:
            raise ValueError(f"Unsupported classifiers for {task}: {invalid}")
        classifiers = list(args.classifier)

    # ---------- Resolve SNR ----------
    snr_levels = DEFAULT_SNR_LEVELS if args.snr_all else sorted(args.snr)

    # ---------- Resolve noise types ----------
    from utils.noise_injector_v2 import NoiseInjectorV2
    injector = NoiseInjectorV2(
        sfreq=256, seed=args.seed, artifact_partition="test",
        channel_names=cfg.get("channel_names"),
    )
    available_noise = injector.available_noise_types
    noise_types = [n for n in args.noise_types if n in available_noise]
    if len(noise_types) < len(args.noise_types):
        missing = sorted(set(args.noise_types) - set(noise_types))
        raise ValueError(f"Noise types unavailable in test partition: {missing}")

    # ---------- Resolve denoisers ----------
    if args.use_finetuned:
        from denoisers.inference_finetuned import list_ft_denoisers
        ft_available = list_ft_denoisers(task)
        if args.denoisers == ["all"]:
            denoiser_names = [
                d for d in DEFAULT_DENOISERS
                if d in ft_available and
                   all(n in ft_available[d] for n in noise_types)
            ]
            if not denoiser_names:
                # Fallback: any finetuned denoiser with any noise
                denoiser_names = sorted(ft_available.keys())
        else:
            denoiser_names = [d for d in args.denoisers if d in ft_available]
        if not denoiser_names:
            raise ValueError(f"No fine-tuned denoisers available for {task}")

    if not args.use_finetuned:
        from denoisers.inference import list_available_denoisers
        avail = list_available_denoisers()
        if args.denoisers == ["all"]:
            denoiser_names = [
                d for d in DEFAULT_DENOISERS
                if d in avail and
                   all(n in avail[d] for n in noise_types)
            ]
            if not denoiser_names:
                denoiser_names = sorted(avail.keys())
        else:
            denoiser_names = [d for d in args.denoisers if d in avail]
            if not denoiser_names:
                raise ValueError(f"Denoiser checkpoints not found: {args.denoisers}")

    # ---------- Smoke test overrides ----------
    if args.smoke_test:
        print(f"\n[{task}] *** SMOKE TEST MODE ***")
        denoiser_names = denoiser_names[:1]
        snr_levels = [0.0]
        classifiers = classifiers[:1]
        noise_types = noise_types[:1]

    # ---------- Print configuration ----------
    ft_label = "finetuned" if args.use_finetuned else "base"
    print(f"\n{'='*70}")
    print(f" TASK: {task}  |  Device: {device}  |  Checkpoint: {ft_label}")
    print(f" Protocol: {args.protocol}")
    print(f" Classifiers: {classifiers}")
    print(f" Denoisers: {denoiser_names}")
    print(f" Noise types: {noise_types}")
    print(f" SNR levels: {snr_levels}")
    print(f" CV: {cfg['cv']}  |  n_channels: {cfg['n_channels']}  "
          f"|  n_classes: {cfg['n_classes']}")
    print(f" Start: {datetime.now().isoformat()}")
    print(f"{'='*70}")

    # ---------- Import task loader ----------
    loader_mod = __import__(cfg["loader_module"], fromlist=[cfg["loader_class"]])
    LoaderClass = getattr(loader_mod, cfg["loader_class"])

    # DEAPLoader needs a label_mode arg
    if task == "emotion":
        # The "label_mode" can also be controlled; use default "valence"
        loader = LoaderClass()
    elif task == "openbmi_mi" and args.smoke_test:
        # A five-subject subset exercises one complete group-held-out fold
        # without parsing all 108 large MATLAB files during a smoke test.
        loader = LoaderClass(subjects=range(1, 6))
    else:
        loader = LoaderClass()

    # ---------- Seed everything ----------
    import torch
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ---------- Build classifier kwargs map ----------
    epochs = 2 if args.smoke_test else 100
    clf_kwargs_map = {
        "CSP_LDA": {"sfreq": 256},
        "EEGNetRef": {"C1": 125, "epochs": epochs, "lr": 1e-3,
                      "batch_size": 128},
        "DeepConvNet": {"epochs": epochs, "lr": 1e-3, "batch_size": 128},
        "FBCNet": {"epochs": epochs, "lr": 1e-3, "batch_size": 64,
                   "sfreq": 256},
        "Conformer": {"epochs": epochs, "lr": 1e-3, "batch_size": 32},
        "TSception": {"epochs": epochs, "lr": 1e-3,
                      "sampling_rate": 256, "batch_size": 128},
        "LGGNet": {"epochs": epochs, "lr": 1e-3,
                   "sampling_rate": 256, "batch_size": 128},
    }

    # ---------- Resolve protocols ----------
    protocols_to_run = ["A"]

    # ---------- Generate save directory ----------
    run_id = args.run_id or f"{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}"
    save_base = Path(args.save_dir) / task / run_id
    save_base.mkdir(parents=True, exist_ok=True)

    # ---------- Import protocol runners ----------
    from protocols.experiment_v2 import run_protocol_a_v2

    # ---------- Run ----------
    all_ok = True
    for clf_name in classifiers:
        clf_kwargs = clf_kwargs_map.get(clf_name, {}).copy()
        clf_kwargs["n_channels"] = cfg["n_channels"]
        clf_kwargs["n_timepoints"] = cfg.get("n_timepoints", 512)  # 2s or 30s @256Hz
        clf_kwargs["n_classes"] = cfg["n_classes"]
        clf_kwargs["device"] = device

        for protocol in protocols_to_run:
            print(f"\n{'#'*60}")
            print(f"# [{task}] Protocol {protocol} / {clf_name} "
                  f"({ft_label})")
            print(f"{'#'*60}")

            try:
                results = run_protocol_a_v2(
                    task_loader=loader,
                    noise_injector=injector,
                    denoiser_names=denoiser_names,
                    noise_types=noise_types,
                    snr_levels=snr_levels,
                    classifier_name=clf_name,
                    classifier_kwargs=clf_kwargs,
                    task_name=task,
                    cv=cfg["cv"],
                    use_finetuned=args.use_finetuned,
                    device=device,
                    save_dir=save_base,
                    split_method=cfg.get("split_method"),
                    sfreq=256,
                    seed=args.seed,
                    max_folds=1 if args.smoke_test else None,
                    max_train_windows=(
                        512 if args.smoke_test
                        else cfg.get("max_train_windows", 20000)
                    ),
                    max_test_windows=(
                        128 if args.smoke_test
                        else cfg.get("max_test_windows", 5000)
                    ),
                    run_id=run_id,
                )
                if results["status"] not in {"complete", "complete_with_warnings"}:
                    all_ok = False
                if results["failures"]:
                    all_ok = False

            except Exception:
                print(f"[{task}] ERROR in Protocol {protocol} / {clf_name}:")
                traceback.print_exc()
                all_ok = False

    # ---------- Summary ----------
    end_time = datetime.now().isoformat()
    status = "OK" if all_ok else "ERRORS"
    print(f"\n{'='*70}")
    print(f" [{task}] Complete — {status} at {end_time}")
    print(f" Results: {save_base}")
    print(f"{'='*70}")

    # Also write a small run-meta JSON for tracking
    meta = {
        "task": task,
        "device": device,
        "use_finetuned": args.use_finetuned,
        "protocol": args.protocol,
        "classifiers": classifiers,
        "denoisers": denoiser_names,
        "noise_types": noise_types,
        "snr_levels": snr_levels,
        "smoke_test": args.smoke_test,
        "seed": args.seed,
        "run_id": run_id,
        "start_time": run_started_at,
        "end_time": end_time,
        "status": status,
    }
    meta_path = save_base / "_run_meta.json"
    temporary_meta = meta_path.with_suffix(".json.tmp")
    with open(temporary_meta, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(temporary_meta, meta_path)
    print(f" Run metadata saved to: {meta_path}")

    return 0 if all_ok else 1


# ==============================================================================
# Multi-GPU Scheduler  (Parent Mode)
# ==============================================================================

def schedule_tasks(args: argparse.Namespace) -> List[Tuple[str, str]]:
    """
    Distribute tasks across GPUs round-robin.

    Returns: [(task_name, device_str), ...]
    """
    all_tasks = list(TASK_REGISTRY.keys()) if args.task == ["all"] else args.task
    gpu_ids = args.gpu

    assignments = []
    for i, task in enumerate(all_tasks):
        gpu_idx = gpu_ids[i % len(gpu_ids)]
        device = f"cuda:{gpu_idx}"
        assignments.append((task, device))

    return assignments


def launch_workers(args: argparse.Namespace):
    """
    Launch subprocess per (task, device) assignment.

    Each subprocess runs this script with --_single_task_mode <task>
    and --gpu <gpu_id> --no_parallel.
    """
    assignments = schedule_tasks(args)
    used_gpus = sorted(set(a[1] for a in assignments))

    print(f"{'='*70}")
    print(f" EEG Denoising Benchmark v2 — Multi-Task / Multi-GPU Launcher")
    print(f"{'='*70}")
    print(f" Tasks:       {[a[0] for a in assignments]}")
    print(f" GPUs used:   {used_gpus}")
    print(f" Fine-tuned:  {args.use_finetuned}")
    print(f" Protocol:    {args.protocol}")
    print(f" Smoke test:  {args.smoke_test}")
    print(f" Start:       {datetime.now().isoformat()}")
    print(f"{'='*70}")

    # Build common base command
    base_cmd = [sys.executable, __file__]

    processes: List[Tuple[str, str, subprocess.Popen]] = []

    for task, device in assignments:
        gpu_id = device.split(":")[-1]

        cmd = base_cmd + [
            "--_single_task_mode", task,
            "--gpu", gpu_id,
            "--no_parallel",
            "--protocol", args.protocol,
            "--save_dir", str(Path(args.save_dir).resolve()),
            "--seed", str(args.seed),
        ]
        if args.run_id:
            cmd += ["--run_id", f"{args.run_id}_{task}"]

        # Classifiers
        cmd += ["--classifier"] + args.classifier

        # Noise types
        cmd += ["--noise_types"] + args.noise_types

        # Denoisers
        cmd += ["--denoisers"] + args.denoisers

        # SNR
        if args.snr_all:
            cmd.append("--snr_all")
        else:
            cmd += ["--snr"] + [str(s) for s in args.snr]

        # Fine-tuned
        if args.use_finetuned:
            cmd.append("--use_finetuned")

        # Smoke test
        if args.smoke_test:
            cmd.append("--smoke_test")

        print(f"\n  [{task}] Launching on {device} ...")
        p = subprocess.Popen(cmd, stdout=sys.stdout, stderr=sys.stderr)
        processes.append((task, device, p))

    print(f"\n  Waiting for {len(processes)} workers to complete ...\n")

    exit_codes = []
    for task, device, p in processes:
        rc = p.wait()
        exit_codes.append((task, device, rc))
        status = "OK" if rc == 0 else f"FAIL (exit={rc})"
        print(f"  [{task}] {device} -> {status}")

    all_ok = all(rc == 0 for _, _, rc in exit_codes)
    print(f"\n{'='*70}")
    print(f" All workers finished at {datetime.now().isoformat()}")
    print(f" Overall status: {'SUCCESS' if all_ok else 'FAILURES PRESENT'}")
    print(f"{'='*70}")

    return 0 if all_ok else 1


# ==============================================================================
# Main Entry Point
# ==============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)

    # Parse GPU list
    args.gpu = [int(g.strip()) for g in args.gpu.split(",")]

    # --- Worker mode: single-task, single-GPU ---
    if args._single_task_mode is not None:
        task = args._single_task_mode
        device = f"cuda:{args.gpu[0]}"
        return run_single_task(task, device, args)

    # --- Multi-task / Multi-GPU: parent mode ---
    all_tasks = (
        list(TASK_REGISTRY.keys()) if args.task == ["all"] else args.task
    )

    # If only 1 GPU or single task requested, run inline (no subprocess).
    if len(args.gpu) == 1 or len(all_tasks) == 1:
        gpu_id = args.gpu[0]
        device = f"cuda:{gpu_id}"
        # Pin CUDA_VISIBLE_DEVICES for this process
        # NOTE: Do NOT set CUDA_VISIBLE_DEVICES here — device string already
        # specifies the exact GPU. Setting CUDA_VISIBLE_DEVICES would remap
        # GPU numbering, making cuda:{gpu_id} invalid and causing deferred
        # "CUDA error: invalid device ordinal" failures.
        exit_code = 0
        for task in all_tasks:
            rc = run_single_task(task, device, args)
            if rc != 0:
                exit_code = 1
        return exit_code

    # Multiple GPUs + multiple tasks -> fork subprocesses
    return launch_workers(args)


if __name__ == "__main__":
    sys.exit(main())
