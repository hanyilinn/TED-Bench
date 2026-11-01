"""
Evaluation Protocols for Task-Oriented EEG Denoising Benchmark.

Protocol A: Fixed Classifier
  - Train classifier on CLEAN data only
  - Test on: clean, noisy, denoised (by each model)
  - Measures: how much classifier performance is preserved/recovered
  - Advantage: isolates denoising as a preprocessing step
  - Key metric: CGR (Clean Gap Recovery)

Protocol B: Retrained Classifier
  - Train separate classifiers on clean, noisy, and each denoised variant
  - Test within each condition
  - Measures: best achievable performance with denoising in the training loop
  - Advantage: reflects realistic deployment scenario (no clean data at test time)

Both protocols use:
  - Leave-One-Subject-Out (LOSO) cross-validation
  - All SNR levels per noise type
  - Signal metrics + Task metrics + Utility metrics
"""
import os
import sys
import json
import time
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
from collections import defaultdict

_PROJ_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJ_ROOT))

from classifiers.models import get_classifier, CSP_LDA, EEGNet, ShallowConvNet
from evaluation.metrics import (
    compute_all_signal_metrics,
    compute_task_metrics,
    compute_utility_metrics,
    compute_subject_wise_metrics,
)
from utils.noise_injector_v2 import (NoiseInjectorV2, standardize_per_channel,
                                         restore_amplitude)
from utils.noise_injector import NoiseInjector, DEFAULT_SNR_LEVELS  # V1 (legacy)


# ==============================================================================
# Protocol A — Fixed Classifier
# ==============================================================================

def run_protocol_a(
    task_loader,          # BCIC2aLoader or similar
    noise_injector: NoiseInjector,
    denoiser_names: List[str],
    noise_types: List[str],
    snr_levels: List[float],
    classifier_name: str,
    classifier_kwargs: dict = None,
    loso: bool = True,
    device: str = "cuda",
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Protocol A: Fixed Classifier Evaluation.

    For each LOSO fold:
      1. Train classifier on clean training data
      2. Inject noise to test data at each SNR level
      3. Apply each denoiser
      4. Evaluate signal + task metrics on: clean, noisy, denoised

    Returns full results dictionary.
    """
    if classifier_kwargs is None:
        classifier_kwargs = {}

    results = {
        "protocol": "A",
        "classifier": classifier_name,
        "denoisers": denoiser_names,
        "noise_types": noise_types,
        "snr_levels": [float(s) for s in snr_levels],
        "timestamp": datetime.now().isoformat(),
        "folds": {},
        "summary": {},
    }

    # LOSO iterator (instantiate once)
    subjects = task_loader.list_subjects()
    fold_names = subjects if loso else ["all"]
    loso_iter = task_loader.loso_splits() if loso else None

    for fold_idx, fold_name in enumerate(fold_names):
        print(f"\n{'='*60}")
        print(f" Fold {fold_name} ({fold_idx + 1}/{len(fold_names)})")
        print(f"{'='*60}")

        if loso:
            train_subs, test_sub, X_train, y_train, X_test, y_test = next(loso_iter)
        else:
            X, y, sids = task_loader.load_all()
            # Simple 80/20 split by subject
            unique_s, n_s = np.unique(sids, return_counts=False)
            np.random.shuffle(unique_s)
            train_mask = np.isin(sids, unique_s[:int(0.8 * len(unique_s))])
            test_mask = ~train_mask
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]

        print(f"  Train: {X_train.shape[0]} trials, Test: {X_test.shape[0]} trials")

        # --- Preprocess: bandpass filter clean EEG (matching V2 injector) ---
        # V2 injector applies 1-45 Hz bandpass to clean EEG before adding noise.
        # We apply the same preprocessing to training data for consistency.
        from utils.noise_injector_v2 import NoiseInjectorV2 as _V2
        _v2_ref = _V2(sfreq=250, seed=0)
        # Preprocess both train and clean test (V2 injector handles noisy test internally)
        X_train_proc = np.array([_v2_ref._preprocess_eeg(X_train[t])
                                  for t in range(X_train.shape[0])])
        X_test_proc = np.array([_v2_ref._preprocess_eeg(X_test[t])
                                 for t in range(X_test.shape[0])])

        # --- Train classifier on preprocessed clean data ---
        print(f"  Training {classifier_name} on clean data...")
        t0 = time.time()

        kwargs = _merge_classifier_kwargs(classifier_name, classifier_kwargs,
                                          X_train_proc.shape[1], X_train_proc.shape[2],
                                          len(np.unique(y_train)))

        clf = get_classifier(classifier_name, **kwargs)
        _safe_fit(clf, X_train_proc, y_train)
        print(f"  Training done in {time.time() - t0:.1f}s")

        # --- Evaluate on clean test data (upper bound) ---
        print(f"  Evaluating on CLEAN test data...")
        y_pred_clean = clf.predict(X_test_proc)
        try:
            y_proba_clean = clf.predict_proba(X_test_proc)
        except Exception:
            y_proba_clean = None
        metrics_clean = compute_task_metrics(y_test, y_pred_clean, y_proba_clean)
        print(f"    Clean accuracy: {metrics_clean['accuracy']:.4f}")

        # --- Per noise type → per SNR → per denoiser ---
        fold_results = {
            "test_subject": fold_name,
            "clean": {"task_metrics": metrics_clean},
            "conditions": {},
        }

        for noise_type in noise_types:
            if noise_type not in noise_injector.available_noise_types:
                print(f"  Skipping {noise_type} (not available)")
                continue

            for snr_db in snr_levels:
                cond_key = f"{noise_type}_{snr_db:.1f}dB"

                # Inject noise via V2 (V2 internally preprocesses test data; use raw X_test)
                result = noise_injector.inject_dB(
                    X_test, noise_type, snr_db=[snr_db]
                )
                noisy = result["noisy"]
                clean_aligned = result["clean"]

                # Evaluate noisy baseline (lower bound)
                y_pred_noisy = clf.predict(noisy)
                try:
                    y_proba_noisy = clf.predict_proba(noisy)
                except Exception:
                    y_proba_noisy = None
                metrics_noisy = compute_task_metrics(y_test, y_pred_noisy, y_proba_noisy)
                sig_metrics_noisy = compute_all_signal_metrics(noisy, noisy, clean_aligned)

                cond_result = {
                    "snr_db": float(snr_db),
                    "noise_type": noise_type,
                    "noisy": {
                        "task_metrics": metrics_noisy,
                        "signal_metrics": sig_metrics_noisy,
                    },
                    "denoisers": {},
                }

                # Apply each denoiser
                for model_name in denoiser_names:
                    print(f"    [{noise_type} {snr_db:+.0f}dB] {model_name}...", end=" ")
                    t_den = time.time()

                    try:
                        from denoisers.inference import denoise_multichannel, _MODEL_META, _resample_to_model_length
                        import torch

                        # Per-channel standardization for denoiser compatibility
                        noisy_std, std_vals = standardize_per_channel(noisy)
                        noisy_t = torch.from_numpy(noisy_std).float()
                        dev = torch.device(device if torch.cuda.is_available() else "cpu")
                        denoised_std_t = denoise_multichannel(noisy_t, model_name, noise_type, dev)
                        denoised_std = denoised_std_t.numpy()
                        # Restore original amplitude
                        denoised = restore_amplitude(denoised_std, std_vals)

                        # Use clean_aligned directly (denoiser output is same length as input)
                        clean_metric_ref = clean_aligned

                        # Task metrics
                        y_pred_den = clf.predict(denoised)
                        try:
                            y_proba_den = clf.predict_proba(denoised)
                        except Exception:
                            y_proba_den = None
                        task_metrics = compute_task_metrics(y_test, y_pred_den, y_proba_den)

                        # Signal metrics (use resampled clean ref for fair comparison)
                        sig_metrics = compute_all_signal_metrics(
                            noisy, denoised, clean_metric_ref
                        )

                        # Utility metrics
                        util = compute_utility_metrics(
                            metrics_clean, metrics_noisy, task_metrics
                        )

                        cond_result["denoisers"][model_name] = {
                            "task_metrics": task_metrics,
                            "signal_metrics": sig_metrics,
                            "utility_metrics": util,
                        }
                        print(f"Acc={task_metrics['accuracy']:.4f} ({time.time() - t_den:.1f}s)")
                    except Exception as e:
                        print(f"FAILED: {e}")
                        cond_result["denoisers"][model_name] = {"error": str(e)}

                fold_results["conditions"][cond_key] = cond_result

                # --- Summary line for this condition ---
                best_acc = max(
                    (d.get("task_metrics", {}).get("accuracy", 0)
                     for d in cond_result["denoisers"].values()),
                    default=0
                )
                print(f"    Summary: Noisy={metrics_noisy['accuracy']:.4f}, "
                      f"Best denoised={best_acc:.4f}, "
                      f"Clean={metrics_clean['accuracy']:.4f}")

        results["folds"][fold_name] = fold_results

    # --- Compute summary statistics across folds ---
    results["summary"] = _compute_summary(results)
    print(f"\n{'='*60}")
    print(f" Protocol A Summary")
    print(f"{'='*60}")
    _print_summary(results["summary"])

    # --- Save results ---
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fname = save_dir / f"protocol_A_{classifier_name}_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(fname, "w") as f:
            json.dump(results, f, indent=2, default=_json_serialize)
        print(f"\nResults saved to: {fname}")

    return results


# ==============================================================================
# Protocol B — Retrained Classifier
# ==============================================================================

def run_protocol_b(
    task_loader,
    noise_injector: NoiseInjector,
    denoiser_names: List[str],
    noise_types: List[str],
    snr_levels: List[float],
    classifier_name: str,
    classifier_kwargs: dict = None,
    loso: bool = True,
    device: str = "cuda",
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Protocol B: Retrained Classifier Evaluation.

    For each LOSO fold:
      1. Train classifier on CLEAN data → test on clean → UPPER BOUND
      2. Train classifier on NOISY data (per noise type × SNR) → test on noisy → LOWER BOUND
      3. Train classifier on DENOISED data (per noise type × SNR × denoiser)
         → test on denoised → DENOISED PERFORMANCE

    Measures best achievable performance when denoising is part of the training pipeline.
    """
    if classifier_kwargs is None:
        classifier_kwargs = {}

    results = {
        "protocol": "B",
        "classifier": classifier_name,
        "denoisers": denoiser_names,
        "noise_types": noise_types,
        "snr_levels": [float(s) for s in snr_levels],
        "timestamp": datetime.now().isoformat(),
        "folds": {},
        "summary": {},
    }

    subjects = task_loader.list_subjects()
    fold_names = subjects if loso else ["all"]
    loso_iter = task_loader.loso_splits() if loso else None

    for fold_idx, fold_name in enumerate(fold_names):
        print(f"\n{'='*60}")
        print(f" Fold {fold_name} ({fold_idx + 1}/{len(fold_names)})")
        print(f"{'='*60}")

        if loso:
            train_subs, test_sub, X_train, y_train, X_test, y_test = next(loso_iter)
        else:
            X, y, sids = task_loader.load_all()
            unique_s = np.unique(sids)
            np.random.shuffle(unique_s)
            train_mask = np.isin(sids, unique_s[:int(0.8 * len(unique_s))])
            test_mask = ~train_mask
            X_train, y_train = X[train_mask], y[train_mask]
            X_test, y_test = X[test_mask], y[test_mask]
            test_sub = "all"
            train_subs = unique_s[train_mask].tolist() if len(unique_s[train_mask]) <= 10 else [f"{len(unique_s[train_mask])} subjects"]

        print(f"  Train: {X_train.shape[0]} trials ({len(train_subs)} subjects)")
        print(f"  Test:  {X_test.shape[0]} trials (subject {test_sub})")

        kwargs_base = _merge_classifier_kwargs(
            classifier_name, classifier_kwargs,
            X_train.shape[1], X_train.shape[2],
            len(np.unique(y_train))
        )

        fold_results = {"test_subject": fold_name, "conditions": {}}

        # --- Clean baseline (same for all conditions) ---
        print("  Training on CLEAN...")
        clf_clean = get_classifier(classifier_name, **kwargs_base)
        _safe_fit(clf_clean, X_train, y_train)
        y_pred_clean = clf_clean.predict(X_test)
        try:
            yp_clean = clf_clean.predict_proba(X_test)
        except Exception:
            yp_clean = None
        metrics_clean = compute_task_metrics(y_test, y_pred_clean, yp_clean)
        fold_results["clean"] = {"task_metrics": metrics_clean}
        print(f"    Clean accuracy: {metrics_clean['accuracy']:.4f}")

        # --- Per condition ---
        for noise_type in noise_types:
            if noise_type not in noise_injector.available_noise_types:
                continue

            for snr_db in snr_levels:
                cond_key = f"{noise_type}_{snr_db:.1f}dB"

                # --- Noisy baseline: train on noisy, test on noisy ---
                result_train = noise_injector.inject_dB(
                    X_train, noise_type, snr_db=[snr_db]
                )
                result_test = noise_injector.inject_dB(
                    X_test, noise_type, snr_db=[snr_db]
                )

                X_train_noisy = result_train["noisy"]
                X_test_noisy = result_test["noisy"]

                print(f"    [{cond_key}] Noisy baseline...", end=" ")
                clf_noisy = get_classifier(classifier_name, **kwargs_base)
                _safe_fit(clf_noisy, X_train_noisy, y_train)
                y_pred_noisy = clf_noisy.predict(X_test_noisy)
                try:
                    yp_noisy = clf_noisy.predict_proba(X_test_noisy)
                except Exception:
                    yp_noisy = None
                metrics_noisy = compute_task_metrics(y_test, y_pred_noisy, yp_noisy)
                print(f"Acc={metrics_noisy['accuracy']:.4f}")

                cond_result = {
                    "snr_db": float(snr_db),
                    "noise_type": noise_type,
                    "noisy": {"task_metrics": metrics_noisy},
                    "denoisers": {},
                }

                # --- Denoised: train + test on denoised ---
                for model_name in denoiser_names:
                    print(f"      {model_name}...", end=" ")
                    try:
                        from denoisers.inference import denoise_multichannel
                        import torch

                        dev = torch.device(device if torch.cuda.is_available() else "cpu")

                        # Per-channel standardization for denoiser compatibility
                        X_train_std, std_train = standardize_per_channel(X_train_noisy)
                        noisy_train_t = torch.from_numpy(X_train_std).float()
                        denoised_train_std = denoise_multichannel(
                            noisy_train_t, model_name, noise_type, dev
                        ).numpy()
                        denoised_train = restore_amplitude(denoised_train_std, std_train)

                        # Same for test data
                        X_test_std, std_test = standardize_per_channel(X_test_noisy)
                        noisy_test_t = torch.from_numpy(X_test_std).float()
                        denoised_test_std = denoise_multichannel(
                            noisy_test_t, model_name, noise_type, dev
                        ).numpy()
                        denoised_test = restore_amplitude(denoised_test_std, std_test)

                        # Train on denoised, test on denoised
                        clf_den = get_classifier(classifier_name, **kwargs_base)
                        _safe_fit(clf_den, denoised_train, y_train)
                        y_pred_den = clf_den.predict(denoised_test)
                        try:
                            yp_den = clf_den.predict_proba(denoised_test)
                        except Exception:
                            yp_den = None
                        task_metrics = compute_task_metrics(y_test, y_pred_den, yp_den)

                        # Utility
                        util = compute_utility_metrics(
                            metrics_clean, metrics_noisy, task_metrics
                        )

                        cond_result["denoisers"][model_name] = {
                            "task_metrics": task_metrics,
                            "utility_metrics": util,
                        }
                        print(f"Acc={task_metrics['accuracy']:.4f}")
                    except Exception as e:
                        print(f"FAILED: {e}")
                        cond_result["denoisers"][model_name] = {"error": str(e)}

                fold_results["conditions"][cond_key] = cond_result

                best_acc = max(
                    (d.get("task_metrics", {}).get("accuracy", 0)
                     for d in cond_result["denoisers"].values()),
                    default=0
                )
                print(f"    Summary [{cond_key}]: Clean={metrics_clean['accuracy']:.4f}, "
                      f"Noisy={metrics_noisy['accuracy']:.4f}, "
                      f"Best={best_acc:.4f}")

        results["folds"][fold_name] = fold_results

    results["summary"] = _compute_summary(results)
    print(f"\n{'='*60}")
    print(f" Protocol B Summary")
    print(f"{'='*60}")
    _print_summary(results["summary"])

    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        fname = save_dir / f"protocol_B_{classifier_name}_{datetime.now():%Y%m%d_%H%M%S}.json"
        with open(fname, "w") as f:
            json.dump(results, f, indent=2, default=_json_serialize)
        print(f"\nResults saved to: {fname}")

    return results


# ==============================================================================
# Helpers
# ==============================================================================

def _standardize_trials(X: np.ndarray) -> np.ndarray:
    """Match the per-trial global-std normalization applied by NoiseInjector.inject().

    Each trial is divided by its own global standard deviation (across all channels
    and timepoints). This ensures training data and noisy/denoised test data share
    the same amplitude normalization, preventing a distribution shift confound.
    """
    X_out = np.zeros_like(X)
    for t in range(X.shape[0]):
        std_val = np.std(X[t])
        if std_val > 1e-10:
            X_out[t] = X[t] / std_val
        else:
            X_out[t] = X[t]
    return X_out


def _safe_fit(clf, X, y, verbose=False):
    """Call clf.fit() with or without verbose kwarg."""
    try:
        clf.fit(X, y, verbose=verbose)
    except TypeError:
        clf.fit(X, y)


def _merge_classifier_kwargs(name: str, user_kwargs: dict,
                             n_ch: int, n_t: int, n_cls: int) -> dict:
    """Merge user kwargs with data-aware defaults."""
    defaults = {"n_channels": n_ch, "n_timepoints": n_t, "n_classes": n_cls}
    defaults.update(user_kwargs)
    return defaults


def _compute_summary(results: dict) -> dict:
    """Compute cross-fold summary statistics."""
    summary = {}

    # Collect per-condition metrics across folds
    for metric_type in ["accuracy", "macro_f1", "kappa"]:
        # For clean
        clean_vals = []
        for fold_name, fold_data in results.get("folds", {}).items():
            clean_vals.append(fold_data.get("clean", {}).get("task_metrics", {}).get(metric_type, np.nan))
        if clean_vals:
            summary[f"clean_{metric_type}"] = {
                "mean": float(np.nanmean(clean_vals)),
                "std": float(np.nanstd(clean_vals)),
            }

        # Per condition: noisy vs best denoised
        for cond_key in _collect_condition_keys(results):
            noisy_vals = []
            best_den_vals = []
            for fold_data in results.get("folds", {}).values():
                cond = fold_data.get("conditions", {}).get(cond_key, {})
                noisy_vals.append(
                    cond.get("noisy", {}).get("task_metrics", {}).get(metric_type, np.nan)
                )
                # Best across denoisers
                best = np.nan
                for d_name, d_data in cond.get("denoisers", {}).items():
                    val = d_data.get("task_metrics", {}).get(metric_type, np.nan)
                    if not np.isnan(val) and (np.isnan(best) or val > best):
                        best = val
                best_den_vals.append(best)

            if noisy_vals:
                summary[f"{cond_key}_noisy_{metric_type}"] = {
                    "mean": float(np.nanmean(noisy_vals)),
                    "std": float(np.nanstd(noisy_vals)),
                }
            if best_den_vals:
                summary[f"{cond_key}_best_denoised_{metric_type}"] = {
                    "mean": float(np.nanmean(best_den_vals)),
                    "std": float(np.nanstd(best_den_vals)),
                }

    return summary


def _collect_condition_keys(results: dict) -> List[str]:
    """Collect all unique condition keys across folds."""
    keys = set()
    for fold_data in results.get("folds", {}).values():
        for k in fold_data.get("conditions", {}).keys():
            keys.add(k)
    return sorted(keys)


def _print_summary(summary: dict):
    """Pretty-print summary statistics for all conditions (not just clean)."""
    for k in sorted(summary.keys()):
        v = summary[k]
        if isinstance(v, dict) and "mean" in v:
            print(f"  {k}: {v['mean']:.4f} ± {v['std']:.4f}")


def _json_serialize(obj):
    """Handle numpy types in JSON serialization."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)
