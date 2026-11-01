"""
DEAP Emotion Recognition Data Loader.

Dataset: 32 subjects, 40 channels (32 EEG + 8 peripheral), 128 Hz
  - Each subject: 40 trials, each 63s (3s baseline + 60s trial) = 8064 samples @ 128 Hz
  - Labels: [valence, arousal, dominance, liking] per trial, each 1–9 continuous
  - Only the 32 EEG channels (first 32) are kept; the 8 peripheral channels are discarded.

Pipeline:
  1. Strip 3s baseline → keep samples [384:] (60s × 128 Hz = 7680 samples)
  2. Resample 128 Hz → 256 Hz via utils.resample.resample_to_256  (→ 15360 samples)
  3. Segment into 2s windows (512 samples @ 256 Hz) with 50% overlap (stride 256)
     → ~59 windows per trial
  4. Binarize valence or arousal labels: < 5 → 0 (low), >= 5 → 1 (high)

Provides:
  - Subject-wise loading
  - Leave-One-Subject-Out (32-fold) splits
  - Smoke test in __main__
"""

import os
import sys
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator

# Ensure the project root is on sys.path so we can import from utils/
_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from utils.loader_cache import memoize_method
from utils.resample import resample_to_256, segment_into_windows, TARGET_SFREQ, DENOISER_WINDOW

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DATA_DIR = _PROJ_ROOT / "data" / "emotion" / "DEAP" / "data_preprocessed_python"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
N_SUBJECTS = 32
N_TRIALS_PER_SUBJECT = 40
N_EEG_CHANNELS = 32           # first 32 of 40 channels are EEG
N_TOTAL_CHANNELS = 40
ORIG_SFREQ = 128              # Hz
BASELINE_S = 3.0              # baseline duration in seconds
TRIAL_S = 60.0                # trial duration in seconds
BASELINE_SAMPLES = int(BASELINE_S * ORIG_SFREQ)      # 384 samples
WINDOW_SAMPLES = DENOISER_WINDOW                     # 512 samples = 2s @ 256 Hz
WINDOW_STRIDE = WINDOW_SAMPLES // 2                  # 50% overlap
BINARY_THRESHOLD = 5.0
LABEL_NAMES = ["valence", "arousal", "dominance", "liking"]


def _binarize(labels: np.ndarray, threshold: float) -> np.ndarray:
    """
    Convert continuous emotion ratings to binary labels.

    Args:
        labels: float array, any shape, values typically in [1, 9]
        threshold: split point (default 5.0) — < threshold → 0, >= threshold → 1

    Returns:
        Binary int64 array, same shape.
    """
    return (labels >= threshold).astype(np.int64)


def _compute_n_windows(n_samples_256hz: int,
                       window_samples: int = WINDOW_SAMPLES,
                       stride: int = WINDOW_STRIDE) -> int:
    """Return how many windows a trial yields after segmentation."""
    if n_samples_256hz < window_samples:
        return 0
    return (n_samples_256hz - window_samples) // stride + 1


# ---------------------------------------------------------------------------
# DEAP Loader
# ---------------------------------------------------------------------------

class DEAPLoader:
    """
    Loader for the DEAP emotion EEG dataset.

    Usage::

        loader = DEAPLoader(target_label="valence")
        subjects = loader.list_subjects()          # ['s01', …, 's32']

        # Single subject
        X, y = loader.load_subject("s01")
        # X: [n_windows, 32, 512]   y: [n_windows]  (0/1)

        # All subjects
        X_all, y_all, subj_ids = loader.load_all()

        # Leave-One-Subject-Out
        for train_subs, test_sub, X_tr, y_tr, X_te, y_te in loader.loso_splits():
            ...

    Parameters
    ----------
    data_dir : Path or None
        Directory containing s01.dat … s32.dat.  Defaults to the canonical
        location inside this project.
    target_label : str
        Which emotion dimension to predict: ``"valence"`` (default) or
        ``"arousal"``.
    threshold : float
        Binarization threshold (default 5.0): < threshold → 0, >= threshold → 1.
    segment : bool
        Whether to segment trials into 2s windows (default True).
    window_samples : int
        Window length in samples (default 512 = 2s @ 256 Hz).
    stride : int
        Stride between windows (default 256 = 50 % overlap).
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        target_label: str = "valence",
        threshold: float = BINARY_THRESHOLD,
        segment: bool = True,
        window_samples: int = WINDOW_SAMPLES,
        stride: int = WINDOW_STRIDE,
    ):
        if target_label not in LABEL_NAMES:
            raise ValueError(
                f"target_label must be one of {LABEL_NAMES}, got '{target_label}'"
            )
        self.target_label = target_label
        self._label_idx = LABEL_NAMES.index(target_label)
        self.threshold = float(threshold)
        self.segment = segment
        self.window_samples = int(window_samples)
        self.stride = int(stride)

        self.data_dir = Path(data_dir) if data_dir else _DATA_DIR
        if not self.data_dir.exists():
            raise FileNotFoundError(f"DEAP data not found at {self.data_dir}")
        self._validate()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Check that all 32 subject files exist."""
        missing = []
        for sid in self.list_subjects():
            if not (self.data_dir / f"{sid}.dat").exists():
                missing.append(sid)
        if missing:
            raise FileNotFoundError(
                f"Missing DEAP subject files: {missing}"
            )

    @staticmethod
    def list_subjects() -> List[str]:
        """Return sorted list of subject IDs: ``['s01', 's02', …, 's32']``."""
        return [f"s{i:02d}" for i in range(1, N_SUBJECTS + 1)]

    def _load_raw(self, subject_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load raw .dat pickle for a single subject.

        Returns
        -------
        eeg : (40, 32, 7680) float32  — 60s EEG data (baseline stripped)
        labels : (40,) float32  — continuous label for `self.target_label`
        """
        filepath = self.data_dir / f"{subject_id}.dat"
        with open(filepath, "rb") as f:
            raw = pickle.load(f, encoding="latin1")

        data = raw["data"].astype(np.float32)     # (40, 40, 8064)
        labels = raw["labels"].astype(np.float32)  # (40, 4)

        # Keep only EEG channels (first 32) and discard baseline (first 3 s)
        eeg = data[:, :N_EEG_CHANNELS, BASELINE_SAMPLES:]   # (40, 32, 7680)

        # Extract the target emotion dimension
        target_labels = labels[:, self._label_idx]           # (40,)

        return eeg, target_labels

    def _preprocess(
        self, eeg: np.ndarray, labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample → binarize → segment (if enabled).

        Parameters
        ----------
        eeg : (n_trials, 32, 7680) float32  @ 128 Hz
        labels : (n_trials,) float32  continuous

        Returns
        -------
        X : (n_windows, 32, window_samples) float32
        y : (n_windows,) int64  — binary
        """
        n_trials = eeg.shape[0]

        # Step 1: Resample 128 Hz → 256 Hz
        # 7680 samples @ 128 Hz → 15360 samples @ 256 Hz
        eeg_256 = resample_to_256(eeg, ORIG_SFREQ)  # (n_trials, 32, 15360)

        # Step 2: Binarize labels
        y_bin = _binarize(labels, self.threshold)    # (n_trials,)

        # Step 3: Segment into 2s windows (if requested)
        if self.segment and eeg_256.shape[-1] > self.window_samples:
            X = segment_into_windows(
                eeg_256,
                window_samples=self.window_samples,
                stride=self.stride,
            )  # → (n_windows, 32, window_samples)

            # Compute windows per trial
            n_win_per_trial = _compute_n_windows(
                eeg_256.shape[-1],
                self.window_samples,
                self.stride,
            )
            # Repeat labels per window
            y = np.repeat(y_bin, n_win_per_trial)
        else:
            # No segmentation — ensure fixed length
            X = eeg_256.astype(np.float32)
            if X.shape[-1] < self.window_samples:
                pad_w = self.window_samples - X.shape[-1]
                X = np.pad(X, ((0, 0), (0, 0), (0, pad_w)), mode="edge")
            elif X.shape[-1] > self.window_samples:
                X = X[..., : self.window_samples]
            y = y_bin.astype(np.int64)

        return X.astype(np.float32), y.astype(np.int64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @memoize_method()
    def load_subject(
        self, subject_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess a single subject.

        Deterministic given (target_label, threshold, window, stride) set at
        construction, so the result is cached per subject. This removes the
        32-fold × n-classifier redundant re-read of every DEAP ``.dat``.

        Parameters
        ----------
        subject_id : str
            e.g. ``"s01"`` … ``"s32"``

        Returns
        -------
        X : (n_windows, 32, 512) float32
        y : (n_windows,) int64  — 0/1 binary label
        """
        eeg, labels = self._load_raw(subject_id)
        return self._preprocess(eeg, labels)

    def load_all(
        self
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and preprocess all 32 subjects.

        Returns
        -------
        X : (total_windows, 32, 512) float32
        y : (total_windows,) int64
        subject_ids : (total_windows,) int64  — 0-indexed subject index per window
        """
        X_list, y_list, s_list = [], [], []
        for i, subj in enumerate(self.list_subjects()):
            X_subj, y_subj = self.load_subject(subj)
            X_list.append(X_subj)
            y_list.append(y_subj)
            s_list.append(np.full(len(y_subj), i, dtype=np.int64))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        subject_ids = np.concatenate(s_list, axis=0)

        return X, y, subject_ids

    def loso_splits(
        self
    ) -> Iterator[Tuple[List[str], str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """
        Leave-One-Subject-Out (32-fold) cross-validation iterator.

        Yields
        ------
        (train_subjects, test_subject, X_train, y_train, X_test, y_test)
        """
        all_subjects = self.list_subjects()
        for test_subj in all_subjects:
            train_subjs = [s for s in all_subjects if s != test_subj]

            # Load test subject
            X_test, y_test = self.load_subject(test_subj)

            # Load all training subjects
            X_train_list, y_train_list = [], []
            for s in train_subjs:
                X_s, y_s = self.load_subject(s)
                X_train_list.append(X_s)
                y_train_list.append(y_s)

            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)

            yield train_subjs, test_subj, X_train, y_train, X_test, y_test

    def get_info(self) -> Dict:
        """Return dataset metadata dictionary."""
        subjects = self.list_subjects()

        # Load one subject to compute derived numbers
        eeg_raw, labels_raw = self._load_raw(subjects[0])

        n_trials = eeg_raw.shape[0]
        n_samples_raw = eeg_raw.shape[-1]
        n_samples_256hz = int(n_samples_raw * TARGET_SFREQ / ORIG_SFREQ)
        n_win = _compute_n_windows(n_samples_256hz, self.window_samples, self.stride)

        # Quick pass over all labels to get overall stats
        all_cont_labels = []
        for subj in self.list_subjects():
            _, lbl = self._load_raw(subj)
            all_cont_labels.append(lbl)
        all_cont_labels = np.concatenate(all_cont_labels, axis=0)
        all_bin_labels = _binarize(all_cont_labels, self.threshold)

        unique_bin, counts_bin = np.unique(all_bin_labels, return_counts=True)
        class_dist = dict(zip(unique_bin.tolist(), counts_bin.tolist()))

        return {
            "name": "DEAP (Emotion EEG)",
            "target_label": self.target_label,
            "threshold": self.threshold,
            "n_subjects": len(subjects),
            "n_trials_per_subject": n_trials,
            "n_total_trials": len(subjects) * n_trials,
            "n_channels": N_EEG_CHANNELS,
            "n_peripheral_channels_discarded": N_TOTAL_CHANNELS - N_EEG_CHANNELS,
            "orig_sampling_rate": ORIG_SFREQ,
            "target_sampling_rate": TARGET_SFREQ,
            "baseline_s": BASELINE_S,
            "trial_duration_s": TRIAL_S,
            "trial_samples_orig": n_samples_raw,
            "trial_samples_256hz": n_samples_256hz,
            "window_duration_s": self.window_samples / TARGET_SFREQ,
            "window_samples": self.window_samples,
            "stride": self.stride,
            "n_windows_per_trial": n_win,
            "n_windows_total": len(subjects) * n_trials * n_win,
            "n_classes": 2,
            "classes": [f"low_{self.target_label}", f"high_{self.target_label}"],
            "class_distribution": class_dist,
            "label_range": (float(all_cont_labels.min()), float(all_cont_labels.max())),
            "segmentation_enabled": self.segment,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("DEAP Emotion Loader — Smoke Test")
    print("=" * 70)

    # --- Valence ---
    print("\n[1/4] Initializing loader (valence)...")
    loader_val = DEAPLoader(target_label="valence")
    info = loader_val.get_info()
    print("Dataset info:")
    for k, v in info.items():
        print(f"  {k:35s}  {v}")

    # --- Arousal ---
    print("\n[2/4] Initializing loader (arousal)...")
    loader_aro = DEAPLoader(target_label="arousal")
    info_aro = loader_aro.get_info()
    print(f"  target_label: {info_aro['target_label']}")
    print(f"  class_distribution: {info_aro['class_distribution']}")

    # --- Single subject ---
    print("\n[3/4] Loading subject s01 (valence)...")
    X, y = loader_val.load_subject("s01")
    print(f"  X shape: {X.shape}  dtype: {X.dtype}")
    print(f"  y shape: {y.shape}  dtype: {y.dtype}")
    print(f"  y unique / counts: {np.unique(y, return_counts=True)}")
    print(f"  X value range: [{X.min():.3f}, {X.max():.3f}]")

    # --- LOSO smoke ---
    print("\n[4/4] LOSO split (first fold only)...")
    for train_subs, test_sub, X_tr, y_tr, X_te, y_te in loader_val.loso_splits():
        print(f"  Train subjects: {len(train_subs)}  ({train_subs[0]}…{train_subs[-1]})")
        print(f"  Test subject:   {test_sub}")
        print(f"  X_train: {X_tr.shape},  y_train: {y_tr.shape},  class 0/1: {np.bincount(y_tr)}")
        print(f"  X_test:  {X_te.shape},  y_test:  {y_te.shape},  class 0/1: {np.bincount(y_te)}")
        break

    # --- Load all ---
    print("\n[Bonus] load_all()...")
    X_all, y_all, subj_ids = loader_val.load_all()
    print(f"  X_all: {X_all.shape}")
    print(f"  y_all: {y_all.shape}")
    print(f"  subj_ids: {subj_ids.shape}, unique subjects: {np.unique(subj_ids)}")

    print("\n" + "=" * 70)
    print("Smoke test passed.")
    print("=" * 70)
