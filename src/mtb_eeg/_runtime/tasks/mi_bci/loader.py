"""
BCI Competition IV-2a (Motor Imagery) Data Loader.

Dataset: 9 subjects, 22 EEG channels, 250 Hz, 4-class MI
  - Classes: left hand (1), right hand (2), feet (3), tongue (4)
  - Each subject: 288 training + 288 evaluation trials
  - Each trial: 4 seconds (1000 samples at 250 Hz)

Provides:
  - Subject-wise loading
  - Leave-one-subject-out splits
  - Standard preprocessing (bandpass filtering, trial extraction)
"""
from mtb_eeg.config import paths
import os
import numpy as np


CHANNEL_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
import scipy.io as sio
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator
from collections import namedtuple
import warnings

from mtb_eeg._runtime.utils.loader_cache import memoize_method

_PROJ_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = paths().data_root / "bcic_iv_2a"

EEGTrial = namedtuple("EEGTrial", ["data", "label", "subject_id", "trial_id", "session"])


class BCIC2aLoader:
    """
    Loader for BCI Competition IV-2a dataset.

    Usage:
        loader = BCIC2aLoader()
        subjects = loader.list_subjects()  # ['A01', ..., 'A09']

        # Load a single subject
        X, y = loader.load_subject("A01", session="both")
        # X: [n_trials, 22, 1000], y: [n_trials] (0-3)

        # Leave-one-subject-out split
        for train_subs, test_sub in loader.loso_splits():
            ...
    """

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = Path(data_dir) if data_dir else _DATA_DIR
        if not self.data_dir.exists():
            raise FileNotFoundError(f"BCIC 2a data not found at {self.data_dir}")
        self._validate()

    @property
    def channel_names(self):
        return list(CHANNEL_NAMES)

    def _validate(self):
        """Check that all expected files exist."""
        for subj in self.list_subjects():
            subj_dir = self.data_dir / subj
            if not (subj_dir / "training.mat").exists():
                warnings.warn(f"Missing training.mat for {subj}")
            if not (subj_dir / "evaluation.mat").exists():
                warnings.warn(f"Missing evaluation.mat for {subj}")

    @staticmethod
    def list_subjects() -> List[str]:
        """Return sorted list of subject IDs."""
        subjects = sorted(
            [d.name for d in _DATA_DIR.iterdir()
             if d.is_dir() and d.name.startswith("A")]
        )
        return subjects

    def load_subject(self, subject_id: str,
                     session: str = "both") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load data for a single subject.

        Args:
            subject_id: e.g., "A01"
            session: "train", "eval", or "both"

        Returns:
            X: [n_trials, n_channels, n_timepoints] — EEG data
            y: [n_trials] — labels (0-indexed: 0=left, 1=right, 2=feet, 3=tongue)
        """
        subj_dir = self.data_dir / subject_id
        X_list, y_list = [], []

        sessions_to_load = []
        if session in ("train", "both"):
            sessions_to_load.append("training")
        if session in ("eval", "both"):
            sessions_to_load.append("evaluation")

        for sess in sessions_to_load:
            mat_path = subj_dir / f"{sess}.mat"
            mat_data = sio.loadmat(str(mat_path))
            eeg = mat_data["EEG_data"]  # [channels, time, trials]
            labels = mat_data["label"]  # [trials, 1]

            # Transpose from [ch, time, trials] → [trials, ch, time]
            X_sess = np.transpose(eeg, (2, 0, 1)).astype(np.float32)
            y_sess = labels.squeeze(-1).astype(np.int64) - 1  # 0-indexed

            X_list.append(X_sess)
            y_list.append(y_sess)

        X = np.concatenate(X_list, axis=0) if len(X_list) > 1 else X_list[0]
        y = np.concatenate(y_list, axis=0) if len(y_list) > 1 else y_list[0]

        return X, y

    def load_all(self, session: str = "both") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load all subjects' data.

        Returns:
            X: [n_trials_total, n_channels, n_timepoints]
            y: [n_trials_total]
            subject_ids: [n_trials_total] — subject index per trial
        """
        X_list, y_list, s_list = [], [], []
        for i, subj in enumerate(self.list_subjects()):
            X_subj, y_subj = self.load_subject(subj, session)
            X_list.append(X_subj)
            y_list.append(y_subj)
            s_list.append(np.full(len(y_subj), i, dtype=np.int64))

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        subject_ids = np.concatenate(s_list, axis=0)

        return X, y, subject_ids

    def loso_splits(self, session: str = "both") -> Iterator[
        Tuple[List[str], str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]:
        """
        Leave-One-Subject-Out cross-validation iterator.

        Yields:
            (train_subjects, test_subject,
             X_train, y_train, X_test, y_test)
        """
        all_subjects = self.list_subjects()
        for test_subj in all_subjects:
            train_subjs = [s for s in all_subjects if s != test_subj]

            # Load test subject
            X_test, y_test = self.load_subject(test_subj, session)

            # Load all training subjects
            X_train_list, y_train_list = [], []
            for s in train_subjs:
                X_s, y_s = self.load_subject(s, session)
                X_train_list.append(X_s)
                y_train_list.append(y_s)

            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)

            yield train_subjs, test_subj, X_train, y_train, X_test, y_test

    def load_single_session_loso(self) -> Iterator[
        Tuple[List[str], str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]:
        """
        LOSO where training is on TRAINING session only,
        testing is on EVALUATION session (standard BCI Competition protocol).
        """
        all_subjects = self.list_subjects()
        for test_subj in all_subjects:
            train_subjs = [s for s in all_subjects if s != test_subj]

            # Train on training session only
            X_train_list, y_train_list = [], []
            for s in train_subjs:
                X_s, y_s = self.load_subject(s, session="train")
                X_train_list.append(X_s)
                y_train_list.append(y_s)

            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)

            # Test on evaluation session
            X_test, y_test = self.load_subject(test_subj, session="eval")

            yield train_subjs, test_subj, X_train, y_train, X_test, y_test

    def load_subject_256hz(self, subject_id: str, session: str = "both") -> Tuple[np.ndarray, np.ndarray]:
        """
        Load data at 256 Hz, segmented into 2-second windows (512 samples).

        Each 4-second trial → 2 non-overlapping windows at 256 Hz.
        Labels are replicated per window.
        """
        from utils.resample import resample_to_256, segment_into_windows
        X_raw, y_raw = self.load_subject(subject_id, session)
        X_256 = resample_to_256(X_raw, orig_sfreq=250)
        # 1024 samples → 2 windows of 512
        X_windows = segment_into_windows(X_256, window_samples=512, stride=512)
        y_windows = np.repeat(y_raw, X_windows.shape[0] // len(y_raw))
        return X_windows, y_windows

    @memoize_method()
    def load_subject_256hz_trials(
        self, subject_id: str, session: str = "both"
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return complete 4-second trials at 256 Hz.

        The downstream classifier must see the complete motor-imagery trial.
        Denoisers operate on the two 512-sample chunks inside the protocol;
        splitting here would incorrectly treat the two halves as independent
        labelled observations. Deterministic, so cached per (subject, session).
        """
        from utils.resample import resample_to_256

        X_raw, y = self.load_subject(subject_id, session)
        X_256 = resample_to_256(X_raw, orig_sfreq=250)
        return X_256.astype(np.float32), y.astype(np.int64)

    def load_all_256hz(self, session: str = "both") -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load all subjects at 256 Hz, windowed."""
        X_list, y_list, s_list = [], [], []
        for i, subj in enumerate(self.list_subjects()):
            X_s, y_s = self.load_subject_256hz(subj, session)
            X_list.append(X_s)
            y_list.append(y_s)
            s_list.append(np.full(len(y_s), i, dtype=np.int64))
        return (np.concatenate(X_list, axis=0),
                np.concatenate(y_list, axis=0),
                np.concatenate(s_list, axis=0))

    def loso_splits_256hz(self, session: str = "both"):
        """LOSO splits at 256 Hz, windowed."""
        all_subjects = self.list_subjects()
        for test_subj in all_subjects:
            train_subjs = [s for s in all_subjects if s != test_subj]
            X_test, y_test = self.load_subject_256hz(test_subj, session)
            X_train_list, y_train_list = [], []
            for s in train_subjs:
                X_s, y_s = self.load_subject_256hz(s, session)
                X_train_list.append(X_s)
                y_train_list.append(y_s)
            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)
            yield train_subjs, test_subj, X_train, y_train, X_test, y_test

    def loso_splits_256hz_trials(self, session: str = "both"):
        """LOSO splits with complete 1024-sample trials at 256 Hz."""
        all_subjects = self.list_subjects()
        for test_subj in all_subjects:
            train_subjs = [s for s in all_subjects if s != test_subj]
            X_test, y_test = self.load_subject_256hz_trials(
                test_subj, session
            )
            X_train_list, y_train_list = [], []
            for subject in train_subjs:
                X_subject, y_subject = self.load_subject_256hz_trials(
                    subject, session
                )
                X_train_list.append(X_subject)
                y_train_list.append(y_subject)
            yield (
                train_subjs,
                test_subj,
                np.concatenate(X_train_list),
                np.concatenate(y_train_list),
                X_test,
                y_test,
            )

    def get_info(self) -> Dict:
        """Return dataset metadata."""
        subjects = self.list_subjects()
        X_sample, y_sample = self.load_subject(subjects[0])
        return {
            "name": "BCI Competition IV-2a",
            "n_subjects": len(subjects),
            "n_channels": X_sample.shape[1],
            "n_timepoints": X_sample.shape[2],
            "sampling_rate": 250,
            "trial_duration_s": X_sample.shape[2] / 250,
            "n_classes": len(np.unique(y_sample)),
            "classes": ["left_hand", "right_hand", "feet", "tongue"],
            "trials_per_subject": X_sample.shape[0],
        }


if __name__ == "__main__":
    loader = BCIC2aLoader()
    info = loader.get_info()
    print("Dataset info:")
    for k, v in info.items():
        print(f"  {k}: {v}")

    # Quick load test
    X, y = loader.load_subject("A01")
    print(f"\nA01: X={X.shape}, y={y.shape}, classes={np.unique(y)}")

    # LOSO test
    print("\nLOSO splits:")
    for train_subs, test_sub, X_tr, y_tr, X_te, y_te in loader.loso_splits():
        print(f"  Train: {len(train_subs)} subjects, {X_tr.shape[0]} trials")
        print(f"  Test:  {test_sub}, {X_te.shape[0]} trials")
        break
