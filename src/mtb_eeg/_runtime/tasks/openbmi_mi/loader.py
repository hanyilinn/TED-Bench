"""OpenBMI motor-imagery loader with subject-independent splits.

Only the labelled offline-training phase is used. Both recording sessions for
a participant remain in the same side of every split, preventing subject and
session leakage. The online-test phase is intentionally excluded because its
MI trials do not have ground-truth labels.
"""

from mtb_eeg.config import paths
from pathlib import Path
from typing import Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from mtb_eeg._runtime.utils.loader_cache import memoize_method


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = paths().data_root / "openbmi" / "raw"
_N_SUBJECTS = 54
_SESSIONS = (1, 2)
_ORIGINAL_SFREQ = 1000
_TARGET_SFREQ = 256
_N_CHANNELS = 62
_N_TIMEPOINTS = 1024
CHANNEL_NAMES = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2",
    "FC6", "T7", "C3", "Cz", "C4", "T8", "TP9", "CP5", "CP1", "CP2",
    "CP6", "TP10", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz",
    "O2", "PO10", "FC3", "FC4", "C5", "C1", "C2", "C6", "CP3", "CPz",
    "CP4", "P1", "P2", "POz", "FT9", "FTT9h", "TTP7h", "TP7", "TPP9h",
    "FT10", "FTT10h", "TPP8h", "TP8", "TPP10h", "F9", "F10", "AF7",
    "AF3", "AF4", "AF8", "PO3", "PO4",
]


class OpenBMIMILoader:
    """Load OpenBMI left/right-hand MI trials from both recording sessions."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        subjects: Optional[Iterable[int]] = None,
        seed: int = 42,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else _DATA_DIR
        numbers = list(range(1, _N_SUBJECTS + 1)) if subjects is None else list(subjects)
        if not numbers or len(set(numbers)) != len(numbers):
            raise ValueError("subjects must contain unique subject numbers")
        if any(number < 1 or number > _N_SUBJECTS for number in numbers):
            raise ValueError("OpenBMI subject numbers must be in [1, 54]")
        self._subjects = [f"S{number:02d}" for number in sorted(numbers)]
        self.seed = int(seed)
        self._validate_files()

    @property
    def channel_names(self):
        return list(CHANNEL_NAMES)

    @staticmethod
    def _subject_number(subject_id: str) -> int:
        try:
            number = int(subject_id.lstrip("Ss"))
        except (AttributeError, ValueError) as error:
            raise ValueError(f"Invalid OpenBMI subject id: {subject_id!r}") from error
        if number < 1 or number > _N_SUBJECTS:
            raise ValueError(f"Invalid OpenBMI subject id: {subject_id!r}")
        return number

    def _file_path(self, subject_id: str, session: int) -> Path:
        subject = self._subject_number(subject_id)
        return (
            self.data_dir
            / f"session{session}"
            / f"s{subject}"
            / f"sess{session:02d}_subj{subject:02d}_EEG_MI.mat"
        )

    def _validate_files(self) -> None:
        missing = [
            path
            for subject_id in self._subjects
            for session in _SESSIONS
            if not (path := self._file_path(subject_id, session)).is_file()
        ]
        if missing:
            preview = ", ".join(str(path) for path in missing[:3])
            raise FileNotFoundError(
                f"Missing {len(missing)} OpenBMI MI file(s); first: {preview}"
            )

    def list_subjects(self) -> List[str]:
        return list(self._subjects)

    def _load_session(self, subject_id: str, session: int) -> Tuple[np.ndarray, np.ndarray]:
        path = self._file_path(subject_id, session)
        payload = loadmat(
            str(path),
            variable_names=["EEG_MI_train"],
            squeeze_me=True,
            struct_as_record=False,
        )
        if "EEG_MI_train" not in payload:
            raise ValueError(f"EEG_MI_train is absent from {path}")
        training = payload["EEG_MI_train"]
        epochs = np.asarray(training.smt)
        labels = np.asarray(training.y_dec).reshape(-1)

        if epochs.ndim != 3 or epochs.shape[0] != 4000 or epochs.shape[2] != _N_CHANNELS:
            raise ValueError(
                f"Unexpected smt shape in {path}: {epochs.shape}; "
                "expected [4000, trials, 62]"
            )
        if epochs.shape[1] != labels.size:
            raise ValueError(
                f"Trial/label mismatch in {path}: {epochs.shape[1]} != {labels.size}"
            )
        if not set(np.unique(labels).tolist()).issubset({1, 2}):
            raise ValueError(f"Unexpected MI labels in {path}: {np.unique(labels)}")

        # MATLAB layout is [time, trial, channel]. Keep complete four-second
        # trials, matching the BCIC-IV-2a benchmark contract.
        X = np.transpose(epochs, (1, 2, 0)).astype(np.float32, copy=False)
        y = labels.astype(np.int64, copy=False) - 1
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite EEG samples in {path}")
        return X, y

    @memoize_method()
    def load_subject_256hz_trials(self, subject_id: str) -> Tuple[np.ndarray, np.ndarray]:
        """Return both offline sessions as [trials, 62, 1024]."""
        sessions_X, sessions_y = zip(
            *(self._load_session(subject_id, session) for session in _SESSIONS)
        )
        X = np.concatenate(sessions_X, axis=0)
        y = np.concatenate(sessions_y, axis=0)

        # 1000 -> 256 Hz is exactly 32/125. scipy performs the same polyphase
        # operation over all trial/channel rows without a Python loop.
        X_256 = resample_poly(
            X.astype(np.float64, copy=False),
            up=32,
            down=125,
            axis=-1,
        ).astype(np.float32)
        if X_256.shape[1:] != (_N_CHANNELS, _N_TIMEPOINTS):
            raise ValueError(f"Unexpected resampled OpenBMI shape: {X_256.shape}")
        return X_256, y

    def _combine_subjects(self, subject_ids: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        loaded = [self.load_subject_256hz_trials(subject_id) for subject_id in subject_ids]
        return (
            np.concatenate([item[0] for item in loaded], axis=0),
            np.concatenate([item[1] for item in loaded], axis=0),
        )

    def subject_kfold_splits(self, n_folds: int = 5) -> Iterator[tuple]:
        """Yield deterministic group folds with both sessions held together."""
        subjects = np.asarray(self.list_subjects(), dtype=object)
        if n_folds < 2 or n_folds > len(subjects):
            raise ValueError(
                f"n_folds must be between 2 and {len(subjects)}, got {n_folds}"
            )
        shuffled = subjects[np.random.RandomState(self.seed).permutation(len(subjects))]
        test_groups = np.array_split(shuffled, n_folds)

        for fold_index, test_group in enumerate(test_groups):
            test_subjects = test_group.tolist()
            test_set = set(test_subjects)
            train_subjects = [subject for subject in subjects.tolist() if subject not in test_set]
            if set(train_subjects) & test_set:
                raise AssertionError("OpenBMI subject leakage detected")
            X_train, y_train = self._combine_subjects(train_subjects)
            X_test, y_test = self._combine_subjects(test_subjects)
            metadata = {
                "dataset": "OpenBMI",
                "data_doi": "10.5524/100542",
                "phase": "offline_training_only",
                "sessions": list(_SESSIONS),
                "split_seed": self.seed,
                "n_train_subjects": len(train_subjects),
                "n_test_subjects": len(test_subjects),
            }
            yield (
                fold_index,
                train_subjects,
                test_subjects,
                X_train,
                y_train,
                X_test,
                y_test,
                metadata,
            )
