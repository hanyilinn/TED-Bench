"""Canonical raw-waveform loader for the SEED emotion-recognition dataset."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly


CHANNEL_NAMES = [
    "FP1", "FPZ", "FP2", "AF3", "AF4", "F7", "F5", "F3", "F1",
    "FZ", "F2", "F4", "F6", "F8", "FT7", "FC5", "FC3", "FC1",
    "FCZ", "FC2", "FC4", "FC6", "FT8", "T7", "C5", "C3", "C1",
    "CZ", "C2", "C4", "C6", "T8", "TP7", "CP5", "CP3", "CP1",
    "CPZ", "CP2", "CP4", "CP6", "TP8", "P7", "P5", "P3", "P1",
    "PZ", "P2", "P4", "P6", "P8", "PO7", "PO5", "PO3", "POZ",
    "PO4", "PO6", "PO8", "CB1", "O1", "OZ", "O2", "CB2",
]


class SeedEmotionLoader:
    """Load 15-subject SEED sessions as non-overlapping four-second windows.

    SEED preprocessed waveforms are stored in microvolts at 200 Hz.  This
    loader converts them to volts, resamples to 256 Hz, and keeps every window
    addressable by subject, session, trial, and within-trial window index.
    """

    native_sfreq = 200
    target_sfreq = 256
    window_samples = 1024
    unit_scale_to_volts = 1e-6
    channel_names = CHANNEL_NAMES

    def __init__(
        self,
        data_dir: str | Path = "/data2/ch/emotion/data/SEED_EEG/Preprocessed_EEG",
    ) -> None:
        self.data_dir = Path(data_dir)
        self._labels: Optional[np.ndarray] = None

    def list_subjects(self) -> List[str]:
        subjects = []
        for index in range(1, 16):
            if len(list(self.data_dir.glob(f"{index}_*.mat"))) != 3:
                raise FileNotFoundError(
                    f"Expected three SEED sessions for subject {index}: "
                    f"{self.data_dir}"
                )
            subjects.append(f"S{index:02d}")
        return subjects

    def _trial_labels(self) -> np.ndarray:
        if self._labels is None:
            source = self.data_dir / "label.mat"
            raw = np.asarray(loadmat(source)["label"]).reshape(-1)
            if raw.shape != (15,) or set(raw.tolist()) != {-1, 0, 1}:
                raise ValueError(f"Unexpected SEED labels in {source}: {raw}")
            self._labels = (raw + 1).astype(np.int64)
        return self._labels

    def session_files(self, subject: str) -> List[Path]:
        match = re.fullmatch(r"S(\d{2})", subject)
        if match is None or not 1 <= int(match.group(1)) <= 15:
            raise ValueError(f"Invalid SEED subject id: {subject}")
        files = sorted(self.data_dir.glob(f"{int(match.group(1))}_*.mat"))
        if len(files) != 3:
            raise FileNotFoundError(
                f"Expected three sessions for {subject}, found {len(files)}"
            )
        return files

    @staticmethod
    def _trial_keys(mat: Dict[str, np.ndarray]) -> List[str]:
        keyed = []
        for key in mat:
            match = re.search(r"_eeg(\d+)$", key)
            if match:
                keyed.append((int(match.group(1)), key))
        keyed.sort()
        numbers = [number for number, _ in keyed]
        if numbers != list(range(1, 16)):
            raise ValueError(f"Expected eeg1..eeg15, found trial ids {numbers}")
        return [key for _, key in keyed]

    def load_subject_256hz_windows(
        self, subject: str, max_windows_per_trial: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict[str, object]]]:
        if max_windows_per_trial is not None and max_windows_per_trial <= 0:
            raise ValueError("max_windows_per_trial must be positive")
        labels = self._trial_labels()
        arrays, targets, uids, sources = [], [], [], []
        for session_index, source in enumerate(self.session_files(subject), start=1):
            mat = loadmat(source)
            session_windows = 0
            for trial_index, key in enumerate(self._trial_keys(mat), start=1):
                raw = np.asarray(mat[key])
                if raw.ndim != 2 or raw.shape[0] != len(self.channel_names):
                    raise ValueError(
                        f"Unexpected SEED trial shape {raw.shape} in {source}:{key}"
                    )
                # Match LibEER's raw SEED loader: discard the first sample.
                volts = raw[:, 1:].astype(np.float64, copy=False)
                volts *= self.unit_scale_to_volts
                resampled = resample_poly(volts, up=32, down=25, axis=-1)
                n_windows = resampled.shape[-1] // self.window_samples
                if max_windows_per_trial is not None:
                    n_windows = min(n_windows, max_windows_per_trial)
                if n_windows == 0:
                    raise ValueError(f"Trial too short after resampling: {source}:{key}")
                windows = resampled[:, :n_windows * self.window_samples]
                windows = windows.reshape(
                    len(self.channel_names), n_windows, self.window_samples,
                ).transpose(1, 0, 2).astype(np.float32)
                arrays.append(np.ascontiguousarray(windows))
                targets.append(np.full(n_windows, labels[trial_index - 1], np.int64))
                uids.extend(
                    f"seed-emotion:v1:{subject}:session{session_index:02d}:"
                    f"trial{trial_index:02d}:window{window_index:04d}"
                    for window_index in range(n_windows)
                )
                session_windows += n_windows
            sources.append({
                "session": session_index,
                "relative_path": source.name,
                "n_trials": 15,
                "n_windows": session_windows,
            })
        X = np.concatenate(arrays)
        y = np.concatenate(targets)
        uid = np.asarray(uids, dtype="<U96")
        if len(X) != len(y) or len(X) != len(uid) or len(set(uids)) != len(uids):
            raise AssertionError(f"SEED subject identity contract failed: {subject}")
        if not np.isfinite(X).all():
            raise ValueError(f"Non-finite SEED waveform: {subject}")
        return X, y, uid, sources
