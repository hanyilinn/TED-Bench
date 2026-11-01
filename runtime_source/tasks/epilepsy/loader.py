"""
CHB-MIT Scalp EEG Seizure Detection Data Loader.

Dataset: 24 subjects (chb01-chb24), pediatric epilepsy patients
  - 664 .edf files total; 129 contain >=1 seizure
  - 256 Hz, 16-bit, 23 bipolar EEG channels (international 10-20 bipolar montage)
  - Each .edf is an hour-long (or longer) continuous recording
  - 198 total seizure events across the dataset
  - Severe class imbalance: <1% of windows are seizure windows

Seizure annotations are parsed from per-subject summary.txt files downloaded
from PhysioNet v1.0.0.  If missing, the loader auto-downloads them.

Pipeline:
  1. Read EDF with mne.io.read_raw_edf  (native 256 Hz, no resampling needed)
  2. Select the 18 channels shared by every standard-montage recording
  3. Segment into non-overlapping 2 s windows  (512 samples @ 256 Hz)
  4. Label each window: 1 = any seizure overlap, 0 = no seizure overlap

Provides:
  - Subject-wise loading
  - 5-fold subject-wise (stratified by presence of seizures) cross-validation splits
  - Dataset metadata via get_info()
"""

import os
import re
import glob
import warnings
import urllib.request
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator, Set

import mne

from utils.loader_cache import memoize_method

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJ_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _PROJ_ROOT / "data" / "epilepsy" / "chbmit"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SFREQ = 256                         # Hz  -- native, no resampling needed
WINDOW_S = 2.0                      # seconds
WINDOW_SAMPLES = int(SFREQ * WINDOW_S)   # 512 samples
STRIDE_SAMPLES = WINDOW_SAMPLES     # non-overlapping

# Canonical montage shared by the standard CHB-MIT recordings.  The four
# supplementary posterior/temporal derivations present in only some files are
# deliberately excluded: zero-padding them would make subject identity
# trivially detectable and turn missingness into a label-correlated feature.
STANDARD_BIPOLAR_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]

# Recordings outside this shared montage are warned about and skipped/padded.
_SUBJECT_CHANNEL_WARNINGS: Dict[str, List[str]] = {}


# ---------------------------------------------------------------------------
# Summary-file downloading
# ---------------------------------------------------------------------------

def _ensure_summary(subject_id: str, data_dir: Path) -> Path:
    """
    Ensure the ``{subject_id}-summary.txt`` exists; if not, download it.

    Returns the path to the summary file.
    """
    summary_path = data_dir / subject_id / f"{subject_id}-summary.txt"
    if summary_path.exists():
        return summary_path

    url = (f"https://physionet.org/files/chbmit/1.0.0/"
           f"{subject_id}/{subject_id}-summary.txt")
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(3):
        try:
            urllib.request.urlretrieve(url, str(summary_path))
            break
        except Exception:
            if attempt == 2:
                raise RuntimeError(
                    f"Failed to download summary for {subject_id} from {url}"
                )
            import time
            time.sleep(2)

    return summary_path


def _parse_seizure_annotations(
    summary_path: Path,
) -> Dict[str, List[Tuple[float, float]]]:
    """
    Parse ``{subject}-summary.txt`` into a dict mapping EDF filename stem
    (e.g. ``"chb01_03"``) to a list of ``(onset_s, offset_s)`` tuples.

    The summary format (one file per subject)::

        File Name: chb01_01.edf
        ...
        Number of Seizures in File: N
        Seizure Start Time: XXXX seconds
        Seizure End Time: XXXX seconds
        ...
    """
    with open(summary_path) as f:
        text = f.read()

    annotations: Dict[str, List[Tuple[float, float]]] = {}
    current_file: Optional[str] = None
    pending_starts: List[float] = []

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        # Match file name
        fm = re.match(r"File Name:\s+(\S+\.edf)", line)
        if fm:
            current_file = fm.group(1).replace(".edf", "")
            pending_starts = []
            annotations.setdefault(current_file, [])
            continue

        # Match seizure start (handles both "Seizure Start Time:" and
        # "Seizure 1 Start Time:" formats)
        ss_match = re.match(
            r"Seizure(?:\s+\d+)?\s+Start\s+Time:\s+([\d.]+)\s+seconds", line
        )
        if ss_match:
            pending_starts.append(float(ss_match.group(1)))
            continue

        # Match seizure end
        se_match = re.match(
            r"Seizure(?:\s+\d+)?\s+End\s+Time:\s+([\d.]+)\s+seconds", line
        )
        if se_match and pending_starts and current_file is not None:
            onset = pending_starts.pop(0)
            offset = float(se_match.group(1))
            if offset > onset:
                annotations[current_file].append((onset, offset))
            continue

    return annotations


# ---------------------------------------------------------------------------
# Helper -- channel selection
# ---------------------------------------------------------------------------

def _select_bipolar_channels(
    raw: mne.io.BaseRaw, subject_id: str
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract the shared standard bipolar channels from a Raw object.

    Returns ``(data_array, ch_names_selected)`` where ``data_array`` has shape
    ``(n_channels_selected, n_times)``.

    When the raw object has a duplicate ``T8-P8`` channel (suffixed ``-0`` /
    ``-1`` by MNE), the first occurrence is used.

    Every standard-montage CHB-MIT recording contains all 18 derivations, so
    ``available`` is always the full shared montage in practice. The only
    non-standard recordings (chb12_27-29, CS2 reference) contain *none* of
    them and are skipped by the caller. Any future partial-missing recording
    is refused by ``_load_recording`` rather than zero-padded.
    """
    raw_ch_names = raw.ch_names

    # Build mapping from canonical names to actual channel indices
    ch_to_idx: Dict[str, int] = {}
    for idx, name in enumerate(raw_ch_names):
        # Skip placeholder channels
        if name.startswith("--") or name.startswith(".-"):
            continue
        # Handle MNE's deduplication suffix: T8-P8-0 -> T8-P8
        normalized = re.sub(r"-\d+$", "", name)
        if normalized in STANDARD_BIPOLAR_CHANNELS:
            # Prefer the first occurrence (avoid duplicates)
            if normalized not in ch_to_idx:
                ch_to_idx[normalized] = idx

    # Determine which channels are available
    available = [ch for ch in STANDARD_BIPOLAR_CHANNELS if ch in ch_to_idx]
    missing = [ch for ch in STANDARD_BIPOLAR_CHANNELS if ch not in ch_to_idx]

    if missing and subject_id in _SUBJECT_CHANNEL_WARNINGS:
        warnings.warn(
            f"{subject_id}: missing {len(missing)} standard channels: {missing}. "
            f"Using {len(available)} available channels."
        )
    elif missing:
        warnings.warn(
            f"{subject_id}: missing {len(missing)} standard channels: {missing}. "
            f"Using {len(available)} available channels."
        )

    if not available:
        # No standard bipolar channels found (e.g. CS2-referenced recordings
        # in chb12_27-29). Return empty data so the caller skips this file.
        warnings.warn(
            f"{subject_id}: no standard bipolar channels found in this recording. "
            f"Non-standard channels ({len(raw_ch_names)}): {raw_ch_names[:8]}... "
            f"Skipping this recording."
        )
        return (
            np.empty((0, raw.n_times), dtype=np.float32),
            [],
        )

    # Extract data
    data = raw.get_data(picks=[ch_to_idx[ch] for ch in available])
    # data shape: (n_ch, n_times)

    return data.astype(np.float32), available


# ---------------------------------------------------------------------------
# Window labelling
# ---------------------------------------------------------------------------

def _label_windows(
    n_samples: int,
    sfreq: float,
    seizure_segments: List[Tuple[float, float]],
    window_samples: int = WINDOW_SAMPLES,
    stride: int = STRIDE_SAMPLES,
) -> np.ndarray:
    """
    Return a binary label array of shape ``(n_windows,)`` where label=1 if
    the window overlaps with *any* seizure segment.

    Args:
        n_samples: total number of time samples in the recording.
        sfreq: sampling frequency.
        seizure_segments: list of ``(onset_s, offset_s)`` in seconds.
        window_samples: samples per window.
        stride: samples between window starts.

    Returns:
        y: int64 array of 0/1 labels.
    """
    # Compute number of windows
    n_windows = max(0, (n_samples - window_samples) // stride + 1)

    if not seizure_segments:
        return np.zeros(n_windows, dtype=np.int64)

    # Convert seizure segments from seconds -> sample indices
    seizure_intervals: List[Tuple[int, int]] = []
    for onset_s, offset_s in seizure_segments:
        start_sample = int(np.floor(onset_s * sfreq))
        end_sample = int(np.ceil(offset_s * sfreq)) - 1
        start_sample = max(0, start_sample)
        end_sample = min(n_samples - 1, end_sample)
        if end_sample > start_sample:
            seizure_intervals.append((start_sample, end_sample))

    if not seizure_intervals:
        return np.zeros(n_windows, dtype=np.int64)

    labels = np.zeros(n_windows, dtype=np.int64)

    for win_idx in range(n_windows):
        win_start = win_idx * stride
        win_end = win_start + window_samples

        # Check for any overlap with any seizure interval
        for ss, se in seizure_intervals:
            if win_start < se and win_end > ss:
                labels[win_idx] = 1
                break

    return labels


def _sample_binary_dataset(
    X: np.ndarray,
    y: np.ndarray,
    max_windows: Optional[int],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Keep every positive window and deterministically cap negatives.

    Seizure windows are never silently discarded merely to meet a memory cap.
    If positives alone meet the cap, an additional bounded negative sample is
    retained so the returned dataset never becomes single-class by sampling.
    """
    if max_windows is None or len(y) <= max_windows:
        return X, y
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    n_negative = max(0, int(max_windows) - len(positive))
    if len(positive) >= max_windows and len(negative):
        n_negative = min(len(negative), int(max_windows))
    if len(negative) > n_negative:
        rng = np.random.RandomState(seed)
        negative = rng.choice(negative, n_negative, replace=False)
    selected = np.sort(np.concatenate([positive, negative]))
    return X[selected], y[selected]


# ---------------------------------------------------------------------------
# CHBMITLoader
# ---------------------------------------------------------------------------

class CHBMITLoader:
    """
    Loader for the CHB-MIT Scalp EEG seizure-detection dataset.

    Usage::

        loader = CHBMITLoader()
        subjects = loader.list_subjects()        # ['chb01', ..., 'chb24']

        # Single subject
        X, y = loader.load_subject("chb01")
        # X: [n_windows, n_ch, 512] float32
        # y: [n_windows] int64  -- 0=non-seizure, 1=seizure

        # All subjects
        X_all, y_all, subj_ids = loader.load_all()

        # 5-fold subject-wise CV
        for fold, (train_s, test_s, X_tr, y_tr, X_te, y_te) in enumerate(
            loader.subject_kfold_splits(n_folds=5)
        ):
            ...

    Parameters
    ----------
    data_dir : Path or None
        Root directory of the CHB-MIT dataset.  Defaults to the canonical
        location inside this project.
    window_samples : int
        Window length in samples (default 512 = 2 s @ 256 Hz).
    stride : int
        Stride between consecutive windows (default 512 = non-overlapping).
    download_missing_summaries : bool
        If True (default), auto-download per-subject summary files from
        PhysioNet when they are missing locally.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        window_samples: int = WINDOW_SAMPLES,
        stride: int = STRIDE_SAMPLES,
        download_missing_summaries: bool = True,
    ):
        self.data_dir = Path(data_dir) if data_dir else _DATA_DIR
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"CHB-MIT data not found at {self.data_dir}"
            )

        self.window_samples = int(window_samples)
        self.stride = int(stride)
        self.download_missing_summaries = download_missing_summaries

        self._validate_basic()

        # Cache seizure annotations per subject (lazy-loaded)
        self._annotations_cache: Dict[
            str, Dict[str, List[Tuple[float, float]]]
        ] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _validate_basic(self) -> None:
        """Check that subject directories exist."""
        subjects = self.list_subjects()
        if not subjects:
            raise FileNotFoundError(
                f"No subject directories (chb01-chb24) found under "
                f"{self.data_dir}"
            )
        missing = []
        for subj in subjects:
            subj_dir = self.data_dir / subj
            if not subj_dir.exists() or not list(subj_dir.glob("*.edf")):
                missing.append(subj)
        if missing:
            warnings.warn(f"Subjects with no EDF files: {missing}")

    @staticmethod
    def list_subjects(data_dir: Optional[Path] = None) -> List[str]:
        """Return sorted list of subject IDs: ``['chb01', ..., 'chb24']``."""
        dd = Path(data_dir) if data_dir else _DATA_DIR
        subjects = sorted(
            [
                d.name
                for d in dd.iterdir()
                if d.is_dir() and re.match(r"^chb\d{2}$", d.name)
            ]
        )
        return subjects

    def _get_seizure_annotations(
        self, subject_id: str
    ) -> Dict[str, List[Tuple[float, float]]]:
        """Return parsed seizure annotations for a subject (cached)."""
        if subject_id in self._annotations_cache:
            return self._annotations_cache[subject_id]

        summary_path = (
            self.data_dir / subject_id / f"{subject_id}-summary.txt"
        )

        if not summary_path.exists():
            if self.download_missing_summaries:
                summary_path = _ensure_summary(subject_id, self.data_dir)
            else:
                raise FileNotFoundError(
                    f"Summary file not found: {summary_path}. "
                    f"Set download_missing_summaries=True to auto-download."
                )

        annotations = _parse_seizure_annotations(summary_path)
        self._annotations_cache[subject_id] = annotations
        return annotations

    def _list_edf_files(self, subject_id: str) -> List[Path]:
        """Return sorted list of .edf file paths for a subject."""
        subj_dir = self.data_dir / subject_id
        edf_files = sorted(subj_dir.glob("*.edf"))
        return edf_files

    @staticmethod
    def _extract_recording_stem(edf_path: Path) -> str:
        """Return the recording stem, e.g. 'chb01_03' from chb01_03.edf."""
        return edf_path.stem

    def _load_recording(
        self,
        edf_path: Path,
        subject_id: str,
        seizure_segments: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load a single EDF file, select channels, segment, and label.

        Returns:
            X: (n_windows, n_channels, window_samples) float32
            y: (n_windows,) int64
        """
        # Read raw EDF
        raw = mne.io.read_raw_edf(
            str(edf_path), preload=True, verbose="ERROR"
        )

        sfreq = raw.info["sfreq"]
        if sfreq is None or sfreq <= 0:
            sfreq = SFREQ

        # Select bipolar channels
        data, ch_names = _select_bipolar_channels(raw, subject_id)

        # Skip recordings with no usable channels
        if len(ch_names) == 0 or data.shape[1] == 0:
            return (
                np.empty(
                    (0, len(STANDARD_BIPOLAR_CHANNELS), self.window_samples),
                    dtype=np.float32,
                ),
                np.empty(0, dtype=np.int64),
            )

        # Refuse to silently zero-pad a partially-missing shared montage:
        # fixed zero channels would make subject identity trivially detectable
        # and turn missingness into a label-correlated feature. No current
        # standard recording triggers this; if a future file lacks any of the
        # 18 derivations, skip it instead of fabricating channels.
        if len(ch_names) != len(STANDARD_BIPOLAR_CHANNELS):
            warnings.warn(
                f"{subject_id}: recording {edf_path.name} has "
                f"{len(ch_names)}/{len(STANDARD_BIPOLAR_CHANNELS)} standard "
                f"channels; skipping to avoid zero-padded montage leakage."
            )
            return (
                np.empty(
                    (0, len(STANDARD_BIPOLAR_CHANNELS), self.window_samples),
                    dtype=np.float32,
                ),
                np.empty(0, dtype=np.int64),
            )

        n_samples = data.shape[1]

        # Label windows
        if seizure_segments is None:
            seizure_segments = []
        y = _label_windows(
            n_samples,
            sfreq,
            seizure_segments,
            window_samples=self.window_samples,
            stride=self.stride,
        )

        # Segment data into windows
        n_windows = len(y)
        n_channels_available = len(ch_names)

        if n_windows == 0:
            return (
                np.empty(
                    (0, len(STANDARD_BIPOLAR_CHANNELS), self.window_samples),
                    dtype=np.float32,
                ),
                np.empty(0, dtype=np.int64),
            )

        # Always produce a fixed shared-montage output.
        n_out = len(STANDARD_BIPOLAR_CHANNELS)
        X = np.zeros(
            (n_windows, n_out, self.window_samples),
            dtype=np.float32,
        )

        # Map each available channel to its canonical output position.
        ch_to_out_idx = {}
        for i, ch_name in enumerate(ch_names):
            try:
                pos = STANDARD_BIPOLAR_CHANNELS.index(ch_name)
            except ValueError:
                continue
            ch_to_out_idx[pos] = i

        for wi in range(n_windows):
            start = wi * self.stride
            end = start + self.window_samples
            for out_pos, data_idx in ch_to_out_idx.items():
                X[wi, out_pos, :] = data[data_idx, start:end]

        return X, y

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @memoize_method()
    def load_subject(
        self,
        subject_id: str,
        max_windows: Optional[int] = None,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load all recordings for a single subject, segment and label.

        Deterministic given (max_windows, seed), so cached per
        (subject, max_windows, seed) — the split's per-subject cap and seed
        are fixed across all classifiers in a run, removing the repeated EDF
        parse. Sampling uses a local ``RandomState``, so the cache does not
        perturb the global RNG sequence.

        Parameters
        ----------
        subject_id : str
            e.g. ``"chb01"`` ... ``"chb24"``.

        Returns
        -------
        X : (n_windows, n_channels, 512) float32
        y : (n_windows,) int64  -- 0 = non-seizure, 1 = seizure
        """
        edf_files = self._list_edf_files(subject_id)
        if not edf_files:
            raise FileNotFoundError(
                f"No EDF files found for subject {subject_id}"
            )

        annotations = self._get_seizure_annotations(subject_id)

        X_list, y_list = [], []
        per_record_cap = None
        if max_windows is not None:
            per_record_cap = max(1, int(np.ceil(max_windows / len(edf_files))))
        for record_idx, edf_path in enumerate(edf_files):
            rec_stem = self._extract_recording_stem(edf_path)
            seizure_segments = annotations.get(rec_stem, [])
            X_rec, y_rec = self._load_recording(
                edf_path, subject_id, seizure_segments
            )
            if X_rec.shape[0] > 0:
                X_rec, y_rec = _sample_binary_dataset(
                    X_rec,
                    y_rec,
                    per_record_cap,
                    seed + record_idx,
                )
                X_list.append(X_rec)
                y_list.append(y_rec)

        if not X_list:
            return (
                np.empty(
                    (0, len(STANDARD_BIPOLAR_CHANNELS), self.window_samples), dtype=np.float32
                ),
                np.empty(0, dtype=np.int64),
            )

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)

        return _sample_binary_dataset(X, y, max_windows, seed)

    def load_all(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and segment all 24 subjects.

        Returns
        -------
        X : (total_windows, n_channels, 512) float32
        y : (total_windows,) int64
        subject_ids : (total_windows,) int64 -- 0-indexed subject idx per window
        """
        X_list, y_list, s_list = [], [], []
        for i, subj in enumerate(self.list_subjects()):
            X_subj, y_subj = self.load_subject(subj)
            if X_subj.shape[0] > 0:
                X_list.append(X_subj)
                y_list.append(y_subj)
                s_list.append(np.full(len(y_subj), i, dtype=np.int64))

        if not X_list:
            raise RuntimeError("No data loaded from any subject.")

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        subject_ids = np.concatenate(s_list, axis=0)

        return X, y, subject_ids

    def subject_kfold_splits(
        self,
        n_folds: int = 5,
        random_state: int = 42,
        max_train_windows: int = 20000,
        max_test_windows: int = 5000,
    ) -> Iterator[
        Tuple[
            int,
            List[str],
            List[str],
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            Dict[str, np.ndarray],
        ]
    ]:
        """
        Subject-wise K-fold cross-validation iterator.

        Subjects are stratified by whether they contain any seizure so that
        each fold receives (roughly) the same proportion of seizure-bearing
        subjects.

        Yields
        ------
        ``(fold_idx, train_subjects, test_subjects,
           X_train, y_train, X_test, y_test, metadata)``

        ``metadata`` contains:
          - ``"train_subject_idxs"`` : (n_train_windows,) subject index per window
          - ``"test_subject_idxs"`` : (n_test_windows,) subject index per window
          - ``"train_positive_rate"`` : float
          - ``"test_positive_rate"`` : float
          - ``"train_n_seizure"``, ``"train_n_non_seizure"``
          - ``"test_n_seizure"``, ``"test_n_non_seizure"``
        """
        all_subjects = self.list_subjects()
        n_subjects = len(all_subjects)
        if n_folds > n_subjects:
            n_folds = n_subjects
            warnings.warn(
                f"n_folds ({n_folds}) > n_subjects ({n_subjects}); "
                f"clamped to {n_subjects}"
            )

        # Identify seizure-bearing subjects
        seizure_subjects: Set[str] = set()
        non_seizure_subjects: Set[str] = set()

        for subj in all_subjects:
            annotations = self._get_seizure_annotations(subj)
            has_seizure = any(len(v) > 0 for v in annotations.values())
            if has_seizure:
                seizure_subjects.add(subj)
            else:
                non_seizure_subjects.add(subj)

        # Shuffle within each group
        rng = np.random.RandomState(random_state)
        sez_list = sorted(seizure_subjects)
        non_list = sorted(non_seizure_subjects)
        rng.shuffle(sez_list)
        rng.shuffle(non_list)

        # Assign folds via round-robin within each stratum
        fold_assign: Dict[str, int] = {}
        for i, subj in enumerate(sez_list):
            fold_assign[subj] = i % n_folds
        for i, subj in enumerate(non_list):
            fold_assign[subj] = i % n_folds

        # Cache only a bounded, deterministic sample per subject.  The old
        # implementation cached the full dataset before the protocol cap and
        # routinely exhausted host memory.
        subject_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        max_subjects_in_fold = max(1, int(np.ceil(n_subjects / n_folds)))
        max_per_subject = max(
            int(np.ceil(max_train_windows / max(1, n_subjects - max_subjects_in_fold))),
            int(np.ceil(max_test_windows / max_subjects_in_fold)),
        )

        def _get_subject(subj: str) -> Tuple[np.ndarray, np.ndarray]:
            if subj not in subject_data:
                subject_seed = random_state + int(subj[-2:])
                subject_data[subj] = self.load_subject(
                    subj,
                    max_windows=max_per_subject,
                    seed=subject_seed,
                )
            return subject_data[subj]

        for fold_idx in range(n_folds):
            test_subjects_list = [
                s for s in all_subjects if fold_assign[s] == fold_idx
            ]
            train_subjects_list = [
                s for s in all_subjects if fold_assign[s] != fold_idx
            ]

            X_train_list, y_train_list, train_subj_idx_list = [], [], []
            X_test_list, y_test_list, test_subj_idx_list = [], [], []

            for local_idx, subj in enumerate(train_subjects_list):
                X_s, y_s = _get_subject(subj)
                if X_s.shape[0] > 0:
                    X_train_list.append(X_s)
                    y_train_list.append(y_s)
                    train_subj_idx_list.append(
                        np.full(len(y_s), local_idx, dtype=np.int64)
                    )

            for local_idx, subj in enumerate(test_subjects_list):
                X_s, y_s = _get_subject(subj)
                if X_s.shape[0] > 0:
                    X_test_list.append(X_s)
                    y_test_list.append(y_s)
                    test_subj_idx_list.append(
                        np.full(len(y_s), local_idx, dtype=np.int64)
                    )

            if not X_train_list or not X_test_list:
                warnings.warn(
                    f"Fold {fold_idx}: empty train or test set; skipping."
                )
                continue

            X_train = np.concatenate(X_train_list, axis=0)
            y_train = np.concatenate(y_train_list, axis=0)
            train_subj_ids = np.concatenate(train_subj_idx_list, axis=0)

            X_test = np.concatenate(X_test_list, axis=0)
            y_test = np.concatenate(y_test_list, axis=0)
            test_subj_ids = np.concatenate(test_subj_idx_list, axis=0)

            train_keep_X, train_keep_y = _sample_binary_dataset(
                X_train, y_train, max_train_windows, random_state + fold_idx
            )
            test_keep_X, test_keep_y = _sample_binary_dataset(
                X_test, y_test, max_test_windows, random_state + 1000 + fold_idx
            )
            if len(train_keep_y) != len(y_train):
                # Reconstruct subject indices for the bounded dataset using a
                # deterministic lookup on the retained rows' labels would be
                # ambiguous.  These arrays are diagnostic only, so omit them.
                train_subj_ids = np.empty(0, dtype=np.int64)
            if len(test_keep_y) != len(y_test):
                test_subj_ids = np.empty(0, dtype=np.int64)
            X_train, y_train = train_keep_X, train_keep_y
            X_test, y_test = test_keep_X, test_keep_y

            metadata = {
                "train_subject_idxs": train_subj_ids,
                "test_subject_idxs": test_subj_ids,
                "train_positive_rate": float(y_train.mean()),
                "test_positive_rate": float(y_test.mean()),
                "train_n_seizure": int(y_train.sum()),
                "train_n_non_seizure": int((1 - y_train).sum()),
                "test_n_seizure": int(y_test.sum()),
                "test_n_non_seizure": int((1 - y_test).sum()),
                "sampling_policy": (
                    "all seizure windows plus deterministic non-seizure sample"
                ),
                "max_train_windows": int(max_train_windows),
                "max_test_windows": int(max_test_windows),
            }

            yield (
                fold_idx,
                train_subjects_list,
                test_subjects_list,
                X_train,
                y_train,
                X_test,
                y_test,
                metadata,
            )

    def count_seizures_per_subject(self) -> Dict[str, int]:
        """Return number of seizure-affected files per subject."""
        counts: Dict[str, int] = {}
        for subj in self.list_subjects():
            ann = self._get_seizure_annotations(subj)
            counts[subj] = sum(1 for v in ann.values() if len(v) > 0)
        return counts

    def _estimate_total_windows_fast(self) -> Tuple[int, float]:
        """
        Estimate total windows and seizure duration (in seconds) across all
        subjects by reading *only* EDF header metadata and parsed annotations.

        This avoids loading gigabytes of raw EEG data just for statistics.
        Returns ``(total_windows, total_seizure_seconds)``.
        """
        total_windows = 0
        total_seizure_seconds = 0.0

        for subj in self.list_subjects():
            annotations = self._get_seizure_annotations(subj)
            for edf_path in self._list_edf_files(subj):
                # Fast: read only header (no data) to get duration
                try:
                    raw = mne.io.read_raw_edf(
                        str(edf_path), preload=False, verbose="ERROR"
                    )
                except Exception:
                    continue
                n_samples = raw.n_times
                sfreq = raw.info.get("sfreq", SFREQ)
                if sfreq is None or sfreq <= 0:
                    sfreq = SFREQ
                n_win = max(
                    0,
                    (n_samples - self.window_samples) // self.stride + 1,
                )
                total_windows += n_win

                # Seizure windows estimate from annotation durations
                rec_stem = self._extract_recording_stem(edf_path)
                for onset_s, offset_s in annotations.get(rec_stem, []):
                    dur_s = max(0.0, offset_s - onset_s)
                    total_seizure_seconds += dur_s

        return total_windows, total_seizure_seconds

    def get_info(self) -> Dict:
        """Return dataset metadata dictionary."""
        subjects = self.list_subjects()
        n_subjects = len(subjects)

        # Load one recording to get channel info
        first_subj = subjects[0]
        edf_files = self._list_edf_files(first_subj)
        if not edf_files:
            raise RuntimeError(f"No EDF files for {first_subj}")

        raw = mne.io.read_raw_edf(
            str(edf_files[0]), preload=False, verbose="ERROR"
        )
        _, ch_names_available = _select_bipolar_channels(raw, first_subj)

        # Count seizure files
        seizure_counts = self.count_seizures_per_subject()
        n_seizure_files = sum(seizure_counts.values())

        # Estimate total windows from header metadata (fast)
        total_windows, total_seizure_seconds = (
            self._estimate_total_windows_fast()
        )
        # Rough seizure-window count.
        # A seizure of D seconds covers approximately D / WINDOW_S windows
        # when windows are non-overlapping.  With overlapping windows the
        # density is higher, but for a rough imbalance estimate this is
        # sufficient.  We add 1 window per seizure event to account for
        # boundary straddling.
        n_seizure_events_approx = sum(
            sum(len(v) for v in self._get_seizure_annotations(s).values())
            for s in subjects
        )
        seizure_windows_per_second = 1.0 / WINDOW_S
        total_seizure_windows_est = int(
            total_seizure_seconds * seizure_windows_per_second
        ) + n_seizure_events_approx

        overall_seizure_rate = (
            total_seizure_windows_est / total_windows
            if total_windows > 0
            else 0.0
        )

        # Per-subject channel counts
        channel_counts_per_subject: Dict[str, int] = {}
        for subj in subjects:
            edf_list = self._list_edf_files(subj)
            if edf_list:
                r = mne.io.read_raw_edf(
                    str(edf_list[0]), preload=False, verbose="ERROR"
                )
                _, chs = _select_bipolar_channels(r, subj)
                channel_counts_per_subject[subj] = len(chs)

        return {
            "name": "CHB-MIT Scalp EEG (Seizure Detection)",
            "version": "1.0.0 (PhysioNet)",
            "url": "https://physionet.org/content/chbmit/1.0.0/",
            "n_subjects": n_subjects,
            "n_total_edf_files": sum(
                len(self._list_edf_files(s)) for s in subjects
            ),
            "n_seizure_files": n_seizure_files,
            "sampling_rate": SFREQ,
            "window_duration_s": WINDOW_S,
            "window_samples": self.window_samples,
            "stride_samples": self.stride,
            "overlap": (
                "non-overlapping"
                if self.stride >= self.window_samples
                else "overlapping"
            ),
            "canonical_n_channels": len(STANDARD_BIPOLAR_CHANNELS),
            "available_channels": ch_names_available,
            "n_channels_per_subject": channel_counts_per_subject,
            "missing_channels": _SUBJECT_CHANNEL_WARNINGS,
            "n_total_windows_approx": total_windows,
            "n_seizure_windows_estimated": total_seizure_windows_est,
            "total_seizure_seconds": round(total_seizure_seconds, 1),
            "overall_seizure_rate": f"{overall_seizure_rate:.4%}",
            "class_imbalance_warning": (
                "SEVERE: <1% of windows are seizure windows. "
                "Use class-weighted loss, oversampling, or focal loss."
                if overall_seizure_rate < 0.01
                else "Moderate imbalance."
            ),
            "n_seizure_files_per_subject": seizure_counts,
            "subjects": subjects,
            "subject_info_file": str(self.data_dir / "SUBJECT-INFO"),
            "standard_channel_names": STANDARD_BIPOLAR_CHANNELS,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 70)
    print("CHB-MIT Seizure Detection Loader -- Smoke Test")
    print("=" * 70)

    # [1] Init
    print("\n[1/6] Initializing loader...")
    loader = CHBMITLoader()

    # [2] List subjects
    print("\n[2/6] Listing subjects...")
    subjects = loader.list_subjects()
    print(f"  Found {len(subjects)} subjects: {subjects}")

    # [3] Dataset info
    print("\n[3/6] Getting dataset info...")
    info = loader.get_info()
    for k, v in info.items():
        if k == "n_channels_per_subject":
            print(f"  {k}:")
            for subj, nch in v.items():
                flag = " (!)" if nch != info["canonical_n_channels"] else ""
                print(f"      {subj}: {nch} channels{flag}")
        elif k == "n_seizure_files_per_subject":
            nz = {s: c for s, c in v.items() if c > 0}
            print(
                f"  {k}: {len(nz)} subjects have seizures"
            )
            for s, c in nz.items():
                print(f"      {s}: {c} seizure files")
        elif k == "standard_channel_names":
            print(f"  {k}: {len(v)} channels defined")
        elif k == "subjects":
            print(f"  {k}: {len(v)} subjects")
        else:
            print(f"  {k:35s}  {v}")

    # [4] Load single subject
    print("\n[4/6] Loading subject chb01...")
    X, y = loader.load_subject("chb01")
    print(f"  X shape: {X.shape}  dtype: {X.dtype}")
    print(f"  y shape: {y.shape}  dtype: {y.dtype}")
    print(f"  y unique / counts: {np.unique(y, return_counts=True)}")
    n_seizure = int(y.sum())
    n_total = len(y)
    rate_str = f"{n_seizure/n_total:.4%}" if n_total > 0 else "N/A"
    print(f"  Seizure rate: {n_seizure}/{n_total} = {rate_str}")
    if X.shape[0] > 0:
        print(f"  X value range: [{X.min():.3f}, {X.max():.3f}]")

    # [5] Load all subjects
    print("\n[5/6] Loading all subjects (load_all)...")
    X_all, y_all, subj_ids = loader.load_all()
    print(f"  X_all: {X_all.shape}")
    print(f"  y_all: {y_all.shape}")
    print(f"  Unique subjects: {np.unique(subj_ids)}")
    pos_rate = float(y_all.mean())
    print(
        f"  Overall positive rate: {pos_rate:.4%}  "
        f"(seizure: {int(y_all.sum())}, "
        f"non-seizure: {int((1 - y_all).sum())})"
    )

    # [6] K-fold split
    print("\n[6/6] 5-fold subject-wise CV (first fold only)...")
    for (
        fold_idx,
        train_subs,
        test_subs,
        X_tr,
        y_tr,
        X_te,
        y_te,
        meta,
    ) in loader.subject_kfold_splits(n_folds=5):
        print(f"  Fold {fold_idx}:")
        print(f"    Train subjects: {len(train_subs)} -- {train_subs}")
        print(f"    Test subjects:  {len(test_subs)} -- {test_subs}")
        print(f"    X_train: {X_tr.shape},  y_train: {y_tr.shape}")
        print(f"    X_test:  {X_te.shape},  y_test:  {y_te.shape}")
        print(
            f"    Train pos rate: {meta['train_positive_rate']:.4%}"
        )
        print(
            f"    Test  pos rate: {meta['test_positive_rate']:.4%}"
        )
        break

    # Additional fold info
    print("\n  All fold test subjects:")
    for (
        fold_idx,
        train_subs,
        test_subs,
        X_tr,
        y_tr,
        X_te,
        y_te,
        meta,
    ) in loader.subject_kfold_splits(n_folds=5):
        print(
            f"    Fold {fold_idx}: test={test_subs}, "
            f"train_pos={meta['train_positive_rate']:.4%}, "
            f"test_pos={meta['test_positive_rate']:.4%}"
        )

    print("\n" + "=" * 70)
    print("Smoke test passed.")
    print("=" * 70)
