"""
Sleep-EDFx Sleep Staging Data Loader.

Dataset:
  - Sleep cassette: 153 PSG recordings + 153 hypnogram files
  - Sleep telemetry: 44 PSG recordings + 44 hypnogram files
  - 100 Hz sampling rate, ~7-8 hours per recording
  - 2 EEG channels used: 'EEG Fpz-Cz' and 'EEG Pz-Oz'

Sleep stages in hypnogram annotations:
  - "Sleep stage W"  → Wake (0)
  - "Sleep stage 1"  → N1 (1)
  - "Sleep stage 2"  → N2 (2)
  - "Sleep stage 3"  → N3 (3)
  - "Sleep stage 4"  → N3 (3)  — merged with stage 3 (both are deep sleep)
  - "Sleep stage R"  → REM (4)
  - "Movement time"  → excluded
  - "Sleep stage ?"  → excluded (unknown)

Pipeline:
  1. Read PSG EDF via mne.io.read_raw_edf()
  2. Select EEG channels 'EEG Fpz-Cz' and 'EEG Pz-Oz'
  3. Resample from 100 Hz to 256 Hz via utils.resample.resample_to_256
  4. Segment into non-overlapping 30s AASM epochs (7680 samples @ 256 Hz)
  5. Extract sleep stage labels from hypnogram EDF annotations
  6. Map each window to its dominant sleep stage label
  7. Grouped subject-wise cross-validation. Multiple nights from the same
     physical participant are always kept in the same fold.

Provides:
  - Subject-wise loading
  - Subject-wise k-fold CV splits
  - Smoke test in __main__
"""

import os
import sys
import re
import warnings
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator

from mtb_eeg._runtime.utils.loader_cache import memoize_method

# Ensure the project root is on sys.path so we can import from utils/
_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from utils.resample import resample_to_256, segment_into_windows, TARGET_SFREQ, DENOISER_WINDOW

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_DATA_DIR = _PROJ_ROOT / "data" / "sleep" / "sleep-edfx"
_CASSETTE_DIR = _DATA_DIR / "sleep-cassette"
_TELEMETRY_DIR = _DATA_DIR / "sleep-telemetry"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
ORIG_SFREQ = 100               # Hz
EEG_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
WINDOW_DURATION_S = 30.0       # seconds (AASM clinical standard for sleep staging)
WINDOW_SAMPLES = int(TARGET_SFREQ * WINDOW_DURATION_S)  # 7680 samples @ 256 Hz
WINDOW_STRIDE = WINDOW_SAMPLES     # non-overlapping 30s windows
DENOISE_CHUNK_SAMPLES = DENOISER_WINDOW  # 512 samples = 2s @ 256 Hz for denoising

# Stage label mapping: annotation description → integer label
# Stages 3 and 4 both map to N3 (3) per AASM standard.
STAGE_MAP = {
    "Sleep stage W": 0,   # Wake
    "Sleep stage 1": 1,   # N1
    "Sleep stage 2": 2,   # N2
    "Sleep stage 3": 3,   # N3
    "Sleep stage 4": 3,   # N3 (deep sleep, merged with stage 3)
    "Sleep stage R": 4,   # REM
    "Movement time": -1,  # exclude
    "Sleep stage ?": -1,  # exclude (unknown)
}

# Human-readable class names
STAGE_NAMES = {
    0: "Wake",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "REM",
}

N_CLASSES = 5  # Wake, N1, N2, N3, REM


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _extract_subject_id(psg_path: Path) -> Optional[str]:
    """
    Extract a stable subject identifier from a PSG file path.

    Examples
    --------
    SC4001E0-PSG.edf  → "SC4001"
    ST7011J0-PSG.edf  → "ST7011"
    """
    name = psg_path.name if isinstance(psg_path, Path) else os.path.basename(str(psg_path))
    match = re.match(r"(SC4\d{3}|ST7\d{3})", name)
    if match:
        return match.group(1)
    return None


def _extract_person_id(psg_path: Path) -> Optional[str]:
    """Return the physical participant ID, excluding the night digit."""
    recording_id = _extract_subject_id(psg_path)
    return recording_id[:5] if recording_id is not None else None


def _find_hypnogram(psg_path: Path) -> Optional[Path]:
    """
    Find the matching hypnogram EDF for a given PSG file.

    The hypnogram file has the same subject prefix but a different 2-character
    suffix (e.g., PSG: SC4001E0-PSG.edf, Hypno: SC4001EC-Hypnogram.edf).
    """
    parent = psg_path.parent if isinstance(psg_path, Path) else Path(psg_path).parent
    subject_prefix = _extract_subject_id(psg_path)
    if subject_prefix is None:
        return None

    candidates = sorted(parent.glob(f"{subject_prefix}*-Hypnogram.edf"))
    if candidates:
        return candidates[0]
    return None


def _read_hypnogram_stages(hypno_path: Path):
    """
    Read sleep stage annotations from a hypnogram EDF file.

    Parameters
    ----------
    hypno_path : Path
        Path to the hypnogram EDF file.

    Returns
    -------
    onsets : list of float
        Start times of each annotation segment (seconds).
    durations : list of float
        Durations of each annotation segment (seconds).
    labels : list of int
        Integer stage label per segment (-1 for excluded stages).
    """
    import mne

    try:
        annotations = mne.read_annotations(hypno_path)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read hypnogram annotations from {hypno_path}: {e}"
        )

    onsets = []
    durations = []
    labels = []

    for onset, duration, desc in zip(
        annotations.onset, annotations.duration, annotations.description
    ):
        label = STAGE_MAP.get(desc, -1)
        onsets.append(float(onset))
        durations.append(float(duration))
        labels.append(int(label))

    if not onsets:
        raise ValueError(f"No valid annotations found in {hypno_path}")

    return onsets, durations, labels


def _get_window_labels(onsets, durations, labels,
                       n_windows: int,
                       window_duration_s: float = WINDOW_DURATION_S,
                       stride_s: float = WINDOW_DURATION_S) -> np.ndarray:
    """
    Assign a sleep stage label to each 2-second window.

    Uses the midpoint of each window to determine which annotation
    segment covers it.  This is O(n_windows + n_segments) using a
    two-pointer scan over sorted, contiguous annotations.

    Parameters
    ----------
    onsets : list of float
        Start times of each annotation segment (seconds).
    durations : list of float
        Durations of each annotation segment (seconds).
    labels : list of int
        Integer label for each segment (-1 = excluded).
    n_windows : int
        Number of windows.
    window_duration_s : float
        Duration of each window in seconds (at 256 Hz timescale).
    stride_s : float
        Stride between windows in seconds.

    Returns
    -------
    window_labels : (n_windows,) int64
        Stage label per window (-1 for windows in excluded segments).
    """
    n_segments = len(onsets)
    ends = np.array([onsets[i] + durations[i] for i in range(n_segments)],
                    dtype=np.float64)
    onsets_arr = np.array(onsets, dtype=np.float64)
    labels_arr = np.array(labels, dtype=np.int64)

    window_labels = np.full(n_windows, -1, dtype=np.int64)

    # Two-pointer scan: annotations are sorted by onset, covering
    # contiguous time.  For each window, advance the segment pointer
    # until the window midpoint falls inside the current segment.
    seg_idx = 0
    for w in range(n_windows):
        mid = (w + 0.5) * stride_s  # midpoint time of window w

        # Advance past segments that end before this window's midpoint
        while seg_idx < n_segments and ends[seg_idx] <= mid:
            seg_idx += 1

        # If we ran past the last segment, remaining windows get -1
        if seg_idx >= n_segments:
            break

        # Check if the midpoint falls within the current segment
        if onsets_arr[seg_idx] <= mid < ends[seg_idx]:
            window_labels[w] = labels_arr[seg_idx]
        # else: midpoint falls in a gap between annotations → stays -1

    return window_labels


def _find_psg_hypno_pairs(data_dir: Path) -> List[Tuple[Path, Path]]:
    """
    Scan a directory for (PSG.edf, Hypnogram.edf) pairs.

    Returns
    -------
    pairs : list of (Path, Path)
        Sorted list of (psg_path, hypno_path) tuples.
    """
    psg_files = sorted(data_dir.glob("*PSG.edf"))
    pairs = []
    for psg in psg_files:
        hypno = _find_hypnogram(psg)
        if hypno is not None:
            pairs.append((psg, hypno))
        else:
            warnings.warn(f"No hypnogram found for {psg.name}, skipping.")
    return pairs


# ---------------------------------------------------------------------------
# SleepEDFx Loader
# ---------------------------------------------------------------------------

class SleepEDFxLoader:
    """
    Loader for the Sleep-EDFx sleep staging dataset.

    Usage::

        loader = SleepEDFxLoader()
        subjects = loader.list_subjects()        # ['SC400', ..., 'ST724']

        # Single subject
        X, y = loader.load_subject("SC400")
        # X: [n_epochs, 2, 7680]   y: [n_epochs]  (0-4)

        # All subjects
        X_all, y_all, subj_ids = loader.load_all()

        # 10-fold subject-wise CV
        for split in loader.subject_kfold_splits(n_folds=10):
            train_subs, test_subs, X_tr, y_tr, X_te, y_te = split
            ...

    Parameters
    ----------
    data_dir : Path or None
        Root sleep-edfx directory. Default: data/sleep/sleep-edfx/.
    """

    def __init__(self, data_dir: Optional[Path] = None):
        if data_dir is not None:
            self._cassette_dir = Path(data_dir) / "sleep-cassette"
            self._telemetry_dir = Path(data_dir) / "sleep-telemetry"
        else:
            self._cassette_dir = _CASSETTE_DIR
            self._telemetry_dir = _TELEMETRY_DIR

        self._validate()
        self._subject_list: Optional[List[str]] = None

    # ------------------------------------------------------------------
    # Validation & subject discovery
    # ------------------------------------------------------------------

    def _validate(self) -> None:
        """Check that directories and at least some PSG files exist."""
        for label, d in [("cassette", self._cassette_dir),
                         ("telemetry", self._telemetry_dir)]:
            if not d.exists():
                raise FileNotFoundError(
                    f"Sleep-EDFx {label} directory not found: {d}"
                )
            psg_files = list(d.glob("*PSG.edf"))
            if not psg_files:
                warnings.warn(f"No PSG files found in {label} directory: {d}")

    def list_subjects(self, dataset: Optional[str] = None) -> List[str]:
        """
        Return sorted list of subject IDs.

        Parameters
        ----------
        dataset : str or None
            ``"cassette"`` -- only SC4 subjects.
            ``"telemetry"`` -- only ST7 subjects.
            ``"both"`` or None -- all subjects pooled.

        Returns
        -------
        subjects : list of str
            Physical participant IDs, e.g. ``"SC400"``, ``"ST701"``.

        Only subjects that have both a PSG file and a matching hypnogram
        file are included.
        """
        if self._subject_list is None:
            self._subject_list = self._scan_all_subjects()

        if dataset is None or dataset.lower() == "both":
            return list(self._subject_list)
        elif dataset.lower() == "cassette":
            return [s for s in self._subject_list if s.startswith("SC")]
        elif dataset.lower() == "telemetry":
            return [s for s in self._subject_list if s.startswith("ST")]
        else:
            raise ValueError(
                f"Unknown dataset '{dataset}'. "
                f"Valid options: 'cassette', 'telemetry', 'both'."
            )

    def _locate_psgs(self, subject_id: str) -> List[Path]:
        """Find every PSG night for a physical participant."""
        if subject_id.startswith("SC"):
            search_dir = self._cassette_dir
        elif subject_id.startswith("ST"):
            search_dir = self._telemetry_dir
        else:
            raise FileNotFoundError(
                f"Unknown subject prefix in '{subject_id}'. "
                f"Expected 'SC4...' or 'ST7...'."
            )

        candidates = sorted(search_dir.glob(f"{subject_id}*-PSG.edf"))
        if not candidates:
            raise FileNotFoundError(
                f"No PSG file found for subject '{subject_id}' in {search_dir}"
            )
        return candidates

    # ------------------------------------------------------------------
    # Core loading
    # ------------------------------------------------------------------

    @memoize_method()
    def _load_raw(self, psg_path: Path):
        """
        Load raw EEG data and annotation labels for a single recording.

        Deterministic per recording, so the expensive EDF parse is cached at
        this level rather than on the windowed output: the cached 100 Hz data
        is only ~2.3 MB per night (~0.45 GB total), versus ~340 MB per
        participant if the 30 s windowed output were cached (~34 GB total).
        The cheap resample/window/label step (`_preprocess`) runs per fold.

        Returns
        -------
        eeg : (n_ch, n_times_100hz) float32
            Raw EEG from the 2 scalp channels at 100 Hz.
        onsets : list of float
            Annotation segment start times (seconds).
        durations : list of float
            Annotation segment durations (seconds).
        labels : list of int
            Integer stage label per segment (-1 = excluded).
        """
        import mne

        hypno_path = _find_hypnogram(psg_path)
        if hypno_path is None:
            raise FileNotFoundError(
                f"No hypnogram file found for recording '{psg_path.name}'"
            )

        # --- Read PSG ---
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            raw = mne.io.read_raw_edf(psg_path, preload=True, verbose=False)

        # Pick the two EEG channels
        available = set(raw.ch_names)
        pick_chs = [ch for ch in EEG_CHANNELS if ch in available]
        if len(pick_chs) != 2:
            missing = set(EEG_CHANNELS) - available
            raise ValueError(
                f"Expected EEG channels {EEG_CHANNELS} not all present in "
                f"{psg_path.name}. Missing: {missing}. Available: {sorted(available)}"
            )

        raw.pick(pick_chs)
        eeg = raw.get_data().astype(np.float32)  # (n_ch, n_times)

        # --- Read hypnogram ---
        onsets, durations, labels = _read_hypnogram_stages(hypno_path)

        return eeg, onsets, durations, labels

    def _preprocess(
        self,
        eeg: np.ndarray,
        onsets: list,
        durations: list,
        labels: list,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resample -> segment -> label.

        Parameters
        ----------
        eeg : (n_ch, n_times_100hz) float32
            Raw EEG at 100 Hz.
        onsets, durations, labels :
            Annotation segment data.

        Returns
        -------
        X : (n_valid_windows, n_ch, 7680) float32
        y : (n_valid_windows,) int64  -- stage labels 0..4
        """
        # Add a trial dimension for resample: (1, n_ch, n_times_100hz)
        eeg_batch = eeg[np.newaxis, :, :]

        # Step 1: Resample 100 Hz -> 256 Hz
        eeg_256 = resample_to_256(eeg_batch, ORIG_SFREQ)  # (1, n_ch, n_times_256hz)
        eeg_256 = eeg_256[0]  # back to (n_ch, n_times_256hz)
        n_samples_256hz = eeg_256.shape[-1]

        # Step 2: Segment into non-overlapping 30s clinical epochs
        if n_samples_256hz < WINDOW_SAMPLES:
            # Edge case: recording shorter than one window -- pad
            pad_w = WINDOW_SAMPLES - n_samples_256hz
            eeg_256 = np.pad(eeg_256, ((0, 0), (0, pad_w)), mode="edge")
            n_samples_256hz = eeg_256.shape[-1]

        # Use segment_into_windows with non-overlapping stride
        eeg_batch_2 = eeg_256[np.newaxis, :, :]  # (1, n_ch, n_t)
        X = segment_into_windows(
            eeg_batch_2,
            window_samples=WINDOW_SAMPLES,
            stride=WINDOW_STRIDE,
        )  # (n_windows, n_ch, 7680)
        n_windows = X.shape[0]

        # Step 3: Determine labels for each window based on time overlap
        window_labels = _get_window_labels(
            onsets, durations, labels,
            n_windows=n_windows,
            window_duration_s=WINDOW_SAMPLES / TARGET_SFREQ,  # 30.0 s
            stride_s=WINDOW_STRIDE / TARGET_SFREQ,             # 30.0 s
        )

        # Step 4: Exclude windows with label -1 (Movement / Unknown)
        keep_mask = window_labels >= 0
        X = X[keep_mask]
        y = window_labels[keep_mask].astype(np.int64)

        if len(y) == 0:
            warnings.warn(
                f"No valid sleep stage windows found after filtering "
                f"(all stages excluded). Returning empty arrays."
            )
            return (
                np.empty((0, len(EEG_CHANNELS), WINDOW_SAMPLES),
                         dtype=np.float32),
                np.empty((0,), dtype=np.int64),
            )

        return X.astype(np.float32), y.astype(np.int64)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_subject(
        self, subject_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess a single subject.

        NOT memoized at the windowed level: the per-participant 30 s windowed
        output is ~340 MB (≈34 GB for the corpus), too large to keep resident
        for a multi-week shared-host run. The expensive EDF parse is cached
        at ``_load_raw`` (~0.45 GB total); the resample/window/label step runs
        per fold, which is fast numpy work on the cached 100 Hz data.

        Parameters
        ----------
        subject_id : str
            Physical participant ID, e.g. ``"SC400"``, ``"ST701"``.

        Returns
        -------
        X : (n_valid_windows, n_channels, 7680) float32
        y : (n_valid_windows,) int64  -- stage labels 0..4
        """
        X_list, y_list = [], []
        for psg_path in self._locate_psgs(subject_id):
            eeg, onsets, durations, labels = self._load_raw(psg_path)
            X_night, y_night = self._preprocess(
                eeg, onsets, durations, labels
            )
            if len(y_night):
                X_list.append(X_night)
                y_list.append(y_night)
        if not X_list:
            return (
                np.empty(
                    (0, len(EEG_CHANNELS), WINDOW_SAMPLES),
                    dtype=np.float32,
                ),
                np.empty((0,), dtype=np.int64),
            )
        return np.concatenate(X_list), np.concatenate(y_list)

    def load_all(
        self, dataset: Optional[str] = None
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and preprocess all subjects.

        Parameters
        ----------
        dataset : str or None
            ``"cassette"``, ``"telemetry"``, ``"both"``, or None (all).

        Returns
        -------
        X : (total_windows, n_channels, 7680) float32
        y : (total_windows,) int64
        subject_ids : (total_windows,) int64  -- 0-indexed subject index per window
        """
        all_subjects = self.list_subjects(dataset)
        X_list, y_list, s_list = [], [], []

        for i, subj in enumerate(all_subjects):
            try:
                X_subj, y_subj = self.load_subject(subj)
            except Exception as e:
                warnings.warn(f"Failed to load subject {subj}: {e}. Skipping.")
                continue
            if len(y_subj) == 0:
                continue
            X_list.append(X_subj)
            y_list.append(y_subj)
            s_list.append(np.full(len(y_subj), i, dtype=np.int64))

        if not X_list:
            raise RuntimeError("No subjects loaded successfully.")

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        subject_ids = np.concatenate(s_list, axis=0)

        return X, y, subject_ids

    def subject_kfold_splits(
        self, n_folds: int = 10, seed: int = 42
    ) -> Iterator[Tuple[List[str], List[str],
                        np.ndarray, np.ndarray,
                        np.ndarray, np.ndarray]]:
        """
        Subject-wise k-fold cross-validation iterator.

        Subjects from cassette and telemetry are pooled together,
        shuffled deterministically, and split into ``n_folds``.

        Yields
        ------
        (train_subjects, test_subjects, X_train, y_train, X_test, y_test)
        """
        all_subjects = self.list_subjects()
        n_subjects = len(all_subjects)

        if n_subjects < n_folds:
            raise ValueError(
                f"n_folds ({n_folds}) cannot exceed number of subjects "
                f"({n_subjects})"
            )

        # Deterministic shuffle
        rng = np.random.RandomState(seed)
        indices = rng.permutation(n_subjects)

        # Evenly distribute subjects across folds
        fold_sizes = np.full(n_folds, n_subjects // n_folds, dtype=np.int32)
        fold_sizes[:n_subjects % n_folds] += 1

        fold_boundaries = []
        start = 0
        for size in fold_sizes:
            fold_boundaries.append((start, start + size))
            start += size

        for f in range(n_folds):
            test_start, test_end = fold_boundaries[f]
            test_idx = indices[test_start:test_end]
            train_idx = np.concatenate([
                indices[:test_start], indices[test_end:]
            ]).astype(np.int64)

            test_subs = [all_subjects[i] for i in test_idx]
            train_subs = [all_subjects[i] for i in train_idx]

            # Load test subjects
            X_test_list, y_test_list = [], []
            for subj in test_subs:
                try:
                    X_s, y_s = self.load_subject(subj)
                except Exception as e:
                    warnings.warn(
                        f"Failed to load test subject {subj}: {e}. Skipping."
                    )
                    continue
                if len(y_s) > 0:
                    X_test_list.append(X_s)
                    y_test_list.append(y_s)

            # Load train subjects
            X_train_list, y_train_list = [], []
            for subj in train_subs:
                try:
                    X_s, y_s = self.load_subject(subj)
                except Exception as e:
                    warnings.warn(
                        f"Failed to load train subject {subj}: {e}. Skipping."
                    )
                    continue
                if len(y_s) > 0:
                    X_train_list.append(X_s)
                    y_train_list.append(y_s)

            # Concatenate with preallocation so each per-subject array is
            # released as it is copied. np.concatenate(list) transiently holds
            # BOTH the per-subject inputs AND the result (~2x the fold data);
            # for sleep's 30 s windows that is a ~80 GB spike right up against
            # the 125 GB host limit. The preallocated fill keeps the peak at
            # the steady-state fold size.
            def _concat_releasing(arrays):
                if not arrays:
                    return np.empty(
                        (0, len(EEG_CHANNELS), WINDOW_SAMPLES), dtype=np.float32
                    )
                total = sum(len(a) for a in arrays)
                out = np.empty(
                    (total,) + arrays[0].shape[1:], dtype=arrays[0].dtype
                )
                offset = 0
                for i, arr in enumerate(arrays):
                    count = len(arr)
                    out[offset:offset + count] = arr
                    offset += count
                    arrays[i] = None  # release this per-subject reference
                return out

            X_train = _concat_releasing(X_train_list)
            y_train = _concat_releasing(y_train_list)
            X_test = _concat_releasing(X_test_list)
            y_test = _concat_releasing(y_test_list)
            del X_train_list, y_train_list, X_test_list, y_test_list

            yield train_subs, test_subs, X_train, y_train, X_test, y_test

    def get_info(self) -> Dict:
        """Return full dataset metadata (ignoring any temporary subject-list
        filtering set for subset operations)."""
        # Always scan the full directories so metadata stays stable.
        full_subjects = self._scan_all_subjects()
        n_cassette = sum(1 for s in full_subjects if s.startswith("SC"))
        n_telemetry = sum(1 for s in full_subjects if s.startswith("ST"))

        info: Dict = {
            "name": "Sleep-EDFx (Sleep Staging)",
            "task": "sleep_staging",
            "n_subjects_total": len(full_subjects),
            "n_subjects_cassette": n_cassette,
            "n_subjects_telemetry": n_telemetry,
            "n_channels": len(EEG_CHANNELS),
            "channel_names": EEG_CHANNELS,
            "orig_sampling_rate_hz": ORIG_SFREQ,
            "target_sampling_rate_hz": TARGET_SFREQ,
            "window_duration_s": WINDOW_DURATION_S,
            "window_samples": WINDOW_SAMPLES,
            "stride": WINDOW_STRIDE,
            "stride_s": WINDOW_STRIDE / TARGET_SFREQ,
            "overlap": 0.0,
            "n_classes": N_CLASSES,
            "class_names": ["W (Wake)", "N1", "N2", "N3 (SWS)", "REM"],
            "class_mapping": STAGE_NAMES,
            "excluded_stages": ["Movement time", "Sleep stage ? (Unknown)"],
            "label_mapping": STAGE_MAP,
        }

        # Add per-subject-group example stats
        try:
            sample_cass = next((s for s in full_subjects if s.startswith("SC")), None)
            if sample_cass:
                X_s, y_s = self.load_subject(sample_cass)
                info["example_cassette_subject"] = sample_cass
                info["example_cassette_n_windows"] = X_s.shape[0]
            sample_tele = next((s for s in full_subjects if s.startswith("ST")), None)
            if sample_tele:
                X_s, y_s = self.load_subject(sample_tele)
                info["example_telemetry_subject"] = sample_tele
                info["example_telemetry_n_windows"] = X_s.shape[0]
        except Exception as e:
            info["metadata_warning"] = str(e)

        return info

    def _scan_all_subjects(self) -> List[str]:
        """Scan data directories and return every subject with a
        PSG + hypnogram pair (independent of the cached ``_subject_list``)."""
        ids = []
        for d in [self._cassette_dir, self._telemetry_dir]:
            for psg in sorted(d.glob("*PSG.edf")):
                sid = _extract_person_id(psg)
                hypno = _find_hypnogram(psg)
                if sid is not None and hypno is not None:
                    ids.append(sid)
        return sorted(set(ids))


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    print("=" * 70)
    print("Sleep-EDFx Loader -- Smoke Test")
    print("=" * 70)

    # Suppress MNE deprecation spam
    warnings.filterwarnings("ignore", message=".*legacy function.*")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # --- Init ---
    print("\n[1/5] Initializing loader...")
    t0 = time.time()
    try:
        loader = SleepEDFxLoader()
    except FileNotFoundError as e:
        print(f"  SKIP: Data directory not found: {e}")
        print("  (This is expected if Sleep-EDFx data has not been downloaded.)")
        sys.exit(0)
    print(f"  Done ({time.time() - t0:.1f}s)")

    # --- Info ---
    print("\n[2/5] Dataset info:")
    info = loader.get_info()
    for k, v in info.items():
        if isinstance(v, dict) and len(str(v)) > 200:
            print(f"  {k:40s}  <dict with {len(v)} entries>")
        else:
            print(f"  {k:40s}  {v}")

    # --- List subjects ---
    subjects = loader.list_subjects()
    cassette_subs = [s for s in subjects if s.startswith("SC")]
    telemetry_subs = [s for s in subjects if s.startswith("ST")]
    print(f"  Total: {len(subjects)} subjects "
          f"({len(cassette_subs)} cassette, {len(telemetry_subs)} telemetry)")

    # --- Single subject each from cassette & telemetry ---
    print(f"\n[3/5] Loading single cassette subject '{cassette_subs[0]}'...")
    t0 = time.time()
    X, y = loader.load_subject(cassette_subs[0])
    dt_cass = time.time() - t0
    print(f"  X shape: {X.shape}  dtype: {X.dtype}")
    print(f"  y shape: {y.shape}  dtype: {y.dtype}")
    unique, counts = np.unique(y, return_counts=True)
    print(f"  Class distribution:")
    for u, c in zip(unique, counts):
        name = STAGE_NAMES.get(u, str(u))
        print(f"    {name:6s} ({u}): {c:6d}  ({100 * c / len(y):5.1f}%)")
    print(f"  Load time: {dt_cass:.1f}s")

    print(f"\n[3b] Loading single telemetry subject '{telemetry_subs[0]}'...")
    t0 = time.time()
    X_t, y_t = loader.load_subject(telemetry_subs[0])
    dt_tele = time.time() - t0
    print(f"  X shape: {X_t.shape}  dtype: {X_t.dtype}")
    print(f"  y shape: {y_t.shape}  dtype: {y_t.dtype}")
    unique_t, counts_t = np.unique(y_t, return_counts=True)
    print(f"  Class distribution:")
    for u, c in zip(unique_t, counts_t):
        name = STAGE_NAMES.get(u, str(u))
        print(f"    {name:6s} ({u}): {c:6d}  ({100 * c / len(y_t):5.1f}%)")
    print(f"  Load time: {dt_tele:.1f}s")

    # --- K-fold CV on a small subset ---
    print(f"\n[4/5] K-fold subject-wise CV on 10 subjects (3 folds)...")
    t0 = time.time()
    small_subs = cassette_subs[:5] + telemetry_subs[:5]
    # Build a temporary loader restricted to these 10 subjects
    orig_list = loader._subject_list
    loader._subject_list = sorted(small_subs)
    try:
        for fi, (train_subs, test_subs, X_tr, y_tr, X_te, y_te) in enumerate(
            loader.subject_kfold_splits(n_folds=3)
        ):
            print(f"  Fold {fi + 1}: {len(train_subs)} train / "
                  f"{len(test_subs)} test subjects")
            print(f"    Test subjects:  {test_subs}")
            print(f"    X_train: {X_tr.shape}, y_train: {y_tr.shape}")
            print(f"    X_test:  {X_te.shape}, y_test:  {y_te.shape}")
            tr_dist = np.bincount(y_tr, minlength=N_CLASSES)
            te_dist = np.bincount(y_te, minlength=N_CLASSES)
            print(f"    Train dist: W={tr_dist[0]} N1={tr_dist[1]} "
                  f"N2={tr_dist[2]} N3={tr_dist[3]} REM={tr_dist[4]}")
            print(f"    Test dist:  W={te_dist[0]} N1={te_dist[1]} "
                  f"N2={te_dist[2]} N3={te_dist[3]} REM={te_dist[4]}")
    finally:
        loader._subject_list = orig_list
    print(f"  Total CV time: {time.time() - t0:.1f}s")

    # --- load_all on a small subset ---
    print(f"\n[5/5] load_all() on 5 cassette subjects...")
    t0 = time.time()
    loader._subject_list = sorted(cassette_subs[:5])
    try:
        X_all, y_all, subj_ids = loader.load_all()
        print(f"  X_all: {X_all.shape}")
        print(f"  y_all: {y_all.shape}")
        print(f"  subject_ids: {subj_ids.shape}, unique: {np.unique(subj_ids)}")
        all_dist = np.bincount(y_all, minlength=N_CLASSES)
        print(f"  Overall dist: W={all_dist[0]} N1={all_dist[1]} "
              f"N2={all_dist[2]} N3={all_dist[3]} REM={all_dist[4]}")
    finally:
        loader._subject_list = orig_list
    print(f"  Done ({time.time() - t0:.1f}s)")

    print("\n" + "=" * 70)
    print("Smoke test completed successfully.")
    print("=" * 70)
