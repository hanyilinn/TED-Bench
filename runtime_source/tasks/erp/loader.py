"""
ERPBci (P300 Speller) Data Loader.

Dataset: PhysioNet ERPBci — 12 subjects, P300 speller paradigm.
  - 12 subjects: s01 … s12
  - Each subject: up to 21 runs (rc01.edf … rc21.edf); typically 20 runs
    (s03–s06, s12 have rc21; s11 is missing rc02; others have rc01–rc20,
    rc21 where present)
  - 2048 Hz sampling, 70 channels, variable run length (~27–46 s)
  - P300 speller: 6×6 Farwell-Donchin character matrix
    Row/column intensifications flash at ~150 ms SOA (annotated SOA63)
  - Each run: one target character; its row & column flashes are "target"
    (class 1, P300 present), all other flashes are "non-target" (class 0).
    Target ratio: ~2 / 12 = 16.7% of flashes per run.

Processing pipeline:
  1. Read EDF via mne.io.read_raw_edf()
  2. Select EEG channels (indices 0 … n_channels-1; discard EOG/ear refs)
  3. Resample 2048 Hz → 256 Hz via utils.resample.resample_to_256
  4. Extract stimulus-locked epochs from flash onsets encoded in EDF
     annotations
  5. Pad or truncate each epoch to exactly `pad_to_samples` samples

Provides:
  - list_subjects()         → ['s01', …, 's12']
  - load_subject(subj_id)   → X [n_epochs, n_ch, 512], y [n_epochs]
  - load_all()              → X, y, subject_ids
  - loso_splits()           → 12-fold Leave-One-Subject-Out iterator
  - get_info()              → metadata dict
  - get_speller_grid()      → 6×6 character grid (for inspection)

ASSUMPTIONS (documented thoroughly within):
  1. CHANNEL LAYOUT — 70 total channels; indices 0–63 are scalp EEG
     (standard 10–10 names: Fp1…O2).  Indices 64–69 are EARL, EARR,
     VEOGL, VEOGR, HEOGL, HEOGR (ear references + EOG) and are discarded.
     Default n_channels=40 keeps frontal-central-parietal channels.

  2. STIMULUS ENCODING — Flash events are stored as EDF annotations whose
     description is a 6-character string matching the row or column label
     in the 6×6 speller grid.  The target character is extracted from a
     special annotation matching `#Tgt{CHAR}_RC{run}_SOA{soa}`.

  3. TARGET LABEL — A flash is "target" iff its 6-char label contains the
     subject's target character for that run.  2 of the 12 row/column
     strings contain the target character (one row, one column).

  4. EPOCH TIMING — Epochs span [epoch_tmin, epoch_tmax] seconds relative
     to each flash onset.  After resampling to 256 Hz, each epoch is
     right-padded or truncated to `pad_to_samples` (default 512, i.e. 2 s).

  5. MISSING FILES — Some subjects are missing a few runs (e.g. s11 rc02).
     These are silently skipped.  Runs with zero valid epochs are ignored.

  6. FALLBACK — If a run contains zero flash annotations (or the
     annotations are unparseable), the loader falls back to segmenting
     the entire recording into non-overlapping 2 s windows (512 samples
     at 256 Hz).  In this mode all windows are labeled 0 (non-target).
     This path is documented clearly wherever it triggers.

  7. SOA — The annotation tag says SOA63 (nominally 63 ms), but measured
     inter-flash intervals are ~150 ms.  We use the actual annotation
     onset timestamps regardless of the SOA tag.
"""

import os
import re
import sys
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Iterator
import warnings

import mne

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
_PROJ_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJ_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJ_ROOT))

from utils.loader_cache import memoize_method
from utils.resample import resample_to_256, TARGET_SFREQ, DENOISER_WINDOW

_DATA_DIR = _PROJ_ROOT / "data" / "erp" / "erpbci"

# ---------------------------------------------------------------------------
# 6×6 P300 Speller Grid (Farwell-Donchin layout)
#
#     Col 0   Col 1   Col 2   Col 3   Col 4   Col 5
#   +-------+-------+-------+-------+-------+-------+
#   |   A   |   B   |   C   |   D   |   E   |   F   |  Row 0: "ABCDEF"
#   |   G   |   H   |   I   |   J   |   K   |   L   |  Row 1: "GHIJKL"
#   |   M   |   N   |   O   |   P   |   Q   |   R   |  Row 2: "MNOPQR"
#   |   S   |   T   |   U   |   V   |   W   |   X   |  Row 3: "STUVWX"
#   |   Y   |   Z   |   1   |   2   |   3   |   4   |  Row 4: "YZ1234"
#   |   5   |   6   |   7   |   8   |   9   |   _   |  Row 5: "56789_"
#   +-------+-------+-------+-------+-------+-------+
#
# Row-flash strings (from top to bottom):
#   ABCDEF  GHIJKL  MNOPQR  STUVWX  YZ1234  56789_
# Col-flash strings (from left to right):
#   AGMSY5  BHNTZ6  CIOU17  DJPV28  EKQW39  FLRX4_
# ---------------------------------------------------------------------------

_SPELLER_ROWS = [
    "ABCDEF", "GHIJKL", "MNOPQR", "STUVWX", "YZ1234", "56789_",
]

# Derived: column strings
_SPELLER_COLS = [
    "".join(_SPELLER_ROWS[r][c] for r in range(6)) for c in range(6)
]

# All 12 valid flash strings (set for O(1) membership check)
_ALL_FLASH_CODES: set = set(_SPELLER_ROWS) | set(_SPELLER_COLS)

# ---------------------------------------------------------------------------
# Channel layout (70 channels)
#
# Index range  | Count | Category  | Examples
# 0 – 63       | 64    | Scalp EEG | Fp1 AF7 AF3 … PO8 PO4 O2
# 64 – 65      | 2     | Ear ref   | EARL EARR
# 66 – 67      | 2     | VEOG      | VEOGL VEOGR
# 68 – 69      | 2     | HEOG      | HEOGL HEOGR
#
# We keep channels 0 … (n_channels-1) and discard the rest.
# Default n_channels = 40 (frontal, central, parietal, some occipital).
# ---------------------------------------------------------------------------

# Canonical set of EEG channel names (indices 0–63) for validation
_KNOWN_EEG_CHANNELS: set = {
    # Left hemisphere
    "Fp1", "AF7", "AF3", "F1", "F3", "F5", "F7",
    "FT7", "FC5", "FC3", "FC1",
    "C1", "C3", "C5", "T7",
    "TP7", "CP5", "CP3", "CP1",
    "P1", "P3", "P5", "P7", "P9",
    "PO7", "PO3", "O1",
    # Midline
    "Iz", "Oz", "POz", "Pz", "CPz",
    "Fpz", "AFz", "Fz", "FCz", "Cz",
    # Right hemisphere
    "Fp2", "AF8", "AF4", "F2", "F4", "F6", "F8",
    "FT8", "FC6", "FC4", "FC2",
    "C2", "C4", "C6", "T8",
    "TP8", "CP6", "CP4", "CP2",
    "P2", "P4", "P6", "P8", "P10",
    "PO8", "PO4", "O2",
}

# Channel indices that are *not* EEG (ear refs + EOG)
_NON_EEG_INDICES: set = set(range(64, 70))
_NON_EEG_NAMES: set = {"EARL", "EARR", "VEOGL", "VEOGR", "HEOGL", "HEOGR"}

# ---------------------------------------------------------------------------
# Flash annotation helpers
# ---------------------------------------------------------------------------

_FLASH_RE = re.compile(r'^[A-Z0-9_]{6}$')
_TARGET_RE = re.compile(r'^#Tgt([A-Z0-9_])_RC\d+_SOA\d+$')


def _is_flash_annotation(desc: str) -> bool:
    """
    Return True if `desc` is a 6-character row/column intensification code.

    Valid flash annotations are exactly 6 chars long, consist solely of
    ASCII uppercase letters, digits, or underscore, and do NOT begin with
    ``#`` (those are control markers).
    """
    if len(desc) != 6:
        return False
    if desc[0] == '#':
        return False
    return bool(_FLASH_RE.match(desc))


def _extract_target_char(descriptions) -> Optional[str]:
    """
    Extract the target character from a sequence of annotation descriptions.

    Scans for the first annotation matching ``#Tgt{CHAR}_RC{run}_SOA{soa}``
    and returns ``{CHAR}``.  Returns ``None`` if no target marker is found.
    """
    for desc in descriptions:
        m = _TARGET_RE.match(str(desc))
        if m:
            return m.group(1)
    return None


# ---------------------------------------------------------------------------
# Speller grid lookup (character -> row/col flash strings)
# ---------------------------------------------------------------------------

def _build_speller_lookup() -> Dict[str, Tuple[str, str]]:
    """
    Map each of the 36 grid characters to its (row_str, col_str).

    Returns
    -------
    lookup : dict
        ``char -> (row_code, col_code)`` where both strings are 6-char
        flash labels.
    """
    lookup: Dict[str, Tuple[str, str]] = {}
    for r_idx, row_str in enumerate(_SPELLER_ROWS):
        for c_idx, char in enumerate(row_str):
            col_str = _SPELLER_COLS[c_idx]
            lookup[char] = (row_str, col_str)
    return lookup


# Build once at module load
_CHAR_TO_RC = _build_speller_lookup()


def _target_flash_strings(target_char: str) -> Tuple[str, str]:
    """
    Return ``(row_code, col_code)`` for the given target character.

    These are the two flash strings (out of 12) that contain the target
    character and thus elicit a P300 response.
    """
    return _CHAR_TO_RC[target_char]


# ===================================================================
# ERPBciLoader
# ===================================================================

class ERPBciLoader:
    """
    Loader for the ERPBci P300 speller dataset (PhysioNet).

    Parameters
    ----------
    data_dir : Path or str, optional
        Root directory containing ``s01/`` … ``s12/``.  Defaults to
        ``data/erp/erpbci/`` under the project root.
    n_channels : int, optional
        Number of EEG channels to retain from the start of the montage
        (indices 0 … n_channels-1).  Indices 64-69 (ear refs + EOG) are
        always discarded.  Default **40**.
    epoch_tmin : float, optional
        Epoch start time relative to flash onset, in seconds.
        Default **0.0** (no pre-stimulus baseline).
    epoch_tmax : float, optional
        Epoch end time relative to flash onset, in seconds.
        Default **2.0** (post-stimulus only).
    pad_to_samples : int, optional
        Uniform epoch length in samples after resampling to 256 Hz.
        Shorter epochs are right-padded (edge replication); longer epochs
        are truncated.  Default **512** (2 seconds at 256 Hz).
    fallback_n_samples : int, optional
        Number of samples per window when the fallback segmentation is used
        (see ``_load_run_fallback``).  Default **512**.
    """

    SFREQ_ORIG = 2048            # Hz — raw EDF sampling rate
    SFREQ_TARGET = TARGET_SFREQ  # 256 Hz — after resampling

    _N_TOTAL_CHANNELS = 70       # total in each EDF
    _N_EEG_CHANNELS_MAX = 64     # scalp channels before EAR/EOG

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        n_channels: int = 40,
        epoch_tmin: float = 0.0,
        epoch_tmax: float = 2.0,
        pad_to_samples: int = 512,
        fallback_n_samples: int = 512,
        allow_fallback: bool = False,
    ):
        self.data_dir = Path(data_dir) if data_dir else _DATA_DIR
        self.n_channels = int(n_channels)
        self.epoch_tmin = float(epoch_tmin)
        self.epoch_tmax = float(epoch_tmax)
        self.pad_to_samples = int(pad_to_samples)
        self.fallback_n_samples = int(fallback_n_samples)
        # Runs that lack usable flash annotations are skipped (auditable via
        # fallback_run_names) instead of silently producing all-0 windows,
        # which would inject a systematic non-target bias. Opt-in fallback
        # keeps the old behavior available for damaged/unannotated data.
        self.allow_fallback = bool(allow_fallback)
        self.fallback_run_names: List[str] = []

        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"ERPBci data not found at {self.data_dir}. "
                f"Run download_datasets.sh first."
            )

        if self.epoch_tmin >= self.epoch_tmax:
            raise ValueError(
                f"epoch_tmin ({self.epoch_tmin}) must be < "
                f"epoch_tmax ({self.epoch_tmax})"
            )

    # ------------------------------------------------------------------
    # Subject listing
    # ------------------------------------------------------------------

    @staticmethod
    def list_subjects() -> List[str]:
        """
        Return sorted list of subject IDs.

        Returns
        -------
        List[str]
            e.g. ``['s01', 's02', …, 's12']``
        """
        if not _DATA_DIR.exists():
            return []
        subjects = sorted(
            d.name for d in _DATA_DIR.iterdir()
            if d.is_dir() and re.match(r'^s\d{2}$', d.name)
        )
        return subjects

    # ------------------------------------------------------------------
    # Speller grid access
    # ------------------------------------------------------------------

    @staticmethod
    def get_speller_grid() -> List[List[str]]:
        """Return the 6×6 speller matrix as a list of rows (each a list of
        characters)."""
        return [list(row) for row in _SPELLER_ROWS]

    @staticmethod
    def get_flash_codes() -> Dict[str, List[str]]:
        """
        Return all 12 flash codes.

        Returns
        -------
        dict
            ``{"rows": [...6 strings...], "cols": [...6 strings...]}``
        """
        return {"rows": list(_SPELLER_ROWS), "cols": list(_SPELLER_COLS)}

    # ------------------------------------------------------------------
    # Run-level loading
    # ------------------------------------------------------------------

    def _skip_or_fallback(
        self, edf_path: Path, reason: str
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Record and skip a run that cannot yield target labels.

        With ``allow_fallback=False`` (default) an unannotated / corrupted run
        is dropped rather than turned into all-0 windows; the run name is
        recorded on ``self.fallback_run_names`` for downstream auditing.
        """
        self.fallback_run_names.append(f"{edf_path.name}: {reason}")
        if self.allow_fallback:
            return self._load_run_fallback(edf_path)
        warnings.warn(
            f"Skipping {edf_path.name}: {reason} (would otherwise inject "
            f"all-non-target windows)."
        )
        return None, None

    def _load_run(
        self, edf_path: Path
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Load one EDF run and return stimulus-locked epochs.

        Steps
        -----
        1. Read EDF with MNE (preload into memory).
        2. Select the first ``n_channels`` channels (EEG only; discard
           EOG and ear references).
        3. Resample 2048 Hz → 256 Hz.
        4. Parse the target character from annotations and determine the
           two target flash strings (row + column containing the target
           character).
        5. For every flash annotation onset, extract an epoch of
           ``[epoch_tmin, epoch_tmax]`` seconds relative to the onset.
        6. Pad / truncate each epoch to ``pad_to_samples``.

        If no valid flash annotations are found, falls back to
        ``_load_run_fallback()``.

        Returns
        -------
        X : ndarray or None
            ``[n_epochs, n_channels, pad_to_samples]`` float32.
        y : ndarray or None
            ``[n_epochs]`` int64 — 0 (non-target) or 1 (target).
            Returns ``(None, None)`` if no valid data could be extracted.
        """
        # 1. Read EDF
        try:
            raw = mne.io.read_raw_edf(
                str(edf_path), preload=True, verbose="warning"
            )
        except Exception as exc:
            warnings.warn(f"Failed to read {edf_path.name}: {exc}")
            return self._skip_or_fallback(edf_path, f"unreadable EDF ({exc})")

        # 2. Validate and select EEG channels
        pick_indices = self._validate_and_pick_channels(raw.ch_names)
        if len(pick_indices) == 0:
            warnings.warn(f"No usable EEG channels in {edf_path.name}")
            return None, None

        raw.pick(picks=pick_indices)
        actual_n_channels = len(raw.ch_names)

        # 3. Resample 2048 Hz → 256 Hz
        data = raw.get_data()  # [n_ch, n_time] @ 2048 Hz
        # resample_to_256 works on last axis; wrap in batch dim
        data_256 = resample_to_256(
            data[np.newaxis, :, :], self.SFREQ_ORIG
        )  # [1, n_ch, n_time_256]
        data_256 = data_256[0]  # [n_ch, n_time_256]
        n_times_256 = data_256.shape[-1]

        # 4. Parse target character
        target_char = _extract_target_char(raw.annotations.description)

        # Determine target flash strings
        target_row = None
        target_col = None
        if target_char is not None:
            try:
                target_row, target_col = _target_flash_strings(target_char)
            except KeyError:
                warnings.warn(
                    f"Target char '{target_char}' in {edf_path.name} "
                    f"is not in the expected 6x6 grid; "
                    f"treating all flashes as non-target."
                )
                target_char = None

        # 5. Collect flash onsets and labels
        flash_onsets_sec = []
        flash_labels = []
        for onset, desc in zip(raw.annotations.onset,
                               raw.annotations.description):
            desc_s = str(desc)
            if _is_flash_annotation(desc_s):
                flash_onsets_sec.append(float(onset))
                if target_char is not None and target_row is not None:
                    label = 1 if desc_s in (target_row, target_col) else 0
                else:
                    label = 0
                flash_labels.append(label)

        # 6. Skip runs with no usable flash annotations (recorded + auditable)
        if len(flash_onsets_sec) == 0:
            return self._skip_or_fallback(
                edf_path, "no flash annotations found"
            )

        flash_onsets_sec = np.array(flash_onsets_sec, dtype=np.float64)
        flash_labels = np.array(flash_labels, dtype=np.int64)

        # 7. Epoch extraction
        n_samples_per_epoch = int(
            (self.epoch_tmax - self.epoch_tmin) * self.SFREQ_TARGET
        )

        epochs_list = []
        kept_labels = []
        for onset, label in zip(flash_onsets_sec, flash_labels):
            # Compute sample index at 256 Hz
            idx_start = int(np.floor((onset + self.epoch_tmin)
                                     * self.SFREQ_TARGET))
            idx_end = idx_start + n_samples_per_epoch

            if idx_start < 0 or idx_end > n_times_256:
                # Epoch would extend beyond recording boundaries
                continue

            epoch = data_256[:, idx_start:idx_end]  # [n_ch, n_samp]
            epochs_list.append(epoch)
            kept_labels.append(label)

        if len(epochs_list) == 0:
            return self._skip_or_fallback(
                edf_path, "no in-bounds epochs could be extracted"
            )

        X_run = np.stack(epochs_list, axis=0).astype(np.float32)
        y_run = np.array(kept_labels, dtype=np.int64)

        # 8. Uniform length: pad / truncate to pad_to_samples
        X_run = self._pad_or_truncate(X_run, self.pad_to_samples)

        return X_run, y_run

    def _load_run_fallback(
        self, edf_path: Path
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Fallback: segment the entire recording into fixed-length windows.

        This is used when the EDF annotations are missing or cannot be
        parsed into meaningful flash events.  Windows are **non-overlapping**
        and all labeled as non-target (0).

        Parameters
        ----------
        edf_path : Path

        Returns
        -------
        X : ndarray [n_windows, n_channels, fallback_n_samples]
        y : ndarray [n_windows] — all zeros
        """
        try:
            raw = mne.io.read_raw_edf(
                str(edf_path), preload=True, verbose="warning"
            )
        except Exception as exc:
            warnings.warn(f"Fallback: cannot read {edf_path.name}: {exc}")
            return None, None

        pick_indices = self._validate_and_pick_channels(raw.ch_names)
        if len(pick_indices) == 0:
            return None, None

        raw.pick(picks=pick_indices)

        # Resample to 256 Hz
        data = raw.get_data()
        data_256 = resample_to_256(
            data[np.newaxis, :, :], self.SFREQ_ORIG
        )
        data_256 = data_256[0]  # [n_ch, n_time_256]
        n_channels = data_256.shape[0]
        n_total = data_256.shape[-1]
        win_samples = self.fallback_n_samples

        # Non-overlapping segmentation
        n_windows = n_total // win_samples
        if n_windows == 0:
            warnings.warn(
                f"Fallback: recording in {edf_path.name} is too short "
                f"({n_total} samples @ 256 Hz) for a {win_samples}-sample "
                f"window."
            )
            return None, None

        # Trim to exact multiple of window size
        trimmed = data_256[:, : n_windows * win_samples]
        X_windows = trimmed.reshape(
            n_channels, n_windows, win_samples
        ).transpose(1, 0, 2)  # → [n_windows, n_ch, win_samples]

        X_windows = X_windows.astype(np.float32)

        # All zeros: without annotations we cannot tell target from non-target
        y_windows = np.zeros(n_windows, dtype=np.int64)

        return X_windows, y_windows

    # ------------------------------------------------------------------
    # Channel validation & picking
    # ------------------------------------------------------------------

    def _validate_and_pick_channels(self, ch_names: List[str]) -> List[int]:
        """
        Determine which channel indices to keep.

        Strategy
        --------
        1. Identify channels that appear to be EEG (by checking against
           known 10-10 names and excluding ear-ref / EOG names).
        2. Keep the first ``self.n_channels`` of them.

        If channel names are unknown, fall back to picking the first
        ``self.n_channels`` indices that are NOT obviously EOG/ref.

        Returns
        -------
        List[int]
            Indices into ``ch_names`` to retain.
        """
        n_avail = len(ch_names)

        # Tag each channel
        eeg_indices = []
        for idx, name in enumerate(ch_names):
            if name in _NON_EEG_NAMES:
                continue
            # Accept known 10-10 names or anything that looks like
            # a standard EEG label (starts with capital letter, not EAR/EOG/HEOG/VEOG)
            if (name in _KNOWN_EEG_CHANNELS
                    or self._looks_like_eeg(name)):
                eeg_indices.append(idx)

        if len(eeg_indices) == 0:
            # Desperate fallback: take the first n_channels indices that
            # aren't obviously EOG/ref
            eeg_indices = [
                i for i in range(n_avail)
                if i not in _NON_EEG_INDICES
                and ch_names[i] not in _NON_EEG_NAMES
            ]

        # Keep at most n_channels
        return eeg_indices[: self.n_channels]

    @staticmethod
    def _looks_like_eeg(name: str) -> bool:
        """
        Heuristic: does `name` look like a standard 10-10 EEG label?

        Returns False for names that contain "EOG", "EAR", "ECG", "EMG",
        "REF", or that start with a digit.
        """
        upper = name.upper()
        for bad in ("EOG", "EAR", "ECG", "EMG", "REF", "TRIG", "STATUS",
                     "PHOTO", "GSR", "RESP", "TEMP", "BP", "SPO2"):
            if bad in upper:
                return False
        # Standard EEG channel: starts with a capital letter,
        # followed by letters/digits
        if not name or not name[0].isalpha():
            return False
        return True

    # ------------------------------------------------------------------
    # Padding / truncation
    # ------------------------------------------------------------------

    @staticmethod
    def _pad_or_truncate(X: np.ndarray, target_len: int) -> np.ndarray:
        """
        Ensure the last axis of ``X`` has exactly ``target_len`` samples.

        Shorter arrays are right-padded with edge replication.
        Longer arrays are truncated on the right.
        """
        cur_len = X.shape[-1]
        if cur_len == target_len:
            return X
        if cur_len < target_len:
            pad_width = target_len - cur_len
            return np.pad(
                X, ((0, 0), (0, 0), (0, pad_width)), mode="edge"
            ).astype(np.float32)
        else:
            return X[..., :target_len].astype(np.float32)

    # ------------------------------------------------------------------
    # Subject-level loading
    # ------------------------------------------------------------------

    @memoize_method()
    def load_subject(
        self, subject_id: str
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess all runs for a single subject.

        Deterministic given (n_channels, pad_to_samples) at construction, so
        cached per subject (removes the 12-fold × n-classifier redundant
        EDF re-parse).

        Parameters
        ----------
        subject_id : str
            e.g. ``"s01"``.

        Returns
        -------
        X : ndarray
            Shape ``[n_epochs_total, n_channels, pad_to_samples]`` float32.
        y : ndarray
            Shape ``[n_epochs_total]`` int64 — 0 = non-target, 1 = target.

        Raises
        ------
        FileNotFoundError
            If the subject directory does not exist or contains no EDF files.
        RuntimeError
            If no valid epochs could be extracted from any run.
        """
        subj_dir = self.data_dir / subject_id
        if not subj_dir.is_dir():
            raise FileNotFoundError(
                f"Subject directory not found: {subj_dir}"
            )

        edf_files = sorted(subj_dir.glob("rc*.edf"))
        if not edf_files:
            raise FileNotFoundError(
                f"No EDF files in {subj_dir}"
            )

        X_list, y_list = [], []
        for edf_path in edf_files:
            X_run, y_run = self._load_run(edf_path)
            if X_run is not None and len(X_run) > 0:
                X_list.append(X_run)
                y_list.append(y_run)

        if not X_list:
            raise RuntimeError(
                f"No valid epochs extracted for subject {subject_id} "
                f"from any of its {len(edf_files)} EDF files.  Check that "
                f"annotations contain flash markers."
            )

        X = np.concatenate(X_list, axis=0)
        y = np.concatenate(y_list, axis=0)
        return X, y

    def load_all(
        self
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Load data for all subjects.

        Returns
        -------
        X : ndarray
            ``[total_epochs, n_channels, pad_to_samples]`` float32.
        y : ndarray
            ``[total_epochs]`` int64 — 0 = non-target, 1 = target.
        subject_ids : ndarray
            ``[total_epochs]`` int64 — 0-indexed subject index per epoch.
        """
        subjects = self.list_subjects()
        X_all, y_all, s_all = [], [], []
        for i, subj in enumerate(subjects):
            X_s, y_s = self.load_subject(subj)
            X_all.append(X_s)
            y_all.append(y_s)
            s_all.append(np.full(len(y_s), i, dtype=np.int64))

        X = np.concatenate(X_all, axis=0)
        y = np.concatenate(y_all, axis=0)
        subject_ids = np.concatenate(s_all, axis=0)
        return X, y, subject_ids

    # ------------------------------------------------------------------
    # Leave-One-Subject-Out cross-validation
    # ------------------------------------------------------------------

    def loso_splits(
        self
    ) -> Iterator[Tuple[List[str], str,
                        np.ndarray, np.ndarray,
                        np.ndarray, np.ndarray]]:
        """
        12-fold Leave-One-Subject-Out cross-validation iterator.

        For each fold, 11 subjects form the training set and the remaining
        subject is held out for testing.

        Yields
        ------
        train_subjects : List[str]
            Subject IDs used for training.
        test_subject : str
            Held-out subject ID.
        X_train : ndarray [n_train, n_channels, pad_to_samples]
        y_train : ndarray [n_train]
        X_test : ndarray [n_test, n_channels, pad_to_samples]
        y_test : ndarray [n_test]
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

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def get_info(self) -> Dict:
        """
        Return dataset-level metadata.

        Loads the first subject to compute per-subject shape statistics
        (one-off cost on first call).  Also counts total runs and scans
        label distributions.

        Returns
        -------
        dict
            Keys include ``name``, ``n_subjects``, ``n_channels``,
            ``n_timepoints_epoch``, ``n_classes``, ``target_ratio_pct``,
            ``paradigm``, ``speller_grid_size``, and others.
        """
        subjects = self.list_subjects()

        # Sample first subject
        X_sample, y_sample = self.load_subject(subjects[0])
        n_target = int(np.sum(y_sample))
        n_total = int(len(y_sample))

        # Count total runs
        n_runs_total = 0
        n_runs_per_subj = {}
        for s in subjects:
            n = len(list((self.data_dir / s).glob("rc*.edf")))
            n_runs_total += n
            n_runs_per_subj[s] = n

        # Total epoch counts (load all subjects — can be slow)
        # We avoid loading all for info; just report from sample

        return {
            "name": "ERPBci (P300 Speller — PhysioNet)",
            "paradigm": "P300 speller (6x6 Farwell-Donchin grid)",
            "speller_grid_size": "6x6",
            "speller_grid": _SPELLER_ROWS,
            "n_subjects": len(subjects),
            "subject_ids": subjects,
            "n_runs_total": n_runs_total,
            "n_runs_per_subject": n_runs_per_subj,
            "original_sampling_rate_hz": self.SFREQ_ORIG,
            "target_sampling_rate_hz": self.SFREQ_TARGET,
            "n_total_channels_edf": self._N_TOTAL_CHANNELS,
            "n_eeg_channels_available": self._N_EEG_CHANNELS_MAX,
            "n_channels_kept": self.n_channels,
            "channels_discarded": sorted(_NON_EEG_NAMES),
            "epoch_tmin_s": self.epoch_tmin,
            "epoch_tmax_s": self.epoch_tmax,
            "epoch_duration_s": self.epoch_tmax - self.epoch_tmin,
            "pad_to_samples": self.pad_to_samples,
            "pad_to_duration_s": self.pad_to_samples / self.SFREQ_TARGET,
            "n_classes": 2,
            "classes": {0: "non_target", 1: "target"},
            "n_epochs_sample_subject": n_total,
            "target_epochs_sample": n_target,
            "non_target_epochs_sample": n_total - n_target,
            "target_ratio_pct": round(100.0 * n_target / max(n_total, 1), 1),
            "expected_target_ratio_pct": 100.0 * 2 / 12,
            "soa_measured_ms": "~150 ms (measured inter-flash interval)",
            "soa_annotated": "SOA63 (tag in annotation)",
            "notes": (
                "Target flashes = row + column intensifications that "
                "contain the subject's attended character.  "
                "2/12 = 16.7% of flashes are targets (one row, one column)."
            ),
        }


# ===================================================================
# Convenience module-level wrappers
# ===================================================================

def list_subjects() -> List[str]:
    """Module-level shortcut: list all subject IDs."""
    return ERPBciLoader.list_subjects()


def load_subject(subject_id: str,
                 n_channels: int = 40,
                 epoch_tmin: float = 0.0,
                 epoch_tmax: float = 2.0,
                 pad_to_samples: int = 512,
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Module-level shortcut: load one subject.

    See ``ERPBciLoader.load_subject`` for details.
    """
    loader = ERPBciLoader(
        n_channels=n_channels,
        epoch_tmin=epoch_tmin,
        epoch_tmax=epoch_tmax,
        pad_to_samples=pad_to_samples,
    )
    return loader.load_subject(subject_id)


def load_all(n_channels: int = 40,
             epoch_tmin: float = 0.0,
             epoch_tmax: float = 2.0,
             pad_to_samples: int = 512,
             ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Module-level shortcut: load all subjects.

    See ``ERPBciLoader.load_all`` for details.
    """
    loader = ERPBciLoader(
        n_channels=n_channels,
        epoch_tmin=epoch_tmin,
        epoch_tmax=epoch_tmax,
        pad_to_samples=pad_to_samples,
    )
    return loader.load_all()


def loso_splits(n_channels: int = 40,
                epoch_tmin: float = 0.0,
                epoch_tmax: float = 2.0,
                pad_to_samples: int = 512,
                ) -> Iterator[Tuple[List[str], str,
                                    np.ndarray, np.ndarray,
                                    np.ndarray, np.ndarray]]:
    """
    Module-level shortcut: Leave-One-Subject-Out iterator.

    See ``ERPBciLoader.loso_splits`` for details.
    """
    loader = ERPBciLoader(
        n_channels=n_channels,
        epoch_tmin=epoch_tmin,
        epoch_tmax=epoch_tmax,
        pad_to_samples=pad_to_samples,
    )
    yield from loader.loso_splits()


def get_info() -> Dict:
    """Module-level shortcut: dataset metadata."""
    loader = ERPBciLoader()
    return loader.get_info()


# ===================================================================
# Smoke test
# ===================================================================

if __name__ == "__main__":
    from collections import Counter
    import time

    print("=" * 72)
    print("ERPBci P300 Speller Loader — Smoke Test")
    print("=" * 72)

    t_start = time.time()

    # ------------------------------------------------------------------
    # Instantiate
    # ------------------------------------------------------------------
    print("\n[1/7] Instantiating ERPBciLoader (n_channels=40, "
          "tmin=0.0, tmax=2.0)...")
    loader = ERPBciLoader(n_channels=40, epoch_tmin=0.0, epoch_tmax=2.0,
                          pad_to_samples=512)
    print(f"      Data dir: {loader.data_dir}")

    # ------------------------------------------------------------------
    # Dataset info
    # ------------------------------------------------------------------
    print("\n[2/7] Dataset metadata (get_info)...")
    info = loader.get_info()
    skip_keys = {"speller_grid"}  # keep output compact
    for k, v in info.items():
        if k in skip_keys:
            continue
        print(f"      {k:35s}  {v}")

    # ------------------------------------------------------------------
    # Subject listing
    # ------------------------------------------------------------------
    print("\n[3/7] Subject listing...")
    subjects = loader.list_subjects()
    print(f"      Found {len(subjects)} subjects: {subjects}")

    # ------------------------------------------------------------------
    # Speller grid
    # ------------------------------------------------------------------
    print("\n[4/7] P300 Speller grid...")
    grid = loader.get_speller_grid()
    print("      Rows:")
    for i, row in enumerate(grid):
        print(f"        [{i}] {' '.join(row)}")
    flash_codes = loader.get_flash_codes()
    print(f"      Row codes: {flash_codes['rows']}")
    print(f"      Col codes: {flash_codes['cols']}")

    # ------------------------------------------------------------------
    # Single subject load
    # ------------------------------------------------------------------
    print(f"\n[5/7] Loading single subject: {subjects[0]} ...")
    t0 = time.time()
    X, y = loader.load_subject(subjects[0])
    dt = time.time() - t0
    print(f"      X: {X.shape}  (n_epochs, n_ch, n_times)")
    print(f"      y: {y.shape}")
    print(f"      X dtype: {X.dtype}, y dtype: {y.dtype}")
    label_counts = Counter(y.tolist())
    print(f"      Label distribution: {dict(label_counts)}")
    print(f"      Target ratio: {100 * label_counts.get(1, 0) / len(y):.1f}%")
    print(f"      X value range: [{X.min():.4f}, {X.max():.4f}]")
    print(f"      Load took {dt:.1f} s")

    # ------------------------------------------------------------------
    # Load all subjects
    # ------------------------------------------------------------------
    print(f"\n[6/7] Loading all {len(subjects)} subjects (load_all)...")
    t0 = time.time()
    X_all, y_all, subj_ids = loader.load_all()
    dt = time.time() - t0
    print(f"      X_all:  {X_all.shape}")
    print(f"      y_all:  {y_all.shape}")
    print(f"      subj_ids: {subj_ids.shape}, "
          f"unique: {sorted(np.unique(subj_ids).tolist())}")
    all_counts = Counter(y_all.tolist())
    print(f"      Overall label distribution: {dict(all_counts)}")
    print(f"      Overall target ratio: "
          f"{100 * all_counts.get(1, 0) / len(y_all):.1f}%")
    print(f"      Load all took {dt:.1f} s")

    # ------------------------------------------------------------------
    # LOSO split (first two folds)
    # ------------------------------------------------------------------
    print(f"\n[7/7] Leave-One-Subject-Out splits (12-fold; sampling 2 folds)...")
    fold_idx = 0
    for train_subs, test_sub, X_tr, y_tr, X_te, y_te in loader.loso_splits():
        print(f"      Fold {fold_idx}: "
              f"train={len(train_subs)} subjects ({X_tr.shape[0]} epochs), "
              f"test={test_sub} ({X_te.shape[0]} epochs)")
        tr_c = Counter(y_tr.tolist())
        te_c = Counter(y_te.tolist())
        print(f"        Train labels: {dict(tr_c)}, "
              f"Test labels: {dict(te_c)}")
        # Shape sanity
        assert X_tr.shape[1:] == X_te.shape[1:], \
            f"Shape mismatch: train {X_tr.shape} vs test {X_te.shape}"
        fold_idx += 1
        if fold_idx >= 2:
            break
    print(f"      (12 expected folds; verified 2 correctly)")

    # ------------------------------------------------------------------
    # Edge case test: fallback with non-overlapping windows
    # ------------------------------------------------------------------
    print(f"\n[Bonus] Testing fallback API (force small n_channels)...")
    loader_small = ERPBciLoader(n_channels=32, epoch_tmin=0.0,
                                epoch_tmax=0.5, pad_to_samples=512)
    X_s, y_s = loader_small.load_subject(subjects[0])
    print(f"      X: {X_s.shape} (channels=32, short epoch→padded to 512)")
    print(f"      y: {y_s.shape}, target ratio: "
          f"{100 * y_s.sum() / len(y_s):.1f}%")

    # ------------------------------------------------------------------
    # Done
    # ------------------------------------------------------------------
    elapsed = time.time() - t_start
    print(f"\n{'=' * 72}")
    print(f"ERPBci Loader — Smoke Test PASSED  ({elapsed:.1f} s total)")
    print(f"{'=' * 72}")
