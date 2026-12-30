"""Single-channel sleep-staging data loader + deterministic fold plans.

Data source: already-processed 100 Hz / 30 s / 5-class npz for two datasets under
``<data>`` (read-only):

  sleepedf78 : sleepEDF_78/eeg_fpz_pzoz/SC*.npz
               153 recordings / 78 persons (75 persons have two nights, 3 have one).
               x (n,2,3000) float32 [V]; ch0 = "EEG Fpz-Cz", ch1 = "EEG Pz-Oz".
  mass_ss3   : MASS-SS3/eeg_fpz_cz/01-03-*.npz
               62 recordings / 62 persons (one night each).
               x (n,3000) float32 [uV]; channel = "EEG C3-LER".

Both store y in 0..4 = W/N1/N2/N3/REM (same semantics). Amplitude units differ
(V vs uV); this loader normalises to micro-volt for both.

Person/night parsing (deterministic, filename-only):
  sleepedf78 : "SC{d4}{L}{d}" -> person = int(d4)//10, night = int(d4)%10,
               letter L marks the two-night cohort suffix (E/F/G).
  mass_ss3   : "01-03-{seq4}-PSG" -> person = int(seq4); nights not recorded.

Deterministic fold plans (no RNG, subject-wise, all defined in this module):
  sleepedf78 subject_wise : 10 folds. 78 persons sorted ascending, cut into 10
      contiguous blocks (8x8 + 2x7). Fold f: test = block f, val = block (f+1)%10,
      train = the other 8 blocks. Every person is test once, val once.
  mass_ss3   subject_wise : 31 folds. 62 persons sorted ascending, cut into 31
      blocks of 2. Fold f: test = block f, val = block (f+1)%31, train = the other
      29 blocks (58 persons / 2 val / 2 test).
  sleepedf78 cross_night  : within-person paradigm, one split per direction per
      two-night person: train = whole night A, test = whole night B (mirrored).
      MASS has a single night per person, so no cross-night plan.
"""
from __future__ import annotations

from mtb_eeg.config import paths
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

FS = 100
EPOCH_POINTS = 3000
N_CLASSES = 5
STAGE_NAMES = {0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}

# Canonical single decode channel per dataset (index into the source npz x axis 1).
DECODE_CHANNEL = {
    "sleepedf78": {"name": "EEG Fpz-Cz", "index": 0},
    "mass_ss3": {"name": "EEG C3-LER", "index": None},  # x is already 1-channel
}
# Source units -> micro-volt scale.
UNIT_SCALE = {"sleepedf78": 1e6, "mass_ss3": 1.0}

SOURCE_ROOT = paths().data_root / "sleep"
SOURCE_SUBDIR = {
    "sleepedf78": "sleepEDF_78/eeg_fpz_pzoz",
    "mass_ss3": "MASS-SS3/eeg_fpz_cz",
}

SUBJECT_WISE_FOLDS = {"sleepedf78": 10, "mass_ss3": 31}
DATASETS = tuple(SOURCE_SUBDIR)

_REC_RE = {
    "sleepedf78": re.compile(r"^SC(\d{4})([A-Z])(\d)$"),
    "mass_ss3": re.compile(r"^01-03-(\d{4})-PSG$"),
}


def source_dir(dataset: str) -> Path:
    _check_dataset(dataset)
    raw = SOURCE_ROOT / SOURCE_SUBDIR[dataset]
    if raw.is_dir() and any(raw.glob("*.npz")):
        return raw
    return paths().cache_root / "sleep_npz" / SOURCE_SUBDIR[dataset]


def _check_dataset(dataset: str) -> None:
    if dataset not in SOURCE_SUBDIR:
        raise ValueError(f"unknown sleep dataset {dataset!r}; expected {DATASETS}")


def list_recordings(dataset: str) -> List[str]:
    """Sorted recording stems (npz basename without extension)."""
    _check_dataset(dataset)
    stems = sorted(p.name[: -len(".npz")] for p in source_dir(dataset).glob("*.npz"))
    if not stems:
        raise FileNotFoundError(f"no npz found under {source_dir(dataset)}")
    return stems


def recording_info(dataset: str, recording: str) -> Dict[str, Any]:
    """Parse a recording stem into person/night/group metadata (deterministic)."""
    _check_dataset(dataset)
    match = _REC_RE[dataset].match(recording)
    if match is None:
        raise ValueError(f"cannot parse {dataset} recording stem: {recording!r}")
    if dataset == "sleepedf78":
        number, letter, night_digit = int(match.group(1)), match.group(2), int(match.group(3))
        person = number // 10
        return {
            "recording": recording, "person": person, "night": number % 10,
            "group_letter": letter, "n_nights": 2 if letter in ("E", "F", "G") else 1,
        }
    seq = int(match.group(1))
    return {"recording": recording, "person": seq, "night": 1, "group_letter": None,
            "n_nights": 1}


def subject_order(dataset: str) -> List[int]:
    """Ascending, de-duplicated person ids (the canonical fold ordering)."""
    _check_dataset(dataset)
    seen: Dict[int, str] = {}
    for rec in list_recordings(dataset):
        info = recording_info(dataset, rec)
        seen.setdefault(info["person"], rec)
    return sorted(seen)


def recordings_of_person(dataset: str, person: int) -> List[str]:
    _check_dataset(dataset)
    out = []
    for rec in list_recordings(dataset):
        if recording_info(dataset, rec)["person"] == person:
            out.append(rec)
    return out


def _person_blocks(dataset: str) -> Tuple[List[int], List[List[int]]]:
    """Split the ordered persons into the contiguous fold blocks.

    Returns (block_sizes, blocks) with blocks[i] the sorted person list of block i.
    """
    persons = subject_order(dataset)
    n = len(persons)
    if dataset == "sleepedf78":
        k = SUBJECT_WISE_FOLDS[dataset]
        base, rem = divmod(n, k)            # 7, 8
        sizes = [base + 1] * rem + [base] * (k - rem)   # 8x8 + 7x2
    else:
        sizes = [2] * (n // 2)              # 31 x 2
    blocks: List[List[int]] = []
    idx = 0
    for size in sizes:
        blocks.append(persons[idx: idx + size])
        idx += size
    assert idx == n, (dataset, idx, n)
    return sizes, blocks


def _fold_lists(dataset: str) -> Tuple[List[List[int]], List[List[int]], List[List[int]]]:
    """Return parallel lists over folds of (train_persons, val_persons, test_persons)."""
    _, blocks = _person_blocks(dataset)
    k = len(blocks)
    train_list, val_list, test_list = [], [], []
    for f in range(k):
        test = list(blocks[f])
        val = list(blocks[(f + 1) % k])
        train = [p for i, blk in enumerate(blocks) if i not in (f, (f + 1) % k) for p in blk]
        train_list.append(train)
        val_list.append(val)
        test_list.append(test)
    return train_list, val_list, test_list


def subject_wise_folds(dataset: str) -> List[Dict[str, Any]]:
    """One entry per fold index 1..K with deterministic person lists."""
    train_list, val_list, test_list = _fold_lists(dataset)
    folds = []
    for f, (train, val, test) in enumerate(zip(train_list, val_list, test_list), start=1):
        assert not (set(test) & set(val))
        assert not (set(test) & set(train))
        assert not (set(val) & set(train))
        folds.append({
            "fold": f, "train_persons": train, "val_persons": val, "test_persons": test,
        })
    return folds


def subject_wise_fold_of_person(dataset: str, person: int) -> Optional[int]:
    """Fold index (1-based) in whose *test* block the person sits; None if absent."""
    for entry in subject_wise_folds(dataset):
        if person in entry["test_persons"]:
            return entry["fold"]
    return None


def cross_night_plan() -> Dict[str, Any]:
    """Within-person night plans for sleepedf78 (person -> two directions)."""
    _check_dataset("sleepedf78")
    persons = subject_order("sleepedf78")
    splits, skipped = [], []
    for person in persons:
        recs = recordings_of_person("sleepedf78", person)
        if len(recs) != 2:
            skipped.append({"person": person, "recordings": recs, "reason": "single_night"})
            continue
        # rec stems encode night via number % 10; order by night ascending.
        recs_sorted = sorted(
            recs, key=lambda r: recording_info("sleepedf78", r)["night"])
        night_a, night_b = recs_sorted
        fold = subject_wise_fold_of_person("sleepedf78", person)
        splits.append({
            "person": person, "train_recording": night_a, "test_recording": night_b,
            "direction": "N1", "subject_wise_init_fold": fold,
        })
        splits.append({
            "person": person, "train_recording": night_b, "test_recording": night_a,
            "direction": "N2", "subject_wise_init_fold": fold,
        })
    return {"splits": splits, "skipped_persons": skipped}


def load_recording(
    dataset: str, recording: str, verify: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Load one recording as single-channel micro-volt epochs.

    Returns (X (n, EPOCH_POINTS) float32 uV, y (n,) int32 0..4, meta dict).
    """
    _check_dataset(dataset)
    path = source_dir(dataset) / f"{recording}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing source npz: {path}")
    with np.load(path, allow_pickle=False) as z:
        x = np.asarray(z["x"])
        y = np.asarray(z["y"])
    chan = DECODE_CHANNEL[dataset]
    if chan["index"] is None:
        x1 = np.ascontiguousarray(x, dtype=np.float32)
    else:
        x1 = np.ascontiguousarray(x[:, chan["index"], :], dtype=np.float32)
    if UNIT_SCALE[dataset] != 1.0:
        x1 = (x1 * UNIT_SCALE[dataset]).astype(np.float32, copy=False)
    y = y.astype(np.int32, copy=False)
    if len(x1) != len(y) or x1.shape[1] != EPOCH_POINTS:
        raise ValueError(f"unexpected geometry for {recording}: x{x1.shape} y{len(y)}")
    if not set(np.unique(y)).issubset(set(range(N_CLASSES))):
        raise ValueError(f"unexpected labels for {recording}: {np.unique(y)}")
    meta = recording_info(dataset, recording)
    meta.update({
        "source_path": str(path), "n_epochs": int(len(y)),
        "class_counts": [int(v) for v in np.bincount(y, minlength=N_CLASSES)],
        "channel": chan["name"], "unit": "uV", "unit_scale": float(UNIT_SCALE[dataset]),
    })
    return x1, y, meta


def person_recording_ids(dataset: str) -> Dict[int, List[str]]:
    out: Dict[int, List[str]] = {}
    for rec in list_recordings(dataset):
        out.setdefault(recording_info(dataset, rec)["person"], []).append(rec)
    for key in out:
        out[key].sort()
    return out


def _selfcheck() -> None:
    print("== sleepedf78 ==")
    persons = subject_order("sleepedf78")
    print("persons:", len(persons), persons[0], "..", persons[-1])
    for entry in subject_wise_folds("sleepedf78"):
        f = entry["fold"]
        assert len(entry["test_persons"]) in (7, 8) and len(entry["val_persons"]) in (7, 8)
        print(f"  fold {f:02d}: train {len(entry['train_persons']):2d}  "
              f"val {len(entry['val_persons'])}  test {len(entry['test_persons'])}",
              "person_ok")
    cn = cross_night_plan()
    print("cross-night splits:", len(cn["splits"]), "skipped:", len(cn["skipped_persons"]))
    assert len(cn["skipped_persons"]) == 3
    d = cn["splits"][0]
    print("sample split:", d)

    print("== mass_ss3 ==")
    mp = subject_order("mass_ss3")
    print("persons:", len(mp), mp[0], "..", mp[-1])
    for entry in subject_wise_folds("mass_ss3"):
        assert len(entry["test_persons"]) == 2
        assert len(entry["val_persons"]) == 2
        assert len(entry["train_persons"]) == 58
    print("mass folds:", len(subject_wise_folds("mass_ss3")))
    print("OK")


if __name__ == "__main__":
    _selfcheck()
