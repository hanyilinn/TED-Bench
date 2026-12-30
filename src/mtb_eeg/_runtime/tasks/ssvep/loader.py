"""SSVEP raw-data loaders for the two 40-class public datasets.

  ssvep_bench -> Nakanishi / Wang "Benchmark" (TNSRE 2015), 35 subjects.
                 Per-subject mat var `data` = [64, 1500, 40, 6] double with axes
                 (channel, time, target, block). fs=250, 6 s epoch (0.5 s pre-stim
                 + 5 s stimulus + 0.5 s). Top-level Freq_Phase.mat carries the
                 shared target order {freqs, phases}.
  ssvep_beta  -> Liu "BETA" (Front. Neurosci. 2020), 70 subjects. Per-subject mat
                 is a struct `data` with fields EEG and suppl_info. EEG =
                 [64, T, 4, 40] with axes (channel, time, block, condition);
                 T=750 (S1-15, 2 s stimulus) or T=1000 (S16-70, 3 s stimulus).
                 suppl_info.freqs gives the per-subject target frequencies.

Both files are MATLAB v5 so scipy.io.loadmat is sufficient. The value scale is
microvolts; blinks/artifacts reach +-2000 uV so the raw signal must be filtered.
Neither file stores channel labels; the posterior-9 montage used by the pipeline
comes from the standard 64-channel extended-10-20 layout these datasets record
(montage_rows -> labels below).
"""
from __future__ import annotations

from mtb_eeg.config import paths
import os
from typing import Tuple

import numpy as np
import scipy.io as sio

# ------------------------------------------------------------------------------
# Dataset geometry (shared by both datasets, verified offline).
# ------------------------------------------------------------------------------

FS = 250
STIM_ONSET_S = 0.5
LATENCY_S = 0.14  # visual latency added to the stimulus onset before decoding

# Posterior occipital montage used by both the FBCCA and CNN-Former decoders
# (0-based rows of the 64-channel array).
MONTAGE_ROWS = [47, 53, 54, 55, 56, 57, 60, 61, 62]
CHANNEL_NAMES = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]

# subject_index ranges are 1-based (S1..S35 / S1..S70), matching the files.
BENCH_SUBJECTS = 35
BETA_SUBJECTS = 70

DATA_ROOT = os.environ.get("SSVEP_DATA_ROOT", str(paths().data_root / "ssvep"))
BENCH_DIR = os.path.join(DATA_ROOT, "BenchData")
BETA_DIR = os.path.join(DATA_ROOT, "BETA")


def _unwrap(value):
    """Unwrap a length-1 numpy object array / matlab struct field."""
    while isinstance(value, np.ndarray) and value.dtype == object and value.size == 1:
        value = value.ravel()[0]
    return value


def list_subjects(dataset: str) -> list[int]:
    """Natural-order (S1 < S2 < ... < S10) subject indices for a dataset."""
    directory = BENCH_DIR if dataset == "ssvep_bench" else BETA_DIR
    indices = [
        int(name[1:].split(".")[0])
        for name in os.listdir(directory)
        if name.startswith("S") and name.endswith(".mat")
    ]
    return sorted(indices)


def load_bench_subject(
    subject: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Benchmark subject: data[ch,time,target,block] (64,1500,40,6), freqs[40]."""
    data = sio.loadmat(os.path.join(BENCH_DIR, f"S{subject}.mat"))["data"]
    freqs = np.asarray(
        sio.loadmat(os.path.join(BENCH_DIR, "Freq_Phase.mat"))["freqs"]
    ).ravel()
    return np.asarray(data), freqs


def load_beta_subject(
    subject: int,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """BETA subject: eeg[ch,time,block,condition] (64,T,4,40), freqs[40], stim_len."""
    mat = sio.loadmat(os.path.join(BETA_DIR, f"S{subject}.mat"))
    top = _unwrap(mat["data"])
    eeg = _unwrap(top["EEG"])
    info = _unwrap(top["suppl_info"])
    freqs = np.asarray(_unwrap(info["freqs"])).ravel()
    n_time = eeg.shape[1]
    stim_len = 2.0 if n_time <= 750 else 3.0  # S1-15 short stimulus group
    return np.asarray(eeg), freqs, stim_len


def stim_geometry(dataset: str, subject: int, n_time: int) -> dict:
    """Absolute-time stimulus geometry for one subject's trials."""
    stim_len = 5.0 if dataset == "ssvep_bench" else (2.0 if n_time <= 750 else 3.0)
    return {
        "onset_s": STIM_ONSET_S,
        "latency_s": LATENCY_S,
        "stim_len_s": stim_len,
        # Allow the small 0.14 s post-stimulus tail used by the original
        # CNN-Former random-crop range (onset+stim+latency).
        "crop_hi_s": STIM_ONSET_S + stim_len + LATENCY_S,
    }


if __name__ == "__main__":
    for subject in (1, 35):
        data, freqs = load_bench_subject(subject)
        print(
            f"bench S{subject}: data{data.shape} freqs "
            f"{freqs.min():.1f}-{freqs.max():.1f} n={len(freqs)}"
        )
    for subject in (1, 15, 16, 70):
        eeg, freqs, stim = load_beta_subject(subject)
        print(
            f"beta S{subject}: eeg{eeg.shape} freqs {freqs.min():.1f}-{freqs.max():.1f} "
            f"n={len(freqs)} stim={stim:.1f}s"
        )
    print("list bench subjects:", len(list_subjects("ssvep_bench")))
    print("list beta subjects:", len(list_subjects("ssvep_beta")))
