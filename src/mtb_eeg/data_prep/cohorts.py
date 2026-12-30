"""Build caches from official datasets without fitting decoders."""
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io import savemat, loadmat
from scipy.signal import resample_poly

from mtb_eeg.config import ensure_runtime_on_path


def gdf_trials(volts, cues, labels):
    """Cue at trial onset + 2 s. Keep all trials, including marked artifacts."""
    if volts.shape[0] < 22 or len(labels) != len(cues) or not len(cues):
        raise ValueError("Expected 22 EEG channels and one label per cue")
    if not np.isin(labels, [1, 2, 3, 4]).all():
        raise ValueError("BCIC labels must be 1..4")
    if any(i < 0 or i + 1000 > volts.shape[-1] for i in cues):
        raise ValueError("Incomplete four-second cue interval")
    x = np.stack([volts[:22, i:i+1000] for i in cues], axis=-1)
    if not np.isfinite(x).all():
        raise ValueError("Missing EEG samples in cue interval")
    return {"EEG_data": (x * 1e6).astype("float32"),
            "label": np.asarray(labels, dtype=float).reshape(-1, 1)}


def convert_gdf(path, target, evaluation=False):
    import mne
    with mne.io.read_raw_gdf(path, preload=False, verbose=False) as raw:
        if hasattr(raw, "ch_names"):
            from .._runtime.tasks.mi_bci.loader import CHANNEL_NAMES
            eeg = [re.sub(r"^EEG[- ]?", "", c, flags=re.I).strip().lower() for c in raw.ch_names[:22]]
            expected = [c.lower() for c in CHANNEL_NAMES]
            # The competition uses anonymous numeric names for a subset of electrodes.
            if len(eeg) != 22 or any(not a.isdigit() and a != b for a, b in zip(eeg, expected)):
                raise ValueError("BCIC-IV-2a requires the official Fz through POz channel order")
        if raw.info["sfreq"] != 250:
            raise ValueError("BCIC-IV-2a needs 250 Hz GDF")
        ids = {"783": 783} if evaluation else {str(i): i for i in range(769, 773)}
        ev, _ = mne.events_from_annotations(raw, event_id=ids, verbose=False)
        if len(ev) != 288:
            raise ValueError(f"{path}: expected 288 cue events, got {len(ev)}")
        labels = ev[:, 2] - 768
        if evaluation:
            label_file = path.with_suffix(".mat")
            if not label_file.is_file():
                raise FileNotFoundError(f"Put evaluation classlabel next to GDF: {label_file}")
            labels = loadmat(label_file)["classlabel"].ravel()
        mat = gdf_trials(raw.get_data(picks=list(range(22))), ev[:, 0]-raw.first_samp, labels)
    target.parent.mkdir(parents=True, exist_ok=True)
    savemat(target, mat)


def motor(raw, cache, openbmi=False):
    ensure_runtime_on_path()
    from .._runtime import run_clean_cross_session as mi
    from .._runtime.tasks.mi_bci.loader import BCIC2aLoader
    from .._runtime.tasks.openbmi_mi.loader import OpenBMIMILoader

    task = "openbmi_mi" if openbmi else "mi_bci"
    base = cache / "prepared_cache_clean_cross_session_v1"
    subjects = [f"S{i:02d}" for i in range(1, 55)] if openbmi else [f"A{i:02d}" for i in range(1, 10)]
    if openbmi:
        loader = OpenBMIMILoader(data_dir=raw)
    else:
        if not (raw / "A01/training.mat").is_file():
            dest = cache / "bcic_mat"
            for subject in subjects:
                for suffix, name in (("T", "training"), ("E", "evaluation")):
                    path = raw / f"{subject}{suffix}.gdf"
                    if not path.is_file():
                        raise FileNotFoundError(path)
                    convert_gdf(path, dest / subject / (name + ".mat"), suffix == "E")
            raw = dest
        for subject in subjects:
            for fname in ("training.mat", "evaluation.mat"):
                source = raw / subject / fname
                if not source.is_file():
                    raise FileNotFoundError(source)
                mat = loadmat(source, variable_names=["EEG_data", "label"])
                if (mat["EEG_data"].shape != (22,1000,288) or not np.isfinite(mat["EEG_data"]).all()
                        or mat["label"].shape != (288,1) or not np.isin(mat["label"], [1,2,3,4]).all()):
                    raise ValueError(f"Invalid BCIC montage, trial count or labels in {source}")
        loader = BCIC2aLoader(data_dir=raw)
    for sub in subjects:
        mi._prepare_cache(task, sub, base, True, loader=loader)
    if openbmi:
        from .._runtime.prepare_openbmi_sm20_cache import _build_subject_cache
        target = cache / "prepared_cache_clean_cross_session_sm20" / task
        _build_subject_cache(SimpleNamespace(cs_src=base/task, cs_dst=target, subjects=subjects))
    else:
        target = base/task
    folds = [subjects[i::5] for i in range(5)] if openbmi else [[s] for s in subjects]
    (target/"folds.json").write_text(json.dumps({"train_session": 1, "test_session": 2, "ft_test": folds}))


def ssvep(raw, cache, beta):
    ensure_runtime_on_path()
    from .._runtime import prepare_ssvep_cache_v1 as prep
    ds = "ssvep_beta" if beta else "ssvep_bench"
    count = 70 if beta else 35
    if not beta and not (raw / "Freq_Phase.mat").is_file():
        raise FileNotFoundError(raw / "Freq_Phase.mat")
    for i in range(1, count+1):
        if not (raw / f"S{i}.mat").is_file():
            raise FileNotFoundError(raw / f"S{i}.mat")
    attr = "BETA_DIR" if beta else "BENCH_DIR"
    previous = getattr(prep.ssvep, attr)
    try:
        setattr(prep.ssvep, attr, str(raw))
        for i in range(1, count+1):
            root = cache / "prepared_cache_ssvep_v1"
            dest = prep.build_subject_cache(ds, i, root)
            blocks = np.load(dest/"block_ids.npy", allow_pickle=False)
            last = int(blocks.max())
            split = {"fit": np.flatnonzero(blocks < last-1).tolist(),
                     "validation": np.flatnonzero(blocks == last-1).tolist(),
                     "test": np.flatnonzero(blocks == last).tolist()}
            if len(split["test"]) != 40 or len(split["validation"]) != 40:
                raise ValueError(f"Invalid blocks in {dest}")
            (dest/"split.json").write_text(json.dumps(split))
    finally:
        setattr(prep.ssvep, attr, previous)


STAGES = {"W": 0, "1": 1, "2": 2, "3": 3, "4": 3, "R": 4,
          "N1": 1, "N2": 2, "N3": 3, "REM": 4}


def sleep_epochs(volts, fs, annotations, mass=False):
    """Use scored, non-overlapping 30 s epochs. Preserve volts for Sleep-EDF."""
    if volts.shape[0] != (1 if mass else 2) or fs <= 0 or int(fs) != fs:
        raise ValueError("Unexpected sleep montage or rate")
    samples = resample_poly(volts, 100, int(fs), axis=-1) if fs != 100 else volts
    starts, labels = [], []
    for onset, duration, description in annotations:
        code = re.sub(r"^Sleep stage\s*", "", description.strip(), flags=re.I).upper()
        if code not in STAGES:
            continue
        for j in range(int(round(duration / 30))):
            i = round(onset * 100) + j*3000
            if 0 <= i <= samples.shape[1]-3000:
                starts.append(i)
                labels.append(STAGES[code])
    asleep = [i for i, y in zip(starts, labels) if y]
    if not asleep or any(b-a < 3000 for a,b in zip(starts, starts[1:])):
        raise ValueError("Invalid or missing sleep stage annotations")
    ids = [i for i,t in enumerate(starts) if mass or asleep[0]-180000 <= t <= asleep[-1]+180000]
    x = np.stack([samples[:, starts[i]:starts[i]+3000] for i in ids])
    if not np.isfinite(x).all():
        raise ValueError("Non-finite samples in scored sleep epochs")
    x = x[:, 0]*1e6 if mass else x
    return x.astype("float32"), np.asarray(labels, dtype="int32")[ids]


def convert_edf(psg, annotations, target, mass):
    import mne
    channels = ["EEG C3-LER"] if mass else ["EEG Fpz-Cz", "EEG Pz-Oz"]
    with mne.io.read_raw_edf(psg, include=channels, preload=False, verbose=False) as raw:
        ann = mne.read_annotations(annotations)
        offset = (ann.orig_time - raw.info["meas_date"]).total_seconds() if ann.orig_time and raw.info["meas_date"] else 0
        x,y = sleep_epochs(raw.get_data(picks=channels), raw.info["sfreq"],
                           zip(ann.onset + offset, ann.duration, ann.description), mass)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, x=x, y=y, fs=np.int64(100), ch_label=channels[0] if mass else channels)


def sleep(raw, cache):
    ensure_runtime_on_path()
    from .._runtime import prepare_sleep_cache_v1 as prep
    previous = prep.sleep.SOURCE_ROOT
    dest = cache / "prepared_cache_sleep_v1"
    try:
        prep.sleep.SOURCE_ROOT = raw
        for ds, count in (("sleepedf78", 153), ("mass_ss3", 62)):
            mass = ds == "mass_ss3"
            folder = raw / prep.sleep.SOURCE_SUBDIR[ds]
            if not any(folder.glob("*.npz")):
                folder = cache / "sleep_npz" / prep.sleep.SOURCE_SUBDIR[ds]
            for p in sorted(raw.rglob("01-03-*-PSG.edf" if mass else "SC*-PSG.edf")):
                target = folder / ((p.stem if mass else p.stem[:-4]) + ".npz")
                if target.exists():
                    continue
                pattern = p.stem[:-4]+"-Base.edf" if mass else p.name[:6]+"*-Hypnogram.edf"
                labels = list(raw.rglob(pattern))
                if len(labels)!=1:
                    raise FileNotFoundError(f"Expected one annotation file {pattern} under {raw}")
                convert_edf(p, labels[0], target, mass)
            if prep.sleep.source_dir(ds) != folder:
                raise ValueError("Sleep cache must match TED_BENCH_CACHE_DIR")
            ids = prep.sleep.list_recordings(ds)
            if len(ids)!=count:
                raise ValueError(f"{folder}: expected {count} recordings, got {len(ids)}")
            for rec in ids:
                with np.load(folder / (rec+".npz"), allow_pickle=False) as data:
                    expected = (3000,) if mass else (2,3000)
                    if (data["x"].shape[1:] != expected or int(data["fs"].item()) != 100
                            or data["y"].ndim != 1):
                        raise ValueError(f"Unexpected sleep geometry for {rec}")
                    if "ch_label" in data:
                        expected_labels = ["EEG C3-LER"] if mass else ["EEG Fpz-Cz", "EEG Pz-Oz"]
                        labels = data["ch_label"].astype(str).reshape(-1).tolist()
                        if [v.strip() for v in labels] != expected_labels:
                            raise ValueError(f"Unexpected montage for {rec}")
                prep.build_recording_index(ds, rec, dest)
        folds = prep.sleep.subject_wise_folds("mass_ss3")
        (dest/"folds_v2.json").write_text(json.dumps(folds[:29:2]))
    finally:
        prep.sleep.SOURCE_ROOT = previous
