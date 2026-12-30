"""Local artifact preparation. Never infer historical window order from count."""
import json
import hashlib
import re
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

HERE = Path(__file__).parent
REF = json.loads((HERE/"artifact_reference.json").read_text())
CT_SHA = "6288fdf8fe82d98459aaa0b5e9ed9fcf8c566b31af4fb244c78d98e9b924e08e"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def split_indices(kind, n):
    rng = np.random.RandomState(1)
    rng.permutation(4514)
    perm = rng.permutation(n).astype("<i8")
    a = round(.8*n)
    b = a + round((n-a)/2)
    split = dict(train=perm[:a].tolist(), validation=perm[a:b].tolist(), test=perm[b:].tolist())
    ref = REF[kind]["split"]
    verified = (split["test"] == ref["test_indices"] and a == ref["train_count"]
                and b-a == ref["validation_count"]
                and hashlib.sha256(perm.tobytes()).hexdigest() == ref["full_permutation_i64_le_sha256"])
    return split, verified


def windows(signal, fs, motion=False):
    sos = (butter(4, [.1, 100], btype="bandpass", fs=fs, output="sos") if motion
           else butter(4, 45, btype="lowpass", fs=fs, output="sos"))
    x = resample_poly(sosfiltfilt(sos, signal), 256, fs)
    return x[:len(x)//512*512].reshape(-1, 512)


def rebuild(raw, kind):
    if kind == "ECG":
        import wfdb
        records = sorted((raw/"mitdb").rglob("*.hea"))
        if not records:
            raise FileNotFoundError("Expected MIT-BIH records (.hea, .dat) in mitdb/")
        chunks = []
        for record in records:
            x, info = wfdb.rdsamp(str(record.with_suffix("")), channels=[0])
            if info["fs"] != 360:
                raise ValueError("Expected 360 Hz MIT-BIH Arrhythmia records")
            chunks.append(windows(x[:, 0], 360))
        bank = np.concatenate(chunks)
        if len(bank) < 3600:
            raise ValueError("Insufficient MIT-BIH windows")
        return bank[np.random.RandomState(1).choice(len(bank), 3600, replace=False)]
    trials = sorted((raw/"motion").rglob("*.csv"),
                    key=lambda p: re.sub(r"\d+", lambda m: m[0].zfill(6), str(p)))
    if len(trials) not in (23, 24):
        raise ValueError("Extract EEG-csv.zip into motion/ (EEG trials only)")
    chunks = []
    for p in trials:
        x = np.genfromtxt(p, delimiter=",", usecols=(1, 2))
        if np.isnan(x[0]).all():
            x = x[1:]
        if not np.isfinite(x).all():
            raise ValueError(f"Missing EEG values in {p}")
        chunks.append(windows(x[:, 1]-x[:, 0], 2048, True))
    return np.concatenate(chunks)


def prepare(raw, cache, allow_unverified=False):
    out = cache / ("experimental_artifacts" if allow_unverified else "denoisers/noise_source")
    verified_banks = {}
    for kind, ref in REF.items():
        name = f"{kind}_all_epochs.npy"
        source = raw/name
        if source.is_file():
            sha = digest(source)
            x = np.load(source, allow_pickle=False)
            if kind == "ECG" and sha == CT_SHA:
                x = x[json.loads((HERE/"ecg_reorder.json").read_text())]
                sha = None
        elif kind in ("ECG", "motion"):
            x = rebuild(raw, kind)
            sha = None
        else:
            raise FileNotFoundError(source)
        if x.ndim != 2 or x.shape[1] != 512 or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"{name}: expected finite 2 s windows at 256 Hz")
        split, matches = split_indices(kind, len(x))
        if sha is None:
            import io
            buffer = io.BytesIO()
            np.save(buffer, x, allow_pickle=False)
            sha = hashlib.sha256(buffer.getbuffer()).hexdigest()
        exact = matches and sha == ref["sha256"]
        if not exact and not allow_unverified:
            raise ValueError(f"{kind}: historical content or indices differ. Supply audited {name} "
                             "or use --allow-unverified for an isolated experimental cache.")
        verified_banks[name] = (source, x, sha, dict(split=split, sha256=sha,
                                indices_verified=matches, historical_match=exact))
    out.mkdir(parents=True, exist_ok=True)
    import shutil
    report = {}
    for name, (src, x, sha, entry) in verified_banks.items():
        target = out/name
        if src.is_file() and digest(src) == sha:
            if src.resolve() != target.resolve():
                shutil.copyfile(src, target)
        else:
            np.save(target, x, allow_pickle=False)
        if digest(target) != sha:
            raise ValueError(f"Output verification failed: {name}")
        report[name] = entry
    (out/"indices.json").write_text(json.dumps(report))
    return out
