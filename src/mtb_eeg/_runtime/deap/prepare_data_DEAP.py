"""Convert trusted official DEAP Python records. Subject IDs are zero based."""
import json
import pickle
from pathlib import Path

import numpy as np
from . import run_emotion_deap_v1 as base

SPEC = json.loads(Path(__file__).with_name("deap_protocol_extension.json").read_text())
EVAL = tuple(SPEC["subjects"])
DEV = tuple(SPEC["development_subjects"])
ORDER = "Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz Fp2 AF4 Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2".split()


def convert(data, ratings):
    if ratings.ndim != 2 or ratings.shape[0] != 40 or ratings.shape[1] < 2:
        raise ValueError("Expected DEAP valence and arousal ratings for 40 trials")
    if data.ndim != 3 or data.shape[0] != 40 or data.shape[1] < 32 or data.shape[-1] != 8064:
        raise ValueError("Expected DEAP 40 trials with 63 seconds at 128 Hz")
    x = np.asarray(data[:, [ORDER.index(c) for c in base.CHANNELS], 384:], np.float32)
    if not np.isfinite(x).all() or not np.isfinite(ratings[:, :2]).all():
        raise ValueError("Non-finite DEAP input")
    return base.continuous_to_segments(x), (ratings[:, :2] > 5).astype(np.int64)


def prepare(raw, out, subjects=EVAL):
    from ..benchmark_v1.deap_extension import assert_splits
    folds = json.loads(Path(__file__).with_name("trial_splits.json").read_text())
    for sub in subjects:
        path = raw / f"s{sub+1:02d}.dat"
        if not path.is_file():
            raise FileNotFoundError(path)
        import h5py
        with path.open("rb") as stream:
            record = pickle.load(stream, encoding="latin1")
        x, labels = convert(record["data"], record["labels"])
        cache = out / "cache" / f"sub{sub:02d}"
        cache.mkdir(parents=True, exist_ok=True)
        for j, ep in enumerate(("V", "A")):
            p = base.source_file(out, ep, sub)
            p.parent.mkdir(parents=True, exist_ok=True)
            with h5py.File(p, "w") as h:
                h["data"] = x[:, :, None]
                h["label"] = np.repeat(labels[:, j, None], 15, axis=1)
            np.save(cache / f"labels_{ep}.npy", labels[:, j])
        np.save(cache / "clean.npy", base.segments_to_continuous(base.clean_filter(x)))
        splits = folds.get(str(sub), {})
        for family in splits.values():
            assert_splits(family)
        (cache / "manifest.json").write_text(json.dumps({"splits": splits}))
    (out / "subjects.json").write_text(json.dumps({"development": DEV, "evaluation": EVAL}))
