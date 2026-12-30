"""Shared MASS test-fold and fixed five-class scoring conventions."""
import numpy as np

ODD_FOLDS = tuple(f"fold_{i:02d}" for i in range(1, 30, 2))
STAGES = ("W", "N1", "N2", "N3", "REM")


def epoch_persons(runtime, loader, dataset, spec, rec_ids):
    # Match load_test_only -> _assemble, where rec_id enumerates recordings.
    expected = spec["entry"]["test_persons"]
    recordings = runtime._recordings_of_persons(dataset, expected)
    lookup = np.array([loader.recording_info(dataset, r)["person"] for r in recordings])
    if not np.array_equal(np.unique(rec_ids), np.arange(len(lookup))) or set(lookup) != set(expected):
        raise ValueError("Recording IDs disagree with the sleep split")
    return lookup[rec_ids]


def stage_f1(cm):
    """Rows are true stages. Absent stages contribute zero, just like sklearn."""
    counts = cm.sum(axis=-1) + cm.sum(axis=-2)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), counts,
                     out=np.zeros_like(counts, dtype=float), where=counts > 0)


def person_matrices(y, pred, persons, macro_f1):
    ids, index = np.unique(persons, return_inverse=True)
    cm = np.bincount(index * 25 + y * 5 + pred, minlength=len(ids) * 25).reshape(-1, 5, 5)
    if not abs(stage_f1(cm.sum(axis=0)).mean() - macro_f1) < 1e-6:
        raise ValueError("Per-person matrices disagree with fold macro_f1")
    return {str(pid): matrix.tolist() for pid, matrix in zip(ids, cm)}
