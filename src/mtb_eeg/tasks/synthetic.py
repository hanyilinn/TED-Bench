"""Portable zero-data synthetic benchmark adapter covering all 4 MTB-EEG tasks (CPU CI/quickstart)."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mtb_eeg.metrics.utility import score_predictions
from mtb_eeg.tasks.base import SplitBundle, TaskAdapter

_SYNTH_SPECS = {
    "mi": {"dataset": "synthetic_mi", "sfreq": 256.0, "n_ch": 8, "n_t": 512, "n_cls": 4, "metric": "balanced_accuracy", "endpoint": "MI"},
    "sleep": {"dataset": "synthetic_sleep", "sfreq": 100.0, "n_ch": 1, "n_t": 500, "n_cls": 5, "metric": "macro_f1_fixed5", "endpoint": "sleep5"},
    "emotion": {"dataset": "synthetic_deap", "sfreq": 128.0, "n_ch": 8, "n_t": 512, "n_cls": 2, "metric": "macro_f1_fixed2", "endpoint": "V"},
    "ssvep": {"dataset": "synthetic_ssvep", "sfreq": 256.0, "n_ch": 8, "n_t": 512, "n_cls": 4, "metric": "balanced_accuracy", "endpoint": "SSVEP"},
}

_SYNTH_CHANNELS_8 = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"]


def _spectral_features(x: np.ndarray, sfreq: float) -> np.ndarray:
    power = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    freq = np.fft.rfftfreq(x.shape[-1], 1.0 / sfreq)
    bands = [(1.0, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, min(45.0, 0.49 * sfreq))]
    feats = []
    for lo, hi in bands:
        mask = (freq >= lo) & (freq < hi)
        if not mask.any():
            mask = np.ones_like(freq, dtype=bool)
        feats.append(np.log1p(power[..., mask].mean(axis=-1)))
    return np.stack(feats, axis=-1).reshape(len(x), -1)


def _fit_centroid_decoder(
    X_train: np.ndarray, y_train: np.ndarray, sfreq: float, classes: List[int]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = _spectral_features(X_train, sfreq)
    mean = z.mean(axis=0)
    scale = np.maximum(z.std(axis=0), 1e-8)
    z_norm = (z - mean) / scale
    centroids = np.stack([z_norm[y_train == c].mean(axis=0) for c in classes], axis=0)
    return mean, scale, centroids


def _predict_centroid(
    model: Tuple[np.ndarray, np.ndarray, np.ndarray], x: np.ndarray, sfreq: float, classes: List[int]
) -> np.ndarray:
    mean, scale, centroids = model
    z = (_spectral_features(x, sfreq) - mean) / scale
    idx = ((z[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=-1).argmin(axis=1)
    return np.asarray(classes)[idx]


def _synthetic_corrupt(x: np.ndarray, sfreq: float, artifact: str, snr_db: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(x.shape[-1], dtype=np.float64) / float(sfreq)
    base = rng.normal(size=x.shape)
    if artifact == "EOG":
        phase = rng.uniform(0.0, 2.0 * np.pi, size=x.shape[:-1] + (1,))
        noise = np.sin(2.0 * np.pi * 1.5 * t + phase)
    elif artifact == "ECG":
        amp = rng.uniform(0.7, 1.3, size=x.shape[:-1] + (1,))
        noise = np.exp(-(((np.mod(t, 0.8) - 0.15) / 0.035) ** 2)) * amp
    elif artifact == "motion":
        noise = np.cumsum(base, axis=-1)
        noise -= noise.mean(axis=-1, keepdims=True)
    elif artifact == "EMG":
        noise = base - np.roll(base, 1, axis=-1)
    else:
        raise ValueError(f"Unsupported artifact: {artifact}")
    sig_rms = np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=(1, 2), keepdims=True))
    noi_rms = np.maximum(np.sqrt(np.mean(noise ** 2, axis=(1, 2), keepdims=True)), 1e-12)
    scale = sig_rms / noi_rms * (10.0 ** (-float(snr_db) / 20.0))
    return (x + noise * scale).astype(np.float32)


class SyntheticTaskAdapter(TaskAdapter):
    """Self-contained synthetic task suite for fast CPU verification and user onboarding."""

    def __init__(self, task_name: str = "mi", n_subjects: int = 3, seed: int = 20261102) -> None:
        if task_name not in _SYNTH_SPECS:
            raise ValueError(f"Unknown synthetic task '{task_name}'. Choose from {list(_SYNTH_SPECS)}")
        self.task_name = task_name
        self.spec = _SYNTH_SPECS[task_name]
        self.n_subjects = int(n_subjects)
        self.seed = int(seed)

    def list_splits(
        self,
        dataset: Optional[str] = None,
        paradigm: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, str]]:
        del dataset, paradigm
        items = [
            {"dataset": self.spec["dataset"], "paradigm": "synthetic_cv", "split_id": f"S{i+1:02d}"}
            for i in range(self.n_subjects)
        ]
        return items[:limit] if limit is not None else items

    def _gen_trials(self, n: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        sfreq = self.spec["sfreq"]
        n_ch = self.spec["n_ch"]
        n_t = self.spec["n_t"]
        n_cls = self.spec["n_cls"]
        t = np.arange(n_t, dtype=np.float64) / sfreq
        y = np.arange(n) % n_cls
        x = np.zeros((n, n_ch, n_t), dtype=np.float32)
        for i, c in enumerate(y):
            freq = 3.0 + 4.5 * c if self.task_name == "sleep" else 7.0 + 4.0 * c
            for ch in range(n_ch):
                phase = rng.uniform(0.0, 2.0 * np.pi)
                x[i, ch] = (np.sin(2.0 * np.pi * freq * t + phase) + 0.35 * rng.normal(size=n_t)).astype(np.float32)
        return x, y

    def load_split(
        self,
        dataset: str,
        paradigm: str,
        split_id: str,
        protocols: Sequence[str] = ("frozen_clean", "noise_augmented"),
        device: str = "cuda:0",
    ) -> SplitBundle:
        del device
        idx = int(split_id.lstrip("S"))
        sfreq = float(self.spec["sfreq"])
        classes = list(range(int(self.spec["n_cls"])))
        metric = str(self.spec["metric"])

        X_train, y_train = self._gen_trials(60, self.seed + idx * 100 + 1)
        X_test, y_test = self._gen_trials(40, self.seed + idx * 100 + 2)

        evaluators: Dict[tuple, Callable[[np.ndarray], float]] = {}
        if "frozen_clean" in protocols:
            m_fc = _fit_centroid_decoder(X_train, y_train, sfreq, classes)
            evaluators[("SpectralCentroid", "frozen_clean")] = lambda arr, m=m_fc: score_predictions(
                y_test, _predict_centroid(m, arr, sfreq, classes), metric=metric, classes=classes
            )
        if "noise_augmented" in protocols:
            X_aug = X_train.copy()
            arts = ["EOG", "EMG", "ECG", "motion"]
            for j in range(0, len(X_aug), 2):
                art = arts[(j // 2) % len(arts)]
                X_aug[j : j + 1] = _synthetic_corrupt(X_train[j : j + 1], sfreq, art, 0.0, self.seed + idx * 100 + j)
            m_na = _fit_centroid_decoder(X_aug, y_train, sfreq, classes)
            evaluators[("SpectralCentroid", "noise_augmented")] = lambda arr, m=m_na: score_predictions(
                y_test, _predict_centroid(m, arr, sfreq, classes), metric=metric, classes=classes
            )

        def _corrupt(artifact: str, snr_db: float) -> np.ndarray:
            a_idx = ["EOG", "EMG", "ECG", "motion"].index(artifact)
            return _synthetic_corrupt(X_test, sfreq, artifact, snr_db, self.seed + idx * 1000 + a_idx * 17)

        ch_names = ["Fpz-Cz"] if self.spec["n_ch"] == 1 else list(_SYNTH_CHANNELS_8[: self.spec["n_ch"]])
        return SplitBundle(
            task=self.task_name,
            dataset=dataset,
            paradigm=paradigm,
            split_id=split_id,
            unit_id=split_id,
            sfreq=sfreq,
            metric=metric,
            measurement_domain=f"synthetic_{self.task_name}_{int(sfreq)}hz",
            X_clean=X_test,
            y_test=y_test,
            channel_names=ch_names,
            X_calibration=X_train[:20],
            classes=classes,
            endpoint=str(self.spec["endpoint"]),
            interface="native",
            evaluators=evaluators,
            corrupt_fn=_corrupt,
            metadata={"synthetic": True},
        )
