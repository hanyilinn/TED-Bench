"""Classical and spatial-filtering EEG denoising baselines."""
from __future__ import annotations

import copy
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt

from mtb_eeg.denoiser.base import BaseDenoiser

DEFAULT_TASK_BANDPASS: Dict[str, Tuple[float, float]] = {
    "mi": (1.0, 40.0),
    "sleep": (0.3, 35.0),
    "emotion": (4.0, 45.0),
    "ssvep": (6.0, 90.0),
}


class IdentityDenoiser(BaseDenoiser):
    """Pass-through reference baseline returning the input unchanged."""

    name = "Identity"
    mode = "blind"
    spatial = "single_channel"
    causal = True

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del sfreq, artifact_type, channel_names, task
        return np.asarray(x, dtype=np.float32).copy()


class BandpassNotchDenoiser(BaseDenoiser):
    """Zero-phase Butterworth bandpass + optional power-line notch filter."""

    name = "BandpassNotch"
    mode = "blind"
    spatial = "single_channel"
    causal = False

    def __init__(
        self,
        lowcut: Optional[float] = None,
        highcut: Optional[float] = None,
        notch_hz: Optional[float] = 50.0,
        notch_q: float = 30.0,
        order: int = 4,
        task_bandpass: Optional[Dict[str, Tuple[float, float]]] = None,
        name: str = "BandpassNotch",
    ) -> None:
        self.name = name
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_hz = notch_hz
        self.notch_q = float(notch_q)
        self.order = int(order)
        self.task_bandpass = dict(DEFAULT_TASK_BANDPASS)
        if task_bandpass:
            self.task_bandpass.update(task_bandpass)

    def _band_for(self, sfreq: float, task: Optional[str]) -> Tuple[float, float]:
        if self.lowcut is not None and self.highcut is not None:
            lo, hi = float(self.lowcut), float(self.highcut)
        elif task and task.lower() in self.task_bandpass:
            lo, hi = self.task_bandpass[task.lower()]
        else:
            lo, hi = (1.0, 40.0)
        nyq = 0.5 * float(sfreq)
        hi = min(hi, nyq * 0.96)
        lo = max(lo, 1e-3)
        if lo >= hi:
            raise ValueError(f"Invalid bandpass ({lo}, {hi}) for sfreq={sfreq}")
        return lo, hi

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, channel_names
        arr = np.asarray(x, dtype=np.float64)
        nyq = 0.5 * float(sfreq)
        lo, hi = self._band_for(sfreq, task)
        sos = butter(self.order, [lo / nyq, hi / nyq], btype="band", output="sos")
        out = sosfiltfilt(sos, arr, axis=-1)
        if self.notch_hz is not None and 0.0 < float(self.notch_hz) < nyq * 0.96:
            b, a = iirnotch(float(self.notch_hz) / nyq, self.notch_q)
            out = filtfilt(b, a, out, axis=-1)
        return out.astype(np.float32)


class WaveletBayesDenoiser(BaseDenoiser):
    """Per-channel PyWavelets db1 soft BayesShrink thresholding (exact MTB-EEG v1 parity)."""

    name = "WaveletBayes"
    mode = "blind"
    spatial = "single_channel"
    causal = False

    def __init__(self, wavelet: str = "db1", chunk_size: int = 256, name: str = "WaveletBayes") -> None:
        self.name = name
        self.wavelet = wavelet
        self.chunk_size = int(chunk_size)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del sfreq, artifact_type, channel_names, task
        import pywt

        arr = np.asarray(x)
        if not np.isfinite(arr).all():
            raise ValueError("Nonfinite input to WaveletBayesDenoiser")
        flat = arr.reshape(-1, arr.shape[-1])
        out = np.empty_like(flat, dtype=np.float32)
        for i in range(0, len(flat), self.chunk_size):
            trace = flat[i : i + self.chunk_size].astype(np.float64)
            coeff = pywt.wavedec(trace, self.wavelet, mode="symmetric", axis=-1)
            sigma = np.median(np.abs(coeff[-1]), axis=-1, keepdims=True) / 0.6744897501960817
            result = [coeff[0]]
            for detail in coeff[1:]:
                var = np.maximum(np.mean(detail ** 2, axis=-1, keepdims=True) - sigma ** 2, 0.0)
                threshold = np.divide(sigma ** 2, np.sqrt(var), out=np.full_like(var, np.inf), where=var > 0)
                result.append(np.sign(detail) * np.maximum(np.abs(detail) - threshold, 0.0))
            out[i : i + len(trace)] = pywt.waverec(result, self.wavelet, mode="symmetric", axis=-1)[
                ..., : arr.shape[-1]
            ]
        return out.reshape(arr.shape)


class ASRDenoiser(BaseDenoiser):
    """Multi-channel Artifact Subspace Reconstruction (MEEGkit ASR) with train-only calibration."""

    name = "ASR"
    mode = "blind"
    spatial = "multi_channel"
    causal = False
    requires_calibration = True

    def __init__(
        self,
        cutoff: float = 5.0,
        win_len: float = 0.5,
        win_overlap: float = 0.66,
        calibration_seconds: float = 60.0,
        method: str = "euclid",
        estimator: str = "scm",
        name: str = "ASR",
    ) -> None:
        self.name = name
        self.cutoff = float(cutoff)
        self.win_len = float(win_len)
        self.win_overlap = float(win_overlap)
        self.calibration_seconds = float(calibration_seconds)
        self.method = method
        self.estimator = estimator
        self._fitted = None
        self._fitted_sfreq: Optional[float] = None
        self._fitted_channels: Optional[int] = None

    def fit_calibration(
        self,
        clean_calibration: np.ndarray,
        sfreq: float,
        channel_names: Optional[Sequence[str]] = None,
    ) -> None:
        del channel_names
        try:
            from meegkit.asr import ASR
        except ImportError as exc:
            raise ImportError(
                "ASRDenoiser requires 'meegkit' and 'pyriemann'. Install with `pip install meegkit pyriemann`."
            ) from exc

        cal = np.asarray(clean_calibration, dtype=np.float64)
        if cal.ndim == 3:
            if cal.shape[1] < 2:
                raise ValueError("ASRDenoiser requires multi-channel EEG (C >= 2)")
            cal_2d = cal.transpose(1, 0, 2).reshape(cal.shape[1], -1)
        elif cal.ndim == 2:
            if cal.shape[0] < 2:
                raise ValueError("ASRDenoiser requires multi-channel EEG (C >= 2)")
            cal_2d = cal
        else:
            raise ValueError(f"Expected [N, C, T] or [C, T] calibration array, got {cal.shape}")

        max_samples = int(round(self.calibration_seconds * float(sfreq)))
        if cal_2d.shape[1] > max_samples:
            cal_2d = cal_2d[:, :max_samples]

        model = ASR(
            sfreq=float(sfreq),
            cutoff=self.cutoff,
            win_len=self.win_len,
            win_overlap=self.win_overlap,
            method=self.method,
            estimator=self.estimator,
        )
        model.fit(cal_2d)
        if not getattr(model, "_fitted", False):
            raise RuntimeError("MEEGkit ASR failed to enter fitted state")
        self._fitted = model
        self._fitted_sfreq = float(sfreq)
        self._fitted_channels = int(cal_2d.shape[0])

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, channel_names, task
        arr = np.asarray(x, dtype=np.float64)
        if arr.shape[1] < 2:
            raise ValueError("ASRDenoiser is a multi-channel method and cannot run on single-channel EEG")
        if self._fitted is None:
            raise RuntimeError("ASRDenoiser must be calibrated on clean training data via fit_calibration() first")
        if self._fitted_channels != arr.shape[1]:
            raise ValueError(f"ASR calibrated for {self._fitted_channels} channels, got {arr.shape[1]}")
        model = copy.deepcopy(self._fitted)
        out = model.transform(arr)
        return np.asarray(out, dtype=np.float32)


class ICAICLabelDenoiser(BaseDenoiser):
    """Multi-channel ICA + ICLabel automatic artifact rejection baseline."""

    name = "ICA_ICLabel"
    mode = "blind"
    spatial = "multi_channel"
    causal = False

    def __init__(
        self,
        reject_labels: Sequence[str] = (
            "eye blink",
            "muscle artifact",
            "heart beat",
            "line noise",
            "channel noise",
        ),
        prob_threshold: float = 0.7,
        max_components: Optional[int] = None,
        random_state: int = 20261102,
        max_iter: int = 200,
        max_fit_seconds: float = 60.0,
        name: str = "ICA_ICLabel",
    ) -> None:
        self.name = name
        self.reject_labels = tuple(reject_labels)
        self.prob_threshold = float(prob_threshold)
        self.max_components = max_components
        self.random_state = int(random_state)
        self.max_iter = int(max_iter)
        self.max_fit_seconds = float(max_fit_seconds)

    def denoise(
        self,
        x: np.ndarray,
        sfreq: float,
        artifact_type: Optional[str] = None,
        channel_names: Optional[Sequence[str]] = None,
        task: Optional[str] = None,
    ) -> np.ndarray:
        del artifact_type, task
        try:
            import mne
            from mne_icalabel import label_components
        except ImportError as exc:
            raise ImportError(
                "ICAICLabelDenoiser requires 'mne' and 'mne-icalabel'. "
                "Install with `pip install mne mne-icalabel`."
            ) from exc

        arr = np.asarray(x, dtype=np.float64)
        n_trials, n_ch, n_t = arr.shape
        if n_ch < 8:
            raise ValueError(f"ICAICLabelDenoiser requires at least 8 channels, got {n_ch}")
        if not channel_names or len(channel_names) != n_ch:
            raise ValueError("ICAICLabelDenoiser requires standard 10-20/10-10 channel_names matching C")

        ch_names = [str(c).strip() for c in channel_names]
        info = mne.create_info(ch_names=ch_names, sfreq=float(sfreq), ch_types="eeg")
        montage = mne.channels.make_standard_montage("standard_1005")
        def _make_raw(trials: np.ndarray):
            cont = trials.transpose(1, 0, 2).reshape(n_ch, -1)
            r = mne.io.RawArray(cont * 1e-6, info, verbose="ERROR")
            r.set_montage(montage, match_case=False, on_missing="ignore", verbose="ERROR")
            r.set_eeg_reference("average", projection=False, verbose="ERROR")
            return r

        raw = _make_raw(arr)
        h_freq = min(100.0, 0.48 * float(sfreq))

        # Bound ICA cost: fit on an evenly strided trial subset (~max_fit_seconds),
        # then apply the learned unmixing to the full recording.
        max_trials = max(1, int(self.max_fit_seconds * float(sfreq) // n_t))
        if n_trials > max_trials:
            idx = np.unique(np.linspace(0, n_trials - 1, max_trials).round().astype(int))
            raw_fit = _make_raw(arr[idx])
        else:
            raw_fit = raw
        raw_filt = raw_fit.copy().filter(l_freq=1.0, h_freq=h_freq, verbose="ERROR")

        n_comp = min(n_ch - 1, self.max_components) if self.max_components else (n_ch - 1)
        ica = mne.preprocessing.ICA(
            n_components=n_comp,
            method="infomax",
            fit_params={"extended": True},
            max_iter=self.max_iter,
            random_state=self.random_state,
            verbose="ERROR",
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-convergence on degenerate data must not abort
            ica.fit(raw_filt, verbose="ERROR")
        ic_labels = label_components(raw_filt, ica, method="iclabel")
        exclude = [
            idx
            for idx, (lbl, prob) in enumerate(zip(ic_labels["labels"], ic_labels["y_pred_proba"]))
            if lbl in self.reject_labels and float(prob) >= self.prob_threshold
        ]
        ica.exclude = exclude
        cleaned = raw.copy()
        ica.apply(cleaned, verbose="ERROR")
        out_cont = cleaned.get_data() * 1e6
        return out_cont.reshape(n_ch, n_trials, n_t).transpose(1, 0, 2).astype(np.float32)
