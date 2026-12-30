"""
Controlled Artifact Injection for Task-Oriented EEG Denoising Benchmark.

Takes clean task EEG trials and injects realistic physiological artifacts
(EOG, EMG, ECG, motion) at controlled SNR levels.

Source noise data comes from the EEGDenoiseNet framework:
  - EOG: ocular artifacts
  - EMG: muscle artifacts
  - ECG: cardiac artifacts
  - motion: movement artifacts

Noise injection follows the same protocol as in data_pre.py:
  1. Randomly sample noise segments
  2. Scale noise to achieve target SNR
  3. Add to clean EEG: noisy = clean + coeff * noise
  4. Standardize (divide by std of noisy signal)

Supports both:
  - Per-channel independent noise injection
  - Multi-SNR batch generation (11 levels from -5 to +5 dB)
"""
import os
import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, List
import warnings

_PROJ_ROOT = Path(__file__).resolve().parents[1]
from mtb_eeg.config import paths

# Default SNR levels (dB), as used in EEGDenoiseNet training
DEFAULT_SNR_LEVELS = np.linspace(-5.0, 5.0, num=11)
DEFAULT_TRAIN_SNR_RANGE = (-5.2, 5.2)


def get_rms(signal: np.ndarray) -> float:
    """Root Mean Square of a 1D signal."""
    return np.sqrt(np.mean(np.square(signal)))


class NoiseInjector:
    """
    Inject realistic artifacts into clean EEG at controlled SNR levels.

    Usage:
        injector = NoiseInjector()
        noisy_eeg, clean_eeg, noise_eeg, snr_values = injector.inject(
            clean_trials, noise_type="EOG", snr_db=[-2, 0, 2]
        )
    """

    def __init__(self, noise_dir: Optional[Path] = None, seed: int = 42):
        self.noise_dir = Path(noise_dir) if noise_dir else paths().cache_root / "denoisers" / "noise_source"
        self.rng = np.random.RandomState(seed)
        self._noise_cache: Dict[str, np.ndarray] = {}
        self._load_noise_sources()

    def _load_noise_sources(self):
        """Load all available noise source segments."""
        noise_files = {
            "EOG": "EOG_all_epochs.npy",
            "EMG": "EMG_all_epochs.npy",
            "ECG": "ECG_all_epochs.npy",
            "motion": "motion_all_epochs.npy",
            "PLI": "PLI_all_epochs.npy",
        }
        for noise_type, fname in noise_files.items():
            fpath = self.noise_dir / fname
            if fpath.exists():
                self._noise_cache[noise_type] = np.load(str(fpath))
                print(f"  Loaded {noise_type}: {self._noise_cache[noise_type].shape}")
            else:
                warnings.warn(f"Noise source not found: {fpath}")

    @property
    def available_noise_types(self) -> List[str]:
        return list(self._noise_cache.keys())

    def _sample_noise_segments(self, noise_type: str, n_segments: int,
                               segment_len: int) -> np.ndarray:
        """Sample n_segments noise epochs of length segment_len."""
        noise_data = self._noise_cache[noise_type]  # [n_epochs, time_points]
        n_available = noise_data.shape[0]

        # Truncate or pad to segment_len
        if noise_data.shape[1] > segment_len:
            start = self.rng.randint(0, noise_data.shape[1] - segment_len)
            noise_cropped = noise_data[:, start:start + segment_len]
        else:
            # Pad with zeros if noise is shorter
            pad_width = segment_len - noise_data.shape[1]
            noise_cropped = np.pad(noise_data, ((0, 0), (0, pad_width)))

        # Randomly sample n_segments
        idx = self.rng.choice(n_available, size=n_segments, replace=(n_segments > n_available))
        return noise_cropped[idx, :]  # [n_segments, segment_len]

    def inject(
        self,
        clean_trials: np.ndarray,
        noise_type: str,
        snr_db: List[float] = None,
        per_channel: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Inject noise into clean EEG trials.

        Args:
            clean_trials: [n_trials, n_channels, time_points] or [n_trials, time_points]
            noise_type: "EOG", "EMG", "ECG", "motion", "PLI"
            snr_db: list of SNR levels in dB. If None, uses DEFAULT_SNR_LEVELS (11 levels)
            per_channel: if True, inject different noise to each channel independently

        Returns:
            dict with keys:
              - noisy: [n_trials * n_snr, ...] — noisy EEG
              - clean: [n_trials * n_snr, ...] — aligned clean EEG
              - noise: [n_trials * n_snr, ...] — injected noise component
              - snr: [n_trials * n_snr] — SNR values (dB)
        """
        if noise_type not in self._noise_cache:
            raise ValueError(f"Unknown noise type: {noise_type}. "
                             f"Available: {self.available_noise_types}")

        if snr_db is None:
            snr_db = DEFAULT_SNR_LEVELS
        snr_db = np.asarray(snr_db)

        # Handle single-channel input
        squeeze_output = False
        if clean_trials.ndim == 2:
            clean_trials = clean_trials[:, np.newaxis, :]  # [N, 1, T]
            squeeze_output = True

        n_trials, n_channels, n_timepoints = clean_trials.shape
        n_snr = len(snr_db)

        snr_linear = 10 ** (0.05 * snr_db)  # dB → linear

        # Allocate output arrays
        total = n_trials * n_snr
        noisy_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        clean_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        noise_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        snr_out = np.zeros(total, dtype=np.float32)

        for i_snr, snr_lin in enumerate(snr_linear):
            # Sample noise for all trials at this SNR
            if per_channel:
                noise_segments = self._sample_noise_segments(
                    noise_type, n_trials * n_channels, n_timepoints
                ).reshape(n_trials, n_channels, n_timepoints)
            else:
                noise_segments = self._sample_noise_segments(
                    noise_type, n_trials, n_timepoints
                )[:, np.newaxis, :]  # [N, 1, T]
                noise_segments = np.repeat(noise_segments, n_channels, axis=1)

            # Scale noise per trial per channel to achieve target SNR
            for t in range(n_trials):
                for ch in range(n_channels):
                    clean_rms = get_rms(clean_trials[t, ch, :])
                    noise_rms = get_rms(noise_segments[t, ch, :])
                    if noise_rms < 1e-10:
                        coeff = 0.0
                    else:
                        coeff = clean_rms / (noise_rms * snr_lin)
                    noise_segments[t, ch, :] *= coeff

            # Create noisy signal
            noisy_segments = clean_trials + noise_segments

            # Standardize: divide by std of noisy signal (as in data_pre.py)
            for t in range(n_trials):
                std_val = np.std(noisy_segments[t])
                if std_val > 1e-10:
                    noisy_segments[t] /= std_val
                    clean_trials_std = clean_trials[t] / std_val
                    noise_segments_std = noise_segments[t] / std_val
                else:
                    clean_trials_std = clean_trials[t]
                    noise_segments_std = noise_segments[t]

                idx = i_snr * n_trials + t
                noisy_out[idx] = noisy_segments[t]
                clean_out[idx] = clean_trials_std
                noise_out[idx] = noise_segments_std
                snr_out[idx] = snr_db[i_snr]

        if squeeze_output:
            noisy_out = noisy_out.squeeze(1)
            clean_out = clean_out.squeeze(1)
            noise_out = noise_out.squeeze(1)

        return {
            "noisy": noisy_out,
            "clean": clean_out,
            "noise": noise_out,
            "snr": snr_out,
        }

    def inject_random_snr(
        self,
        clean_trials: np.ndarray,
        noise_type: str,
        snr_range: Tuple[float, float] = (-5.2, 5.2),
        per_channel: bool = True,
    ) -> Dict[str, np.ndarray]:
        """
        Inject noise at random SNR levels (for training set simulation).

        Args:
            snr_range: (min_dB, max_dB) uniform range

        Returns same dict format as inject().
        """
        n_trials = clean_trials.shape[0]
        snr_db = self.rng.uniform(snr_range[0], snr_range[1], n_trials).tolist()
        return self.inject(clean_trials, noise_type, snr_db, per_channel)


def create_noise_conditions(
    injector: NoiseInjector,
    clean_trials: np.ndarray,
    noise_types: List[str] = None,
    snr_levels: List[float] = None,
) -> Dict[str, Dict]:
    """
    Create all noise conditions for a benchmark experiment.

    Returns:
        {(noise_type, snr_db): {"noisy": ..., "clean": ..., "noise": ..., "snr": ...}}
    """
    if noise_types is None:
        noise_types = injector.available_noise_types
    if snr_levels is None:
        snr_levels = DEFAULT_SNR_LEVELS

    conditions = {}
    for ntype in noise_types:
        result = injector.inject(clean_trials, ntype, snr_levels)
        for i, snr_val in enumerate(snr_levels):
            # Extract the i-th SNR slice
            n_trials = clean_trials.shape[0]
            idx_start = i * n_trials
            idx_end = (i + 1) * n_trials
            key = (ntype, round(float(snr_val), 1))
            conditions[key] = {
                "noisy": result["noisy"][idx_start:idx_end],
                "clean": result["clean"][idx_start:idx_end],
                "noise": result["noise"][idx_start:idx_end],
                "snr": result["snr"][idx_start:idx_end],
            }
    return conditions


if __name__ == "__main__":
    injector = NoiseInjector()
    print(f"\nAvailable noise types: {injector.available_noise_types}")

    # Smoke test
    clean = np.random.randn(32, 22, 1000).astype(np.float32)
    result = injector.inject(clean, "EOG", snr_db=[0.0])
    print(f"Clean: {clean.shape} → Noisy: {result['noisy'].shape}")
    print(f"SNR check: target=0dB, actual SNRs={result['snr'][:5]}...")
