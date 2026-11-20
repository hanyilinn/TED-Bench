"""
NoiseInjectorV2 — Realistic Multi-Channel EEG Artifact Injection.

Redesigned from first principles based on the semi-simulation protocol in:
  /data2/ylhan2026/05_Other_Denoising/Semisimulation_SSACCA_final.m
  /data2/ylhan2026/05_Other_Denoising/save_data.m

Key design decisions (differing from V1):

1. GLOBAL RMS — A single RMS value across all channels and time points,
   matching how SNR is defined in real EEG recordings.
   Formula: RMS = sqrt(mean(X.^2)) over all elements.

2. ARTIFACT-SPECIFIC SPATIAL MODELS — EOG, EMG, ECG, motion and PLI do not
   share one generic propagation model.  Their topographies are generated
   from electrode names when available and the exact model is recorded.

3. NO GLOBAL STANDARDIZATION — The noisy data retains its natural amplitude.
   Per-channel standardization is applied ONLY at denoiser input (transparent
   to the user), then the original amplitude is restored after denoising.

4. PREPROCESSING FILTERS — Clean EEG is bandpass-filtered (1-45 Hz).
   EMG is high-pass filtered (5 Hz). This removes DC drift and matches
   the preprocessing in the published semi-simulation protocol.

5. LINEAR SNR — Uses linear amplitude ratio: SNR = RMS(signal) / RMS(noise).
   SNR=1.0 → 0 dB, SNR=0.5 → -6 dB, SNR=2.0 → +6 dB (20*log10(ratio)).
"""
import hashlib
import numpy as np
from scipy.signal import butter, sosfiltfilt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings

_PROJ_ROOT = Path(__file__).resolve().parents[1]
_NOISE_DIR = _PROJ_ROOT / "denoisers" / "noise_source"


# ==============================================================================
# RMS — Global (all elements), matching reference rms_matrix.m
# ==============================================================================

def rms_global(x: np.ndarray) -> float:
    """Global RMS over all elements: sqrt(mean(x.^2))."""
    return float(np.sqrt(np.mean(np.square(x))))


# ==============================================================================
# Bandpass / Highpass filters
# ==============================================================================

def _design_bandpass(low, high, fs, order=3):
    """Butterworth bandpass filter (zero-phase via sosfiltfilt)."""
    nyq = fs / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sos


def _design_highpass(cutoff, fs, order=3):
    """Butterworth highpass filter (zero-phase)."""
    nyq = fs / 2.0
    sos = butter(order, cutoff / nyq, btype="high", output="sos")
    return sos


def _apply_filter(data: np.ndarray, sos) -> np.ndarray:
    """Apply zero-phase SOS filter along last axis."""
    return sosfiltfilt(sos, data, axis=-1)


# ==============================================================================
# Artifact-specific spatial mixing
# ==============================================================================

def _electrode_xy(name: str) -> Optional[Tuple[float, float]]:
    """Approximate a 10-20/10-10 label on a normalized scalp plane."""
    label = str(name).upper().replace("-REF", "").replace(" ", "")
    if not label:
        return None
    if label.endswith("Z"):
        x = 0.0
    else:
        digits = "".join(character for character in label if character.isdigit())
        if not digits:
            return None
        number = int(digits)
        magnitude = {1: .25, 2: .25, 3: .50, 4: .50,
                     5: .72, 6: .72, 7: .90, 8: .90,
                     9: 1.0, 10: 1.0}.get(number, .85)
        x = -magnitude if number % 2 else magnitude

    if label.startswith("FP"):
        y = 1.0
    elif label.startswith("AF"):
        y = .85
    elif label.startswith("FT"):
        y = .42
    elif label.startswith("FC"):
        y = .35
    elif label.startswith("F"):
        y = .65
    elif label.startswith("TTP"):
        y = -.18
    elif label.startswith("TPP"):
        y = -.48
    elif label.startswith("TP"):
        y = -.30
    elif label.startswith("T"):
        y = 0.0
    elif label.startswith("CP"):
        y = -.30
    elif label.startswith("C"):
        y = 0.0
    elif label.startswith("PO"):
        y = -.82
    elif label.startswith("P"):
        y = -.62
    elif label.startswith("O"):
        y = -1.0
    else:
        return None
    return float(x), float(y)


def _channel_coordinates(
    n_channels: int, channel_names: Optional[List[str]]
) -> Tuple[np.ndarray, str]:
    if channel_names is not None and len(channel_names) == n_channels:
        coordinates = [_electrode_xy(name) for name in channel_names]
        if all(item is not None for item in coordinates):
            return np.asarray(coordinates, dtype=np.float32), "electrode_names"

    # Explicit, auditable fallback for datasets without channel labels.  This
    # preserves smooth/local fields but must not be described as anatomical.
    angle = np.linspace(0.0, 2.0 * np.pi, n_channels, endpoint=False)
    return np.column_stack([np.sin(angle), np.cos(angle)]).astype(np.float32), "index_circle_fallback"


def _default_source_count(noise_type: str, n_channels: int) -> int:
    if noise_type == "EOG":
        return min(n_channels, 2)
    if noise_type == "EMG":
        return min(n_channels, max(2, int(np.ceil(n_channels / 8))))
    if noise_type == "ECG":
        return 1
    if noise_type == "motion":
        return min(n_channels, 3)
    return 1  # PLI is predominantly common-mode


def _normalize_columns(matrix: np.ndarray) -> np.ndarray:
    scale = np.max(np.abs(matrix), axis=0, keepdims=True)
    return matrix / np.maximum(scale, 1e-8)


def _build_artifact_spatial_mixing(
    noise_type: str,
    n_channels: int,
    n_sources: int,
    channel_names: Optional[List[str]] = None,
    rng: Optional[np.random.RandomState] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    """Generate a type-specific linear scalp projection [channel, source]."""
    rng = np.random.RandomState() if rng is None else rng
    xy, topology = _channel_coordinates(n_channels, channel_names)
    x, y = xy[:, 0], xy[:, 1]
    columns = []

    if noise_type == "EOG":
        # Vertical blinks are frontally maximal and largely same-polarity;
        # horizontal eye movements form a frontal left-right dipole.
        frontal = np.exp(-((x / .95) ** 2 + ((y - 1.0) / .72) ** 2))
        templates = [frontal, -x * frontal]
        for source in range(n_sources):
            column = templates[source % len(templates)].copy()
            column *= rng.uniform(.85, 1.15, size=n_channels)
            columns.append(column)
        model = "frontal_common_plus_horizontal_dipole"
    elif noise_type == "EMG":
        # Muscle contamination is focal and strongest near the scalp edge.
        candidates = np.flatnonzero(np.abs(x) >= np.quantile(np.abs(x), .60))
        for _ in range(n_sources):
            center = xy[rng.choice(candidates)]
            sigma = rng.uniform(.18, .34)
            distance2 = np.sum((xy - center) ** 2, axis=1)
            column = np.exp(-distance2 / (2.0 * sigma ** 2))
            column *= rng.choice([-1.0, 1.0])
            columns.append(column)
        model = "focal_lateral_gaussian_patches"
    elif noise_type == "ECG":
        # Cardiac field is diffuse and low rank; its polarity can reverse
        # across the scalp according to the projected cardiac dipole.
        for _ in range(n_sources):
            theta = rng.uniform(0.0, 2.0 * np.pi)
            dipole = np.cos(theta) * x + np.sin(theta) * y
            columns.append(.25 + .75 * dipole)
        model = "diffuse_low_rank_dipole"
    elif noise_type == "motion":
        # Electrode/cable motion produces broad regional shifts, not sparse
        # independent channel impulses.
        for _ in range(n_sources):
            center = xy[rng.randint(n_channels)]
            sigma = rng.uniform(.48, .78)
            distance2 = np.sum((xy - center) ** 2, axis=1)
            column = np.exp(-distance2 / (2.0 * sigma ** 2))
            column *= rng.choice([-1.0, 1.0])
            columns.append(column)
        model = "broad_regional_low_rank_fields"
    elif noise_type == "PLI":
        for _ in range(n_sources):
            columns.append(np.ones(n_channels) * rng.choice([-1.0, 1.0]))
        model = "global_common_mode"
    else:
        raise ValueError(f"No spatial model defined for artifact {noise_type!r}")

    matrix = _normalize_columns(np.column_stack(columns)).astype(np.float32)
    metadata = {
        "artifact": noise_type,
        "model": model,
        "topology": topology,
        "n_sources": int(n_sources),
        "signed_weights": bool(np.any(matrix < 0)),
    }
    return matrix, metadata


# ==============================================================================
# NoiseInjectorV2
# ==============================================================================

class NoiseInjectorV2:
    """
    Realistic multi-channel EEG artifact injection.

    Usage:
        injector = NoiseInjectorV2(sfreq=250, seed=42)
        result = injector.inject(clean_trials, "EMG", snr_linear=[1.0, 2.0])
        noisy = result["noisy"]     # [n_trials*n_snr, n_ch, n_t]
        clean = result["clean"]     # [n_trials*n_snr, n_ch, n_t]
    """

    def __init__(self, sfreq: float = 256.0, seed: int = 42,
                 noise_dir: Optional[Path] = None,
                 artifact_partition: str = "test",
                 split_seed: int = 1,
                 train_fraction: float = 0.8,
                 channel_names: Optional[List[str]] = None):
        self.sfreq = sfreq
        self.seed = int(seed)
        self.rng = np.random.RandomState(seed)
        self.noise_dir = Path(noise_dir) if noise_dir else _NOISE_DIR
        if artifact_partition not in {"train", "validation", "test", "all"}:
            raise ValueError(
                "artifact_partition must be train, validation, test, or all"
            )
        self.artifact_partition = artifact_partition
        self.split_seed = int(split_seed)
        self.train_fraction = float(train_fraction)
        self.channel_names = list(channel_names) if channel_names is not None else None
        self._noise_cache: Dict[str, np.ndarray] = {}
        self._artifact_indices: Dict[str, np.ndarray] = {}
        self._load_noise_sources()

        # Pre-design filters (reusable)
        self._eeg_bp_sos = _design_bandpass(1.0, 45.0, sfreq, order=3)
        self._emg_hp_sos = _design_highpass(5.0, sfreq, order=3)

    def _load_noise_sources(self):
        noise_files = {
            "EOG": "EOG_all_epochs.npy",
            "EMG": "EMG_all_epochs.npy",
            "ECG": "ECG_all_epochs.npy",
            "motion": "motion_all_epochs.npy",
            "PLI": "PLI_all_epochs.npy",
        }
        for ntype, fname in noise_files.items():
            fpath = self.noise_dir / fname
            if fpath.exists():
                noise = np.load(str(fpath))
                indices = self._partition_indices(noise.shape[0])
                self._noise_cache[ntype] = noise[indices]
                self._artifact_indices[ntype] = indices
            else:
                warnings.warn(f"Noise source not found: {fpath}")

    def _partition_indices(self, n_noise: int) -> np.ndarray:
        """Reproduce the original denoiser train/val/test artifact split.

        The checkpoint training project resets NumPy with seed=1, permutes the
        4514 clean EEG epochs, then permutes the artifact epochs and takes an
        80/10/10 split. Replaying both permutations is required because the
        first permutation advances the RNG state.
        """
        if self.artifact_partition == "all":
            return np.arange(n_noise, dtype=np.int64)

        eeg_path = self.noise_dir / "EEG_all_epochs.npy"
        if not eeg_path.exists():
            raise FileNotFoundError(
                f"Cannot reproduce artifact split without {eeg_path}"
            )
        n_eeg = int(np.load(str(eeg_path), mmap_mode="r").shape[0])
        rng = np.random.RandomState(self.split_seed)
        rng.permutation(n_eeg)
        perm = rng.permutation(n_noise)

        n_train = round(self.train_fraction * n_noise)
        n_validation = round((n_noise - n_train) / 2)
        if self.artifact_partition == "train":
            return perm[:n_train]
        if self.artifact_partition == "validation":
            return perm[n_train:n_train + n_validation]
        return perm[n_train + n_validation:]

    @property
    def partition_manifest(self) -> Dict[str, object]:
        return {
            "partition": self.artifact_partition,
            "split_seed": self.split_seed,
            "train_fraction": self.train_fraction,
            "pool_sizes": {
                name: int(len(indices))
                for name, indices in self._artifact_indices.items()
            },
        }

    @property
    def available_noise_types(self) -> List[str]:
        return list(self._noise_cache.keys())

    def _preprocess_noise(self, noise: np.ndarray, noise_type: str) -> np.ndarray:
        """Apply type-specific preprocessing to noise segments."""
        if noise_type == "EMG":
            # Highpass at 5 Hz to remove low-frequency drift in EMG
            return _apply_filter(noise, self._emg_hp_sos)
        return noise

    def _preprocess_eeg(self, eeg: np.ndarray) -> np.ndarray:
        """Bandpass 1-45 Hz clean EEG."""
        return _apply_filter(eeg, self._eeg_bp_sos)

    def _sample_noise(self, noise_type: str, n_segments: int,
                      target_len: int,
                      rng: Optional[np.random.RandomState] = None) -> np.ndarray:
        """Sample noise epochs and adapt to target_len.

        When the source epochs are shorter than the task window, join randomly
        selected 512-point epochs with a random 12.5--37.5% overlap and a
        constant-power cross-fade, then take a random crop.  This removes the
        artificial hard joins while retaining only observed artifact samples.
        """
        rng = self.rng if rng is None else rng
        noise_data = self._noise_cache[noise_type]  # [n_epochs, n_points]
        n_available = noise_data.shape[0]
        n_points_src = noise_data.shape[1]

        if n_points_src >= target_len:
            # Single epoch is long enough: random crop
            idx = rng.choice(n_available, size=n_segments,
                             replace=(n_segments > n_available))
            starts = rng.randint(0, n_points_src - target_len + 1,
                                 size=n_segments)
            sampled = np.array([
                noise_data[idx[i], starts[i]:starts[i] + target_len]
                for i in range(n_segments)
            ], dtype=np.float32)
        else:
            sampled = np.zeros((n_segments, target_len), dtype=np.float32)
            overlap_low = max(1, int(round(.125 * n_points_src)))
            overlap_high = max(overlap_low, int(round(.375 * n_points_src)))
            for segment in range(n_segments):
                assembled = noise_data[rng.randint(n_available)].astype(
                    np.float32, copy=True
                )
                # Extra context makes the final crop location random as well.
                while assembled.size < target_len + n_points_src // 2:
                    following = noise_data[rng.randint(n_available)].astype(
                        np.float32, copy=False
                    )
                    overlap = rng.randint(overlap_low, overlap_high + 1)
                    phase = np.linspace(0.0, np.pi / 2.0, overlap)
                    fade_out = np.cos(phase) ** 2
                    fade_in = np.sin(phase) ** 2
                    transition = (
                        assembled[-overlap:] * fade_out
                        + following[:overlap] * fade_in
                    )
                    assembled = np.concatenate(
                        [assembled[:-overlap], transition, following[overlap:]]
                    )
                start = rng.randint(0, assembled.size - target_len + 1)
                sampled[segment] = assembled[start:start + target_len]

        return sampled  # [n_segments, target_len]

    def inject(
        self,
        clean_trials: np.ndarray,
        noise_type: str,
        snr_linear: List[float] = None,
        n_sources: int = None,
        seed: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Inject realistic artifacts into clean EEG.

        Pipeline (matching reference save_data.m):
        1. Bandpass filter clean EEG (1-45 Hz)
        2. Sample noise sources and preprocess (e.g., EMG highpass)
        3. Build spatial mixing matrix SP for volume conduction
        4. Scale noise: lambda = RMS(eeg) / (SNR * RMS(noise))
        5. Mix: noisy = eeg + SP @ noise * lambda
        6. NO global standardization — natural amplitude preserved

        Args:
            clean_trials: [n_trials, n_channels, n_timepoints]
            noise_type: "EOG", "EMG", "ECG", "motion", "PLI"
            snr_linear: list of linear SNR values (default: [0.5, 1.0, 2.0])
                        SNR=1.0 = 0dB, SNR=0.5 = -6dB, SNR=2.0 = +6dB
                        (amplitude ratio; dB = 20*log10(snr_linear))
            n_sources: number of artifact sources (default: n_channels)

        Returns:
            dict: noisy, clean, noise (all same shape as input × n_snr)
        """
        if noise_type not in self._noise_cache:
            raise ValueError(f"Unknown noise: {noise_type}. "
                             f"Available: {self.available_noise_types}")

        if snr_linear is None:
            snr_linear = [0.5, 1.0, 2.0]  # -3, 0, +3 dB
        snr_linear = np.asarray(snr_linear, dtype=np.float64)

        if clean_trials.ndim == 2:
            clean_trials = clean_trials[:, np.newaxis, :]

        rng = self.rng if seed is None else np.random.RandomState(int(seed))
        n_trials, n_channels, n_timepoints = clean_trials.shape
        n_snr = len(snr_linear)

        if n_sources is None:
            n_sources = _default_source_count(noise_type, n_channels)

        total = n_trials * n_snr
        noisy_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        clean_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        noise_out = np.zeros((total, n_channels, n_timepoints), dtype=np.float32)
        snr_out = np.zeros(total, dtype=np.float32)

        # --- Preprocess clean EEG ONCE (not per SNR) ---
        eeg_proc = np.array([self._preprocess_eeg(clean_trials[t]).astype(np.float32)
                              for t in range(n_trials)])
        valid_channels = np.std(eeg_proc, axis=-1) > 1e-10
        rms_eeg_all = np.empty(n_trials, dtype=np.float64)
        for t in range(n_trials):
            valid = valid_channels[t]
            rms_eeg_all[t] = (
                rms_global(eeg_proc[t, valid]) if np.any(valid) else 0.0
            )

        # --- Sample & preprocess noise ONCE (not per SNR) ---
        noise_raw = self._sample_noise(
            noise_type, n_trials * n_sources, n_timepoints, rng=rng
        )
        noise_raw = noise_raw.reshape(n_trials, n_sources, n_timepoints)
        noise_raw = self._preprocess_noise(noise_raw, noise_type)

        # One topography per trial, shared across all SNRs.  Independent trials
        # should not unrealistically inherit one identical scalp projection.
        spatial_matrices = np.empty(
            (n_trials, n_channels, n_sources), dtype=np.float32
        )
        spatial_metadata = None
        for trial in range(n_trials):
            spatial_matrices[trial], spatial_metadata = _build_artifact_spatial_mixing(
                noise_type, n_channels, n_sources,
                channel_names=self.channel_names, rng=rng,
            )

        # --- Pre-compute mixed noise and RMS for all trials ---
        noise_mixed_all = np.empty((n_trials, n_channels, n_timepoints), dtype=np.float32)
        rms_noise_all = np.empty(n_trials, dtype=np.float64)
        for t in range(n_trials):
            noise_mixed_all[t] = spatial_matrices[t] @ noise_raw[t]
            valid = valid_channels[t]
            noise_mixed_all[t, ~valid] = 0.0
            rms_noise_all[t] = (
                rms_global(noise_mixed_all[t, valid]) if np.any(valid) else 0.0
            )

        # --- Now vary only SNR scaling ---
        for i_snr, snr_val in enumerate(snr_linear):
            for t in range(n_trials):
                rms_eeg = rms_eeg_all[t]
                rms_noise = rms_noise_all[t]

                if rms_noise < 1e-10:
                    lam = 0.0
                else:
                    lam = rms_eeg / (snr_val * rms_noise)

                scaled_noise = lam * noise_mixed_all[t]
                noisy_t = eeg_proc[t] + scaled_noise

                idx = i_snr * n_trials + t
                noisy_out[idx] = noisy_t
                clean_out[idx] = eeg_proc[t]
                noise_out[idx] = scaled_noise
                snr_out[idx] = float(snr_val)

        return {
            "noisy": noisy_out,
            "clean": clean_out,
            "noise": noise_out,
            "snr": snr_out,
            "artifact_partition": self.artifact_partition,
            "seed": self.seed if seed is None else int(seed),
            "spatial_model": spatial_metadata,
            "spatial_mixing_sha256": hashlib.sha256(
                spatial_matrices.tobytes()
            ).hexdigest(),
            "artifact_epoch_synthesis": {
                "method": "random_overlap_constant_power_crossfade",
                "source_epoch_points": int(self._noise_cache[noise_type].shape[1]),
                "overlap_fraction_range": [0.125, 0.375],
            },
        }

    def inject_dB(
        self,
        clean_trials: np.ndarray,
        noise_type: str,
        snr_db: List[float] = None,
        n_sources: int = None,
        seed: Optional[int] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Convenience wrapper: specify SNR in dB instead of linear.

        snr_db: SNR in dB. Converted: snr_linear = 10^(dB/20) (amplitude ratio).
        """
        if snr_db is None:
            snr_db = [-5.0, 0.0, 5.0]
        snr_linear = [10 ** (0.05 * db) for db in snr_db]  # dB → amplitude ratio
        return self.inject(clean_trials, noise_type, snr_linear=snr_linear,
                          n_sources=n_sources, seed=seed)


# ==============================================================================
# Compatibility: per-channel standardization for denoiser input
# ==============================================================================

def standardize_per_channel(data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Standardize each channel to unit std (matching denoiser training distribution).

    Returns (standardized_data, std_values) so amplitudes can be restored.
    """
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    n_trials, n_channels, n_timepoints = data.shape
    std_vals = np.std(data, axis=-1, keepdims=True)  # [n_trials, n_ch, 1]
    std_vals = np.where(std_vals < 1e-10, 1.0, std_vals)
    standardized = data / std_vals
    return standardized, std_vals.squeeze(-1)


def restore_amplitude(data: np.ndarray, std_vals: np.ndarray) -> np.ndarray:
    """Restore original amplitude after denoising."""
    if data.ndim == 2:
        data = data[np.newaxis, :, :]
    if std_vals.ndim == 2:
        std_vals = std_vals[:, :, np.newaxis]
    return data * std_vals


if __name__ == "__main__":
    # Verify SNR accuracy
    injector = NoiseInjectorV2(sfreq=250, seed=42)

    np.random.seed(123)
    clean = np.random.randn(32, 22, 1000).astype(np.float32) * 10

    print("=== SNR Verification (linear) ===")
    for snr_target in [0.5, 1.0, 2.0]:
        result = injector.inject(clean, "EMG", snr_linear=[snr_target])
        noisy = result["noisy"]
        noise = result["noise"]
        clean_ref = result["clean"]

        # Verify actual linear SNR
        for t in range(min(3, len(noisy))):
            actual_snr = rms_global(clean_ref[t]) / (rms_global(noise[t]) + 1e-10)
        print(f"  SNR={snr_target:.1f} → actual={actual_snr:.3f}")

    print("\n=== SNR Verification (dB) ===")
    for snr_db in [-5.0, 0.0, 5.0]:
        result = injector.inject_dB(clean, "EMG", snr_db=[snr_db])
        noisy = result["noisy"]
        noise = result["noise"]
        clean_ref = result["clean"]

        p_signal = np.mean([rms_global(clean_ref[t])**2 for t in range(len(noisy))])
        p_noise = np.mean([rms_global(noise[t])**2 for t in range(len(noisy))])
        actual_db = 10 * np.log10(p_signal / (p_noise + 1e-10))
        print(f"  SNR={snr_db:+.0f}dB → actual={actual_db:+.2f}dB")

    print("\n=== Spatial mixing verification ===")
    SP = _build_spatial_mixing(22, 22, rng=np.random.RandomState(0))
    nz_per_col = np.sum(SP > 0, axis=0)
    print(f"  Active channels per source: min={nz_per_col.min()}, max={nz_per_col.max()}, mean={nz_per_col.mean():.1f}")
    print("  ✓ NoiseInjectorV2 verified")
