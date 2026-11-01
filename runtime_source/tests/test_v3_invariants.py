import numpy as np

from protocols.experiment_v3 import _array_sha256, _clean_variant_mix
from utils.denoising_windows import denoise_overlap_add
from utils.noise_injector_v2 import (
    NoiseInjectorV2,
    _build_artifact_spatial_mixing,
    _default_source_count,
)


BCIC_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4", "C5", "C3", "C1",
    "Cz", "C2", "C4", "C6", "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]


def test_overlap_add_identity_has_no_seam_or_edge_error():
    rng = np.random.RandomState(7)
    signal = rng.randn(3, 4, 1024).astype(np.float32)
    reconstructed = denoise_overlap_add(
        signal, "unused", "EOG", "mi_bci", False, "cpu",
        inference_fn=lambda window: window,
    )
    np.testing.assert_allclose(reconstructed, signal, rtol=2e-6, atol=2e-6)
    assert np.max(np.abs(reconstructed[..., 511:513] - signal[..., 511:513])) < 2e-6


def test_overlap_add_supports_non_divisible_task_windows():
    signal = np.random.RandomState(8).randn(2, 3, 777).astype(np.float32)
    reconstructed = denoise_overlap_add(
        signal, "unused", "motion", "mi_bci", False, "cpu",
        inference_fn=lambda window: window,
    )
    assert reconstructed.shape == signal.shape
    np.testing.assert_allclose(reconstructed, signal, rtol=2e-6, atol=2e-6)


def test_512_point_artifact_epochs_are_joined_without_hard_jump():
    injector = NoiseInjectorV2.__new__(NoiseInjectorV2)
    injector.rng = np.random.RandomState(9)
    injector._noise_cache = {
        "EOG": np.linspace(0.0, 1.0, 512, dtype=np.float32)[None, :]
    }
    synthesized = injector._sample_noise("EOG", 2, 1024)
    assert synthesized.shape == (2, 1024)
    # A hard repeat would jump by ~1.0; cross-fading spreads the transition.
    assert np.max(np.abs(np.diff(synthesized, axis=-1))) < .02


def test_artifact_models_are_distinct_and_topology_aware():
    summaries = {}
    for noise_type in ("EOG", "EMG", "ECG", "motion", "PLI"):
        n_sources = _default_source_count(noise_type, len(BCIC_CHANNELS))
        matrix, metadata = _build_artifact_spatial_mixing(
            noise_type, len(BCIC_CHANNELS), n_sources,
            channel_names=BCIC_CHANNELS, rng=np.random.RandomState(11),
        )
        assert matrix.shape == (len(BCIC_CHANNELS), n_sources)
        assert np.isfinite(matrix).all()
        assert metadata["topology"] == "electrode_names"
        summaries[noise_type] = metadata["model"]
    assert len(set(summaries.values())) == len(summaries)


def test_eog_is_more_frontal_than_posterior():
    matrix, _ = _build_artifact_spatial_mixing(
        "EOG", len(BCIC_CHANNELS), 2,
        channel_names=BCIC_CHANNELS, rng=np.random.RandomState(3),
    )
    frontal = [BCIC_CHANNELS.index(name) for name in ("Fz", "FC1", "FC2")]
    posterior = [BCIC_CHANNELS.index(name) for name in ("P1", "P2", "POz")]
    assert np.mean(np.abs(matrix[frontal, 0])) > np.mean(np.abs(matrix[posterior, 0]))


def test_array_hash_covers_shape_dtype_and_values():
    array = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert _array_sha256(array) == _array_sha256(array.copy())
    assert _array_sha256(array) != _array_sha256(array.astype(np.float64))
    changed = array.copy()
    changed[0, 0] = 1
    assert _array_sha256(array) != _array_sha256(changed)


def test_training_mix_is_fixed_size_and_half_variant():
    clean = np.zeros((10, 2, 3), dtype=np.float32)
    variant = np.ones_like(clean)
    mixed = _clean_variant_mix(clean, variant, seed=5)
    assert mixed.shape == clean.shape
    assert np.sum(np.all(mixed == 1, axis=(1, 2))) == 5
