"""Unit tests for TriX-EEG-inspired removal faithfulness (AGE/CNL/FS), SV (DS), and black-box BAC."""
from __future__ import annotations

import unittest

import numpy as np

from mtb_eeg.metrics.signal import (
    SSVEP_HARMONIC_BANDS,
    compute_band_artifact_consistency,
    compute_removal_faithfulness,
    compute_signal_validity,
)


class TestTriXMetrics(unittest.TestCase):
    def test_perfect_oracle_denoiser_scores_one(self) -> None:
        rng = np.random.default_rng(42)
        sfreq = 256.0
        t = np.arange(512, dtype=np.float64) / sfreq
        clean = (np.sin(2 * np.pi * 10.0 * t) + 0.5 * np.sin(2 * np.pi * 20.0 * t))[None, None, :]
        clean = np.repeat(clean, 4, axis=0) + 0.1 * rng.normal(size=(4, 2, 512))
        artifact = 1.5 * np.sin(2 * np.pi * 2.0 * t)[None, None, :] + 0.2 * rng.normal(size=(4, 2, 512))
        noisy = clean + artifact

        sv = compute_signal_validity(noisy, clean, clean, sfreq=sfreq)
        rf = compute_removal_faithfulness(noisy, clean, clean, sfreq=sfreq)

        self.assertAlmostEqual(sv["U_t"], 1.0, places=5)
        self.assertAlmostEqual(sv["U_s"], 1.0, places=5)
        self.assertAlmostEqual(sv["U_CC"], 1.0, places=5)
        self.assertAlmostEqual(sv["BPS"], 1.0, places=5)
        self.assertAlmostEqual(sv["DS"], 1.0, places=5)

        self.assertAlmostEqual(rf["RAS"], 1.0, places=5)
        self.assertAlmostEqual(rf["RAER"], 1.0, places=5)
        self.assertAlmostEqual(rf["ARE"], 0.0, places=5)
        self.assertAlmostEqual(rf["AGE"], 0.0, places=4)
        self.assertAlmostEqual(rf["CNL"], 0.0, places=4)
        self.assertAlmostEqual(rf["FS"], 1.0, places=4)

    def test_neural_theft_detected_by_cnl_and_band_cnl(self) -> None:
        sfreq = 256.0
        t = np.arange(512, dtype=np.float64) / sfreq
        # Clean signal = 10 Hz fundamental + 30 Hz 3rd harmonic; artifact = 2 Hz EOG
        s_f0 = np.sin(2 * np.pi * 10.0 * t)
        s_h3 = 0.5 * np.sin(2 * np.pi * 36.0 * t)
        clean = (s_f0 + s_h3)[None, None, :]
        artifact = 1.2 * np.sin(2 * np.pi * 2.0 * t)[None, None, :]
        noisy = clean + artifact

        # Bad denoiser removes artifact perfectly AND steals 80% of 36 Hz harmonic (0% of 10 Hz)
        denoised_steal_h3 = (s_f0 + 0.2 * s_h3)[None, None, :]
        rf = compute_removal_faithfulness(
            noisy, denoised_steal_h3, clean, sfreq=sfreq, bands=SSVEP_HARMONIC_BANDS
        )
        # Broadband CNL is modest because 36 Hz has lower power than 10 Hz,
        # but band-specific CNL_h3_32_48 catches the exact 80% theft!
        self.assertLess(rf["CNL_f0_8_16"], 0.05)
        self.assertAlmostEqual(rf["CNL_h3_32_48"], 0.80, places=2)
        self.assertAlmostEqual(rf["AGE"], 0.0, places=2)

    def test_clean_input_identity_check(self) -> None:
        rng = np.random.default_rng(7)
        clean = rng.normal(size=(3, 2, 512)).astype(np.float32)
        # Denoiser attenuates clean EEG by 40%
        denoised = 0.6 * clean
        rf = compute_removal_faithfulness(clean, denoised, clean, sfreq=256.0)
        self.assertTrue(np.isnan(rf["FS"]))
        self.assertAlmostEqual(rf["clean_norm_leakage"], 0.40, places=4)
        self.assertAlmostEqual(rf["CNL"], 0.40, places=4)
        self.assertAlmostEqual(rf["U_CNL"], 0.60, places=4)

    def test_blackbox_bac_tracks_artifact_band(self) -> None:
        sfreq = 256.0
        t = np.arange(512, dtype=np.float64) / sfreq
        clean = np.sin(2 * np.pi * 10.0 * t)[None, None, :].astype(np.float32)
        # Pure delta (2 Hz) EOG artifact
        artifact = np.sin(2 * np.pi * 2.0 * t)[None, None, :].astype(np.float32)
        noisy = clean + artifact

        # Model A suppresses only delta (<4 Hz) -> high BAC on delta artifact
        def _hp4(x: np.ndarray) -> np.ndarray:
            f = np.fft.rfft(x, axis=-1)
            freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq)
            f[..., freqs < 4.0] = 0.0
            return np.fft.irfft(f, n=x.shape[-1], axis=-1).astype(np.float32)

        # Perfect delta-removing denoiser:
        # - Corrected removed-component BAC == 1.0 (tracks delta artifact perfectly)
        # - Verbatim TriX-EEG Eq. (31) output-space BAC collapses to ~0.0 because output is invariant to delta!
        res = compute_band_artifact_consistency(_hp4, noisy, clean, sfreq=sfreq)
        self.assertGreater(res["BAC"], 0.99)
        self.assertLess(res["BAC_trix_eq31"], 0.05)
        self.assertGreater(res["BAC_art_q_delta"], 0.95)

        # Identity denoiser removes nothing -> corrected BAC == 0.0
        res_id = compute_band_artifact_consistency(lambda x: x, noisy, clean, sfreq=sfreq)
        self.assertAlmostEqual(res_id["BAC"], 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
