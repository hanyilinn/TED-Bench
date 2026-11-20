"""Optional parity tests verifying exact numerical agreement with legacy 09_Benchmark_EEGDenoise."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

import numpy as np

from mtb_eeg.config import MTBConfig
from mtb_eeg.denoiser.classical import WaveletBayesDenoiser
from mtb_eeg.metrics.utility import compute_effects
from mtb_eeg.tasks.emotion import EmotionDEAPTaskAdapter
from mtb_eeg.tasks.mi import MITaskAdapter
from mtb_eeg.tasks.sleep import SleepTaskAdapter
from mtb_eeg.tasks.ssvep import SSVEPTaskAdapter


def _sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


@unittest.skipUnless(os.environ.get("MTB_EEG_LEGACY_ROOT"), "Set MTB_EEG_LEGACY_ROOT to run legacy parity tests")
class LegacyParityTests(unittest.TestCase):
    def setUp(self):
        self.cfg = MTBConfig.from_env()
        self.legacy = self.cfg.legacy_root
        assert self.legacy is not None

    def test_wavelet_bayes_bit_identical_to_benchmark_v1(self):
        bv1 = self.legacy / "experiments/benchmark_snr_m7_p2_20261105/signal_review_code_r1"
        if str(bv1) not in sys.path:
            sys.path.insert(0, str(bv1))
        from benchmark_v1.classical import wavelet_bayes as legacy_wb

        rng = np.random.default_rng(2026)
        x = rng.normal(0.0, 20.0, size=(6, 8, 512)).astype(np.float32)
        out_new = WaveletBayesDenoiser()(x, sfreq=256.0)
        out_old = legacy_wb(x)
        np.testing.assert_array_equal(out_new, out_old)

    def test_effects_identical_to_benchmark_v1(self):
        bv1 = self.legacy / "experiments/benchmark_snr_m7_p2_20261105/signal_review_code_r1"
        if str(bv1) not in sys.path:
            sys.path.insert(0, str(bv1))
        from benchmark_v1.effects import effects as legacy_effects

        e_new = compute_effects(0.75, 0.50, 0.65, frozen_noisy=0.45, processed_clean=0.74)
        e_old = legacy_effects(0.75, 0.50, 0.65, frozen_noisy=0.45, processed_clean=0.74)
        self.assertEqual(e_new, e_old)

    def test_mi_a01_clean_and_noisy_hash_parity(self):
        adapter = MITaskAdapter(config=self.cfg)
        bundle = adapter.load_split("mi_bci", "cross_session", "A01", protocols=("frozen_clean",), device="cpu")
        src = json.loads(Path(bundle.metadata["source_manifest"]).read_text(encoding="utf-8"))

        # Verify clean score parity against historical manifest
        for (dec, prot), fn in bundle.evaluators.items():
            sc = fn(bundle.X_clean)
            expected = src["clean"][dec][prot]["balanced_accuracy"]
            self.assertAlmostEqual(sc, expected, places=6)

        # Verify exact noisy array SHA-256 parity at -5 and 0 dB
        for snr in (-5.0, 0.0):
            noisy = bundle.corrupt_fn("EOG", snr)
            old_sha = src["conditions"][f"EOG_{snr:.1f}dB"]["noisy_sha256"]
            self.assertEqual(_sha256_array(noisy), old_sha)

    def test_ssvep_s01_clean_and_noisy_hash_parity(self):
        adapter = SSVEPTaskAdapter(config=self.cfg)
        bundle = adapter.load_split("ssvep_bench", "cross_block", "S01", protocols=("frozen_clean",), device="cpu")
        src = json.loads(Path(bundle.metadata["source_manifest"]).read_text(encoding="utf-8"))

        for (dec, prot), fn in bundle.evaluators.items():
            if dec in ("FBCCA", "CNNFormer"):
                sc = fn(bundle.X_clean)
                expected = src["clean"][dec][prot]["balanced_accuracy"]
                self.assertAlmostEqual(sc, expected, places=6)

        noisy = bundle.corrupt_fn("EOG", 0.0)
        old_sha = src["conditions"]["EOG_0.0dB"]["noisy_sha256"]
        self.assertEqual(_sha256_array(noisy), old_sha)

    def test_sleep_mass_fold01_clean_and_noisy_hash_parity(self):
        adapter = SleepTaskAdapter(config=self.cfg, decoder="AttnSleep")
        bundle = adapter.load_split("mass_ss3", "subject_wise", "fold_01", protocols=("frozen_clean",), device="cpu")
        res_manifest = json.loads(
            (self.legacy / "results_sleep_attnsleep_residual_v2/mass_ss3/subject_wise/fold_01/manifest.json").read_text(
                encoding="utf-8"
            )
        )
        sc = bundle.evaluators[("AttnSleep", "frozen_clean")](bundle.X_clean)
        expected = res_manifest["clean_current"]["AttnSleep"]["frozen_clean"]["macro_f1"]
        self.assertAlmostEqual(sc, expected, places=6)

        noisy_100 = bundle.corrupt_fn("EOG", 0.0)[:, 0, :]
        old_sha = res_manifest["conditions"]["EOG_0.0dB"]["current_noisy_sha256"]
        self.assertEqual(_sha256_array(noisy_100), old_sha)

    def test_emotion_deap_sub02_clean_and_noisy_hash_parity(self):
        adapter = EmotionDEAPTaskAdapter(config=self.cfg, endpoint="V", seeds=(1104,))
        bundle = adapter.load_split("deap", "subject_dependent_trial_cv", "sub02", protocols=("frozen_clean",), device="cpu")
        fc_manifest = json.loads(
            (
                self.legacy
                / "experiments/benchmark_deap_matched_20261104/run_r1/full/sub02/V_TS/seed1104/FC/manifest.json"
            ).read_text(encoding="utf-8")
        )
        sc = bundle.evaluators[("TSception", "frozen_clean")](bundle.X_clean)
        expected = fc_manifest["metrics"]["clean"]["macro_f1"]
        self.assertAlmostEqual(sc, expected, places=6)

        ctrl_manifest = json.loads(
            (
                self.legacy / "experiments/benchmark_controls_20261103/full_r4/emotion/sub02/manifest.json"
            ).read_text(encoding="utf-8")
        )
        noisy = bundle.corrupt_fn("EOG", 0.0)
        old_sha = ctrl_manifest["conditions"]["EOG_0.0dB"]["noisy_sha256"]
        self.assertEqual(_sha256_array(noisy), old_sha)


if __name__ == "__main__":
    unittest.main()
