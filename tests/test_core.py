"""Unit tests for MTB-EEG core API, metrics, statistics, classical baselines, and synthetic suite."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from mtb_eeg import (
    BandpassNotchDenoiser,
    FunctionDenoiser,
    IdentityDenoiser,
    ResidualBlendDenoiser,
    WaveletBayesDenoiser,
    evaluate,
    load_protocol,
)
from mtb_eeg.denoiser.base import overlap_add_1d
from mtb_eeg.metrics.efficiency import profile_denoiser
from mtb_eeg.metrics.signal import compute_all_signal_metrics
from mtb_eeg.metrics.stats import cluster_bootstrap_ci, holm_bonferroni, paired_wilcoxon
from mtb_eeg.metrics.utility import compute_effects
from mtb_eeg.reporting.tables import render_latex_table, render_markdown_leaderboard
from mtb_eeg.tasks.synthetic import SyntheticTaskAdapter


class CoreUnitTests(unittest.TestCase):
    def test_protocol_yaml_has_four_tasks(self):
        proto = load_protocol()
        self.assertEqual(set(proto["tasks"].keys()), {"mi", "sleep", "emotion", "ssvep"})
        self.assertEqual(len(proto["snr_grids"]["extended"]), 10)

    def test_overlap_add_identity_exact_reconstruction(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(4, 6, 1024)).astype(np.float32)
        y = overlap_add_1d(x, lambda w: w, window_size=512, hop_size=256, standardize=True)
        np.testing.assert_allclose(y, x, atol=1e-5)

    def test_classical_denoisers_and_residual_blend(self):
        rng = np.random.default_rng(7)
        x = rng.normal(0, 10, size=(3, 4, 512)).astype(np.float32)
        for den in (
            IdentityDenoiser(),
            BandpassNotchDenoiser(),
            WaveletBayesDenoiser(),
            ResidualBlendDenoiser(WaveletBayesDenoiser(), alpha=0.5),
            FunctionDenoiser("HalfScale", lambda a, **_: a * 0.5),
        ):
            y = den(x, sfreq=256.0, task="mi")
            self.assertEqual(y.shape, x.shape)
            self.assertEqual(y.dtype, np.float32)
            self.assertTrue(np.isfinite(y).all())

    def test_signal_and_utility_metrics(self):
        rng = np.random.default_rng(123)
        clean = rng.normal(0, 10, size=(5, 4, 512)).astype(np.float32)
        noise = rng.normal(0, 10, size=(5, 4, 512)).astype(np.float32)
        noisy = clean + noise
        smet = compute_all_signal_metrics(noisy, clean, clean, sfreq=256.0, measurement_domain="test_256hz")
        self.assertAlmostEqual(smet["RRMSE"], 0.0, places=5)
        self.assertAlmostEqual(smet["CC"], 1.0, places=5)
        self.assertGreater(smet["SNR_improvement"], 50.0)

        eff = compute_effects(clean=0.80, noisy=0.60, processed=0.70, frozen_noisy=0.55, processed_clean=0.79)
        self.assertAlmostEqual(eff["corruption_loss"], 0.20)
        self.assertAlmostEqual(eff["plugin_gain"], 0.10)
        self.assertAlmostEqual(eff["recovery_fraction"], 0.50)
        self.assertAlmostEqual(eff["clean_preservation_gain"], -0.01)
        self.assertAlmostEqual(eff["system_gain_vs_frozen"], 0.15)

    def test_stats_bootstrap_wilcoxon_holm(self):
        vals = [0.05, 0.06, 0.04, 0.07, 0.08, 0.03, 0.05, 0.06]
        mean, lo, hi = cluster_bootstrap_ci(vals, n_resamples=1000, seed=1)
        self.assertGreater(mean, 0.04)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

        w = paired_wilcoxon(vals, min_units=6, n_resamples=1000, seed=1)
        self.assertTrue(w["testable"])
        self.assertLess(w["p_value"], 0.02)

        w_small = paired_wilcoxon(vals[:5], min_units=6, n_resamples=500)
        self.assertFalse(w_small["testable"])
        self.assertIsNone(w_small["p_value"])

        q = holm_bonferroni([0.01, 0.04, None, 0.03])
        self.assertAlmostEqual(q[0], 0.03)
        self.assertIsNone(q[2])
        self.assertAlmostEqual(q[3], 0.06)
        self.assertAlmostEqual(q[1], 0.06)

    def test_efficiency_profiler(self):
        prof = profile_denoiser(WaveletBayesDenoiser(), shape=(4, 8, 512), sfreq=256.0, warmup=1, repeats=2)
        self.assertEqual(prof["model"], "WaveletBayes")
        self.assertGreater(prof["throughput_trials_per_sec"], 0.0)

    def test_synthetic_end_to_end_four_tasks_and_reporting(self):
        adapters = [SyntheticTaskAdapter(t, n_subjects=2) for t in ("mi", "sleep", "emotion", "ssvep")]
        with tempfile.TemporaryDirectory() as td:
            res = evaluate(
                denoisers=[IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser()],
                adapters=adapters,
                output_dir=Path(td),
                artifacts=("EOG", "EMG"),
                snr_db=(-5.0, 0.0),
                run_profiling=True,
                bootstrap_resamples=200,
            )
            self.assertTrue((Path(td) / "standard_results.csv").is_file())
            self.assertTrue((Path(td) / "signal_results.csv").is_file())
            self.assertTrue((Path(td) / "efficiency_results.csv").is_file())
            self.assertEqual(len({r["task"] for r in res["summary"]}), 4)
            md = render_markdown_leaderboard(res["summary"])
            tex = render_latex_table(res["summary"])
            self.assertIn("TED-Bench Stratified Evaluation Leaderboard", md)
            self.assertNotIn("Synthetic smoke test", md)
            self.assertIn("TED-Bench Downstream Denoising Performance", tex)
            self.assertIn(r"\begin{table*}", tex)


if __name__ == "__main__":
    unittest.main()
