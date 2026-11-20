"""Standalone zero-legacy-root verification for community release."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mtb_eeg import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    IdentityDenoiser,
    MTBConfig,
    NeuralDenoiser,
    WaveletBayesDenoiser,
    evaluate,
)
from mtb_eeg.tasks import MITaskAdapter, SleepTaskAdapter, SSVEPTaskAdapter
from mtb_eeg.tasks.synthetic import SyntheticTaskAdapter


class TestStandaloneRuntime(unittest.TestCase):
    def test_synthetic_and_neural_without_legacy_root(self) -> None:
        legacy_dir = os.environ.get("MTB_EEG_LEGACY_ROOT")
        weights_dir = os.environ.get("MTB_EEG_WEIGHTS_ROOT")
        if not weights_dir and legacy_dir:
            cand = Path(legacy_dir) / "denoisers"
            if cand.is_dir():
                weights_dir = str(cand)

        env_override = {k: v for k, v in os.environ.items() if k != "MTB_EEG_LEGACY_ROOT"}
        if weights_dir:
            env_override["MTB_EEG_WEIGHTS_ROOT"] = weights_dir

        with patch.dict(os.environ, env_override, clear=True):
            cfg = MTBConfig.from_env()
            self.assertIsNone(cfg.legacy_root)

            adapters = [SyntheticTaskAdapter("mi", n_subjects=2), SyntheticTaskAdapter("sleep", n_subjects=2)]
            denoisers = [IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser(), ASRDenoiser()]
            if cfg.weights_root is not None and (cfg.weights_root / "checkpoints" / "EOG_EEGDnet_best.pkl").is_file():
                denoisers.append(NeuralDenoiser("EEGDnet", config=cfg, device="cpu"))

            res = evaluate(
                denoisers=denoisers,
                adapters=adapters,
                artifacts=("EOG",),
                snr_db=(-5.0,),
                bootstrap_resamples=100,
                device="cpu",
            )
            self.assertGreater(len(res["summary"]), 0)
            models = {r["model"] for r in res["summary"]}
            self.assertIn("BandpassNotch", models)
            if len(denoisers) == 5:
                self.assertIn("EEGDnet", models)

    def test_hub_directory_resolution_without_legacy_root(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sub in ("mi", "sleep", "ssvep_win1p0", "noise_source"):
                (root / sub).mkdir()
            cfg = MTBConfig(data_root=root, legacy_root=None)
            self.assertEqual(cfg.resolve_noise_dir(), root / "noise_source")
            self.assertEqual(MITaskAdapter(cfg)._results_root(), root / "mi")
            self.assertEqual(SleepTaskAdapter(cfg)._results_root(), root / "sleep")
            self.assertEqual(SSVEPTaskAdapter(cfg)._win_root(), root / "ssvep_win1p0")


if __name__ == "__main__":
    unittest.main()
