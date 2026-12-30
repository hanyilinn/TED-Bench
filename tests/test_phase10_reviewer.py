"""Offline regression cases for the reviewer protocols (no EEG data or weights needed)."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), *(str(ROOT / "scripts" / d) for d in
                ("phase10_reviewer", "phase9_snr10_v21", "phase7_unified_benchmark", "phase3", "phase2"))]
import compute_rank_cgr as ranks
import reviewer_options as opts
import snr10_test_noise as noise
from ssvep_metrics_utils import make_composite_noise, make_inband_scaled_noise
from select_blind_ckpt import metrics


class SourceInjector:
    def inject_dB(self, clean, art, *, snr_db, seed):
        assert snr_db == [0.]
        component = np.random.RandomState(seed).normal(size=clean.shape).astype(np.float32)
        return {"noise": component, "noisy": clean + component}


class ReviewerTests(unittest.TestCase):
    def test_noise_injector_import(self):
        source = ROOT / "src/mtb_eeg/_runtime/utils/noise_injector_v2.py"
        for fake in (ModuleType("utils"), None):
            with self.subTest(shadowed=fake is not None), patch.dict(sys.modules):
                sys.modules.pop("utils.noise_injector_v2", None)
                if fake is None:
                    sys.modules.pop("utils", None)
                else:
                    sys.modules["utils"] = fake
                noise._import_noise_injector_v2.cache_clear()
                cls = noise._import_noise_injector_v2()
                self.assertTrue(inspect.isclass(cls))
                self.assertEqual(cls.__name__, "NoiseInjectorV2")
                self.assertEqual(Path(inspect.getsourcefile(cls.inject_dB)).resolve(), source)
                if fake is not None:
                    self.assertIs(sys.modules["utils"], fake)

    def test_nominal_realizations_and_composite(self):
        rng = np.random.RandomState(42)
        x = rng.normal(size=(3, 2, 1024)).astype(np.float32)
        arts = opts.ARTIFACT_CHOICES
        seed = lambda a: 43 + arts.index(a)
        inj = SourceInjector()
        for fs in (None, 250.):
            expected = {}
            for a in arts:
                n = inj.inject_dB(x, a, snr_db=[0.], seed=seed(a))["noise"]
                expected[a] = n if fs is None else make_inband_scaled_noise(x, n, 0., sfreq=fs)
            eog, emg = expected["EOG"], expected["EMG"]
            expected["EOG+EMG"] = (make_composite_noise(eog, emg, 0., x) if fs is None else
                                    make_inband_scaled_noise(x, .7071 * eog + .7071 * emg, 0., sfreq=fs))
            result = noise.test_noises(x, inj, arts, seed, inband_sfreq=fs)
            actual, baselines = noise.prepare_conditions(x, result, np.copy, [-7.], [2.])
            for art, n in expected.items():
                np.testing.assert_array_equal(actual[art], n)
                snr = 2. if art == "EOG+EMG" else -7.
                np.testing.assert_array_equal(baselines[f"{art}_{snr:.1f}dB"],
                                              (x + n * (10. ** (-.05 * snr))).astype(np.float32))
        raw = x * 2
        actual = dict(noise.test_noises(x, inj, arts, seed, raw=raw))
        expected = inj.inject_dB(raw, "ECG", snr_db=[0.], seed=seed("ECG"))["noisy"] - x
        np.testing.assert_array_equal(actual["ECG"], expected)

    def test_native_snr_each_epoch_and_baseline(self):
        rng = np.random.RandomState(5)
        x = rng.normal(size=(3, 1, 7680)).astype(np.float32)
        x *= np.array([.02, 1, 50], np.float32)[:, None, None]
        to100 = lambda z: resample_poly(z, 25, 64, axis=-1)
        clean = to100(x[:, 0])
        original = rng.normal(size=x.shape).astype(np.float32)
        # Supply a distinct composite, as in the native sleep experiment.
        singles = [("EOG", original), ("EOG+EMG", original * 3)]
        _, baseline = noise.prepare_conditions(
            x, singles, lambda z: to100(z[:, 0]), [-7., 0., 2.], [-5., 0.],
            lambda n: noise.calibrate_decoder100(clean, n, to100))
        for key, scored in baseline.items():
            target = float(key.split("_")[1][:-2])
            ratio = (clean**2).mean(axis=1) / ((scored - clean)**2).mean(axis=1)
            np.testing.assert_allclose(10 * np.log10(ratio), target, atol=2e-5)
        self.assertEqual(noise.prepare_conditions(x, (), self.fail, [-7.], [0.]), ({}, {}))

    def test_checkpoint_dispatch_and_resume(self):
        import model_factory as mf
        import torch
        p = argparse.ArgumentParser()
        opts.add_zs_options(p)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mapping = base / "selection.json"
            mapping.write_text('{"SimpleCNN":"EMG"}')
            args = p.parse_args(["--zs-fixed-ckpt-json", str(mapping), "--clean-only"])
            args.track, args.models, args.run_tag = "zeroshot", ["SimpleCNN"], "review"
            opts.configure(args, p)
            fields = opts.metadata(args, "SimpleCNN")
            self.assertEqual(fields, dict(clean_only=True, checkpoint_policy="source_selected",
                                          checkpoint_artifact="EMG"))
            path = base / "SimpleCNN" / "A01.json"
            path.parent.mkdir()
            path.write_text(json.dumps({"status": "complete", **fields}))
            self.assertTrue(opts.shard_complete(args, path))
            args.fixed_by_model["SimpleCNN"] = "ECG"
            with self.assertRaises(ValueError):
                opts.shard_complete(args, path)
            def load(*a, **kw):
                return torch.nn.Linear(2, 1)
            with patch.object(mf, "load_pretrained_eegdn_model", side_effect=load) as loader:
                den = mf.build_zeroshot_denoiser("SimpleCNN", legacy_root=base, mtb_root=base,
                                                 device="cpu", fixed_artifact="EMG")
                self.assertEqual([c.args[1] for c in loader.call_args_list], ["EMG"])
                for art in (*opts.ARTIFACT_CHOICES, None, "EOG+EMG"):
                    self.assertIs(den._select_model(art), den._select_model("EMG"))
                default = mf.build_zeroshot_denoiser("SimpleCNN", legacy_root=base, mtb_root=base, device="cpu")
                self.assertIs(default._select_model(None), default._select_model("EOG"))
                self.assertIsNot(default._select_model("EMG"), default._select_model("EOG"))

    def test_average_rank_missing_dataset_and_dataset_mean_cgr(self):
        rows = []
        for model in ("A", "B", "ASR"):
            for i, task in enumerate(ranks.TASKS):
                if model == "ASR" and task == "sleep":
                    continue
                gain = 5 if i == 0 or model == "B" else 10
                rows.append(dict(model=model, task=task, track=ranks.MAIN[0], protocol="P1",
                                 gain_pp=gain, clean_pct=80, noisy_pct=80 - 10 * (1 + i),
                                 clean_pres_pp=-1))
        table, complete = ranks.leaderboard(pd.DataFrame(rows), ranks.MAIN, "P1", "gain_pp")
        self.assertEqual(table.loc["ASR", "rank_mi"], 2.)
        self.assertEqual(table.loc["ASR", "missing_datasets"], "sleep")
        self.assertEqual(table.loc["ASR", "n_datasets"], 4)
        self.assertEqual(len(complete), 2)
        self.assertAlmostEqual(table.loc["ASR", "mean_cgr_pct"], np.mean([50, 50, 100 / 3, 20]))

    def test_source_metrics_are_per_window(self):
        target = np.array([[0., 1., 2.], [0., 5., 10.]])
        cc, rr = metrics(target * [[1.], [-1.]], target)
        np.testing.assert_allclose(cc, [1., -1.])
        np.testing.assert_allclose(rr, [0., 2.])


if __name__ == "__main__":
    unittest.main()
