import tempfile
import unittest
from pathlib import Path

import numpy as np

from classifiers.models import CSP_LDA
from evaluation.metrics import (
    compute_clean_gap_recovery,
    compute_snr,
)
from protocols.experiment_v2 import _unpack_split
from tasks.sleep.loader import _extract_person_id
from utils.noise_injector_v2 import NoiseInjectorV2


class NoiseInjectorTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        rng = np.random.RandomState(7)
        np.save(root / "EEG_all_epochs.npy", rng.randn(10, 512).astype(np.float32))
        np.save(root / "EOG_all_epochs.npy", rng.randn(20, 512).astype(np.float32))
        self.root = root

    def tearDown(self):
        self.temporary.cleanup()

    def test_artifact_partitions_are_disjoint(self):
        train = NoiseInjectorV2(
            noise_dir=self.root, artifact_partition="train"
        )
        validation = NoiseInjectorV2(
            noise_dir=self.root, artifact_partition="validation"
        )
        test = NoiseInjectorV2(
            noise_dir=self.root, artifact_partition="test"
        )
        train_idx = set(train._artifact_indices["EOG"].tolist())
        validation_idx = set(validation._artifact_indices["EOG"].tolist())
        test_idx = set(test._artifact_indices["EOG"].tolist())
        self.assertFalse(train_idx & validation_idx)
        self.assertFalse(train_idx & test_idx)
        self.assertFalse(validation_idx & test_idx)
        self.assertEqual(len(train_idx | validation_idx | test_idx), 20)

    def test_snr_pairing_and_zero_channel(self):
        injector = NoiseInjectorV2(
            noise_dir=self.root, artifact_partition="test"
        )
        clean = np.random.RandomState(3).randn(3, 2, 1024).astype(np.float32)
        clean[:, 1] = 0
        output = injector.inject_dB(
            clean, "EOG", snr_db=[0.0, 6.0], seed=99
        )
        first_noise = output["noise"][:3]
        second_noise = output["noise"][3:]
        self.assertTrue(np.all(second_noise[:, 1] == 0))
        expected_scale = 10 ** (6 / 20)
        ratio = np.linalg.norm(first_noise) / np.linalg.norm(second_noise)
        self.assertAlmostEqual(ratio, expected_scale, places=5)
        self.assertAlmostEqual(
            compute_snr(output["clean"][:3], first_noise), 0.0, places=5
        )


class DataContractTests(unittest.TestCase):
    def test_sleep_nights_map_to_physical_person(self):
        self.assertEqual(_extract_person_id("SC4001"), "SC400")
        self.assertEqual(_extract_person_id("SC4002"), "SC400")
        self.assertEqual(_extract_person_id("ST7011"), "ST701")

    def test_eight_field_split_is_normalized(self):
        X = np.zeros((2, 1, 512), dtype=np.float32)
        y = np.array([0, 1])
        normalized = _unpack_split(
            (3, ["a"], ["b"], X, y, X, y, {"source": "test"}),
            "fallback",
        )
        self.assertEqual(normalized[0], "fold_3")
        self.assertEqual(normalized[-1]["source"], "test")


class MetricAndClassifierTests(unittest.TestCase):
    def test_cgr_is_undefined_without_positive_gap(self):
        self.assertIsNone(compute_clean_gap_recovery(0.7, 0.7, 0.7))
        self.assertIsNone(compute_clean_gap_recovery(0.7, 0.8, 0.7))

    def test_binary_csp_does_not_collapse_by_construction(self):
        rng = np.random.RandomState(11)
        X = rng.randn(40, 3, 512)
        y = np.repeat([0, 1], 20)
        X[y == 1, 0] *= 4
        classifier = CSP_LDA(n_components=1, sfreq=256)
        classifier.fit(X, y)
        predictions = classifier.predict(X)
        self.assertEqual(set(np.unique(predictions)), {0, 1})


class DenoiserDispatchTests(unittest.TestCase):
    """Every available denoiser must accept a real forward pass and return a
    finite tensor of the input shape — including CT_DCENet, whose ``forward``
    returns a list of raw heads and which must be dispatched to ``denoise()``.
    """

    def test_all_available_denoisers_roundtrip(self):
        import torch

        from denoisers.inference import denoise_multichannel, list_available_denoisers

        available = list_available_denoisers()
        if not available:
            self.skipTest("No denoiser checkpoints present on this host")
        x = torch.randn(2, 4, 512)
        device = torch.device("cpu")
        for model in sorted(available):
            for noise in sorted(available[model])[:1]:  # one noise per model
                with self.subTest(model=model, noise=noise):
                    out = denoise_multichannel(x, model, noise, device)
                    self.assertEqual(tuple(out.shape), (2, 4, 512))
                    self.assertTrue(torch.isfinite(out).all().item())


class LoaderCacheTests(unittest.TestCase):
    """The loader memoization must be (a) actually caching by reference and
    (b) deterministic — a fresh loader and a cached loader must agree exactly.
    """

    def test_memoize_keys_on_args_and_kwargs(self):
        from utils.loader_cache import memoize_method

        class Dummy:
            def __init__(self):
                self.calls = 0

            @memoize_method()
            def compute(self, a, b=1):
                self.calls += 1
                return np.array([a, b])

        dummy = Dummy()
        first = dummy.compute(5, b=2)
        second = dummy.compute(5, b=2)
        third = dummy.compute(5)  # different key: b defaults to 1
        self.assertIs(first, second)          # cache hit
        self.assertEqual(dummy.calls, 2)      # two distinct keys
        np.testing.assert_array_equal(first, [5, 2])
        np.testing.assert_array_equal(third, [5, 1])

    def test_mi_bci_cached_matches_fresh_loader(self):
        from tasks.mi_bci.loader import BCIC2aLoader

        cached_loader = BCIC2aLoader()
        X_c, y_c = cached_loader.load_subject_256hz_trials("A01")
        X_c2, y_c2 = cached_loader.load_subject_256hz_trials("A01")
        self.assertIs(X_c, X_c2)  # second call is a cache hit

        fresh_loader = BCIC2aLoader()
        X_f, y_f = fresh_loader.load_subject_256hz_trials("A01")
        np.testing.assert_array_equal(X_c, X_f)
        np.testing.assert_array_equal(y_c, y_f)


if __name__ == "__main__":
    unittest.main()
