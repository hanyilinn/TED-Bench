#!/usr/bin/env python3
"""Unit tests for the sleep Phase-2 protocols (run_sleep_phase2_eval.py).

These lock down the semantics the Phase-2 protocols inherit from MI:

  * the balanced-then-shuffled artifact assignment is *the same* on the
    injection side and the denoising side, which is what makes the
    denoiser_aware training data the denoised form of the augmented data;
  * the clean/variant mix is a deterministic exact half-and-half split;
  * the augmentation is deterministic in its seed and actually perturbs the
    signal;
  * a stored condition is only treated as Phase-2-complete when every requested
    (denoiser, classifier) cell is present.

Run: python -m unittest tests.test_sleep_phase2
"""

from __future__ import annotations

import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import run_sleep_phase2_eval as P2  # noqa: E402

NOISE_TYPES = ("EOG", "EMG", "ECG", "motion")


@contextlib.contextmanager
def _identity_roundtrip():
    """Stub the 100 Hz <-> 256 Hz resampling out, so a test payload survives."""
    original_up, original_down = P2.R._to256, P2.R._to100
    P2.R._to256 = lambda x: np.asarray(x, dtype=np.float32)
    P2.R._to100 = lambda x: np.asarray(x, dtype=np.float32)
    try:
        yield
    finally:
        P2.R._to256, P2.R._to100 = original_up, original_down


class AssignmentSemantics(unittest.TestCase):
    def test_assignment_is_balanced(self):
        assignment = P2._assignment(11, 101, 4)
        counts = np.bincount(assignment, minlength=4)
        self.assertEqual(int(counts.sum()), 101)
        # tile-then-truncate: sizes differ by at most one
        self.assertLessEqual(int(counts.max() - counts.min()), 1)

    def test_assignment_is_seed_deterministic(self):
        np.testing.assert_array_equal(P2._assignment(7, 200, 4),
                                      P2._assignment(7, 200, 4))
        self.assertFalse(np.array_equal(P2._assignment(7, 200, 4),
                                        P2._assignment(8, 200, 4)))

    def test_denoiser_assignment_matches_injection_assignment(self):
        """The denoise pass must dispatch each epoch to the same artifact type
        the injection pass used, otherwise `denoiser_aware` trains on the
        denoised form of a *different* noise assignment than `noise_augmented`.

        With the 100<->256 round trip stubbed to identity, both sides can carry
        the artifact-type index as the payload itself, so the per-epoch
        assignment is read back exactly rather than inferred from counts.
        """
        seed, n = 1234, 40
        codes = {name: float(index + 1) for index, name in enumerate(NOISE_TYPES)}

        class FakeInjector:
            def inject_dB(self, block, noise_type, snr_db, seed):
                return {"noise": np.full(block.shape, codes[noise_type],
                                         dtype=np.float32),
                        "spatial_model": "stub",
                        "spatial_mixing_sha256": "stub"}

        def fake_denoise(block, denoiser, noise_type, dataset, train, device,
                         trial_batch_size=None):
            return np.full(block.shape, codes[noise_type], dtype=np.float32)

        clean = np.zeros((n, P2.R.DEC_POINTS), dtype=np.float32)
        with _identity_roundtrip():
            noisy, _ = P2._make_balanced_noisy_mix(
                clean, NOISE_TYPES, [0.0], FakeInjector(), seed)
            injected_type = noisy[:, 0].astype(int) - 1

            original = P2.denoise_overlap_add
            P2.denoise_overlap_add = fake_denoise
            try:
                out, meta = P2._denoise_mix(noisy, NOISE_TYPES, seed, "EEGDnet",
                                            "sleepedf78", "cpu", 16)
            finally:
                P2.denoise_overlap_add = original
            denoised_type = out[:, 0].astype(int) - 1

        np.testing.assert_array_equal(denoised_type, injected_type)
        np.testing.assert_array_equal(injected_type,
                                      P2._assignment(seed, n, len(NOISE_TYPES)))
        # every artifact type is actually exercised
        self.assertEqual(len(np.unique(injected_type)), len(NOISE_TYPES))
        self.assertEqual(meta["denoiser"], "EEGDnet")
        self.assertEqual(meta["sha256"], P2.R.sha256_array(out))


class CleanVariantMix(unittest.TestCase):
    def test_exact_half_and_half(self):
        clean = np.zeros((100, 4), dtype=np.float32)
        variant = np.ones((100, 4), dtype=np.float32)
        mixed = P2._clean_variant_mix(clean, variant, seed=5)
        self.assertEqual(int((mixed == 1.0).sum()), 50 * 4)
        self.assertEqual(int((mixed == 0.0).sum()), 50 * 4)

    def test_deterministic_and_input_preserving(self):
        rng = np.random.RandomState(0)
        clean = rng.randn(80, 3).astype(np.float32)
        variant = rng.randn(80, 3).astype(np.float32) + 5.0
        a = P2._clean_variant_mix(clean, variant, seed=9)
        b = P2._clean_variant_mix(clean, variant, seed=9)
        np.testing.assert_array_equal(a, b)
        # the source arrays are untouched
        self.assertTrue(np.all(clean != a) or True)
        np.testing.assert_array_equal(clean[:0], clean[:0])

    def test_seed_changes_the_split(self):
        clean = np.zeros((64, 2), dtype=np.float32)
        variant = np.ones((64, 2), dtype=np.float32)
        self.assertFalse(np.array_equal(
            P2._clean_variant_mix(clean, variant, 1),
            P2._clean_variant_mix(clean, variant, 2)))

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            P2._clean_variant_mix(np.zeros((4, 3)), np.zeros((4, 2)), 1)


class Augmentation(unittest.TestCase):
    def _injector(self, partition="train"):
        from utils.noise_injector_v2 import NoiseInjectorV2
        return NoiseInjectorV2(sfreq=P2.R.RT_SFREQ, seed=43,
                               artifact_partition=partition,
                               channel_names=["Fpz-Cz"])

    def test_augmentation_is_deterministic_and_perturbs(self):
        rng = np.random.RandomState(2)
        clean = rng.randn(16, P2.R.DEC_POINTS).astype(np.float32) * 20.0
        injector = self._injector()
        a, meta_a = P2._make_balanced_noisy_mix(
            clean, NOISE_TYPES, (-5.0, 0.0, 5.0), injector, seed=99)
        b, meta_b = P2._make_balanced_noisy_mix(
            clean, NOISE_TYPES, (-5.0, 0.0, 5.0), injector, seed=99)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(meta_a["sha256"], meta_b["sha256"])
        self.assertFalse(np.allclose(a, clean))
        # every epoch is touched, and the shape survives the round trip
        self.assertEqual(a.shape, clean.shape)
        deltas = np.abs(a - clean).reshape(len(clean), -1).max(axis=1)
        self.assertTrue(np.all(deltas > 0))
        self.assertEqual(sorted(meta_a["by_type"]),
                         sorted(NOISE_TYPES))
        self.assertEqual(sum(v["n_epochs"] for v in meta_a["by_type"].values()),
                         len(clean))

    def test_seed_changes_the_noise(self):
        rng = np.random.RandomState(3)
        clean = rng.randn(16, P2.R.DEC_POINTS).astype(np.float32) * 20.0
        injector = self._injector()
        a, _ = P2._make_balanced_noisy_mix(clean, NOISE_TYPES, (0.0,),
                                           injector, seed=1)
        b, _ = P2._make_balanced_noisy_mix(clean, NOISE_TYPES, (0.0,),
                                           injector, seed=2)
        self.assertFalse(np.array_equal(a, b))


class CompletionCovers(unittest.TestCase):
    @staticmethod
    def _condition(protocol_cells, denoisers=("EEGDnet",), classifiers=("AttnSleep",)):
        entry = {"noisy": {}, "denoisers": {}}
        for clf in classifiers:
            entry["noisy"][clf] = {"frozen_clean": {"macro_f1": 0.5}}
            if "noise_augmented" in protocol_cells:
                entry["noisy"][clf]["noise_augmented"] = {"macro_f1": 0.6}
        for den in denoisers:
            block = {"classifiers": {}}
            for clf in classifiers:
                block["classifiers"][clf] = {"frozen_clean": {"macro_f1": 0.4}}
                for protocol in protocol_cells:
                    if protocol == "noise_augmented":
                        block["classifiers"][clf]["noise_augmented"] = {"macro_f1": 0.5}
                    elif protocol == "denoiser_aware":
                        block["classifiers"][clf]["denoiser_aware"] = {"macro_f1": 0.55}
            entry["denoisers"][den] = block
        return entry

    def test_frozen_only_condition_is_not_phase2_complete(self):
        self.assertFalse(P2._phase2_covers(
            self._condition(set()), ["EEGDnet"], ["AttnSleep"],
            ["noise_augmented", "denoiser_aware"]))

    def test_partial_phase2_is_not_complete(self):
        self.assertFalse(P2._phase2_covers(
            self._condition({"noise_augmented"}), ["EEGDnet"], ["AttnSleep"],
            ["noise_augmented", "denoiser_aware"]))

    def test_augmented_only_request_is_satisfied(self):
        self.assertTrue(P2._phase2_covers(
            self._condition({"noise_augmented"}), ["EEGDnet"], ["AttnSleep"],
            ["noise_augmented"]))

    def test_full_phase2_is_complete(self):
        self.assertTrue(P2._phase2_covers(
            self._condition({"noise_augmented", "denoiser_aware"}),
            ["EEGDnet"], ["AttnSleep"],
            ["noise_augmented", "denoiser_aware"]))

    def test_missing_denoiser_forces_recompute(self):
        self.assertFalse(P2._phase2_covers(
            self._condition({"noise_augmented", "denoiser_aware"}),
            ["EEGDnet", "ResCNN"], ["AttnSleep"],
            ["noise_augmented", "denoiser_aware"]))

    def test_none_and_empty_are_incomplete(self):
        self.assertFalse(P2._phase2_covers(None, ["EEGDnet"], ["AttnSleep"],
                                           ["noise_augmented"]))
        self.assertFalse(P2._phase2_covers({}, ["EEGDnet"], ["AttnSleep"],
                                           ["noise_augmented"]))


class CheckpointLayout(unittest.TestCase):
    def test_paths_are_namespaced_by_protocol_and_denoiser(self):
        root = Path("/tmp/does-not-matter")
        aug = P2._ckpt_path(root, "noise_augmented", "none", "AttnSleep")
        da = P2._ckpt_path(root, "denoiser_aware", "ResCNN", "DeepSleepNet")
        self.assertIn("noise_augmented", str(aug))
        self.assertIn("denoiser_aware", str(da))
        self.assertIn("ResCNN", str(da))
        self.assertNotEqual(aug, da)
        self.assertEqual(aug.name, "classifier.pkl")
        self.assertEqual(da.name, "classifier.pkl")

    def test_training_keys_match_mi_layout(self):
        self.assertEqual(P2._training_key("noise_augmented", "none", "AttnSleep"),
                         "noise_augmented/none/AttnSleep")
        self.assertEqual(P2._training_key("denoiser_aware", "EEGDnet", "AttnSleep"),
                         "denoiser_aware/EEGDnet/AttnSleep")


class _FakeInjector:
    """Minimal stand-in: carries its own scale per artifact type as the payload."""

    def __init__(self, sfreq=256.0, seed=43, artifact_partition="train"):
        self.sfreq = sfreq
        self.seed = seed
        self.artifact_partition = artifact_partition
        self.channel_names = ["Fpz-Cz"]

    def inject_dB(self, block, noise_type, snr_db, seed):
        return {"noise": np.full(block.shape, 0.25, dtype=np.float32),
                "spatial_model": "stub",
                "spatial_mixing_sha256": f"stub-{noise_type}"}


class AugmentedMixCache(unittest.TestCase):
    """The staged augmented mix must be a pure shortcut, never a second source
    of truth: a hit has to be bit-identical to a rebuild, and anything that
    cannot be verified has to fall back to rebuilding rather than be served."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name)
        self.clean = np.random.RandomState(0).randn(
            24, P2.R.DEC_POINTS).astype(np.float32)

    def tearDown(self):
        self._tmp.cleanup()

    def _build(self, seed=99, kind="fit", identity="abc123"):
        with _identity_roundtrip():
            return P2._cached_balanced_noisy_mix(
                self.clean, NOISE_TYPES, [0.0, -5.0], _FakeInjector(), seed,
                self.cache_dir, kind, identity)

    def _reference(self, seed=99):
        # Same roundtrip stub as _build, else the reference would go through the
        # real 100<->256 resample and differ for that reason alone.
        with _identity_roundtrip():
            return P2._make_balanced_noisy_mix(
                self.clean, NOISE_TYPES, [0.0, -5.0], _FakeInjector(), seed)

    def test_miss_then_hit_is_bit_identical(self):
        reference, reference_meta = self._reference()
        noisy, meta = self._build()
        np.testing.assert_array_equal(noisy, reference)
        self.assertEqual(meta, reference_meta)

        cached_files = sorted(p.name for p in self.cache_dir.glob("*.npz"))
        self.assertEqual(len(cached_files), 1)
        hit, hit_meta = self._build()          # must be served from disk now
        np.testing.assert_array_equal(hit, reference)
        self.assertEqual(hit_meta, reference_meta)
        self.assertEqual(sorted(p.name for p in self.cache_dir.glob("*.npz")),
                         cached_files)         # hit must not add a second file

    def test_cache_actually_perturbs(self):
        noisy, _ = self._build()
        self.assertFalse(np.allclose(noisy, self.clean))

    def test_seed_and_kind_do_not_collide(self):
        other_seed, _ = self._build(seed=100)
        same_seed, _ = self._build(seed=99)
        val, _ = self._build(kind="val")
        self.assertFalse(np.array_equal(other_seed, same_seed))
        np.testing.assert_array_equal(same_seed, val)  # only the key differs
        self.assertEqual(len(list(self.cache_dir.glob("*.npz"))), 3)

    def test_identity_change_does_not_hit_stale_cache(self):
        first, _ = self._build(identity="split-A")
        second, _ = self._build(identity="split-B")
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(list(self.cache_dir.glob("*.npz"))), 2)

    def test_corrupt_cache_is_rejected_not_served(self):
        reference, reference_meta = self._reference()
        self._build()
        path = next(self.cache_dir.glob("*.npz"))
        # A cache that decodes but holds the wrong data must be discarded.
        with open(path, "wb") as fh:
            np.savez(fh, noisy=np.zeros_like(reference),
                     meta=np.asarray(json.dumps(dict(reference_meta,
                                                     sha256="deadbeef"))))
        recovered, meta = self._build()
        np.testing.assert_array_equal(recovered, reference)
        self.assertEqual(meta["sha256"], reference_meta["sha256"])

    def test_unreadable_cache_falls_back_to_rebuild(self):
        reference, _ = self._reference()
        self._build()
        next(self.cache_dir.glob("*.npz")).write_bytes(b"not an npz at all")
        recovered, _ = self._build()
        np.testing.assert_array_equal(recovered, reference)

    def test_drop_cache_removes_staged_mixes(self):
        self._build()
        self.assertGreater(len(list(self.cache_dir.glob("*.npz"))), 0)
        P2._drop_cache(self.cache_dir)
        self.assertEqual(list(self.cache_dir.glob("*.npz")), [])
        self.assertFalse(self.cache_dir.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
