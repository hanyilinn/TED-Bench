import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from protocols.experiment_v2 import _stratified_cap
from prepare_benchmark_cache_v4 import _fold_plans, _variant_mask
from prepare_denoised_cache_v4 import _denoise_selected
from reclaim_denoiser_cache_v4 import main as reclaim_main
from run_benchmark_v4 import _train_or_load, _training_dependency
from utils.prepared_cache_v4 import (
    atomic_json_dump,
    atomic_save_array,
    exclusive_lock,
    joint_record_hash,
    load_array,
    sha256_array,
    stratified_indices,
)
from utils.provenance_noise_v4 import ProvenanceNoiseInjector
from utils.noise_injector_v2 import NoiseInjectorV2


def _try_lock(path, result_queue):
    try:
        with exclusive_lock(Path(path), wait=False):
            result_queue.put("acquired")
    except RuntimeError:
        result_queue.put("blocked")


class PreparedCacheV4Tests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_atomic_array_is_read_only_and_hash_verified(self):
        source = np.arange(48, dtype=np.float32).reshape(4, 3, 4)
        record = atomic_save_array(source, self.root / "value.npy")
        loaded = load_array(self.root, record, verify_hash=True)
        np.testing.assert_array_equal(loaded, source)
        self.assertFalse(loaded.flags.writeable)
        with self.assertRaises(ValueError):
            loaded[0, 0, 0] = 99

    def test_single_byte_corruption_is_rejected(self):
        source = np.arange(12, dtype=np.float32)
        path = self.root / "value.npy"
        record = atomic_save_array(source, path)
        with open(path, "r+b") as handle:
            handle.seek(-1, 2)
            byte = handle.read(1)
            handle.seek(-1, 2)
            handle.write(bytes([byte[0] ^ 1]))
        with self.assertRaises(ValueError):
            load_array(self.root, record, verify_hash=True)

    def test_joint_record_hash_depends_on_order_and_values(self):
        records = {
            "x": atomic_save_array(np.arange(3), self.root / "x.npy"),
            "y": atomic_save_array(np.arange(2), self.root / "y.npy"),
        }
        self.assertNotEqual(
            joint_record_hash(records, ("x", "y")),
            joint_record_hash(records, ("y", "x")),
        )

    def test_stratified_indices_match_v3_selection(self):
        X = np.arange(120, dtype=np.float32).reshape(20, 2, 3)
        y = np.repeat([0, 1], 10)
        indices = stratified_indices(y, 9, seed=17)
        capped_X, capped_y = _stratified_cap(X, y, 9, seed=17)
        np.testing.assert_array_equal(X[indices], capped_X)
        np.testing.assert_array_equal(y[indices], capped_y)

    def test_explicit_openbmi_fold_plan_is_disjoint_and_exhaustive(self):
        subjects = [f"S{index:02d}" for index in range(1, 55)]
        plans = _fold_plans("openbmi_mi", subjects, seed=42)
        seen_test = set()
        for plan in plans:
            fit = set(plan["fit_subjects"])
            validation = set(plan["validation_subjects"])
            test = set(plan["test_subjects"])
            self.assertFalse(fit & validation)
            self.assertFalse(fit & test)
            self.assertFalse(validation & test)
            self.assertEqual(fit | validation | test, set(subjects))
            self.assertFalse(seen_test & test)
            seen_test |= test
        self.assertEqual(seen_test, set(subjects))

    def test_variant_mask_is_fixed_half_and_not_seed_reconstructed_by_runner(self):
        first = _variant_mask(11, seed=5)
        second = _variant_mask(11, seed=5)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(int(first.sum()), 5)

    def test_atomic_json_never_exposes_partial_name(self):
        path = self.root / "manifest.json"
        atomic_json_dump({"status": "complete"}, path)
        with open(path) as handle:
            self.assertEqual(json.load(handle)["status"], "complete")
        self.assertEqual(list(self.root.glob("*.partial-*")), [])

    def test_second_builder_cannot_hold_same_lock(self):
        lock = self.root / ".lock"
        queue = multiprocessing.Queue()
        with exclusive_lock(lock):
            process = multiprocessing.Process(
                target=_try_lock, args=(str(lock), queue)
            )
            process.start()
            process.join(5)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(queue.get(timeout=1), "blocked")

    def test_provenance_sampler_is_bit_identical_to_v3(self):
        source = np.random.RandomState(3).randn(8, 512).astype(np.float32)
        base = NoiseInjectorV2.__new__(NoiseInjectorV2)
        base.rng = np.random.RandomState(9)
        base._noise_cache = {"EOG": source}
        traced = ProvenanceNoiseInjector.__new__(ProvenanceNoiseInjector)
        traced.rng = np.random.RandomState(9)
        traced._noise_cache = {"EOG": source}
        traced._artifact_indices = {"EOG": np.arange(8, dtype=np.int64) + 20}
        expected = base._sample_noise("EOG", 5, 1024)
        actual = traced._sample_noise("EOG", 5, 1024)
        np.testing.assert_array_equal(actual, expected)
        provenance = traced.last_sampling_provenance
        self.assertEqual(provenance["artifact_source_index"].shape[0], 5)
        valid = provenance["artifact_source_index"] >= 0
        self.assertTrue(np.all(provenance["artifact_source_index"][valid] >= 20))

    def test_denoiser_assignment_contract_rejects_uncovered_trials(self):
        noisy = np.zeros((3, 2, 8), dtype=np.float32)
        with self.assertRaises(ValueError):
            _denoise_selected(
                noisy, np.array([0, 2, 0]), np.array([0, 1, 2]),
                ["EOG", "EMG"], "dummy", "openbmi_mi", "cpu", 2,
            )
        with self.assertRaises(ValueError):
            _denoise_selected(
                noisy, np.array([0, 1]), np.array([0, 1]),
                ["EOG", "EMG"], "dummy", "openbmi_mi", "cpu", 2,
            )

    def test_training_identity_is_device_independent_but_uid_dependent(self):
        record = {"sha256": "data"}
        labels = {"sha256": "labels"}
        uid_a = {"sha256": "uid-a"}
        uid_b = {"sha256": "uid-b"}
        fold = {"fold_content_sha256": "fold"}
        with patch(
            "run_benchmark_v4._classifier_code_identity", return_value={}
        ):
            first = _training_dependency(
                fold, "CSP_LDA", "frozen_clean", "none", record, record,
                labels, labels, uid_a, uid_a,
                {"sfreq": 256, "device": "cuda:0"}, 4,
            )
            second = _training_dependency(
                fold, "CSP_LDA", "frozen_clean", "none", record, record,
                labels, labels, uid_a, uid_a,
                {"sfreq": 256, "device": "cuda:3"}, 4,
            )
            changed_uid = _training_dependency(
                fold, "CSP_LDA", "frozen_clean", "none", record, record,
                labels, labels, uid_b, uid_a,
                {"sfreq": 256, "device": "cuda:0"}, 4,
            )
        self.assertEqual(first, second)
        self.assertNotEqual(first, changed_uid)

    def test_classifier_checkpoint_is_hashed_and_reused(self):
        dependency = {"version": 1}
        X = np.zeros((2, 1, 4), dtype=np.float32)
        y = np.array([0, 1], dtype=np.int64)
        fake = SimpleNamespace(best_epoch_=3, best_val_score_=0.75)
        with patch("run_benchmark_v4._train_one", return_value=fake) as train:
            first, first_manifest = _train_or_load(
                self.root / "checkpoints", dependency, "CSP_LDA", {},
                X, y, X, y, 1,
            )
            second, second_manifest = _train_or_load(
                self.root / "checkpoints", dependency, "CSP_LDA", {},
                X, y, X, y, 1,
            )
        self.assertEqual(train.call_count, 1)
        self.assertEqual(first.best_epoch_, second.best_epoch_)
        self.assertEqual(
            first_manifest["dependency_sha256"],
            second_manifest["dependency_sha256"],
        )

    def test_incomplete_classifier_manifest_is_rejected(self):
        dependency = {"version": 2}
        from utils.prepared_cache_v4 import sha256_json
        digest = sha256_json(dependency)
        checkpoint_dir = self.root / "checkpoints" / digest
        checkpoint_dir.mkdir(parents=True)
        atomic_json_dump({
            "status": "building", "dependency_sha256": digest,
        }, checkpoint_dir / "manifest.json")
        X = np.zeros((2, 1, 4), dtype=np.float32)
        y = np.array([0, 1], dtype=np.int64)
        with self.assertRaises(ValueError):
            _train_or_load(
                self.root / "checkpoints", dependency, "CSP_LDA", {},
                X, y, X, y, 1,
            )

    def test_reclaim_requires_matching_completed_result(self):
        model_dir = self.root / "folds" / "fold_0" / "denoisers" / "FCNN"
        model_dir.mkdir(parents=True)
        atomic_json_dump({
            "status": "complete", "dependency_sha256": "dependency",
            "content_sha256": "content",
        }, model_dir / "manifest.json")
        (model_dir / "generated.npy").write_bytes(b"generated")
        result = self.root / "result.json"
        atomic_json_dump({
            "status": "complete", "fold": 0, "denoisers": ["FCNN"],
            "denoiser_dependencies": {"FCNN": "dependency"},
            "denoiser_contents": {"FCNN": "content"},
        }, result)
        argv = [
            "reclaim_denoiser_cache_v4.py", "--cache-dir", str(self.root),
            "--fold", "0", "--denoiser", "FCNN", "--result", str(result),
        ]
        with patch("sys.argv", argv):
            reclaim_main()
        self.assertFalse(model_dir.exists())
        tombstone = (
            self.root / "folds" / "fold_0" / "denoisers" / "reclaimed"
            / "FCNN.json"
        )
        self.assertEqual(json.loads(tombstone.read_text())["status"], "reclaimed")


if __name__ == "__main__":
    unittest.main()
