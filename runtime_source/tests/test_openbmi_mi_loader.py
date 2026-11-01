import unittest
from pathlib import Path

import numpy as np

from tasks.openbmi_mi.loader import OpenBMIMILoader


class _SyntheticOpenBMILoader(OpenBMIMILoader):
    def __init__(self):
        self._subjects = [f"S{number:02d}" for number in range(1, 11)]
        self.seed = 42

    def load_subject_256hz_trials(self, subject_id):
        label = int(subject_id[1:])
        X = np.full((2, 2, 4), label, dtype=np.float32)
        y = np.array([0, 1], dtype=np.int64)
        return X, y


class OpenBMISplitTests(unittest.TestCase):
    def test_subject_kfold_is_disjoint_and_exhaustive(self):
        loader = _SyntheticOpenBMILoader()
        all_subjects = set(loader.list_subjects())
        seen_test_subjects = set()
        splits = list(loader.subject_kfold_splits(n_folds=5))
        self.assertEqual(len(splits), 5)
        for split in splits:
            _, train_subjects, test_subjects, X_train, y_train, X_test, y_test, metadata = split
            self.assertFalse(set(train_subjects) & set(test_subjects))
            self.assertEqual(set(train_subjects) | set(test_subjects), all_subjects)
            self.assertFalse(seen_test_subjects & set(test_subjects))
            seen_test_subjects.update(test_subjects)
            self.assertEqual(len(X_train), len(y_train))
            self.assertEqual(len(X_test), len(y_test))
            self.assertEqual(metadata["phase"], "offline_training_only")
            self.assertEqual(metadata["sessions"], [1, 2])
        self.assertEqual(seen_test_subjects, all_subjects)


class OpenBMIDataIntegrationTests(unittest.TestCase):
    def test_subject_one_real_data_contract(self):
        data_dir = Path(
            "/data2/ylhan2026/09_Benchmark_EEGDenoise/data/openbmi/raw"
        )
        if not data_dir.exists():
            self.skipTest("OpenBMI data are not installed on this host")
        loader = OpenBMIMILoader(data_dir=data_dir, subjects=[1])
        X, y = loader.load_subject_256hz_trials("S01")
        self.assertEqual(X.shape, (200, 62, 1024))
        self.assertEqual(X.dtype, np.float32)
        self.assertTrue(np.isfinite(X).all())
        classes, counts = np.unique(y, return_counts=True)
        np.testing.assert_array_equal(classes, [0, 1])
        np.testing.assert_array_equal(counts, [100, 100])


if __name__ == "__main__":
    unittest.main()
