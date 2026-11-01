import unittest

import numpy as np

from run_clean_cross_session import _cache_identity, _stratified_session_split


class CleanCrossSessionContractTests(unittest.TestCase):
    def test_stratified_split_is_disjoint_exhaustive_and_balanced(self):
        labels = np.repeat(np.arange(4), 25)
        fit, validation = _stratified_session_split(labels, 0.2, 42)
        self.assertEqual(len(fit), 80)
        self.assertEqual(len(validation), 20)
        self.assertFalse(set(fit) & set(validation))
        self.assertEqual(set(fit) | set(validation), set(range(100)))
        np.testing.assert_array_equal(np.bincount(labels[validation]), [5, 5, 5, 5])

    def test_model_seed_does_not_change_fixed_data_split(self):
        labels = np.repeat(np.arange(2), 50)
        first = _stratified_session_split(labels, 0.2, 42)
        second = _stratified_session_split(labels, 0.2, 42)
        np.testing.assert_array_equal(first[0], second[0])
        np.testing.assert_array_equal(first[1], second[1])

    def test_openbmi_scope_records_both_labeled_blocks(self):
        identity = _cache_identity("openbmi_mi", "S01")
        self.assertIn("both_labeled", identity["data_scope"])


if __name__ == "__main__":
    unittest.main()
