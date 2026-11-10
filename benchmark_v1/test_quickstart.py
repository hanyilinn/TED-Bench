"""Portable fixture and protocol regression tests; no private assets required."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark_v1.quickstart import score, synthetic, training_augmentation, validate


class QuickstartTests(unittest.TestCase):
    def setUp(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / 'fixture.npz'
            synthetic(fixture, 'mi')
            with np.load(fixture, allow_pickle=False) as archive:
                self.data = {key: archive[key] for key in archive.files}

    def test_column_vector_labels_and_groups_rejected(self):
        for key in ['y_train', 'y_validation', 'y_test', 'group_test', 'classes']:
            with self.subTest(key=key):
                data = copy.deepcopy(self.data)
                data[key] = data[key][:, None]
                with self.assertRaises(ValueError):
                    validate(data)

    def test_scalar_metadata_and_discrete_label_contract(self):
        for key, value in [
            ('task', np.array('unknown')),
            ('sfreq', np.array([128.])),
            ('synthetic', np.array('false')),
            ('synthetic', np.array([False, True])),
            ('y_train', self.data['y_train'].astype(float)),
            ('group_test', np.arange(len(self.data['y_test']), dtype=float)),
            ('X_train', self.data['X_train'].astype(int)),
            ('X_test', self.data['X_test'][:, :, :0]),
        ]:
            with self.subTest(key=key, dtype=value.dtype):
                data = copy.deepcopy(self.data)
                data[key] = value
                with self.assertRaises(ValueError):
                    validate(data)
        del self.data['synthetic']
        with self.assertRaisesRegex(ValueError, 'synthetic'):
            validate(self.data)

    def test_score_does_not_broadcast_column_labels(self):
        truth = np.array([0, 1, 0, 1])
        self.assertEqual(score(truth, truth, np.arange(2), 'mi'), 1.)
        with self.assertRaises(ValueError):
            score(truth[:, None], truth, np.arange(2), 'mi')

    def test_augmentation_covers_all_artifacts_without_order_assignment(self):
        x = self.data['X_train']
        mix, replace, artifact = training_augmentation(x, 128.)
        self.assertEqual(set(artifact[replace]), {'EOG', 'EMG', 'ECG', 'motion'})
        self.assertTrue(replace.any())
        self.assertTrue((~replace).any())
        # Regression fixture is cyclically class ordered. All classes must
        # retain both clean and augmented examples, and no class determines
        # the corruption type as it did under artifact = index % 4.
        for label in self.data['classes']:
            mask = self.data['y_train'] == label
            self.assertTrue(replace[mask].any())
            self.assertTrue((~replace[mask]).any())
            self.assertGreater(len(set(artifact[mask])), 1)
        repeated = training_augmentation(x, 128.)
        for actual, expected in zip(repeated, [mix, replace, artifact]):
            np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
    unittest.main()
