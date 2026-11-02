"""Portability tests requiring the neural-smoke dependency environment."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import savemat


class DataPathTests(unittest.TestCase):
    def test_bcic_loader_uses_explicit_root_without_default_data_tree(self):
        runtime = Path(__file__).resolve().parents[1] / 'runtime_source'
        sys.path.insert(0, str(runtime))
        try:
            spec = importlib.util.spec_from_file_location('bcic_path_test', runtime / 'tasks/mi_bci/loader.py')
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                module._DATA_DIR = root / 'nonexistent-default-root'
                for name, label in [('first', 1), ('second', 2)]:
                    subject = root / name / 'A01'
                    subject.mkdir(parents=True)
                    for session in ['training', 'evaluation']:
                        savemat(subject / f'{session}.mat', {
                            'EEG_data': np.ones((22, 1000, 2), dtype=np.float32),
                            'label': np.full((2, 1), label, dtype=np.int64),
                        })
                first = module.BCIC2aLoader(root / 'first')
                second = module.BCIC2aLoader(root / 'second')
                self.assertEqual(first.list_subjects(), ['A01'])
                self.assertEqual(second.list_subjects(), ['A01'])
                _, y1 = first.load_subject('A01', 'train')
                _, y2 = second.load_subject('A01', 'train')
                np.testing.assert_array_equal(y1, [0, 0])
                np.testing.assert_array_equal(y2, [1, 1])
        finally:
            sys.path.remove(str(runtime))


if __name__ == '__main__':
    unittest.main()
