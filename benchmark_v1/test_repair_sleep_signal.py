"""CPU tests for signal-repair gates; not a real-GPU parity acceptance."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark_v1.control_common import atomic, read
from benchmark_v1.quickstart import array_hash
from benchmark_v1.repair_sleep_signal import (
    METRICS, output_location, repair_condition, validate_entry,
)


class RepairSleepSignalTests(unittest.TestCase):
    def setUp(self):
        self.clean = np.arange(48, dtype=np.float32).reshape(2, 24) / 100
        self.noisy = self.clean + np.float32(.2)
        self.restored = (self.noisy - np.float32(.1))[:, None, :]
        self.alpha = .5
        self.expected = {
            'current_denoised_sha256': array_hash(self.restored[:, 0, :]),
            'residual': {'mixed_sha256': array_hash(
                (self.noisy[:, None, :] + self.alpha * (self.restored - self.noisy[:, None, :]))[:, 0, :])},
        }
        self.source = {'noise_type': 'EOG', 'snr_db': -5.,
                       'current_noisy_sha256': array_hash(self.noisy),
                       'denoisers': {'EEGDnet': self.expected}}
        self.control = {'parity': {'EEGDnet/EOG': {'batch_size': 16}}}
        self.out = {'identity': {'job_id': 'sleep/test'}, 'conditions': {}}
        self.calls = {'denoise': 0, 'metrics': 0, 'save': 0}

    def denoise(self, data, den, noise, batch):
        self.calls['denoise'] += 1
        self.assertEqual((den, noise, batch), ('EEGDnet', 'EOG', 16))
        return self.restored.copy()

    def metric(self, noisy, restored, clean, sfreq):
        self.calls['metrics'] += 1
        self.assertEqual(sfreq, 100.)
        self.assertEqual(noisy.shape, clean.shape)
        return {key: float(np.mean((restored - clean) ** 2)) for key in METRICS}

    def save(self):
        self.calls['save'] += 1

    def run_condition(self, save=None):
        repair_condition(self.out, 'EOG_-5.0dB', self.source, self.control,
                         ['EEGDnet'], self.alpha, self.clean, self.noisy,
                         self.noisy[:, None, :], array_hash, lambda x: x.copy(),
                         self.denoise, self.metric, save or self.save)

    def test_contamination_mismatch_rejected_before_inference(self):
        self.source['current_noisy_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'contamination parity'):
            self.run_condition()
        self.assertEqual(self.calls, {'denoise': 0, 'metrics': 0, 'save': 0})
        self.assertEqual(self.out['conditions'], {})

    def test_each_processed_interface_requires_historical_parity(self):
        for field in ['generic', 'residual']:
            with self.subTest(field=field):
                self.setUp()
                if field == 'generic':
                    self.expected['current_denoised_sha256'] = 'changed'
                else:
                    self.expected['residual']['mixed_sha256'] = 'changed'
                with self.assertRaisesRegex(ValueError, 'denoised parity'):
                    self.run_condition()
                self.assertEqual(self.calls['metrics'], 0)
                self.assertEqual(self.calls['save'], 0)
                self.assertEqual(self.out['conditions']['EOG_-5.0dB']['methods'], {})

    def test_resume_does_not_repeat_committed_inference_or_metrics(self):
        self.run_condition()
        first = copy.deepcopy(self.out)
        self.run_condition()
        self.assertEqual(self.calls, {'denoise': 1, 'metrics': 2, 'save': 1})
        self.assertEqual(self.out, first)
        entry = self.out['conditions']['EOG_-5.0dB']['methods']['EEGDnet']
        entry['modes']['generic']['signal_metrics']['CC'] += 1
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.run_condition()

    def test_output_guard_and_atomic_save_preserve_originals(self):
        with tempfile.TemporaryDirectory() as tmp:
            experiment = Path(tmp)
            registry = experiment / 'asset_registry_r3.json'
            source = experiment / 'run_r3' / 'source.json'
            atomic(registry, {'immutable': 'registry'})
            atomic(source, self.source)
            before = {p: p.read_bytes() for p in [registry, source]}
            arrays = [self.clean.copy(), self.noisy.copy()]
            for invalid in [registry, source, experiment.parent / 'elsewhere.json']:
                with self.subTest(path=invalid), self.assertRaises(ValueError):
                    output_location(invalid, registry)
            output = output_location(experiment / 'signal_repair_r1/job/manifest.json', registry)
            self.run_condition(lambda: atomic(output, self.out))
            self.assertEqual(read(output), self.out)
            for path, old in before.items():
                self.assertEqual(path.read_bytes(), old)
            np.testing.assert_array_equal(self.clean, arrays[0])
            np.testing.assert_array_equal(self.noisy, arrays[1])
            entry = read(output)['conditions']['EOG_-5.0dB']['methods']['EEGDnet']
            validate_entry(entry, self.expected, 16)


if __name__ == '__main__':
    unittest.main()
