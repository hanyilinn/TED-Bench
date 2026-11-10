import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from tools.schedule_sleep_signal_repair import active_workers, atomic, digest, validate_manifest


class RepairQueueTests(unittest.TestCase):
    def test_prior_real_worker_command_blocks_duplicate_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / 'sleep_signal_repair_r1'
            worker = Path(folder) / 'worker.py'
            process = SimpleNamespace(pid=42, info={'cmdline': ['python', str(worker), '--output', str(run / 'outputs/sleep/job/manifest.json')], 'create_time': 123.})
            unrelated = SimpleNamespace(pid=43, info={'cmdline': ['python', str(worker), '--output', str(Path(folder) / 'another/manifest.json')], 'create_time': 124.})
            with patch('psutil.process_iter', return_value=[process, unrelated]):
                self.assertEqual([v['pid'] for v in active_workers(worker, run)], [42])

    def test_completed_label_does_not_bypass_worker_or_grid_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            source, control, result = p/'source.json', p/'control.json', p/'result.json'
            atomic(source, {}); atomic(control, {})
            job = {'id': 'sleep/x', 'source': str(source), 'controls': str(control)}
            data = {'status': 'complete', 'identity': {'registry_sha256': 'registry', 'job_id': 'sleep/x', 'worker_sha256': 'wrong', 'signal_sfreq_hz': 100}, 'conditions': {}}
            atomic(result, data)
            validator = SimpleNamespace(validate_complete=lambda *args: None, spec=lambda: {})
            with self.assertRaisesRegex(ValueError, 'identity'):
                validate_manifest(result, job, 'registry', 'worker', validator)
            data['identity'].update(worker_sha256='worker', source_sha256=digest(source), control_sha256=digest(control))
            atomic(result, data)
            with self.assertRaisesRegex(ValueError, 'coverage'):
                validate_manifest(result, job, 'registry', 'worker', validator)
            data['conditions'] = {f'{n}_{s:.1f}dB': {} for n in ['EOG','EMG','ECG','motion'] for s in [-5,0]}
            atomic(result, data)
            def missing_methods(*args):
                raise ValueError('Missing models or parity')
            validator.validate_complete = missing_methods
            with self.assertRaisesRegex(ValueError, 'Missing models'):
                validate_manifest(result, job, 'registry', 'worker', validator)


if __name__ == '__main__':
    unittest.main()
