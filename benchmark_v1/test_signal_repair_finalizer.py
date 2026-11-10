import unittest
from tools.finalize_sleep_signal_repair import completion_ready


class FinalizerTests(unittest.TestCase):
    def test_partial_batch_never_produces_final_report(self):
        state = {'stage': 'full', 'complete_count': 381, 'expected': 382, 'running': {'last': {}}, 'pending': 0, 'failed': {}}
        acceptance = {'status': 'passed', 'jobs': 382, 'registry_sha256': 'r', 'worker_sha256': 'w'}
        self.assertFalse(completion_ready(state, acceptance, 'r', 'w'))

    def test_complete_label_needs_matching_acceptance_and_zero_running(self):
        state = {'stage': 'complete', 'complete_count': 382, 'expected': 382, 'running': {}, 'pending': 0, 'failed': {}}
        with self.assertRaises(ValueError):
            completion_ready(state, None, 'r', 'w')
        acceptance = {'status': 'passed', 'jobs': 382, 'registry_sha256': 'r', 'worker_sha256': 'old'}
        with self.assertRaises(ValueError):
            completion_ready(state, acceptance, 'r', 'w')
        acceptance['worker_sha256'] = 'w'
        self.assertTrue(completion_ready(state, acceptance, 'r', 'w'))
        state['running'] = {'still-active': {}}
        with self.assertRaises(ValueError):
            completion_ready(state, acceptance, 'r', 'w')

    def test_failures_stop_finalizer(self):
        with self.assertRaises(ValueError):
            completion_ready({'stage': 'full', 'failed': {'job': 'parity mismatch'}}, None, 'r', 'w')


if __name__ == '__main__':
    unittest.main()
