"""Adversarial merge-gate tests; compact synthetic files, no model inference."""
import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from benchmark_v1.control_common import file_sha, read
from benchmark_v1 import merge_sleep_signal_repair as merger
from benchmark_v1 import repair_sleep_signal as repair
from benchmark_v1.signal_domains import annotate_signal_rows
from benchmark_v1.snr_common import SPEC, spec


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')


def metrics(snr):
    return {k: float(snr) if k == 'SNR_in' else .1 for k in repair.METRICS}


class MergeFixture:
    """One physical job fixture; tests patch only the cardinality constants.

    Production cardinalities are independently asserted as 382 / 30,560 below.
    All worker, checksum, original waveform and report hash gates remain real.
    """
    def __init__(self, root):
        self.root = root
        self.source = root / 'corrected_report_r2'
        self.original = root / 'run_r3/standard_report'
        self.run = root / 'sleep_signal_repair_r1'
        self.output = root / 'corrected_report_r3'
        self.registry = root / 'asset_registry_r3.json'
        self.worker = Path(repair.__file__).resolve()
        self.worker_sha = file_sha(self.worker)
        self.jid = 'sleep/AttnSleep/mass_ss3/subject_wise/fold_01'
        self.manifest = self.run / 'outputs' / self.jid / 'manifest.json'
        self.source_manifest = root / 'historical_source.json'
        self.control_manifest = root / 'historical_control.json'
        source = {'status': 'complete', 'identity': {'denoisers': sorted(merger.NEURAL_MODELS)}, 'conditions': {}}
        control = {'status': 'complete', 'input_hashes': {'clean100': 'clean100', 'clean256': 'clean256',
                                                       'labels': 'labels', 'recording_ids': 'recording_ids'}, 'parity': {}}
        conditions = {}
        for noise in spec()['artifacts']:
            for den in sorted(merger.NEURAL_MODELS):
                control['parity'][den + '/' + noise] = {'batch_size': 16}
            for snr in spec()['reuse_snr_db']:
                ck = f'{noise}_{snr:.1f}dB'
                source['conditions'][ck] = {'noise_type': noise, 'snr_db': snr,
                    'current_noisy_sha256': 'noisy-' + ck, 'denoisers': {}}
                methods = {}
                for den in sorted(merger.NEURAL_MODELS):
                    hashes = {'generic': ck + '/' + den + '/generic', 'residual': ck + '/' + den + '/residual'}
                    source['conditions'][ck]['denoisers'][den] = {
                        'current_denoised_sha256': hashes['generic'],
                        'residual': {'mixed_sha256': hashes['residual']}}
                    payload = {'batch_size': 16, 'signal_sfreq_hz': 100., 'modes': {
                        mode: {'processed_sha256': h, 'signal_metrics': metrics(snr + 1.)}
                        for mode, h in hashes.items()}}
                    methods[den] = {**payload, 'entry_sha256': repair.payload_hash(payload)}
                conditions[ck] = {'noise': noise, 'snr_db': snr, 'noisy_sha256': 'noisy-' + ck,
                                  'signal_sfreq_hz': 100., 'methods': methods}
        save(self.source_manifest, source)
        save(self.control_manifest, control)
        job = {'id': self.jid, 'task': 'sleep', 'dataset': 'mass_ss3', 'paradigm': 'subject_wise',
               'decoder': 'AttnSleep', 'split': 'fold_01', 'source': str(self.source_manifest),
               'controls': str(self.control_manifest), 'assets': {
                   str(self.source_manifest): file_sha(self.source_manifest),
                   str(self.control_manifest): file_sha(self.control_manifest)}}
        self.job = job
        save(self.registry, {'spec_sha256': file_sha(SPEC), 'code': {str(self.worker): self.worker_sha}, 'jobs': [job]})
        self.registry_sha = file_sha(self.registry)
        identity = {'version': repair.VERSION, 'registry_sha256': self.registry_sha, 'job_id': self.jid,
                    'spec_sha256': file_sha(SPEC), 'worker_sha256': self.worker_sha,
                    'source_sha256': file_sha(self.source_manifest), 'control_sha256': file_sha(self.control_manifest),
                    'signal_sfreq_hz': 100.}
        save(self.manifest, {'identity': identity, 'status': 'complete', 'metric_records': 80,
                             'input_hashes': control['input_hashes'], 'conditions': conditions})
        queue = {'registry_sha256': self.registry_sha, 'worker_sha256': self.worker_sha,
                 'job_ids': [self.jid], 'gpus': ['0', '1', '2', '3']}
        save(self.run / 'queue_identity.json', queue)
        save(self.run / 'acceptance.json', {'status': 'passed', **queue, 'jobs': 1,
                                           'manifest_sha256': {self.jid: file_sha(self.manifest)}})
        signals = []
        for noise in spec()['artifacts']:
            for snr in spec()['target_snr_db']:
                old = snr in spec()['reuse_snr_db']
                for den in sorted(merger.NEURAL_MODELS) + ['WaveletBayes']:
                    for mode in ['generic', 'residual']:
                        signals.append({'job': self.jid, 'artifact': noise, 'snr_db': snr, 'model': den,
                                        'interface': mode, 'origin': 'reused' if old else 'new',
                                        'signal_metrics': metrics(snr + (.5 if old and den != 'WaveletBayes' else 1.))})
        self.original.mkdir(parents=True)
        self.source.mkdir()
        for name in merger.TASK_FILES:
            (self.original / name).write_bytes(b'task,score\r\nsleep,0.5\r\n')
            shutil.copy2(self.original / name, self.source / name)
        save(self.original / 'signal_cells.json', signals)
        annotated, domain_audit = annotate_signal_rows(signals, [job])
        save(self.source / 'signal_cells.json', annotated)
        save(self.source / 'signal_domain_audit.json', domain_audit)
        (self.source / 'CORRECTION_README.md').write_text('Historical correction evidence.', encoding='utf-8')
        (self.source / 'README.md').write_text('Preserve source README.', encoding='utf-8')
        save(self.original.parent / 'acceptance.json', {'status': 'passed', 'registry_sha256': self.registry_sha,
                'jobs': 556, 'cells': 742480, 'coverage': [{'status': 'complete'}] * 72})
        save(self.source / 'correction_receipt.json', {'status': 'corrected_report_from_accepted_source',
                'registry_sha256': self.registry_sha,
                'source_sha256': {p.name: file_sha(p) for p in self.original.iterdir()},
                'output_sha256': {name: file_sha(self.source / name) for name in merger.TASK_FILES | {'signal_cells.json'}}})

    def accept_changed_manifest(self, doc):
        save(self.manifest, doc)
        accepted = read(self.run / 'acceptance.json')
        accepted['manifest_sha256'][self.jid] = file_sha(self.manifest)
        save(self.run / 'acceptance.json', accepted)

    def merge(self):
        return merger.merge(self.source, self.registry, self.run, self.worker, self.worker_sha, self.output)


class MergeRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.f = MergeFixture(Path(self.temp.name))
        for name, value in [('EXPECTED_REGISTRY_SHA256', self.f.registry_sha), ('EXPECTED_JOBS', 1), ('EXPECTED_RECORDS', 80),
                            ('EXPECTED_SIGNAL_ROWS', 480), ('EXPECTED_INPUT_SNR_ROWS', 40), ('EXPECTED_COMPARISON_GROUPS', 2)]:
            p = patch.object(merger, name, value)
            p.start(); self.addCleanup(p.stop)

    def test_complete_merge_preserves_sources_and_all_task_bytes(self):
        before = {p: p.read_bytes() for root in [self.f.source, self.f.original] for p in root.iterdir()}
        result = self.f.merge()
        self.assertEqual(result['status'], 'passed')
        self.assertEqual(result['replaced_signal_records'], 80)
        for path, value in before.items():
            self.assertEqual(path.read_bytes(), value)
        for name in merger.TASK_FILES:
            self.assertEqual((self.f.output / name).read_bytes(), (self.f.source / name).read_bytes())
        original = read(self.f.source / 'signal_cells.json')
        merged = read(self.f.output / 'signal_cells.json')
        changed = 0
        for old, new in zip(original, merged):
            if old['measurement_domain'] == 'sleep_denoiser_256hz':
                changed += 1
                self.assertEqual(new['signal_sfreq_hz'], 100)
                self.assertEqual(new['signal_metrics']['SNR_in'], old['snr_db'] + 1.)
                self.assertIn('signal_repair', new)
            else:
                self.assertEqual(new['signal_metrics'], old['signal_metrics'])
            self.assertEqual(old['snr_db'], new['nominal_snr_db'])
        self.assertEqual(changed, 80)
        for name, sha in result['output_sha256'].items():
            self.assertEqual(file_sha(self.f.output / name), sha)
        self.assertEqual((self.f.output / 'README.md').read_bytes(), (self.f.source / 'README.md').read_bytes())
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            self.f.merge()

    def test_production_requires_exact_382_jobs(self):
        with patch.object(merger, 'EXPECTED_JOBS', 382), patch.object(merger, 'EXPECTED_RECORDS', 30560):
            with self.assertRaisesRegex(ValueError, '382 sleep jobs'):
                self.f.merge()
        self.assertFalse(self.f.output.exists())

    def test_partial_acceptance_is_rejected(self):
        acceptance = read(self.f.run / 'acceptance.json')
        acceptance['manifest_sha256'] = {}
        save(self.f.run / 'acceptance.json', acceptance)
        with self.assertRaisesRegex(ValueError, 'acceptance is incomplete'):
            self.f.merge()
        self.assertFalse(self.f.output.exists())

    def test_changed_accepted_manifest_is_rejected(self):
        doc = read(self.f.manifest)
        doc['metric_records'] = 79
        save(self.f.manifest, doc)
        with self.assertRaisesRegex(ValueError, 'manifest changed'):
            self.f.merge()

    def test_worker_identity_is_checked_beyond_accepted_file_hash(self):
        doc = read(self.f.manifest)
        doc['identity']['worker_sha256'] = 'wrong'
        self.f.accept_changed_manifest(doc)
        with self.assertRaisesRegex(ValueError, 'worker identity'):
            self.f.merge()

    def test_entry_checksum_is_checked_beyond_accepted_file_hash(self):
        doc = read(self.f.manifest)
        entry = doc['conditions']['EOG_-5.0dB']['methods']['EEGDnet']
        entry['modes']['generic']['signal_metrics']['RRMSE'] = .9
        self.f.accept_changed_manifest(doc)
        with self.assertRaisesRegex(ValueError, 'checksum'):
            self.f.merge()

    def test_original_waveform_hash_is_checked_beyond_entry_checksum(self):
        doc = read(self.f.manifest)
        entry = doc['conditions']['EOG_-5.0dB']['methods']['EEGDnet']
        entry['modes']['residual']['processed_sha256'] = 'wrong-waveform'
        entry['entry_sha256'] = repair.payload_hash({k: v for k, v in entry.items() if k != 'entry_sha256'})
        self.f.accept_changed_manifest(doc)
        with self.assertRaisesRegex(ValueError, 'waveform hash'):
            self.f.merge()

    def test_frozen_source_manifest_is_rechecked(self):
        doc = read(self.f.source_manifest)
        doc['unrecorded_change'] = True
        save(self.f.source_manifest, doc)
        with self.assertRaisesRegex(ValueError, 'source/control manifest changed'):
            self.f.merge()

    def test_original_and_r2_tables_are_rechecked(self):
        for location in [self.f.source, self.f.original]:
            path = location / 'standard_results.csv'
            prior = path.read_bytes()
            path.write_bytes(prior + b'changed')
            with self.assertRaisesRegex(ValueError, 'source hash changed'):
                self.f.merge()
            path.write_bytes(prior)
        self.assertFalse(self.f.output.exists())

    def test_missing_or_duplicate_source_record_blocks_merge(self):
        _, repaired, evidence = merger.validate_accepted_repair(self.f.registry, self.f.run, self.f.worker, self.f.worker_sha)
        rows = read(self.f.source / 'signal_cells.json')
        target = next(i for i, r in enumerate(rows) if r['measurement_domain'] == 'sleep_denoiser_256hz')
        with self.assertRaisesRegex(ValueError, 'full 208,120 records'):
            merger.merge_records(rows[:target] + rows[target + 1:], repaired, evidence)
        duplicated = copy.deepcopy(rows)
        different = next(i for i, r in enumerate(rows) if r['measurement_domain'] == 'sleep_denoiser_256hz' and i != target)
        duplicated[different] = copy.deepcopy(rows[target])
        with self.assertRaisesRegex(ValueError, 'duplicated'):
            merger.merge_records(duplicated, repaired, evidence)

    def test_output_cannot_overlap_source_tree(self):
        with self.assertRaisesRegex(ValueError, 'separate'):
            merger.merge(self.f.source, self.f.registry, self.f.run, self.f.worker, self.f.worker_sha,
                         self.f.source / 'nested')
        self.assertFalse((self.f.source / 'nested').exists())


if __name__ == '__main__':
    unittest.main()
