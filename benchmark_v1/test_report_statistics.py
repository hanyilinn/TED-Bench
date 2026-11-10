"""Regression tests for statistical aggregation, independent of real results."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from benchmark_v1.effects import effects
from benchmark_v1.report import MEASURES
from benchmark_v1.report_snr import average_deap_seeds
from benchmark_v1.control_common import file_sha
from benchmark_v1.revise_snr_report import revise
from benchmark_v1.signal_domains import annotate_signal_rows,assert_signal_comparable,input_snr_audit


class SeedAggregationTests(unittest.TestCase):
    def rows(self, scores):
        return [dict(seed=seed, **effects(*score))
                for seed, score in zip([1104, 1105, 1106], scores)]

    def test_recovery_is_ratio_of_same_reported_effects(self):
        values = self.rows([(.8, .4, .6), (.7, .5, .4), (.6, .5, .6)])
        row = average_deap_seeds(values)
        self.assertAlmostEqual(row['recovery_fraction'],
                               row['plugin_gain'] / row['corruption_loss'])
        self.assertNotAlmostEqual(row['recovery_fraction'],
                                  sum(v['recovery_fraction'] for v in values) / 3)
        for measure in MEASURES:
            if values[0][measure] is not None:
                self.assertEqual(row[measure], sum(v[measure] for v in values) / 3)

    def test_one_seed_small_loss_does_not_blank_defined_mean_ratio(self):
        values = self.rows([(.5, .5, .6), (.8, .4, .6), (.7, .5, .6)])
        self.assertIsNone(values[0]['recovery_fraction'])
        row = average_deap_seeds(values)
        self.assertAlmostEqual(row['recovery_fraction'],
                               row['plugin_gain'] / row['corruption_loss'])

    def test_small_mean_loss_still_blanks_ratio(self):
        values = self.rows([(.4, .6, .7), (.6, .5, .7), (.6, .5, .7)])
        self.assertIsNone(average_deap_seeds(values)['recovery_fraction'])

    def test_missing_or_duplicate_seed_blocks_aggregation(self):
        values = self.rows([(.8, .4, .6)] * 3)
        with self.assertRaisesRegex(ValueError, 'paired seeds incomplete'):
            average_deap_seeds(values[:2])
        values[2]['seed'] = 1105
        with self.assertRaisesRegex(ValueError, 'paired seeds incomplete'):
            average_deap_seeds(values)


class SignalDomainTests(unittest.TestCase):
    def test_repaired_100hz_rows_cannot_be_relabelled_by_historical_origin(self):
        row = {'origin': 'reused', 'measurement_domain': 'sleep_decoder_100hz',
               'signal_metrics_origin': 'hash_verified_100hz_sleep_signal_repair'}
        before = dict(row)
        with self.assertRaisesRegex(ValueError, 'Already repaired'):
            annotate_signal_rows([row], [])
        self.assertEqual(row, before)

    def test_old_sleep_neural_and_new_metrics_cannot_be_pooled(self):
        jobs = [{'id': 'sleep/job', 'task': 'sleep', 'decoder': 'AttnSleep',
                 'dataset': 'sleepedf78', 'paradigm': 'subject_wise', 'split': 'fold_01'}]
        base = {'job': 'sleep/job', 'artifact': 'EOG', 'model': 'EEGDnet',
                'interface': 'generic', 'signal_metrics': {'SNR_in': -3.}}
        rows = [{**base, 'snr_db': -5, 'origin': 'reused'},
                {**base, 'snr_db': -4, 'origin': 'new'}]
        annotated, audit = annotate_signal_rows(rows, jobs)
        self.assertEqual([r['signal_sfreq_hz'] for r in annotated], [256, 100])
        self.assertEqual([r['nominal_snr_db'] for r in annotated], [-5, -4])
        self.assertEqual(audit['sleep_old_neural_rows_requiring_harmonization'], 1)
        with self.assertRaisesRegex(ValueError, 'domain'):
            assert_signal_comparable(annotated)
        with self.assertRaisesRegex(ValueError, 'Incomplete signal SNR'):
            assert_signal_comparable(annotated[1:], expected_snrs=[-5, -4])

    def test_wavelet_source_replicas_do_not_count_as_independent(self):
        jobs = [{'id': 'mi/' + root, 'task': 'mi', 'dataset': 'mi_bci',
                 'paradigm': 'cross_session', 'split': 'A01'} for root in ['two', 'three']]
        rows = [{'job': j['id'], 'artifact': 'EOG', 'model': 'WaveletBayes',
                 'interface': 'native', 'snr_db': -5, 'origin': 'reused',
                 'signal_metrics': {'SNR_in': -4.8}} for j in jobs]
        annotated, audit = annotate_signal_rows(rows, jobs)
        self.assertEqual(audit['source_replicas_retained_not_independent'], 1)
        self.assertFalse(annotated[1]['aggregation_eligible'])
        with self.assertRaisesRegex(ValueError, 'source replicas'):
            assert_signal_comparable(annotated)
        self.assertTrue(assert_signal_comparable(annotated[:1], expected_snrs=[-5]))
        rows[1]['signal_metrics']['SNR_in'] = -3.0
        with self.assertRaisesRegex(ValueError, 'disagree'):
            annotate_signal_rows(rows, jobs)

    def test_input_snr_is_consistent_between_methods_in_same_domain(self):
        jobs = [{'id': 'emotion/sub02', 'task': 'emotion', 'subject': 2}]
        rows = [{'job': jobs[0]['id'], 'artifact': 'EOG', 'model': den,
                 'interface': 'locked_development_alpha', 'snr_db': -7, 'origin': 'new',
                 'signal_metrics': {'SNR_in': -6.99999999}} for den in ['EEGDnet', 'SimpleCNN']]
        annotated, _ = annotate_signal_rows(rows, jobs)
        audit = input_snr_audit(annotated)
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]['method_interface_records'], 2)
        annotated[1]['signal_metrics']['SNR_in'] = -5
        with self.assertRaisesRegex(ValueError, 'Input SNR differs'):
            input_snr_audit(annotated)


class CorrectionArtifactTests(unittest.TestCase):
    def test_already_corrected_source_is_rejected_before_creating_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source', Path(tmp) / 'second_correction'
            source.mkdir()
            for name in ['correction_receipt.json', 'CORRECTION_README.md']:
                marker = source / name
                marker.write_text('existing correction provenance', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'already a corrected report'):
                    revise(source, output)
                self.assertFalse(output.exists())
                self.assertEqual(marker.read_text(encoding='utf-8'), 'existing correction provenance')
                marker.unlink()

    def test_source_readme_and_hashes_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'source', Path(tmp) / 'corrected'
            source.mkdir()
            row = {'task': 'emotion', 'corruption_loss': .2,
                   'plugin_gain': .1, 'recovery_fraction': .8}
            with (source / 'standard_cells.csv').open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader(); writer.writerow(row)
            for name in ['standard_results.csv', 'independent_units.csv', 'deap_seed_cells.csv']:
                (source / name).write_text('task\nemotion\n', encoding='utf-8')
            (source / 'signal_cells.json').write_text('[]', encoding='utf-8')
            (source / 'README.md').write_text('Preserve this original provenance.\n', encoding='utf-8')
            receipt = revise(source, output)
            self.assertEqual((output / 'README.md').read_bytes(), (source / 'README.md').read_bytes())
            self.assertTrue((output / 'CORRECTION_README.md').is_file())
            for name, expected in receipt['output_sha256'].items():
                self.assertEqual(file_sha(output / name), expected)
            with self.assertRaisesRegex(ValueError, 'overwrite'):
                revise(source, output)


if __name__ == '__main__':
    unittest.main()
