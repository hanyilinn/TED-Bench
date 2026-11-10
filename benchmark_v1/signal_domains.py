"""Provenance and comparison gates for the fixed-weight SNR signal table.

These helpers label existing measurements; they never rescale measurements or
pretend that metrics computed before and after resampling are interchangeable.
"""
from collections import Counter, defaultdict
import math


def annotate_signal_rows(rows, jobs):
    jobs = {j['id']: j for j in jobs}
    result = []
    seen = {}
    domain_counts = Counter()
    for row in rows:
        if 'signal_repair' in row or row.get('signal_metrics_origin') == 'hash_verified_100hz_sleep_signal_repair':
            raise ValueError('Already repaired signal rows must not be reannotated as historical inputs')
        j = jobs[row['job']]
        task = j['task']
        if task == 'sleep':
            old_neural = row['origin'] == 'reused' and row['model'] != 'WaveletBayes'
            domain, sfreq = ('sleep_denoiser_256hz', 256) if old_neural else ('sleep_decoder_100hz', 100)
            series_status = 'requires_harmonization_for_ten_bin_comparison' if row['model'] != 'WaveletBayes' else 'single_measurement_domain'
        elif task == 'mi':
            domain, sfreq, series_status = 'mi_native_256hz', 256, 'single_measurement_domain'
        elif task == 'emotion':
            domain, sfreq, series_status = 'deap_continuous_128hz', 128, 'single_measurement_domain'
        else:
            raise ValueError('Unregistered signal task: ' + str(task))
        meta = {'task': task, 'dataset': j.get('dataset', 'DEAP' if task == 'emotion' else ''),
                'paradigm': j.get('paradigm', 'subject_dependent_trial_cv' if task == 'emotion' else ''),
                'decoder': j.get('decoder', 'not_decoder_specific'),
                'split': str(j.get('split', j.get('subject', ''))),
                'measurement_domain': domain, 'signal_sfreq_hz': sfreq,
                'nominal_snr_db': row['snr_db'],
                'snr_label_semantics': 'nominal_injection_setting_not_measured_full_band_snr',
                'signal_snr_series_status': series_status,
                'aggregation_eligible': True, 'source_replica_of': None}
        comparison = tuple(meta[k] for k in ['task', 'dataset', 'paradigm', 'decoder']) + (row['interface'], domain, str(sfreq))
        meta['signal_comparison_key'] = '|'.join(comparison)
        current = {**row, **meta}
        # MI's 2+3 denoiser source cohorts each contain the same Wavelet baseline.
        # Retain both provenance records but never treat them as independent data.
        physical = comparison + (meta['split'], row['artifact'], row['snr_db'], row['model'])
        if physical in seen:
            previous = seen[physical]
            if not (task == 'mi' and row['model'] == 'WaveletBayes'):
                raise ValueError('Unexpected duplicate signal evaluation')
            if previous['signal_metrics'] != row['signal_metrics']:
                raise ValueError('Replicated MI Wavelet signal values disagree')
            current['aggregation_eligible'] = False
            current['source_replica_of'] = previous['job']
        else:
            seen[physical] = current
        domain_counts[domain] += 1
        result.append(current)
    audit = {
        'status': 'task_tables_unchanged_signal_domain_annotations_added',
        'signal_rows': len(result), 'measurement_domain_counts': dict(domain_counts),
        'source_replicas_retained_not_independent': sum(not r['aggregation_eligible'] for r in result),
        'full_ten_bin_sleep_neural_signal_comparison': 'blocked_until_same_domain_metrics_are_recomputed',
        'sleep_old_neural_rows_requiring_harmonization': sum(r['measurement_domain'] == 'sleep_denoiser_256hz' for r in result),
        'input_snr_semantics': 'SNR_in is measured in the stated domain; nominal_snr_db remains the frozen injection setting.',
        'required_action': 'Recompute historical sleep neural signal metrics at 100 Hz from verified waveforms in a separate output version before comparing all ten bins or old-bin neural vs Wavelet signals.',
        'non_action': 'Do not convert RRMSE, CC, SNR or PSD metrics by a sampling-rate multiplier; scalar summaries cannot reconstruct resampled waveforms.',
    }
    return result, audit


def assert_signal_comparable(rows, expected_snrs=None):
    """Fail before pooling unlike domains or counting source replicas twice."""
    if not rows:
        raise ValueError('No signal rows')
    if any(not r.get('aggregation_eligible', False) for r in rows):
        raise ValueError('Remove source replicas before signal aggregation')
    if len({r.get('signal_comparison_key') for r in rows}) != 1 or any('signal_comparison_key' not in r for r in rows):
        raise ValueError('Mixed or missing signal comparison domain; harmonization required')
    if expected_snrs is not None:
        grids = defaultdict(set)
        for r in rows:
            grids[(r['split'], r['model'], r['artifact'])].add(r['nominal_snr_db'])
        if any(grid != set(expected_snrs) for grid in grids.values()):
            raise ValueError('Incomplete signal SNR series')
    return True


def input_snr_audit(rows):
    """One full-band input-SNR record per source job/condition/domain."""
    groups = defaultdict(list)
    for row in rows:
        value = row['signal_metrics'].get('SNR_in')
        if value is None or not math.isfinite(float(value)):
            raise ValueError('Missing or non-finite measured SNR_in')
        key = tuple(row[k] for k in ['job', 'task', 'dataset', 'paradigm', 'decoder', 'split',
                                    'artifact', 'nominal_snr_db', 'measurement_domain', 'signal_sfreq_hz'])
        groups[key].append(row)
    audit = []
    names = ['job', 'task', 'dataset', 'paradigm', 'decoder', 'split', 'artifact',
             'nominal_snr_db', 'measurement_domain', 'signal_sfreq_hz']
    for key, values in sorted(groups.items()):
        snrs = [float(r['signal_metrics']['SNR_in']) for r in values]
        low, high = min(snrs), max(snrs)
        if high - low > 1e-7:
            raise ValueError('Input SNR differs between methods in the same domain: ' + str(key))
        audit.append({**dict(zip(names, key)), 'measured_snr_in_db': snrs[0],
                      'measured_minus_nominal_db': snrs[0] - float(key[7]),
                      'method_interface_records': len(values),
                      'same_domain_method_spread_db': high - low})
    return audit
