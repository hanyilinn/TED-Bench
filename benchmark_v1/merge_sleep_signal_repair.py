"""Fail-closed merge of the complete, accepted 100 Hz sleep signal repair.

Creates a new report directory only. No fitting, task rescoring, source edits,
or conversion of old scalar signal metrics is performed here.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import tempfile

from benchmark_v1.control_common import file_sha, module, read
from benchmark_v1.report import write_csv
from benchmark_v1.signal_domains import assert_signal_comparable, input_snr_audit
from benchmark_v1.snr_common import SPEC, spec, verify_files

VERSION = 'sleep-signal-repair-merge-v1-20261109'
EXPECTED_REGISTRY_SHA256 = 'd0160eef78a6093fc2ef0f1e417dd4bf78779845ca28b6bc4a8ae99ef688df91'
EXPECTED_JOBS = 382
EXPECTED_RECORDS = 30560
EXPECTED_SIGNAL_ROWS = 208120
EXPECTED_INPUT_SNR_ROWS = 22240
EXPECTED_COMPARISON_GROUPS = 17
NEURAL_MODELS = {'EEGDnet', 'EEGIFNet', 'SimpleCNN', 'ResCNN', 'CT_DCENet'}
TASK_FILES = {'standard_cells.csv', 'standard_results.csv', 'independent_units.csv', 'deap_seed_cells.csv'}


def checked_hashes(root, expected):
    if not expected:
        raise ValueError('Empty report hash receipt')
    actual = {}
    for name, digest in expected.items():
        if Path(name).name != name or '/' in name or '\\' in name or not name:
            raise ValueError('Report hash entry must be a simple filename')
        actual[name] = file_sha(Path(root) / name)
        if actual[name] != digest:
            raise ValueError('Report source hash changed: ' + str(Path(root) / name))
    return actual


def validate_source_report(source, original, registry_sha):
    receipt = read(source / 'correction_receipt.json')
    if receipt.get('status') != 'corrected_report_from_accepted_source' or receipt.get('registry_sha256') != registry_sha:
        raise ValueError('Source correction receipt is not the registry-bound r2 report')
    required = TASK_FILES | {'signal_cells.json'}
    if not required.issubset(receipt.get('source_sha256', {})) or not required.issubset(receipt.get('output_sha256', {})):
        raise ValueError('Incomplete source report hash chain')
    checked_hashes(original, receipt['source_sha256'])
    checked_hashes(source, receipt['output_sha256'])
    acceptance = read(original.parent / 'acceptance.json')
    if (acceptance.get('status') != 'passed' or acceptance.get('registry_sha256') != registry_sha
            or acceptance.get('jobs') != 556 or acceptance.get('cells') != 742480
            or len(acceptance.get('coverage', [])) != 72
            or any(c.get('status') != 'complete' for c in acceptance['coverage'])):
        raise ValueError('Original task report acceptance is incomplete')
    source_files = sorted(p for p in source.iterdir() if p.is_file())
    return {p.name: file_sha(p) for p in source_files}


def validate_accepted_repair(registry, run, worker, worker_sha):
    registry_sha = file_sha(registry)
    if registry_sha != EXPECTED_REGISTRY_SHA256:
        raise ValueError('Registry differs from the frozen SNR run')
    configuration = spec()
    data = read(registry)
    if data.get('spec_sha256') != file_sha(SPEC):
        raise ValueError('Registry specification hash changed')
    verify_files(data['code'])
    if file_sha(worker) != worker_sha:
        raise ValueError('Worker differs from the expected deployed implementation')
    validator = module('accepted_sleep_signal_repair_validator', worker)
    acceptance = read(run / 'acceptance.json')
    queue = read(run / 'queue_identity.json')
    jobs = [j for j in data['jobs'] if j['task'] == 'sleep']
    ids = [j['id'] for j in jobs]
    if len(ids) != EXPECTED_JOBS or len(set(ids)) != EXPECTED_JOBS:
        raise ValueError('Expected exact frozen set of 382 sleep jobs')
    if (acceptance.get('status') != 'passed' or acceptance.get('jobs') != EXPECTED_JOBS
            or acceptance.get('job_ids') != ids or set(acceptance.get('manifest_sha256', {})) != set(ids)):
        raise ValueError('Repair acceptance is incomplete')
    for evidence in [acceptance, queue]:
        if (evidence.get('registry_sha256') != registry_sha or evidence.get('worker_sha256') != worker_sha
                or evidence.get('job_ids') != ids):
            raise ValueError('Repair queue/acceptance identity differs')
    repaired = {}
    input_hashes = {}
    manifest_hashes = {}
    for job in jobs:
        jid = job['id']
        if Path(jid).is_absolute() or '..' in Path(jid).parts:
            raise ValueError('Unsafe registered job id')
        manifest = run / 'outputs' / jid / 'manifest.json'
        digest = file_sha(manifest)
        if digest != acceptance['manifest_sha256'][jid]:
            raise ValueError('Accepted repair manifest changed: ' + jid)
        doc = read(manifest)
        identity = doc.get('identity', {})
        expected_identity = {'version': validator.VERSION, 'registry_sha256': registry_sha,
                             'job_id': jid, 'spec_sha256': file_sha(SPEC),
                             'worker_sha256': worker_sha, 'signal_sfreq_hz': 100.}
        for role in ['source', 'controls']:
            path = job[role]
            actual = file_sha(path)
            if actual != job['assets'].get(path):
                raise ValueError('Frozen source/control manifest changed: ' + path)
            input_hashes[path] = actual
            expected_identity['source_sha256' if role == 'source' else 'control_sha256'] = actual
        if identity != expected_identity or doc.get('status') != 'complete' or doc.get('metric_records') != 80:
            raise ValueError('Invalid repair worker identity or completion: ' + jid)
        source, control = read(job['source']), read(job['controls'])
        if (source.get('status') != 'complete' or control.get('status') != 'complete'
                or set(source['identity']['denoisers']) != NEURAL_MODELS):
            raise ValueError('Invalid frozen source/control completion: ' + jid)
        # Rechecks all eight conditions, control input hashes, entry checksums,
        # batch sizes, original noisy and both processed-interface waveform hashes.
        validator.validate_complete(doc, source, control, configuration)
        for condition in doc['conditions'].values():
            for den, entry in condition['methods'].items():
                for mode, value in entry['modes'].items():
                    key = (jid, condition['noise'], float(condition['snr_db']), den, mode)
                    if key in repaired:
                        raise ValueError('Duplicate repaired signal key')
                    repaired[key] = {'signal_metrics': value['signal_metrics'],
                                     'processed_sha256': value['processed_sha256'],
                                     'manifest_sha256': digest, 'manifest': str(manifest)}
        manifest_hashes[jid] = digest
    if len(repaired) != EXPECTED_RECORDS:
        raise ValueError('Expected exactly 30,560 repaired signal records')
    evidence = {'registry_sha256': registry_sha, 'worker_sha256': worker_sha,
                'acceptance_sha256': file_sha(run / 'acceptance.json'),
                'queue_identity_sha256': file_sha(run / 'queue_identity.json'),
                'manifest_sha256': manifest_hashes, 'source_control_sha256': input_hashes,
                'code_sha256': data['code'], 'jobs': len(jobs), 'metric_records': len(repaired),
                'verification_scope': 'registry/code/spec, original source/control manifests, accepted repair manifests/worker identity, entry checksums and historical waveform hashes; model weights are not rehashed here (workers verified them before execution)'}
    return data, repaired, evidence


def merge_records(rows, repaired, evidence):
    """Replace exactly the registered historical sleep neural records."""
    if len(rows) != EXPECTED_SIGNAL_ROWS:
        raise ValueError('Source signal table does not contain the full 208,120 records')
    merged = []
    consumed = set()
    for row in rows:
        target = (row.get('task') == 'sleep' and row['model'] in NEURAL_MODELS
                  and float(row['snr_db']) in [-5., 0.])
        if target:
            key = (row['job'], row['artifact'], float(row['snr_db']), row['model'], row['interface'])
            if (key not in repaired or key in consumed or row.get('origin') != 'reused'
                    or row.get('measurement_domain') != 'sleep_denoiser_256hz'
                    or row.get('signal_sfreq_hz') != 256):
                raise ValueError('Missing, duplicated or mislabelled source repair row: ' + str(key))
            fix = repaired[key]
            new = dict(row)
            new.update(signal_metrics=fix['signal_metrics'], measurement_domain='sleep_decoder_100hz',
                       signal_sfreq_hz=100, signal_metrics_origin='hash_verified_100hz_sleep_signal_repair',
                       signal_repair={'manifest': fix['manifest'], 'manifest_sha256': fix['manifest_sha256'],
                                      'processed_sha256': fix['processed_sha256'],
                                      'worker_sha256': evidence['worker_sha256']})
            new['signal_comparison_key'] = '|'.join(
                [str(new[k]) for k in ['task', 'dataset', 'paradigm', 'decoder']]
                + [new['interface'], 'sleep_decoder_100hz', '100'])
            consumed.add(key)
        else:
            new = dict(row)
        # This status is cohort-level metadata. New-bin metric values stay exact.
        if new.get('task') == 'sleep' and new['model'] in NEURAL_MODELS:
            new['signal_snr_series_status'] = 'single_measurement_domain_after_hash_verified_repair'
        merged.append(new)
    if consumed != set(repaired) or len(consumed) != EXPECTED_RECORDS:
        raise ValueError('Source signal table did not consume every repaired record exactly once')
    # Check existing per-series grid and comparison-domain gates; complete repair
    # coverage itself was checked against all 382 registry jobs above.
    groups = defaultdict(list)
    for row in merged:
        if row.get('aggregation_eligible'):
            groups[row['signal_comparison_key']].append(row)
    for values in groups.values():
        assert_signal_comparable(values, expected_snrs=list(range(-7, 3)))
    if len(groups) != EXPECTED_COMPARISON_GROUPS or any(r['measurement_domain'] == 'sleep_denoiser_256hz' for r in merged):
        raise ValueError('Merged signal comparison domains are incomplete')
    audit_rows = input_snr_audit(merged)
    if len(audit_rows) != EXPECTED_INPUT_SNR_ROWS:
        raise ValueError('Merged input SNR audit coverage is incomplete')
    return merged, audit_rows


def merge(source, registry, repair_run, worker, expected_worker_sha256, output, original_report=None):
    source, registry, repair_run, worker, output = map(lambda p: Path(p).resolve(),
                                                     [source, registry, repair_run, worker, output])
    original = Path(original_report).resolve() if original_report else registry.parent / 'run_r3/standard_report'
    for protected in [source, original, repair_run]:
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError('Merged output must be separate from all source directories')
    if output.exists():
        raise ValueError('Refusing to overwrite an existing merged report')
    data, repaired, evidence = validate_accepted_repair(registry, repair_run, worker, expected_worker_sha256)
    before = validate_source_report(source, original, evidence['registry_sha256'])
    signals = read(source / 'signal_cells.json')
    merged, snr_rows = merge_records(signals, repaired, evidence)
    # Recheck inputs after the merge computation and before making an output.
    checked_hashes(source, before)
    for jid, digest in evidence['manifest_sha256'].items():
        if file_sha(repair_run / 'outputs' / jid / 'manifest.json') != digest:
            raise ValueError('Repair manifest changed during merge: ' + jid)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '.incomplete-', dir=output.parent))
    replaced_files = {'signal_cells.json', 'input_snr_audit.csv', 'signal_domain_audit.json',
                      'correction_receipt.json', 'CORRECTION_README.md'}
    for path in source.iterdir():
        if path.is_file():
            if path.name in replaced_files:
                if path.name in {'correction_receipt.json', 'CORRECTION_README.md'}:
                    shutil.copy2(path, staging / ('SOURCE_' + path.name))
            else:
                shutil.copy2(path, staging / path.name)
    (staging / 'signal_cells.json').write_text(json.dumps(merged, indent=2, allow_nan=False), encoding='utf-8')
    write_csv(staging / 'input_snr_audit.csv', snr_rows)
    domain_audit = {'status': 'complete_same_domain_sleep_signal_repair',
                    'signal_rows': len(merged), 'measurement_domain_counts': dict(Counter(r['measurement_domain'] for r in merged)),
                    'source_replicas_retained_not_independent': sum(not r['aggregation_eligible'] for r in merged),
                    'full_ten_bin_sleep_neural_signal_comparison': 'same_domain_100hz_complete',
                    'sleep_old_neural_rows_requiring_harmonization': 0,
                    'repaired_records': len(repaired), 'input_snr_audit_rows': len(snr_rows),
                    'ten_bin_complete_comparison_groups': EXPECTED_COMPARISON_GROUPS,
                    'note': 'Nominal injection settings and descriptive comparison rules are unchanged; no cross-task global ranking is implied.'}
    (staging / 'signal_domain_audit.json').write_text(json.dumps(domain_audit, indent=2), encoding='utf-8')
    (staging / 'CORRECTION_README.md').write_text(
        '# Accepted sleep signal-domain repair\n\n'
        'This separate report replaces only the 30,560 historical sleep neural signal '
        'measurements at -5/0 dB with hash-verified 100 Hz recalculations. The eight new '
        'SNR bins and Wavelet signal values are unchanged. All task CSVs, task effects, '
        'descriptive ranks and confidence intervals are byte-identical to r2.\n\n'
        'All ten sleep SNR bins now use the 100 Hz decoder-domain signal metrics. '
        'The original 256 Hz values and source receipts remain in the preserved source '
        'report. nominal_snr_db remains the frozen injection setting; SNR_in is the '
        'measured full-band value in the declared domain. MI Wavelet provenance replicas '
        'remain ineligible for duplicate aggregation.\n\n'
        'correction_receipt.json records exact inputs, accepted worker/manifests, '
        'verification scope and final output hashes. The merge does not repeat model '
        'weight hashing; each inference worker performed that check before execution.\n', encoding='utf-8')
    checked_hashes(staging, {name: before[name] for name in TASK_FILES})
    checked_hashes(source, before)
    output_hashes = {p.name: file_sha(p) for p in staging.iterdir() if p.is_file()}
    receipt = {'version': VERSION, 'status': 'passed', 'source_report': str(source),
               'original_report': str(original), 'repair_run': str(repair_run),
               'output_report': str(output), 'source_sha256': before, 'output_sha256': output_hashes,
               'registry_sha256': evidence['registry_sha256'], 'repair_evidence': evidence,
               'task_tables_byte_identical': True, 'replaced_signal_records': len(repaired),
               'source_signal_records': len(signals), 'merged_signal_records': len(merged),
               'domain_audit': domain_audit, 'merge_script_sha256': file_sha(__file__),
               'signal_domains_script_sha256': file_sha(Path(__file__).with_name('signal_domains.py'))}
    (staging / 'correction_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    if output.exists():
        raise ValueError('Destination appeared during merge; staging retained')
    staging.rename(output)
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--repair-run', type=Path, required=True)
    p.add_argument('--worker', type=Path, required=True)
    p.add_argument('--expected-worker-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--original-report', type=Path)
    a = p.parse_args()
    result = merge(a.source, a.registry, a.repair_run, a.worker, a.expected_worker_sha256,
                   a.output, a.original_report)
    print(json.dumps({'status': result['status'], 'output': result['output_report'],
                      'jobs': result['repair_evidence']['jobs'],
                      'replaced_signal_records': result['replaced_signal_records']}, indent=2))


if __name__ == '__main__':
    main()
