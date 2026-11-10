"""Create a separate arithmetic correction of an accepted SNR report.

Seed-averaged DEAP recovery_fraction is corrected. With a source registry,
signal domains and nominal SNR labels are annotated without changing measured
signal values. Source files and all task scores, ranks and CIs are preserved.
"""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from benchmark_v1.control_common import file_sha
from benchmark_v1.effects import recovery_fraction
from benchmark_v1.report import write_csv
from benchmark_v1.signal_domains import annotate_signal_rows,input_snr_audit


def revise(source, output, registry=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output in source.parents or source in output.parents:
        raise ValueError('Correction output must be separate from source')
    if output.exists():
        raise ValueError('Refusing to overwrite an existing correction directory')
    if any((source / name).exists() for name in ['correction_receipt.json', 'CORRECTION_README.md']):
        raise ValueError('Source is already a corrected report; use the original accepted report')
    files = sorted(p for p in source.iterdir() if p.is_file())
    required = {'standard_cells.csv', 'standard_results.csv', 'independent_units.csv',
                'deap_seed_cells.csv', 'signal_cells.json'}
    if not required.issubset(p.name for p in files):
        raise ValueError('Expected accepted report files are missing')
    for name in ['standard_results.csv', 'independent_units.csv']:
        with (source / name).open(encoding='utf-8', newline='') as stream:
            if 'recovery_fraction' in next(csv.reader(stream)):
                raise ValueError('Recovery summary fields require a full re-aggregation')
    before = {p.name: file_sha(p) for p in files}
    output.mkdir(parents=True)
    counts = Counter()
    with (source / 'standard_cells.csv').open(encoding='utf-8', newline='') as src:
        reader = csv.DictReader(src)
        with (output / 'standard_cells.csv').open('w', encoding='utf-8', newline='') as dst:
            writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
            writer.writeheader()
            for row in reader:
                counts['total_cells'] += 1
                if row['task'] == 'emotion':
                    counts['deap_cells'] += 1
                    loss = float(row['corruption_loss']) if row['corruption_loss'] else None
                    gain = float(row['plugin_gain']) if row['plugin_gain'] else None
                    corrected = recovery_fraction(loss, gain)
                    old = float(row['recovery_fraction']) if row['recovery_fraction'] else None
                    new_text = '' if corrected is None else str(corrected)
                    if row['recovery_fraction'] != new_text:
                        counts['text_changed_cells'] += 1
                        if old is None and corrected is not None:
                            counts['previously_blank_now_defined'] += 1
                        elif old is not None and corrected is None:
                            counts['previously_defined_now_blank'] += 1
                        elif abs(old - corrected) > 1e-10:
                            counts['material_ratio_corrections'] += 1
                        else:
                            counts['floating_point_only_corrections'] += 1
                        row['recovery_fraction'] = new_text
                writer.writerow(row)
    for path in files:
        if path.name != 'standard_cells.csv':
            shutil.copy2(path, output / path.name)
    signal_audit = None
    if registry is not None:
        registry = Path(registry)
        data = json.loads(registry.read_text(encoding='utf-8'))
        signals = json.loads((source / 'signal_cells.json').read_text(encoding='utf-8'))
        annotated, signal_audit = annotate_signal_rows(signals, data['jobs'])
        (output / 'signal_cells.json').write_text(json.dumps(annotated, indent=2), encoding='utf-8')
        write_csv(output / 'input_snr_audit.csv', input_snr_audit(annotated))
        (output / 'signal_domain_audit.json').write_text(json.dumps(signal_audit, indent=2), encoding='utf-8')
    after = {p.name: file_sha(p) for p in files}
    if before != after:
        raise ValueError('Source changed while the correction was being created')
    written = {p.name: file_sha(output / p.name) for p in files}
    changed_files = {'standard_cells.csv'} | ({'signal_cells.json'} if registry is not None else set())
    if any(written[name] != before[name] for name in before if name not in changed_files):
        raise ValueError('A non-cell source was changed during copy')
    receipt = {
        'version': 'snr-report-audit-correction-20261109',
        'status': 'corrected_report_from_accepted_source',
        'source_directory': str(source), 'output_directory': str(output),
        'scope': 'DEAP seed-averaged recovery_fraction is recomputed as '
                 'reported plugin_gain / reported corruption_loss when loss > 0.01. '
                 'With a registry, signal domain and nominal SNR provenance are added '
                 'and replicated MI Wavelet sources are labelled as ineligible for aggregation.',
        'unchanged': ['source files', 'all non-DEAP cells', 'all other cell fields',
                      'seed cells', 'independent units', 'standard results',
                      'confidence intervals', 'ranks', 'signal metric values'],
        'counts': dict(counts), 'source_sha256': before, 'output_sha256': written,
        'signal_domain_audit': signal_audit,
        'registry_sha256': file_sha(registry) if registry is not None else None,
        'correction_script_sha256': file_sha(Path(__file__)),
        'effects_script_sha256': file_sha(Path(__file__).with_name('effects.py')),
        'signal_domains_script_sha256': file_sha(Path(__file__).with_name('signal_domains.py')),
    }
    (output / 'correction_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    (output / 'CORRECTION_README.md').write_text(
        '# SNR report arithmetic correction\n\n'
        'The accepted source report remains unchanged. This version corrects only '
        'the seed-averaged DEAP `recovery_fraction` column: aggregate linear effects '
        'over the three paired seeds first, then divide gain by loss when loss > 0.01. '
        'A mean of per-seed ratios did not match the effects reported in the same row.\n\n'
        'Primary task scores, effects, rankings, confidence intervals and raw predictions '
        'are unchanged. The ratio is descriptive and is not clipped to [0, 1]. '
        'See `correction_receipt.json` for input/output hashes and affected counts.\n\n'
        + ('## Signal comparison restriction\n\n'
           'Signal values have NOT been numerically harmonized. Historical sleep neural '
           'signal metrics at -5/0 dB were measured at 256 Hz; the eight new bins and '
           'all sleep Wavelet measurements are at 100 Hz. Full ten-bin sleep neural '
           'signal curves/ranks and old-bin neural-versus-Wavelet signal comparisons '
           'are blocked pending recomputation in the same domain. Task decoding scores '
           'are unaffected by this signal-metric domain discrepancy.\n\n'
           '`signal_cells.json` now labels measurement_domain, signal_sfreq_hz, '
           'signal_comparison_key and nominal_snr_db. SNR_in is the measured full-band '
           'value in that domain, not a promise of exact nominal injection SNR. '
           '`input_snr_audit.csv` checks the same input SNR across methods per job and '
           'domain. `aggregation_eligible=false` marks the second provenance copy of '
           'an identical MI Wavelet result, retained for audit. Filter these replicas '
           'and call benchmark_v1.signal_domains.assert_signal_comparable before '
           'signal aggregation; mixed domains are rejected.\n'
           if registry is not None else ''),
        encoding='utf-8')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--registry', type=Path)
    args = parser.parse_args()
    receipt = revise(args.source, args.output, args.registry)
    print(json.dumps({'status': receipt['status'], 'counts': receipt['counts'],
                      'output': receipt['output_directory']}, indent=2))


if __name__ == '__main__':
    main()
