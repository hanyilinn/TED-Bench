"""Subject-level, all-family FACED spectral-teacher development analysis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from sklearn.metrics import f1_score


FAMILIES = ('V_TS', 'A_TS', 'V_DC', 'A_DC')
AMENDMENT = 'emotion_faced_v1_spectral_teacher_dev_20260927'


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--allocation', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--schedule', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    a = p.parse_args()
    plan = read_json(a.amendment)
    allocation = read_json(a.allocation)
    schedule = read_json(a.schedule)
    subjects = allocation['development_subjects']
    if (plan['amendment_id'] != AMENDMENT or plan['confirmation_access'] is not False
            or plan['reserve_access'] is not False or len(subjects) != 20
            or len(set(subjects)) != 20 or tuple(plan['families']) != FAMILIES
            or len(schedule['jobs']) != 80):
        raise RuntimeError('frozen FACED development protocol mismatch')
    scheduled = {(r['family'], r['subject']) for r in schedule['jobs']}
    if scheduled != {(family, sid) for family in FAMILIES for sid in subjects}:
        raise RuntimeError('incomplete or duplicate four-family schedule')

    families = {}
    source_files = []
    for family in FAMILIES:
        rows, excluded = {}, {}
        for sid in subjects:
            candidate_path = a.model_root / family / sid / 'summary.json'
            baseline_path = a.baseline_root / family / sid / 'summary.json'
            candidate = read_json(candidate_path)
            baseline = read_json(baseline_path)
            source_files.extend([candidate_path, baseline_path])
            if (candidate['amendment_id'] != AMENDMENT or candidate['family'] != family
                    or candidate['subject'] != sid or candidate['confirmation_access'] is not False
                    or candidate['cache_sha256'] != baseline['cache_sha256']):
                raise RuntimeError(f'candidate/baseline provenance mismatch {family}/{sid}')
            if candidate['status'] == 'ineligible':
                if baseline['status'] != 'ineligible' or min(candidate['class_counts']) >= 4:
                    raise RuntimeError(f'new or inconsistent exclusion {family}/{sid}')
                excluded[sid] = candidate['class_counts']
                continue
            if candidate['status'] != baseline['status'] or candidate['status'] != 'complete':
                raise RuntimeError(f'incomplete eligible result {family}/{sid}')
            if (candidate['labels'] != baseline['labels']
                    or candidate['class_counts'] != baseline['class_counts']):
                raise RuntimeError(f'label or class-count mismatch {family}/{sid}')
            y = np.asarray(candidate['labels'], dtype=np.int64)
            pred = np.asarray(candidate['predictions'], dtype=np.int64)
            if len(y) != 28 or len(pred) != 28 or set(pred) - {0, 1}:
                raise RuntimeError(f'invalid predictions {family}/{sid}')
            candidate_f1 = float(f1_score(y, pred, average='macro', zero_division=0))
            if abs(candidate_f1 - candidate['macro_f1']) > 1e-12:
                raise RuntimeError(f'candidate F1 mismatch {family}/{sid}')
            baseline_f1 = float(baseline['macro_f1']['2'])
            if len(candidate['folds']) != 4 or len(baseline['folds']) != 4:
                raise RuntimeError(f'fold count mismatch {family}/{sid}')
            for fold, (cf, bf) in enumerate(zip(candidate['folds'], baseline['folds'])):
                if (cf['fold'] != bf['fold'] or cf['fold'] != fold
                        or cf['seed'] != bf['seed']
                        or cf['train_idx'] != bf['train_idx']
                        or cf['test_idx'] != bf['test_idx']):
                    raise RuntimeError(f'outer-fold mismatch {family}/{sid}/{fold}')
                splits = cf['teacher_split_local_idx']
                seen = []
                for inner in splits:
                    fit = set(inner['fit_local_idx'])
                    target = set(inner['target_local_idx'])
                    if fit & target or fit | target != set(range(21)):
                        raise RuntimeError('teacher OOF leakage or omission')
                    seen.extend(target)
                if sorted(seen) != list(range(21)):
                    raise RuntimeError('teacher OOF target coverage mismatch')
                probs = np.asarray(cf['teacher_oof_probabilities'], dtype=np.float64)
                if probs.shape != (21, 2) or not np.isfinite(probs).all():
                    raise RuntimeError('teacher probability array invalid')
                if not np.allclose(probs.sum(axis=1), 1, atol=1e-6):
                    raise RuntimeError('teacher probabilities not normalized')
            rows[sid] = {'candidate_clean': candidate_f1,
                         'baseline_clean': baseline_f1,
                         'paired_difference': candidate_f1 - baseline_f1,
                         'n_videos': 28}
        expected_n = 18 if family[0] == 'V' else 16
        if len(rows) != expected_n or len(excluded) != 20 - expected_n:
            raise RuntimeError(f'eligibility changed {family}: {len(rows)}')
        cand = [r['candidate_clean'] for r in rows.values()]
        control = [r['baseline_clean'] for r in rows.values()]
        diff = [r['paired_difference'] for r in rows.values()]
        families[family] = {'n_eligible_subjects': len(rows), 'n_excluded': len(excluded),
                            'mean_candidate_clean': mean(cand),
                            'mean_baseline_clean': mean(control),
                            'mean_paired_difference': mean(diff),
                            'sd_paired_difference': stdev(diff),
                            'positive_subjects': sum(x > 0 for x in diff),
                            'clean_gate_pass': mean(cand) >= 0.55,
                            'subject_rows': rows, 'excluded': excluded}
    passed = [family for family, row in families.items() if row['clean_gate_pass']]
    task_pass = (len(passed) >= 3 and {f[0] for f in passed} == {'V', 'A'}
                 and {f.split('_')[1] for f in passed} == {'TS', 'DC'})
    sha = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    payload = {'amendment_id': AMENDMENT, 'development_only': True,
               'confirmation_access': False, 'reserve_access': False,
               'independent_unit': 'participant', 'n_scheduled_jobs': 80,
               'n_completed_eligible_jobs': 68, 'n_original_ineligible_jobs': 12,
               'families': families, 'passing_families': passed,
               'task_level_clean_gate_pass': task_pass,
               'advance_to_denoising_grid': task_pass,
               'source_sha256': sha}
    a.output_root.mkdir(parents=True, exist_ok=True)
    (a.output_root / 'summary.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    lines = [
        '# FACED spectral-teacher clean-carrier development screen', '',
        'The same 20 allocated development participants were repeatedly inspected. '
        'The independent unit is participant, not fold, video or segment. '
        'Teacher probabilities were out-of-fold within each outer-training set; '
        'FACED confirmation and reserve data were not opened.', '',
        '| Family | Eligible | Spectral-teacher clean F1 | Matched 2x control | Paired difference | Positive participants | Clean ≥0.55 |',
        '|---|---:|---:|---:|---:|---:|:---:|',
    ]
    for family in FAMILIES:
        row = families[family]
        lines.append(f"| {family} | {row['n_eligible_subjects']}/20 | "
                     f"{row['mean_candidate_clean']:.4f} | {row['mean_baseline_clean']:.4f} | "
                     f"{row['mean_paired_difference']:+.4f} | "
                     f"{row['positive_subjects']}/{row['n_eligible_subjects']} | "
                     f"{'PASS' if row['clean_gate_pass'] else 'FAIL'} |")
    lines.extend(['', f"Prespecified common-setting clean gate: **{'PASS' if task_pass else 'FAIL'} "
                  f"({len(passed)}/4 families)**.",
                  'This screen alone is not evidence of noisy degradation or denoising recovery. '
                  'Repeated development tuning cannot serve as independent confirmation. '
                  'The frozen DEAP strict confirmation remains 1/4.', ''])
    (a.output_root / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
