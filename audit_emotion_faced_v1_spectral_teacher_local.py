"""Independent pure-Python audit of exported FACED development manifests."""

import hashlib
import json
from pathlib import Path
from statistics import mean


ROOT = Path('paper_outputs/emotion_faced_v1_development_diagnosis_20260926/spectral_teacher_dev_20260927')
FAMILIES = ('V_TS', 'A_TS', 'V_DC', 'A_DC')


def f1(y, pred):
    assert len(y) == len(pred) == 28
    scores = []
    for cls in (0, 1):
        tp = sum(a == cls and b == cls for a, b in zip(y, pred))
        fp = sum(a != cls and b == cls for a, b in zip(y, pred))
        fn = sum(a == cls and b != cls for a, b in zip(y, pred))
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn))
    return sum(scores) / 2


def main() -> None:
    assert (ROOT / 'source_code_before.sha256').read_bytes() == (
        ROOT / 'source_code_after.sha256').read_bytes(), 'original decoder source changed'
    summary = json.loads((ROOT / 'summary.json').read_text(encoding='utf-8'))
    export = json.loads((ROOT / 'export' / 'export_manifest.json').read_text(encoding='utf-8'))
    schedule = json.loads((ROOT / 'schedule.json').read_text(encoding='utf-8'))
    assert len(export['files']) == 160 and len(schedule['jobs']) == 80
    assert summary['amendment_id'] == 'emotion_faced_v1_spectral_teacher_dev_20260927'
    assert summary['confirmation_access'] is False and summary['reserve_access'] is False
    scheduled = {(r['family'], r['subject']) for r in schedule['jobs']}
    assert len(scheduled) == 80
    subjects = {r['subject'] for r in schedule['jobs']}
    assert len(subjects) == 20
    assert scheduled == {(family, sid) for family in FAMILIES for sid in subjects}
    file_map = {(r['lane'], r['family'], r['subject']): r for r in export['files']}
    assert len(file_map) == 160
    checks = 0
    family_results = {}
    for family in FAMILIES:
        eligible, excluded = [], []
        for sid in subjects:
            objects = {}
            for lane in ('candidate', 'baseline'):
                record = file_map[(lane, family, sid)]
                path = ROOT / 'export' / lane / family / f'{sid}.json'
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                assert digest == record['sha256']
                assert digest == summary['source_sha256'][record['source']]
                objects[lane] = json.loads(raw)
                checks += 2
            c, b = objects['candidate'], objects['baseline']
            assert c['family'] == family and c['subject'] == sid
            assert c['cache_sha256'] == b['cache_sha256']
            assert c['class_counts'] == b['class_counts']
            if c['status'] == 'ineligible':
                assert b['status'] == 'ineligible' and min(c['class_counts']) < 4
                excluded.append(sid)
                checks += 3
                continue
            assert c['status'] == b['status'] == 'complete'
            assert c['labels'] == b['labels'] and min(c['class_counts']) >= 4
            assert set(c['predictions']) <= {0, 1}
            cand = f1(c['labels'], c['predictions'])
            base = f1(b['labels'], b['predictions']['2'])
            assert abs(cand - c['macro_f1']) < 1e-12
            assert abs(base - b['macro_f1']['2']) < 1e-12
            assert len(c['folds']) == len(b['folds']) == 4
            for cf, bf in zip(c['folds'], b['folds']):
                assert (cf['fold'], cf['seed'], cf['train_idx'], cf['test_idx']) == (
                    bf['fold'], bf['seed'], bf['train_idx'], bf['test_idx'])
                train = cf['train_idx']
                test = set(cf['test_idx'])
                assert len(train) == 21 and len(test) == 7 and not test & set(train)
                seen = []
                for inner in cf['teacher_split_local_idx']:
                    fit = set(inner['fit_local_idx'])
                    target = set(inner['target_local_idx'])
                    assert fit.isdisjoint(target) and fit | target == set(range(21))
                    seen.extend(target)
                assert sorted(seen) == list(range(21))
                probs = cf['teacher_oof_probabilities']
                assert len(probs) == 21 and all(
                    len(p) == 2 and all(0 <= v <= 1 for v in p)
                    and abs(sum(p) - 1) < 1e-6 for p in probs)
                checks += 6
            eligible.append((sid, cand, base, cand-base))
            checks += 6
        n = 18 if family[0] == 'V' else 16
        assert len(eligible) == n and len(excluded) == 20 - n
        row = summary['families'][family]
        assert abs(mean(r[1] for r in eligible) - row['mean_candidate_clean']) < 1e-12
        assert abs(mean(r[2] for r in eligible) - row['mean_baseline_clean']) < 1e-12
        assert abs(mean(r[3] for r in eligible) - row['mean_paired_difference']) < 1e-12
        assert sum(r[3] > 0 for r in eligible) == row['positive_subjects']
        assert (row['mean_candidate_clean'] >= 0.55) == row['clean_gate_pass']
        family_results[family] = (len(eligible), mean(r[1] for r in eligible),
                                  mean(r[2] for r in eligible), mean(r[3] for r in eligible))
        checks += 6
    passed = [family for family in FAMILIES if summary['families'][family]['clean_gate_pass']]
    gate = (len(passed) >= 3 and {family[0] for family in passed} == {'V', 'A'}
            and {family.split('_')[1] for family in passed} == {'TS', 'DC'})
    assert gate == summary['task_level_clean_gate_pass']
    assert gate == summary['advance_to_denoising_grid']
    print('PASS', checks, 'independent manifest/hash/fold/metric checks')
    for family, values in family_results.items():
        print(family, values)
    print('task_clean_gate', gate)


if __name__ == '__main__':
    main()
