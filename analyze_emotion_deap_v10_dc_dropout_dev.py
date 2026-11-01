"""Independent local participant-level analysis of the DEAP v10 clean screen."""

import hashlib
import json
from pathlib import Path
from statistics import mean


HERE = Path('paper_outputs/emotion_deap_decoder_history_audit_20260927')
BASE = Path('remote_work/emotion_deap_v5_full_20260927/analysis_dev/authoritative_server_summary.json')
DEV12 = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)
baseline_obj = json.loads(BASE.read_text(encoding='utf-8'))
assert baseline_obj['development_only'] is True
assert baseline_obj['n_subjects'] == 12
baseline = {int(r['subject']): float(r['baseline_clean']) for r in baseline_obj['subjects']}
assert set(baseline) == set(DEV12)

before = (HERE / 'source_audit_before.json').read_bytes()
after = (HERE / 'source_audit_after.json').read_bytes()
assert before == after, 'original DEAP source audit changed'
print('source_audit_sha256', hashlib.sha256(before).hexdigest())

rows = []
for subject in DEV12:
    path = HERE / 'clean_eval' / f'sub{subject:02d}.json'
    raw = path.read_bytes()
    obj = json.loads(raw)
    assert obj['subject'] == subject and obj['family'] == 'A_DC'
    assert obj['development_only'] is True and obj['dropoutP'] == 0.5
    m = obj['metrics']
    assert m['n_trials'] == 40 and m['n_segments'] == 600
    candidate = float(m['macro_f1'])
    rows.append((subject, baseline[subject], candidate, candidate-baseline[subject],
                 hashlib.sha256(raw).hexdigest()))

print('subject baseline candidate paired_delta result_sha256')
for s, b, c, d, h in rows:
    print(s, round(b, 6), round(c, 6), round(d, 6), h)
mean_baseline = mean(r[1] for r in rows)
mean_candidate = mean(r[2] for r in rows)
mean_delta = mean(r[3] for r in rows)
positive = sum(r[3] > 0 for r in rows)
print('mean_baseline', mean_baseline)
print('mean_candidate', mean_candidate)
print('mean_paired_delta', mean_delta)
print('positive_subjects', positive, '/', len(rows))
print('predeclared_advance',
      mean_candidate >= 0.55 and mean_delta >= 0.03 and positive >= 8)
