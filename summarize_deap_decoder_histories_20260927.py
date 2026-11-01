"""Describe the already-extracted DEAP development histories; no model fitting."""

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


PATH = Path('paper_outputs/emotion_deap_decoder_history_audit_20260927/histories.json')
obj = json.loads(PATH.read_text(encoding='utf-8'))
assert obj['scope'] == 'read_only_previously_seen_12_deap_subjects'
assert obj['no_confirmation_checkpoints_accessed'] is True
assert obj['n_checkpoints'] == 240
assert len(obj['subjects']) == 48
assert {r['subject'] for r in obj['subjects']} == {0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29}

grouped = defaultdict(list)
for row in obj['subjects']:
    grouped[(row['source_lane'], row['family'])].append(row)

for lane, family in sorted(grouped):
    rows = grouped[(lane, family)]
    print(lane, family, 'n_subjects', len(rows))
    for key in (
        'best_epoch', 'epochs_run', 'best_selection_score',
        'best_clean_val_macro_f1', 'best_variant_val_macro_f1',
        'peak_clean_val_macro_f1', 'final_clean_val_macro_f1',
        'initial_train_loss', 'best_train_loss', 'final_train_loss',
    ):
        print(' ', key, round(mean(r[key] for r in rows), 4),
              'median', round(median(r[key] for r in rows), 4))
    print('  clean_peak_minus_selected', round(mean(
        r['peak_clean_val_macro_f1'] - r['best_clean_val_macro_f1']
        for r in rows), 4))
    print('  clean_below_0.55', sum(r['best_clean_val_macro_f1'] < 0.55 for r in rows))
    print('  selected_epoch_le_10', sum(r['best_epoch'] <= 10 for r in rows))

for lane in ('method_gate', 'v2_noise_augmented'):
    adc = {r['subject']: r for r in grouped[(lane, 'A_DC')]}
    ats = {r['subject']: r for r in grouped[(lane, 'A_TS')]}
    assert adc.keys() == ats.keys()
    print('PAIRED', lane, 'n_subjects', len(adc),
          'A_TS_minus_A_DC_best_clean_val', round(mean(
              ats[s]['best_clean_val_macro_f1'] - adc[s]['best_clean_val_macro_f1']
              for s in adc), 4),
          'A_DC_higher', sum(
              adc[s]['best_clean_val_macro_f1'] > ats[s]['best_clean_val_macro_f1']
              for s in adc))

for lane, family in sorted(grouped):
    paths = [r['path'] for r in obj['folds']
             if r['source_lane'] == lane and r['family'] == family]
    hps = {json.dumps(r['hyperparameters'], sort_keys=True) for r in obj['folds']
           if r['source_lane'] == lane and r['family'] == family}
    print('CONFIG', lane, family, 'hyperparameters', sorted(hps))
