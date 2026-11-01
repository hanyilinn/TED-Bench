"""Read-only audit of already-developed DEAP decoder training histories.

Only the pre-existing 12 development subjects are in scope. In particular,
no 20-subject confirmation checkpoint is opened by this program.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments')
GATE = ROOT / 'emotion_deap_v2_method_gate_20260926'
V2 = ROOT / 'emotion_deap_v2_20260926'
MIX = ROOT / 'emotion_deap_v2_deepconv_mix_20260926'
OUT = ROOT / 'emotion_deap_decoder_history_audit_20260927' / 'histories.json'
METHOD8 = (1, 5, 9, 13, 17, 21, 25, 29)
DEV4 = (0, 14, 16, 30)
FAMILIES = ('V_TS', 'A_TS', 'V_DC', 'A_DC')


def checkpoint(subject: int, family: str, fold: int) -> Path:
    endpoint, decoder = family.split('_')
    if subject in METHOD8:
        return GATE / 'models' / family / f'sub{subject:02d}' / f'fold{fold}.pt'
    if subject not in DEV4:
        raise ValueError('confirmation subject is outside the audit scope')
    if family == 'V_DC':
        return MIX / 'models' / 'concat50' / endpoint / f'sub{subject:02d}' / f'fold{fold}.pt'
    return (V2 / 'models' / 'noise_augmented' / 'shared' / endpoint /
            ('TSception' if decoder == 'TS' else 'DeepConvNet') /
            f'sub{subject:02d}' / f'fold{fold}.pt')


def load_fold(subject: int, family: str, fold: int) -> dict:
    path = checkpoint(subject, family, fold)
    if not path.is_file():
        raise FileNotFoundError(path)
    # These are project-generated, trusted local checkpoints. Never point at
    # third-party pickle data or at confirmation-subject directories.
    saved = torch.load(path, map_location='cpu', weights_only=False)
    history = saved['history']
    if not history:
        raise ValueError(f'empty history: {path}')
    best_epoch = int(saved['best_epoch'])
    if best_epoch < 1 or best_epoch > len(history):
        raise ValueError(f'invalid best epoch: {path}')
    best = history[best_epoch - 1]
    if int(best['epoch']) != best_epoch:
        raise ValueError(f'nonsequential epoch: {path}')
    return {
        'subject': subject, 'family': family, 'fold': fold,
        'source_lane': 'method_gate' if subject in METHOD8 else
                       ('concat50' if family == 'V_DC' else 'v2_noise_augmented'),
        'path': str(path),
        'best_epoch': best_epoch, 'epochs_run': len(history),
        'best_selection_score': float(saved['best_selection_score']),
        'best_clean_val_macro_f1': float(best['clean_val_macro_f1']),
        'best_variant_val_macro_f1': float(best['variant_val_macro_f1']),
        'initial_train_loss': float(history[0]['train_loss']),
        'best_train_loss': float(best['train_loss']),
        'final_train_loss': float(history[-1]['train_loss']),
        'final_clean_val_macro_f1': float(history[-1]['clean_val_macro_f1']),
        'peak_clean_val_macro_f1': max(float(h['clean_val_macro_f1']) for h in history),
        'peak_variant_val_macro_f1': max(float(h['variant_val_macro_f1']) for h in history),
        'hyperparameters': saved['hyperparameters'],
        'n_training_trials': saved.get('n_training_trials'),
    }


def mean(rows: list[dict], field: str) -> float:
    return float(np.mean([r[field] for r in rows]))


def main() -> None:
    folds = [load_fold(s, family, fold)
             for s in (*DEV4, *METHOD8)
             for family in FAMILIES for fold in range(5)]
    subjects = []
    for subject in (*DEV4, *METHOD8):
        for family in FAMILIES:
            rows = [r for r in folds if r['subject'] == subject and r['family'] == family]
            subjects.append({
                'subject': subject, 'family': family,
                'source_lane': rows[0]['source_lane'],
                **{field: mean(rows, field) for field in (
                    'best_epoch', 'epochs_run', 'best_selection_score',
                    'best_clean_val_macro_f1', 'best_variant_val_macro_f1',
                    'initial_train_loss', 'best_train_loss', 'final_train_loss',
                    'final_clean_val_macro_f1', 'peak_clean_val_macro_f1',
                    'peak_variant_val_macro_f1')},
            })
    payload = {
        'scope': 'read_only_previously_seen_12_deap_subjects',
        'method8': list(METHOD8), 'dev4': list(DEV4),
        'no_confirmation_checkpoints_accessed': True,
        'n_checkpoints': len(folds), 'folds': folds, 'subjects': subjects,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {OUT}; {len(folds)} checkpoints; {len(subjects)} subject-families')


if __name__ == '__main__':
    main()
