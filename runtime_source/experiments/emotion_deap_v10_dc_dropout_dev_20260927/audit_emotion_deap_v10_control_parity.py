"""Post-outcome technical parity audit; no fitting or hyperparameter search."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments')
SOURCE = Path('/data2/ylhan2025/10_TSception-main/train_decode')
EXP = ROOT / 'emotion_deap_v10_dc_dropout_dev_20260927'
GATE = ROOT / 'emotion_deap_v2_method_gate_20260926'
V2 = ROOT / 'emotion_deap_v2_20260926'
BASE_CODE = ROOT / 'emotion_deap_v1_20260926/code/run_emotion_deap_v1.py'
DEV12 = (0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29)
METHOD8 = {1, 5, 9, 13, 17, 21, 25, 29}


def baseline_path(s: int, fold: int) -> Path:
    if s in METHOD8:
        return GATE / 'models/A_DC' / f'sub{s:02d}' / f'fold{fold}.pt'
    return (V2 / 'models/noise_augmented/shared/A/DeepConvNet' /
            f'sub{s:02d}' / f'fold{fold}.pt')


def main() -> None:
    import importlib.util
    spec = importlib.util.spec_from_file_location('deap_v10_parity_base', BASE_CODE)
    base = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(base)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    control = json.loads((EXP / 'baseline_v5_summary.json').read_text(encoding='utf-8'))
    expected = {int(r['subject']): float(r['baseline_clean']) for r in control['subjects']}
    assert set(expected) == set(DEV12)
    checks = []
    for subject in DEV12:
        bundle = []
        for fold in range(5):
            old = torch.load(baseline_path(subject, fold), map_location='cpu', weights_only=False)
            new = torch.load(EXP / 'models/A_DC' / f'sub{subject:02d}' /
                             f'fold{fold}.pt', map_location='cpu', weights_only=False)
            for key in ('subject', 'fold', 'seed', 'train_idx', 'val_idx', 'test_idx'):
                a, b = old[key], new[key]
                if isinstance(a, (list, tuple)):
                    assert list(a) == list(b), (subject, fold, key)
                else:
                    assert a == b, (subject, fold, key)
            old_hp = old['hyperparameters'].copy()
            new_hp = new['hyperparameters'].copy()
            assert new_hp.pop('dropout') == 0.5
            assert old_hp == new_hp, (subject, fold, old_hp, new_hp)
            if subject in METHOD8:
                assert old['training_mode'] == new['training_mode'] == 'replace50'
                assert old['n_training_trials'] == new['n_training_trials']
            model = base.make_model(SOURCE, 'DeepConvNet').to(device)
            model.load_state_dict(old['state_dict'])
            model.eval()
            bundle.append((np.asarray(old['test_idx'], dtype=np.int64), model))
        raw, labels = base.load_subject(SOURCE, 'A', subject)
        metrics = base.evaluate_bundle(bundle, base.clean_filter(raw), labels, device)
        err = abs(float(metrics['macro_f1']) - expected[subject])
        assert err < 1e-10, (subject, metrics['macro_f1'], expected[subject])
        checks.append({'subject': subject, 'fold_metadata_pass': 5,
                       'recomputed_control_clean': metrics['macro_f1'],
                       'archived_control_clean': expected[subject],
                       'absolute_error': err})
        print(f'control parity sub{subject:02d} F1={metrics["macro_f1"]:.6f}', flush=True)
    payload = {'scope': '12_seen_development_subjects_only',
               'fold_metadata_checks': 60, 'baseline_recomputations': 12,
               'passed': True, 'subjects': checks}
    out = EXP / 'control_parity.json'
    out.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'wrote {out}', flush=True)


if __name__ == '__main__':
    main()
