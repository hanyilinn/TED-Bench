"""One-axis dropout test on the already-seen DEAP A×DeepConvNet development set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
SOURCE = Path('/data2/ylhan2025/10_TSception-main/train_decode')
EXP = ROOT / 'experiments/emotion_deap_v10_dc_dropout_dev_20260927'
GATE_CODE = ROOT / 'experiments/emotion_deap_v2_method_gate_20260926/code/run_emotion_deap_v2_method_gate.py'
BASE_CODE = ROOT / 'experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py'
MIX_CODE = ROOT / 'experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py'
DEV12 = frozenset((0, 14, 16, 30, 1, 5, 9, 13, 17, 21, 25, 29))


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject', type=int, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.subject not in DEV12:
        raise ValueError('subject is outside the already-seen 12-person DEAP development set')
    if not SOURCE.is_dir():
        raise FileNotFoundError(SOURCE)
    sys.path.insert(0, str(ROOT))
    import importlib.util

    def load(name: str, path: Path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(module)
        return module

    gate = load('deap_v10_gate_source', GATE_CODE)
    base = load('deap_v10_base_source', BASE_CODE)
    mix = load('deap_v10_mix_source', MIX_CODE)
    if gate.FAMILIES['A_DC'] != ('A', 'DeepConvNet', 'replace50'):
        raise RuntimeError('archived A_DC training configuration changed')
    original_hp = base.hyperparameters

    def fixed_hp(decoder: str):
        hp = original_hp(decoder).copy()
        if decoder == 'DeepConvNet':
            assert hp == {'lr': 0.0005, 'weight_decay': 0.0001, 'batch_size': 64}
            hp['dropout'] = 0.5
        return hp

    def make_regularized_deepconv(base_module, source_root: Path, device: torch.device):
        _, deep_conv = base_module.import_models(source_root)
        return deep_conv(nChan=28, nTime=512, nClass=2, dropoutP=0.5).to(device)

    base.hyperparameters = fixed_hp
    mix.make_deepconv = make_regularized_deepconv
    torch.set_num_threads(1)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    # The archived training routine preserves all splits, seeds, variant
    # assignments, optimizer, early stopping, and checkpoint metadata.
    gate.train_subject(base, mix, SOURCE, EXP, 'A_DC', args.subject, device)
    bundle = gate.load_bundle(base, mix, SOURCE, EXP, 'A_DC', args.subject, device)
    raw, labels = base.load_subject(SOURCE, 'A', args.subject)
    clean = base.clean_filter(raw)
    metrics = base.evaluate_bundle(bundle, clean, labels, device)
    out = EXP / 'clean_eval' / f'sub{args.subject:02d}.json'
    atomic_json(out, {
        'subject': args.subject, 'family': 'A_DC',
        'development_only': True, 'dropoutP': 0.5,
        'metrics': metrics,
    })
    print(f'complete sub{args.subject:02d}: clean macro-F1 {metrics["macro_f1"]:.4f}', flush=True)


if __name__ == '__main__':
    main()
