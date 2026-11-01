#!/usr/bin/env python3
"""Evaluate fixed alpha=0.5 waveform residuals with chanz-trained checkpoints."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
PRIVATE_RUNNER = PROJECT / \
    'experiments/emotion_feature_norm_v3_20260925/code/run_artifact_split_v3.py'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def load_private_runner():
    spec = importlib.util.spec_from_file_location(
        'emotion_feature_norm_v3_private_runner', PRIVATE_RUNNER)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', type=int, required=True)
    p.add_argument('--gpu', default='0')
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--v5-lock', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--out-root', type=Path, required=True)
    a = p.parse_args(argv)
    protocol = json.loads(a.protocol.read_text(encoding='utf-8'))
    amendment = json.loads(a.amendment.read_text(encoding='utf-8'))
    lock = json.loads(a.v5_lock.read_text(encoding='utf-8'))
    if protocol.get('protocol_id') != \
            'emotion_chanz_simplecnn_residual_v6_20260925':
        raise RuntimeError('unexpected v6 protocol')
    if amendment.get('amendment_id') != \
            'emotion_chanz_residual_v6_waveform_reader_20260925':
        raise RuntimeError('unexpected v6 implementation amendment')
    if a.split not in protocol['fixed_configuration']['parts']:
        raise RuntimeError('split outside locked v6 scope')
    if lock.get('private_runner_sha256') != sha256(PRIVATE_RUNNER):
        raise RuntimeError('checkpoint runner differs from v5 lock')

    source_dir = a.source_root / 'dep' / f'dep_{a.split}'
    source_manifest_path = source_dir / 'manifest.json'
    checkpoint = source_dir / '_ckpt/GCBNet/frozen_clean/checkpoint-bestmacro-f1'
    source = json.loads(source_manifest_path.read_text(encoding='utf-8'))
    if source.get('status') != 'complete' or source.get('feat_norm') != 'chanz':
        raise RuntimeError('source manifest is not complete chanz')
    if source.get('classifiers') != ['GCBNet'] or \
            source.get('denoisers') != ['SimpleCNN']:
        raise RuntimeError('source scope mismatch')
    if source.get('code_sha256', {}).get(
            'emotion_feature_norm_v3_private_runner') != sha256(PRIVATE_RUNNER):
        raise RuntimeError('source runner hash mismatch')

    import torch
    import torch.nn as nn
    import libeer_common as lc
    import run_baseline as rb

    ras = load_private_runner()
    lc.set_dataset('seed')
    # Match the audited v2 residual evaluator: legacy waveform caches may be
    # float16, but every array must be numeric and finite before an explicit
    # float32 conversion.  The strict generic loader rejects dtype alone.
    source_window_dtypes = set()

    def load_wave(condition, session0, subject0, trial0):
        path = lc.window_path(condition, session0, subject0, trial0)
        wave = np.load(path)
        if not np.issubdtype(wave.dtype, np.number):
            raise TypeError(f'non-numeric source waveform: {path}: {wave.dtype}')
        if not bool(np.isfinite(wave).all()):
            raise FloatingPointError(f'non-finite source waveform: {path}')
        source_window_dtypes.add(str(wave.dtype))
        return np.asarray(wave, dtype=np.float32)

    modules = lc.load_libeer_modules()
    _, _, _, _, uu, training, dgcnn, gcbnet, pre = modules
    geom = ras.geom_for('dep', a.split)
    scope = ras.load_clean_scope_trials(
        geom, kind='de', clean_cond=('clean',))
    base_trials, base_labels, num_classes, channels, feature_dim = scope
    flat_labels = [ras._flat_unit(x) for x in base_labels]
    train_units, test_units, _ = ras.split_tts(geom, flat_labels)
    clean_train = np.concatenate(
        [ras._flat_unit(base_trials[u]) for u in train_units], axis=0)
    transform = lc.make_norm('chanz', clean_train)
    assert transform is not None

    model_cls, reg_cls, loss_param_fn = rb.build_model(
        'GCBNet', dgcnn, gcbnet)
    out_args = rb.build_args('GCBNet', 'dep', lc.libeer_dataset('de'),
                             a.out_root, seed=geom['seed'])
    device = torch.device(f'cuda:{a.gpu}')
    uu.setup_seed(geom['seed'])
    model = model_cls(channels, feature_dim, num_classes).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    loss_func, loss_param = rb.make_loss(
        model, 'GCBNet', reg_cls, device, loss_param_fn)
    labels = np.concatenate(
        [ras._flat_unit(base_labels[u]) for u in test_units], axis=0)

    def evaluate(trials):
        windows = transform(np.concatenate(trials, axis=0))
        if windows.shape[0] != labels.shape[0]:
            raise RuntimeError('window/label mismatch')
        ds = torch.utils.data.TensorDataset(
            torch.Tensor(windows), torch.Tensor(labels))
        loader = torch.utils.data.DataLoader(
            ds, sampler=torch.utils.data.SequentialSampler(ds),
            batch_size=out_args.batch_size, num_workers=0)
        values = training.evaluate(
            model, loader, device, out_args.metrics, nn.CrossEntropyLoss(),
            loss_func, loss_param)
        return {k: float(v) for k, v in values.items()}

    results = {}
    for noise in protocol['fixed_configuration']['artifacts']:
        for snr in protocol['fixed_configuration']['snr_db']:
            trials = []
            for unit in test_units:
                for subject0, trial0 in ras._unit_trials(unit, geom):
                    noisy = load_wave(
                        ('noisy', noise, float(snr)), geom['s0'], subject0,
                        trial0)
                    den = load_wave(
                        ('denoised', 'SimpleCNN', noise, float(snr)),
                        geom['s0'], subject0, trial0)
                    if noisy.shape != den.shape:
                        raise RuntimeError('waveform shape mismatch')
                    half = np.asarray(0.5 * noisy + 0.5 * den,
                                      dtype=np.float32)
                    continuous = half.transpose(1, 0, 2).reshape(
                        half.shape[1], -1)
                    trials.append(lc.extract_de_lds(continuous, pre))
            key = f'{noise}|{float(snr):+.0f}dB'
            results[key] = evaluate(trials)

    source_cells = source['results']['GCBNet']['frozen_clean']
    out = {
        'schema_version': 1,
        'pipeline_revision': 'emotion_chanz_residual_v6',
        'status': 'complete',
        'finished_at': datetime.now().astimezone().isoformat(),
        'split': a.split,
        'subject': a.split - 30,
        'classifier': 'GCBNet',
        'training_protocol': 'frozen_clean',
        'feat_norm': 'chanz',
        'denoiser': 'SimpleCNN',
        'alpha': 0.5,
        'blend_definition': '0.5*noisy + 0.5*denoised; recompute DE-LDS',
        'source_manifest': str(source_manifest_path),
        'source_manifest_sha256': sha256(source_manifest_path),
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': sha256(checkpoint),
        'v5_lock_sha256': sha256(a.v5_lock),
        'protocol_sha256': sha256(a.protocol),
        'amendment_sha256': sha256(a.amendment),
        'private_runner_sha256': sha256(PRIVATE_RUNNER),
        'evaluator_sha256': sha256(Path(__file__)),
        'source_window_dtypes': sorted(source_window_dtypes),
        'source_window_conversion':
            'validated numeric and finite, then explicitly converted to float32',
        'clean_metric_exact_source': source_cells['clean'],
        'noisy_metric_exact_source': {
            f'{n}|{float(z):+.0f}dB': source_cells[
                f'noisy_{n}_{float(z):+.0f}dB']
            for n in protocol['fixed_configuration']['artifacts']
            for z in protocol['fixed_configuration']['snr_db']
        },
        'full_replacement_metric_exact_source': {
            f'{n}|{float(z):+.0f}dB': source_cells[
                f'den_SimpleCNN_{n}_{float(z):+.0f}dB']
            for n in protocol['fixed_configuration']['artifacts']
            for z in protocol['fixed_configuration']['snr_db']
        },
        'half_residual_metric': results,
    }
    out_path = a.out_root / 'dep' / f'dep_{a.split}' / 'manifest.json'
    atomic_json(out_path, out)
    print(f'[v6] complete split={a.split}', flush=True)


if __name__ == '__main__':
    main()
