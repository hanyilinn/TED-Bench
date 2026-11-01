#!/usr/bin/env python3
"""Evaluate residual-strength EEG denoising with already-trained classifiers.

This script never retrains or overwrites an existing benchmark result.  For
each cached noisy/denoised waveform pair it evaluates

    x_alpha = (1 - alpha) * x_noisy + alpha * x_denoised

with the frozen-clean checkpoint of one existing dependent split.  Raw
classifiers consume the blended waveform directly.  DE classifiers recompute
DE-LDS from the blended continuous trial, rather than (incorrectly) blending
non-linear DE features.

Alpha 0 and 1 are always included.  Their metrics are compared with the exact
condition caches selected by EMOTION_FEATURE_ROOT / EMOTION_WINDOW_ROOT.  Deltas
to the historical source manifest are recorded separately and are not treated
as an audit failure, because the float32 rebuild intentionally supersedes the
legacy waveform path.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
EMOTION_CODE = PROJECT / 'emotion_libeer'
if str(EMOTION_CODE) not in sys.path:
    sys.path.insert(0, str(EMOTION_CODE))

import libeer_common as lc  # noqa: E402
import run_artifact_split as ras  # noqa: E402
import run_baseline as rb  # noqa: E402


SOURCE_ROOTS = {
    ('seed', 'de'): PROJECT / 'results_emotion_artifact5',
    ('seediv', 'de'): PROJECT / 'results_seediv_artifact5',
    ('seed', 'raw'): PROJECT / 'results_emotion_wave5',
    ('seediv', 'raw'): PROJECT / 'results_seediv_wave5',
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _atomic_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _metric_delta(got: dict, expected: dict) -> dict:
    return {
        key: float(got[key]) - float(expected[key])
        for key in ('acc', 'macro-f1')
        if key in got and key in expected
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], required=True)
    p.add_argument('--split', type=int, required=True,
                   help='dependent part id, 1..45')
    p.add_argument('--classifier', choices=list(lc.ALL_CLASSIFIERS),
                   required=True)
    p.add_argument('--protocol', choices=['frozen_clean', 'noise_augmented',
                                         'denoiser_aware'],
                   default='frozen_clean',
                   help='existing classifier checkpoint/protocol to evaluate')
    p.add_argument('--denoisers', nargs='+', default=list(lc.DENOISERS))
    p.add_argument('--denoised-condition-tag', default='',
                   help='use denoised_ft/<tag> cache instead of generic den cache')
    p.add_argument('--noise-types', nargs='+', default=list(lc.NOISE_TYPES))
    p.add_argument('--snr', type=float, nargs='+', default=list(lc.SNR_DB))
    p.add_argument('--alphas', type=float, nargs='+',
                   default=[0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 1.0])
    p.add_argument('--gpu', default='0')
    p.add_argument('--source-root', type=Path)
    p.add_argument('--out-root', type=Path,
                   default=PROJECT / 'experiments/emotion_residual_alpha_v1')
    p.add_argument('--audit-tol', type=float, default=1e-7)
    a = p.parse_args(argv)

    if not 1 <= a.split <= 45:
        raise SystemExit('--split must be in 1..45')
    bad = [x for x in a.alphas if not 0.0 <= x <= 1.0]
    if bad:
        raise SystemExit(f'alphas must be in [0,1], got {bad}')
    alphas = sorted(set([0.0, 1.0] + [float(x) for x in a.alphas]))
    if a.protocol == 'denoiser_aware' and len(a.denoisers) != 1:
        raise SystemExit('--protocol denoiser_aware requires exactly one denoiser')
    source_protocol = (f'denoiser_aware_{a.denoisers[0]}'
                       if a.protocol == 'denoiser_aware' else a.protocol)
    kind = 'raw' if a.classifier in rb.WAVE_MODELS else 'de'
    source_root = (a.source_root or SOURCE_ROOTS[(a.dataset, kind)]).resolve()
    out_root = a.out_root.resolve()
    result_dir = out_root / a.dataset / 'dep' / f'dep_{a.split}' / a.classifier
    if a.protocol == 'denoiser_aware':
        result_dir = result_dir / source_protocol
    result_dir.mkdir(parents=True, exist_ok=True)
    out_path = result_dir / 'manifest.json'

    lock_fh = (result_dir / '.run.lock').open('a+', encoding='utf-8')
    try:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f'already running {result_dir}', flush=True)
        return

    if out_path.exists():
        old = json.loads(out_path.read_text(encoding='utf-8'))
        if old.get('status') in ('complete', 'complete_with_audit_drift'):
            print(f'skip complete {result_dir}', flush=True)
            return

    source_dir = source_root / 'dep' / f'dep_{a.split}'
    source_manifest_path = source_dir / 'manifest.json'
    checkpoint = (source_dir / '_ckpt' / a.classifier / source_protocol /
                  'checkpoint-bestmacro-f1')
    if not source_manifest_path.exists() or not checkpoint.exists():
        raise FileNotFoundError((source_manifest_path, checkpoint))
    source = json.loads(source_manifest_path.read_text(encoding='utf-8'))
    if source.get('status') != 'complete':
        raise RuntimeError(f'incomplete source manifest: {source_manifest_path}')
    if a.classifier not in source.get('results', {}):
        raise RuntimeError(f'classifier absent in source: {a.classifier}')
    if source.get('model_variant', 'head') != 'head':
        raise RuntimeError('only head-model checkpoints are supported')

    manifest = {
        'schema_version': 1,
        'pipeline_revision': 'emotion_waveform_residual_alpha_v1',
        'status': 'running',
        'started_at': datetime.now().isoformat(),
        'dataset': a.dataset,
        'paradigm': 'dep',
        'split': a.split,
        'session0': (a.split - 1) // 15,
        'subject0': (a.split - 1) % 15,
        'classifier': a.classifier,
        'input_kind': kind,
        'protocol': a.protocol,
        'source_protocol': source_protocol,
        'selection_metric': 'macro-f1',
        'alphas': alphas,
        'denoisers': list(a.denoisers),
        'denoised_condition_tag': a.denoised_condition_tag or None,
        'noise_types': list(a.noise_types),
        'snr_levels': [float(x) for x in a.snr],
        'blend_definition': '(1-alpha)*noisy + alpha*denoised',
        'de_policy': ('recompute DE-LDS from blended continuous waveform'
                      if kind == 'de' else None),
        'source_manifest': str(source_manifest_path),
        'source_manifest_sha256': _sha256(source_manifest_path),
        'checkpoint': str(checkpoint),
        'checkpoint_sha256': _sha256(checkpoint),
        'code_sha256': _sha256(Path(__file__)),
        'audit_tolerance': float(a.audit_tol),
        'audit': [],
        'results': {},
    }
    _atomic_json(out_path, manifest)

    import torch
    import torch.nn as nn

    lc.set_dataset(a.dataset)
    manifest['resolved_feature_root'] = str(lc.FEATURE_ROOT)
    manifest['resolved_window_root'] = str(lc.WINDOW_ROOT)
    manifest['endpoint_audit_reference'] = (
        'exact cached condition under the resolved current roots')
    _atomic_json(out_path, manifest)
    # The completed v1 waveform grid was intentionally cached as float16 and
    # converted by ``torch.Tensor`` to float32 at model input.  A later numeric
    # gate tightened lc.load_window to accept only its new float32 cache, which
    # would make the immutable v1 source unreadable.  Read either numeric dtype
    # explicitly here, validate it, and reproduce the old input conversion.
    source_window_dtypes: set[str] = set()

    def load_source_window(condition, session0, subject0, trial0):
        path = lc.window_path(condition, session0, subject0, trial0)
        wave = np.load(path)
        if not np.issubdtype(wave.dtype, np.number):
            raise TypeError(f'non-numeric source waveform: {path}: {wave.dtype}')
        if not bool(np.isfinite(wave).all()):
            raise FloatingPointError(f'non-finite source waveform: {path}')
        source_window_dtypes.add(str(wave.dtype))
        return np.asarray(wave, dtype=np.float32)

    lc.load_window = load_source_window
    modules = lc.load_libeer_modules()
    _, _, _, _, uu, training, dgcnn, gcbnet, pre = modules
    geom = ras.geom_for('dep', a.split)
    clean_cond = ('clean_rt',) if kind == 'raw' else ('clean',)
    scope = ras.load_clean_scope_trials(geom, kind=kind,
                                        clean_cond=clean_cond)
    base_trials, base_labels, num_classes, channels, feature_dim = scope
    labels_flat = [ras._flat_unit(x) for x in base_labels]
    train_units, test_units, _ = ras.split_tts(geom, labels_flat)

    model_cls, reg_cls, loss_param_fn = rb.build_model(
        a.classifier, dgcnn, gcbnet)
    pack = int(getattr(model_cls, 'PACK', 1))
    window = int(getattr(model_cls, 'WINDOW_SAMPLES', 0)) or None
    build_dim = window if kind == 'raw' else feature_dim
    input_dim = window * pack if kind == 'raw' else feature_dim
    out_args = rb.build_args(a.classifier, 'dep',
                             lc.libeer_dataset(kind), result_dir,
                             seed=geom['seed'])
    source_protocol_record = source.get('protocols', {}).get(a.classifier, {})
    if source_protocol_record.get('batch_size') is not None:
        out_args.batch_size = int(source_protocol_record['batch_size'])
    if source_protocol_record.get('epochs') is not None:
        out_args.epochs = int(source_protocol_record['epochs'])
    if source_protocol_record.get('lr') is not None:
        out_args.lr = float(source_protocol_record['lr'])
    wave_norm = source_protocol_record.get(
        'wave_normalization', source.get('wave_norm', 'none'))
    manifest['wave_normalization'] = wave_norm
    manifest['source_protocol_record'] = source_protocol_record
    _atomic_json(out_path, manifest)
    device = torch.device(f'cuda:{a.gpu}')
    uu.setup_seed(geom['seed'])
    model_kwargs = {}
    if a.classifier == 'DeepConvNet':
        model_kwargs['dropoutP'] = float(
            source_protocol_record.get('model_dropout', 0.25))
    model = model_cls(channels, build_dim, num_classes, **model_kwargs).to(device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    loss_func, loss_param = rb.make_loss(
        model, a.classifier, reg_cls, device, loss_param_fn)

    test_labels = []
    for unit in test_units:
        trial_labels = base_labels[unit]
        if pack > 1:
            trial_labels = [lc.pack_labels(y, pack) for y in trial_labels]
        test_labels.append(ras._flat_unit(trial_labels))
    test_labels = np.concatenate(test_labels, axis=0)

    def clean_unit_ready(unit: int) -> np.ndarray:
        trials = base_trials[unit]
        if pack > 1:
            trials = [lc.pack_windows(w, pack) for w in trials]
        return ras._flat_unit(trials)

    def make_wave_transform():
        if kind != 'raw' or wave_norm == 'none':
            return lambda X: np.asarray(X, dtype=np.float32)
        eps = np.float32(1e-6)
        if wave_norm == 'window_global_z':
            def transform(X):
                X = np.asarray(X, dtype=np.float32)
                mu = X.mean(axis=(1, 2), keepdims=True, dtype=np.float64) \
                    .astype(np.float32)
                sd = X.std(axis=(1, 2), keepdims=True, dtype=np.float64) \
                    .astype(np.float32)
                out = (X - mu) / np.maximum(sd, eps)
                if not np.isfinite(out).all():
                    raise FloatingPointError('non-finite window_global_z output')
                return out.astype(np.float32, copy=False)
            return transform
        if wave_norm == 'train_channel_z':
            train = np.concatenate(
                [clean_unit_ready(u) for u in train_units], axis=0)
            train = np.asarray(train, dtype=np.float32)
            mu = train.mean(axis=(0, 2), keepdims=True, dtype=np.float64) \
                .astype(np.float32)
            sd = train.std(axis=(0, 2), keepdims=True, dtype=np.float64) \
                .astype(np.float32)
            sd = np.maximum(sd, eps)
            del train

            def transform(X):
                out = (np.asarray(X, dtype=np.float32) - mu) / sd
                if not np.isfinite(out).all():
                    raise FloatingPointError('non-finite train_channel_z output')
                return out.astype(np.float32, copy=False)
            return transform
        raise ValueError(f'unsupported wave normalization: {wave_norm}')

    wave_transform = make_wave_transform()

    def den_condition(denoiser: str, noise: str, snr: float):
        if a.denoised_condition_tag:
            return ('denoised_ft', a.denoised_condition_tag, denoiser,
                    noise, snr)
        return ('denoised', denoiser, noise, snr)

    def blended_trials(denoiser: str, noise: str, snr: float,
                       alpha: float) -> list[np.ndarray]:
        trials = []
        for unit in test_units:
            for subject0, trial0 in ras._unit_trials(unit, geom):
                noisy = lc.load_window(('noisy', noise, snr), geom['s0'],
                                       subject0, trial0)
                den = lc.load_window(den_condition(denoiser, noise, snr),
                                     geom['s0'], subject0, trial0)
                if noisy.shape != den.shape:
                    raise ValueError((noisy.shape, den.shape))
                blended = np.asarray((1.0 - alpha) * noisy + alpha * den,
                                     dtype=np.float32)
                if kind == 'de':
                    continuous = blended.transpose(1, 0, 2).reshape(
                        blended.shape[1], -1)
                    blended = lc.extract_de_lds(continuous, pre)
                elif pack > 1:
                    blended = lc.pack_windows(blended, pack)
                trials.append(blended)
        return trials

    def cached_trials(condition) -> list[np.ndarray]:
        """Model-ready endpoint from the selected current cache."""
        trials = []
        for unit in test_units:
            for subject0, trial0 in ras._unit_trials(unit, geom):
                if kind == 'de':
                    value = lc.load_feature(condition, geom['s0'], subject0,
                                            trial0)
                else:
                    value = lc.load_window(condition, geom['s0'], subject0,
                                           trial0)
                    if pack > 1:
                        value = lc.pack_windows(value, pack)
                trials.append(value)
        return trials

    def evaluate(trials: list[np.ndarray]) -> dict:
        windows = wave_transform(np.concatenate(trials, axis=0))
        if windows.shape[0] != test_labels.shape[0]:
            raise ValueError((windows.shape, test_labels.shape))
        if windows.shape[2] != input_dim:
            raise ValueError((windows.shape, input_dim))
        # Match run_artifact_split exactly: torch.Tensor always materializes
        # float32, including one-hot labels consumed by CrossEntropyLoss.
        ds = torch.utils.data.TensorDataset(torch.Tensor(windows),
                                            torch.Tensor(test_labels))
        loader = torch.utils.data.DataLoader(
            ds, sampler=torch.utils.data.SequentialSampler(ds),
            batch_size=out_args.batch_size, num_workers=0)
        metrics = training.evaluate(
            model, loader, device, out_args.metrics, nn.CrossEntropyLoss(),
            loss_func, loss_param)
        return {key: float(value) for key, value in metrics.items()}

    old_cells = source['results'][a.classifier][source_protocol]
    audit_pass = True
    clean_condition = ('clean',) if kind == 'de' else clean_cond
    clean_current = evaluate(cached_trials(clean_condition))
    clean_historical_delta = _metric_delta(clean_current, old_cells['clean'])
    # New waveform checkpoints are trained and evaluated on the same finite
    # float32 cache, so clean reconstruction is a strict construction audit too.
    clean_gate = True
    clean_pass = (max([abs(x) for x in clean_historical_delta.values()]
                      or [0.0]) <= a.audit_tol)
    if clean_gate:
        audit_pass &= clean_pass
    manifest['clean_current_metric'] = clean_current
    manifest['clean_historical_metric_delta'] = clean_historical_delta
    manifest['clean_audit_gated'] = clean_gate
    manifest['clean_audit_pass'] = clean_pass
    _atomic_json(out_path, manifest)
    for denoiser in a.denoisers:
        for noise in a.noise_types:
            for snr in a.snr:
                snr = float(snr)
                cell_id = f'{denoiser}|{noise}|{snr:+.0f}dB'
                manifest['results'][cell_id] = {}
                for alpha in alphas:
                    metric = evaluate(blended_trials(
                        denoiser, noise, snr, alpha))
                    manifest['results'][cell_id][f'{alpha:.6g}'] = metric
                    if alpha in (0.0, 1.0):
                        current_cond = (('noisy', noise, snr) if alpha == 0.0
                                        else den_condition(denoiser, noise, snr))
                        current_metric = evaluate(cached_trials(current_cond))
                        old_key = (f'noisy_{noise}_{snr:+.0f}dB' if alpha == 0.0
                                   else f'den_{denoiser}_{noise}_{snr:+.0f}dB')
                        endpoint_delta = _metric_delta(metric, current_metric)
                        historical_delta = (
                            _metric_delta(metric, old_cells[old_key])
                            if (not a.denoised_condition_tag
                                and old_key in old_cells) else None)
                        passed = max([abs(x) for x in endpoint_delta.values()]
                                     or [0.0]) \
                            <= a.audit_tol
                        audit_pass &= passed
                        manifest['audit'].append({
                            'cell': cell_id,
                            'alpha': alpha,
                            'source_key': old_key,
                            'current_cache_metric': current_metric,
                            'endpoint_metric_delta': endpoint_delta,
                            'historical_manifest_metric_delta': historical_delta,
                            'pass': passed,
                        })
                    _atomic_json(out_path, manifest)

    manifest['audit_pass'] = bool(audit_pass)
    manifest['source_window_dtypes'] = sorted(source_window_dtypes)
    manifest['source_window_conversion'] = 'validated numeric -> float32'
    manifest['status'] = ('complete' if audit_pass
                          else 'complete_with_audit_drift')
    manifest['finished_at'] = datetime.now().isoformat()
    _atomic_json(out_path, manifest)
    print(f"[residual-alpha] {manifest['status']} {result_dir}", flush=True)


if __name__ == '__main__':
    main()
