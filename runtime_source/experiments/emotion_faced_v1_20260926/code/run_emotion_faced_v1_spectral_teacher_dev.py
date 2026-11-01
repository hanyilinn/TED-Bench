#!/usr/bin/env python3
"""Fold-safe spectral-teacher loss for FACED waveform decoders; development only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from run_emotion_faced_v1_bandpower_diagnostic import EXPECTED_CHANNELS, REGIONS, BANDS
from run_emotion_faced_v1_decoder_pilot import FAMILIES, make_model, seed_all, seed_from
from run_emotion_faced_v1_factorial_clean_dev import infer, scale_trials
from run_emotion_faced_v1_fixed_epoch_dev import FIXED_EPOCHS


AMENDMENT = 'emotion_faced_v1_spectral_teacher_dev_20260927'
MASTER_SEED = 20260926


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def spectral_matrix(clean_train: np.ndarray, channels: tuple):
    """The archived 20 region-band features, allowing the 21-video train slice."""
    if clean_train.ndim != 4 or clean_train.shape[1:] != (8, 30, 512) or channels != EXPECTED_CHANNELS:
        raise RuntimeError('teacher outer-train geometry changed')
    freqs, power = welch(clean_train.astype(np.float64), fs=128, nperseg=512, axis=-1)
    columns, names = [], []
    for region, channel_names in REGIONS.items():
        idx = [channels.index(name) for name in channel_names]
        for band, (low, high) in BANDS.items():
            select = (freqs >= low) & (freqs < high)
            value = np.log10(np.maximum(power[:, :, idx, :][:, :, :, select].mean(axis=-1), 1e-12))
            columns.append(value.mean(axis=(1, 2)))
            names.append(f'{region}_{band}')
    matrix = np.stack(columns, axis=-1)
    if matrix.shape != (len(clean_train), 20) or not np.isfinite(matrix).all():
        raise RuntimeError('invalid spectral matrix')
    return matrix, names


def out_of_fold_teacher(clean_train: np.ndarray, labels_train: np.ndarray,
                        channels: tuple, endpoint: str, sid: str, outer_fold: int):
    """Fit every scaler/logistic model only on its own inner training videos."""
    if clean_train.shape != (21, 8, 30, 512):
        raise RuntimeError('expected 21 outer-training videos')
    matrix, names = spectral_matrix(clean_train, channels)
    if matrix.shape[0] != len(labels_train) or len(names) != 20:
        raise RuntimeError('teacher feature geometry changed')
    counts = np.bincount(labels_train, minlength=2)
    if counts.min() < 3:
        raise RuntimeError('outer training class too small for three teacher folds')
    teacher_seed = seed_from(MASTER_SEED, 'spectral_teacher', endpoint, sid, outer_fold)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=teacher_seed)
    probabilities = np.full((len(labels_train), 2), np.nan, dtype=np.float32)
    split_records = []
    for fold, (fit_idx, target_idx) in enumerate(splitter.split(matrix, labels_train)):
        if set(fit_idx) & set(target_idx):
            raise RuntimeError('teacher fit/target overlap')
        teacher = make_pipeline(StandardScaler(), LogisticRegression(
            C=1.0, class_weight='balanced', solver='liblinear', max_iter=1000))
        teacher.fit(matrix[fit_idx], labels_train[fit_idx])
        if teacher[-1].classes_.tolist() != [0, 1]:
            raise RuntimeError('teacher class order changed')
        probabilities[target_idx] = teacher.predict_proba(matrix[target_idx]).astype(np.float32)
        split_records.append({'fold': fold, 'fit_local_idx': fit_idx.tolist(),
                              'target_local_idx': target_idx.tolist()})
    if not np.isfinite(probabilities).all() or not np.allclose(probabilities.sum(1), 1, atol=1e-6):
        raise RuntimeError('teacher probabilities invalid or missing')
    return probabilities, names, split_records, teacher_seed


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.amendment.read_text(encoding='utf-8'))
    allocation = json.loads(args.allocation.read_text(encoding='utf-8'))
    subjects = allocation['development_subjects']
    if (plan.get('amendment_id') != AMENDMENT or plan.get('confirmation_access') is not False
            or plan.get('reserve_access') is not False or len(subjects) != 20
            or len(set(subjects)) != 20 or args.subject not in subjects
            or plan['families'] != ['V_TS', 'A_TS', 'V_DC', 'A_DC']):
        raise RuntimeError('amendment or frozen development allocation mismatch')
    endpoint, decoder, _ = FAMILIES[args.family]
    manifest = json.loads((args.cache_root / f'{args.subject}.json').read_text(encoding='utf-8'))
    if (manifest.get('amendment_id') != 'emotion_faced_v1_filter_first_correction_20260926'
            or manifest.get('status') != 'complete'
            or manifest.get('edge_quality_gate_pass') is not True):
        raise RuntimeError('corrected cache provenance or quality failed')
    with np.load(args.cache_root / f'{args.subject}.npz', allow_pickle=False) as data:
        clean = np.asarray(data['clean_segments_uv'], dtype=np.float32)
        labels = np.asarray(data[f'labels_{endpoint}'], dtype=np.int64)
        channels = tuple(str(c) for c in data['channels'])
    if (clean.shape != (28, 8, 30, 512) or labels.shape != (28,)
            or channels != EXPECTED_CHANNELS):
        raise RuntimeError('unexpected FACED waveform, labels or channel order')
    counts = np.bincount(labels, minlength=2)
    out_dir = args.output_root / args.family / args.subject
    summary_path = out_dir / 'summary.json'
    base = {'amendment_id': AMENDMENT, 'stage': 'corrected FACED development only',
            'family': args.family, 'endpoint': endpoint, 'decoder': decoder,
            'subject': args.subject, 'cache_sha256': manifest['cache_sha256'],
            'class_counts': counts.tolist(), 'confirmation_access': False}
    if summary_path.exists():
        prior = json.loads(summary_path.read_text(encoding='utf-8'))
        if any(prior.get(k) != v for k, v in base.items()):
            raise RuntimeError('existing spectral-teacher result has mismatched provenance')
        if prior.get('status') in {'complete', 'ineligible'}:
            print(f'[teacher] SKIP {args.family}/{args.subject}', flush=True)
            return
    if counts.min() < 4:
        write_json_atomic(summary_path, {**base, 'status': 'ineligible',
                                         'reason': 'fewer than four videos in one class'})
        print(f'[teacher] INELIGIBLE {args.family}/{args.subject}', flush=True)
        return

    epochs = 2 * FIXED_EPOCHS[args.family]
    hp = {'epochs': epochs, 'lr': 1e-3 if decoder == 'TSception' else 5e-4,
          'weight_decay': 1e-4, 'batch_size_trials': 4,
          'hard_segment_weight': 0.75, 'teacher_video_weight': 0.25,
          'teacher_logistic_C': 1.0, 'teacher_folds': 3}
    split = StratifiedKFold(n_splits=4, shuffle=True,
                            random_state=MASTER_SEED + int(args.subject.split('-')[1]))
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    pred = np.full(28, -1, dtype=np.int64)
    fold_records = []
    for fold, (train_idx, test_idx) in enumerate(split.split(np.zeros(28), labels)):
        if set(train_idx) & set(test_idx) or len(train_idx) != 21 or len(test_idx) != 7:
            raise RuntimeError('unexpected video-disjoint outer fold')
        teacher_probs, feature_names, teacher_splits, teacher_seed = out_of_fold_teacher(
            clean[train_idx], labels[train_idx], channels, endpoint, args.subject, fold)
        train_x = scale_trials(clean[train_idx], 'z', None).reshape(-1, 8, 1, 30, 512)
        train_y = labels[train_idx]
        seed = seed_from(MASTER_SEED, 'FACED', args.family, args.subject, fold)
        seed_all(seed)
        model = make_model(args.source_root, decoder).to(device)
        train_counts = np.bincount(train_y, minlength=2).astype(np.float32)
        weights = len(train_y) / (2 * np.maximum(train_counts, 1))
        criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))
        optimizer = torch.optim.AdamW(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
        loader = DataLoader(TensorDataset(
            torch.from_numpy(train_x), torch.from_numpy(train_y), torch.from_numpy(teacher_probs)),
            batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(seed),
            pin_memory=True, num_workers=0)
        for _ in range(epochs):
            model.train()
            for batch_x, batch_y, batch_prob in loader:
                batch_x = batch_x.to(device, non_blocking=True)
                batch_y = batch_y.to(device, non_blocking=True)
                batch_prob = batch_prob.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                segment_logits = model(batch_x.reshape(-1, 1, 30, 512))
                video_logits = segment_logits.reshape(len(batch_y), 8, 2).mean(dim=1)
                hard_loss = criterion(segment_logits, batch_y.repeat_interleave(8))
                soft_loss = -(batch_prob * F.log_softmax(video_logits, dim=1)).sum(dim=1).mean()
                loss = 0.75 * hard_loss + 0.25 * soft_loss
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite student loss')
                loss.backward()
                optimizer.step()
        logits = infer(model, clean[test_idx], 'z', None, device)
        fold_pred = logits.mean(axis=1).argmax(axis=1)
        if np.any(pred[test_idx] != -1):
            raise RuntimeError('overlapping held-out video predictions')
        pred[test_idx] = fold_pred
        checkpoint = {**base, 'fold': fold, 'seed': seed,
                      'train_idx': train_idx.tolist(), 'test_idx': test_idx.tolist(),
                      'teacher_seed': teacher_seed, 'teacher_split_local_idx': teacher_splits,
                      'teacher_oof_probabilities': teacher_probs.tolist(),
                      'teacher_feature_names': feature_names,
                      'hyperparameters': hp, 'test_predictions': fold_pred.tolist(),
                      'state_dict': {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / f'fold{fold}.pt'
        temp = target.with_suffix('.tmp')
        torch.save(checkpoint, temp)
        temp.replace(target)
        fold_records.append({k: v for k, v in checkpoint.items() if k != 'state_dict'})
        print(f'[teacher] {args.family}/{args.subject}/fold{fold}', flush=True)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    if np.any(pred < 0):
        raise RuntimeError('incomplete held-out video coverage')
    result = {**base, 'status': 'complete', 'hyperparameters': hp,
              'labels': labels.tolist(), 'predictions': pred.tolist(),
              'macro_f1': float(f1_score(labels, pred, average='macro', zero_division=0)),
              'folds': fold_records}
    write_json_atomic(summary_path, result)
    print(f'[teacher] COMPLETE {args.family}/{args.subject} F1={result["macro_f1"]:.4f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--allocation', type=Path, required=True)
    parser.add_argument('--amendment', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--subject', required=True)
    parser.add_argument('--family', choices=tuple(FAMILIES), required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    torch.set_num_threads(1)
    run(args)
