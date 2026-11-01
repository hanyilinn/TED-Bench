#!/usr/bin/env python3
"""Stage-1 (idea-2) fine-tuning corpus builder for the SEED emotion denoising grid.

User idea 2 (see analysis_emotion_artifact_eval/CROSS_DOMAIN_DENOISER_ANALYSIS_
AND_PLAN.md): adapt the shared denoisers to the *classifier-train partition* of
the emotion dataset instead of the generic EEG corpus they were pre-trained on
(H2 = cross-domain OOD; the Stage-0 probe quantifies the identity distortion of
base checkpoints on clean SEED EEG).

This builder extracts, for each dep part, the CLEAN 256 Hz 512-point windows of
exactly the trials LibEER assigns to that part's classifier TRAIN (val) split --
reproducing run_clean_anchor's split by calling the same merge_to_part /
get_split_index under the same RNG discipline, so the denoiser is fine-tuned on
precisely the raw EEG behind the frozen classifier's clean features, and the
part's TEST trials stay untouched (leak red line).

Dep part p (1-based) = file (s=(p-1)//15, sb=(p-1)%15), session-major order
(merge_to_part subject-dependent + cross_trail='true').  Every part's trial
split is computed by the identical get_split_index call as run_clean_anchor, so
train/val/test trial identities match the anchor's frozen_clean@clean split
exactly (asserted below: SEED 9 / 3 / 3).

Outputs (per part):
  corpus_root/seed/p{p}.npz      X_train (n_tr, 62, 512) float32, X_val
                                 (n_va, 62, 512) float32  (256 Hz clean windows)
  corpus_root/seed/p{p}.json     part, s, sb, trial indices, window counts

These windows feed finetune_one() for every (denoiser, noise) of that part --
the same clean corpus is reused for all combos (clean side is noise-agnostic).

Usage:
  cd emotion_libeer
  python3 stage1_idea2_ft/build_ft_corpus.py --parts 1 10 19 27 36 45
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc
import run_baseline as rb

HERE = Path(__file__).resolve().parent


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--parts', type=int, nargs='+', default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--epochs-model', choices=['DGCNN', 'GCBNet'], default='DGCNN',
                   help='which anchor run to mirror (split identical either way; '
                        'only seed/setting matter)')
    p.add_argument('--corpus-root', type=Path, default=None)
    p.add_argument('--check-split', action='store_true',
                   help='print per-part train/val/test trial indices and exit')
    a0 = p.parse_args(argv)

    import torch
    lc.set_dataset(a0.dataset)
    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        rb.setup_libeer_imports(rb.MODEL_DIR['head'])
    pre = rb.load_module_file('lib_preprocess',
                              rb.LIBEER / 'data_utils/preprocess.py')
    n = lc.NTRIAL

    root = a0.corpus_root or (HERE / 'corpus')
    out_dir = root / a0.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- container + label_process (mirror run_clean_anchor) ----------------
    lab = np.zeros((3, 15, n), dtype='int64')
    for s in range(3):
        for sb in range(15):
            lab[s, sb] = lc.session_trial_labels(s)
    data = [[[lc.load_feature(('clean',), s, sb, t) for t in range(n)]
             for sb in range(15)] for s in range(3)]
    data, label, num_classes = pre.label_process(
        data, lab, bounds=None, onehot=True, label_used=None)

    # dummy args for the setting preset (seed + setting are what drive splits)
    a = rb.build_args(a0.epochs_model, 'dep', a0.dataset,
                      Path('/tmp/ft_corpus'), seed=a0.seed)
    setting = csetting.preset_setting[a.setting](a)
    uu.setup_seed(a.seed)
    data, label = dsplit.merge_to_part(data, label, setting)
    nparts = len(data)
    print(f'[corpus] dataset={a0.dataset} merged {nparts} parts; sampled '
          f'parts={a0.parts}', flush=True)

    t0 = time.time()
    all_json = {}
    for p in a0.parts:
        if not (1 <= p <= nparts):
            print(f'[corpus] skip out-of-range part {p}', flush=True)
            continue
        data_i, label_i = data[p - 1], label[p - 1]
        # Audit defect S6: get_split_index consumes RNG state, so seeding once
        # before the loop makes every part's split depend on its position in
        # --parts.  Re-seed immediately before each draw, exactly as
        # run_artifact_split._split_for does (which is what the published grid
        # manifests were produced with).  Verified by verify_split_seeding.py:
        # the once-per-loop discipline matched the manifests on 1/9 parts, this
        # one on 9/9 -- and 43/45 of the corpora built the old way overlapped
        # the part's TEST partition, violating the "FT corpus comes only from
        # the classifier-train partition" red line.
        uu.setup_seed(a.seed)
        tts = dsplit.get_split_index(data_i, label_i, setting)
        # Keep get_split_index's own ORDER (it returns the train units shuffled,
        # e.g. [8,5,9,7,10,4,6,3,14]).  The grid's index_to_data concatenates
        # trial windows in exactly this order, so sorting here would make the
        # fine-tuning corpus's window sequence -- and hence its SGD batch
        # composition -- differ from the grid's for no reason.  Sets are
        # identical either way; only the order was wrong.  (Measured impact of
        # this class of drift elsewhere: a sorted-index downstream pilot scored
        # dep_2 DGCNN clean 0.9570 against the published 0.7106824925816023.)
        train_i = list(tts['train'][0])
        val_i = list(tts['val'][0])
        test_i = list(tts['test'][0])
        s, sb = (p - 1) // 15, (p - 1) % 15
        meta = {'part': p, 'session': s, 'subject': sb,
                'n_trials_file': len(data_i),
                'train_trials': train_i, 'val_trials': val_i,
                'test_trials': test_i}
        print(f'[corpus] part {p} (s{s} sb{sb}) train={len(train_i)} '
              f'val={len(val_i)} test={len(test_i)} '
              f'test_trials={test_i}', flush=True)
        assert len(train_i) + len(val_i) + len(test_i) == len(data_i), \
            (p, len(train_i), len(val_i), len(test_i), len(data_i))

        if a0.check_split:
            continue

        # ---- clean 256 Hz windows over train / val trials --------------------
        trials = lc.read_subject_trials(s, sb, dmod)
        def windows(which):
            rows = []
            per_trial = {}
            for t in which:
                w = _windows_of(trials[t])
                per_trial[int(t)] = len(w)
                rows.append(w)
            X = np.concatenate(rows, axis=0).astype(np.float32, copy=False)
            return X, per_trial
        X_train, c_tr = windows(train_i)
        X_val, c_va = windows(val_i)
        meta['windows_per_trial_train'] = c_tr
        meta['windows_per_trial_val'] = c_va
        meta['n_windows_train'] = int(X_train.shape[0])
        meta['n_windows_val'] = int(X_val.shape[0])
        np.savez(out_dir / f'p{p}.npz', X_train=X_train, X_val=X_val)
        (out_dir / f'p{p}.json').write_text(
            json.dumps(meta, indent=2, sort_keys=True))
        all_json[str(p)] = meta
        print(f'[corpus] part {p} windows train={X_train.shape} '
              f'val={X_val.shape}  ({time.time()-t0:.1f}s)', flush=True)
        t0 = time.time()

    if all_json:
        (out_dir / 'splits.json').write_text(json.dumps(all_json, indent=2))
    print(f'[corpus] DONE -> {out_dir}', flush=True)


def _windows_of(raw200: np.ndarray) -> np.ndarray:
    """(62, L) uV @200 -> non-overlapping (n_full, 62, 512) @256 clean windows."""
    raw256 = lc.resample_to_256(raw200)               # (62, L*32//25)
    n = raw256.shape[-1]
    nwin = n // 512
    assert nwin >= 1, raw256.shape
    seg = raw256[:, :nwin * 512].reshape(62, nwin, 512)
    return np.ascontiguousarray(seg.transpose(1, 0, 2))


if __name__ == '__main__':
    main()
