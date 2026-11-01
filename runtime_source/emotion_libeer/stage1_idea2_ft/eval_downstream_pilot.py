#!/usr/bin/env python3
"""Stage-1 (idea-2) downstream frozen_clean pilot on SEED dep parts.

For each sampled part p the classifier (DGCNN or GCBNet) is trained exactly like
run_clean_anchor does -- clean DE-LDS features of the part's classifier-TRAIN
trials, LibEER preset hyper-parameters, AdamW wd=1e-4 + sparse-L2, best-val
model selection, `Trainer.training.train` -- then, because training.train
reloads the best-val state back into the passed model and exposes
`training.evaluate`, the SAME trained model is additionally evaluated on the
part's classifier-TEST features under every condition that shares the clean
window count:

  clean                  (anchor number; sanity vs run_clean_anchor per_round)
  noisy_{noise}_{snr}dB  (raw-noisy reference -- the "noisy" arm)
  den_{den}_{noise}_{snr}dB         (base checkpoints; the negative baseline)
  ft_p{p}_{den}_{noise}_{snr}dB     (fine-tuned checkpoints; idea 2)

with den x noise matched (EEGDnet / CT_DCENet x EOG / EMG).  Trial windows of a
test condition always equal the clean test's, so labels are reused.  This is the
exact frozen_clean arm of the grid, restricted to the pilot parts.

Output:
  stage1_idea2_ft/results/downstream_pilot.csv   per (part, clf, condition)
                                                 acc / macro_f1
Usage (after FT checkpoints + ft features exist):
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/stage1_idea2_ft/eval_downstream_pilot.py \
      --model DGCNN   # or GCBNet; run both (different GPUs) to parallelise
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))    # emotion_libeer
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))    # project root

import libeer_common as lc
import run_artifact_split as ras
import run_baseline as rb
# Shared with prep_ft_features.py so the classical control arms are recognised
# identically on the materialisation and evaluation sides.
from prep_ft_features import _classical_ops

HERE = Path(__file__).resolve().parent
DEN_PAIRS = [('EEGDnet', 'EOG'), ('EEGDnet', 'EMG'),
             ('CT_DCENet', 'EOG'), ('CT_DCENet', 'EMG')]

DECODER_CACHE = HERE / 'results' / 'decoder_cache'


def _code_fingerprint(training) -> str:
    """Identity of everything that decides what training.train() produces.

    The decoder cache below is only sound if the same key cannot describe two
    different trainings.  The data side is covered by a hash of the actual
    train/val tensors; this covers the code side, so that editing the training
    loop, the model definitions or this file retires the whole cache instead of
    silently reusing a decoder those edits would no longer produce.  A cache
    that outlives the code that filled it is the same class of defect as the
    per-classifier ceiling and the 6-of-12 cell cap: a quantity that silently
    outlives the thing it was derived from.
    """
    h = hashlib.sha256()
    for f in (Path(training.__file__), Path(rb.__file__), Path(__file__)):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    import torch as _t
    h.update(_t.__version__.encode())
    return h.hexdigest()[:12]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['DGCNN', 'GCBNet'], required=True)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed')
    p.add_argument('--parts', type=int, nargs='+',
                   default=[1, 10, 19, 27, 36, 45])
    p.add_argument('--noise-types', nargs='+', default=['EOG', 'EMG'])
    p.add_argument('--denoisers', nargs='+', default=['EEGDnet', 'CT_DCENet'])
    p.add_argument('--no-ft', action='store_true',
                   help='skip the ft_* (idea-2 fine-tuned) conditions; use for '
                        'audit probes where only the base checkpoints are in '
                        'scope (the fine-tuned checkpoints were trained against '
                        'a specific injection topography).')
    p.add_argument('--snr', type=float, nargs='+', default=list(lc.SNR_DB))
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--out-tag', default='',
                   help='suffix for the CSV name, e.g. _EOG45 -> '
                        'downstream_pilot_EOG45_{model}.csv')
    p.add_argument('--no-decoder-cache', dest='decoder_cache',
                   action='store_false',
                   help='retrain every frozen_clean decoder instead of reusing '
                        'the cached one. The cache is keyed on the part, the '
                        'classifier, the seed, the hyper-parameters, a hash of '
                        'the train/val tensors and a fingerprint of the '
                        'training code, so a hit is the same decoder the miss '
                        'path would have produced; this flag exists to verify '
                        'that claim.')
    p.add_argument('--shared', action='store_true',
                   help='read the union-trained shared arm (feature tag '
                        'shared_<ft-tag>, checkpoints_finetuned/'
                        'emotion_seed_shared_<ft-tag>/). The CSV label stays '
                        'ft<ft-tag>_..., so the readout is a drop-in for '
                        'pooled_a1.py --tags <ft-tag>; only the CLAIM differs.')
    p.add_argument('--ft-tag', default='',
                   help='checkpoint task suffix; must match the tag used by '
                        'finetune_featpres.py / prep_ft_features.py. The ft '
                        'condition becomes ft_p{p}<tag>_...')
    a0 = p.parse_args(argv)

    import torch
    import torch.nn as nn
    import torch.optim as optim

    lc.set_dataset(a0.dataset)
    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        rb.setup_libeer_imports(rb.MODEL_DIR['head'])
    pre = rb.load_module_file('lib_preprocess',
                              rb.LIBEER / 'data_utils/preprocess.py')

    a = rb.build_args(a0.model, 'dep', a0.dataset,
                      HERE / 'results_ckpt', seed=a0.seed)
    setting = csetting.preset_setting[a.setting](a)
    CODE_FP = _code_fingerprint(training)
    if a0.decoder_cache:
        print(f'[s1b] decoder cache {DECODER_CACHE} (code fingerprint '
              f'{CODE_FP})', flush=True)
    device = torch.device(a.device)
    print(f'[s1b] model={a0.model} dataset={a0.dataset} parts={a0.parts} '
          f'epochs={a.epochs} lr={a.lr} bs={a.batch_size} seed={a.seed}',
          flush=True)

    if a0.model == 'DGCNN':
        model_cls, reg_cls = dgcnn.DGCNN, dgcnn.NewSparseL2Regularization
        loss_param = lambda m: m                      # noqa: E731 whole-model L2
    else:
        model_cls, reg_cls = gcbnet.GCBNet, gcbnet.SparseL2Regularization
        loss_param = lambda m: m.original_fc.weight   # noqa: E731

    rows = []
    ch_dim = fd_dim = ncls = None
    t_global = time.time()

    for sp in a0.parts:
        # Split + label construction is DELEGATED to run_artifact_split's own
        # helpers.  Two reasons, both measured:
        #  * ordering -- get_split_index returns the train units in shuffled
        #    order ([8,5,9,7,10,4,6,3,14] for dep), and index_to_data /
        #    np.concatenate consume that order verbatim, so the window sequence
        #    (and hence the batch composition) depends on it.  Reading the same
        #    *set* out of corpus/splits.json, which is sorted, trained a
        #    different model: dep_2 DGCNN clean came out 0.9570 instead of the
        #    published 0.7106824925816023.
        #  * labels -- load_clean_scope builds the per-trial one-hot arrays with
        #    the same label_process mirror-container call as run_clean_anchor.
        # Calling the grid's functions directly means the pilot cannot drift
        # from the published grid again.
        geom = ras.geom_for('dep', sp)
        units_clean, units_label, ncls, ch_dim, fd_dim = \
            ras.load_clean_scope(geom)
        train_i, test_i, val_i = ras.split_tts(geom, units_label)
        s, sb = geom['s0'], geom['sb0']
        train_data = np.concatenate([units_clean[u] for u in train_i], axis=0)
        train_label = np.concatenate([units_label[u] for u in train_i], axis=0)
        val_data = np.concatenate([units_clean[u] for u in val_i], axis=0)
        val_label = np.concatenate([units_label[u] for u in val_i], axis=0)
        test_data = np.concatenate([units_clean[u] for u in test_i], axis=0)
        test_label = np.concatenate([units_label[u] for u in test_i], axis=0)
        print(f'[s1b] part {sp} (s{s} sb{sb}) train={train_data.shape} '
              f'val={val_data.shape} test={test_data.shape}', flush=True)

        uu.setup_seed(a.seed)
        model = model_cls(ch_dim, fd_dim, ncls)
        ds_train = torch.utils.data.TensorDataset(
            torch.Tensor(train_data), torch.Tensor(train_label))
        ds_val = torch.utils.data.TensorDataset(
            torch.Tensor(val_data), torch.Tensor(val_label))
        ds_test = torch.utils.data.TensorDataset(
            torch.Tensor(test_data), torch.Tensor(test_label))
        optimizer = optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4,
                                eps=1e-4)
        criterion = nn.CrossEntropyLoss()
        loss_func = reg_cls(rb.REG_LAMBDA[a0.model]).to(device)
        # The part MUST be part of the checkpoint path.  ustore.make_output_dir
        # keys only on (output_dir, model, setting), none of which vary across
        # parts or across the --out-tag shards -- so every part of every shard
        # would write the SAME checkpoint-best{metric_choose}, and training.train
        # ends by reloading exactly that path (LibEER training.py:61) to produce
        # the metric it returns.  Under the 10-shard x 2-classifier readout that
        # is 20 processes racing on one file: a process loads a peer's model, or
        # a tensor half-written by a concurrent torch.save, and reports it as its
        # own.  Measured 2026-09-12 on part 3 DGCNN: val was bit-identical to a
        # clean rerun for all 80 epochs (peak 0.806) and only the post-reload test
        # eval moved, to acc 0.3487 in one run and 0.0000 in another -- a number
        # that is a property of the other processes, not of the arm.
        #
        # The seed is in the name too, so two seeds on one part cannot collide.
        # The grid script (run_artifact_split.py) already keys this on the split
        # (result_dir/_ckpt/<clf>/<protocol>) and was never affected.
        output_dir = (ustore.make_output_dir(a, a0.model)
                      / f'p{sp}_seed{a.seed}')

        # ---- decoder cache -------------------------------------------------
        # This decoder is a function of (part, classifier, seed, hyper-params,
        # clean train/val windows) and of NOTHING else -- in particular not of
        # the arm, denoiser, noise or SNR being read out.  Measured cost is
        # ~168 s per (part, clf), so 30 parts x 2 classifiers is ~2.8 h paid
        # once per *readout* even though every readout wants the identical
        # decoder.  Caching it makes each further arm's readout cost inference
        # only, and -- being the same object rather than a re-training -- it
        # also removes whatever run-to-run spread the retraining carried into
        # the paired deltas.
        #
        # It is a pure speed/consistency change: on a hit the identical weights
        # are loaded, so a cache-hit run must reproduce a cache-miss run's rows
        # exactly.  --no-decoder-cache forces the training path to check that.
        ck = None
        if a0.decoder_cache:
            dh = hashlib.sha256()
            for arr in (train_data, train_label, val_data, val_label):
                dh.update(np.ascontiguousarray(arr).tobytes())
            key = (f'{a0.model}_p{sp}_seed{a.seed}_ep{a.epochs}'
                   f'_bs{a.batch_size}_lr{a.lr:g}_{a.metric_choose}'
                   f'_reg{rb.REG_LAMBDA[a0.model]:g}'
                   f'_{dh.hexdigest()[:12]}_{CODE_FP}.pt')
            ck = DECODER_CACHE / key

        if ck is not None and ck.exists():
            model.load_state_dict(torch.load(ck, map_location=device))
            model.to(device)
            # A hit still owes the 'clean' anchor row, so evaluate the loaded
            # model on the test split with the same call the other conditions
            # use -- the row must mean the same thing on both paths.
            cl_loader = training.DataLoader(
                ds_test, batch_size=a.batch_size, shuffle=False,
                drop_last=False)
            m = training.evaluate(model, cl_loader, device, a.metrics,
                                  criterion, loss_func, loss_param(model))
            round_metric = {'acc': float(m['acc']),
                            'macro-f1': float(m['macro-f1']), 'cached': True}
            print(f'[s1b] part {sp} decoder cache HIT {ck.name}', flush=True)
        else:
            round_metric = training.train(
                model=model, dataset_train=ds_train, dataset_val=ds_val,
                dataset_test=ds_test, device=device, output_dir=output_dir,
                metrics=a.metrics, metric_choose=a.metric_choose,
                optimizer=optimizer, batch_size=a.batch_size, epochs=a.epochs,
                criterion=criterion, loss_func=loss_func,
                loss_param=loss_param(model))
            if ck is not None:
                DECODER_CACHE.mkdir(parents=True, exist_ok=True)
                tmp = ck.with_suffix('.tmp')
                torch.save(model.state_dict(), tmp)
                tmp.replace(ck)          # atomic: a reader sees either nothing
                print(f'[s1b] part {sp} decoder cache MISS -> {ck.name}',
                      flush=True)        # or a complete file, never a partial
        rows.append({'part': sp, 'clf': a0.model, 'condition': 'clean',
                     'acc': float(round_metric['acc']),
                     'macro_f1': float(round_metric['macro-f1'])})
        print(f'[s1b] part {sp} clean train -> {round_metric}', flush=True)

        # ---- extra test conditions on the SAME best-val model ----------------
        def eval_cond(condition):
            arrs = [lc.load_feature(condition, s, sb, t) for t in test_i]
            feats = np.concatenate(arrs, axis=0)
            assert feats.shape[0] == len(test_label), \
                (feats.shape, len(test_label), condition)
            ds = torch.utils.data.TensorDataset(
                torch.Tensor(feats), torch.Tensor(test_label))
            loader = training.DataLoader(ds, batch_size=a.batch_size,
                                         shuffle=False, drop_last=False)
            m = training.evaluate(model, loader, device, a.metrics,
                                  criterion, loss_func, loss_param(model))
            return {'acc': float(m['acc']), 'macro_f1': float(m['macro-f1'])}

        for noise in a0.noise_types:
            for snr in a0.snr:
                # shared naming rule; see prep_ft_features.py.  --shared reads
                # the union-trained arm, whose feature tag swaps the part for
                # the literal "shared"; the CSV label is untouched, so the
                # readout is a drop-in for pooled_a1.py.
                tag = (f'shared_{a0.ft_tag}' if a0.shared else
                       f'p{sp}' + (f'_{a0.ft_tag}' if a0.ft_tag else ''))
                # raw-noisy test arm (once per noise x snr)
                mm = eval_cond(('noisy', noise, float(snr)))
                rows.append({'part': sp, 'clf': a0.model,
                             'condition': f'noisy_{noise}_{snr:+.0f}dB', **mm})
                for den in a0.denoisers:
                    # A classical control operator has no pretrained counterpart
                    # in the base grid, so the ``den_*`` condition would be a
                    # lookup of a cache that cannot exist.  It contributes only
                    # the ft-family row, which is the one A1 is stated on.
                    conds = [] if den in _classical_ops() else [
                        (f'den_{den}', ('denoised', den, noise, float(snr)))]
                    if not a0.no_ft:
                        # The CSV label must carry the tag too, otherwise a
                        # featpres run and a baseline-FT run would write the
                        # same condition name and silently overwrite each other.
                        nm = f'ft_{den}' if not a0.ft_tag else f'ft{a0.ft_tag}_{den}'
                        conds.append((nm, ('denoised_ft', tag, den,
                                           noise, float(snr))))
                    for name, cond in conds:
                        mm = eval_cond(cond)
                        rows.append({'part': sp, 'clf': a0.model,
                                     'condition':
                                     f'{name}_{noise}_{snr:+.0f}dB', **mm})
        print(f'[s1b] part {sp} extra conds done '
              f'({time.time()-t_global:.0f}s)', flush=True)

    out_dir = HERE / 'results'
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f'downstream_pilot{a0.out_tag}_{a0.model}.csv'
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['part', 'clf', 'condition', 'acc',
                                          'macro_f1'])
        w.writeheader()
        w.writerows(rows)
    print(f'[s1b] DONE model={a0.model} rows={len(rows)} -> {out} '
          f'({time.time()-t_global:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
