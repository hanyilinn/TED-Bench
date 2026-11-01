#!/usr/bin/env python3
"""Recompute-domain clean anchor for the SEED / SEED-IV emotion denoising grids.

The grid's clean reference lives in the *uniform LibEER recompute domain*
(see libeer_common docstring).  This runner trains DGCNN / GCBNet on the cached
per-trial clean DE features (``emotion_features_v1/clean/*.npy`` for SEED,
``emotion_features_v1_seediv/clean/*.npy`` for SEED-IV, picked by ``--dataset``)
using exactly the LibEER paradigm run_baseline.py implements -- same preset hyper-
parameters, same ``merge_to_part`` / ``get_split_index`` / ``index_to_data``
part construction, same per-round ``setup_seed(seed)`` RNG discipline and the
same ``Trainer.training.train`` call -- so that:

  * its per-part clean metrics ARE the grid's ``frozen_clean@clean`` numbers
    (run_artifact_split will reuse this identical training path), and
  * one independent check is possible: part 1 of ``run_baseline --dataset
    seed_raw`` (which recomputes DE-LDS from raw at runtime) reproduces the
    same number, validating the cached-feature feeding.

Features are stored float32; training consumes ``torch.Tensor`` of the loaded
arrays (float32), which is what run_artifact_split will feed too.  The official
feature-domain canonical (paper_baselines/emotion) stays a separate external
anchor (extractor-domain gap is documented in the Task-1 README).

Waveform classifiers
--------------------
TSception and DeepConvNet take the raw 62xT waveform instead of DE features, so
they read a separate, layout-mirrored cache (``emotion_waveforms_v1[_seediv]``,
see libeer_common WINDOW_ROOT).  Everything else about this runner is unchanged:
same preset setting, same merge_to_part / get_split_index, same training call.

The one substantive difference is which clean they see:

  * ``--clean-domain clean``    -- untouched raw uV, bit-identical to what
    LibEER's read_seed_raw hands the published baselines.  This is the
    published-comparable clean number.
  * ``--clean-domain clean_rt`` -- has been through the same 200->256->200
    resample round trip as the noisy / denoised conditions, i.e. the domain the
    grid itself trains and evaluates in.  This is the grid-consistent
    ``frozen_clean@clean`` anchor.

Run both (two ``--out-name``s); their difference is the round trip's
classifier-level cost, which is a reportable control rather than noise.  For
DGCNN/GCBNet the flag is inert -- the DE cache has no round-tripped variant.

Usage mirrors run_baseline.py:
  python3 run_clean_anchor.py --model DGCNN --paradigm dep [--first 1 --last 45]
  python3 run_clean_anchor.py --model GCBNet --paradigm indep --seed 2025
  python3 run_clean_anchor.py --model DGCNN --paradigm dep --dataset seediv
      --out-name DGCNN_seediv_dep_anchor_clean
  python3 run_clean_anchor.py --model TSception --paradigm dep --dataset seed \
      --clean-domain clean --out-name TSception_trip0_dep_anchor_clean
  python3 run_clean_anchor.py --model TSception --paradigm dep --dataset seed \
      --clean-domain clean_rt --out-name TSception_dep_anchor_clean

NOTE: all output paths must stay absolute -- importing LibEER calls os.chdir.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import run_baseline as rb            # preset tables, LibEER import setup, build_args
import libeer_common as lc

RESULT_ROOT = lc.PROJECT / 'results_emotion_libeer'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['DGCNN', 'GCBNet'] + list(rb.WAVE_MODELS),
                   required=True)
    p.add_argument('--paradigm', choices=['dep', 'indep'], required=True)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed',
                   help="seed = SEED recompute cache (emotion_features_v1); "
                        "seediv = SEED-IV recompute cache "
                        "(emotion_features_v1_seediv).  Picks preset family, "
                        "cache root and per-session trial labels.")
    p.add_argument('--clean-domain', choices=['clean', 'clean_rt'], default='clean',
                   help="which clean cache the wave classifiers read.  For "
                        "DGCNN/GCBNet this is inert (they always read the DE "
                        "cache, which has no round-tripped variant).  For "
                        "TSception/DeepConvNet: 'clean' is the untouched raw "
                        "waveform (bit-comparable to LibEER's read_seed_raw, so "
                        "it is what the published target is checked against), "
                        "while 'clean_rt' has been through the same "
                        "200->256->200 round trip as the noisy/denoised "
                        "conditions and is therefore the domain the grid "
                        "trains and evaluates in.  Run both: their difference "
                        "is the round trip's classifier-level cost.")
    p.add_argument('--epochs', type=int, default=None, help='override (smoke)')
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--sessions', type=int, nargs='+', default=None)
    p.add_argument('--first', type=int, default=None, help='1-based first dep part (shard)')
    p.add_argument('--last', type=int, default=None, help='1-based last dep part (shard)')
    p.add_argument('--model-variant', choices=['head', 'paper'], default='head')
    p.add_argument('--out-name', default=None, help='result dir name override')
    a0 = p.parse_args(argv)

    import torch
    import torch.nn as nn

    lc.set_dataset(a0.dataset)          # cache root / NTRIAL / per-session labels
    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        rb.setup_libeer_imports(rb.MODEL_DIR[a0.model_variant])
    pre = rb.load_module_file('lib_preprocess',
                              rb.LIBEER / 'data_utils/preprocess.py')

    # Resolve the classifier before touching the cache: the wave models read the
    # raw-waveform cache instead of the DE-feature cache and may pack adjacent
    # windows, so the class's INPUT_KIND / PACK / WINDOW_SAMPLES decide which
    # cache and which container shape this run uses.
    model_cls, reg_cls, loss_param_fn = rb.build_model(a0.model, dgcnn, gcbnet)
    is_wave = a0.model in rb.WAVE_MODELS
    pack = int(getattr(model_cls, 'PACK', 1))
    window_samples = int(getattr(model_cls, 'WINDOW_SAMPLES', 0)) or None
    channel_order = str(getattr(model_cls, 'CHANNEL_ORDER', 'identity'))

    out_dir = RESULT_ROOT / (a0.out_name or
                             f'{a0.model}_{a0.paradigm}_anchor_clean_s{a0.seed}')
    out_dir.mkdir(parents=True, exist_ok=True)

    a = rb.build_args(a0.model, a0.paradigm,
                      lc.libeer_dataset('raw' if is_wave else 'de'), out_dir,
                      epochs=a0.epochs, sessions=a0.sessions, seed=a0.seed)
    # data source fields (dataset / dataset_path) are unused here: features come
    # from the cache, but build_args keeps them coherent for ustore.make_output_dir.
    setting = csetting.preset_setting[a.setting](a)
    start = time.time()
    print(f'[anchor] model={a0.model} paradigm={a0.paradigm} seed={a.seed} '
          f'epochs={a.epochs} bs={a.batch_size} lr={a.lr} '
          f'sessions={a.sessions} first={a0.first} last={a0.last} '
          f'model_variant={a0.model_variant}', flush=True)

    # ------------------------------------------------------------------
    # Build the (session, subject, trial) container from the cache and label it
    # exactly like LibEER label_process does after get_data.
    #
    # The wave classifiers read a different cache (emotion_waveforms_v1*: raw
    # 62x200 uV windows instead of 62x5 DE-LDS features) but the container keeps
    # the same 3x15xNTRIAL shape and the same window count per trial, so
    # everything downstream -- label_process, merge_to_part, get_split_index --
    # is untouched and the split geometry stays bit-identical across arms.  That
    # property is asserted, not assumed: see tests/test_wave_models.py A1.
    # ------------------------------------------------------------------
    # Per-session trial labels: SEED shares label.mat across sessions; SEED-IV
    # has a distinct 24-label vector per session (SEEDIV_SES_LABELS[s]).  Each
    # (session, subject) file is labelled with ITS session's vector so the
    # per-part merge labels the part exactly as run_artifact_split does.
    n = lc.NTRIAL
    lab = np.zeros((3, 15, n), dtype='int64')
    for s in range(3):
        for sb in range(15):
            lab[s, sb] = lc.session_trial_labels(s)

    cond = (a0.clean_domain,) if is_wave else ('clean',)
    if is_wave:
        def load_unit(s, sb, t):
            return lc.load_window(cond, s, sb, t)
    else:
        def load_unit(s, sb, t):
            return lc.load_feature(cond, s, sb, t)
    data = [[[load_unit(s, sb, t) for t in range(n)]
             for sb in range(15)] for s in range(3)]
    print(f'[anchor] dataset={a0.dataset} cond={cond[0]} container 3x15x{n} '
          f'loaded from {"waveform" if is_wave else "DE feature"} cache; '
          f'trial0 {data[0][0][0].shape} {data[0][0][0].dtype} '
          f'ses0_labels={lc.session_trial_labels(0).tolist()}', flush=True)

    # onehot per-window labels, exactly as get_data -> label_process returns
    data, label, num_classes = pre.label_process(
        data, lab, bounds=None, onehot=True, label_used=None)
    channels, feature_dim = data[0][0][0].shape[1], data[0][0][0].shape[2]
    # Two distinct lengths that coincide for the DE arm and for TSception
    # (pack=1) but not for DeepConvNet: build_dim is the constructor's second
    # argument, which the wave models take as ONE window and multiply by PACK
    # themselves, while input_dim is the tensor's last axis (PACK x longer).
    # Passing the tensor length as build_dim does not raise in the model -- it
    # fits lastLayer's kernel to the wrong length and dies in forward.
    build_dim = window_samples if is_wave else feature_dim
    print(f'[anchor] label_process done channels={channels} '
          f'feature_dim={feature_dim} build_dim={build_dim} '
          f'num_classes={num_classes}', flush=True)

    if pack > 1:
        # DeepConvNet's architecture collapses the time axis to zero at 200
        # samples (measured floor: 241), so it consumes PACK adjacent 1 s
        # windows concatenated on the time axis.  Packing is per TRIAL: in the
        # indep regime a unit is 15 concatenated trials with 15 different
        # labels, and packing across a trial boundary would fuse two labels
        # into one sample.  The round part honours that; the dropped alignment
        # remainder is <= 1 window and leaves unit_nwin (which drives
        # _variant_assignment) defined on the 1 s grid, so the variant
        # assignment still matches the DE arm exactly.
        data, label = lc.pack_trials(data, label, pack)
        feature_dim = data[0][0][0].shape[2]
        print(f'[anchor] pack={pack}: concatenated {pack} adjacent windows on '
              f'the time axis per trial -> feature_dim={feature_dim}', flush=True)

    assert feature_dim == build_dim * pack, (feature_dim, build_dim, pack)

    # ------------------------------------------------------------------
    # Part loop -- verbatim mirror of run_baseline.main() lines ~254-323
    # ------------------------------------------------------------------
    uu.setup_seed(a.seed)
    data, label = dsplit.merge_to_part(data, label, setting)
    device = torch.device(a.device)
    nparts = len(data)
    print(f'[anchor] merged into {nparts} part(s); device={a.device}', flush=True)

    lo = a0.first if a0.first is not None else 1
    hi = a0.last if a0.last is not None else nparts
    partial = not (lo == 1 and hi == nparts)

    # model_cls / reg_cls / loss_param_fn were resolved up front by
    # rb.build_model (see above), because they also decide the data source.
    make_output_dir = ustore.make_output_dir

    best_metrics = []
    part_ids = []
    subjects_metrics = [[] for _ in range(len(data))]
    n_skipped = 0

    for rridx, (data_i, label_i) in enumerate(zip(data, label), 1):
        if rridx < lo or rridx > hi:
            continue
        # Per-part resume marker.  A shard that is restarted -- or a chunk that
        # a scheduler hands to a second worker after the first one died -- must
        # not recompute the parts it already finished: a part is minutes of GPU
        # time, so recomputing them would make sharding worthless in exactly the
        # case (one slow/failed worker) it exists for.  The marker is written by
        # the same process that produced the number, after training.train
        # returned, so its presence means that part's metric is final.
        #
        # Skipping is result-preserving, not just cheap: uu.setup_seed(a.seed)
        # is re-run before every round (below), so a round's RNG trajectory does
        # not depend on which rounds ran before it.  Parts a shard skips here
        # would have produced the identical metric had it run them.
        done_p = make_output_dir(a, a0.model) / f'p{rridx}' / 'done.json'
        if done_p.exists():
            rec = json.loads(done_p.read_text())
            best_metrics.append(rec['metric'])
            part_ids.append(rridx)
            if setting.experiment_mode == 'subject-dependent':
                subjects_metrics[rridx - 1].append(rec['metric'])
            n_skipped += 1
            print(f'[skip] part {rridx}/{nparts} already done '
                  f'({rec["metric"]})', flush=True)
            continue
        part_ids.append(rridx)
        tts = dsplit.get_split_index(data_i, label_i, setting)
        for ridx, (train_i, test_i, val_i) in enumerate(
                zip(tts['train'], tts['test'], tts['val']), 1):
            uu.setup_seed(a.seed)
            train_data, train_label, val_data, val_label, test_data, test_label = \
                dsplit.index_to_data(data_i, label_i, train_i, test_i, val_i,
                                     a.keep_dim)
            if len(val_data) == 0:
                val_data, val_label = test_data, test_label

            model = model_cls(channels, build_dim, num_classes)
            ds_train = torch.utils.data.TensorDataset(
                torch.Tensor(train_data), torch.Tensor(train_label))
            ds_val = torch.utils.data.TensorDataset(
                torch.Tensor(val_data), torch.Tensor(val_label))
            ds_test = torch.utils.data.TensorDataset(
                torch.Tensor(test_data), torch.Tensor(test_label))
            # Per-classifier optimiser and loss.  LibEER's own TSception run
            # uses Adam(eps=1e-8) with NO loss_func (TSception_train.py:133-136),
            # so reproducing its published numbers requires this to be
            # classifier-dependent; DGCNN / GCBNet keep AdamW(wd=1e-4, eps=1e-4)
            # plus their sparse-L2 penalty.  See run_baseline.OPTIM / OPTIM_EPS.
            optimizer = rb.make_optimizer(model, a0.model, a.lr)
            criterion = nn.CrossEntropyLoss()
            loss_func, loss_p = rb.make_loss(model, a0.model, reg_cls, device,
                                             loss_param_fn)
            # .../model/setting carries NO part index, so two shards of the same
            # (model, paradigm, domain) computing different parts would share
            # one checkpoint path.  That is not a cosmetic collision:
            # training.train ends by reloading checkpoint-best to produce its
            # return value, so a concurrent shard's weights would be read back
            # as this part's metric (the exact defect that corrupted 24/30 parts
            # of the FT pilot's clean accuracy).  Until now one shard per tag
            # was the only safe usage; this makes sharding safe instead.
            output_dir = make_output_dir(a, a0.model) / f'p{rridx}'

            t_round = time.time()
            round_metric = training.train(
                model=model, dataset_train=ds_train, dataset_val=ds_val,
                dataset_test=ds_test, device=device, output_dir=output_dir,
                metrics=a.metrics, metric_choose=a.metric_choose,
                optimizer=optimizer, batch_size=a.batch_size, epochs=a.epochs,
                criterion=criterion, loss_func=loss_func,
                loss_param=loss_p)
            print(f'[round] part {rridx}/{nparts} done in '
                  f'{time.time() - t_round:.1f}s -> {round_metric}', flush=True)
            # Written AFTER training.train returned, so the marker and the
            # metric it carries cannot disagree -- see the skip above.
            (output_dir / 'done.json').write_text(json.dumps(
                {'part': rridx, 'metric': round_metric,
                 'elapsed_s': time.time() - t_round}, indent=2))

            best_metrics.append(round_metric)
            if setting.experiment_mode == 'subject-dependent':
                subjects_metrics[rridx - 1].append(round_metric)

    if not partial:
        if setting.experiment_mode == 'subject-dependent':
            uu.sub_result_log(a, subjects_metrics)
        else:
            uu.result_log(a, best_metrics)

    summary = {
        'model': a0.model,
        'paradigm': a0.paradigm,
        'dataset': f'{a0.dataset}_recompute',
        # Input-side protocol, recorded per classifier so the analysis layer can
        # never read a raw-waveform cell as if it were a DE cell (or vice versa)
        # and so the two clean domains stay distinguishable downstream.
        'input_kind': 'raw' if is_wave else 'de',
        'clean_domain': cond[0],
        'channel_order': channel_order,
        'window_samples': window_samples,
        'pack': pack,
        'setting': a.setting,
        'model_variant': a0.model_variant,
        'epochs': a.epochs,
        'batch_size': a.batch_size,
        'lr': a.lr,
        'seed': a.seed,
        'sessions': a.sessions,
        'first': lo,
        'last': hi,
        'partial': partial,
        # how many of this shard's parts were resumed from a done.json marker
        # rather than trained here -- 0 for a from-scratch shard, >0 when a
        # worker was restarted or a chunk was reclaimed
        'n_skipped': n_skipped,
        'n_rounds': len(best_metrics),
        'part_ids': part_ids,
        'per_round': list(best_metrics),
        'elapsed_s': time.time() - start,
    }
    # A shard writes its OWN summary file, named by its part range, and never
    # summary.json.  Writing summary.json from a shard would mean the last shard
    # to finish truncates the tag's result to just its own parts -- and since
    # shards run concurrently and finish out of order that is a silent, order-
    # dependent data loss, not a race that shows up as an error.  The tag's
    # summary.json is produced by merge_anchor_shards.py once every shard is in.
    name = f'summary_p{lo}_{hi}.json' if partial else 'summary.json'
    (out_dir / name).write_text(json.dumps(summary, indent=2))
    print(f'[anchor] DONE tag={out_dir.name} first={lo} last={hi} '
          f'-> {name} elapsed={time.time() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
