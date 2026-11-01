#!/usr/bin/env python3
"""Reproduce LibEER DGCNN / GCBNet baselines on SEED under the official LibEER
paradigm (official DE-LDS features + train-val-test split), mirroring the body
of ``DGCNN_train.py`` / ``GCBNet_train.py`` main() exactly so that RNG
interleaving and splits match the reference library.

One (model, paradigm) per process.  Select the GPU with CUDA_VISIBLE_DEVICES
before launching (this script only uses 'cuda' -> visible device 0).

Behaviour-preserving patches applied to the pristine LibEER source:
  * stub modules injected for mne / xmltodict / mat73 / symbol so that
    ``data_utils.load_data`` imports without the missing deps;
  * ``Trainer/__init__`` and ``models/__init__`` are bypassed (they pull in
    skorch / braindecode / torch_geometric): ``Trainer.training`` is imported
    through a dummy ``Trainer`` package, model files are loaded directly;
  * the ``train(..., test_sub_label=...)`` kwarg is dropped (upstream
    ``Trainer.training.train`` has no such parameter);
  * ``save_res`` is a no-op (it only mirrors what is printed to stdout);
  * DataLoader ``num_workers=4`` -> 0 for speed.  Worker count does not affect
    the sampled stream: RandomSampler / SequentialSampler run in the main
    process, so per-epoch indices (and every metric) are unchanged.
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path

PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
LIBEER = PROJECT / 'github_reference/LibEER/LibEER'
DATADIR = PROJECT / 'seed_libeer_datadir'      # passed as -dataset_path (SEED features)
SEEDIV_DATADIR = Path('/data2/zjp0212/SEED_IV')  # -dataset_path for SEED-IV (raw, read-only)
# SEED Preprocessed_EEG (raw, read-only).  LibEER's read_seed_raw appends
# "/Preprocessed_EEG" itself and expects label.mat inside it.
SEED_RAW_DATADIR = Path('/data2/ch/emotion/data/SEED_EEG')
RESULT_ROOT = PROJECT / 'results_emotion_libeer'

# hyper-parameter presets from the LibEER train-file header comments, keyed by
# (model, dataset, paradigm).  dataset: 'seed' | 'seed_raw' | 'seediv'.
# 'seed_raw' = SEED Preprocessed_EEG (raw, µV) recomputed to DE-LDS at runtime
# (the Task-1 uniform-recompute domain) and shares the SEED presets/settings.
PRESET = {
    ('DGCNN', 'seed', 'dep'):    dict(batch_size=32, epochs=80, lr=0.0015),
    ('DGCNN', 'seed', 'indep'):  dict(batch_size=16, epochs=150, lr=0.001),
    ('GCBNet', 'seed', 'dep'):   dict(batch_size=32, epochs=150, lr=0.001),
    ('GCBNet', 'seed', 'indep'): dict(batch_size=16, epochs=150, lr=0.001),
    # SEED-IV header commands (DGCNN_train.py / GCBNet_train.py): dataset
    # seediv_raw, feature_type de_lds, time_window 1, seed 2024, onehot.
    #   DGCNN dep: bs32 e150 lr default 0.001 ; DGCNN indep: bs32 e150 lr 0.0015
    #   GCBNet dep: bs32 e150 lr 0.0015       ; GCBNet indep: bs8 e150 lr 0.0015
    ('DGCNN', 'seediv', 'dep'):    dict(batch_size=32, epochs=150, lr=0.001),
    ('DGCNN', 'seediv', 'indep'):  dict(batch_size=32, epochs=150, lr=0.0015),
    ('GCBNet', 'seediv', 'dep'):   dict(batch_size=32, epochs=150, lr=0.0015),
    ('GCBNet', 'seediv', 'indep'): dict(batch_size=8, epochs=150, lr=0.0015),
    # --- raw-waveform classifiers (emotion_libeer/wave_models/) -------------
    # TSception rows are the TSception_train.py header commands verbatim
    # (L25-36): `-dataset seed_raw -only_seg -sample_length 200 -stride 200
    # -seed 2024`, with lr not passed -> utils/args.py default 0.001.  These are
    # the ONLY rows in this table with a published target, so they are the
    # reproduction check for Stage 0:
    #   SEED    dep   0.6401 / 0.6053      SEED    indep  0.456  / 0.4354
    #   SEED-IV dep   0.3606 / 0.3277      SEED-IV indep  0.3419 / 0.2683
    # DeepConvNet has NO LibEER header and no published SEED number anywhere in
    # this repo, so these values are ours.  They are the one part of the
    # benchmark that is not reproducible from a reference: frozen here, recorded
    # in every manifest, and validated instead by a label-shuffle control and a
    # same-split neighbour band against the published DGCNN/GCBNet part values.
    ('TSception', 'seed', 'dep'):     dict(batch_size=16, epochs=200, lr=0.001),
    ('TSception', 'seed', 'indep'):   dict(batch_size=32, epochs=200, lr=0.001),
    ('TSception', 'seediv', 'dep'):   dict(batch_size=16, epochs=300, lr=0.001),
    ('TSception', 'seediv', 'indep'): dict(batch_size=16, epochs=300, lr=0.001),
    ('DeepConvNet', 'seed', 'dep'):     dict(batch_size=32, epochs=200, lr=0.001),
    ('DeepConvNet', 'seed', 'indep'):   dict(batch_size=16, epochs=200, lr=0.001),
    ('DeepConvNet', 'seediv', 'dep'):   dict(batch_size=32, epochs=200, lr=0.001),
    ('DeepConvNet', 'seediv', 'indep'): dict(batch_size=16, epochs=200, lr=0.001),
}
# model-file locations.  `head`  = current LibEER checkout (Chebyshev T0 = x).
# `paper` = the model as first uploaded to the repo (2024-10-18; Chebyshev
# T0 = all-ones constant).  The LibEER issue-17 "fix" changed T0 constant->x;
# paper-era header/table numbers (0.8255 / 0.6087, ...) were produced with the
# constant-first-term variant (see emotion_libeer/README for the audit).
MODEL_DIR = {
    'head':  LIBEER / 'models',
    'paper': PROJECT / 'emotion_libeer/paper_models',
}
SETTING_KEY = {
    ('DGCNN', 'seed', 'dep'):    'seed_sub_dependent_train_val_test_setting',
    ('DGCNN', 'seed', 'indep'):  'seed_sub_independent_train_val_test_setting',
    ('GCBNet', 'seed', 'dep'):   'seed_sub_dependent_train_val_test_setting',
    ('GCBNet', 'seed', 'indep'): 'seed_sub_independent_train_val_test_setting',
    ('DGCNN', 'seediv', 'dep'):    'seediv_sub_dependent_train_val_test_setting',
    ('DGCNN', 'seediv', 'indep'):  'seediv_sub_independent_train_val_test_setting',
    ('GCBNet', 'seediv', 'dep'):   'seediv_sub_dependent_train_val_test_setting',
    ('GCBNet', 'seediv', 'indep'): 'seediv_sub_independent_train_val_test_setting',
    # Wave models point at the SAME settings as DGCNN/GCBNet.  This is not
    # cosmetic: the setting selects experiment_mode / durations / the split
    # function's grouping, so pointing a wave model at a different setting would
    # give it a different train/val/test partition and the arms would stop being
    # comparable cell-for-cell.
    ('TSception', 'seed', 'dep'):     'seed_sub_dependent_train_val_test_setting',
    ('TSception', 'seed', 'indep'):   'seed_sub_independent_train_val_test_setting',
    ('TSception', 'seediv', 'dep'):   'seediv_sub_dependent_train_val_test_setting',
    ('TSception', 'seediv', 'indep'): 'seediv_sub_independent_train_val_test_setting',
    ('DeepConvNet', 'seed', 'dep'):     'seed_sub_dependent_train_val_test_setting',
    ('DeepConvNet', 'seed', 'indep'):   'seed_sub_independent_train_val_test_setting',
    ('DeepConvNet', 'seediv', 'dep'):   'seediv_sub_dependent_train_val_test_setting',
    ('DeepConvNet', 'seediv', 'indep'): 'seediv_sub_independent_train_val_test_setting',
}
REG_LAMBDA = {'DGCNN': 0.01, 'GCBNet': 0.001}
# Raw-waveform classifiers.  They carry no sparse-L2 regularizer because LibEER
# never gives them one: TSception_train.py:136 calls train() with no loss_func at
# all, and DeepConvNet's constraint layers (Conv2dWithConstraint /
# LinearWithConstraint, max_norm 2 / 0.5) renormalize weights on every forward
# pass, which is its regularizer.  Adding a penalty on top of a max-norm
# constraint would push the constrained weights toward zero for no reason.
WAVE_MODELS = ('TSception', 'DeepConvNet')
# TSception_train.py:133 is `optim.Adam(lr, weight_decay=1e-4, eps=1e-8)`, not
# the AdamW(eps=1e-4) this repo uses for DGCNN/GCBNet -- reproducing 0.6401 /
# 0.6053 requires matching it.  DeepConvNet has no reference optimizer; it keeps
# the repo default so that it differs from TSception only where the reference
# forced us to.
OPTIM = {'DGCNN': 'adamw', 'GCBNet': 'adamw',
         'TSception': 'adam', 'DeepConvNet': 'adamw'}
OPTIM_EPS = {'DGCNN': 1e-4, 'GCBNet': 1e-4, 'TSception': 1e-8, 'DeepConvNet': 1e-4}
OPTIM_WD = {'DGCNN': 1e-4, 'GCBNet': 1e-4, 'TSception': 1e-4, 'DeepConvNet': 1e-4}


def make_optimizer(model, model_name, lr):
    """The per-classifier optimizer, so the choice is stated in one place.

    torch.optim is imported here rather than at module scope on purpose: this
    module is imported by run_clean_anchor / roll_dep_grid before any torch
    setup, and the file's convention is to keep torch imports lazy (see main).
    """
    import torch.optim as optim
    cls = optim.Adam if OPTIM[model_name] == 'adam' else optim.AdamW
    return cls(model.parameters(), lr=lr, weight_decay=OPTIM_WD[model_name],
               eps=OPTIM_EPS[model_name])


def make_loss(model, model_name, reg_cls, device, loss_param_fn):
    """(loss_func, loss_param) -- (None, None) for the wave models.

    training.train / training.evaluate already tolerate a None loss_func, so the
    callers pass these straight through without branching.
    """
    if reg_cls is None:
        return None, None
    return reg_cls(REG_LAMBDA[model_name]).to(device), loss_param_fn(model)


def build_model(model_name, dgcnn_mod, gcbnet_mod):
    """(model_cls, reg_cls, loss_param_fn) for any classifier in ALL_CLASSIFIERS.

    reg_cls is None for the wave models (see REG_LAMBDA's comment); make_loss
    turns that into (None, None), which training.train and training.evaluate
    both accept.
    """
    if model_name == 'DGCNN':
        return (dgcnn_mod.DGCNN, dgcnn_mod.NewSparseL2Regularization,
                lambda m: m)                        # noqa: E731 whole-model L2
    if model_name == 'GCBNet':
        return (gcbnet_mod.GCBNet, gcbnet_mod.SparseL2Regularization,
                lambda m: m.original_fc.weight)     # noqa: E731
    if model_name not in WAVE_MODELS:
        raise ValueError(f'unknown model {model_name!r}')
    # The vendored wrappers import data_utils.constants.seed, which needs the
    # LibEER checkout on sys.path.  setup_libeer_imports normally does this, but
    # build_model is also reachable from callers that have not run it.
    if str(LIBEER) not in sys.path:
        sys.path.insert(0, str(LIBEER))
    import libeer_common as lc
    return (lc.load_wave_models()[model_name], None, None)


def load_module_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_stubs() -> None:
    for stub in ('mne', 'xmltodict', 'mat73'):
        sys.modules.setdefault(stub, types.ModuleType(stub))
    symbol = types.ModuleType('symbol')          # `from symbol import trailer`
    symbol.trailer = object()
    sys.modules.setdefault('symbol', symbol)


def import_torch_dataloader_nw0(*args, **kwargs):
    import torch.utils.data
    kwargs['num_workers'] = 0
    return torch.utils.data.DataLoader(*args, **kwargs)


def setup_libeer_imports(model_dir=None):
    """Import LibEER modules (pristine), bypassing the heavy package inits."""
    install_stubs()
    sys.path.insert(0, str(LIBEER))
    os.chdir(LIBEER)          # models read relative config/model_param/*.yaml

    import config.setting as csetting
    import data_utils.load_data as dmod
    import data_utils.split as dsplit
    import utils.store as ustore
    import utils.utils as uu

    # dummy Trainer package: Trainer/__init__ pulls in graphTraining (pyg)
    tpack = types.ModuleType('Trainer')
    tpack.__path__ = [str(LIBEER / 'Trainer')]
    sys.modules['Trainer'] = tpack
    import Trainer.training as training

    # models/__init__ pulls in skorch/braindecode/pyg -> load files directly
    if model_dir is None:
        model_dir = MODEL_DIR['head']
    dgcnn = load_module_file('lib_dgcnn', model_dir / 'DGCNN.py')
    gcbnet = load_module_file('lib_gcbnet', model_dir / 'GCBNet.py')

    # behaviour-preserving patches
    uu.save_res = lambda *a, **k: None            # mirrored in stdout anyway
    training.DataLoader = import_torch_dataloader_nw0

    return (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet)


def build_args(model, paradigm, dataset, out_dir, epochs=None, sessions=None,
               seed=2024):
    """Build the LibEER-style args Namespace for one (model, dataset, paradigm).

    ``dataset`` is 'seed', 'seed_raw' or 'seediv' (selects data source + preset
    family).  'seed_raw' shares the SEED preset/setting family but reads the SEED
    Preprocessed_EEG raw (µV) and recomputes DE-LDS at runtime (uniform-recompute
    domain).  Everything else mirrors the LibEER arg-parser defaults
    (utils/args.py) so that running the header reproduction commands verbatim is
    exact.  In particular eog_clean stays False (the header seediv commands do
    not pass -eog_clean; for seed_de_lds features preprocess is skipped anyway).
    """
    family = 'seed' if dataset in ('seed', 'seed_raw') else dataset
    hp = PRESET[(model, family, paradigm)]
    a = argparse.Namespace()
    a.model = model
    a.paradigm = paradigm
    a.setting = SETTING_KEY[(model, family, paradigm)]
    a.dataset = {'seed': 'seed_de_lds', 'seed_raw': 'seed_raw',
                 'seediv': 'seediv_raw'}[dataset]
    a.feature_type = 'de_lds'
    a.dataset_path = str({'seed': DATADIR, 'seed_raw': SEED_RAW_DATADIR,
                          'seediv': SEEDIV_DATADIR}[dataset])
    a.low_pass = 0.3
    a.high_pass = 50.0
    a.time_window = 1
    a.overlap = 0
    a.sample_length = 1
    a.stride = 1
    a.only_seg = False
    if model in WAVE_MODELS:
        # The wave classifiers take the raw waveform, i.e. LibEER's `-only_seg`
        # path.  preprocess.py:30-37 shows what that skips: bandpass, eog_remove
        # and feature_extraction are all inside `if not only_seg`, so the model
        # sees unfiltered uV that has only been segmented.  segment_data then
        # returns (n_sample, 62, sample_length) and feature_dim = sample_length.
        #
        # sample_length / stride are in SAMPLES here (segment_data uses them
        # directly), and 200 / 200 is exactly the header command
        # (`-only_seg -sample_length 200 -stride 200`) for SEED and SEED-IV.
        # The window count this produces, (L - 200) // 200 + 1, equals
        # libeer_common.raw_windows' L // 200 for every trial, which is what
        # keeps the wave arms' variant assignment identical to the DE arms'.
        if dataset not in ('seed_raw', 'seediv'):
            raise ValueError(
                f'{model} reads the raw waveform; use --dataset seed_raw or '
                f'seediv (got {dataset!r}).  The official SEED DE features in '
                f"'seed' carry no waveform to read.")
        a.only_seg = True
        a.sample_length = 200
        a.stride = 200
        a.feature_type = 'raw'
    a.seed = seed
    a.metrics = ['acc', 'macro-f1']
    a.metric_choose = 'macro-f1'
    a.onehot = True
    a.keep_dim = False
    a.cross_trail = 'true'
    a.experiment_mode = 'subject-dependent'       # preset overrides for indep
    a.fold_num = 5
    a.fold_shuffle = 'true'
    a.front = 9
    a.test_size = 0.2
    a.val_size = 0.2
    a.sessions = sessions
    a.pr = None
    a.sr = None
    a.bounds = None
    a.label_used = None
    a.normalize = True
    a.eog_clean = False
    a.device = 'cuda'
    a.batch_size = int(hp['batch_size'])
    a.epochs = int(epochs) if epochs else int(hp['epochs'])
    a.lr = float(hp['lr'])
    a.output_dir = str(out_dir)
    a.log_dir = str(out_dir / 'log')
    a.time = time.localtime()
    return a


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['DGCNN', 'GCBNet'] + list(WAVE_MODELS),
                   required=True)
    p.add_argument('--paradigm', choices=['dep', 'indep'], required=True)
    p.add_argument('--dataset', choices=['seed', 'seed_raw', 'seediv'],
                   default='seed',
                   help="seed = official SEED DE-LDS features (seed_libeer_datadir); "
                        "seed_raw = SEED Preprocessed raw (uV) recomputed to DE-LDS "
                        "at runtime (uniform-recompute domain, "
                        "/data2/ch/emotion/data/SEED_EEG, read-only); "
                        "seediv = SEED-IV raw + runtime DE-LDS extraction "
                        "(/data2/zjp0212/SEED_IV, read-only)")
    p.add_argument('--epochs', type=int, default=None, help='override (smoke)')
    p.add_argument('--sessions', type=int, nargs='+', default=None,
                   help='limit sessions (smoke)')
    p.add_argument('--seed', type=int, default=2024)
    p.add_argument('--first', type=int, default=None, help='1-based first part (dep shard)')
    p.add_argument('--last', type=int, default=None, help='1-based last part (dep shard)')
    p.add_argument('--model-variant', choices=['head', 'paper'], default='head',
                   help="head = current LibEER model (Chebyshev T0=x); paper = "
                        "2024-10-18 upload (T0=all-ones)")
    p.add_argument('--out-name', default=None, help='result dir name override')
    a0 = p.parse_args(argv)

    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim

    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        setup_libeer_imports(MODEL_DIR[a0.model_variant])

    suffix = {'seed': '', 'seed_raw': '_seedraw', 'seediv': '_seediv'}[a0.dataset]
    tag = a0.out_name or f'{a0.model}_{a0.paradigm}{suffix}'
    out_dir = RESULT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    a = build_args(a0.model, a0.paradigm, a0.dataset, out_dir,
                   epochs=a0.epochs, sessions=a0.sessions, seed=a0.seed)

    start = time.time()
    setting = csetting.preset_setting[a.setting](a)
    uu.setup_seed(a.seed)
    print(f'[run] model={a0.model} paradigm={a0.paradigm} dataset={a0.dataset} '
          f'tag={tag} '
          f'model_variant={a0.model_variant} '
          f'epochs={a.epochs} bs={a.batch_size} lr={a.lr} seed={a.seed} '
          f'sessions={a.sessions} first={a0.first} last={a0.last}', flush=True)

    data, label, channels, feature_dim, num_classes = dmod.get_data(setting)
    print(f'[run] data loaded in {time.time() - start:.1f}s '
          f'channels={channels} feature_dim={feature_dim} '
          f'num_classes={num_classes}', flush=True)

    make_output_dir = ustore.make_output_dir
    result_log, sub_result_log = uu.result_log, uu.sub_result_log
    model_cls, reg_cls, loss_param = build_model(a0.model, dgcnn, gcbnet)

    pack = int(getattr(model_cls, 'PACK', 1))
    if pack > 1:
        # Adjacent 1 s windows are concatenated on the time axis INSIDE each
        # trial (see libeer_common.pack_trials).  This must happen while the
        # container is still (session, subject, trial), i.e. BEFORE
        # merge_to_part: merge_to_part flattens sessions/subjects into per-part
        # lists of trials, and in the subject-independent paradigm one unit is
        # 15 concatenated trials with 15 different labels, so packing after the
        # merge would splice two labels into one sample.
        data, label = lc.pack_trials(data, label, pack)
        feature_dim = data[0][0][0].shape[-1]
        print(f'[run] {a0.model}: packed {pack} windows per trial -> feature_dim='
              f'{feature_dim}', flush=True)

    data, label = dsplit.merge_to_part(data, label, setting)
    device = torch.device(a.device)
    nparts = len(data)
    print(f'[run] merged into {nparts} part(s); device={a.device}', flush=True)

    lo = a0.first if a0.first is not None else 1
    hi = a0.last if a0.last is not None else nparts
    partial = not (lo == 1 and hi == nparts)

    best_metrics = []
    part_ids = []
    subjects_metrics = [[] for _ in range(len(data))]

    for rridx, (data_i, label_i) in enumerate(zip(data, label), 1):
        if rridx < lo or rridx > hi:
            continue
        part_ids.append(rridx)
        tts = dsplit.get_split_index(data_i, label_i, setting)
        for ridx, (train_i, test_i, val_i) in enumerate(
                zip(tts['train'], tts['test'], tts['val']), 1):
            uu.setup_seed(a.seed)
            if val_i[0] == -1:
                print(f'train indexes:{train_i}, test indexes:{test_i}', flush=True)
            else:
                print(f'train indexes:{train_i}, val indexes:{val_i}, '
                      f'test indexes:{test_i}', flush=True)

            if setting.experiment_mode == 'subject-independent':
                # upstream records sub labels but training.py never consumes
                # them (its train() has no test_sub_label param) -> not needed
                pass

            train_data, train_label, val_data, val_label, test_data, test_label = \
                dsplit.index_to_data(data_i, label_i, train_i, test_i, val_i,
                                     a.keep_dim)
            if len(val_data) == 0:
                val_data, val_label = test_data, test_label

            model = model_cls(channels, feature_dim, num_classes)
            ds_train = torch.utils.data.TensorDataset(
                torch.Tensor(train_data), torch.Tensor(train_label))
            ds_val = torch.utils.data.TensorDataset(
                torch.Tensor(val_data), torch.Tensor(val_label))
            ds_test = torch.utils.data.TensorDataset(
                torch.Tensor(test_data), torch.Tensor(test_label))
            optimizer = make_optimizer(model, a0.model, a.lr)
            criterion = nn.CrossEntropyLoss()
            loss_func, loss_p = make_loss(model, a0.model, reg_cls, device,
                                          loss_param)
            output_dir = make_output_dir(a, a0.model)

            t_round = time.time()
            round_metric = training.train(
                model=model, dataset_train=ds_train, dataset_val=ds_val,
                dataset_test=ds_test, device=device, output_dir=output_dir,
                metrics=a.metrics, metric_choose=a.metric_choose,
                optimizer=optimizer, batch_size=a.batch_size, epochs=a.epochs,
                criterion=criterion, loss_func=loss_func,
                loss_param=loss_p)
            print(f'[round] part {rridx}/{len(data)} done in '
                  f'{time.time() - t_round:.1f}s -> {round_metric}', flush=True)

            best_metrics.append(round_metric)
            if setting.experiment_mode == 'subject-dependent':
                subjects_metrics[rridx - 1].append(round_metric)

    if not partial:
        if setting.experiment_mode == 'subject-dependent':
            sub_result_log(a, subjects_metrics)
        else:
            result_log(a, best_metrics)

    summary = {
        'model': a0.model,
        'paradigm': a0.paradigm,
        'dataset': a0.dataset,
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
        'n_rounds': len(best_metrics),
        'part_ids': part_ids,
        'per_round': list(best_metrics),
        'elapsed_s': time.time() - start,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(f'[run] DONE tag={tag} first={lo} last={hi} '
          f'elapsed={time.time() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
