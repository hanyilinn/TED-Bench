#!/usr/bin/env python3
"""SEED emotion denoising artifact benchmark -- one split shard.

Mirrors the MI v2 3-protocol benchmark (frozen_clean / noise_augmented /
denoiser_aware) for the DGCNN / GCBNet classifiers in the *uniform LibEER
recompute feature domain* (see libeer_common).  A split is either one dep part
(a (session, subject) 15-trial block of the canonical dep-45 partition, seed
2024) or one indep subject-split over session 1 (seed 2024/2025/2026).  Trial
partitions come from the LibEER splitter exactly as run_clean_anchor produces
them (same setup_seed + label_process + get_split_index discipline), so the
frozen_clean protocol trained on clean windows is *bit-equal* to the
recompute-domain clean anchor (run_clean_anchor) for the same split.

Domain / condition keys
-----------------------
A per-trial cached feature lives at emotion_features_v1/{condtag}/s_sb_t.npy
as (n_win,62,5) float32 (see prepare_denoised_features.py).  Condition tags:
  clean, noisy_{noise}_{snr}dB, den_{den}_{noise}_{snr}dB.
Window count per trial is identical across conditions (resample round trip is
sample-exact), so mixing conditions at unit level never changes batch geometry.

Raw-waveform classifiers (TSception / DeepConvNet)
-------------------------------------------------
Those two read the raw 62x200 uV window instead of a 62x5 DE summary, from the
mirrored cache emotion_waveforms_v1*/{condtag}/s_sb_t.npy (--emit-windows).  The
input side is the ONLY thing that changes:

  * unit structure, label_process, split_tts and _variant_assignment are
    untouched, because a trial yields the same number of 1 s windows on both
    paths (libeer_common.raw_windows vs extract_de_lds: both L//200).  So the
    wave arm and the DE arm land on the SAME variant units with the SAME
    (noise, snr) assignment for a given split -- the property that makes the two
    arms comparable cell by cell.  unit_nwin is therefore always computed from
    the UNPACKED 1 s arrays, never from the packed ones.
  * the clean condition is the round-tripped one (clean_rt) by default: the
    grid trains and evaluates in the domain the noisy/denoised conditions live
    in, so the 200->256->200 round trip's ~2% rms cost is not charged to the
    denoisers.  The manifest records the resolved domain per classifier.
  * DeepConvNet packs PACK adjacent 1 s windows on the time axis (its
    architecture collapses the time axis to zero at 200 samples; measured floor
    241).  Packing is PER TRIAL -- in the indep regime a unit is 15 concatenated
    trials with 15 different labels, so packing across a trial boundary would
    splice two labels into one sample.
  * --feat-norm must stay 'none' for these classifiers: a band-power level
    transform is meaningless on a waveform.

A *unit* is one trial (dep) or one whole subject block (indep); conditions
below a unit keep the unit's clean window count.  Clean unit data is read once;
noisy/denoised unit data is read per condition on demand.

Protocols (val/test pool is clean for all -- documented divergence from MI; the
dep val is a tiny 3-trial set and mixing it adds noise to model selection):
  frozen_clean     train on clean windows of the train units.
  noise_augmented  train on a ~50%-by-window deterministic unit mix: clean for
                   the first half of train windows, raw-noisy_{noise}_{snr} for
                   the rest (noise balanced over variant units, snr uniform).
  denoiser_aware   per denoiser d: same variant subset, but each variant unit
                   supplies d's den_{d}_{noise}_{snr} denoised windows.
Eval cells per split (best-val model, weights as training.train left them):
  clean                     every protocol
  noisy_{noise}_{snr}       frozen_clean, noise_augmented
  den_{d}_{noise}_{snr}     frozen_clean, noise_augmented, denoiser_aware[d]

Feature needs (noisy + denoised) are emitted by `plan` so prep computes only
what this split consumes.

Usage
-----
  python3 run_artifact_split.py plan --paradigm dep --split 3 > /tmp/n3.json
  CUDA_VISIBLE_DEVICES=1 python3 emotion_libeer/prepare_denoised_features.py \\
      --needs /tmp/n3.json --workers 4 --device cuda:0
  CUDA_VISIBLE_DEVICES=1 python3 run_artifact_split.py run --paradigm dep \\
      --split 3 --classifiers DGCNN GCBNet --gpu 0
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import run_baseline as rb
import libeer_common as lc

RESULT_ROOT = lc.PROJECT / 'results_emotion_artifact5'
# per-dataset result roots; `run --out-root` overrides
DATASET_ROOT = {'seed': RESULT_ROOT,
                'seediv': lc.PROJECT / 'results_seediv_artifact5'}

NOISE_TYPES = lc.NOISE_TYPES
SNR_DB = lc.SNR_DB
DENOISERS = lc.DENOISERS
CLASSIFIERS = lc.CLASSIFIERS
PIPELINE_REVISION = 'emotion_waveform_v1_tune'


def _stable_seed(*parts) -> int:
    return int(hashlib.sha256('/'.join(map(str, parts)).encode())
               .hexdigest()[:8], 16)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# What a finished run actually trained and evaluated.
#
# `--only-frozen` is a real scope, not just a dev shortcut: the planned first
# wave of the waveform-arm grid is frozen_clean only (A1/A2/A3 all reference
# that protocol).  Without recording the scope, a frozen-only manifest would
# claim `status: complete` and every later full-protocol run would skip the
# split silently -- the same shape of defect as the make_output_dir race: a
# claim of completeness that nothing verifies.  `status` keeps its old meaning
# ("this run finished everything it was asked for") because analyze_artifact
# and the pipeline gates read it that way; `protocols_run` says what that was,
# and the three skip sites now compare scopes instead of trusting the word.
PROTOCOL_SCOPES = {
    'frozen_only': {'frozen_clean'},
    'noise_aug_only': {'noise_augmented'},
    'all': {'frozen_clean', 'noise_augmented', 'denoiser_aware'},
}


def scope_covers(done, wanted) -> bool:
    """Would a run that produced scope `done` already contain all of `wanted`?

    Frozen-only is a strict subset of the full grid, so a full run covers a
    frozen-only request but not the reverse.  An unknown/absent scope (a
    manifest written before this field existed) is treated as 'all': every
    published split was a full run, so that is both true and the conservative
    direction -- it can only cause a skip, never a duplicate training.
    """
    return PROTOCOL_SCOPES.get(wanted, set()) <= \
        PROTOCOL_SCOPES.get(done or 'all', set())


def classifiers_covered(manifest, clfs) -> bool:
    """Does a finished run's manifest already hold results for every `clfs`?

    `status` and the protocol scope are properties of a *run*, not of the
    classifiers inside it, so on their own they answer a different question than
    the one the skip sites ask.  The published DE-arm splits are complete, and
    they will read as complete for a raw-waveform request too -- then
    `roll_dep_grid` finds all 45 dep parts "done", prints its finished banner
    without training anything, and looks exactly like success.  (Measured: point
    the wave grid at the DE-arm root and it reports 45/45 complete, empty
    schedule.)  A manifest names what it trained in `results`; require them.
    """
    return set(clfs) <= set(manifest.get('results', {}))


def _protocol_record(spec) -> dict:
    """Per-classifier protocol record, written next to code_sha256.

    A raw-waveform cell is only interpretable with this: TSception and
    DeepConvNet see different window lengths (1 s and 2 s -- the latter forced
    by DeepConvNet's architecture collapsing a 200-sample time axis), so a delta
    between the two is a model-x-window delta and must not be read as a clean
    classifier comparison.  clean_condition is here for the same reason: the
    published-comparable anchor reads clean and the grid reads clean_rt, and
    conflating them moves a number by the round trip's cost.
    """
    rec = dict(
        input_kind=spec['kind'],
        # input_dim is the tensor's last axis (what the model is called with);
        # build_dim is the constructor's second argument, which the wave models
        # take as ONE window and multiply by pack themselves.
        input_dim=spec['input_dim'],
        build_dim=spec['build_dim'],
        window_samples=spec['window'],
        pack=spec['pack'],
        channel_order=spec['channel_order'],
        clean_condition=lc.condtag(spec['clean_cond']),
        optimizer=rb.OPTIM[spec['clf']],
        optim_eps=rb.OPTIM_EPS[spec['clf']],
        optim_weight_decay=rb.OPTIM_WD[spec['clf']],
        regularizer=(None if spec['reg_cls'] is None
                     else spec['reg_cls'].__name__),
        batch_size=spec['out_a'].batch_size,
        epochs=spec['out_a'].epochs,
        lr=spec['out_a'].lr,
        wave_normalization=spec.get('wave_norm', 'none'),
        model_dropout=spec.get('model_dropout'),
    )
    rec['optim_weight_decay'] = spec.get(
        'weight_decay', rec['optim_weight_decay'])
    if spec['kind'] == 'raw':
        rec['model_class'] = spec['model_cls'].__name__
        mod = sys.modules[spec['model_cls'].__module__]
        index = getattr(mod, 'SEED_CHANNEL_INDEX', None)
        if index is not None:
            rec['channel_index'] = [int(i) for i in index]
            rec['channel_index_sha256'] = hashlib.sha256(
                np.asarray(index, dtype='int64').tobytes()).hexdigest()
    return rec


def _code_identity() -> dict:
    files = ['emotion_libeer/run_artifact_split.py',
             'emotion_libeer/run_clean_anchor.py',
             'emotion_libeer/run_baseline.py',
             'emotion_libeer/libeer_common.py',
             'emotion_libeer/prepare_denoised_features.py',
             # the raw-waveform entry points; a change here changes what the
             # wave cells mean, so it belongs in the same identity as the DE
             # arm's files (already-complete splits are protected by the
             # status check above, they will not be silently re-run).
             'emotion_libeer/wave_models/TSception.py',
             'emotion_libeer/wave_models/DeepConvNet.py']
    out = {f: _sha256(lc.PROJECT / f) for f in files}
    # This experiment runs an isolated, patched copy so the exact executable
    # (including the one-transform fix) is part of every result manifest.
    out['emotion_feature_norm_v3_private_runner'] = _sha256(Path(__file__))
    return out


# ---------------------------------------------------------------------------
# split resolution + per-unit clean features / labels (bit == run_clean_anchor)
# ---------------------------------------------------------------------------

def geom_for(paradigm: str, split_arg) -> dict:
    """Split -> (session container idx, unit kind, seed).  For dep the split
    arg is the 1-based part id; the merged part index (session*15+subject)
    matches LibEER merge_to_part so session=(part-1)//15, subject=(part-1)%15.
    For indep the split arg is the shuffle/training seed; the subject blocks
    are those of session 1 (LibEER preset sessions=[1] -> container idx 0)."""
    if paradigm == 'dep':
        return dict(unit='trial', seed=2024, part=int(split_arg),
                    s0=(int(split_arg) - 1) // 15,
                    sb0=(int(split_arg) - 1) % 15)
    return dict(unit='subject', seed=int(split_arg), part=None, s0=0, sb0=None)


def load_clean_scope_trials(geom, kind='de', clean_cond=('clean',)) -> tuple:
    """(unit_trials, unit_labels, num_classes, channels, feature_dim).

    unit_trials[u] = LIST of per-trial clean arrays of unit u.  There are always
    15 units (LibEER trial/subject order 0..14): for dep a unit IS a trial, so
    it holds 1 array; for indep a unit is a subject block, so it holds 15.  Per
    trial rather than concatenated on purpose: PACK>1 must pack adjacent windows
    within a trial, and concatenating first would make that splice two labels at
    the indep unit's trial seams.  load_clean_scope concatenates within a unit,
    so the flat DE arrays every existing caller uses are unchanged.

    unit_labels[u] is the matching list of (n_win,num_classes) onehot arrays
    from LibEER label_process on a mirror-structure container, so the per-trial
    label layout is bit-identical to run_clean_anchor.  Labels are structural --
    label_process reads the label array, not the data -- so they come out the
    same for kind='de' and kind='raw'; they are returned by both rather than
    shared to keep this a pure function of its arguments.  Units follow LibEER
    trial/subject order 0..14.

    kind='de'    reads the DE feature cache (n_win,62,5) under clean_cond.
    kind='raw'   reads the waveform cache (n_win,62,200); clean_cond is then
                 ('clean',) for the published-comparable anchor or ('clean_rt',)
                 for the grid domain (see the module docstring).
    """
    pre = lc.load_libeer_modules()[-1]
    load = lc.load_window if kind == 'raw' else lc.load_feature
    n = lc.NTRIAL
    if geom['unit'] == 'trial':
        data_c = [[[load(clean_cond, geom['s0'], geom['sb0'], t)
                    for t in range(n)]]]
        lab_c = np.zeros((1, 1, n), dtype='int64')
        lab_c[0, 0] = lc.session_trial_labels(geom['s0'])
        _, label_c, num_classes = pre.label_process(data_c, lab_c, onehot=True)
        # one unit per trial: data_c[0][0][t] is trial t of this part, and the
        # dep unit is the trial, so unit_trials[u] is the singleton [trial u].
        unit_trials = [[data_c[0][0][t]] for t in range(n)]
        unit_labels = [[label_c[0][0][t]] for t in range(n)]
    else:
        data_c = [[[load(clean_cond, 0, sb, t) for t in range(n)]
                   for sb in range(15)]]
        lab_c = np.zeros((1, 15, n), dtype='int64')
        for sb in range(15):
            lab_c[0, sb] = lc.session_trial_labels(0)
        _, label_c, num_classes = pre.label_process(data_c, lab_c, onehot=True)
        unit_trials = [list(data_c[0][sb]) for sb in range(15)]
        unit_labels = [list(label_c[0][sb]) for sb in range(15)]
    channels, feature_dim = unit_trials[0][0].shape[1], unit_trials[0][0].shape[2]
    return unit_trials, unit_labels, num_classes, channels, feature_dim


def _flat_unit(trials) -> np.ndarray:
    """The unit's per-trial arrays end to end.  One trial for dep (returned as
    is, so dep callers keep the loaded array itself); for indep this is the
    np.concatenate over the unit's 15 trials that the DE arm has always used."""
    return trials[0] if len(trials) == 1 else np.concatenate(trials, axis=0)


def load_clean_scope(geom) -> tuple:
    """(unit_arrays, unit_labels, num_classes, channels, feature_dim) -- the
    flat, DE-only form of load_clean_scope_trials.

    Signature and values are frozen: the MI-parity analysis scripts
    (intervention_harness, diag_mats, diag_mats2, band_informativeness) and
    stage1_idea2_ft/eval_downstream_pilot import this by name and pass
    unit_arrays straight back into _windows_of.  The raw-waveform arm uses
    load_clean_scope_trials instead, because it needs the trial boundaries.
    """
    unit_trials, unit_labels, nc, channels, feature_dim = \
        load_clean_scope_trials(geom)
    return ([_flat_unit(t) for t in unit_trials],
            [_flat_unit(t) for t in unit_labels], nc, channels, feature_dim)


def split_tts(geom, labels) -> tuple:
    """train/val/test unit index lists under python-random state identical to
    run_clean_anchor (fresh setup_seed(seed); nothing else draws before).

    ``labels`` is the list of per-unit label arrays exactly as load_clean_scope
    returns them (per-trial onehot arrays for dep, subject-block onehot arrays
    for indep).  The LibEER subject-dependent branch groups trials by class via
    label[unit][0], so the split reproduces the anchor's 9/3/3 partition; the
    subject-independent branch (indep) only uses the unit count."""
    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        lc.load_libeer_modules()[:8]
    paradigm = 'indep' if geom['unit'] == 'subject' else 'dep'
    a = rb.build_args('DGCNN', paradigm, lc.PRESET_DATASET,
                      RESULT_ROOT / '_split', seed=geom['seed'])
    setting = csetting.preset_setting[a.setting](a)
    uu.setup_seed(geom['seed'])
    data_i = [None] * len(labels)
    tts = dsplit.get_split_index(data_i, labels, setting)
    return tts['train'][0], tts['test'][0], tts['val'][0]


def _variant_assignment(train_units, unit_nwin, seed, *, noise_types=NOISE_TYPES,
                        snr_db=SNR_DB) -> dict:
    """Deterministic ~50%-by-window subset of train units to become variant,
    each assigned one (noise, snr): noise cycles balanced over variant units in
    shuffled order, snr uniform from a local RandomState (global numpy RNG and
    python random are untouched -> training determinism is preserved).  The
    assignment domain is explicit so a restricted run uses only its declared
    noise/SNR cells."""
    if not noise_types or not snr_db:
        raise ValueError("noise_types and snr_db must both be non-empty")
    rng = np.random.RandomState(seed)
    order = list(train_units)
    rng.shuffle(order)
    total = sum(unit_nwin[u] for u in train_units)
    variant, acc = [], 0
    for u in order:
        variant.append(u)
        acc += unit_nwin[u]
        if acc >= total // 2:
            break
    out = {}
    for k, u in enumerate(variant):
        noise = noise_types[k % len(noise_types)]
        snr = float(snr_db[int(rng.randint(len(snr_db)))])
        out[u] = (noise, snr)
    return out


# ---------------------------------------------------------------------------
# needs planning (feature-prep input)
# ---------------------------------------------------------------------------

def _unit_trials(u, geom):
    if geom['unit'] == 'trial':
        return [(geom['sb0'], u)]
    return [(u, t) for t in range(lc.NTRIAL)]


def split_needs(geom, classifiers) -> list[dict]:
    """Noisy/denoised conditions this split consumes.  Classifier-independent:
    the wave cache mirrors the DE cache window for window (F2), so the same
    records serve both arms -- which is also why `plan` needs no --classifiers.
    """
    arrays, labels, nc, ch, fd = load_clean_scope(geom)
    train_u, test_u, val_u = split_tts(geom, labels)
    unit_nwin = {u: arrays[u].shape[0] for u in range(len(arrays))}
    variant = _variant_assignment(train_u, unit_nwin,
                                  _stable_seed(geom['seed'], 'variant'))
    needs = []
    for u, (noise, snr) in variant.items():
        for (sb, t) in _unit_trials(u, geom):
            needs.append(dict(kind='noisy', session0=geom['s0'], subject0=sb,
                              trial0=t, noise=noise, snr=snr))
            for den in DENOISERS:
                needs.append(dict(kind='denoised', denoiser=den,
                                  session0=geom['s0'], subject0=sb, trial0=t,
                                  noise=noise, snr=snr))
    for u in test_u:
        for (sb, t) in _unit_trials(u, geom):
            for noise in NOISE_TYPES:
                for snr in SNR_DB:
                    needs.append(dict(kind='noisy', session0=geom['s0'],
                                      subject0=sb, trial0=t, noise=noise,
                                      snr=snr))
                    for den in DENOISERS:
                        needs.append(dict(kind='denoised', denoiser=den,
                                          session0=geom['s0'], subject0=sb,
                                          trial0=t, noise=noise, snr=snr))
    return needs


# ---------------------------------------------------------------------------
# run: 3 protocols per classifier for one split
# ---------------------------------------------------------------------------

def _cond_key(cond):
    """('den',d,n,s) -> the cache's ('denoised',d,n,s); 'clean' / noisy pass
    through.  One place, because the key reaches condtag() which raises on
    anything else."""
    if cond != 'clean' and cond[0] == 'den':
        _, den, noise, snr = cond
        return ('denoised', den, noise, snr)
    return cond


def _windows_of(unit, cond, geom, units_clean):
    """(n_win,62,5) float32 of a DE unit under cond ('clean' | ('noisy',n,s) |
    ('den',den,n,s)).  dep unit = trial (one cached array); indep unit = subject
    block = concat over its 15 trials.

    Frozen: the MI-parity analysis scripts call this directly, so the signature
    and the returned arrays stay exactly as they were.  The runner itself goes
    through _unit_ready, which additionally knows how to pack; both share
    _cond_key, so the condition naming cannot drift between them.
    """
    if cond == 'clean':
        return units_clean[unit]
    key = _cond_key(cond)
    if geom['unit'] == 'trial':
        return lc.load_feature(key, geom['s0'], geom['sb0'], unit)
    return np.concatenate([lc.load_feature(key, 0, unit, t)
                           for t in range(lc.NTRIAL)], axis=0)


def _unit_trials_of(unit, cond, geom, spec, scope):
    """Per-trial arrays of a unit under cond, for either kind of classifier.

    `scope` is a load_clean_scope_trials result for this classifier, so a clean
    unit is served from memory (in its own domain: clean or clean_rt) and only
    the noisy/denoised conditions touch the disk.  Trial boundaries are kept
    because PACK>1 packs within a trial -- see libeer_common.pack_windows.
    """
    if cond == 'clean':
        return scope[0][unit]
    key = _cond_key(cond)
    load = lc.load_window if spec['kind'] == 'raw' else lc.load_feature
    return [load(key, geom['s0'], sb, t)
            for (sb, t) in _unit_trials(unit, geom)]


def _make_eval_loader(windows, labels, bs):
    import torch
    ds = torch.utils.data.TensorDataset(torch.Tensor(windows),
                                        torch.Tensor(labels))
    return torch.utils.data.DataLoader(
        ds, sampler=torch.utils.data.SequentialSampler(ds),
        batch_size=bs, num_workers=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    pl = sub.add_parser('plan')
    pl.add_argument('--paradigm', choices=['dep', 'indep'], required=True)
    pl.add_argument('--split', required=True)
    ru = sub.add_parser('run')
    ru.add_argument('--paradigm', choices=['dep', 'indep'], required=True)
    ru.add_argument('--split', required=True)
    for sp in (pl, ru):
        sp.add_argument('--dataset', choices=['seed', 'seediv'], default='seed',
                        help="dataset (feature root / readers / preset family; "
                             "default seed)")
    ru.add_argument('--classifiers', nargs='+', choices=list(lc.ALL_CLASSIFIERS),
                    default=list(CLASSIFIERS),
                    help='DE (DGCNN/GCBNet) and raw-waveform (TSception/'
                         'DeepConvNet) classifiers may be mixed in one run; '
                         'the DE arm default is unchanged')
    ru.add_argument('--clean-domain', choices=['clean', 'clean_rt'],
                    default='clean_rt',
                    help="inert for the DE classifiers (their clean cache is "
                         "the 'clean' condtag).  For the raw-waveform ones: "
                         "'clean_rt' is the grid domain -- same 200->256->200 "
                         "round trip as the noisy/denoised conditions, so the "
                         "round trip's cost is not charged to the denoisers -- "
                         "and 'clean' is the published-comparable anchor.")
    ru.add_argument('--denoisers', nargs='+', default=list(DENOISERS))
    ru.add_argument('--noise-types', nargs='+', default=list(NOISE_TYPES))
    ru.add_argument('--snr', type=float, nargs='+', default=list(SNR_DB))
    ru.add_argument('--only-frozen', action='store_true',
                    help='train only the frozen_clean protocol (smoke/dev)')
    ru.add_argument('--noise-aug-only', action='store_true',
                    help='train only the noise_augmented protocol; use a '
                         'dedicated output root')
    ru.add_argument('--eval-clean', action='store_true',
                    help='only evaluate the clean cell (smoke/dev)')
    ru.add_argument('--gpu', default='0')
    ru.add_argument('--out-root', type=Path, default=None,
                    help='result root (default per-dataset DATASET_ROOT)')
    ru.add_argument('--model-variant', choices=['head', 'paper'], default='head')
    ru.add_argument('--feat-norm', choices=list(lc.NORM_KINDS), default='none',
                    help='shared feature-transform stage fitted on the clean '
                         'TRAIN windows and applied identically to training and '
                         'to every evaluated condition ("none" = the published '
                         'pipeline).  "bandz" removes the broadband DE level the '
                         'artifact shifts, keeping the band pattern.')
    ru.add_argument('--wave-norm',
                    choices=['none', 'train_channel_z', 'window_global_z'],
                    default='none',
                    help='raw-waveform-only normalization. train_channel_z is '
                         'fit on clean training units only; window_global_z is '
                         'computed independently within each input example.')
    ru.add_argument('--epochs', type=int, default=None,
                    help='optional training-epoch override')
    ru.add_argument('--batch-size', type=int, default=None,
                    help='optional batch-size override')
    ru.add_argument('--lr', type=float, default=None,
                    help='optional learning-rate override')
    ru.add_argument('--weight-decay', type=float, default=None,
                    help='optional optimizer weight-decay override')
    ru.add_argument('--deepconv-dropout', type=float, default=None,
                    help='optional DeepConvNet dropout override')
    a = p.parse_args(argv)
    if getattr(a, 'only_frozen', False) and getattr(a, 'noise_aug_only', False):
        p.error('--only-frozen and --noise-aug-only are mutually exclusive')
    # LibEER may change cwd while loading data.  Interpret a relative --out-root
    # at invocation time, then keep the result path absolute for the whole run.
    invocation_cwd = Path.cwd()
    lc.set_dataset(a.dataset)

    if a.cmd == 'plan':
        import contextlib
        geom = geom_for(a.paradigm, a.split)
        with contextlib.redirect_stdout(sys.stderr):   # keep JSON pure stdout
            needs = split_needs(geom, CLASSIFIERS)
        print(json.dumps(needs))
        return

    import torch
    import torch.nn as nn

    (csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet) = \
        lc.load_libeer_modules()[:8]

    geom = geom_for(a.paradigm, a.split)
    paradigm = 'indep' if geom['unit'] == 'subject' else 'dep'
    split_id = {'dep': f'dep_{a.split}', 'indep': f'indep_{a.split}'}[a.paradigm]
    root = a.out_root if a.out_root is not None else DATASET_ROOT[a.dataset]
    if not root.is_absolute():
        root = invocation_cwd / root
    root = root.resolve()
    result_dir = root / a.paradigm / split_id
    result_dir.mkdir(parents=True, exist_ok=True)
    lockf = open(result_dir / '.run.lock', 'a+', encoding='utf-8')
    try:
        fcntl.flock(lockf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f'already running {result_dir}', flush=True)
        return
    mpath = result_dir / 'manifest.json'
    wanted_scope = ('frozen_only' if a.only_frozen else
                    'noise_aug_only' if a.noise_aug_only else 'all')
    if mpath.exists():
        try:
            prev = json.loads(mpath.read_text())
        except json.JSONDecodeError:
            prev = None
        if prev is not None:
            # Skip only when the previous run's SCOPE already covers this one's
            # AND it already trained these classifiers.  A frozen-only manifest
            # is `complete` but does not cover a full run, and skipping on the
            # bare word would leave noise_augmented and the denoiser-aware
            # protocols permanently untrained while the manifest claims
            # otherwise; likewise a complete DE-arm split is not a complete
            # raw-waveform split.
            if (prev.get('status') == 'complete'
                    and scope_covers(prev.get('protocols_run'), wanted_scope)
                    and classifiers_covered(prev, a.classifiers)):
                print(f'skip complete {result_dir}', flush=True)
                return
            # The manifest is rewritten from scratch, never merged (see the
            # `'results': {}` initialiser below), so this run does not *extend*
            # a manifest that holds other classifiers -- it deletes them.
            # Because both arms share one split geometry, `--out-root
            # <the DE-arm root> --classifiers TSception` is an easy and
            # completely destructive typo: it would replace 45 splits of
            # published DGCNN/GCBNet results with TSception alone.  Refuse, so
            # the mistake surfaces here instead of in a diff of the paper tables.
            lost = sorted(set(prev.get('results', {})) - set(a.classifiers))
            if lost:
                raise SystemExit(
                    f'refusing to run: {result_dir}/manifest.json already holds '
                    f'{lost}, which this run would delete (a manifest is written '
                    f'from scratch, never merged).  Give this classifier set a '
                    f'different --out-root.')

    # Canonical 1 s geometry: always the DE clean feature cache.  It is the
    # window grid EVERY arm shares (F2), so unit_nwin -- and through it
    # _variant_assignment -- is classifier-independent and the wave arm gets the
    # same variant units and the same (noise, snr) assignment as the DE arm on
    # this split.  The wave clean scope is loaded separately, per classifier.
    base_trials, base_labels, num_classes, channels, feature_dim = \
        load_clean_scope_trials(geom, kind='de', clean_cond=('clean',))
    units_flat = [_flat_unit(t) for t in base_trials]
    units_label = [_flat_unit(t) for t in base_labels]
    train_u, test_u, val_u = split_tts(geom, units_label)
    unit_nwin = {u: units_flat[u].shape[0] for u in range(len(units_flat))}
    variant = _variant_assignment(
        train_u, unit_nwin, _stable_seed(geom['seed'], 'variant'),
        noise_types=a.noise_types, snr_db=a.snr)
    # shared feature-transform stage (identity for the published 'none').
    # Concatenate then transform, never per unit: make_norm's statistics are
    # fitted once on the train windows and applied to a whole condition array.
    _raw_train = np.concatenate([units_flat[u] for u in train_u], axis=0)
    _de_tf = lc.make_norm(a.feat_norm, _raw_train)
    _de_tf = _de_tf if _de_tf is not None else (lambda X: X)
    # The closure used by _stack is selected separately for each classifier.
    # It starts as the DE transform and is replaced by a train-only waveform
    # transform immediately before a raw classifier is trained/evaluated.
    _tf = _de_tf

    srcs = {'frozen_clean': {u: 'clean' for u in train_u},
            'noise_augmented': {},
            'denoiser_aware': {}}
    for u in train_u:
        srcs['noise_augmented'][u] = \
            (('noisy',) + variant[u]) if u in variant else 'clean'
    for den in a.denoisers:
        srcs['denoiser_aware'][den] = {}
        for u in train_u:
            srcs['denoiser_aware'][den][u] = \
                (('den', den) + variant[u]) if u in variant else 'clean'

    # early missing-cache check (only conds this split consumes; skipped in
    # the pure-clean frozen smoke where no noisy/denoised cache is needed).
    # A raw-waveform classifier in this run needs the mirrored waveform cache in
    # addition to the DE feature cache -- the same records feed both arms, so
    # the needs plan is unchanged and prep --emit-windows materializes both.
    raw_requested = any(c in rb.WAVE_MODELS for c in a.classifiers)
    feature_requested = any(c not in rb.WAVE_MODELS for c in a.classifiers)

    def _lack(cond, sb, t):
        """None if this split's use of (cond,sb,t) is satisfiable, else which
        cache is short.  Reported per cache so the fix is unambiguous."""
        if feature_requested and not lc.feature_exists(cond, geom['s0'], sb, t):
            return 'feature'
        if raw_requested and not lc.window_exists(cond, geom['s0'], sb, t):
            return 'waveform'
        return None

    def _check(cond, sb, t):
        why = _lack(cond, sb, t)
        if why:
            missing.add(f'{why} {lc.condtag(cond)} {sb}_t{t}')

    missing = set()
    if not (a.only_frozen and a.eval_clean):
        if not a.only_frozen:
            for u in train_u:
                if u not in variant:
                    continue
                noise, snr = variant[u]
                for (sb, t) in _unit_trials(u, geom):
                    _check(('noisy', noise, snr), sb, t)
                    if not a.noise_aug_only:
                        for den in a.denoisers:
                            _check(('denoised', den, noise, snr), sb, t)
        for u in test_u:
            for (sb, t) in _unit_trials(u, geom):
                for noise in a.noise_types:
                    for snr in a.snr:
                        _check(('noisy', noise, float(snr)), sb, t)
                        for den in a.denoisers:
                            _check(('denoised', den, noise, float(snr)), sb, t)
    if missing:
        print(f'[artifact] missing {len(missing)} condition cache entries '
              f'(e.g. {sorted(missing)[:4]}); run plan + prep first',
              flush=True)
        return

    manifest = {
        'schema_version': 1,
        'pipeline_revision': PIPELINE_REVISION,
        'dataset': a.dataset,
        'paradigm': a.paradigm,
        'split_id': split_id,
        'seed': geom['seed'],
        'dep_part': geom.get('part'),
        'unit': geom['unit'],
        'classifiers': list(a.classifiers),
        'denoisers': list(a.denoisers),
        'noise_types': list(a.noise_types),
        'snr_levels': [float(v) for v in a.snr],
        'model_variant': a.model_variant,
        'feat_norm': a.feat_norm,
        'wave_norm': a.wave_norm,
        'protocols': {},          # per classifier, see _protocol_record
        'split_meta': {
            'train_units': [int(u) for u in train_u],
            'val_units': [int(u) for u in val_u],
            'test_units': [int(u) for u in test_u],
            'unit_nwin': {int(k): int(v) for k, v in unit_nwin.items()},
            'variant': {str(k): v for k, v in variant.items()},
            'val_pool': 'clean',
        },
        'code_sha256': _code_identity(),
        'protocols_run': wanted_scope,
        'status': 'training',
        'started_at': datetime.now().isoformat(),
        'results': {},
    }

    def _dump():
        tmp = result_dir / 'manifest.json.tmp'
        tmp.write_text(json.dumps(manifest, indent=2))
        os.replace(tmp, mpath)

    _dump()

    _clean_scopes = {}

    def _clean_scope_of(spec):
        """Clean data for one classifier, keyed by (kind, clean cond) so a run
        that mixes --classifiers DGCNN TSception reads each cache once and the
        DE and wave scopes can never be confused (the kind is in the key)."""
        key = (spec['kind'], spec['clean_cond'])
        if key not in _clean_scopes:
            _clean_scopes[key] = load_clean_scope_trials(
                geom, kind=spec['kind'], clean_cond=spec['clean_cond'])
        return _clean_scopes[key]

    def _clf_setup(clf):
        """Registry: one protocol record per classifier.

        kind / pack / window / channel_order are read off the model class, which
        states them as class attributes, so the runner cannot drift from what
        the model actually consumes.  Everything a later reader needs to tell a
        wave cell from a DE cell is in here and goes into the manifest.
        """
        model_cls, reg_cls, lp = rb.build_model(clf, dgcnn, gcbnet)
        raw = clf in rb.WAVE_MODELS
        out_a = rb.build_args(clf, paradigm, lc.libeer_dataset('raw' if raw
                                                              else 'de'),
                              result_dir, seed=geom['seed'])
        if a.epochs is not None:
            out_a.epochs = int(a.epochs)
        if a.batch_size is not None:
            out_a.batch_size = int(a.batch_size)
        if a.lr is not None:
            out_a.lr = float(a.lr)
        spec = dict(
            clf=clf, raw=raw, model_cls=model_cls, reg_cls=reg_cls, lp=lp,
            out_a=out_a,
            kind='raw' if raw else 'de',
            pack=int(getattr(model_cls, 'PACK', 1)),
            window=int(getattr(model_cls, 'WINDOW_SAMPLES', 0)) or None,
            channel_order=str(getattr(model_cls, 'CHANNEL_ORDER', 'identity')),
            # The grid lives in the domain the noisy/denoised conditions are
            # materialized in, so the 200->256->200 round trip's ~2% rms cost is
            # not charged to the denoisers.  --clean-domain clean is the
            # published-comparable anchor; the DE arm has no such choice (its
            # clean features are the 'clean' condtag, which the 0.3-50 Hz
            # bandpass in extract_de_lds already makes round-trip-invariant).
            clean_cond=(a.clean_domain,) if raw else ('clean',),
            wave_norm=(a.wave_norm if raw else 'none'),
            weight_decay=(float(a.weight_decay) if a.weight_decay is not None
                          else float(rb.OPTIM_WD[clf])),
            model_dropout=(
                float(a.deepconv_dropout)
                if clf == 'DeepConvNet' and a.deepconv_dropout is not None
                else (0.25 if clf == 'DeepConvNet'
                      else (0.5 if clf == 'TSception' else None))),
        )
        if raw and a.feat_norm != 'none':
            raise ValueError(
                f'--feat-norm {a.feat_norm} is a DE band-power level transform; '
                f'a raw waveform has no band axis for it to normalize.  Use '
                f'--feat-norm none with {clf}.')
        # Two different lengths, and conflating them is a silent bug: the
        # constructor's second argument is the PER-WINDOW length (the model
        # multiplies by PACK itself, and guards it), while the tensor handed to
        # the model has a time axis PACK times longer.  They coincide for the DE
        # arm and for TSception; only DeepConvNet separates them.
        spec['build_dim'] = spec['window'] if raw else feature_dim
        spec['input_dim'] = spec['window'] * spec['pack'] if raw else feature_dim
        return spec

    def _assert_same_units(spec, scope):
        """F2 at runtime, on the data this split actually reads: the wave cache
        must hold the same number of windows per unit, and label them the same,
        as the DE cache.  unit_nwin (and hence the variant assignment) is
        DE-derived, so a wave cache that drifted -- a different resample, a
        different window convention -- would silently hand the two arms
        different (noise, snr) cells while every number still looked plausible.
        """
        if spec['kind'] == 'de':
            return
        trials, labels = scope[0], scope[1]
        for u in range(len(trials)):
            assert len(trials[u]) == len(base_trials[u]), (u, len(trials[u]))
            flat = _flat_unit(trials[u])
            assert flat.shape[0] == units_flat[u].shape[0], \
                (u, flat.shape, units_flat[u].shape)
            assert flat.shape[1] == channels, (u, flat.shape, channels)
            assert np.array_equal(_flat_unit(labels[u]), units_label[u]), u

    def _unit_ready(u, cond, spec, scope):
        """Model-ready (n_sample,62,F) of unit u under cond: windows packed
        within each trial when spec['pack'] > 1, then the unit's trials end to
        end.  Packing lives here, not in the clean scope, so the UNPACKED 1 s
        arrays that define unit_nwin stay untouched."""
        trials = _unit_trials_of(u, cond, geom, spec, scope)
        if spec['pack'] > 1:
            trials = [lc.pack_windows(w, spec['pack']) for w in trials]
        return _flat_unit(trials)

    def _unit_labels_ready(u, spec):
        """Unit labels in the same sample order as _unit_ready.  Sampled per
        trial, never with a global stride: see lc.pack_labels."""
        lab = base_labels[u]
        if spec['pack'] > 1:
            lab = [lc.pack_labels(y, spec['pack']) for y in lab]
        return _flat_unit(lab)

    def _stack(units, cond, spec, scope):
        """(n_sample,62,F) over units -- concatenate first, transform after."""
        return _stack_srcs(units, {u: cond for u in units}, spec, scope)

    def _stack_srcs(units, src, spec, scope):
        """Same, but each unit contributes its own condition (the augmented and
        denoiser-aware protocols mix clean windows with noisy/denoised ones)."""
        return _tf(np.concatenate(
            [_unit_ready(u, src[u], spec, scope) for u in units], axis=0))

    def _wave_transform(spec, scope):
        """Build a no-leakage waveform transform from the clean train split."""
        kind = spec['wave_norm']
        if kind == 'none':
            return lambda X: np.asarray(X, dtype=np.float32)
        eps = np.float32(1e-6)
        if kind == 'window_global_z':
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
        if kind == 'train_channel_z':
            train = np.concatenate(
                [_unit_ready(u, 'clean', spec, scope) for u in train_u], axis=0)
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
        raise ValueError(kind)

    def _train_round(spec, scope, train_windows, ckpt_dir):
        """Exactly run_clean_anchor's round body (setup_seed -> model ->
        TensorDatasets -> per-classifier optimizer -> training.train).  For a DE
        classifier frozen_clean@clean on clean windows therefore reproduces this
        split's anchor number bit-for-bit; for a wave classifier it is the same
        body with the wave input, optimizer and (absent) regularizer."""
        out_a = spec['out_a']
        # `_stack` / `_stack_srcs` already applies the transform after
        # concatenation.  Applying it again here makes the training domain
        # differ from validation/test for non-idempotent transforms (notably
        # clean-train z-score), and silently changes the declared protocol.
        # Keep exactly one transform on every split.
        val_windows = _stack(val_u, 'clean', spec, scope)
        clean_test_windows = _stack(test_u, 'clean', spec, scope)
        val_labels = np.concatenate([_unit_labels_ready(u, spec)
                                     for u in val_u], axis=0)
        test_labels = np.concatenate([_unit_labels_ready(u, spec)
                                      for u in test_u], axis=0)
        train_labels = np.concatenate([_unit_labels_ready(u, spec)
                                       for u in train_u], axis=0)
        # setup_seed immediately before construction: DeepConvNet's
        # calculateOutSize runs one dummy forward and consumes global torch RNG,
        # so construction is part of the seeded sequence.  It consumes the same
        # amount every time, which is what makes the DeepConvNet numbers
        # reproducible -- do not "optimize away" that dummy forward.
        uu.setup_seed(geom['seed'])
        model_kwargs = {}
        if spec['clf'] == 'DeepConvNet':
            model_kwargs['dropoutP'] = spec['model_dropout']
        model = spec['model_cls'](
            channels, spec['build_dim'], num_classes, **model_kwargs)
        assert train_windows.shape[2] == spec['input_dim'], \
            (train_windows.shape, spec['input_dim'])
        loss_func, lp = rb.make_loss(model, spec['clf'], spec['reg_cls'],
                                     device, spec['lp'])
        ds_train = torch.utils.data.TensorDataset(
            torch.Tensor(train_windows), torch.Tensor(train_labels))
        ds_val = torch.utils.data.TensorDataset(
            torch.Tensor(val_windows), torch.Tensor(val_labels))
        ds_test = torch.utils.data.TensorDataset(
            torch.Tensor(clean_test_windows), torch.Tensor(test_labels))
        if a.weight_decay is None:
            optimizer = rb.make_optimizer(model, spec['clf'], out_a.lr)
        else:
            import torch.optim as optim
            opt_cls = (optim.Adam if rb.OPTIM[spec['clf']] == 'adam'
                       else optim.AdamW)
            optimizer = opt_cls(
                model.parameters(), lr=out_a.lr,
                weight_decay=spec['weight_decay'],
                eps=rb.OPTIM_EPS[spec['clf']])
        criterion = nn.CrossEntropyLoss()
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        metric = training.train(
            model=model, dataset_train=ds_train, dataset_val=ds_val,
            dataset_test=ds_test, device=device, output_dir=ckpt_dir,
            metrics=out_a.metrics, metric_choose=out_a.metric_choose,
            optimizer=optimizer, batch_size=out_a.batch_size,
            epochs=out_a.epochs, criterion=criterion, loss_func=loss_func,
            loss_param=lp)
        return model, dict(metric), loss_func, lp

    def _eval_cond(model, spec, scope, loss_func, lp, cond):
        w = _stack(test_u, cond, spec, scope)
        labels = np.concatenate([_unit_labels_ready(u, spec)
                                 for u in test_u], axis=0)
        loader = _make_eval_loader(w, labels, spec['out_a'].batch_size)
        # evaluate applies loss_func(loss_param): pass the applied form exactly
        # like training.train receives it.
        return dict(training.evaluate(model, loader, device,
                                      spec['out_a'].metrics,
                                      nn.CrossEntropyLoss(), loss_func, lp))

    def _cond_cell_noisy_den(model, spec, scope, loss_func, lp):
        """noisy_{n}_{s} + den_{d}_{n}_{s} cells (frozen_clean / aug)."""
        cell = {}
        for noise in a.noise_types:
            for snr in a.snr:
                cell[f'noisy_{noise}_{snr:+.0f}dB'] = _eval_cond(
                    model, spec, scope, loss_func, lp,
                    ('noisy', noise, float(snr)))
        for den in a.denoisers:
            for noise in a.noise_types:
                for snr in a.snr:
                    cell[f'den_{den}_{noise}_{snr:+.0f}dB'] = _eval_cond(
                        model, spec, scope, loss_func, lp,
                        ('den', den, noise, float(snr)))
        return cell

    def _cond_cell_den(model, spec, scope, loss_func, lp, den):
        """den_{d}_{n}_{s} cells of one denoiser (denoiser_aware[d])."""
        cell = {}
        for noise in a.noise_types:
            for snr in a.snr:
                cell[f'den_{den}_{noise}_{snr:+.0f}dB'] = _eval_cond(
                    model, spec, scope, loss_func, lp,
                    ('den', den, noise, float(snr)))
        return cell

    device = torch.device(f'cuda:{a.gpu}')
    for clf in a.classifiers:
        spec = _clf_setup(clf)
        out_a = spec['out_a']
        scope = _clean_scope_of(spec)
        _assert_same_units(spec, scope)
        _tf = (_wave_transform(spec, scope) if spec['raw'] else _de_tf)
        manifest['protocols'][clf] = _protocol_record(spec)
        res = manifest['results'][clf] = {}
        clean_tr = _stack(train_u, 'clean', spec, scope)
        # ---- frozen_clean ----
        if not a.noise_aug_only:
            model, metric, loss_func, lp = _train_round(
                spec, scope, clean_tr,
                result_dir / '_ckpt' / clf / 'frozen_clean')
            cell = {'clean': metric}
            if not a.eval_clean:
                cell.update(_cond_cell_noisy_den(model, spec, scope,
                                                 loss_func, lp))
            res['frozen_clean'] = cell
            _dump()
            del model
            torch.cuda.empty_cache()
        if not a.only_frozen:
            # ---- noise_augmented ----
            aug_tr = _stack_srcs(train_u, srcs['noise_augmented'], spec,
                                 scope)
            model, metric, loss_func, lp = _train_round(
                spec, scope, aug_tr,
                result_dir / '_ckpt' / clf / 'noise_augmented')
            cell = {'clean': metric}
            if not a.eval_clean:
                cell.update(_cond_cell_noisy_den(model, spec, scope,
                                                 loss_func, lp))
            res['noise_augmented'] = cell
            _dump()
            del model, aug_tr
            torch.cuda.empty_cache()
            # ---- denoiser_aware (per denoiser) ----
            if not a.noise_aug_only:
                for den in a.denoisers:
                    da_tr = _stack_srcs(train_u, srcs['denoiser_aware'][den], spec,
                                        scope)
                    model, metric, loss_func, lp = _train_round(
                        spec, scope, da_tr,
                        result_dir / '_ckpt' / clf / f'denoiser_aware_{den}')
                    cell = {'clean': metric}
                    if not a.eval_clean:
                        cell.update(_cond_cell_den(model, spec, scope,
                                                   loss_func, lp, den))
                    res[f'denoiser_aware_{den}'] = cell
                    _dump()
                    del model, da_tr
                    torch.cuda.empty_cache()

    manifest['status'] = 'complete'
    manifest['finished_at'] = datetime.now().isoformat()
    _dump()
    print(f'[artifact] complete {result_dir}', flush=True)


if __name__ == '__main__':
    main()
