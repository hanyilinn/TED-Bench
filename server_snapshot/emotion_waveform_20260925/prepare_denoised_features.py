#!/usr/bin/env python3
"""Prepare trial-level DE-LDS features for the SEED emotion denoising grid.

Uniform LibEER recompute domain (see libeer_common docstring).  A feature is a
``(n_win, 62, 5)`` float32 DE-LDS array cached per
(session, subject, trial, condition).  clean / raw-noisy / denoised all go
through the same raw->DE-LDS extractor so protocol mixing never crosses a
feature-domain boundary.

Conditions
----------
  --kind clean     : raw@200 -> extractor                       (CPU only)
  --kind noisy     : raw@200 ->256-> inject ->200-> extractor   (CPU only)
  --kind denoised  : raw@200 ->256-> inject -> denoise ->200-> extractor
                     (GPU; set CUDA_VISIBLE_DEVICES before launching)

Denoisers / noise / snr mirror the MI benchmark (denoisers/checkpoints,
utils/noise_injector_v2.py NoiseInjectorV2 sfreq=256, denoise_overlap_add at
256 Hz, window 512 hop 256).  Every trial-condition has a fixed deterministic
seed (hash of trial + condition) so re-runs are idempotent.

Waveform cache (--emit-windows)
-------------------------------
The DE-LDS extractor compresses each 1 s window into 62x5 log band powers, so a
denoiser's effect on the *waveform* is mostly invisible to it.  The waveform
classifiers (TSception / DeepConvNet) read the raw 62x200 uV window instead, so
with --emit-windows every condition also writes its 200 Hz waveform to
``WINDOW_ROOT`` (emotion_waveforms_v1[_seediv], see libeer_common).

The waveform is the SAME array the feature was extracted from, computed once in
this function and handed to both consumers, so feature and waveform can never
drift apart.  Window boundaries match by construction: raw_windows slices at
L//200 and extract_de_lds slices at L//200, and every trial is a whole number of
1 s windows.

Two clean conditions, and why:

  clean     -- untouched raw uV, float32.  This is the published-comparable
               anchor, and it is bit-identical to what the runtime path feeds
               the model: LibEER's readers hand out float64, the runner wraps
               them in ``torch.Tensor(...)``, and that legacy constructor uses
               the DEFAULT dtype (float32) rather than the array's -- which is
               the same float32 cast this cache stores at materialisation.
  clean_rt  -- the same trial after the 200->256->200 resample round trip that
               noisy / denoised take, float16.  This is the domain the grid
               trains and evaluates in.

The round trip is NOT the identity on raw (measured 1.95% rms relative error,
concentrated in blink transients).  The DE arm never sees it because
extract_de_lds bandpasses 0.3-50 Hz afterwards, but a decoder reading the
waveform has no such layer -- so training on plain `clean` and evaluating on
`denoised` would charge a denoiser-independent 1.95% domain shift to the
denoisers.  clean_rt exists to keep that out of the deltas; clean exists so the
published numbers stay checkable.  clean_rt has NO DE feature counterpart:
nothing in the DE arm can consume it (the bandpass removes the difference) and
an unused feature cache would read like a protocol option that isn't one.

Usage
-----
  python3 prepare_denoised_features.py --kind clean
  CUDA_VISIBLE_DEVICES=1 python3 prepare_denoised_features.py \
      --kind denoised --denoisers EEGDnet ResCNN ...
  python3 prepare_denoised_features.py --kind clean --emit-windows
"""
from __future__ import annotations

import argparse
import hashlib
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import libeer_common as lc

# Project root on sys.path so the MI utilities (utils/, denoisers/) import.
import sys
if str(lc.PROJECT) not in sys.path:
    sys.path.insert(0, str(lc.PROJECT))

MODS = None                      # set in _init_worker (per process)
INJECTOR = None
TASK = 'seed_emotion'
DENOISE_BS = 16
INJECT_BASE_SEED = 20240904

# --emit-windows / --window-dtype.  Module globals rather than parameters
# because the pool uses the 'fork' start method: whatever the parent sets before
# creating the pool is inherited by every worker, and threading two more
# arguments through five worker functions would be noise.
EMIT_WINDOWS = False
WINDOW_DTYPE = lc.WINDOW_DTYPE

# clean is the published-comparable anchor, so it is always float32 -- bit-exact
# against read_seed_raw.  Everything else in the grid (noisy, denoised,
# clean_rt) shares WINDOW_DTYPE so no grid-domain condition is privileged.
CLEAN_F32 = True


def _pending(cond, session0: int, subject0: int, trial0: int,
             has_feature: bool = True) -> bool:
    """True when this trial-condition still needs work.

    Both caches are consulted.  Guarding on ``feature_exists`` alone is a silent
    no-op trap: it is tested BEFORE any work happens, so a rerun with
    --emit-windows whose features are already cached would write ZERO waveform
    files and report success.  ``has_feature=False`` marks the one condition
    that exists only as a waveform (clean_rt).
    """
    if has_feature and not lc.feature_exists(cond, session0, subject0, trial0):
        return True
    return EMIT_WINDOWS and not lc.window_exists(cond, session0, subject0,
                                                 trial0)


def _window_dtype_for(cond) -> str:
    return 'float32' if (CLEAN_F32 and cond[0] == 'clean') else WINDOW_DTYPE


def _emit_wave(wave200: np.ndarray, cond, session0: int, subject0: int,
               trial0: int):
    """Cache the 200 Hz waveform for one trial-condition.

    Window boundaries are the same L//200 slices extract_de_lds takes, on the
    SAME array handed to both, so the waveform cache and the DE cache hold the
    same number of windows for every trial by construction.  extract_de_lds
    asserts M % 200 == 0; the mirror-image assert here keeps a ragged tail from
    silently dropping up to 199 samples out of the waveform cache alone.
    """
    assert wave200.shape[-1] % 200 == 0, wave200.shape
    lc.save_window(lc.raw_windows(wave200), cond, session0, subject0, trial0,
                   dtype=_window_dtype_for(cond))


def _load_global(device=None):
    global MODS, INJECTOR
    if MODS is None:
        MODS = lc.load_libeer_modules()
        _, dmod, *_ = MODS
        _ = dmod
    if device is not None and INJECTOR is None:
        from utils.noise_injector_v2 import NoiseInjectorV2
        if os.environ.get('EMOTION_CHANNEL_NAMES'):
            # Audit hook (S1 anatomy probe): build the artifact spatial model
            # from real SEED electrode names instead of the index-circle
            # fallback.  Combined with EMOTION_FEATURE_ROOT this leaves the
            # published grid untouched.
            from tasks.seed_emotion.loader import CHANNEL_NAMES
            INJECTOR = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED,
                                       channel_names=list(CHANNEL_NAMES))
        else:
            INJECTOR = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED)


def _trial_seed(session0: int, subject0: int, trial0: int,
                cond: tuple) -> int:
    raw = f'emotion_v1/{session0}/{subject0}/{trial0}/{condtag(cond)}'
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def condtag(cond) -> str:
    return lc.condtag(cond)


def _noisy256(raw256, session0, subject0, trial0, noise, snr):
    """Additive noisy 256 Hz trial for one condition (deterministic seed)."""
    seed = _trial_seed(session0, subject0, trial0, ('noisy', noise, snr))
    # 0 dB field then rescale, matching the MI runner exactly.
    field = INJECTOR.inject_dB(raw256[None], noise, snr_db=[0.0],
                               seed=seed)['noise'][0]
    scale = 10.0 ** (-0.05 * float(snr))
    return raw256 + field * scale


def _noisy_feature(raw256, session0, subject0, trial0, noise, snr):
    """Noisy 256 Hz trial -> resample back to 200 -> feature."""
    from scipy.signal import resample_poly
    noisy = _noisy256(raw256, session0, subject0, trial0, noise, snr)
    noisy200 = resample_poly(noisy, 25, 32, axis=-1)
    assert noisy200.shape[-1] == raw256.shape[-1] * 25 // 32, noisy200.shape
    return noisy200


def _clean_file(session0: int, subject0: int) -> int:
    """Compute + cache the clean features / waveforms of one file.

    Emits the clean feature, plus (with --emit-windows) BOTH clean waveform
    conditions: `clean` untouched, and `clean_rt` after the round trip the noisy
    / denoised conditions take.  See the module docstring for why there are two.
    """
    _, dmod, *_ = MODS
    pre = MODS[-1]
    trials = lc.read_subject_trials(session0, subject0, dmod)
    n = 0
    for t, raw in enumerate(trials):
        cond = ('clean',)
        if _pending(cond, session0, subject0, t):
            need_feat = not lc.feature_exists(cond, session0, subject0, t)
            if need_feat:
                feat = lc.extract_de_lds(raw, pre)
                assert feat.shape[0] == raw.shape[1] // 200
                lc.save_feature(feat, cond, session0, subject0, t)
            # The waveform is the same array the feature came from, so the two
            # caches cannot drift apart.
            if EMIT_WINDOWS:
                _emit_wave(raw, cond, session0, subject0, t)
            n += 1
        rt_cond = ('clean_rt',)
        if _pending(rt_cond, session0, subject0, t, has_feature=False):
            _emit_wave(lc.resample_to_200(lc.resample_to_256(raw)),
                       rt_cond, session0, subject0, t)
            n += 1
    return n


def _noisy_file(session0: int, subject0: int, noise_types, snr_db) -> int:
    """Compute + cache noisy features of one file across requested conds."""
    _load_global()
    _, dmod, *_ = MODS
    pre = MODS[-1]
    trials = lc.read_subject_trials(session0, subject0, dmod)
    n = 0
    for t, raw in enumerate(trials):
        raw256 = lc.resample_to_256(raw)
        for noise in noise_types:
            for snr in snr_db:
                cond = ('noisy', noise, float(snr))
                need_feat = not lc.feature_exists(cond, session0, subject0, t)
                need_wave = (EMIT_WINDOWS
                             and not lc.window_exists(cond, session0, subject0, t))
                if not (need_feat or need_wave):
                    continue
                noisy200 = _noisy_feature(raw256, session0, subject0, t,
                                          noise, snr)
                if need_feat:
                    feat = lc.extract_de_lds(noisy200, pre)
                    assert feat.shape[0] == raw.shape[1] // 200
                    lc.save_feature(feat, cond, session0, subject0, t)
                if need_wave:
                    _emit_wave(noisy200, cond, session0, subject0, t)
                n += 1
    return n


def _denoised_file(denoiser: str, session0: int, subject0: int,
                   noise_types, snr_db, device) -> int:
    """Denoise + cache features for one (denoiser, session, subject)."""
    _load_global(device)
    _, dmod, *_ = MODS
    pre = MODS[-1]
    from utils.denoising_windows import denoise_overlap_add
    trials = lc.read_subject_trials(session0, subject0, dmod)
    n = 0
    for t, raw in enumerate(trials):
        raw256 = lc.resample_to_256(raw)
        for noise in noise_types:
            for snr in snr_db:
                cond = ('denoised', denoiser, noise, float(snr))
                # Both caches are checked before the denoiser runs: GPU denoising
                # is the expensive step here, so a missing waveform alone must
                # not be paid for by re-denoising.
                need_feat = not lc.feature_exists(cond, session0, subject0, t)
                need_wave = (EMIT_WINDOWS
                             and not lc.window_exists(cond, session0, subject0, t))
                if not (need_feat or need_wave):
                    continue
                noisy256 = _noisy256(raw256, session0, subject0, t,
                                     noise, snr)
                denoised = denoise_overlap_add(
                    noisy256[None], denoiser, noise, TASK, False, device,
                    trial_batch_size=DENOISE_BS)[0]
                denoised200 = lc.resample_to_200(denoised)
                assert denoised200.shape[-1] == raw.shape[1], \
                    (denoised200.shape, raw.shape)
                if need_feat:
                    feat = lc.extract_de_lds(denoised200, pre)
                    assert feat.shape[0] == raw.shape[1] // 200
                    lc.save_feature(feat, cond, session0, subject0, t)
                if need_wave:
                    _emit_wave(denoised200, cond, session0, subject0, t)
                n += 1
                from denoisers.inference import clear_cache
                clear_cache()
    return n


def _noisy_targets_file(session0: int, subject0: int, conds, workers_pre) -> int:
    """Compute + cache a targeted subset of noisy conditions for one file.

    ``conds`` = iterable of (trial0, noise, snr).  Raw trials are read once.
    """
    _load_global()
    _, dmod, *_ = MODS
    pre = MODS[-1]
    trials = lc.read_subject_trials(session0, subject0, dmod)
    n = 0
    by_trial = {}
    for (t, noise, snr) in conds:
        by_trial.setdefault(t, []).append((noise, snr))
    for t, cs in by_trial.items():
        raw256 = lc.resample_to_256(trials[t])
        for noise, snr in cs:
            cond = ('noisy', noise, float(snr))
            need_feat = not lc.feature_exists(cond, session0, subject0, t)
            need_wave = (EMIT_WINDOWS
                         and not lc.window_exists(cond, session0, subject0, t))
            if not (need_feat or need_wave):
                continue
            noisy200 = _noisy_feature(raw256, session0, subject0, t, noise, snr)
            if need_feat:
                feat = lc.extract_de_lds(noisy200, pre)
                lc.save_feature(feat, cond, session0, subject0, t)
            if need_wave:
                _emit_wave(noisy200, cond, session0, subject0, t)
            n += 1
    return n


def _denoised_targets_file(den: str, session0: int, subject0: int, conds,
                           device) -> int:
    """Compute + cache a targeted subset of denoised conditions for one file.

    ``conds`` = iterable of (trial0, noise, snr).  Raw trials read once; every
    (trial, noise, snr) is denoised independently at 256 Hz (own noise seed).
    """
    _load_global(device)
    _, dmod, *_ = MODS
    pre = MODS[-1]
    from utils.denoising_windows import denoise_overlap_add
    trials = lc.read_subject_trials(session0, subject0, dmod)
    n = 0
    by_trial = {}
    for (t, noise, snr) in conds:
        by_trial.setdefault(t, []).append((noise, snr))
    for t, cs in by_trial.items():
        raw256 = lc.resample_to_256(trials[t])
        for noise, snr in cs:
            cond = ('denoised', den, noise, float(snr))
            need_feat = not lc.feature_exists(cond, session0, subject0, t)
            need_wave = (EMIT_WINDOWS
                         and not lc.window_exists(cond, session0, subject0, t))
            if not (need_feat or need_wave):
                continue
            noisy256 = _noisy256(raw256, session0, subject0, t, noise, snr)
            denoised = denoise_overlap_add(
                noisy256[None], den, noise, TASK, False, device,
                trial_batch_size=DENOISE_BS)[0]
            denoised200 = lc.resample_to_200(denoised)
            assert denoised200.shape[-1] == trials[t].shape[1], \
                (denoised200.shape, trials[t].shape)
            if need_feat:
                feat = lc.extract_de_lds(denoised200, pre)
                lc.save_feature(feat, cond, session0, subject0, t)
            if need_wave:
                _emit_wave(denoised200, cond, session0, subject0, t)
            n += 1
            from denoisers.inference import clear_cache
            clear_cache()
    return n


def run_needs(records: list[dict], workers: int, device):
    """Precompute a targeted list of trial-conditions (see run_artifact_split
    'plan' output).  Records: {kind: noisy|denoised, denoiser?, session0,
    subject0, trial0, noise, snr}."""
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    if EMIT_WINDOWS:
        lc.WINDOW_ROOT.mkdir(parents=True, exist_ok=True)
    # group by worker task
    jobs = {}                       # (kind,'den'?,s0,sb) -> list[(t,n,snr)]
    for r in records:
        if r['kind'] == 'denoised':
            key = ('denoised', r['denoiser'], r['session0'], r['subject0'])
        else:
            key = ('noisy', None, r['session0'], r['subject0'])
        jobs.setdefault(key, []).append(
            (r['trial0'], r['noise'], float(r['snr'])))
    job_keys = list(jobs)
    print(f'[prep] needs: {len(records)} conds -> {len(job_keys)} file-groups '
          f'workers={workers} device={device}', flush=True)
    _log_config('needs')
    _load_global(None)
    done = 0
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_worker,
                             initargs=(device,),
                             mp_context=__import__('multiprocessing').get_context('fork')) as ex:
        futs = {}
        for key in job_keys:
            if key[0] == 'denoised':
                _, den, s, sb = key
                f = ex.submit(_denoised_targets_file, den, s, sb,
                              list(jobs[key]), device)
            else:
                _, _, s, sb = key
                f = ex.submit(_noisy_targets_file, s, sb, list(jobs[key]), None)
            futs[f] = key
        for f in __import__('concurrent').futures.as_completed(futs):
            key = futs[f]
            try:
                n = f.result()
                done += 1
                print(f'[prep] done {done}/{len(job_keys)} '
                      f'{"-".join(map(str, key))} added={n}', flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f'[prep] FAILED {"-".join(map(str, key))}: {exc!r}', flush=True)
                raise
    lc.write_manifest()
    if EMIT_WINDOWS:
        lc.write_window_manifest()
    print(f'[prep] FINISHED needs groups={len(job_keys)}', flush=True)


def _init_worker(device):
    # 'fork' start method: modules imported in the parent are inherited, but
    # re-import per worker keeps things robust.
    _load_global(device)


def _log_config(kind, **extra):
    bits = [f'{k}={v}' for k, v in extra.items()]
    print(f'[prep] kind={kind} emit_windows={EMIT_WINDOWS} '
          f'window_dtype={WINDOW_DTYPE if EMIT_WINDOWS else "-"} '
          f'window_root={lc.WINDOW_ROOT if EMIT_WINDOWS else "-"} '
          + ' '.join(bits), flush=True)


def run(kind, denoisers, noise_types, snr_db, sessions, subjects,
        workers, device):
    if EMIT_WINDOWS:
        lc.WINDOW_ROOT.mkdir(parents=True, exist_ok=True)
    lc.FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
    jobs = []
    if kind == 'clean':
        for s in sessions:
            for sb in subjects:
                jobs.append(('clean', s, sb))
    elif kind == 'noisy':
        for s in sessions:
            for sb in subjects:
                jobs.append(('noisy', s, sb))
    elif kind == 'denoised':
        for den in denoisers:
            for s in sessions:
                for sb in subjects:
                    jobs.append(('denoised', den, s, sb))
    else:
        raise ValueError(kind)

    _log_config(kind, jobs=len(jobs), workers=workers, device=device,
                denoisers=denoisers, noise=noise_types, snr=snr_db)
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
    os.environ.setdefault('MKL_NUM_THREADS', '2')
    _load_global(None)            # LibEER modules once in parent; fork shares
    parent_device = device if kind in ('noisy', 'denoised') else None

    done = 0
    with ProcessPoolExecutor(max_workers=workers,
                             initializer=_init_worker,
                             initargs=(parent_device,),
                             mp_context=__import__('multiprocessing').get_context('fork')) as ex:
        futs = {}
        for job in jobs:
            if job[0] == 'clean':
                f = ex.submit(_clean_file, job[1], job[2])
            elif job[0] == 'noisy':
                f = ex.submit(_noisy_file, job[1], job[2],
                              list(noise_types), list(snr_db))
            else:
                f = ex.submit(_denoised_file, job[1], job[2], job[3],
                              list(noise_types), list(snr_db), device)
            futs[f] = job
        for f in __import__('concurrent').futures.as_completed(futs):
            job = futs[f]
            try:
                n = f.result()
                done += 1
                print(f'[prep] done {done}/{len(jobs)} '
                      f'job={"-".join(map(str, job))} added={n}', flush=True)
            except Exception as exc:  # noqa: BLE001
                print(f'[prep] FAILED job={job}: {exc!r}', flush=True)
                raise
    lc.write_manifest()
    if EMIT_WINDOWS:
        lc.write_window_manifest()
    print(f'[prep] FINISHED kind={kind} jobs={len(jobs)}', flush=True)


def main():
    global EMIT_WINDOWS, WINDOW_DTYPE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=['seed', 'seediv'], default='seed',
                   help='dataset (feature root / raw reader); default seed')
    p.add_argument('--kind', choices=['clean', 'noisy', 'denoised'],
                   help='required unless --needs is given')
    p.add_argument('--denoisers', nargs='+', default=list(lc.DENOISERS))
    p.add_argument('--noise-types', nargs='+', default=list(lc.NOISE_TYPES))
    p.add_argument('--snr', type=float, nargs='+', default=list(lc.SNR_DB))
    p.add_argument('--sessions', type=int, nargs='+', default=list(range(3)))
    p.add_argument('--subjects', type=int, nargs='+', default=list(range(15)))
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--device', default='cuda:0',
                   help='denoise device (overridden by CUDA_VISIBLE_DEVICES)')
    p.add_argument('--emit-windows', action='store_true',
                   help='also cache the 200 Hz raw waveform of every condition '
                        '(emotion_waveforms_v1*, for TSception/DeepConvNet). '
                        'Off by default so the published DE caches are '
                        'byte-for-byte unchanged by a rerun.  --kind clean also '
                        'emits clean_rt and clean, in that order of importance.')
    p.add_argument('--window-dtype', default=lc.WINDOW_DTYPE,
                   choices=['float32'],
                   help='all waveform classifier inputs are float32: clean, '
                        'clean_rt, noisy, and denoised. Existing float16 cache '
                        'files are legacy and must not be reused; select a fresh '
                        'root with EMOTION_WINDOW_ROOT.')
    p.add_argument('--needs', default=None,
                   help='JSON list of targeted trial-conditions to precompute '
                        '(see run_artifact_split.py "plan"); --kind is ignored')
    a = p.parse_args()
    EMIT_WINDOWS = bool(a.emit_windows)
    WINDOW_DTYPE = a.window_dtype
    # set_dataset resolves WINDOW_ROOT (and the EMOTION_WINDOW_ROOT override)
    # BEFORE the process pool is created, so the forked workers see the same
    # root the parent logged.
    lc.set_dataset(a.dataset)
    if EMIT_WINDOWS and a.window_dtype != lc.WINDOW_DTYPE:
        print(f'[prep] NOTE window dtype {a.window_dtype} (libeer_common '
              f'default is {lc.WINDOW_DTYPE}); existing files are not rewritten '
              f'-- use EMOTION_WINDOW_ROOT for an audit pass', flush=True)
    if a.needs:
        import json
        records = json.loads(Path(a.needs).read_text())
        run_needs(records, a.workers, a.device)
        return
    if a.kind is None:
        p.error('--kind is required unless --needs is given')
    run(a.kind, a.denoisers, a.noise_types, a.snr,
        a.sessions, a.subjects, a.workers, a.device)


if __name__ == '__main__':
    main()
