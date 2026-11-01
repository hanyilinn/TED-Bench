#!/usr/bin/env python3
"""Shared infrastructure for the SEED emotion denoising benchmark (Task 1).

Uniform LibEER recompute domain
-------------------------------
Every trial -- clean, raw-noisy or denoised -- is turned into ``(n_win, 62, 5)``
DE-LDS features by the *same* LibEER extractor, so mixing conditions inside one
classifier (noise_augmented / denoiser_aware) never crosses a feature-domain
boundary:

    clean:    raw@200 (uV)              -> drop first sample -> bandpass 0.3-50 Hz
              (butter N=5 filtfilt) -> de_extraction (per-band butter N=3)
              -> lds (Kalman)                => (n_win, 62, 5)
    noisy:    raw@200 -> resample_poly 200->256 -> NoiseInjectorV2@256 adds
              noise_field*10^(-0.05*snr) -> resample_poly 256->200 -> extractor
    denoised: raw@200 -> 256 -> inject -> denoise_overlap_add(den, noise_type)
              at 256 -> 200 -> extractor

SEED Preprocessed_EEG trials all have length == 1 (mod 200); LibEER raw readers
drop the first sample so every trial is a whole number of 1 s windows and the
resample_poly round trip 200->256->200 is sample-exact (zero drift).  Features
for clean / raw-noisy / denoised of the *same* trial therefore always have the
same window count.

Trial-level feature cache
-------------------------
Features are cached to ``FEATURE_ROOT/{condtag}/{session}_{subject}_t{trial}.npy``
as ``float32`` ``(n_win, 62, 5)`` arrays.  dep 45 parts and indep 3 subject
splits share the same trial pool, so a feature is computed exactly once.

The cached arrays are bit-identical to what ``run_baseline.py --dataset
seed_raw`` produces internally (same reader, same two-stage extractor), which is
what the grid's ``frozen_clean@clean == recompute-clean-anchor`` check relies on.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
LIBEER = PROJECT / 'github_reference/LibEER/LibEER'
SEED_RAW_DIR = Path('/data2/ch/emotion/data/SEED_EEG/Preprocessed_EEG')
SEED_LABEL_MAT = SEED_RAW_DIR / 'label.mat'
SEEDIV_RAW_DIR = Path('/data2/zjp0212/SEED_IV/eeg_raw_data')

# Benchmark grid dimensions (mirror the MI v2 five-denoiser benchmark).
NOISE_TYPES = ('EOG', 'EMG', 'ECG', 'motion')
SNR_DB = (-5.0, 0.0, 5.0)
DENOISERS = ('EEGDnet', 'EEGIFNet', 'SimpleCNN', 'ResCNN', 'CT_DCENet')
# DGCNN / GCBNet both get the same treatment per split; they are the classifiers.
#
# Do NOT add to this tuple.  It is the default of run_artifact_split's
# --classifiers and the argument roll_dep_grid.py / run_indep_seeds.py /
# run_seediv_pipeline.py / gen_dep_union.py pass explicitly, so changing it
# would silently change what every existing published command runs.
CLASSIFIERS = ('DGCNN', 'GCBNet')
# The raw-waveform classifiers (see emotion_libeer/wave_models/).  They read a
# different cache root and a different per-sample shape, so they are a separate
# family rather than an extension of the one above.
WAVE_CLASSIFIERS = ('TSception', 'DeepConvNet')
ALL_CLASSIFIERS = CLASSIFIERS + WAVE_CLASSIFIERS

# --- dataset switch -----------------------------------------------------
# The same runner/prep/analyze code drives SEED (3 classes, 15 trials /
# subject file) and SEED-IV (4 classes, 24 trials / subject file).  A process
# pins one dataset at startup with set_dataset(); every function that touches
# the raw reader, the per-file label vector, the feature cache root or the
# LibEER hyper-parameter preset family below reads the pinned dataset.
# Feature cache roots are distinct (SEED-IV trial indices go 0..23 and would
# collide with SEED 0..14 under a shared root).  Default = 'seed'.
DS = 'seed'
FEATURE_ROOT = PROJECT / 'emotion_features_v1'
# Parallel root for the raw-waveform cache the wave classifiers read.  Same
# condtag vocabulary and same s_sb_t naming as FEATURE_ROOT, one array per
# (trial, condition), so the two caches can be audited side by side.  Distinct
# root: nothing here ever writes into emotion_features_v1/.
WINDOW_ROOT = PROJECT / 'emotion_waveforms_v1'
NTRIAL = 15                       # per-subject-file trial count for DS
PRESET_DATASET = 'seed'           # rb.build_args() dataset arg (preset family)

# SEED-IV raw file table + per-session label vectors, copied verbatim from
# LibEER read_seedIV_raw (session container index 0..2 -> folder 1..3).
SEEDIV_FILES = [
    ['1_20160518.mat', '2_20150915.mat', '3_20150919.mat',
     '4_20151111.mat', '5_20160406.mat', '6_20150507.mat',
     '7_20150715.mat', '8_20151103.mat', '9_20151028.mat',
     '10_20151014.mat', '11_20150916.mat', '12_20150725.mat',
     '13_20151115.mat', '14_20151205.mat', '15_20150508.mat'],
    ['1_20161125.mat', '2_20150920.mat', '3_20151018.mat',
     '4_20151118.mat', '5_20160413.mat', '6_20150511.mat',
     '7_20150717.mat', '8_20151110.mat', '9_20151119.mat',
     '10_20151021.mat', '11_20150921.mat', '12_20150804.mat',
     '13_20151125.mat', '14_20151208.mat', '15_20150514.mat'],
    ['1_20161126.mat', '2_20151012.mat', '3_20151101.mat',
     '4_20151123.mat', '5_20160420.mat', '6_20150512.mat',
     '7_20150721.mat', '8_20151117.mat', '9_20151209.mat',
     '10_20151023.mat', '11_20151011.mat', '12_20150807.mat',
     '13_20161130.mat', '14_20151215.mat', '15_20150527.mat'],
]
SEEDIV_SES_LABELS = [
    [1, 2, 3, 0, 2, 0, 0, 1, 0, 1, 2, 1, 1, 1, 2, 3, 2, 2, 3, 3, 0, 3, 0, 3],
    [2, 1, 3, 0, 0, 2, 0, 2, 3, 3, 2, 3, 2, 0, 1, 1, 2, 1, 0, 3, 0, 1, 3, 1],
    [1, 2, 2, 1, 3, 3, 3, 1, 1, 2, 1, 0, 2, 3, 3, 0, 2, 3, 0, 0, 2, 0, 1, 0],
]


def set_dataset(name: str):
    """Pin this process to 'seed' or 'seediv' (readers / labels / cache root /
    hyper-parameter preset family).  Call before any feature/reader use."""
    global DS, FEATURE_ROOT, WINDOW_ROOT, NTRIAL, PRESET_DATASET
    assert name in ('seed', 'seediv'), name
    DS = name
    FEATURE_ROOT = PROJECT / ('emotion_features_v1' if name == 'seed'
                              else 'emotion_features_v1_seediv')
    WINDOW_ROOT = PROJECT / ('emotion_waveforms_v1' if name == 'seed'
                             else 'emotion_waveforms_v1_seediv')
    # Same audit hook as the feature cache, for the same reason: an
    # experimental run must not be able to overwrite the published waveforms.
    woverride = os.environ.get('EMOTION_WINDOW_ROOT')
    if woverride:
        WINDOW_ROOT = Path(woverride)
        if not WINDOW_ROOT.is_absolute():
            WINDOW_ROOT = PROJECT / WINDOW_ROOT
    # Audit hook (S1 anatomy probe): redirect the feature cache to a sibling
    # root so an experimental injector cannot overwrite the published grid.
    override = os.environ.get('EMOTION_FEATURE_ROOT')
    if override:
        FEATURE_ROOT = Path(override)
        if not FEATURE_ROOT.is_absolute():
            FEATURE_ROOT = PROJECT / FEATURE_ROOT
    NTRIAL = 15 if name == 'seed' else 24
    PRESET_DATASET = name


def libeer_dataset(kind: str = 'de') -> str:
    """The LibEER `-dataset` name to hand rb.build_args for this cache dataset.

    The cache replaces the data source entirely, but build_args still validates
    the pair: the wave models read a RAW source and build_args raises for
    'seed' (run_baseline.py:278), so a wave run over the SEED cache has to ask
    for 'seed_raw'.  That is not a domain change -- build_args maps
    {'seed','seed_raw'} onto the same preset/setting family
    (run_baseline.py:247), so the split geometry and hyper-parameters are
    identical and only the (unused) data-source fields differ.  SEED-IV is
    already a raw source, so both kinds ask for the same name there.
    """
    assert kind in ('de', 'raw'), kind
    if kind == 'raw' and DS == 'seed':
        return 'seed_raw'
    return PRESET_DATASET

# LibEER read_seed_raw fixed file table (45 = 3 sessions x 15 subjects), copied
# verbatim from data_utils/load_data.py so trial order matches the reference.
SEED_RAW_FILES = [
    ['1_20131027.mat', '2_20140404.mat', '3_20140603.mat',
     '4_20140621.mat', '5_20140411.mat', '6_20130712.mat',
     '7_20131027.mat', '8_20140511.mat', '9_20140620.mat',
     '10_20131130.mat', '11_20140618.mat', '12_20131127.mat',
     '13_20140527.mat', '14_20140601.mat', '15_20130709.mat'],
    ['1_20131030.mat', '2_20140413.mat', '3_20140611.mat',
     '4_20140702.mat', '5_20140418.mat', '6_20131016.mat',
     '7_20131030.mat', '8_20140514.mat', '9_20140627.mat',
     '10_20131204.mat', '11_20140625.mat', '12_20131201.mat',
     '13_20140603.mat', '14_20140615.mat', '15_20131016.mat'],
    ['1_20131107.mat', '2_20140419.mat', '3_20140629.mat',
     '4_20140705.mat', '5_20140506.mat', '6_20131113.mat',
     '7_20131106.mat', '8_20140521.mat', '9_20140704.mat',
     '10_20131211.mat', '11_20140630.mat', '12_20131207.mat',
     '13_20140610.mat', '14_20140627.mat', '15_20131105.mat'],
]
N_SESSION, N_SUBJECT, N_TRIAL = 3, 15, 15
N_CHANNEL, N_BAND = 62, 5
FS_200 = 200.0
FS_256 = 256.0


def install_merged_utils():
    """Make ``import utils.<X>`` resolve in *both* PROJECT/utils (MI noise /
    denoise helpers) and LIBEER/utils (store / utils / metric), without one
    package shadowing the other.

    LibEER's data_utils and Trainer do ``import utils.store`` etc., which binds
    ``sys.modules['utils']`` to the LibEER package; afterwards ``from
    utils.noise_injector_v2 import ...`` would search LIBEER/utils and fail.
    A module whose ``__path__`` lists both directories lets every submodule
    resolve to whichever directory actually holds it (the sets are disjoint).
    """
    import types
    if getattr(sys.modules.get('utils', None), '_eeg_merged_utils', False):
        return
    pkg = types.ModuleType('utils')
    pkg.__path__ = [str(PROJECT / 'utils'), str(LIBEER / 'utils')]
    pkg._eeg_merged_utils = True
    sys.modules['utils'] = pkg


def load_libeer_modules():
    """Import LibEER modules with the same behaviour-preserving patches as
    run_baseline (stubs, num_workers=0, bypass heavy package inits)."""
    install_merged_utils()
    sys.path.insert(0, str(LIBEER))
    import run_baseline as rb
    csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet = \
        rb.setup_libeer_imports(rb.MODEL_DIR['head'])
    pre = rb.load_module_file('lib_preprocess', LIBEER / 'data_utils/preprocess.py')
    return csetting, dmod, dsplit, ustore, uu, training, dgcnn, gcbnet, pre


def load_wave_models() -> dict:
    """{'TSception': cls, 'DeepConvNet': cls} from emotion_libeer/wave_models/.

    Deliberately NOT folded into load_libeer_modules: that returns a 9-tuple,
    and run_artifact_split.py:159 and :307 unpack `[:8]` of it by position, so
    appending a tenth element would be invisible to them while silently
    reordering nothing -- but returning a different shape from a second caller
    is exactly the kind of drift worth avoiding.

    Loaded with run_baseline.load_module_file rather than imported as a package,
    because github_reference/LibEER/LibEER/models/__init__.py imports
    torch_geometric (via RGNN_official), which is not installed.

    Both wrappers do `from data_utils.constants.seed import SEED_CHANNEL_NAME`,
    so LIBEER has to be on sys.path.  This function inserts it itself instead of
    relying on load_libeer_modules() having run first: the callers are
    independent (run_baseline.build_model, run_artifact_split, tests), and a
    sys.path side effect that is only correct when someone else ran earlier is
    exactly the kind of ordering coupling that breaks months later.
    """
    import run_baseline as rb
    if str(LIBEER) not in sys.path:
        sys.path.insert(0, str(LIBEER))
    base = PROJECT / 'emotion_libeer/wave_models'
    ts = rb.load_module_file('bench_tsception', base / 'TSception.py')
    dcn = rb.load_module_file('bench_deepconvnet', base / 'DeepConvNet.py')
    return {'TSception': ts.TSceptionPermuted,
            'DeepConvNet': dcn.DeepConvNetBench}


def read_subject_trials(session0: int, subject0: int, dmod) -> list[np.ndarray]:
    """Raw trials (62, L-1) uV for one (session, subject) under the pinned
    dataset -- 15 for SEED, 24 for SEED-IV.

    session0 / subject0 are 0-based.  Reuses LibEER's own per-file reader so the
    trial order and first-sample drop are exactly the reference behaviour (both
    SEED and SEED-IV raw are read with trail[:, 1:]).
    """
    if DS == 'seediv':
        fname = SEEDIV_FILES[session0][subject0]
        return dmod.parallel_read_seedIV_raw(
            str(SEEDIV_RAW_DIR), f'{session0 + 1}/{fname}')
    fname = SEED_RAW_FILES[session0][subject0]
    return dmod.parallel_read_seed_raw(str(SEED_RAW_DIR), fname)


def seed_trial_labels() -> np.ndarray:
    """SEED (15,) integer labels {0,1,2} from label.mat (+1 of {-1,0,1});
    identical for every (session, subject)."""
    import scipy.io
    lab = np.array(scipy.io.loadmat(str(SEED_LABEL_MAT))['label'])
    return (lab[0] + 1).astype(int)


def session_trial_labels(session0: int) -> np.ndarray:
    """Per-subject-file trial labels of one session for the pinned dataset.

    SEED: label.mat vector (session-independent).  SEED-IV: the session's
    hard-coded 24-label vector {0,1,2,3} (same for every subject of that
    session).  Order = trial order inside each subject .mat file."""
    if DS == 'seediv':
        return np.array(SEEDIV_SES_LABELS[session0], dtype=int)
    return seed_trial_labels()


# ---------------------------------------------------------------------------
# Extractor -- mirrors LibEER preprocess() feature path exactly
# ---------------------------------------------------------------------------

def extract_de_lds(raw: np.ndarray, pre) -> np.ndarray:
    """(62, M) uV raw (already first-sample-dropped, M % 200 == 0) ->
    (M//200, 62, 5) DE-LDS, matching LibEER preprocess: butter N=5 bandpass
    0.3-50 Hz over the whole trial, then per-band DE (butter N=3) then LDS.
    """
    container = [[[raw]]]                       # (session, subject, trial)
    bp = pre.bandpass_filter(container, 200, [0.3, 50.0])
    trial = bp[0][0][0]
    nwin = trial.shape[1] // 200
    assert trial.shape[1] % 200 == 0, trial.shape
    de = pre.de_extraction(trial, 200, None, 1, 0)   # (nwin, 62, 5)
    assert de.shape[0] == nwin, (de.shape, nwin)
    return np.asarray(pre.lds(de), dtype=np.float32)


# ---------------------------------------------------------------------------
# Feature transform stage
# ---------------------------------------------------------------------------
# The DE-LDS feature is a log band-power, so an additive artifact enters it as a
# near-uniform *level shift*: measured on dep_1, the noisy/denoised test clouds
# sit ~300-400 clean-train sigma from the clean-train cloud while the class
# signal lives at ~0.13 sigma.  A readout trained on clean features is displaced
# off its decision region by that shift.  The transforms below are the
# level-invariant candidates: fitted on the clean TRAIN windows only and applied
# identically to training and to every evaluated condition, so no test data and
# no labels enter (they do not violate the frozen_clean protocol).
#
# 'bandz' is the one that survives: per (window, channel) it removes the mean
# across the 5 bands (the broadband level) and keeps the band *pattern*, which
# is where SEED's class information lives.

NORM_KINDS = ('none', 'zscore', 'winz', 'bandz', 'chanz')


def make_norm(kind: str, Xtr: np.ndarray):
    """Build the shared feature-transform stage from the CLEAN TRAIN windows.

    Returns a callable (n_win, 62, 5) -> (n_win, 62, 5), or None for 'none'.
    """
    if kind == 'none':
        return None
    if kind == 'zscore':                      # per-dim, clean-train moments
        F = Xtr.reshape(len(Xtr), -1)
        mu, sd = F.mean(0), F.std(0) + 1e-8

        def t(X):
            return ((X.reshape(len(X), -1) - mu) / sd
                    ).reshape(X.shape).astype(np.float32)
        return t
    if kind == 'winz':                        # per-window over all 310 dims
        def t(X):
            m = X.mean((1, 2), keepdims=True)
            s = X.std((1, 2), keepdims=True) + 1e-8
            return ((X - m) / s).astype(np.float32)
        return t
    if kind == 'bandz':                       # per (window, channel): over 5 bands
        def t(X):
            m = X.mean(2, keepdims=True)
            s = X.std(2, keepdims=True) + 1e-8
            return ((X - m) / s).astype(np.float32)
        return t
    if kind == 'chanz':                       # per (window, band): over 62 channels
        def t(X):
            m = X.mean(1, keepdims=True)
            s = X.std(1, keepdims=True) + 1e-8
            return ((X - m) / s).astype(np.float32)
        return t
    raise ValueError(kind)


def resample_to_256(x: np.ndarray, axis: int = -1) -> np.ndarray:
    from scipy.signal import resample_poly
    return np.ascontiguousarray(resample_poly(x, 32, 25, axis=axis))


def resample_to_200(x: np.ndarray, axis: int = -1) -> np.ndarray:
    from scipy.signal import resample_poly
    return np.ascontiguousarray(resample_poly(x, 25, 32, axis=axis))


# ---------------------------------------------------------------------------
# Trial-level feature cache
# ---------------------------------------------------------------------------

def condtag(condition) -> str:
    """Human-readable directory name for a condition tuple."""
    if condition[0] == 'clean':
        return 'clean'
    if condition[0] == 'clean_rt':
        # clean after the 200->256->200 round trip the noisy/denoised conditions
        # take.  Measured on SEED raw: max|diff| 367 uV, rms 7.27 uV against
        # rms 373 uV, i.e. 1.95% relative rms error concentrated in blink
        # transients.  The DE arm never sees this because extract_de_lds
        # bandpasses 0.3-50 Hz afterwards; a decoder reading the waveform has no
        # such layer, so training on plain `clean` and evaluating on denoised
        # would put a denoiser-independent 1.95% domain shift into the delta.
        return 'clean_rt'
    if condition[0] == 'noisy':
        _, noise, snr = condition
        return f'noisy_{noise}_{snr:+.0f}dB'
    if condition[0] == 'denoised':
        _, den, noise, snr = condition
        return f'den_{den}_{noise}_{snr:+.0f}dB'
    if condition[0] == 'denoised_ft':
        # (denoised_ft, tag, denoiser, noise, snr); tag names the fine-tuned
        # checkpoint corpus, e.g. 'p1' for checkpoints_finetuned/emotion_seed_p1
        _, tag, den, noise, snr = condition
        return f'ft_{tag}_{den}_{noise}_{snr:+.0f}dB'
    raise ValueError(condition)


def feature_path(condition, session0: int, subject0: int, trial0: int) -> Path:
    d = FEATURE_ROOT / condtag(condition)
    return d / f'{session0}_{subject0}_t{trial0}.npy'


def feature_exists(condition, session0, subject0, trial0) -> bool:
    return feature_path(condition, session0, subject0, trial0).exists()


def save_feature(feat: np.ndarray, condition, session0, subject0, trial0):
    p = feature_path(condition, session0, subject0, trial0)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, feat.astype(np.float32, copy=False))


def load_feature(condition, session0, subject0, trial0) -> np.ndarray:
    return np.load(feature_path(condition, session0, subject0, trial0))


def cache_manifest() -> dict:
    """Record which condition tags / trial counts are present (audit)."""
    out = {}
    for d in sorted(FEATURE_ROOT.glob('*')):
        if d.is_dir():
            out[d.name] = len(list(d.glob('*.npy')))
    return out


def write_manifest():
    FEATURE_ROOT.mkdir(exist_ok=True)
    (FEATURE_ROOT / 'manifest.json').write_text(
        json.dumps(cache_manifest(), indent=2, sort_keys=True))


# ---------------------------------------------------------------------------
# Trial-level raw-waveform cache (the wave classifiers' input)
# ---------------------------------------------------------------------------
# Same condition vocabulary, same per-trial granularity and same s_sb_t naming
# as the feature cache above; only the array differs -- (n_win, 62, 200) uV at
# 200 Hz instead of (n_win, 62, 5) DE-LDS.  A different root, so a wave run
# cannot disturb the published DE cache.

WINDOW_DTYPE = 'float32'


def window_path(condition, session0: int, subject0: int, trial0: int) -> Path:
    d = WINDOW_ROOT / condtag(condition)
    return d / f'{session0}_{subject0}_t{trial0}.npy'


def window_exists(condition, session0, subject0, trial0) -> bool:
    return window_path(condition, session0, subject0, trial0).exists()


def _checked_window_array(wave: np.ndarray, path: Path, dtype: str) -> np.ndarray:
    """Return a finite waveform in the requested dtype or stop before corruption."""
    source = np.asarray(wave)
    if not np.issubdtype(source.dtype, np.number):
        raise TypeError(f"waveform cache requires a numeric array: {path}, dtype={source.dtype}")
    finite = np.isfinite(source)
    if not bool(finite.all()):
        raise FloatingPointError(
            f"non-finite waveform before cache write: {path}; "
            f"count={int((~finite).sum())}, dtype={source.dtype}"
        )
    target = np.dtype(dtype)
    if not np.issubdtype(target, np.floating):
        raise TypeError(f"waveform cache dtype must be floating: {target}")
    max_abs = float(np.abs(source).max()) if source.size else 0.0
    limit = float(np.finfo(target).max)
    if max_abs > limit:
        raise OverflowError(
            f"waveform exceeds {target} finite range before cache write: {path}; "
            f"max_abs={max_abs}, limit={limit}"
        )
    stored = source.astype(target, copy=False)
    if not bool(np.isfinite(stored).all()):
        raise FloatingPointError(f"non-finite waveform after cache conversion: {path}")
    return stored


def save_window(wave: np.ndarray, condition, session0, subject0, trial0,
                dtype: str | None = None):
    p = window_path(condition, session0, subject0, trial0)
    stored = _checked_window_array(wave, p, dtype or WINDOW_DTYPE)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, stored)


def load_window(condition, session0, subject0, trial0) -> np.ndarray:
    p = window_path(condition, session0, subject0, trial0)
    wave = np.load(p)
    if np.dtype(wave.dtype) != np.dtype(WINDOW_DTYPE):
        raise ValueError(
            f"waveform cache dtype mismatch: {p}; found={wave.dtype}, "
            f"required={WINDOW_DTYPE}. Rebuild in a fresh float32 v2 cache root."
        )
    return _checked_window_array(wave, p, WINDOW_DTYPE)


def raw_windows(raw200: np.ndarray) -> np.ndarray:
    """(62, L) uV @200Hz -> (n_win, 62, 200) float32, non-overlapping.

    Window boundaries are bit-identical to extract_de_lds: that function takes
    nwin = trial.shape[1] // 200 and de_extraction slices the same way, so a
    raw window cache and the DE feature cache hold the SAME number of windows
    for every trial.  That equality is what keeps run_artifact_split's
    _variant_assignment classifier-independent -- it reads unit_nwin, so if the
    two counts diverged the wave arms would get a different (noise, snr)
    assignment than the DE arms on the same split and the grids would stop
    being comparable.  tests/test_wave_models.py asserts it over every trial.
    """
    n = raw200.shape[-1] // 200
    assert n > 0, raw200.shape
    seg = raw200[:, :n * 200].reshape(raw200.shape[0], n, 200)
    return np.ascontiguousarray(seg.transpose(1, 0, 2))


def pack_windows(w, k: int) -> np.ndarray:
    """(n_win, C, F) -> (n_win//k, C, k*F): k adjacent windows of ONE trial
    spliced end to end along the feature axis, tail remainder dropped.

    The last axis is time for a raw waveform (C=62, F=200 -> F=k*200) and the
    5-band DE vector for a feature arm, where splicing is meaningless -- only
    the raw-waveform classifiers call this.

    Per trial is the whole point, which is why this takes a single trial and not
    a container.  In the subject-independent paradigm a unit is 15 concatenated
    trials whose labels differ, so packing after they are concatenated would
    splice two labels into one sample (run_artifact_split._unit_ready packs
    before concatenating for exactly this reason).  The dropped tail leaves the
    1-s window count -- and hence _variant_assignment -- untouched.
    """
    w = np.asarray(w)
    n = (w.shape[0] // k) * k
    assert n > 0, (w.shape, k)
    # (n/k, k, C, F) -> (n/k, C, k, F) -> (n/k, C, k*F): the k windows' time
    # axes end to end, not interleaved with channels.
    block = w[:n].reshape(n // k, k, w.shape[1], w.shape[2])
    block = np.ascontiguousarray(block.transpose(0, 2, 1, 3))
    return block.reshape(n // k, w.shape[1], w.shape[2] * k)


def pack_labels(y, k: int) -> np.ndarray:
    """(n_win, C) onehot of ONE trial -> (n_win//k, C), sampled at stride k.

    Exact, not an approximation: every window of a packed group comes from the
    same trial and a SEED trial carries one label, so all k label rows in a
    group are identical and the first one is *the* label.  Must be applied per
    trial (see pack_windows): a global stride-k over concatenated trials
    re-pairs labels with windows whenever a trial's length is not a multiple
    of k.
    """
    y = np.asarray(y)
    n = (y.shape[0] // k) * k
    assert n > 0, (y.shape, k)
    return y[:n:k]


def pack_trials(data, label, k: int):
    """pack_windows/pack_labels over the (session, subject, trial) container
    that label_process returns."""
    if k <= 1:
        return data, label
    out_d, out_l = [], []
    for ses_d, ses_l in zip(data, label):
        sd, sl = [], []
        for tr_d, tr_l in zip(ses_d, ses_l):
            sd.append([pack_windows(w, k) for w in tr_d])
            sl.append([pack_labels(y, k) for y in tr_l])
        out_d.append(sd)
        out_l.append(sl)
    return out_d, out_l


def window_manifest() -> dict:
    """Which condition tags / trial counts the waveform cache holds (audit)."""
    out = {}
    if not WINDOW_ROOT.exists():
        return out
    for d in sorted(WINDOW_ROOT.glob('*')):
        if d.is_dir():
            out[d.name] = len(list(d.glob('*.npy')))
    return out


def write_window_manifest():
    WINDOW_ROOT.mkdir(exist_ok=True)
    (WINDOW_ROOT / 'manifest.json').write_text(
        json.dumps(window_manifest(), indent=2, sort_keys=True))
