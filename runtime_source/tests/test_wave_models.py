"""Tests for the raw-waveform classifiers (TSception / DeepConvNet).

These are the assertions the plan calls A1-A6 for bringing the waveform-input
decoders into the emotion denoising benchmark.  They are deliberately cheap:
anything that needs the raw corpus or the waveform cache is guarded by a skip,
so the file runs on a checkout that has neither.

Why they matter, in one line each:

* A1 -- the wave arms and the DE arms must land on the SAME (noise, snr)
  assignment for the same split, which only holds if a trial yields the same
  number of 1 s windows on both paths.
* A2 -- DeepConvNet's ``calculateOutSize`` burns global torch RNG, so its
  numbers are reproducible only if construction always draws the same amount.
* A5 -- TSception's 62->54 channel permutation is silent in LibEER (62 is
  rewritten to 54 inside the model), so it is pinned here against BOTH a literal
  and a recomputation from the pristine, unmodified LibEER source.
* A6 -- the DeepConvNet architecture collapses the time axis to zero at 200
  samples; the guard that turns that into a clear error is pinned here.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EMOTION = ROOT / 'emotion_libeer'
for _p in (str(ROOT), str(EMOTION)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import libeer_common as lc          # noqa: E402
import run_baseline as rb           # noqa: E402

torch = pytest.importorskip('torch')

PRISTINE_LIBEER_TSCEPTION = (
    ROOT / 'github_reference/LibEER/LibEER/models/TSception.py')

# The 62 -> 54 permutation as a literal.  Duplicated on purpose: the wrapper's
# derivation could be "fixed" to agree with a changed LibEER file, and this
# literal is what catches that.
TS_54_LITERAL = [
    0, 3, 5, 6, 7, 8, 14, 15, 16, 17, 23, 24, 25, 26, 32, 33, 34, 35, 41, 42,
    43, 44, 50, 51, 52, 57, 58, 2, 4, 13, 12, 11, 10, 22, 21, 20, 19, 31, 30,
    29, 28, 40, 39, 38, 37, 49, 48, 47, 46, 56, 55, 54, 61, 60]


@pytest.fixture(scope='module')
def wave_cls():
    return lc.load_wave_models()


# ---------------------------------------------------------------------------
# Registry / protocol tables
# ---------------------------------------------------------------------------

def test_classifier_registries_are_disjoint_and_de_default_is_frozen():
    # CLASSIFIERS is the default of run_artifact_split --classifiers and is
    # passed explicitly by roll_dep_grid / run_indep_seeds / run_seediv_pipeline
    # / gen_dep_union.  Growing it would silently change every published
    # command's behaviour, so it must stay at the two DE classifiers.
    assert lc.CLASSIFIERS == ('DGCNN', 'GCBNet')
    assert lc.WAVE_CLASSIFIERS == ('TSception', 'DeepConvNet')
    assert lc.ALL_CLASSIFIERS == lc.CLASSIFIERS + lc.WAVE_CLASSIFIERS
    assert rb.WAVE_MODELS == lc.WAVE_CLASSIFIERS
    assert not set(lc.CLASSIFIERS) & set(lc.WAVE_CLASSIFIERS)


@pytest.mark.parametrize('dataset', ['seed', 'seediv'])
@pytest.mark.parametrize('paradigm', ['dep', 'indep'])
def test_wave_models_share_the_de_split_geometry(dataset, paradigm):
    # Points at the SAME setting object as DGCNN/GCBNet.  The setting selects
    # experiment_mode / durations / the split grouping, so a wave model on a
    # different setting would be a different split -- and then the wave and DE
    # arms would not be comparable cell by cell.
    for wave in lc.WAVE_CLASSIFIERS:
        assert (rb.SETTING_KEY[(wave, dataset, paradigm)]
                == rb.SETTING_KEY[('DGCNN', dataset, paradigm)]
                == rb.SETTING_KEY[('GCBNet', dataset, paradigm)])


@pytest.mark.parametrize('dataset', ['seed', 'seediv'])
def test_wave_and_de_arms_get_the_same_split_indices(dataset):
    """The setting assertion above is necessary but not sufficient.

    Two arms can point at the same setting and still be split differently: the
    split is derived from the per-trial labels, and labels come from
    ``label_process`` on a container built by the arm's own loader.  So this
    recomputes the actual train/val/test INDEX SETS for one real part on both
    paths and requires them to be equal -- which is the property that makes a
    wave cell and a DE cell the same experiment, and the one A1 exists to
    protect.  Skipped when either cache or the raw corpus is absent.
    """
    lc.set_dataset(dataset)
    import run_artifact_split as ras
    _, dsplit, *_ = rb.setup_libeer_imports(rb.MODEL_DIR['head'])

    geom = ras.geom_for('dep', 1)
    out = {}
    for kind, cond in (('de', ('clean',)), ('raw', ('clean_rt',))):
        try:
            trials, labels, nc, ch, fd = ras.load_clean_scope_trials(
                geom, kind=kind, clean_cond=cond)
        except (FileNotFoundError, OSError) as e:
            pytest.skip(f'{dataset} {kind} cache not materialised: {e!r}')
        # split_tts takes the FLAT per-unit label arrays (main does the same
        # _flat_unit step); handing it the per-trial nesting makes LibEER's
        # subject-dependent branch see a 2-D value[0] and die on
        # "unhashable type: 'numpy.ndarray'".
        flat = [ras._flat_unit(t) for t in labels]
        out[kind] = (flat, ras.split_tts(geom, flat))

    (de_lab, de_idx), (raw_lab, raw_idx) = out['de'], out['raw']
    assert len(de_lab) == len(raw_lab)
    for u in range(len(de_lab)):
        assert np.array_equal(de_lab[u], raw_lab[u]), f'unit {u} labels differ'
    for name, dv, rv in zip(('train', 'test', 'val'), de_idx, raw_idx):
        assert dv == rv, f'{name} units differ: {dv} vs {rv}'


def test_tsception_presets_match_the_published_header():
    # TSception_train.py:25-36 -- the four seeded commands, lr not passed and so
    # falling back to utils/args.py's default 0.001.
    assert rb.PRESET[('TSception', 'seed', 'dep')] == {
        'batch_size': 16, 'epochs': 200, 'lr': 0.001}
    assert rb.PRESET[('TSception', 'seed', 'indep')] == {
        'batch_size': 32, 'epochs': 200, 'lr': 0.001}
    assert rb.PRESET[('TSception', 'seediv', 'dep')] == {
        'batch_size': 16, 'epochs': 300, 'lr': 0.001}
    assert rb.PRESET[('TSception', 'seediv', 'indep')] == {
        'batch_size': 16, 'epochs': 300, 'lr': 0.001}


def test_build_args_wave_branch_reads_segmented_raw():
    a = rb.build_args('TSception', 'dep', 'seed_raw', Path('/tmp/x'))
    assert a.dataset == 'seed_raw'
    assert a.only_seg is True
    assert (a.sample_length, a.stride) == (200, 200)
    assert a.feature_type == 'raw'
    assert a.keep_dim is False
    assert a.metrics == ['acc', 'macro-f1'] and a.metric_choose == 'macro-f1'
    # lr / batch_size / epochs come from the published preset.
    assert (a.batch_size, a.epochs, a.lr) == (16, 200, 0.001)

    a4 = rb.build_args('TSception', 'indep', 'seediv', Path('/tmp/x'))
    assert a4.dataset == 'seediv_raw'
    assert (a4.batch_size, a4.epochs, a4.lr) == (16, 300, 0.001)


def test_build_args_rejects_wave_model_on_the_de_feature_cache():
    # The official SEED DE feature cache carries no waveform to read, so this
    # must fail loudly rather than silently shape-mismatch somewhere later.
    with pytest.raises(ValueError, match='raw waveform'):
        rb.build_args('DeepConvNet', 'dep', 'seed', Path('/tmp/x'))


def test_optimizer_and_loss_are_per_classifier():
    # LibEER's own TSception run uses Adam(eps=1e-8) and passes no loss_func
    # (TSception_train.py:133-138); reproducing 0.6401 / 0.6053 requires both.
    assert rb.OPTIM['TSception'] == 'adam' and rb.OPTIM_EPS['TSception'] == 1e-8
    assert rb.OPTIM['DGCNN'] == 'adamw' and rb.OPTIM_EPS['DGCNN'] == 1e-4

    net = torch.nn.Linear(3, 2)
    assert isinstance(rb.make_optimizer(net, 'TSception', 1e-3), torch.optim.Adam)
    assert isinstance(rb.make_optimizer(net, 'DGCNN', 1e-3), torch.optim.AdamW)
    assert (rb.make_optimizer(net, 'TSception', 1e-3)
            .param_groups[0]['eps'] == 1e-8)

    # build_model is what decides "no regularizer": it returns reg_cls=None for
    # the wave models, and make_loss short-circuits on that before touching
    # REG_LAMBDA -- which is why REG_LAMBDA has no wave keys and must not grow
    # any (a second, silently divergent statement of the same fact).
    for wave in lc.WAVE_CLASSIFIERS:
        assert wave not in rb.REG_LAMBDA
        assert rb.make_loss(net, wave, None, 'cpu', lambda m: m) == (None, None)


# ---------------------------------------------------------------------------
# A5 -- the TSception 62 -> 54 permutation
# ---------------------------------------------------------------------------

def _pristine_ts_channel_order():
    """Recompute the permutation from the UNMODIFIED LibEER source text.

    The file cannot be imported (it pulls tqdm / yaml / utils.store, and
    models/__init__ pulls torch_geometric), so the function is exec'd out of the
    source.  That is still a real drift detector: it reads the bytes on disk.
    """
    if str(lc.LIBEER) not in sys.path:
        sys.path.insert(0, str(lc.LIBEER))
    from data_utils.constants.seed import SEED_CHANNEL_NAME

    src = PRISTINE_LIBEER_TSCEPTION.read_text()
    start = src.index('def generate_TS_channel_order')
    ns = {'np': np}
    exec(compile(src[start:], str(PRISTINE_LIBEER_TSCEPTION), 'exec'), ns)
    return list(ns['generate_TS_channel_order'](list(SEED_CHANNEL_NAME)))


def _ts_module_index():
    """The module-level SEED_CHANNEL_INDEX of the vendored wrapper.

    load_module_file registers each file under a chosen name in sys.modules, so
    this is the same object the model class closed over -- not a re-derivation.
    """
    lc.load_wave_models()
    return np.asarray(sys.modules['bench_tsception'].SEED_CHANNEL_INDEX)


def test_permutation_is_the_expected_54_of_62(wave_cls):
    idx = _ts_module_index()
    assert idx.shape == (54,)
    assert len(set(idx.tolist())) == 54                       # no duplicates
    assert set(idx.tolist()) <= set(range(62))
    assert idx.tolist() == TS_54_LITERAL
    # exactly the 8 midline channels are dropped
    assert sorted(set(range(62)) - set(idx.tolist())) == [1, 9, 18, 27, 36, 45, 53, 59]


def test_permutation_still_matches_pristine_libeer_source(wave_cls):
    # If someone edits LibEER's models/TSception.py, this fails here rather than
    # showing up as a silent drift in every TSception number in the benchmark.
    assert _ts_module_index().tolist() == _pristine_ts_channel_order()


def test_permutation_is_applied_on_the_data_and_is_not_a_parameter(wave_cls):
    model = wave_cls['TSception'](62, 200, 3)
    # persistent=False -> the buffer follows .to(device) but stays out of
    # state_dict, so training.py's checkpoint reload is unaffected.
    assert 'channel_index' not in model.state_dict()
    assert model.channel_index.tolist() == TS_54_LITERAL

    out = model(torch.randn(2, 62, 200))
    assert out.shape == (2, 3)

    # Feeding an already-permuted 54-channel tensor must fail loudly: silently
    # indexing 54 rows with indices up to 61 fails deep inside self.fc with a
    # shape error that reads like a batch/label bug, not a channel bug.
    with pytest.raises(ValueError, match='62-channel'):
        model(torch.randn(2, 54, 200))


def test_tsception_rejects_non_62_electrodes(wave_cls):
    with pytest.raises(ValueError, match='62'):
        wave_cls['TSception'](54, 200, 3)


# ---------------------------------------------------------------------------
# A6 -- the DeepConvNet time-axis floor
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('model_name,chans', [('DeepConvNet', 62)])
def test_deepconvnet_forward_shape(wave_cls, model_name, chans):
    cls = wave_cls[model_name]
    model = cls(chans, 200, 3)
    out = model(torch.randn(2, chans, 200 * cls.PACK))
    assert out.shape == (2, 3)
    with pytest.raises(ValueError, match='62'):
        model(torch.randn(2, 54, 200 * cls.PACK))


def test_deepconvnet_min_time_guard_fires_below_the_floor(wave_cls, monkeypatch):
    """A6.  PACK=1 would drop the input to 200 samples, below the 241 floor, so
    the guard has to fire rather than build a net that dies inside the first
    maxpool.  Probed by lowering PACK (and passing the then-consistent single
    window) so the constructor's own pack/window consistency check is satisfied
    and the failure is unambiguously the time-axis floor.
    """
    cls = wave_cls['DeepConvNet']
    assert cls.MIN_TIME == 241 and cls.PACK == 2
    assert cls(62, cls.WINDOW_SAMPLES, 3) is not None
    assert cls.WINDOW_SAMPLES * cls.PACK >= cls.MIN_TIME     # the real config
    monkeypatch.setattr(cls, 'PACK', 1)
    with pytest.raises(ValueError, match=str(cls.MIN_TIME)):
        cls(62, cls.WINDOW_SAMPLES, 3)


def test_deepconvnet_construction_consumes_rng_deterministically(wave_cls):
    """A2 for the one model whose construction is not RNG-free.

    DeepConvNet.calculateOutSize runs a dummy `torch.rand(1, 1, nChan, nTime)`
    through the model, which ADVANCES THE GLOBAL TORCH RNG.  The runner calls
    setup_seed immediately before constructing the model, so the stream is
    reproducible as long as construction always consumes the same amount of
    randomness.  This pins that: replacing the dummy forward with an analytic
    output-size formula would change the draw and silently move every
    DeepConvNet number in the benchmark.
    """
    cls = wave_cls['DeepConvNet']

    def build():
        torch.manual_seed(2024)
        m = cls(62, 200, 3)
        return m, torch.randn(3)

    m1, tail1 = build()
    m2, tail2 = build()
    assert torch.equal(tail1, tail2)          # same amount of RNG consumed
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k


def test_tsception_construction_is_rng_free(wave_cls):
    # The complement of the test above: TSception has no dummy forward, so a
    # fresh seed must not be needed for its own reproducibility.  Recording it
    # keeps the asymmetry explicit rather than folklore.
    cls = wave_cls['TSception']
    torch.manual_seed(2024)
    m1 = cls(62, 200, 3)
    t1 = torch.randn(3)
    torch.manual_seed(2024)
    m2 = cls(62, 200, 3)
    t2 = torch.randn(3)
    assert torch.equal(t1, t2)
    for k, v in m1.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k]), k


# ---------------------------------------------------------------------------
# A1 -- window-count parity between the waveform and DE-feature paths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('length', [200, 400, 47000, 46600, 41200])
def test_raw_windows_matches_the_segment_data_slicing(length):
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((62, length)).astype(np.float32)

    out = lc.raw_windows(raw)
    assert out.shape == (length // 200, 62, 200)
    assert out.dtype == np.float32
    for i in range(out.shape[0]):
        assert np.array_equal(out[i], raw[:, i * 200:(i + 1) * 200])
    # segment_data(sample_length=200, stride=200) gives (L-200)//200 + 1; these
    # coincide exactly because every trial is a whole number of 1 s windows.
    assert out.shape[0] == (length - 200) // 200 + 1


def test_raw_windows_tolerates_a_ragged_tail():
    # Not reachable for SEED / SEED-IV (lengths are multiples of 200) but the
    # function must not silently emit a short window if that ever changes.
    raw = np.zeros((62, 450), dtype=np.float32)
    assert lc.raw_windows(raw).shape == (2, 62, 200)


def _container(data_trials, label_trials):
    """Wrap per-trial arrays into the (session, subject, trial) container.

    Written out explicitly rather than as a literal: the nesting depth is the
    whole point of the pack test, and a miscounted bracket silently turns
    "one trial" into "one window" and makes the test assert the wrong thing.
    """
    assert len(data_trials) == len(label_trials)
    data_s = [[list(data_trials)]]          # sessions -> subjects -> trials
    label_s = [[list(label_trials)]]
    assert data_s[0][0] is not data_trials
    return data_s, label_s


def test_pack_trials_concatenates_on_the_time_axis_within_a_trial():
    # pack_trials must treat each TRIAL as one unit -- in the subject-independent
    # regime a unit is 15 concatenated trials with 15 different labels, so
    # packing across a trial boundary would splice two labels into one sample.
    n, C, F, k = 6, 2, 3, 2
    w0 = np.arange(n * C * F, dtype=np.float32).reshape(n, C, F)
    w1 = 1000.0 + np.arange(n * C * F, dtype=np.float32).reshape(n, C, F)
    lab0 = [np.eye(3, dtype=np.float32)[i % 3] for i in range(n)]
    lab1 = [np.eye(3, dtype=np.float32)[(i + 1) % 3] for i in range(n)]
    data, label = _container([w0, w1], [lab0, lab1])
    assert len(data[0]) == 1 and len(data[0][0]) == 2        # 1 session, 1 subject
    assert len(label[0][0][0]) == n                          # 6 windows in trial 0

    pdata, plabel = lc.pack_trials(data, label, k)
    out0, out1 = pdata[0][0]
    assert out0.shape == (n // k, C, F * k) and out1.shape == (n // k, C, F * k)
    for i in range(n // k):
        for j in range(k):
            assert np.array_equal(out0[i, :, j * F:(j + 1) * F], w0[i * k + j])
    # no packed sample may mix the two trials
    assert float(out0.max()) < 1000.0 and float(out1.min()) >= 1000.0
    # the label of a packed sample is the label of its FIRST window
    assert np.array_equal(plabel[0][0][0],
                          np.stack([lab0[i * k] for i in range(n // k)]))
    assert np.array_equal(plabel[0][0][1],
                          np.stack([lab1[i * k] for i in range(n // k)]))


def test_pack_trials_drops_the_alignment_remainder():
    # An odd window count loses <= 1 window per trial.  unit_nwin (which drives
    # _variant_assignment) is still defined on the 1 s grid, so the variant
    # assignment is unaffected -- this is why packing is per trial rather than
    # "resize the whole unit".
    data, label = _container([np.zeros((5, 2, 1), dtype=np.float32)],
                             [np.zeros((5, 3), dtype=np.float32)])
    pdata, plabel = lc.pack_trials(data, label, 2)
    assert pdata[0][0][0].shape == (2, 2, 2)
    assert plabel[0][0][0].shape == (2, 3)


def test_pack_trials_with_k_1_is_the_identity():
    w = np.zeros((4, 2, 1), dtype=np.float32)
    data, label = _container([w], [np.zeros((4, 3), dtype=np.float32)])
    pdata, plabel = lc.pack_trials(data, label, 1)
    assert pdata is data and plabel is label


def _pin_cache_roots():
    """Resolve FEATURE_ROOT / WINDOW_ROOT before the cache tests run.

    libeer_common only picks a root inside set_dataset, and both roots are
    module globals that the EMOTION_FEATURE_ROOT / EMOTION_WINDOW_ROOT audit
    hooks redirect.  Without this the cache tests would look at the default
    (seed) roots even when the environment points elsewhere, and would report
    a skip instead of a result.
    """
    lc.set_dataset(os.environ.get('EMOTION_TEST_DATASET', 'seed'))


def _cached_condition_dirs():
    """Condition directories in the DE feature cache, as raw tag names.

    Deliberately NOT round-tripped through condtag: the cache holds directories
    that are not conditions at all (e.g. _pilot_drift_archive_ft), and asking
    condtag to name them raises.  The tag name is the path component, so use it
    directly.
    """
    if not lc.FEATURE_ROOT.exists():
        return []
    return [d for d in sorted(lc.FEATURE_ROOT.iterdir())
            if d.is_dir() and not d.name.startswith('_')]


def test_waveform_cache_has_the_same_window_count_as_the_feature_cache():
    """A1 over the materialised caches (skipped until Stage 3 has run).

    mmap keeps this to array headers rather than the ~300 GB of payload, so it
    is cheap enough to run over every cached trial.
    """
    _pin_cache_roots()
    dirs = _cached_condition_dirs()
    if not dirs:
        pytest.skip(f'feature cache absent or empty: {lc.FEATURE_ROOT}')

    n, checked_dirs = 0, 0
    for fdir in dirs:
        wdir = lc.WINDOW_ROOT / fdir.name
        if not wdir.exists():
            continue
        checked_dirs += 1
        for p in sorted(fdir.glob('*.npy')):
            wp = wdir / p.name
            if not wp.exists():
                continue
            s, sb, t = p.stem.split('_')
            f = np.load(p, mmap_mode='r')
            w = np.load(wp, mmap_mode='r')
            # (n_win, 62, 5) vs (n_win, 62, 200): axis 0 is the contract, and
            # it is what _variant_assignment reads through unit_nwin.
            assert f.shape[0] == w.shape[0], (p.name, f.shape, w.shape)
            assert w.shape[1] == 62 and w.shape[2] == 200, (p.name, w.shape)
            n += 1
    if checked_dirs == 0:
        pytest.skip(f'no waveform dirs under {lc.WINDOW_ROOT}')
    assert n > 0, 'no waveform files found where the feature cache has records'


def test_waveform_clean_domain_is_float32_and_noisy_is_half():
    """The dtype policy is load-bearing for the published comparison.

    clean is float32 so the published-comparable anchor is bit-exact against
    read_seed_raw; noisy / denoised are float16 because their quantization step
    (~0.02-0.1 uV at the 200 uV scale) sits far below the noise floor.
    """
    _pin_cache_roots()
    if not lc.WINDOW_ROOT.exists():
        pytest.skip(f'waveform cache absent: {lc.WINDOW_ROOT}')
    got = {}
    for tag in ('clean', 'clean_rt'):
        d = lc.WINDOW_ROOT / tag
        if d.exists():
            for p in sorted(d.glob('*.npy'))[:1]:
                got[tag] = np.load(p, mmap_mode='r').dtype
    if 'clean' in got:
        assert got['clean'] == np.dtype('float32')
    if 'clean_rt' in got:
        assert got['clean_rt'] == np.dtype('float16')
    if not got:
        pytest.skip('no clean / clean_rt waveform files materialised yet')


def test_clean_and_clean_rt_are_distinct_conditions():
    # The 200->256->200 round trip is NOT the identity on raw (measured 1.95%
    # rms relative error, concentrated in blink transients).  It is invisible to
    # the DE arm only because extract_de_lds bandpasses 0.3-50 Hz afterwards.
    # Keeping the two as separate condtags is what stops the round trip's cost
    # from being charged to the denoisers.
    assert lc.condtag(('clean',)) == 'clean'
    assert lc.condtag(('clean_rt',)) == 'clean_rt'
    assert lc.condtag(('clean',)) != lc.condtag(('clean_rt',))


def test_clean_cache_matches_what_the_runtime_path_feeds_the_model():
    """The published anchor claim, end to end, on real data.

    Runtime: LibEER readers return float64, segment_data zero-fills into a new
    float64 array, and the runner wraps it in ``torch.Tensor(...)``.  The legacy
    ``torch.Tensor`` constructor uses the DEFAULT dtype, not the array's, so the
    model actually sees float32.  The cache stores that same float32 cast.  This
    pins the equivalence -- it is what makes ``run_clean_anchor --clean-domain
    clean`` comparable with the published TSception numbers, and it rests on a
    torch semantic that is easy to break by "improving" torch.Tensor to
    torch.from_numpy somewhere upstream.
    """
    _pin_cache_roots()
    cdir = lc.WINDOW_ROOT / 'clean'
    if not cdir.exists():
        pytest.skip(f'clean waveform cache absent: {cdir}')
    files = sorted(cdir.glob('0_0_t*.npy'))
    if not files:
        pytest.skip(f'no (session 0, subject 0) clean waveforms in {cdir}')

    MODS = lc.load_libeer_modules()
    trials = lc.read_subject_trials(0, 0, MODS[1])
    for p in files[:3]:
        t = int(p.stem.split('_t')[1])
        raw = trials[t]                                  # float64, (62, L)
        assert raw.dtype == np.float64
        runtime = torch.Tensor(lc.raw_windows(raw))      # float32 by default
        assert runtime.dtype == torch.float32
        cached = torch.from_numpy(np.load(p).astype(np.float32))
        assert torch.equal(cached, runtime), p.name


def _source_trial_counts(dataset: str, files):
    """{path stem: n_win} recomputed from the RAW SOURCE, not from a cache.

    Returns None when the source corpus is not on this machine.
    """
    lc.set_dataset(dataset)
    _, dmod, *_ = rb.setup_libeer_imports(rb.MODEL_DIR['head'])
    out = {}
    for (s, sb) in files:
        trials = lc.read_subject_trials(s, sb, dmod)
        for t, raw in enumerate(trials):
            out[f'{s}_{sb}_t{t}'] = lc.raw_windows(raw).shape[0]
    return out


def test_A1_source_window_count_equals_the_cached_feature_count():
    """A1, re-derived from the source rather than from the sibling cache.

    test_waveform_cache_has_the_same_window_count_as_the_feature_cache compares
    the two CACHES, which is what the two arms actually read and is exhaustive
    over whatever is materialised.  It cannot catch the case where both caches
    were written from the same wrong slicing.  This one recomputes the window
    count from the raw recording (``read_subject_trials`` -> ``raw_windows``)
    and compares it against the cached DE feature's, which is the load-bearing
    claim the whole comparability argument rests on: same trial, same number of
    1 s windows, therefore the same ``unit_nwin``, therefore the same
    ``_variant_assignment`` for the same split.

    Expensive (reads the raw corpus, ~2-3 s per (session, subject) file), so it
    samples by default and sweeps everything under EMOTION_WAVE_SWEEP=all.
    """
    dataset = os.environ.get('EMOTION_TEST_DATASET', 'seed')
    _pin_cache_roots()
    if not lc.FEATURE_ROOT.exists():
        pytest.skip(f'feature cache absent: {lc.FEATURE_ROOT}')
    full = os.environ.get('EMOTION_WAVE_SWEEP') == 'all'
    files = [(s, sb) for s in range(3) for sb in range(15)]
    if not full:
        files = files[::21]         # 2 files (~25 s): both axes still covered
    try:
        src = _source_trial_counts(dataset, files)
    except (FileNotFoundError, OSError, KeyError) as e:
        pytest.skip(f'raw {dataset} corpus not readable here: {e!r}')

    checked = 0
    for stem, n_src in sorted(src.items()):
        s, sb, t = stem.split('_')
        p = lc.FEATURE_ROOT / 'clean' / f'{stem}.npy'
        if not p.exists():
            continue
        n_feat = np.load(p, mmap_mode='r').shape[0]
        assert n_feat == n_src, (stem, n_feat, n_src)
        # and the waveform cache agrees with the source too, in BOTH domains --
        # the round trip changes values, never the window count.
        for cond in ('clean', 'clean_rt'):
            wp = lc.window_path((cond,), int(s), int(sb), int(t[1:]))
            if not wp.exists():
                continue
            assert np.load(wp, mmap_mode='r').shape[0] == n_src, (cond, stem)
        checked += 1
    assert checked > 0, f'no overlapping (source, cache) trials for {dataset}'
    if full:
        print(f'[A1] swept {checked} trials from the {dataset} source')


# ---------------------------------------------------------------------------
# build_dim vs input_dim -- the length that must NOT be conflated
# ---------------------------------------------------------------------------

def test_constructor_takes_one_window_not_the_packed_input_axis(wave_cls):
    """`model_cls(channels, D, n_classes)`: D is ONE window, not the tensor axis.

    DeepConvNetBench packs PACK windows inside itself, so its input's time axis
    is WINDOW_SAMPLES * PACK while its constructor takes WINDOW_SAMPLES.  For
    the DE arm the two lengths coincide (pack=1), which is exactly what makes
    the mistake quiet: passing the packed length does not raise in the
    constructor -- it fits lastLayer's kernel to a length the forward pass will
    never reach and dies later inside conv2d with "Kernel size can't be greater
    than actual input size".  Both models now reject it at construction.

    TSception has PACK=1 so its two lengths are equal by construction; the
    rejection is pinned with a literal instead.
    """
    dc = wave_cls['DeepConvNet']
    assert dc.WINDOW_SAMPLES == 200 and dc.PACK == 2
    assert dc(62, dc.WINDOW_SAMPLES, 3) is not None       # one window: correct
    with pytest.raises(ValueError, match='one window|per-window'):
        dc(62, dc.WINDOW_SAMPLES * dc.PACK, 3)            # the tensor axis: wrong
    ts = wave_cls['TSception']
    assert ts.PACK == 1
    assert ts(62, ts.WINDOW_SAMPLES, 3) is not None
    with pytest.raises(ValueError, match='200-sample'):
        ts(62, 2 * ts.WINDOW_SAMPLES, 3)


def test_libeer_dataset_maps_the_seed_cache_to_a_raw_source_for_wave():
    """build_args validates the (model, dataset) pair, and the wave models need
    a raw source.  The cache replaces the source anyway, but the mapping has to
    be right or run_clean_anchor / run_artifact_split cannot even build args for
    a wave classifier over the SEED cache.

    The two names must resolve to the SAME preset/setting, or asking for
    'seed_raw' to satisfy build_args would silently move the wave arm onto a
    different split geometry than the DE arm.
    """
    out = ROOT / 'results_emotion_artifact5' / '_pytest_split'
    lc.set_dataset('seed')
    assert lc.libeer_dataset('de') == 'seed'
    assert lc.libeer_dataset('raw') == 'seed_raw'
    a_de = rb.build_args('DGCNN', 'dep', lc.libeer_dataset('de'), out, seed=2024)
    a_raw = rb.build_args('TSception', 'dep', lc.libeer_dataset('raw'), out,
                          seed=2024)
    assert a_de.setting == a_raw.setting
    assert a_de.metric_choose == a_raw.metric_choose == 'macro-f1'
    assert a_raw.only_seg and a_raw.sample_length == 200 and a_raw.stride == 200
    lc.set_dataset('seediv')
    assert lc.libeer_dataset('de') == lc.libeer_dataset('raw') == 'seediv'
    lc.set_dataset('seed')


def test_pack_labels_is_per_trial_never_a_global_stride():
    """A global stride-k over concatenated trials re-pairs labels with windows.

    In the subject-independent regime a unit is 15 concatenated trials whose
    labels differ, so `concat(labels)[::k]` is only accidentally right: it
    agrees when every trial's window count is a multiple of k and re-pairs
    labels with windows as soon as one is not.  Both cases are pinned.
    """
    k = 2
    # trial lengths 4 and 4: every count is a multiple of k, so a global stride
    # over the concatenation happens to agree with the per-trial answer ...
    even = [np.arange(4), np.arange(10, 14)]
    got = np.concatenate([lc.pack_labels(y, k) for y in even])
    assert np.array_equal(got, np.concatenate(even)[::k])
    # ... and 3 and 4, where it does not.  Per trial: [0,1,2] loses its tail and
    # keeps [0]; [10,11,12,13] keeps [10,12].  A global stride over the
    # concatenation gives [0,2,11,13] -- wrong values (2 crosses into trial 1's
    # label, 11 crosses back) and a wrong count, since it drops no tail.
    odd = [np.arange(3), np.arange(10, 14)]
    got = np.concatenate([lc.pack_labels(y, k) for y in odd])
    flat = np.concatenate(odd)
    assert np.array_equal(got, [0, 10, 12])
    assert np.array_equal(flat[::k], [0, 2, 11, 13])
    assert got.shape != flat[::k].shape


def test_pack_windows_and_pack_labels_agree_on_the_sample_count():
    """_unit_ready and _unit_labels_ready are separate calls in the runner; if
    their sample counts ever diverge the TensorDataset raises a confusing
    "size mismatch" far from the cause."""
    for n in range(1, 12):
        w = np.zeros((n, 2, 3), dtype=np.float32)
        y = np.zeros((n, 3), dtype=np.float32)
        for k in range(1, n + 1):
            assert lc.pack_windows(w, k).shape[0] == \
                lc.pack_labels(y, k).shape[0]


def test_pack_rejects_a_window_count_below_k():
    """A trial with fewer windows than k has no packable group; the assert is
    what stops an empty (0, C, k*F) array from flowing on as a silent no-op."""
    with pytest.raises(AssertionError):
        lc.pack_windows(np.zeros((2, 2, 3), dtype=np.float32), 3)


def test_split_geometry_is_read_from_the_unpacked_1s_grid():
    """unit_nwin must stay classifier-independent so the wave and DE arms get
    the same (noise, snr) assignment.  It is defined on the unpacked 1 s arrays
    and packing drops a tail, so a packed view must NOT be what feeds it."""
    n, k = 235, 2
    w = np.zeros((n, 62, 200), dtype=np.float32)
    assert lc.pack_windows(w, k).shape[0] == n // k           # packed: 117
    assert lc.pack_windows(w, 1).shape[0] == n                # grid: 235
    assert n // k != n
