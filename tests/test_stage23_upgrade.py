"""Offline tests of the three-arm evaluation and DenoFlow factorial controls."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/mtb_eeg/_runtime"),
                str(ROOT / "scripts/phase10_reviewer"), str(ROOT / "scripts/phase3")]
import eval_ssvep_p2_snr10 as full
import run_denoflow_ablation as flow
import summarize_denoflow_ablation as ablation
import summarize_ssvep_p2 as summary
from classifiers.task_specific import cnnformer_torch as cnn, ssvepformer_torch as ss
from ssvep_metrics_utils import predict_decoders


@pytest.fixture(scope="module", autouse=True)
def threads():
    original = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(original)


@pytest.mark.parametrize("script", [
    "eval_ssvep_p2_snr10.py",
    "summarize_ssvep_p2.py",
    "run_denoflow_ablation.py",
    "summarize_denoflow_ablation.py",
])
def test_stage23_script_help(script):
    result = subprocess.run(
        [sys.executable, ROOT / "scripts/phase10_reviewer" / script, "--help"],
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "--help" in result.stdout


def test_matched_model_inputs_and_identity():
    model = flow.RectifiedFlowDenoiser(1, window_size=500, dropout=.1).eval()
    t = np.arange(1536)
    wave = np.sin(2 * np.pi * 11 * t / 256)
    x = np.stack([wave, .01 * wave, np.zeros_like(wave)])[None].astype("f")
    observed = []

    def capture(module, inputs):
        observed.append(inputs[0].detach().clone())

    handle = model.net.register_forward_pre_hook(capture)
    out = flow.matched_1d_overlap_add(x, model)
    np.testing.assert_allclose(out, x, atol=1e-5, rtol=0)
    assert np.max(np.abs(out[:, 2])) < 1e-6
    rows = observed[0].reshape(-1, 3, 500)
    ratio = rows[:, 0].norm(dim=-1) / rows[:, 1].norm(dim=-1)
    np.testing.assert_allclose(ratio.numpy(), 100., atol=1e-4, rtol=0)
    observed.clear()
    fallback = flow.DenoFlowDenoiser(model, per_channel_fallback=True, norm_mode="trial_rms")
    fallback(x, sfreq=256.)
    # The fallback flattens before normalization. Inverse scaling hides this at identity.
    rows = observed[0].reshape(-1, 3, 500)
    np.testing.assert_allclose((rows[:, 0].norm(dim=-1) / rows[:, 1].norm(dim=-1)).numpy(),
                               1., atol=1e-5)
    handle.remove()


def test_microchunks_and_independent_channels():
    shapes = []

    class Probe(torch.nn.Module):
        n_channels, window_size = 1, 500

        def sample(self, x, steps):
            shapes.append(x.shape)
            return x.flip(-1)

    x = np.random.RandomState(5).randn(32, 9, 500).astype("f")
    out = flow.matched_1d_overlap_add(x, Probe())
    assert shapes == [(256, 1, 1, 500), (32, 1, 1, 500)]
    assert np.max(np.abs(out - x[..., ::-1])) < 1e-6


def test_per_channel_scaling():
    clean = torch.randn(10, 9, 500) * torch.arange(1, 10)[None, :, None]
    noisy = clean + torch.randn_like(clean)
    c, n, unit = flow.normalize_windows(clean, noisy, "per_channel")
    for value in (n, unit):
        torch.testing.assert_close(value.std(-1), torch.ones(10, 9), atol=1e-4, rtol=0)
    torch.testing.assert_close(c, clean / noisy.std(-1, keepdim=True))


@pytest.mark.parametrize("task,channels,width,accum,micro", [
    ("ssvep", 9, 500, 2, 216), ("mi", 22, 256, 4, 264), ("emotion", 28, 256, 6, 224)])
def test_a4_batch(task, channels, width, accum, micro, tmp_path):
    recipe = flow.Ablation("A4_1d_matched", task, tmp_path)
    x = np.ones((48, channels, width), dtype="f")
    x[:, 0] = 100
    pool = SimpleNamespace(sample_batch=lambda **kwargs: (x, x))
    assert recipe.accum == accum
    for t in recipe.batch_tensors(pool, "cpu"):
        assert t.shape == (48 * channels, 1, 1, width)
        assert [len(chunk) for chunk in t.chunk(accum)] == [micro] * accum
        assert float(t[0, 0, 0, 0] / t[1, 0, 0, 0]) == pytest.approx(100, abs=1e-4)


def test_deap_round_trip_and_training(tmp_path):
    recipe = flow.Ablation("A3_mc_resamp256", "emotion", tmp_path)
    assert (recipe.hz, recipe.window) == (256., 512)
    t = np.arange(256) / 128
    x = np.tile(np.sin(2 * np.pi * 11 * t), (48, 28, 1)).astype("f")
    pool = SimpleNamespace(sample_batch=lambda **kw: (x, x))
    c, n, unit = recipe.batch_tensors(pool, "cpu")
    assert c.shape == n.shape == unit.shape == (48, 1, 28, 512)
    up = flow.resample_deap(x, 128, 256)
    down = flow.resample_deap(up, 256, 128)
    assert up.shape == (48, 28, 512) and down.shape == x.shape
    for y, hz in ((up, 256), (down, 128)):
        assert np.fft.rfftfreq(y.shape[-1], 1 / hz)[abs(np.fft.rfft(y[0, 0])).argmax()] == 11
    model = flow.RectifiedFlowDenoiser(28, window_size=512)
    den = flow.AblationDenoiser(model)
    den.resample = True
    with patch.object(den, "_run_batch", side_effect=lambda arr: arr) as run:
        result = den(x[:1], sfreq=128)
        assert run.call_args.args[0].shape == (1, 28, 512)
        np.testing.assert_allclose(result, down[:1], atol=1e-6)


def test_shared_decoder_crops_and_logits():
    torch.manual_seed(42)
    trials = np.random.RandomState(7).randn(40, 9, 1536).astype("f")
    decoders = {}
    for name in full.DECODERS:
        if name.endswith("CNNFormer"):
            clf = cnn.CNNFormerClassifier(device="cpu")
            clf._model = cnn.CNNFormerNet(win_points=256).eval()
        else:
            clf = ss.SSVEPformerClassifier(device="cpu")
            clf._model = ss.SSVEPformerNet().eval()
            assert clf.band_hz == (8., 64.)
        decoders[name] = clf
    with patch.object(ss, "filter_trials_band", wraps=ss.filter_trials_band) as single, \
         patch.object(cnn, "filter_sub_bands", wraps=cnn.filter_sub_bands) as multi:
        cached = full.cached_logits(decoders, trials)
        assert single.call_count == multi.call_count == 1
    for name, clf in decoders.items():
        assert np.max(np.abs(cached[name] - clf._logits_numpy(trials))) < 1e-6
    labels = np.arange(40)
    scores = full.predict_cached(decoders, trials, labels)
    legacy = {key: (decoders[name], "cpu") for name, key in full.HISTORICAL.items()}
    ref = predict_decoders(legacy, trials, labels, ROOT)
    for name, key in full.HISTORICAL.items():
        assert scores[name] == ref[key]


def test_decoder_sets_and_holm():
    expected = {"SSVEPformer", "CNNFormer"}
    summary.assert_decoder_sets(expected, expected)
    for a, b in [(expected, {"CNNFormer"}), (expected, expected | {"FBCCA"}), (set(), set())]:
        with pytest.raises(AssertionError):
            summary.assert_decoder_sets(a, b)
    rows = [dict(model=m, p=.001 * (i + 1)) for i, m in enumerate(full.MODELS)]
    summary.holm(rows)
    assert rows[0]["q"] == pytest.approx(.018)
    assert np.all(np.diff([r["q"] for r in rows]) >= 0)


def test_read_only_decoder_manifests_and_path_guards(tmp_path_factory):
    # Keep the real checkpoint layout without pytest's long per-test directory name.
    tmp_path = tmp_path_factory.mktemp("tb")
    import run_ssvep_artifact_eval as runtime
    import run_mi_v2_artifact_eval as mi

    assert callable(runtime._load_split) and callable(mi._predict_metrics)
    folders = {"": (None, ["frozen_clean/none/CNNFormer"]),
               "_loso": (None, ["frozen_clean/none/SSVEPformer"]),
               "_protocols": (None, ["noise_augmented/none/CNNFormer"])}
    for arm, spec in full.ARMS.items():
        folders["_p2_" + spec.suffix] = (arm, ["noise_augmented/none/" + k for k in spec.models])
    for suffix, (arm, keys) in folders.items():
        base = tmp_path / ("results_ssvep_artifact_eval_win1p0" + suffix)
        folder = base / full.DATASET / "cross_block" / "S01"
        manifest = dict(arm=arm, subject="S01", dataset=full.DATASET, status="complete", training={})
        for key in keys:
            file = folder / "classifier_checkpoints" / key / "classifier.pkl"
            file.parent.mkdir(parents=True)
            payload = pickle.dumps(SimpleNamespace(_model=torch.nn.Identity(), source=(suffix, key)))
            file.write_bytes(payload)
            manifest["training"][key] = dict(checkpoint=dict(
                path=file.name, sha256=hashlib.sha256(payload).hexdigest()))
        (folder / "manifest.json").write_text(json.dumps(manifest))
        if not arm:
            with pytest.raises(ValueError, match="Protected"):
                flow.Ablation("A1_mc_nospec", "ssvep", folder)
    for tag in (full.BASE, full.CLASSICAL):
        with pytest.raises(ValueError, match="Protected"):
            full.shard_path(tmp_path / tag, "ASR", "S01")
    before = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    loaded = full.load_decoders(tmp_path, "S01", "cpu")
    assert set(loaded) == set(full.DECODERS)
    assert len({clf.source for clf in loaded.values()}) == 8
    assert all(not clf._model.training for clf in loaded.values())
    assert before == {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}


def test_full_sweep_resume_and_parity(tmp_path, monkeypatch):
    import run_snr10_benchmark as v21

    x = np.zeros((40, 9, 1536), dtype="f")
    b = dict(X_test=x, sfreq=256., y_test=np.arange(40), channels=list(range(9)), fold_seed=42)
    args = SimpleNamespace(out_dir=tmp_path, legacy_root=tmp_path, models=["ASR", "SimpleCNN"],
                           ddim_steps=25, ddim_eta=1., ddim_k_avg=2)
    calls = []

    class Identity:
        def __call__(self, arr, **kwargs):
            calls.append(kwargs["artifact_type"])
            return arr

        def count_parameters(self):
            return 0

    def noises(runtime, clean, arts, seed, hz, channels, *, inband):
        assert inband and seed == 42
        return [(a, x) for a in (*arts, "EOG+EMG")]

    monkeypatch.setattr(v21, "load_ssvep_subject_bundle", lambda *a, **kw: b)
    monkeypatch.setattr(v21, "seeded_test_noises", noises)
    monkeypatch.setattr(full, "load_decoders", lambda *a: {})
    monkeypatch.setattr(full, "frozen_model", lambda *a: Identity())
    monkeypatch.setattr(full, "predict_cached", lambda *a: {
        d: dict.fromkeys(full.METRICS, .3) for d in full.DECODERS})
    for _ in range(2):
        full.evaluate_subject(args, v21, None, "S01", "cpu")
    assert len(calls) == 2 * 45
    for model in args.models:
        path = full.shard_path(tmp_path, model, "S01")
        assert "_ssvep_p2full" in str(path)
        data = json.loads(path.read_text())
        assert len(list(summary.reduce_unit(data))) == 35
        old = deepcopy(data)
        for _, panel in full.score_panels(old):
            for name, key in full.HISTORICAL.items():
                panel[key] = panel.pop(name)
        summary.check_parity(data, old)
        old["clean"][full.HISTORICAL["p1_SSVEPformer"]]["accuracy"] += 2e-6
        with pytest.raises(ValueError, match="Parity"):
            summary.check_parity(data, old)
        data["clean"]["p1_CNNFormer"]["macro_f1"] = float("nan")
        with pytest.raises(ValueError):
            full.validate(data, model, "S01")
        del data["composite_inband_8_80"][full.COMPOSITE[-1]]
        with pytest.raises(ValueError):
            list(full.score_panels(data))


def test_split_and_checkpoint(tmp_path, monkeypatch):
    a = flow.Ablation("A4b_1d_matched_nospec", "ssvep", tmp_path)
    with pytest.raises(AssertionError):
        a.check_split(["S01"], ["S01"])
    a.check_split([("beta", "S01")], [("bench", "S01")])
    kwargs = dict(task="ssvep", n_channels=9, window_size=500, sfreq=250., passband_hz=(6., 90.),
                  device="cpu", steps=1, tag="synthetic", ckpt_path=a.directory / "model.pt")
    with pytest.raises(AssertionError):
        a.train(SimpleNamespace(artifact_partition="test"), **kwargs)
    # Use the real optimizer and checkpoint format with a compact network on CPU.
    backbone = flow.RectifiedFlowDenoiser
    monkeypatch.setattr(flow, "RectifiedFlowDenoiser", lambda **kw: backbone(
        **kw, pre_channels=4, base_channels=4, num_transformer_layers=1,
        dim_feedforward=16, nhead=2))
    a.batch = 2
    x = np.random.RandomState(12).randn(2, 9, 500).astype("f")
    pool = SimpleNamespace(artifact_partition="train", sample_batch=lambda **kw: (x, x + .2))
    den, stats = a.train(pool, **kwargs)
    restored, meta = a.train(None, **kwargs)
    assert meta["reused_ckpt"] and stats["spec_weight"] == 0
    assert not restored.per_channel_fallback and restored.model.n_channels == 1
    np.testing.assert_array_equal(den(x, sfreq=256.), restored(x, sfreq=256.))
    with pytest.raises(ValueError, match="mismatch"):
        a.train(None, **dict(kwargs, seed=99))


def test_resume_interrupted_mc_spectral_training(tmp_path, monkeypatch):
    class Pool:
        artifact_partition = "train"

        def __init__(self, interrupt=False):
            self.rng = np.random.RandomState(44)
            self.interrupt = interrupt
            self.calls = 0

        def sample_batch(self, batch_size, p_clean):
            self.calls += 1
            if self.interrupt and self.calls == 2:
                raise InterruptedError
            x = self.rng.randn(batch_size, 22, 256).astype("f")
            return x, x + .3

    backbone = flow.RectifiedFlowDenoiser
    monkeypatch.setattr(flow, "RectifiedFlowDenoiser", lambda **kw: backbone(
        **kw, pre_channels=4, base_channels=4, num_transformer_layers=1,
        dim_feedforward=16, nhead=2))
    monkeypatch.setattr(flow, "SAVE_INTERVAL", 1)
    recipe = flow.Ablation("A2_mc_perchnorm", "mi", tmp_path)
    recipe.check_split(["A01"], ["A02"])
    recipe.batch = 2
    path = recipe.directory / "ckpts/A02.pt"
    config = dict(task="mi", n_channels=22, window_size=256, sfreq=256., passband_hz=(.5, 45.),
                  device="cpu", steps=2, tag="synthetic", ckpt_path=path, seed=44)
    with pytest.raises(InterruptedError):
        recipe.train(Pool(interrupt=True), **config)
    assert path.with_suffix(".progress.pt").exists() and not path.exists()
    pool = Pool()
    resumed, _ = recipe.train(pool, **config)
    assert pool.calls == 1 and not path.with_suffix(".progress.pt").exists()
    fresh, _ = recipe.train(Pool(), **dict(config, ckpt_path=path.with_name("fresh.pt")))
    for left, right in zip(resumed.model.parameters(), fresh.model.parameters()):
        torch.testing.assert_close(left, right, atol=0., rtol=0.)


@pytest.mark.parametrize("task,width,hz", [("ssvep", 512, 256), ("mi", 512, 256), ("emotion", 256, 128)])
def test_bridge_recipe(task, width, hz, tmp_path):
    recipe = flow.Ablation("A5_1d_bridge", task, tmp_path)
    assert (recipe.batch, recipe.spec, recipe.hz, recipe.window) == (64, 0., hz, width)
    x = np.random.RandomState(1).randn(16, flow.CHANNELS[task], width).astype("f")
    pool = SimpleNamespace(rng=np.random.RandomState(2), sample_batch=lambda **kwargs: (x, x + .1))
    c, n, unit = recipe.batch_tensors(pool, "cpu")
    assert c.shape == n.shape == unit.shape == (64, 1, 1, width)
    for tensor in (n, unit):
        torch.testing.assert_close(tensor.std(-1), torch.ones(64, 1, 1), atol=1e-4, rtol=0)


def test_factorial_contrasts():
    d = {name: np.arange(5.) + i ** 2 for i, name in enumerate(
        ("R0", "R1", "A1", "A2", "A3", "A4", "A4b", "A4c", "A5", "A6"))}
    effects = {name: b - a for name, _, _, a, b in ablation.contrasts("ssvep", d)}
    np.testing.assert_array_equal(effects["channel × spectrum"], d["R0"] - d["A1"] - d["A4"] + d["A4b"])
    np.testing.assert_array_equal(effects["channel × normalization"], d["R0"] - d["A2"] - d["A4"] + d["A4c"])
    parts = [b - a for name, _, _, a, b in ablation.contrasts("emotion", d) if name == "DEAP decomposition"]
    np.testing.assert_array_equal(sum(parts), d["R1"] - d["R0"])


def test_legacy_noise_banks_with_preloaded_runtime(tmp_path, monkeypatch):
    import run_snr10_benchmark as v21
    import stage23_common as common
    import train_eval_ssvep_denoflow as ssvep
    from train_eval_cross_task_denoflow import MINoisePool

    runtime = ROOT / "src/mtb_eeg/_runtime"
    monkeypatch.setattr(sys, "path", [str(runtime), *sys.path])
    for name in ("utils.noise_injector_v2", "utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import utils.noise_injector_v2 as bundled
    assert Path(bundled.__file__).parent == runtime / "utils"
    legacy = tmp_path / "legacy"
    source = legacy / "denoisers/noise_source"
    source.mkdir(parents=True)
    rng = np.random.RandomState(7)
    for art in (*full.ARTIFACTS, "EEG", "PLI"):
        np.save(source / f"{art}_all_epochs.npy", rng.randn(30, 512).astype("f"))
    assert common.resolve_noise_dir(legacy) == source
    channels = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]
    x = rng.randn(40, 9, 1536).astype("f")
    rt = SimpleNamespace(_stable_seed=lambda *a: 21)
    noises = dict(v21.seeded_test_noises(rt, x[:2], full.ARTIFACTS, 1, 256., channels,
                                         noise_dir=source))
    assert all(np.std(noises[a]) > 0 for a in full.ARTIFACTS)
    b = dict(X_test=x, y_test=np.arange(40), sfreq=256., channels=channels, fold_seed=42,
             X_fit=x[:2], y_fit=np.arange(2), stim_onset_s=.5, stim_len_s=5.)
    monkeypatch.setattr(ssvep, "list_ssvep_subjects", lambda *a: ["S01"])
    monkeypatch.setattr(ssvep, "load_ssvep_subject_bundle", lambda *a, **kw: b)
    for pool in (ssvep.FastMultiArtifactTrainerPool(legacy, "test"),
                 MINoisePool([x[:2]], channels, legacy),
                 v21.AlignedMINoisePool([x[:2]], channels, legacy)):
        assert all(len(pool.art_pb[a]) and pool.art_pb[a].std() > 0 for a in full.ARTIFACTS)

    # Force an already imported bundled package, then a legacy module with a bad default.
    (legacy / "utils").mkdir()
    (legacy / "utils/__init__.py").touch()
    (legacy / "utils/noise_injector_v2.py").write_text(
        Path(bundled.__file__).read_text(encoding="utf-8") + '\n_NOISE_DIR = Path("missing")\n',
        encoding="utf-8")
    args = SimpleNamespace(legacy_root=legacy, mtb_root=ROOT, gpu=0, out_dir=tmp_path,
                           models=["WaveletBayes"], ddim_steps=25, ddim_eta=1., ddim_k_avg=2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    common.setup_device(args)
    import utils.noise_injector_v2 as selected
    assert Path(selected.__file__).parent == legacy / "utils"
    assert sys.path.index(str(legacy)) < sys.path.index(str(runtime))
    monkeypatch.setattr(v21, "load_ssvep_subject_bundle", lambda *a, **kw: b)
    monkeypatch.setattr(full, "load_decoders", lambda *a: {})
    monkeypatch.setattr(full, "predict_cached", lambda *a: {})
    observed = {}

    def collect(clean, noise_iter, *args):
        observed.update(noise_iter)
        return {}, {}

    monkeypatch.setattr(v21, "prepare_conditions", collect)
    monkeypatch.setattr(full, "complete", lambda *a: bool(observed))
    full.evaluate_subject(args, v21, rt, "S01", "cpu")
    assert all(observed[a].std() > 0 for a in full.ARTIFACTS)
