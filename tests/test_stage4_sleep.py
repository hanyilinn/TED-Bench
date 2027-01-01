"""Offline checks for decoder100_v2 and the uniform MASS comparison."""
import csv
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import resample_poly
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / d) for d in ("src", "src/mtb_eeg/_runtime", "scripts/phase9_snr10_v21",
                                         "scripts/phase10_reviewer")]
import reviewer_options as opts
import run_snr10_benchmark as runner
import snr10_test_noise as noise
import summarize_sleep_v2 as summary
from sleep_v2 import ODD_FOLDS, person_matrices, stage_f1
from train_eval_cross_task_denoflow import SleepNoisePool


def to100(x):
    return resample_poly(x.astype("f"), 25, 64, axis=-1)


def test_ac_calibration_with_dc():
    rng = np.random.RandomState(5)
    clean = (rng.randn(130, 3000) + 12).astype("f")
    raw = (rng.randn(130, 1, 7680) + 500).astype("f")
    scaled = noise.calibrate_decoder100_v2(clean, raw, to100)
    for db in (-7, 0, 2):
        actual = 20 * np.log10(clean.std(-1) / to100(scaled[:, 0] * 10**(-db / 20)).std(-1))
        assert np.max(abs(actual - db)) < .01
    with pytest.raises(ValueError):
        noise.calibrate_decoder100_v2(clean[:1], np.zeros_like(raw[:1]), to100)


def test_ac_composite():
    rng = np.random.RandomState(8)
    clean = rng.randn(4, 1, 7680).astype("f")
    clean100 = to100(clean[:, 0])
    eog = rng.randn(*clean.shape).astype("f")
    emg = (rng.randn(*clean.shape) + .4 * eog).astype("f") * 20
    parts = [("EOG", eog), ("EMG", emg), ("EOG+EMG", eog + emg)]
    bank, baseline = noise.prepare_conditions(
        clean, parts, lambda x: to100(x[:, 0]), [0.], [-5.],
        lambda n: noise.calibrate_decoder100_v2(clean100, n, to100), remix_composite=True)
    mixed = baseline["EOG+EMG_-5.0dB"] - clean100
    db = 20 * np.log10(clean100.std(-1) / mixed.std(-1))
    assert np.max(abs(db + 5)) < .01
    for i, epoch in enumerate(mixed):
        components = np.stack([to100(bank[a][i, 0]) for a in ("EOG", "EMG")], axis=1)
        weights = np.linalg.lstsq(components, epoch, rcond=None)[0]
        np.testing.assert_allclose(components @ weights, epoch, atol=1e-5)
        powers = (components * weights).var(axis=0)
        assert abs(powers[0] / powers.sum() - .5) < .01


@pytest.mark.parametrize("pool_cls", [SleepNoisePool, runner.AlignedSleepNoisePool])
def test_train_inband_offset(tmp_path, pool_cls, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    source = tmp_path / "denoisers/noise_source"
    source.mkdir(parents=True)
    t = np.arange(512) / 256
    waves = np.tile(np.sin(2*np.pi*16*t) + 3*np.sin(2*np.pi*88*t), (20, 1)).astype("f")
    for art in (*runner.ARTIFACTS, "EEG", "PLI"):
        np.save(source / f"{art}_all_epochs.npy", waves)
    offsets = []
    for flag in (False, True):
        pool = pool_cls(waves, tmp_path, sleep_train_inband_rms=flag)
        segment, rms = pool._sample_1d_noise("EMG", 512)
        offsets.append(abs(20 * np.log10(segment.std() / rms)))
        assert pool.sample_batch(3)[0].shape == (3, 1, 512)
    assert offsets[1] < .01 and offsets[0] - offsets[1] > 4


def test_person_f1_missing_classes():
    y = np.array([0, 0, 2, 3, 0, 3, 1])
    pred = np.array([0, 2, 2, 0, 3, 3, 1])
    macro = f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)
    cm = person_matrices(y, pred, np.array([7]*3 + [12]*4), macro)
    assert set(cm) == {"7", "12"}
    counts = np.asarray(list(cm.values()))
    assert counts.shape == (2, 5, 5) and counts.dtype.kind == "i"
    assert abs(stage_f1(counts.sum(axis=0)).mean() - macro) < 1e-6


@pytest.mark.parametrize("mode", ["nominal256", "decoder100", "decoder100_v2"])
def test_sleep_run_native_and_metadata(mode, tmp_path_factory, monkeypatch):
    # Keep the real checkpoint layout without pytest's long per-test directory name.
    tmp_path = tmp_path_factory.mktemp("tb")
    monkeypatch.setattr(sys, "path", sys.path.copy())
    rng = np.random.RandomState(42)
    raw, y = rng.randn(10, 3000).astype("f"), np.arange(10) % 5
    rec_ids = np.repeat([0, 1], [4, 6])
    rt = SimpleNamespace(
        _resolve_split=lambda *a: {"entry": {"test_persons": [9, 21]}},
        _recordings_of_persons=lambda *a: ["01-03-0009-PSG", "01-03-0021-PSG"],
        _to256=lambda x: resample_poly(x, 64, 25, axis=-1), _to100=to100,
        BASE_SPLIT_SEED=42, _stable_seed=lambda *a: 42, _pickle_load_cpu=lambda p: object(),
        _to_device=lambda *a: None, _predict_proba=lambda *a: np.eye(5)[y])
    cp = (tmp_path / "results_sleep_artifact_eval_v1/mass_ss3/subject_wise/fold_01"
          / "classifier_checkpoints/frozen_clean/none/AttnSleep/classifier.pkl")
    cp.parent.mkdir(parents=True)
    cp.touch()
    monkeypatch.setitem(sys.modules, "run_sleep_artifact_eval", rt)
    helper = SimpleNamespace(load_test_only=lambda *a: (raw, y, rec_ids))
    monkeypatch.setattr(runner, "_load_mod", lambda *a: helper)
    monkeypatch.setattr(runner, "SNR_10", (0.,))
    monkeypatch.setattr(runner, "COMP_SNRS", (0.,))
    monkeypatch.setattr(runner, "_pack_rf", lambda *a: {})
    monkeypatch.setattr(runner, "seeded_test_noises", lambda r, x, *a: [
        (art, rng.randn(*x.shape).astype("f")) for art in ("EOG", "EMG", "EOG+EMG")])
    calls = []

    def capture(self, x, sfreq, **kwargs):
        calls.append((self.name, sfreq, x.shape))
        return x

    for cls in (runner.WaveletBayesDenoiser, runner.BandpassNotchDenoiser):
        monkeypatch.setattr(cls, "denoise", capture)
    args = SimpleNamespace(task="sleep", track="classical", models=["WaveletBayes", "BandpassNotch"],
                           run_tag="test", legacy_root=tmp_path, mtb_root=ROOT, out_dir=tmp_path,
                           folds="fold_01", gpu=0, sleep_snr_calib=mode, ckpt_run_tag=None,
                           clean_only=False, explicit_sleep_calibration=True, fixed_by_model={},
                           eval_artifacts=("EOG", "EMG"), composite_snrs=(0.,), sleep_train_inband_rms=False)
    runner.run_sleep(args, "cpu")
    v2 = mode == "decoder100_v2"
    assert calls == [(m, 100. if v2 else 256., (10, 1, 3000 if v2 else 7680))
                     for m in args.models for _ in range(4)]
    path = tmp_path / "test/sleep_sleepedf2mass/WaveletBayes/fold_01.json"
    data = json.loads(path.read_text())
    assert opts.shard_complete(args, path)
    panels = [data["clean"], data["clean_preservation"]]
    for field in ("conditions", "composite"):
        for entry in data[field].values():
            panels.extend([entry["noisy"], entry["denoised"]])
    for panel in panels:
        score = panel["frozen_clean/none/AttnSleep"]
        if v2:
            cm = score["cm_by_person"]
            assert [np.sum(cm[p]) for p in ("9", "21")] == [4, 6]
        else:
            assert set(score) == {"accuracy", "macro_f1"}
    if v2:
        assert data["test_persons"] == [9, 21] and data["sleep_train_inband_rms"] is False
        args.sleep_train_inband_rms = True
        with pytest.raises(ValueError, match="settings"):
            opts.shard_complete(args, path)
    else:
        assert "test_persons" not in data and "sleep_train_inband_rms" not in data



def test_cli_inband_training_and_legacy_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "run_sleep_artifact_eval", SimpleNamespace(
        _resolve_split=lambda *a: {}, _to256=lambda x: x))
    helper = SimpleNamespace(load_test_only=lambda *a: (np.ones((1, 7680)), None, None))
    monkeypatch.setattr(runner, "_load_mod", lambda *a: helper)
    tag = summary.BASE + summary.SUFFIX
    folder = tmp_path / tag / summary.TASK / "SimpleCNN"
    folder.mkdir(parents=True)
    legacy = folder / "model.pt"
    legacy.write_bytes(b"broadband")
    argv = ["benchmark", "--task", "sleep", "--track", "finetuned", "--models", "SimpleCNN",
            "--legacy-root", str(tmp_path), "--out-dir", str(tmp_path), "--run-tag", tag,
            "--sleep-snr-calib", "decoder100_v2", "--sleep-train-inband-rms"]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(runner, "AlignedSleepNoisePool", lambda *a, **kw: kw)
    visited = []

    def pending(args, path):
        assert opts.metadata(args, "SimpleCNN")["sleep_train_inband_rms"] is True
        visited.append(path.stem)
        return len(visited) < 15

    class TrainingStarted(Exception):
        pass

    def train(model, sample, **kw):
        assert kw["ckpt_path"] == folder / "model_inband.pt"
        assert sample(2)["sleep_train_inband_rms"] is True
        raise TrainingStarted

    monkeypatch.setattr(runner, "shard_complete", pending)
    monkeypatch.setattr(runner, "sample_1d_windows_v21", lambda pool, *a, **kw: pool)
    monkeypatch.setattr(runner, "finetune_v21_clean_reg", train)
    with pytest.raises(TrainingStarted):
        runner.main()
    assert visited == list(ODD_FOLDS) and legacy.read_bytes() == b"broadband"
    argv[argv.index(tag)] = summary.BASE
    with pytest.raises(SystemExit):
        runner.main()


def test_summary_excludes_denoflow():
    assert not any(m.startswith("DenoFlow") for models in summary.METHODS.values() for m in models)


def test_summary_help():
    result = subprocess.run([sys.executable, summary.__file__, "--help"], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0 and "--wave1-only" in result.stdout


def synthetic_panel(ids, hits):
    matrices = {}
    for pid, count in zip(ids, hits):
        cm = np.eye(5, dtype=int) * count + np.roll(np.eye(5, dtype=int), 1, axis=1) * (100 - count)
        matrices[str(pid)] = cm.tolist()
    score = dict(macro_f1=sum(hits)/200, cm_by_person=matrices)
    return {f"{p}/none/{d}": score for p in summary.PROTOCOLS.values() for d in summary.DECODERS}


def test_uniform_k15_integration(tmp_path):
    runs = tmp_path / "runs/phase9_snr10_v21"
    published = tmp_path / "leaderboard/v21_snr10_final/v21_summary_all.csv"
    published.parent.mkdir(parents=True)
    assert ODD_FOLDS == tuple(f"fold_{i:02d}" for i in range(1, 30, 2))
    rank = 0
    with published.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["track", "task", "model", "protocol", "n_units", "gain_pp"])
        for tag, models in summary.METHODS.items():
            for model in models:
                rank += 1
                for prot in summary.PROTOCOLS:
                    writer.writerow([tag, "sleep", model, prot, 5, rank if prot == "P1" else -rank])
                folder = runs / (tag + summary.SUFFIX) / summary.TASK / model
                folder.mkdir(parents=True)
                for i, fold in enumerate(ODD_FOLDS):
                    ids = [i*4 + 1, i*4 + 2]
                    base = synthetic_panel(ids, [30, 30])
                    den = synthetic_panel(ids, [30 + rank + i, 32 + rank + i])
                    cell = dict(noisy=base, denoised=den)
                    data = dict(status="complete", model=model, run_tag=tag + summary.SUFFIX, fold=fold,
                                test_persons=ids, snr_calibration="decoder100_v2",
                                sleep_train_inband_rms=tag == summary.BASE, clean=den, clean_preservation=den,
                                conditions=dict.fromkeys(summary.SINGLES, cell),
                                composite=dict.fromkeys(summary.COMPOSITE, cell))
                    (folder / (fold + ".json")).write_text(json.dumps(data, separators=(",", ":")))

    result = subprocess.run([sys.executable, summary.__file__, "--mtb-root", tmp_path],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = tmp_path / "leaderboard/phase10_reviewer/sleep_v2_k15_summary"
    assert "ICC_fold" in report.with_suffix(".md").read_text(encoding="utf-8")
    with report.with_suffix(".csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (15 + 13) * 2 * 3
    for row in rows:
        assert (row["n"], row["n_persons"]) == ("15", "30")
        if row["condition"] != "singles":
            continue
        assert float(row["kendall_tau_b"]) == pytest.approx(1 if row["protocol"] == "P1" else -1)
        assert float(row["ICC_fold"]) == pytest.approx(38/42)
        for stage in summary.STAGES:
            assert float(row[f"f1_{stage}_pct"]) == pytest.approx(float(row["subject_macro_f1_pct"]))
        size = 13 if row["track"] == summary.ZS else 15
        assert float(row["q"]) == pytest.approx(size * float(row["p"]))
        for prefix in ("", "subject_"):
            assert float(row[prefix+"ci_low_pp"]) < float(row["delta_pp"]) < float(row[prefix+"ci_high_pp"])

    first = runs / (summary.BASE + summary.SUFFIX) / summary.TASK / summary.METHODS[summary.BASE][0]
    path = first / "fold_03.json"
    data = json.loads(path.read_text())
    data["test_persons"] = [1, 2]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="disjoint"):
        summary.main(["--mtb-root", str(tmp_path), "--wave1-only"])
    data["test_persons"] = [5, 6]
    data["conditions"][summary.SINGLES[0]]["noisy"]["frozen_clean/none/AttnSleep"]["macro_f1"] += .001
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="macro_f1"):
        summary.summarize(tmp_path, runs)
    (first / "fold_02.json").write_text("{}")
    with pytest.raises(ValueError, match="odd folds"):
        summary.summarize(tmp_path, runs)
