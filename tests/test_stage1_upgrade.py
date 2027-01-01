"""Offline SSVEP Stage 1 checks. All cache, noise and shard files are synthetic."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "src/mtb_eeg/_runtime"),
                *(str(ROOT / "scripts" / d) for d in
                  ("phase10_reviewer", "phase9_snr10_v21", "phase3", "phase2"))]
import compare_ssvep_gate0 as gate
import train_ssvep_p2_decoders as p2
from snr10_pools import sample_1d_windows_v21
from utils.noise_injector_v2 import NoiseInjectorV2


def test_native_spectrum_and_legacy_shift():
    def peak(native):
        w = 512 if native else 500
        sine = np.sin(2 * np.pi * 10 * np.arange(w) / 256)
        trials = np.tile(sine, (4, 1, 1))
        pool = SimpleNamespace(rng=np.random.RandomState(0), stim_bounds=[],
                               sample_batch=lambda **kw: (trials, trials, None, None))
        clean, noisy = sample_1d_windows_v21(pool, 2, resample_250_to_256=not native)
        assert clean.shape == (2, 512)
        np.testing.assert_array_equal(clean, noisy)
        # Zero-pad to resolve the sub-bin shift at 10 Hz.
        spectrum = np.abs(np.fft.rfft(clean[0] * np.hanning(512), n=65536))
        return np.argmax(spectrum) * 256 / 65536

    assert peak(True) == pytest.approx(10.0, abs=.005)
    assert peak(False) == pytest.approx(10 * 125 / 128, abs=.005)


def test_subject_ranges_and_loso():
    assert p2.parse_subjects("S01-S18") == list(p2.SUBJECTS[:18])
    assert p2.parse_subjects("S01,S03-S04,S04,S35") == ["S01", "S03", "S04", "S35"]
    for invalid in ("S00", "S36", "S03-S01", "../S01"):
        with pytest.raises(ValueError):
            p2.parse_subjects(invalid)
    for target in p2.SUBJECTS:
        train = p2.train_subjects(target, "SSVEPformer")
        assert len(train) == 34 and target not in train
        assert set(train) | {target} == set(p2.SUBJECTS)
        assert p2.train_subjects(target, "CNNFormer") == [target]
    for arm in p2.ARMS:
        args = p2.parse_args(["--arm", arm, "--subjects", "S02"])
        assert args.models == (("SSVEPformer",) if arm == "c1_legacy_broadband" else p2.MODELS)
        assert args.skip_existing and args.subjects == ["S02"]


@pytest.fixture
def injector(tmp_path):
    directory = tmp_path / "denoisers" / "noise_source"
    directory.mkdir(parents=True)
    rng = np.random.RandomState(10)
    for art in (*p2.ARTIFACTS, "EEG", "PLI"):
        np.save(directory / f"{art}_all_epochs.npy", rng.randn(50, 512).astype(np.float32))
    channels = ["Pz", "PO5", "PO3", "POz", "PO4", "PO6", "O1", "Oz", "O2"]
    train, digest = p2.build_injector(tmp_path, channels)
    assert len(digest) == 64
    assert train.seed == 42 and train.split_seed == 1 and train.artifact_partition == "train"
    test = NoiseInjectorV2(noise_dir=directory, artifact_partition="test", seed=42, split_seed=1)
    for art in p2.ARTIFACTS:
        assert set(train._artifact_indices[art]).isdisjoint(test._artifact_indices[art])
    return train


@pytest.mark.parametrize("name", p2.ARMS)
def test_static_mix_and_subject_calibration(name, injector):
    arm = p2.ARMS[name]
    sos = butter(4, [8, 80], btype="bandpass", fs=256, output="sos")
    for seed, scale in ((19, .02), (31, 50)):
        clean = (scale * np.random.RandomState(seed).randn(160, 9, 1536)).astype(np.float32)
        mixed, counts = p2.mix_subject(clean, injector, arm, seed)
        info = p2.mix_summary(counts, len(clean))
        assert mixed.shape == clean.shape
        assert np.all(mixed == clean, axis=(1, 2)).sum() == 80
        assert info["clean_count"] == info["noisy_count"] == 80
        assert info["artifact_counts"] == dict(EOG=20, EMG=20, ECG=20, motion=20)
        assert {a for a, _ in counts} == {"EOG", "EMG", "ECG", "motion"}
        assert len(counts) == 4 * len(arm.snrs)
        assert max(counts.values()) - min(counts.values()) <= 1
        for art, snr, idx, noise_seed in p2.assignments(len(clean), arm, seed):
            x = clean[idx]
            if arm.inband:
                power = lambda z: np.mean(sosfiltfilt(sos, z, axis=-1) ** 2)
                measured = 10 * np.log10(power(x) / power(mixed[idx] - x))
                assert abs(measured - snr) < .05
            else:
                component = injector.inject_dB(x, art, snr_db=[snr], seed=noise_seed)["noise"]
                np.testing.assert_array_equal(mixed[idx], x + component)


def test_cnnformer_test_block_excluded(tmp_path, injector):
    # A sentinel in block 5 must never reach the model or the mixing code.
    data = {}
    for split, n in (("fit", 160), ("val", 40), ("test", 40)):
        data["X_" + split] = np.random.RandomState(n).randn(n, 9, 1536).astype(np.float32)
        data["y_" + split] = np.tile(np.arange(40), n // 40)
    data["X_test"].fill(np.nan)
    meta = dict(cache_identity={"subject": "S01"}, channels=injector.channel_names, sfreq=256.,
                fit_blocks=[0, 1, 2, 3], val_block=4, test_block=5)
    runtime = SimpleNamespace(_load_split=lambda args: (data, meta),
                              _stable_seed=lambda seed, subject, split: seed + int(split == "val"))
    (x, y, xv, yv), info = p2.training_data(runtime, tmp_path, "S01", "CNNFormer",
                                            p2.ARMS["primary_inband_5_0_5"], 11)
    assert len(x) == len(y) == 160 and len(xv) == len(yv) == 40
    assert np.isfinite(x).all() and np.isfinite(xv).all()
    assert info["noisy_count"] == 80 and info["validation"]["noisy_count"] == 20
    meta["val_block"] = 5
    with pytest.raises(ValueError, match="split"):
        p2.training_data(runtime, tmp_path, "S01", "CNNFormer", p2.ARMS["c2_inband_snr10"], 11)


@pytest.mark.parametrize("native", [False, True])
def test_gate0_cli_sampling(monkeypatch, tmp_path, native):
    import run_snr10_benchmark as runner

    argv = ["benchmark", "--task", "ssvep", "--track", "finetuned", "--models", "DenoFlow_1D",
            "--out-dir", str(tmp_path), "--legacy-root", str(tmp_path), "--run-tag", "review"]
    if native:
        argv.append("--ssvep-no-double-resample")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "run_ssvep_artifact_eval", SimpleNamespace())
    monkeypatch.setattr(runner, "list_ssvep_subjects", lambda *a: ["S01"])
    monkeypatch.setattr(runner, "AlignedSSVEPNoisePool", lambda *a, **kw: kw)

    class Sampled(Exception):
        pass

    def check_sample(pool, batch_size, **kwargs):
        assert pool["window_size"] == (512 if native else 500)
        assert pool["expected_sfreq"] == (256.0 if native else None)
        assert kwargs["resample_250_to_256"] is (not native)
        raise Sampled

    monkeypatch.setattr(runner, "sample_1d_windows_v21", check_sample)
    monkeypatch.setattr(runner, "finetune_v21_clean_reg", lambda model, sample, **kw: sample(2))
    with pytest.raises(Sampled):
        runner.main()
    if native:
        argv[argv.index("review")] = gate.BASE
        with pytest.raises(SystemExit):
            runner.main()
        assert not (tmp_path / gate.BASE).exists()


def test_loso_uses_all_source_blocks_without_validation(tmp_path, injector, monkeypatch):
    # Shrink the cohort for this integration test. The full roster is checked above.
    monkeypatch.setattr(p2, "SUBJECTS", ("S01", "S02", "S03"))
    loaded = []

    def load(args):
        loaded.append(args.subject)
        data = {}
        for part, blocks in (("fit", [0, 1, 2, 3]), ("val", [4]), ("test", [5])):
            data[f"y_{part}"] = np.repeat(blocks, 40)
            data[f"X_{part}"] = np.random.RandomState(12).randn(40 * len(blocks), 9, 1536).astype("f")
        return data, dict(cache_identity={"subject": args.subject}, channels=injector.channel_names,
                          sfreq=256., fit_blocks=[0, 1, 2, 3], val_block=4, test_block=5)

    runtime = SimpleNamespace(_load_split=load, _stable_seed=lambda seed, s, split: seed + int(s[1:]))
    (x, y, xv, yv), info = p2.training_data(runtime, tmp_path, "S02", "SSVEPformer",
                                            p2.ARMS["c2_inband_snr10"], 14)
    assert loaded == info["train_subjects"] == ["S01", "S03"]
    assert info["excluded_subject"] == "S02" and xv is None and yv is None
    assert len(x) == 480 and info["noisy_count"] == info["clean_count"] == 240
    np.testing.assert_array_equal(np.bincount(y), [80] * 6)


def test_resume_checks_manifest_and_checkpoint(tmp_path_factory, monkeypatch):
    # Keep the real checkpoint layout without pytest's long per-test directory name.
    tmp_path = tmp_path_factory.mktemp("tb")
    from contextlib import nullcontext
    import hashlib

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def dump(model, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(model)
        return {"path": path.name, "sha256": digest(path)}

    calls = []

    def train(runtime, args, target, model, device):
        calls.append(model)
        return b"synthetic classifier", {"classifier": model}

    monkeypatch.setitem(sys.modules, "utils.prepared_cache_v4",
                        SimpleNamespace(exclusive_lock=lambda *a, **kw: nullcontext()))
    monkeypatch.setattr(p2, "train_one", train)
    runtime = SimpleNamespace(sha256_file=digest, _atomic_pickle_dump=dump,
                              atomic_json_dump=lambda d, p: p.write_text(json.dumps(d)))
    args = p2.parse_args(["--legacy-root", str(tmp_path), "--arm", "c1_legacy_broadband"])
    p2.run_subject(runtime, args, "S01", "cpu")
    p2.run_subject(runtime, args, "S01", "cpu")
    assert calls == ["SSVEPformer"]
    folder = tmp_path / "results_ssvep_artifact_eval_win1p0_p2_c1_broadband/ssvep_bench/cross_block/S01"
    ckpt = folder / "classifier_checkpoints/noise_augmented/none/SSVEPformer/classifier.pkl"
    ckpt.write_bytes(b"corrupted")
    p2.run_subject(runtime, args, "S01", "cpu")
    assert ckpt.read_bytes() == b"synthetic classifier"
    (folder / "manifest.json").write_bytes(b"")
    p2.run_subject(runtime, args, "S01", "cpu")
    assert len(calls) == 3


def shard(model, subject, fixed, change):
    def scores(p1, p2):
        return {key: {"balanced_accuracy": value} for key, value in (
            ("frozen_clean/none/CNNFormer", p1),
            ("frozen_clean/none/SSVEPformer", p1 + .1),
            ("frozen_clean/none/FBCCA", float(fixed)),
            ("noise_augmented/none/CNNFormer", p2))}

    def entry(delta):
        return {"noisy": scores(.3, .4), "denoised": scores(.35 + delta, .45 - .02 * fixed)}

    return dict(schema_version="mtb-eeg-v21-snr10-ssvep-inband", status="complete",
                model=model, subject=subject, ssvep_no_double_resample=fixed,
                clean=scores(.75, .8), clean_preservation={"metrics": scores(.75 - .03 * fixed, .8)},
                inband_8_80={f"{a}_{s:.1f}dB": entry(change if a == "motion" else 0.)
                             for a in gate.ARTIFACTS for s in gate.SNR_10},
                composite_inband_8_80={f"EOG+EMG_{s:.1f}dB": entry(.04 * fixed)
                                       for s in gate.COMP_SNRS})


@pytest.mark.parametrize("change,decision", [(.04, "BRANCH_B"), (.05, "BRANCH_A")])
def test_gate0(tmp_path, capsys, change, decision):
    for fixed in (False, True):
        tag = gate.BASE + ("_ssvep_fix256" if fixed else "")
        for model in ("DenoFlow_1D", "Diff_ADN"):
            folder = tmp_path / "runs" / "phase9_snr10_v21" / tag / "ssvep_ssvep_bench" / model
            folder.mkdir(parents=True)
            for subject in gate.SUBJECTS:
                delta = change if fixed and model == "Diff_ADN" else 0.
                data = shard(model, subject, fixed, delta)
                (folder / f"{subject}.json").write_text(json.dumps(data))
    output = tmp_path / "summary.json"
    gate.main(["--mtb-root", str(tmp_path), "--out-json", str(output)])
    assert capsys.readouterr().out.strip().endswith(f"DECISION: {decision}")
    summary = json.loads(output.read_text())
    assert summary["n"] == 35 and summary["decision"] == decision
    stats = summary["models"]["Diff_ADN"]
    assert stats["P1_gain"]["delta_pp"] == pytest.approx(change * 25)
    assert stats["P1_gain"]["ci95_pp"] == pytest.approx([change * 25] * 2)
    assert stats["P1_gain"]["p"] < .001
    assert stats["P2_gain"]["delta_pp"] == -2
    assert stats["P1_clean"]["delta_pp"] == -3
    assert stats["P1_composite"]["delta_pp"] == 4
    assert stats["P1_motion"]["delta_pp"] == pytest.approx(change * 100)
    assert stats["P1_EOG"]["p"] == 1
    del data["inband_8_80"]["motion_2.0dB"]
    path = folder / "S35.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="motion_2.0dB"):
        gate.read_metrics(path, True)
