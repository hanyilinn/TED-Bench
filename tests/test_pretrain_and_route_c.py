"""Offline CPU integration tests for EEGdenoiseNet and Route C."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in (
    "src", "src/mtb_eeg/_runtime", "scripts/phase7_unified_benchmark",
    "scripts/phase9_snr10_v21", "scripts/phase10_reviewer")]
import model_factory as factory
import train_new8_eegdnet as pre
import train_ssvep_p2_decoders as train
import eval_ssvep_p2_snr10 as evaluate
import run_snr10_benchmark as runner


@pytest.fixture(autouse=True)
def cpu(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    yield
    torch.set_num_threads(threads)


@pytest.mark.parametrize("name", factory.NEW_REPRO_8_MODELS)
def test_pretraining_round_trip(tmp_path, name, monkeypatch):
    rng = np.random.RandomState(4)
    for split, n in (("train", 12), ("val", 6), ("test", 6)):
        clean = rng.randn(n, 512).astype("f")
        np.save(tmp_path / f"EOG_{split}_output.npy", clean)
        np.save(tmp_path / f"EOG_{split}_input.npy", clean + .2 * rng.randn(n, 512))
    argv = ["--data-root", str(tmp_path), "--mtb-root", str(tmp_path), "--artifacts", "EOG",
            "--models", name, "--epochs", "1", "--batch-size", "4", "--val-max-samples", "3"]
    sizes = []
    original = pre.evaluate

    def record(model, model_name, pair, *args):
        sizes.append(len(pair[0]))
        return original(model, model_name, pair, *args)

    monkeypatch.setattr(pre, "evaluate", record)
    pre.main(argv)
    assert sizes == [3 if name in ("TaskEEGDiT", "E4D") else 6, 6]
    folder = tmp_path / "weights" / name.lower()
    ckpt = folder / f"EOG_{name}_best.pt"
    report = folder / f"EOG_{name}_summary.json"
    saved = torch.load(ckpt, weights_only=True, map_location="cpu")
    stats = json.loads(report.read_text(encoding="utf-8"))
    for key in ("model_name", "artifact", "num_parameters", "train_seconds", "best_epoch",
                "best_val_cc", "test_metrics"):
        assert saved[key] == stats[key]
    assert stats["artifact"] == "EOG" and stats["model_name"] == name and stats["best_epoch"] == 1
    assert stats["test"] == saved["test_metrics"]
    assert {"rrmse", "snr_db", "mse", "cc", "ms_per_window"} <= stats["test"].keys()
    assert all(np.isfinite(list(stats["test"].values())))
    assert (saved["ema_state_dict"] is not None) == pre.RECIPE_DEFAULTS[name]["ema"]
    loaded = factory.load_pretrained_eegdn_model(name, "EOG", legacy_root=tmp_path, mtb_root=tmp_path,
                                                 device=torch.device("cpu"), weights_only=True)
    assert not loaded.training
    torch.testing.assert_close(dict(loaded.state_dict()), saved["ema_state_dict"] or saved["state_dict"])
    monkeypatch.setattr(pre, "_pairs", lambda *a: pytest.fail("read arrays on resume"))
    pre.main(argv + ["--skip-existing"])
    assert not pre.parse_args(["--no-skip-existing"]).skip_existing
    assert set(folder.iterdir()) == {ckpt, report}


class SyntheticSeed:
    def load_subject(self, subject):
        rng = np.random.RandomState(int(subject[1:]))
        x = rng.randn(45, 62, 1024).astype("f")
        uids = [f"{subject}:session{s:02d}:trial{c:02d}:window0"
                for s in range(1, 4) for c in range(1, 16)]
        return x, np.arange(45) % 3, np.asarray(uids), []


class WindowedSeed:
    def load_subject_256hz_windows(self, subject, max_windows_per_trial=None):
        assert max_windows_per_trial == 1
        return SyntheticSeed().load_subject(subject)


def test_seed_splits_and_train_only_scaling():
    import run_seed_preflight_gate as gate

    assert gate.parse_subjects("S01-S02,S02,S15") == ["S01", "S02", "S15"]
    with pytest.raises(ValueError):
        gate.trial_key("session01:trial16")
    x, y, sessions, clips = gate.load_windows(SyntheticSeed(), "S01", 1)
    (train_ids, val, test), = gate.make_splits("cross_session", y, sessions, clips)
    assert [len(train_ids), len(val), len(test)] == [24, 6, 15]
    assert set(sessions[test]) == {3} and set(sessions[np.r_[train_ids, val]]) == {1, 2}
    assert set(clips[train_ids]).isdisjoint(clips[val])
    assert set(y[val]) == {0, 1, 2}
    x[np.r_[val, test]] += 1e4
    mean, std = gate.standardizer(x[train_ids])
    z = (x[train_ids] - mean) / std
    np.testing.assert_allclose(z.mean((0, 2)), 0, atol=1e-6)
    np.testing.assert_allclose(z.std((0, 2)), 1, atol=1e-6)
    folds = list(gate.make_splits("clip_disjoint", y, sessions, clips))
    assert len(folds) == 5
    np.testing.assert_array_equal(np.sort(np.concatenate([f[2] for f in folds])), np.arange(45))
    for i, (train_ids, val, test) in enumerate(folds):
        assert [len(train_ids), len(val), len(test)] == [27, 9, 9]
        assert set(clips[val]) == set(clips[folds[(i + 1) % 5][2]])
        for a, b in ((train_ids, val), (val, test), (test, train_ids)):
            assert set(clips[a]).isdisjoint(clips[b])
            assert set(y[a]) == {0, 1, 2}
    drops = dict.fromkeys(gate.ARTIFACTS, .03)
    assert gate.gate_decision(.60, 0, drops)[0] == "GO"
    assert gate.gate_decision(.60, 1, drops)[0] == "CONDITIONAL_GO"
    assert gate.gate_decision(.60, 0, dict(drops, EOG=0.))[0] == "CONDITIONAL_GO"
    assert gate.gate_decision(.54, 0, drops)[0] == "NO_GO"


def test_seed_preflight(tmp_path):
    import run_seed_preflight_gate as gate

    noise = tmp_path / "denoisers/noise_source"
    noise.mkdir(parents=True)
    rng = np.random.RandomState(17)
    for art in (*gate.ARTIFACTS, "EEG", "PLI"):
        np.save(noise / f"{art}_all_epochs.npy", rng.randn(40, 512).astype("f"))
    report = gate.main(["--subjects", "S01-S02", "--epochs", "1", "--max-windows-per-trial", "1",
                        "--batch-size", "8", "--legacy-root", str(tmp_path), "--out-dir", str(tmp_path)],
                       loader=WindowedSeed())
    assert json.loads((tmp_path / "seed_preflight_summary.json").read_text(encoding="utf-8")) == report
    text = (tmp_path / "seed_preflight_report.md").read_text(encoding="utf-8")
    for protocol in gate.PROTOCOLS:
        for decoder in gate.DECODERS:
            stats = report["summary"][protocol][decoder]
            assert protocol in text and decoder in text and stats["decision"] in text
            assert stats["n_subjects"] == 2 and 0 <= stats["collapsed_count"] <= 2
            for rows in report["folds"][protocol][decoder].values():
                assert len(rows) == (1 if protocol == "cross_session" else 5)
            assert len(stats["conditions"]) == 12
            for cond in stats["conditions"].values():
                for key in ("accuracy", "macro_f1"):
                    assert 0 <= cond["noisy"][key] <= 1
                    assert cond["drop"][key] == pytest.approx(stats["clean"][key]["mean"] - cond["noisy"][key])


BETA = "ssvep_beta"


def test_route_c_cli():
    beta = train.parse_subjects("S01-S70", dataset=BETA)
    assert len(beta) == 70 and beta[-1] == "S70"
    assert train.parse_args(["--dataset", BETA]).subjects == beta
    assert train.parse_args([]).subjects == list(train.SUBJECTS)
    assert len(train.train_subjects("S70", "SSVEPformer", BETA)) == 69
    assert train.train_subjects("S16", "CNNFormer", BETA) == ["S16"]
    with pytest.raises(ValueError):
        train.parse_subjects("S36")
    names = ",".join(factory.NEW_REPRO_8_MODELS)
    args = evaluate.parse_args(["--models", names, "--dataset", BETA])
    assert args.arms == ("primary_inband_5_0_5",) and args.subjects == beta
    assert tuple(args.models) == factory.NEW_REPRO_8_MODELS
    assert evaluate.parse_args([]).arms == tuple(train.ARMS)
    assert len(evaluate.parse_args([]).models) == 18 and len(evaluate.DECODERS) == 8
    args = evaluate.parse_args(["--dataset", BETA, "--arms", "c1_legacy_broadband"])
    assert evaluate.decoder_names(BETA, args.arms) == ("p2_c1_SSVEPformer",)
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--arms", "invalid"])
    base = ["--task", "ssvep", "--track", "finetuned", "--run-tag", "review", "--models"]
    args = runner.parse_args(base + [names, "--ssvep-eval-dataset", BETA])
    assert args.ssvep_eval_dataset == BETA and tuple(args.models) == factory.NEW_REPRO_8_MODELS
    defaults = runner.parse_args(base + ["all14"])
    assert defaults.ssvep_eval_dataset == train.DATASET and defaults.models == list(runner.ALL_14_1D_MODELS)


def mock_cache(monkeypatch, seen):
    def load(args):
        spec = train.DATASET_SPECS[args.task]
        length = 1536 if args.task == train.DATASET else (768 if args.subject <= "S15" else 1024)
        data = {}
        for part in ("fit", "val", "test"):
            n = spec[part + "_n"]
            data["X_" + part] = np.full((n, 9, length), int(args.subject[1:]), dtype="f")
            data["y_" + part] = np.arange(n) % 40
        meta = {k: spec[k] for k in ("fit_blocks", "val_block", "test_block")}
        return data, dict(meta, cache_identity={"subject": args.subject}, channels=list(range(9)), sfreq=256.)

    def mix(x, *args):
        seen.append(x.shape)
        return x, Counter({("EOG", 0.): len(x) // 2})

    monkeypatch.setattr(train, "mix_subject", mix)
    monkeypatch.setattr(train, "build_injector", lambda *a: (None, "test"))
    return SimpleNamespace(_load_split=load, _stable_seed=lambda *a: 42, _reset_seed=lambda seed: None)


def test_mixed_loso(tmp_path, monkeypatch):
    seen = []
    runtime = mock_cache(monkeypatch, seen)
    monkeypatch.setitem(train.DATASET_SPECS[BETA], "subjects", ("S01", "S15", "S16"))
    (x, y, xv, yv), meta = train.training_data(runtime, tmp_path, "S01", "SSVEPformer",
                                               train.ARMS["primary_inband_5_0_5"], 42, BETA)
    assert seen == [(160, 9, 768)] * 2 and x.shape == (320, 9, 768)
    assert len(y) == 320 and xv is None and yv is None
    assert np.all(x[:160] == 15) and np.all(x[160:] == 16)
    assert meta["train_blocks"] == [0, 1, 2, 3] and meta["target_test_block"] == 3


@pytest.mark.parametrize("dataset,subject,length,end", [
    (BETA, "S15", 768, 2.5), (BETA, "S16", 1024, 3.5), (train.DATASET, "S01", 1536, 5.5)])
def test_native_cnnformer(tmp_path, monkeypatch, dataset, subject, length, end):
    from classifiers.task_specific.cnnformer_torch import CNNFormerClassifier

    def fit(self, x, y, X_val, y_val):
        assert x.shape == (train.DATASET_SPECS[dataset]["fit_n"], 9, length)
        assert X_val.shape == (40, 9, length)
        self._model = torch.nn.Identity()
        self.best_epoch_, self.best_val_score_ = 1, .5

    monkeypatch.setattr(CNNFormerClassifier, "fit", fit)
    args = train.parse_args(["--dataset", dataset, "--legacy-root", str(tmp_path)])
    clf, meta = train.train_one(mock_cache(monkeypatch, []), args, subject, "CNNFormer", "cpu")
    assert clf.crop_end_s == meta["crop_end_s"] == end
    assert meta["trial_samples"] == length


def test_reverse_transfer_and_frozen_checkpoint(tmp_path, monkeypatch):
    args = runner.parse_args(["--task", "ssvep", "--track", "finetuned", "--models", "E4D",
                              "--run-tag", evaluate.BASE, "--legacy-root", str(tmp_path),
                              "--out-dir", str(tmp_path), "--ssvep-eval-dataset", BETA])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setitem(sys.modules, "run_ssvep_artifact_eval", SimpleNamespace())
    monkeypatch.setattr(runner, "list_ssvep_subjects", lambda root, ds: ["S70"] if ds == BETA else [])
    monkeypatch.setattr(runner, "AlignedSSVEPNoisePool", lambda root, ds, **kw: ds)
    path = tmp_path / evaluate.BASE / "ssvep_ssvep_beta/E4D/model.pt"

    class Trained(Exception):
        pass

    def check(name, sample, **kw):
        assert kw["tag"] == "SSVEP-bench2beta" and kw["ckpt_path"] == path
        assert sample(1) == train.DATASET
        raise Trained

    monkeypatch.setattr(runner, "sample_1d_windows_v21", lambda pool, *a, **kw: pool)
    monkeypatch.setattr(runner, "finetune_v21_clean_reg", check)
    with pytest.raises(Trained):
        runner.run_ssvep(args, "cpu")
    path.parent.mkdir(parents=True)
    torch.save({"state_dict": factory.instantiate_model("E4D", tmp_path, torch.device("cpu")).state_dict()}, path)
    args.history, args.dataset = tmp_path, BETA
    den = evaluate.frozen_model(args, runner, "E4D", {}, "cpu")
    assert den.name == "E4D_SSVEP-bench2beta"
    shard = evaluate.shard_path(tmp_path, "E4D", "S70", BETA)
    assert shard.parents[1].name == "ssvep_ssvep_beta"
    assert shard != evaluate.shard_path(tmp_path, "E4D", "S70", BETA, arms=("c2_inband_snr10",))


def test_beta_active_arms_and_resume(tmp_path_factory):
    # Keep the real checkpoint layout without pytest's long per-test directory name.
    tmp_path = tmp_path_factory.mktemp("tb")
    import hashlib
    import pickle

    arm = "primary_inband_5_0_5"
    folder = tmp_path / "results_ssvep_artifact_eval_win1p0_p2_primary/ssvep_beta/cross_block/S70"
    training = {}
    for model in train.ARMS[arm].models:
        key = "noise_augmented/none/" + model
        path = folder / "classifier_checkpoints" / key / "classifier.pkl"
        path.parent.mkdir(parents=True)
        payload = pickle.dumps(SimpleNamespace(_model=torch.nn.Identity()))
        path.write_bytes(payload)
        training[key] = dict(checkpoint=dict(path=path.name, sha256=hashlib.sha256(payload).hexdigest()))
    manifest = dict(dataset=BETA, arm=arm, subject="S70", status="complete", training=training)
    (folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    decoders = evaluate.load_decoders(tmp_path, "S70", "cpu", BETA)
    assert set(decoders) == {"p2_primary_CNNFormer", "p2_primary_SSVEPformer"}
    scores = {d: dict.fromkeys(evaluate.METRICS, .4) for d in decoders}
    cell = dict(noisy=scores, denoised=scores)
    shard = dict(status="complete", model="E4D", subject="S70", eval_dataset=BETA,
                 snr_calibration="inband_8_80_only", snr_grid=evaluate.SNR_10,
                 clean=scores, clean_preservation={"metrics": scores},
                 inband_8_80=dict.fromkeys(evaluate.SINGLES, cell),
                 composite_inband_8_80=dict.fromkeys(evaluate.COMPOSITE, cell))
    path = tmp_path / "shard.json"
    path.write_text(json.dumps(shard), encoding="utf-8")
    assert evaluate.complete(path, "E4D", "S70", {}, BETA)
    assert not evaluate.complete(path, "E4D", "S70", {}, BETA, ("c2_inband_snr10",))
    assert not evaluate.complete(path, "E4D", "S70", {})


@pytest.mark.parametrize("name", ["E4D", "TaskEEGDiT"])
def test_phase9_generative_training(tmp_path, monkeypatch, name):
    path = tmp_path / "weights" / name.lower() / f"EOG_{name}_best.pt"
    path.parent.mkdir(parents=True)
    model = factory.instantiate_model(name, tmp_path, torch.device("cpu"))
    torch.save({"state_dict": model.state_dict()}, path)
    monkeypatch.setitem(factory.MODEL_TRAIN_DEFAULTS[name], "batch_size", 2)
    x = np.random.RandomState(14).randn(2, 512).astype("f")
    _, stats = runner.finetune_v21_clean_reg(
        name, lambda n: (x, x + .1), task="ssvep", legacy_root=tmp_path,
        mtb_root=tmp_path, device="cpu", passband_hz=(6., 90.), steps=1)
    assert 0 < stats["final_ema_loss"] < float("inf")


def test_validation_limits_and_incomplete_output(tmp_path):
    args = pre.parse_args(["--mtb-root", str(tmp_path), "--data-root", str(tmp_path), "--val-max-samples", "0"])
    assert args.models == factory.NEW_REPRO_8_MODELS and args.artifacts == factory.ARTIFACTS
    assert args.skip_existing and args.val_max_samples == 0
    folder = tmp_path / "weights/e4d"
    folder.mkdir(parents=True)
    (folder / "EOG_E4D_best.pt").write_bytes(b"checkpoint")
    (folder / "EOG_E4D_summary.json").touch()
    with pytest.raises(FileNotFoundError):
        pre.train_one(args, "E4D", "EOG", torch.device("cpu"))
