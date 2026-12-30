import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mtb_eeg import hub, cli
from mtb_eeg.evaluation import v3, v3_data as data
from mtb_eeg.reporting.v3_report import report, reference, paper_scores
from scripts.hub.build_v3_hf_release import plan, stage

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = str(ROOT / "examples/evaluate_custom_denoiser.py") + ":MyCustomDenoiser"


@pytest.mark.parametrize("mode", ["zeroshot", "track2-finetune"])
def test_full_plugin_command(tmp_path, mode):
    out = tmp_path / "results"
    assert (
        cli.main(["evaluate", "--plugin", PLUGIN, "--synthetic", "--mode", mode, "--output", str(out)])
        == 0
    )
    for c in data.COHORTS:
        row = json.loads(next((out / c).glob("*.json")).read_text())
        assert len(row["conditions"]) == 44 and row["cohort"] == c
        assert row["evaluation_mode"] == mode.replace("-", "_")
        assert set(row["metrics"]) == {"p1", "p2"}
        assert row["num_parameters"] == 1 and row["shape"][1] == data.SPEC["datasets"][c]["channels"]
        if mode != "zeroshot":
            assert row["training"]["sleep_train_inband_rms"] == (c == data.MASS)
            assert not row["training"]["strict_paper_recipe"]
    result = tmp_path / "report"
    assert cli.main(["report", "--input", str(out), "--output", str(result)]) == 0
    for ext in ("md", "csv", "json"):
        assert (result / ("custom_leaderboard_comparison." + ext)).stat().st_size > 100
    table = json.loads((result / "custom_leaderboard_comparison.json").read_text())
    assert len(table) == 12 * 23
    assert len({r["model"] for r in table if r["source"] != "custom"}) == 22
    assert all(r["rank"] is None for r in table if r["source"] == "custom")
    summary = json.loads((result / "custom_leaderboard_summary.json").read_text())
    assert len(summary["panels"]) == 12
    path = next(out.glob("*/*.json"))
    row = json.loads(path.read_text())
    row["track"] = "oracle"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Mixed"):
        report(out, result)


def test_spy_no_blind_leakage(tmp_path, monkeypatch):
    seen = []

    class Spy:
        def denoise(self, x, sfreq, artifact_type, **kw):
            seen.append(artifact_type)
            return x

    monkeypatch.setattr(v3, "plugin_class", lambda _: Spy)
    for track in ("blind", "oracle"):
        seen.clear()
        cli.main(
            [
                "evaluate",
                "--synthetic",
                "--plugin",
                "toy:Spy",
                "--track",
                track,
                "--snr-grid=0",
                "--output",
                str(tmp_path / track),
            ]
        )
        assert len(seen) == 6 * 9
        assert set(seen) == ({None} if track == "blind" else {None, *data.ART, "EOG+EMG"})


def test_protocol_partitions():
    assert sum(len(data.units(c)) for c in data.COHORTS) == 203
    assert data.units(data.MASS) == [f"fold_{n:02d}" for n in range(1, 30, 2)]
    for c in data.COHORTS:
        for unit in data.units(c):
            source, train, fold = data.training_plan(c, unit)
            if source == c:
                assert unit not in train
                assert not set(train) & {
                    v for v in data.units(c) if data.training_plan(c, v)[2] == fold
                }
            else:
                assert (
                    source == {data.MASS: "sleepedf78", data.BENCH: data.BETA, data.BETA: data.BENCH}[c]
                )
    assert v3.gain(70, 50, 55)["cgr_pct"] == 25
    assert v3.gain(50, 50, 51)["cgr_pct"] is None


def test_paper_table():
    src = ROOT / "leaderboard/v30_paper/v30_summary_all.csv"
    packaged = ROOT / "src/mtb_eeg/reporting/v30_summary_all.csv"
    assert src.read_text(encoding="utf8") == packaged.read_text(encoding="utf8")
    ref = reference()
    assert len({k[-1] for k in ref}) == 22
    for row in ref.values():
        assert paper_scores(row)["tug_pp"] == float(row["gain_pp"])
    assert ("sleep", "track1b_blind", "p1", "SimpleCNN") not in ref


def test_real_mi_cache_and_frozen_boundary(tmp_path, monkeypatch):
    data.ensure_runtime_on_path()
    import run_sleep_artifact_eval as sleep

    monkeypatch.setenv("TED_BENCH_CACHE_DIR", str(tmp_path))
    folder = tmp_path / "prepared_cache_clean_cross_session_v1/mi_bci/A01"
    folder.mkdir(parents=True)
    np.save(folder / "session2_clean.npy", np.ones((4, 22, 1024), dtype="f"))
    np.save(folder / "session2_labels.npy", np.arange(4))

    class Frozen:
        def predict(self, x):
            assert x.shape == (4, 22, 768)
            return np.arange(4)

    seen = []

    def loader(path):
        seen.append(path.name)
        return Frozen()

    monkeypatch.setattr(data, "trusted_decoder", Path)
    monkeypatch.setattr(sleep, "_pickle_load_cpu", loader)
    x, score, _, _ = data.real(data.MI, "A01", ["p1", "p2"], "cpu")
    assert score(x, "p1") == 1
    assert seen == ["EEGNetRef.pkl", "IFNet.pkl"] * 2


def test_inventory():
    assert len(hub.CATALOG) == 3525
    assert len(hub.select("pretrained", models="SimpleCNN,DenoiseMamba")) == 8
    assert len(hub.select("pretrained", models="EEGIFNet")) == 8
    assert len(hub.select("finetuned", data.MI, "SimpleCNN")) == 9
    assert all(r["path"].endswith("model_inband.pt") for r in hub.select("finetuned", data.MASS))
    assert sum(r["bytes"] for r in hub.select("decoders", data.MI)) == 1447272
    assert sum(r["bytes"] for g in hub.REPOS for r in hub.select(g)) == 31326026170


def test_download_verify(tmp_path, monkeypatch):
    monkeypatch.setenv("TED_BENCH_WEIGHTS_DIR", str(tmp_path / "install"))
    path = "decoders/bcic_iv_2a/A01/p1/EEGNetRef.pkl"
    blob = tmp_path / "mock"
    blob.write_bytes(b"test")
    sha = hashlib.sha256(blob.read_bytes()).hexdigest()
    monkeypatch.setattr(hub, "CATALOG", {path: [4, "", sha]})
    sums = tmp_path / "sums"
    sums.write_text(json.dumps({path: sha}))
    calls = []

    def fetch(group, key, revision):
        calls.append((group, key))
        return blob if key == path else sums

    monkeypatch.setattr(hub, "fetch", fetch)
    assert cli.main(["download", "--decoders", "--cohort", data.MI]) == 0
    assert calls == [("decoders", "SHA256SUMS.json"), ("decoders", path)]
    assert cli.main(["download", "--verify"]) == 0 and len(calls) == 2
    (tmp_path / "install" / path).write_bytes(b"fail")
    with pytest.raises(SystemExit):
        cli.main(["download", "--verify"])


def test_allowlist_dry_run(tmp_path):
    good = hub.select("pretrained", models="SimpleCNN")[0]
    bad = [
        {"path": k, "bytes": 12}
        for k in (
            "noise_source/x.npy",
            "../etc",
            "DenoFlow/a.pt",
            "E4D/x.pt",
            "TaskEEGDiT.pt",
            "cross_night/a.pkl",
        )
    ]
    manifest = {"files": [good, *bad]}
    assert plan(manifest) == ({good["path"]: good["path"]}, len(bad))
    with pytest.raises(ValueError):
        plan({"files": [dict(good, source="../bad.pt")]})
    file = tmp_path / "input.json"
    file.write_text(json.dumps(manifest))
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/hub/build_v3_hf_release.py"),
            "--dry-run",
            "--manifest",
            str(file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["excluded"] == 6
    assert list(tmp_path.iterdir()) == [file]


def test_stage_single_fixture(tmp_path):
    row = hub.select("pretrained", models="BandRouteNet")[0]
    name = row["path"]
    source = tmp_path / name
    source.parent.mkdir()
    source.write_bytes(bytes(row["bytes"]))
    out = tmp_path / "preview"
    stage({name: name}, tmp_path, out, "hard", 1)
    repo = out / "pretrained"
    assert (repo / name).samefile(source)
    assert json.loads((repo / "SHA256SUMS.json").read_text())[name] == hub.digest(source)
    assert "license: apache-2.0" in (repo / "README.md").read_text()


def test_untrusted_pickle_blocked(tmp_path, monkeypatch):
    monkeypatch.setenv("TED_BENCH_WEIGHTS_DIR", str(tmp_path))
    name = "decoders/bcic_iv_2a/A01/p1/EEGNetRef.pkl"
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.write_bytes(bytes(hub.CATALOG[name][0]))
    with pytest.raises(ValueError, match="mismatch"):
        data.trusted_decoder(name)


def test_real_reference_ranking_and_ties(tmp_path):
    out = tmp_path / "shards"
    cli.main(["evaluate", "--synthetic", "--cohort", data.MI, "--plugin", PLUGIN, "--output", str(out)])
    row = json.loads((out / data.MI / "A01.json").read_text())
    row["synthetic"] = False
    for arm in row["metrics"].values():
        arm.update(clean_pct=85, noisy_pct=25, denoised_pct=80, tug_pp=55)
    for unit in data.units(data.MI):
        row["unit"] = unit
        (out / data.MI / (unit + ".json")).write_text(json.dumps(row))
    report(out, tmp_path / "out")
    panels = json.loads((tmp_path / "out/custom_leaderboard_summary.json").read_text())["panels"]
    assert all(r["rank"] == 1 and r["rank_pool"] == 22 for r in panels)
    assert panels[0]["cgr_pct"] == pytest.approx(100 * 55 / 60)


def test_decoder100_and_partitions(tmp_path, monkeypatch):
    data.ensure_runtime_on_path()
    bank = tmp_path / "denoisers/noise_source"
    bank.mkdir(parents=True)
    monkeypatch.setenv("TED_BENCH_CACHE_DIR", str(tmp_path))
    for i, art in enumerate(data.ART):
        np.save(bank / (art + "_all_epochs.npy"), np.random.default_rng(i).standard_normal((50, 512)))
    from run_sleep_artifact_eval import _to100

    for c in data.COHORTS:
        x, _, _, seed = data.synthetic(c, data.units(c)[0], 42)
        noise = dict(data.disturbances(c, x, {}, seed, False))
        assert len(noise) == 5 and all(n.shape == x.shape for n in noise.values())
        if c == data.MASS:
            for n in noise.values():
                np.testing.assert_allclose(
                    np.std(_to100(x[:, 0]), axis=-1), np.std(_to100(n[:, 0]), axis=-1), rtol=1e-5
                )
