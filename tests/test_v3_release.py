import csv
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
    page = (result / "custom_leaderboard_comparison.md").read_text(encoding="utf8")
    assert page.startswith("# TED-Bench comparison") and "track1b_blind" not in page
    assert ("Track 2 fine-tuning" if mode == "track2-finetune" else "Zero-shot") in page
    table = json.loads((result / "custom_leaderboard_comparison.json").read_text())
    assert len(table) == 12 * 23
    with (result / "custom_leaderboard_comparison.csv").open(encoding="utf8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == len(table)
    for record, exported in zip(table, csv_rows):
        custom = record["source"] == "custom"
        origin = "custom_run" if custom else "paper_reference"
        assert record["row_source"] == exported["row_source"] == origin
        assert record["synthetic"] is custom and exported["synthetic"] == str(custom)
        assert record["run_synthetic"] is True and exported["run_synthetic"] == "True"
        assert bool(record["plugin_sha256"]) == bool(exported["plugin_sha256"]) == custom
        if record["source"] == "classical":
            assert record["track"] == record["evaluation_mode"] == "classical"
        if record["source"] == "track2_ft":
            assert record["track"] == "track2_ft"
    assert len({r["model"] for r in table if r["source"] != "custom"}) == 22
    assert all(r["rank"] is None for r in table if r["source"] == "custom")
    summary = json.loads((result / "custom_leaderboard_summary.json").read_text())
    assert len(summary["panels"]) == 12
    assert all(r["row_source"] == "custom_run" for r in summary["panels"])
    path = next(out.glob("*/*.json"))
    row = json.loads(path.read_text())
    row["track"] = "oracle"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="Mixed"):
        report(out, result)


def test_quickstart_is_explicitly_synthetic(tmp_path, capsys):
    assert cli.main(["quickstart", "--tasks", "mi", "--output", str(tmp_path)]) == 0
    header = (tmp_path / "leaderboard.md").read_text(encoding="utf8").split("## ")[0]
    assert header.startswith("# TED-Bench") and "Synthetic smoke test" in header
    assert "paper" in header and "rankings" in header
    assert "No paper ranking" in capsys.readouterr().out


def test_deap_access_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("TED_BENCH_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit) as error:
        cli.main(["prepare", "deap"])
    guide = (ROOT / "docs/DATA_ACCESS.md").read_text(encoding="utf8")
    for address in ("doi.org/10.1109/T-AFFC.2011.15", "qmul.ac.uk/eecs/people/profiles/patrasioannis.html"):
        assert address in guide and address in str(error.value)
    assert "data_preprocessed_python" in str(error.value)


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
    (tmp_path / "install" / "decoders.SHA256SUMS.json").unlink()
    assert cli.main(["download", "--verify"]) == 0 and len(calls) == 2
    sums.write_text(json.dumps({path: "0" * 64}))
    with pytest.raises(SystemExit):
        cli.main(["download", "--decoders", "--cohort", data.MI])
    assert len(calls) == 3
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


def test_stage_single_fixture(tmp_path, monkeypatch):
    row = hub.select("pretrained", models="BandRouteNet")[0]
    name = row["path"]
    source = tmp_path / name
    source.parent.mkdir()
    source.write_bytes(bytes(row["bytes"]))
    monkeypatch.setitem(hub.CATALOG, name, [row["bytes"], hub.CATALOG[name][1], hub.digest(source)])
    out = tmp_path / "preview"
    stage({name: name}, tmp_path, out, "hard", 1)
    repo = out / "TED-Bench-baselines-pretrained"
    assert (repo / name).samefile(source)
    assert json.loads((repo / "SHA256SUMS.json").read_text())[name] == hub.digest(source)
    assert "license: apache-2.0" in (repo / "README.md").read_text()


def test_public_docs_and_model_cards():
    import re
    from scripts.hub.build_v3_hf_release import card

    title = "TED-Bench: Evaluating the Effects of EEG Denoising on Downstream Decoding"
    assert hub.SPEC["paper_title"] == title
    for file in ("README.md", "pyproject.toml", "CITATION.cff", "docs/REFERENCE_RESULTS.md"):
        assert title in (ROOT / file).read_text(encoding="utf8")
    pages = [
        ROOT / "README.md",
        ROOT / "leaderboard/v30_paper/README_v30.md",
        *sorted((ROOT / "docs").glob("*.md")),
    ]
    internal = re.compile(r"\bv(?:3|30|2\.1)|main6|phase\d|sleep v2|sleepcal100|snr10_v21", re.I)
    for page in pages:
        text = page.read_text(encoding="utf8")
        assert not internal.search(text), page
        for target in re.findall(r"\]\(([^)]+)\)", text):
            if not target.startswith(("https://", "#")):
                assert (page.parent / target.split("#")[0]).is_file(), target
    for group in hub.REPOS:
        text = card(group, hub.select(group))
        assert title in text and not internal.search(text)
        url = f"https://huggingface.co/{hub.REPOS[group]}"
        assert url in text
        for file in ("README.md", "docs/HF_RELEASE.md"):
            content = (ROOT / file).read_text(encoding="utf8")
            assert url in content and not re.search("pending publication|publication pending", content, re.I)
        assert "https://github.com/hanyilinn/TED-Bench" in text
        assert "# TED-Bench\n" in text and "license: apache-2.0" in text


def test_reference_tables_match_paper():
    from decimal import Decimal, ROUND_HALF_UP

    page = (ROOT / "docs/REFERENCE_RESULTS.md").read_text(encoding="utf8")
    overview = (ROOT / "README.md").read_text(encoding="utf8")
    path = ROOT / "leaderboard/v30_paper/v30_rank_cgr.csv"
    with path.open(encoding="utf8", newline="") as stream:
        records = [r for r in csv.DictReader(stream) if r["dataset_set"] == "main6"]
    for protocol in ("P1", "P2"):
        rows = [r for r in records if r["protocol"] == protocol]
        assert len(rows) == 22
        section = page.split("### " + protocol)[1].split("##")[0]
        for i, r in enumerate(sorted(rows, key=lambda row: Decimal(row["avg_rank"]))):
            values = [str(Decimal(r[k]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                      for k in ("avg_rank", "mean_gain_pp", "mean_cgr_pct")]
            prefix = "| " + " | ".join([r["model"], *values]) + " |"
            assert prefix in section
            if i < 3:
                assert f"| {protocol} {prefix}" in overview


def test_release_hash_inventory():
    expected = {"decoders": 3027, "pretrained": 80, "finetuned": 418}
    assert len(hub.CATALOG) == sum(expected.values())
    assert sum(v[0] for v in hub.CATALOG.values()) == 31_326_026_170
    for group, count in expected.items():
        folder = ROOT / "releases" / hub.REPOS[group].split("/")[-1]
        sums = json.loads((folder / "SHA256SUMS.json").read_text())
        assert len(sums) == count
        assert sums == {r["path"]: hub.CATALOG[r["path"]][2] for r in hub.select(group)}
        assert all(len(v) == 64 and len(bytes.fromhex(v)) == 32 for v in sums.values())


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
    assert all(not r["run_synthetic"] and not r["synthetic"] for r in panels)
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
