"""CPU-only contracts, no source datasets, downloaded weights or network."""
import json
from pathlib import Path
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from mtb_eeg import cli
from mtb_eeg.config import paths, load_v3, load_protocol, ensure_runtime_on_path
from mtb_eeg.data_prep import cohorts, artifacts


def test_protocol():
    p = load_v3()
    assert p == load_protocol(Path(__file__).parents[1]/"configs/protocol_v3.yaml")
    assert len(p["tasks"]) == 4
    ds = p["datasets"]
    assert len(ds) == 6 and sum(d["units"] for d in ds.values()) == p["units"] == 203
    assert set(ds) == {k for group in p["tasks"].values() for k in group}
    assert sum(map(len, p["decoders"].values())) == 9
    deep = set(p["methods"]["deep"])
    assert len(deep) == 19 and len(set(p["methods"]["classical"])) == 3
    assert deep.isdisjoint(p["excluded"]) and {"DenoFlow","E4D","TaskEEGDiT"} <= set(p["excluded"])
    assert set(p["blind_selection"]) == deep and p["matched_blind_excluded"] == ["EEGDfus"]
    assert list(range(-7,3)) == p["snr_grids"]["single"]
    assert set(p["hf"].values()) == {"hanyilinn/TED-Bench-"+s for s in
                                    ("decoders","baselines-pretrained","baselines-finetuned")}
    deap = ds["deap"]
    assert sorted(deap["evaluation"] + deap["development"]) == list(range(32))
    assert len(deap["evaluation"]) == 20
    assert ds["mass_ss3"]["folds"] == [f"fold_{n:02d}" for n in range(1,30,2)]
    assert ds["mass_ss3"]["checkpoint"] == "model_inband.pt"


@pytest.mark.parametrize("kind", ["CACHE","OUTPUT","WEIGHTS","DATA"])
def test_env(tmp_path, monkeypatch, kind):
    attr = kind.lower()+"_root"
    monkeypatch.setenv("TED_BENCH_HOME", str(tmp_path))
    for key in (f"TED_BENCH_{kind}_DIR",f"MTB_EEG_{kind}_DIR",f"MTB_EEG_{kind}_ROOT"):
        monkeypatch.delenv(key, raising=False)
    assert getattr(paths(), attr) == tmp_path/kind.lower()
    for ns in ["MTB_EEG", "TED_BENCH"]:
        monkeypatch.setenv(f"{ns}_{kind}_DIR", str(tmp_path/ns))
        assert getattr(paths(), attr) == tmp_path/ns


@pytest.mark.parametrize("args", [[], ["prepare"]])
def test_help(args, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(args + ["--help"])
    assert e.value.code == 0
    assert "ted-bench" in capsys.readouterr().out


def test_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TED_BENCH_DATA_DIR", str(tmp_path))
    with pytest.raises(SystemExit, match="bbci.de"):
        cli.main(["prepare","bcic_iv_2a"])


@pytest.mark.parametrize("kind,n", [("EOG",3400),("EMG",5598),("ECG",3600),("motion",2760)])
def test_indices(kind,n):
    parts, ok = artifacts.split_indices(kind,n)
    assert ok and sorted(sum(parts.values(), [])) == list(range(n))
    assert not artifacts.split_indices(kind,n+1)[1]
    order = json.loads((artifacts.HERE/"ecg_reorder.json").read_text())
    assert sorted(order) == list(range(3600))
    motion = kind == "motion"
    fs = 2048 if motion else 360
    assert artifacts.windows(np.arange(4*fs,dtype=float),fs,motion).shape == (2,512)


def test_gdf_to_mat(tmp_path, monkeypatch):
    import mne
    ensure_runtime_on_path()
    from mtb_eeg._runtime.tasks.mi_bci.loader import BCIC2aLoader
    from mtb_eeg._runtime.run_clean_cross_session import _prepare_cache
    monkeypatch.setattr(BCIC2aLoader, "list_subjects", staticmethod(lambda: ["A01"]))
    from mtb_eeg._runtime.tasks.mi_bci.loader import CHANNEL_NAMES
    raw = SimpleNamespace(info={"sfreq":250},ch_names=CHANNEL_NAMES,first_samp=1,
                          get_data=lambda picks: np.ones((len(picks),1000))*2e-6)
    monkeypatch.setattr(mne.io,"read_raw_gdf",lambda *a,**kw:nullcontext(raw))
    events = np.tile([[1,0,783]],(288,1))
    monkeypatch.setattr(mne,"events_from_annotations",lambda *a,**kw:(events,None))
    path = tmp_path/"A01E.gdf"
    savemat(path.with_suffix(".mat"), {"classlabel":np.tile([1,2,3,4],72)})
    target = tmp_path/"A01/evaluation.mat"
    cohorts.convert_gdf(path,target,True)
    raw.ch_names = list(reversed(CHANNEL_NAMES))
    with pytest.raises(ValueError, match="channel order"):
        cohorts.convert_gdf(path,target,True)
    data = loadmat(target)
    assert data["EEG_data"].shape == (22,1000,288) and data["EEG_data"].dtype == np.float32
    assert data["EEG_data"][0,0,0] == 2 and data["label"].shape == (288,1)
    for name in ("training","evaluation"):
        savemat(target.with_name(name+".mat"),cohorts.gdf_trials(np.ones((22,1000)),[0]*4,[1,2,3,4]))
    arrays, _ = _prepare_cache("mi_bci","A01",tmp_path/"cache",True,BCIC2aLoader(tmp_path))
    assert arrays["session1_clean"].shape == (4,22,1024)


def test_openbmi_and_ssvep(tmp_path):
    ensure_runtime_on_path()
    from mtb_eeg._runtime import prepare_ssvep_cache_v1 as ss
    from mtb_eeg._runtime import prepare_openbmi_sm20_cache as sm
    from mtb_eeg._runtime.run_clean_cross_session import _openbmi_block
    from mtb_eeg._runtime.tasks.openbmi_mi.loader import OpenBMIMILoader
    for s in (1,2):
        f = tmp_path/f"session{s}/s1/sess{s:02d}_subj01_EEG_MI.mat"
        f.parent.mkdir(parents=True)
        savemat(f,{"EEG_MI_train":{"smt":np.ones((4000,2,62)),"y_dec":[1,2]}})
    loader = OpenBMIMILoader(tmp_path,[1])
    x,y = _openbmi_block(loader,"S01",1,"EEG_MI_train")
    assert x[:,sm._indices(loader.channel_names)].shape == (2,20,1024)
    assert y.tolist() == [0,1]
    for blocks in (4,6):
        x,y,b = ss._block_major(np.zeros((9,25,40,blocks)))
        assert ss._resample_time(x).shape == (40*blocks,9,26)
        assert y[b==blocks-1].tolist() == list(range(40))


@pytest.mark.parametrize("mass", [True,False])
def test_edf_to_npz(tmp_path, monkeypatch, mass):
    import mne
    raw = SimpleNamespace(info={"sfreq":200},get_data=lambda picks:np.full((len(picks),18000),2e-6))
    monkeypatch.setattr(mne.io,"read_raw_edf",lambda *a,**kw:nullcontext(raw))
    ann = SimpleNamespace(orig_time=None,onset=np.arange(3)*30,duration=[30]*3,
                          description=["Sleep stage W","Sleep stage 4","Sleep stage R"])
    monkeypatch.setattr(mne,"read_annotations",lambda *a:ann)
    target = tmp_path/"out.npz"
    cohorts.convert_edf(None,None,target,mass)
    with np.load(target) as data:
        assert int(data["fs"]) == 100 and data["y"].tolist() == [0,3,4]
        assert data["x"].shape == ((3,3000) if mass else (3,2,3000))
        assert data["x"].dtype == np.float32 and data["y"].dtype == np.int32
        np.testing.assert_allclose(data["x"].mean(),2 if mass else 2e-6,rtol=.001)


def test_deap(tmp_path):
    import torch
    from mtb_eeg._runtime.deap import prepare_data_DEAP as prep
    from mtb_eeg._runtime.benchmark_v1.deap_extension import assert_splits
    assert list(prep.EVAL) == load_v3()["datasets"]["deap"]["evaluation"]
    folds = json.loads(Path(prep.__file__).with_name("trial_splits.json").read_text())
    assert set(map(int,folds)) == set(prep.EVAL)
    for by_decoder in folds.values():
        for splits in by_decoder.values():
            assert_splits(splits)
    x, labels = prep.convert(np.broadcast_to(np.sin(np.arange(8064)), (40,32,8064)),np.tile([5,6],(40,1)))
    assert labels[0].tolist() == [0,1]
    assert prep.base.clean_filter(x).shape == (40,15,28,512)
    for name in ("TSception","DeepConvNet"):
        model = prep.base.make_model(tmp_path,name).eval()
        with torch.no_grad():
            assert model(torch.zeros((2,1,28,512))).shape == (2,2)


def test_deap_hdf_round_trip(tmp_path, monkeypatch):
    from mtb_eeg._runtime.deap import prepare_data_DEAP as prep
    monkeypatch.setattr(prep.pickle, "load", lambda *a, **kw: {
        "data": np.broadcast_to(np.arange(8064, dtype=np.float32), (40,32,8064)),
        "labels": np.tile([[5,6],[6,5]],(20,1)),
    })
    (tmp_path/"s03.dat").touch()
    (tmp_path/"s01.dat").touch()
    out = tmp_path/"cache"
    prep.prepare(tmp_path, out, [2, 0])
    data, labels = prep.base.load_subject(out, "V", 2)
    assert data[0,0,0,0] == 384 and labels.tolist() == [0,1]*20
    manifest = json.loads((out/"cache/sub02/manifest.json").read_text())
    assert set(manifest["splits"]) == {"V_TS", "V_DC", "A_TS", "A_DC"}
    assert not json.loads((out/"cache/sub00/manifest.json").read_text())["splits"]


def test_reject_wrong_artifact_bank(tmp_path):
    for k in artifacts.REF:
        np.save(tmp_path/f"{k}_all_epochs.npy", np.zeros((10,512)))
    with pytest.raises(ValueError, match="historical content"):
        artifacts.prepare(tmp_path, tmp_path/"cache")
    out = artifacts.prepare(tmp_path, tmp_path/"cache", True)
    assert out.name == "experimental_artifacts"
    assert not (tmp_path/"cache/denoisers").exists()
    assert all(not e["historical_match"] for e in json.loads((out/"indices.json").read_text()).values())


def test_portable_cache_relocation(tmp_path, monkeypatch):
    from mtb_eeg.config import mi_cache, decoder_root
    monkeypatch.setenv("TED_BENCH_HOME",str(tmp_path))
    for name in ("WEIGHTS","CACHE"):
        monkeypatch.setenv("TED_BENCH_"+name+"_DIR",str(tmp_path/name.lower()))
    root = paths().cache_root
    dest = root/"prepared_cache_clean_cross_session_sm20"/"openbmi_mi"
    (dest/"S01").mkdir(parents=True)
    (dest/"S01/manifest.json").touch()
    assert mi_cache(root, {"split":"S01"}) == dest
    assert decoder_root(root,"bundle") == tmp_path/"weights/bundle"
    (root/"bundle").mkdir()
    assert decoder_root(root,"bundle") == root/"bundle"
