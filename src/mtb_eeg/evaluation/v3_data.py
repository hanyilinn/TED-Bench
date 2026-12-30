"""Prepared cohort access. Frozen models are loaded only for held-out units."""

from types import SimpleNamespace

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score

from mtb_eeg.config import ensure_runtime_on_path, load_v3, paths
from mtb_eeg.denoiser.denoflow import apply_zero_phase_bandpass as bandpass

SPEC = load_v3()
COHORTS = tuple(SPEC["datasets"])
TASK = {c: k for k, group in SPEC["tasks"].items() for c in group}
ART = ("EOG", "EMG", "ECG", "motion")
MI, BMI, DEAP, MASS, BENCH, BETA = COHORTS
ARMS = {"p1": "frozen_clean", "p2": "noise_augmented"}


def units(c):
    ds = SPEC["datasets"][c]
    if c == MASS:
        return ds["folds"]
    if c == DEAP:
        return [f"sub{i:02d}" for i in ds["evaluation"]]
    prefix = "A" if c == MI else "S"
    return [f"{prefix}{i:02d}" for i in range(1, ds["units"] + 1)]


def training_plan(c, unit):
    ids = units(c)
    if unit not in ids:
        raise ValueError("Unknown evaluation unit")
    if c == MASS:
        return "sleepedf78", [f"fold_{i:02d}" for i in range(1, 11)], "sleepedf2mass"
    if c in (BENCH, BETA):
        source = BENCH if c == BETA else BETA
        return source, units(source), source
    if c == MI:
        return c, [u for u in ids if u != unit], unit
    folds = [ids[i::5] if c == BMI else ids[4 * i : 4 * i + 4] for i in range(5)]
    fold = next(i for i, group in enumerate(folds) if unit in group)
    return c, [u for u in ids if u not in folds[fold]], f"fold{fold}"


def channels(c):
    from .._runtime.tasks.mi_bci.loader import CHANNEL_NAMES
    from .._runtime.prepare_openbmi_sm20_cache import SM20_CHANNELS
    from .._runtime.tasks.ssvep.loader import CHANNEL_NAMES as posterior
    from .._runtime.deap.run_emotion_deap_v1 import CHANNELS

    return list(
        {
            MI: CHANNEL_NAMES,
            BMI: SM20_CHANNELS,
            DEAP: CHANNELS,
            MASS: ["EEG C3-LER"],
            "sleepedf78": ["EEG Fpz-Cz"],
        }.get(c, posterior)
    )


def synthetic(c, unit, seed):
    """Small batch, real trial geometry. Fixed projection probes are smoke tests only."""
    rng = np.random.default_rng(seed)
    n = {
        MI: 1024,
        BMI: 1024,
        DEAP: 7680,
        MASS: 7680,
        BENCH: 1536,
        BETA: 768 if c == BETA and int(unit[1:]) <= 15 else 1024,
    }[c]
    x = rng.standard_normal((2, SPEC["datasets"][c]["channels"], n), dtype=np.float32)
    x = np.cumsum(x.reshape(2, x.shape[1], -1, 16), axis=-1).reshape(x.shape) / 3
    probes = {k: rng.standard_normal(x.shape[1:], dtype=np.float32) for k in ARMS}

    def score(z, arm):
        w = probes[arm]
        return float(np.mean(((z * w).sum((1, 2)) > 0) == ((x * w).sum((1, 2)) > 0)))

    return x, score, {}, seed


def load_cache(c, unit, train=False):
    from protocols.experiment_v2 import _stable_seed

    cache = paths().cache_root
    info = {}
    if c in (MI, BMI):
        ds = "mi_bci" if c == MI else "openbmi_mi"
        kind = "v1" if c == MI else "sm20"
        root = cache / f"prepared_cache_clean_cross_session_{kind}" / ds / unit
        session = 1 if train else 2
        x = np.load(root / f"session{session}_clean.npy", mmap_mode="r")
        info["y"] = np.load(root / f"session{session}_labels.npy")
        seed = _stable_seed(42, ds, unit)
    elif c == DEAP:
        from .._runtime.deap import run_emotion_deap_v1 as base

        x = np.load(cache / "deap/cache" / unit / "clean.npy", mmap_mode="r")
        seed = int(unit[3:])
        if not train:
            info["raw"] = base.segments_to_continuous(base.load_subject(cache / "deap", "V", seed)[0])
    elif c in (BENCH, BETA):
        import run_ssvep_artifact_eval as ss

        ds = "ssvep_bench" if c == BENCH else "ssvep_beta"
        data, meta = ss._load_split(
            SimpleNamespace(
                task=ds,
                subject=unit,
                cache_dir=cache / "prepared_cache_ssvep_v1",
                verify_cache_hashes=True,
            )
        )
        x = data["X_fit" if train else "X_test"]
        info["y"] = data["y_test"]
        seed = meta["fold_seed"]
    else:
        import run_sleep_artifact_eval as sleep
        from run_sleep_attnsleep_residual_grid_v1 import load_test_only

        args = SimpleNamespace(
            dataset=c, cache_dir=cache / "prepared_cache_sleep_v1", verify_cache_hashes=False
        )
        x, info["y"], info["records"] = load_test_only(
            args, sleep._resolve_split(c, "subject_wise", unit)
        )
        if train:
            x = x[:: max(1, len(x) // 64)][:64]
        x = sleep._to256(x)[:, None, :]
        seed = _stable_seed(sleep.BASE_SPLIT_SEED, c, "subject_wise", unit)
    return np.asarray(x, dtype=np.float32), info, seed


def trusted_decoder(rel):
    """Validate the pinned release digest before opening a serialized classifier."""
    from ..hub import CATALOG, check, describe, local

    file = local(paths().weights_root.resolve(), rel)
    if not file.is_file():
        raise FileNotFoundError(f"Missing {rel}. Run ted-bench download --decoders for this cohort.")
    check(file, describe(rel), CATALOG[rel][2])
    return file


def deap_score(unit, arms, device):
    import json
    import torch
    from .._runtime.deap import run_emotion_deap_v1 as base
    from .._runtime.benchmark_v1.deap_extension import assert_splits, metric

    cache = paths().cache_root / "deap/cache" / unit
    folds = json.loads((cache / "manifest.json").read_text())["splits"]
    labels = {e: np.load(cache / f"labels_{e}.npy") for e in ("V", "A")}
    bundles = {key: [] for key in arms}
    for key in arms:
        arm = "FC" if key == "p1" else "NA"
        for family in ("A_TS", "V_TS", "A_DC", "V_DC"):
            assert_splits(folds[family])
            for seed in SPEC["datasets"][DEAP]["seeds"]:
                networks = []
                for i, split in enumerate(folds[family]):
                    file = trusted_decoder(f"deap/{unit}/{family}/seed{seed}/{arm}/fold{i}.pt")
                    ckpt = torch.load(file, map_location="cpu", weights_only=False)
                    model = base.make_model(
                        cache, "TSception" if family.endswith("TS") else "DeepConvNet"
                    )
                    model.load_state_dict(ckpt["state_dict"])
                    networks.append((split["test_idx"], model.eval().to(device)))
                bundles[key].append((labels[family[0]], networks))

    def score(z, key):
        seg = base.continuous_to_segments(z)
        scores = []
        for y, models in bundles[key]:
            f1 = [
                metric(base.logits_for_trials(net, seg[ids], torch.device(device)), y[ids])["macro_f1"]
                for ids, net in models
            ]
            scores.append(float(np.mean(f1)))
        return float(np.mean(scores))

    return score


def real(c, unit, arms, device):
    import run_sleep_artifact_eval as sleep
    import run_mi_v2_artifact_eval as mi

    x, info, seed = load_cache(c, unit)
    if c == DEAP:
        return x, deap_score(unit, arms, device), info, seed
    models = {}
    for arm in arms:
        names = SPEC["ssvep"][arm.upper()] if TASK[c] == "ssvep" else SPEC["decoders"][TASK[c]]
        models[arm] = {}
        for name in names:
            file = trusted_decoder(f"decoders/{c}/{unit}/{arm}/{name}.pkl")
            clf = sleep._pickle_load_cpu(file)
            sleep._to_device(clf, device)
            models[arm][name] = clf

    def score(z, arm):
        if c == MASS:
            z = sleep._to100(z[:, 0, :])
        if c in (MI, BMI):
            z = mi._window(mi._Window(0.5, 3.5), z)
        scores = []
        for name, clf in models[arm].items():
            if c == MASS:
                pred = sleep._predict_proba(clf, name, z, info["records"]).argmax(1)
                scores.append(
                    f1_score(info["y"], pred, labels=range(5), average="macro", zero_division=0)
                )
            else:
                scores.append(balanced_accuracy_score(info["y"], clf.predict(z)))
        return float(np.mean(scores))

    return x, score, info, seed


def scale(c, clean, noise, training=False):
    if c == MASS:
        if training:
            noise = bandpass(noise, 256.0, 0.3, 40.0, order=4)
            a, b = clean, noise
        else:
            from run_sleep_artifact_eval import _to100

            a, b = (_to100(z[:, 0, :])[:, None, :] for z in (clean, noise))
        num, den = (np.std(z, axis=-1, keepdims=True, dtype=np.float64) for z in (a, b))
    else:
        a, b = clean, noise
        if c in (BENCH, BETA):
            a, b = (bandpass(z, 256.0, 8.0, 80.0, order=4) for z in (a, b))
        num, den = (np.sqrt(np.mean(z * z)) for z in (a, b))
    return (noise * (num / np.maximum(den, 1e-12))).astype(np.float32)


def disturbances(c, x, info, seed, fake, train=False):
    from protocols.experiment_v2 import _stable_seed
    from utils.noise_injector_v2 import NoiseInjectorV2
    from .._runtime.deap.run_emotion_deap_v1 import stable_seed

    rng = np.random.default_rng(seed)
    if not fake:
        injector = NoiseInjectorV2(
            sfreq=128 if c == DEAP else 256,
            seed=stable_seed(20260926, "v2_test_injector", seed) if c == DEAP else 43,
            artifact_partition="train" if train else "test",
            channel_names=channels(c),
            noise_dir=paths().resolve_noise_dir(),
        )
    pair = []
    for art in ART:
        if fake:
            noise = rng.standard_normal(x.shape, dtype=np.float32)
        else:
            k = (
                stable_seed(20260926, seed, art)
                if c == DEAP
                else _stable_seed(seed, "train" if train else "test", art)
            )
            d = injector.inject_dB(info.get("raw", x), art, snr_db=[0.0], seed=k)
            noise = d["noisy"][: len(x)] - x if "raw" in info else d["noise"]
        if fake or c in (MASS, BENCH, BETA):
            noise = scale(c, x, noise, train)
        if art in ("EOG", "EMG"):
            pair.append(noise)
        yield art, noise
    yield "EOG+EMG", scale(c, x, 0.7071 * pair[0] + 0.7071 * pair[1], train)
