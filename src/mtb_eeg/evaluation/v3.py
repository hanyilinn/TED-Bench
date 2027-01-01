"""TED-Bench v3 user plugin evaluation and unit-level result format."""

import hashlib
import importlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

from . import v3_data as data
from ..config import paths, ensure_runtime_on_path

SCHEMA = "ted-bench-unit-v3"
DEFAULT_GRID = data.SPEC["snr_grids"]["single"]


def plugin_class(spec):
    module, sep, symbol = spec.rpartition(":")
    if not sep or not symbol:
        raise ValueError("Expected --plugin path/to/file.py:Class or module:Class")
    if module.endswith(".py"):
        path = Path(module).resolve(strict=True)
        name = "ted_plugin_" + hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        desc = importlib.util.spec_from_file_location(name, path)
        obj = importlib.util.module_from_spec(desc)
        sys.modules[name] = obj
        sys.path.insert(0, str(path.parent))
        try:
            desc.loader.exec_module(obj)
        finally:
            sys.path.remove(str(path.parent))
    else:
        obj = importlib.import_module(module)
    return getattr(obj, symbol)


def fit_plugin(model, c, unit, synthetic):
    """Disjoint source subjects. Optimizer and update budget belong to the plugin."""
    if not callable(getattr(model, "fit", None)):
        raise ValueError("Track 2 requires fit(train_noisy, train_clean, sfreq=...)")
    source, ids, fold = data.training_plan(c, unit)
    clean, dirty = [], []
    task = data.MASS if source == "sleepedf78" else source
    fs = 128 if task == data.DEAP else 256
    for i, subject in enumerate(ids):
        if synthetic:
            x = data.synthetic(task, subject, 3000 + i)[0]
        else:
            x = data.load_cache(source, subject, train=True)[0]
        # Use fixed-size windows to support both BETA recording lengths.
        rng = np.random.default_rng(1000 + i)
        rows = rng.integers(len(x), size=4)
        start = int(rng.integers(x.shape[-1] - 511))
        batch = x[rows, :, start : start + 512].copy()
        if task == data.MASS:
            batch = data.bandpass(batch, 256.0, 0.3, 40.0, order=4)
        noisy = batch.copy()
        for j, (_, noise) in enumerate(
            data.disturbances(task, batch, {}, 1000 + i, synthetic, train=True)
        ):
            if j < 4:
                noisy[j] += noise[j] * 10 ** (-0.05 * rng.choice(DEFAULT_GRID))
        clean.append(batch)
        dirty.append(noisy)
    model.fit(np.concatenate(dirty), np.concatenate(clean), sfreq=fs)
    return dict(
        source=source,
        train_units=ids,
        fold=fold,
        sleep_train_inband_rms=c == data.MASS,
        recipe="plugin_fit",
        strict_paper_recipe=False,
    )


def call(model, x, fs, channels, task, track, artifact, batch_size):
    """The only inference boundary. Never expose oracle metadata in blind runs."""
    result = np.empty_like(x)
    for start in range(0, len(x), batch_size):
        part = x[start : start + batch_size].copy()
        z = model.denoise(
            part,
            sfreq=fs,
            channel_names=list(channels),
            task=task,
            artifact_type=artifact if track == "oracle" else None,
        )
        if (
            not isinstance(z, np.ndarray)
            or z.shape != part.shape
            or z.dtype != np.float32
            or not np.isfinite(z).all()
        ):
            raise ValueError("denoise must return finite float32 ndarray with unchanged [N,C,T]")
        result[start : start + len(z)] = z
    return result


def signal(c, clean, noisy, processed):
    n = {data.DEAP: 16, data.MASS: 120}.get(c, 32)
    idx = np.linspace(0, len(clean) - 1, min(n, len(clean)), dtype=int)

    def view(z):
        z = z[idx]
        if c == data.MASS:
            from run_sleep_artifact_eval import _to100

            z = _to100(z[:, 0, :])
        if c in (data.BENCH, data.BETA):
            z = data.bandpass(z, 256.0, 6.0, 90.0)
        return np.asarray(z, np.float64)

    a, b, d = map(view, (clean, noisy, processed))

    def power(x):
        return np.maximum(np.mean(x * x, axis=-1), 1e-12)

    e = power(d - a)
    ac, dc = (v - v.mean(-1, keepdims=True) for v in (a, d))
    cc = np.mean(ac * dc, axis=-1) / np.sqrt(power(ac) * power(dc))
    return dict(
        cc=float(cc.mean()),
        rrmse=float(np.sqrt(e / power(a)).mean()),
        delta_snr_db=float((10 * np.log10(power(b - a) / e)).mean()),
    )


def mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def gain(clean, noisy, after):
    tug = after - noisy
    return dict(
        clean_pct=clean,
        noisy_pct=noisy,
        denoised_pct=after,
        tug_pp=tug,
        cgr_pct=100 * tug / (clean - noisy) if abs(clean - noisy) > 1e-6 else None,
    )


def evaluate_unit(args, model, c, unit, training):
    begin = time.perf_counter()
    if args.synthetic:
        x, score, info, seed = data.synthetic(c, unit, 42 + data.units(c).index(unit))
    else:
        x, score, info, seed = data.real(c, unit, args.arms, args.device)
    channels = data.channels(c)
    fs = 128 if c == data.DEAP else 256
    task = data.TASK[c]
    latency = []

    def process(y, art):
        start = time.perf_counter()
        z = call(model, y, fs, channels, task, args.track, art, args.batch_size)
        latency.append((time.perf_counter() - start) * 1000 / len(y))
        return z

    def scores(y):
        return {arm: 100 * score(y, arm) for arm in args.arms}

    clean = scores(x)
    preserved = scores(process(x, None))
    cells = []
    for art, noise in data.disturbances(c, x, info, seed, args.synthetic):
        grid = args.grid if art in data.ART else data.SPEC["snr_grids"]["EOG+EMG"]
        for snr in grid:
            y = (x + noise * 10 ** (-0.05 * snr)).astype(np.float32)
            z = process(y, art)
            cells.append(
                dict(
                    artifact=art, snr_db=snr, noisy=scores(y), denoised=scores(z), **signal(c, x, y, z)
                )
            )
    singles = [r for r in cells if r["artifact"] in data.ART]
    comp = [r for r in cells if r["artifact"] not in data.ART]
    results = {}
    for arm in args.arms:

        def avg(group, key):
            return float(np.mean([r[key][arm] for r in group]))

        results[arm] = dict(
            **gain(clean[arm], avg(singles, "noisy"), avg(singles, "denoised")),
            delta_clean_pp=preserved[arm] - clean[arm],
            composite_tug_pp=avg(comp, "denoised") - avg(comp, "noisy"),
        )
    params = model.count_parameters() if callable(getattr(model, "count_parameters", None)) else None
    if params is None and callable(getattr(model, "parameters", None)):
        params = sum(p.numel() for p in model.parameters())
    return dict(
        schema=SCHEMA,
        protocol_version=data.SPEC["version"],
        cohort=c,
        unit=unit,
        plugin_sha256=args.plugin_sha256,
        model=args.plugin.rsplit(":", 1)[1],
        track=args.track,
        evaluation_mode=args.mode.replace("-", "_"),
        training=training,
        synthetic=args.synthetic,
        snr_grid=args.grid,
        decoders=args.arms,
        sfreq=fs,
        shape=list(x.shape),
        units_expected=len(data.units(c)),
        units_valid=1,
        num_parameters=None if params is None else int(params),
        latency_ms_per_trial=latency[0],
        elapsed_s=time.perf_counter() - begin,
        metrics=results,
        conditions=cells,
        signal={k: mean(singles, k) for k in ("cc", "rrmse", "delta_snr_db")},
    )


def evaluate(args):
    ensure_runtime_on_path()
    args.arms = args.decoders.lower().split(",")
    if not set(args.arms) <= set(data.ARMS) or len(set(args.arms)) != len(args.arms):
        raise ValueError("Decoders must be p1, p2 or p1,p2")
    args.grid = (
        DEFAULT_GRID if args.snr_grid == "default" else list(map(float, args.snr_grid.split(",")))
    )
    if (
        len(set(args.grid)) != len(args.grid)
        or not np.isfinite(args.grid).all()
        or max(map(abs, args.grid)) > 100
    ):
        raise ValueError("Invalid SNR grid")
    if args.batch_size < 1 or (args.limit_units is not None and args.limit_units < 1):
        raise ValueError("Limits must be positive")
    if not args.synthetic:
        from ..data_prep.artifacts import REF, digest

        bank = paths().resolve_noise_dir()
        for art, ref in REF.items():
            file = bank / f"{art}_all_epochs.npy"
            if not file.is_file() or digest(file) != ref["sha256"]:
                raise ValueError(f"Unverified {art} bank. Run ted-bench prepare artifacts.")
        clean_file = bank / "EEG_all_epochs.npy"
        if clean_file.exists() and len(np.load(clean_file, mmap_mode="r")) != 4514:
            raise ValueError("Clean permutation length differs from v3")
    module = args.plugin.rpartition(":")[0]
    args.plugin_sha256 = (
        hashlib.sha256(Path(module).read_bytes()).hexdigest() if module.endswith(".py") else None
    )
    factory = plugin_class(args.plugin)
    output = args.output
    if output.exists() and any(output.rglob("*.json")):
        raise ValueError("Choose a fresh output directory to avoid mixing runs")
    groups = data.COHORTS if args.cohort == "all" else [args.cohort]
    for c in groups:
        limit = args.limit_units or (1 if args.synthetic else None)
        ids = data.units(c)[:limit]
        packs = {}
        for unit in ids:
            key = data.training_plan(c, unit)[2] if args.mode != "zeroshot" else "frozen"
            packs.setdefault(key, []).append(unit)
        for group in packs.values():
            model = factory()
            if not callable(getattr(model, "denoise", None)):
                raise ValueError("Plugin must implement denoise()")
            training = None
            if args.mode != "zeroshot":
                training = fit_plugin(model, c, group[0], args.synthetic)
            if callable(getattr(model, "eval", None)):
                model.eval()
            for unit in group:
                row = evaluate_unit(args, model, c, unit, training)
                folder = output / c
                folder.mkdir(parents=True, exist_ok=True)
                dest = folder / (unit + ".json")
                dest.with_suffix(".part").write_text(json.dumps(row, allow_nan=False), encoding="utf8")
                dest.with_suffix(".part").replace(dest)
        print(f"{c}: {len(ids)}/{len(data.units(c))} units, {args.mode}, {args.track}")
    return 0


def register(sub):
    parser = sub.add_parser("evaluate", help="Evaluate a user plugin on the six cohorts")
    parser.add_argument("--plugin", required=True, help="file.py:Class or module:Class")
    parser.add_argument("--cohort", choices=["all", *data.COHORTS], default="all")
    parser.add_argument("--track", choices=["blind", "oracle"], default="blind")
    parser.add_argument("--mode", choices=["zeroshot", "track2-finetune"], default="zeroshot")
    parser.add_argument("--decoders", default="p1,p2")
    parser.add_argument(
        "--snr-grid", default="default", help="Use --snr-grid=-5,0,2 for a diagnostic sweep"
    )
    parser.add_argument(
        "--synthetic", action="store_true", help="One unit per cohort unless --limit-units is set"
    )
    parser.add_argument("--limit-units", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu", help="Frozen decoder device")
    parser.add_argument("--output", type=Path, default=paths().output_root / "custom")
    parser.set_defaults(func=evaluate)
