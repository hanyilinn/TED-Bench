"""Unified command-line interface (`mtb-eeg`) for community and research workflows."""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path
from typing import List, Sequence

from mtb_eeg.config import MTBConfig, load_protocol
from mtb_eeg.denoiser.base import BaseDenoiser
from mtb_eeg.denoiser.classical import (
    ASRDenoiser,
    BandpassNotchDenoiser,
    ICAICLabelDenoiser,
    IdentityDenoiser,
    WaveletBayesDenoiser,
)
from mtb_eeg.denoiser.neural import NEURAL_ARCHITECTURES, NeuralDenoiser
from mtb_eeg.evaluation.runner import evaluate
from mtb_eeg.metrics.efficiency import profile_denoiser
from mtb_eeg.reporting.tables import load_summary_csv, render_latex_table, render_markdown_leaderboard
from mtb_eeg.tasks.emotion import EmotionDEAPTaskAdapter
from mtb_eeg.tasks.mi import MITaskAdapter
from mtb_eeg.tasks.sleep import SleepTaskAdapter
from mtb_eeg.tasks.ssvep import SSVEPTaskAdapter
from mtb_eeg.tasks.synthetic import SyntheticTaskAdapter


def _load_denoiser_spec(spec: str, config: MTBConfig, device: str) -> BaseDenoiser:
    """Resolve a built-in denoiser name or ``module.path:ClassOrFactory`` plugin."""
    builtin_classical = {
        "Identity": IdentityDenoiser,
        "BandpassNotch": BandpassNotchDenoiser,
        "WaveletBayes": WaveletBayesDenoiser,
        "ASR": ASRDenoiser,
        "ICA_ICLabel": ICAICLabelDenoiser,
    }
    if spec in builtin_classical:
        return builtin_classical[spec]()
    if spec in NEURAL_ARCHITECTURES:
        return NeuralDenoiser(spec, config=config, device=device)
    if ":" in spec:
        mod_name, attr_name = spec.split(":", 1)
        mod = importlib.import_module(mod_name)
        obj = getattr(mod, attr_name)
        instance = obj() if callable(obj) and not isinstance(obj, BaseDenoiser) else obj
        if not isinstance(instance, BaseDenoiser):
            raise TypeError(f"Plugin '{spec}' did not resolve to a BaseDenoiser instance")
        return instance
    raise ValueError(
        f"Unknown denoiser '{spec}'. Use a built-in name ({list(builtin_classical) + list(NEURAL_ARCHITECTURES)}) "
        "or 'module.path:ClassName'."
    )


def _cmd_list_tasks(args: argparse.Namespace) -> int:
    del args
    proto = load_protocol()
    print(f"MTB-EEG Protocol: {proto['version']}")
    for tname, tcfg in proto["tasks"].items():
        ds = ", ".join(tcfg["datasets"].keys())
        print(f"  - {tname:<8s} | metric={tcfg['metric']:<18s} | sfreq={tcfg['sfreq_hz']}Hz | datasets=[{ds}]")
    return 0


def _cmd_list_baselines(args: argparse.Namespace) -> int:
    del args
    proto = load_protocol()
    print("Classical / Spatial:", ", ".join(proto["classical_baselines"]))
    print("Core Neural (5):   ", ", ".join(proto["core_neural_baselines"]))
    print("Extended Neural:   ", ", ".join(proto["extended_neural_baselines"]))
    return 0


def _cmd_quickstart(args: argparse.Namespace) -> int:
    tasks = args.tasks or ["mi", "sleep", "emotion", "ssvep"]
    adapters = [SyntheticTaskAdapter(t, n_subjects=args.n_subjects) for t in tasks]
    denoisers = [IdentityDenoiser(), BandpassNotchDenoiser(), WaveletBayesDenoiser()]
    res = evaluate(
        denoisers=denoisers,
        adapters=adapters,
        output_dir=args.output,
        protocols=("frozen_clean", "noise_augmented"),
        artifacts=("EOG", "EMG", "ECG", "motion"),
        snr_db=(-5.0, 0.0, 5.0),
        run_profiling=True,
        bootstrap_resamples=500,
    )
    md = render_markdown_leaderboard(res["summary"])
    out_md = Path(args.output) / "leaderboard.md"
    out_md.write_text(md, encoding="utf-8")
    print(f"Quickstart complete! Results written to {Path(args.output).resolve()}")
    print(f"Summary rows: {len(res['summary'])}, cell rows: {len(res['cells'])}, signal rows: {len(res['signals'])}")
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    config = MTBConfig.from_env(legacy_root=args.legacy_root, data_root=args.data_root, weights_root=args.weights_root)
    denoisers = [_load_denoiser_spec(s, config=config, device=args.device) for s in args.denoisers]
    adapters = []
    for t in args.tasks:
        if t == "mi":
            adapters.append(MITaskAdapter(config=config))
        elif t == "sleep":
            adapters.append(SleepTaskAdapter(config=config))
        elif t == "emotion":
            adapters.append(EmotionDEAPTaskAdapter(config=config, endpoint="V"))
            adapters.append(EmotionDEAPTaskAdapter(config=config, endpoint="A"))
        elif t == "emotion_v":
            adapters.append(EmotionDEAPTaskAdapter(config=config, endpoint="V"))
        elif t == "emotion_a":
            adapters.append(EmotionDEAPTaskAdapter(config=config, endpoint="A"))
        elif t == "ssvep":
            adapters.append(SSVEPTaskAdapter(config=config))
        elif t.startswith("synthetic:"):
            adapters.append(SyntheticTaskAdapter(t.split(":", 1)[1]))
        else:
            raise ValueError(
                f"Unknown task '{t}'. Supported: mi, sleep, emotion, emotion_v, emotion_a, ssvep, synthetic:<task>"
            )

    proto = load_protocol()
    if args.snr_grid == "core":
        snrs = proto["snr_grids"]["core"]
    elif args.snr_grid == "extended":
        snrs = proto["snr_grids"]["extended"]
    else:
        snrs = [float(s) for s in args.snr_grid.split(",")]

    res = evaluate(
        denoisers=denoisers,
        adapters=adapters,
        output_dir=args.output,
        protocols=tuple(args.protocols),
        artifacts=tuple(args.artifacts),
        snr_db=snrs,
        limit_splits=args.limit_splits,
        device=args.device,
        run_profiling=not args.no_profile,
        bootstrap_resamples=args.bootstrap,
    )
    md = render_markdown_leaderboard(res["summary"])
    (Path(args.output) / "leaderboard.md").write_text(md, encoding="utf-8")
    print(f"Evaluation complete! Written to {Path(args.output).resolve()} ({len(res['summary'])} summary rows)")
    return 0


def _cmd_profile(args: argparse.Namespace) -> int:
    config = MTBConfig.from_env(legacy_root=args.legacy_root, weights_root=args.weights_root)
    rows = []
    shape = tuple(int(x) for x in args.shape.split("x"))
    for spec in args.denoisers:
        den = _load_denoiser_spec(spec, config=config, device=args.device)
        rows.append(profile_denoiser(den, shape=shape, sfreq=args.sfreq, warmup=args.warmup, repeats=args.repeats))
    print(json.dumps(rows, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    rows = load_summary_csv(args.input)
    out = render_latex_table(rows) if args.format == "latex" else render_markdown_leaderboard(rows)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(out, encoding="utf-8")
    else:
        print(out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mtb-eeg", description="MTB-EEG Downstream EEG Denoising Benchmark CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_lt = sub.add_parser("list-tasks", help="List registered MTB-EEG tasks and datasets")
    p_lt.set_defaults(func=_cmd_list_tasks)

    p_lb = sub.add_parser("list-baselines", help="List built-in classical and neural denoiser baselines")
    p_lb.set_defaults(func=_cmd_list_baselines)

    p_qs = sub.add_parser("quickstart", help="Run zero-data synthetic benchmark across all 4 tasks on CPU")
    p_qs.add_argument("--tasks", nargs="+", choices=["mi", "sleep", "emotion", "ssvep"], default=None)
    p_qs.add_argument("--n-subjects", type=int, default=3)
    p_qs.add_argument("--output", type=Path, default=Path("runs/quickstart"))
    p_qs.set_defaults(func=_cmd_quickstart)

    p_ev = sub.add_parser("eval", help="Evaluate built-in or custom BaseDenoiser plugins on MTB-EEG tasks")
    p_ev.add_argument("--denoisers", nargs="+", required=True, help="Built-in names or 'module:Class' specs")
    p_ev.add_argument("--tasks", nargs="+", required=True, help="Tasks (mi, ssvep, synthetic:mi, ...)")
    p_ev.add_argument("--protocols", nargs="+", default=["frozen_clean", "noise_augmented"])
    p_ev.add_argument("--artifacts", nargs="+", default=["EOG", "EMG", "ECG", "motion"])
    p_ev.add_argument("--snr-grid", default="core", help="'core' (-5,0,5), 'extended' (-7..+2), or comma-separated floats")
    p_ev.add_argument("--limit-splits", type=int, default=None)
    p_ev.add_argument("--device", default="cuda:0")
    p_ev.add_argument("--legacy-root", type=Path, default=None)
    p_ev.add_argument("--data-root", type=Path, default=None)
    p_ev.add_argument("--weights-root", type=Path, default=None)
    p_ev.add_argument("--bootstrap", type=int, default=5000)
    p_ev.add_argument("--no-profile", action="store_true")
    p_ev.add_argument("--output", type=Path, required=True)
    p_ev.set_defaults(func=_cmd_eval)

    p_pr = sub.add_parser("profile", help="Profile denoiser latency, throughput, peak memory, and parameters")
    p_pr.add_argument("--denoisers", nargs="+", required=True)
    p_pr.add_argument("--shape", default="16x22x1024", help="Batch shape NxCxT")
    p_pr.add_argument("--sfreq", type=float, default=256.0)
    p_pr.add_argument("--warmup", type=int, default=2)
    p_pr.add_argument("--repeats", type=int, default=5)
    p_pr.add_argument("--device", default="cuda:0")
    p_pr.add_argument("--legacy-root", type=Path, default=None)
    p_pr.add_argument("--weights-root", type=Path, default=None)
    p_pr.add_argument("--output", type=Path, default=None)
    p_pr.set_defaults(func=_cmd_profile)

    p_rp = sub.add_parser("report", help="Render standard_results.csv to Markdown or IEEE LaTeX")
    p_rp.add_argument("--input", type=Path, required=True)
    p_rp.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    p_rp.add_argument("--output", type=Path, default=None)
    p_rp.set_defaults(func=_cmd_report)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
