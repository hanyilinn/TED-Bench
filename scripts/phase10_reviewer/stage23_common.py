"""Shared phase 10 paths, condition grids and paired reporting."""
from __future__ import annotations

from mtb_eeg.config import paths as configured_paths, package_root, runtime_root, ensure_runtime_on_path
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts" / "phase9_snr10_v21")]
from snr10_test_noise import noise_dir_kwargs, resolve_noise_dir
from aggregate_v21_benchmark import ARTIFACTS, COMP_SNRS, SNR_10, TASK_META, bootstrap_ci

BASE = "track2_ft_snr10_cleanreg"
CLASSICAL = "classical_snr10"
SSVEP = TASK_META["ssvep_deep"]["dir"]
SINGLES = tuple(f"{a}_{s:.1f}dB" for a in ARTIFACTS for s in SNR_10)
COMPOSITE = tuple(f"EOG+EMG_{s:.1f}dB" for s in COMP_SNRS)
VARIANTS = ("A1_mc_nospec", "A2_mc_perchnorm", "A3_mc_resamp256", "A4_1d_matched",
            "A4b_1d_matched_nospec", "A4c_1d_matched_perch", "A5_1d_bridge")
SSVEP_ONLY = VARIANTS[4:6]


def add_paths(parser, *, runner=False):
    parser.add_argument("--mtb-root", type=Path, default=ROOT)
    parser.add_argument("--out-dir", type=Path, help="Defaults to <mtb-root>/runs/phase10_reviewer")
    if runner:
        parser.add_argument("--legacy-root", type=Path,
                            default=configured_paths().cache_root)
        parser.add_argument("--gpu", type=int, default=0)
        parser.add_argument("--ddim-steps", type=int, default=25)
        parser.add_argument("--ddim-eta", type=float, default=1.0)
        parser.add_argument("--ddim-k-avg", type=int, default=2)


def isolated(path):
    path = path.resolve()
    protected = {BASE, CLASSICAL, *("results_ssvep_artifact_eval_win1p0" + suffix
                                   for suffix in ("", "_loso", "_protocols"))}
    if protected.intersection(p.lower() for p in path.parts):
        raise ValueError(f"Protected v2.1 directory: {path}")
    return path


def paths(args):
    args.mtb_root = args.mtb_root.resolve()
    args.out_dir = isolated(args.out_dir or args.mtb_root / "runs/phase10_reviewer")
    args.history = args.mtb_root / "runs/phase9_snr10_v21"
    args.reports = isolated(args.mtb_root / "leaderboard/phase10_reviewer")
    return args


def setup_device(args):
    args.legacy_root = Path(args.legacy_root).resolve()
    runtime = (args.mtb_root / "src/mtb_eeg/_runtime").resolve()
    # Pickles reference top-level packages. A cached package overrides sys.path.
    roots = [str(args.legacy_root), str(runtime)]
    sys.path[:] = roots + [p for p in sys.path if p not in roots]
    legacy_utils = args.legacy_root / "utils"
    if (legacy_utils / "noise_injector_v2.py").is_file():
        for name in ("utils.noise_injector_v2", "utils"):
            origin = getattr(sys.modules.get(name), "__file__", None)
            if origin and Path(origin).resolve().parent != legacy_utils:
                del sys.modules[name]
        import utils
        # Some legacy trees omit __init__.py, while the bundled package has one.
        if str(legacy_utils) not in utils.__path__:
            utils.__path__ = [str(legacy_utils), *utils.__path__]

    import torch

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        return f"cuda:{args.gpu}"
    return "cpu"


def paired(delta):
    from scipy.stats import wilcoxon

    d = np.round(np.asarray(delta, dtype=float), 12)
    if d.ndim != 1 or not len(d) or not np.isfinite(d).all():
        raise ValueError("Expected finite paired observations")
    lo, hi = bootstrap_ci(d, n_boot=5000, seed=42)
    p = float(wilcoxon(d, alternative="two-sided").pvalue) if d.any() else 1.0
    return dict(n=len(d), delta_pp=float(d.mean()), ci_low_pp=lo, ci_high_pp=hi, p=p)


def report(directory, stem, title, notes, rows):
    directory.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0])
    with isolated(directory / (stem + ".csv")).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    def line(values):
        return "| " + " | ".join(str(x) for x in values) + " |"

    lines = ["# " + title, "", notes, "",
             "Scores are percentages. Differences and paired 95% bootstrap intervals are in "
             "percentage points (5,000 draws, seed 42). Tests use two-sided Wilcoxon signed ranks.",
             "", line(keys), line(["---"] * len(keys))]
    for row in rows:
        lines.append(line(f"{v:.5g}" if isinstance(v, float) else v for v in row.values()))
    isolated(directory / (stem + ".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
