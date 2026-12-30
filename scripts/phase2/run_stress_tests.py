"""Batch 2.4a Launcher: composite-artifact and oracle-mismatch stress tests (74 splits across 4 tasks)."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run_gpu_pool

DEAP_SUBJECTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 18, 19, 20, 22, 23, 24, 26, 27, 28, 31)


def _list_dirs(base: Path):
    if not base.is_dir():
        return []
    return [d.name for d in sorted(base.iterdir()) if (d / "manifest.json").is_file()]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--run-dir", type=Path, default=paths().output_root / "phase2/stress_tests")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    worker = Path(__file__).resolve().with_name("stress_test_worker.py")
    lr = args.legacy_root

    specs = []  # (task, dataset, paradigm, split)
    for sp in _list_dirs(lr / "results_mi_v2_artifact_eval" / "mi_bci" / "cross_session"):
        specs.append(("mi", "mi_bci", "cross_session", sp))
    for sp in _list_dirs(lr / "results_ssvep_artifact_eval_win1p0" / "ssvep_bench" / "cross_block"):
        specs.append(("ssvep", "ssvep_bench", "cross_block", sp))
    for sp in _list_dirs(lr / "results_sleep_artifact_eval_v1" / "sleepedf78" / "subject_wise"):
        specs.append(("sleep", "sleepedf78", "subject_wise", sp))
    for s in DEAP_SUBJECTS:
        specs.append(("emotion", "deap", "subject_dependent_trial_cv", f"sub{s:02d}"))

    jobs = []
    for task, ds, para, sp in specs:
        out_json = args.run_dir / "shards" / task / ds / f"{sp}.json"
        cmd = [
            sys.executable, "-u", str(worker),
            "--task", task, "--dataset", ds, "--paradigm", para, "--split", sp,
            "--legacy-root", str(lr), "--output", str(out_json),
        ]
        jobs.append((f"{task}/{ds}/{sp}", out_json, cmd))

    if args.limit is not None:
        jobs = jobs[: args.limit]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_gpu_pool(jobs=jobs, gpus=gpus, workers_per_gpu=args.workers_per_gpu, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
