"""Batch 2.1 Launcher: Run full SSVEP integration (105 subjects) across all 4 GPUs."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run_gpu_pool


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--run-dir", type=Path, default=paths().output_root / "phase2/ssvep_full")
    p.add_argument("--datasets", nargs="+", default=["ssvep_bench", "ssvep_beta"])
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    worker = Path(__file__).resolve().with_name("ssvep_worker.py")
    jobs = []
    for ds in args.datasets:
        base = args.legacy_root / "results_ssvep_artifact_eval_win1p0" / ds / "cross_block"
        for sub_dir in sorted(base.iterdir()):
            if not (sub_dir / "manifest.json").is_file():
                continue
            sub = sub_dir.name
            out_json = args.run_dir / "shards" / ds / f"{sub}.json"
            cmd = [
                sys.executable,
                "-u",
                str(worker),
                "--dataset",
                ds,
                "--subject",
                sub,
                "--legacy-root",
                str(args.legacy_root),
                "--output",
                str(out_json),
            ]
            jobs.append((f"{ds}/{sub}", out_json, cmd))

    if args.limit is not None:
        jobs = jobs[: args.limit]

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_gpu_pool(jobs=jobs, gpus=gpus, workers_per_gpu=args.workers_per_gpu, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
