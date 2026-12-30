"""Batch 2.2 Launcher: DEAP 5-denoiser symmetry (ResCNN + CT_DCENet P1/P2/P3) + classical/spatial baselines."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
ensure_runtime_on_path()
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import run_gpu_pool

DEAP_SUBJECTS = (2, 3, 4, 6, 7, 8, 10, 11, 12, 15, 18, 19, 20, 22, 23, 24, 26, 27, 28, 31)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    p.add_argument("--workers-per-gpu", type=int, default=3)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--run-dir", type=Path, default=paths().output_root / "phase2/deap_5model")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    worker = Path(__file__).resolve().with_name("deap_5model_worker.py")
    jobs = []
    for s in DEAP_SUBJECTS:
        out_json = args.run_dir / "shards" / f"sub{s:02d}.json"
        cmd = [
            sys.executable, "-u", str(worker),
            "--subject", str(s), "--legacy-root", str(args.legacy_root),
            "--output", str(out_json), "--work-dir", str(args.run_dir / "work"),
        ]
        jobs.append((f"deap/sub{s:02d}", out_json, cmd))
    if args.limit is not None:
        jobs = jobs[: args.limit]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_gpu_pool(jobs=jobs, gpus=gpus, workers_per_gpu=args.workers_per_gpu, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
