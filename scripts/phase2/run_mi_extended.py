"""Batch 2.3a Launcher: Run MI BandpassNotch + ASR + ICA_ICLabel + 6 extended neural models across 77 splits."""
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
    p.add_argument("--run-dir", type=Path, default=paths().output_root / "phase2/mi_extended")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    worker = Path(__file__).resolve().with_name("mi_extended_worker.py")
    jobs = []
    for ds in ("mi_bci", "openbmi_mi"):
        for para in ("cross_session", "zero_cal"):
            base = args.legacy_root / "results_mi_v2_artifact_eval" / ds / para
            if not base.is_dir():
                continue
            for sp_dir in sorted(base.iterdir()):
                if not (sp_dir / "manifest.json").is_file():
                    continue
                sp = sp_dir.name
                out_json = args.run_dir / "shards" / ds / para / f"{sp}.json"
                cmd = [
                    sys.executable,
                    "-u",
                    str(worker),
                    "--dataset",
                    ds,
                    "--paradigm",
                    para,
                    "--split",
                    sp,
                    "--legacy-root",
                    str(args.legacy_root),
                    "--output",
                    str(out_json),
                ]
                jobs.append((f"{ds}/{para}/{sp}", out_json, cmd))

    if args.limit is not None:
        jobs = jobs[: args.limit]
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    run_gpu_pool(jobs=jobs, gpus=gpus, workers_per_gpu=args.workers_per_gpu, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
