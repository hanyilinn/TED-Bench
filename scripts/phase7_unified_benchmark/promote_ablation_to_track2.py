"""Promote completed ablation_ft_mse_pc (passband=task, per_channel, spec_weight=0.0)
results & checkpoints into track2_ft_aligned to avoid redundant GPU compute."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", type=Path, default=paths().output_root / "phase7_unified")
    ap.add_argument("--src-tag", default="ablation_ft_mse_pc")
    ap.add_argument("--dst-tag", default="track2_ft_aligned")
    ap.add_argument("--task-dir", required=True, help="e.g. mi_bci, ssvep_ssvep_bench, sleep_sleepedf2mass")
    ap.add_argument("--models", default="ResCNN,EEGDnet,EEGIFNet,CT_DCENet,GCTNet")
    args = ap.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for m in models:
        src_m = args.runs_dir / args.src_tag / args.task_dir / m
        dst_m = args.runs_dir / args.dst_tag / args.task_dir / m
        if not src_m.is_dir():
            print(f"[SKIP] missing {src_m}")
            continue
        dst_m.mkdir(parents=True, exist_ok=True)
        n_json = 0
        for jf in sorted(src_m.glob("*.json")):
            dst_jf = dst_m / jf.name
            if dst_jf.is_file():
                continue
            d = json.loads(jf.read_text(encoding="utf-8"))
            if d.get("status") != "complete":
                continue
            d["run_tag"] = args.dst_tag
            d["promoted_from"] = args.src_tag
            tmp = dst_jf.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(d), encoding="utf-8")
            tmp.replace(dst_jf)
            n_json += 1
        # Copy checkpoint file or ckpts/ directory
        n_ckpt = 0
        for ck in src_m.glob("*.pt"):
            dst_ck = dst_m / ck.name
            if not dst_ck.is_file():
                shutil.copy2(ck, dst_ck)
                n_ckpt += 1
        src_ckdir = src_m / "ckpts"
        if src_ckdir.is_dir():
            dst_ckdir = dst_m / "ckpts"
            dst_ckdir.mkdir(parents=True, exist_ok=True)
            for ck in src_ckdir.glob("*.pt"):
                dst_ck = dst_ckdir / ck.name
                if not dst_ck.is_file():
                    shutil.copy2(ck, dst_ck)
                    n_ckpt += 1
        print(f"[PROMOTED] {args.task_dir}/{m}: {n_json} json shards, {n_ckpt} ckpts -> {args.dst_tag}")


if __name__ == "__main__":
    main()
