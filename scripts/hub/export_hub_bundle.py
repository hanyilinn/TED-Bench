"""Retired v1 layout inspector. No export or upload in v3."""
from __future__ import annotations

from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple


def _collect_baselines(legacy_root: Path) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    ckpt_dir = legacy_root / "denoisers" / "checkpoints"
    if ckpt_dir.is_dir():
        for f in sorted(ckpt_dir.rglob("*")):
            if f.is_file() and f.suffix in (".pkl", ".pt", ".pth", ".json"):
                items.append((f, f"denoisers/{f.relative_to(ckpt_dir).as_posix()}"))

    ft128 = legacy_root / "experiments" / "emotion_deap_rescnn_ct_exploratory_20260927" / "checkpoints"
    if ft128.is_dir():
        for f in sorted(ft128.rglob("*")):
            if f.is_file() and f.suffix in (".pkl", ".pt", ".pth", ".json"):
                items.append((f, f"denoisers_128hz/{f.relative_to(ft128).as_posix()}"))

    models_dir = legacy_root / "denoisers" / "models"
    if models_dir.is_dir():
        for f in sorted(models_dir.glob("*.py")):
            items.append((f, f"models/{f.name}"))

    return items


def _collect_core_decoders(legacy_root: Path) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    mi_root = legacy_root / "results_mi_v2_artifact_eval"
    if mi_root.is_dir():
        for prot in ("frozen_clean", "noise_augmented"):
            for f in sorted(mi_root.glob(f"*/*/*/classifier_checkpoints/{prot}/**/*")):
                if f.is_file():
                    items.append((f, f"mi/{f.relative_to(mi_root).as_posix()}"))
        for f in sorted(mi_root.glob("*/*/*/manifest.json")):
            items.append((f, f"mi/{f.relative_to(mi_root).as_posix()}"))

    for sdir, prefix in (
        (legacy_root / "results_ssvep_artifact_eval_win1p0", "ssvep_win1p0"),
        (legacy_root / "results_ssvep_artifact_eval_win1p0_loso", "ssvep_loso"),
        (legacy_root / "results_ssvep_artifact_eval_win1p0_protocols", "ssvep_protocols"),
    ):
        if not sdir.is_dir():
            continue
        for f in sorted(sdir.glob("*/*/*/manifest.json")):
            items.append((f, f"{prefix}/{f.relative_to(sdir).as_posix()}"))
        for f in sorted(sdir.glob("*/*/*/classifier_checkpoints/**/*")):
            if f.is_file() and ("denoiser_aware" not in f.parts):
                items.append((f, f"{prefix}/{f.relative_to(sdir).as_posix()}"))

    deap_full = paths().weights_root / "deap"
    if deap_full.is_dir():
        for arm in ("FC", "NA"):
            for f in sorted(deap_full.glob(f"sub*/*/*/{arm}/fold*.pt")):
                items.append((f, f"deap/{f.relative_to(deap_full).as_posix()}"))
            for f in sorted(deap_full.glob(f"sub*/*/*/{arm}/manifest.json")):
                items.append((f, f"deap/{f.relative_to(deap_full).as_posix()}"))
    return items


def _collect_sleep_decoders(legacy_root: Path, paradigms: Tuple[str, ...]) -> List[Tuple[Path, str]]:
    items: List[Tuple[Path, str]] = []
    sl_root = legacy_root / "results_sleep_artifact_eval_v1"
    if not sl_root.is_dir():
        return items
    for ds in ("mass_ss3", "sleepedf78"):
        for para in paradigms:
            pdir = sl_root / ds / para
            if not pdir.is_dir():
                continue
            for prot in ("frozen_clean", "noise_augmented"):
                for f in sorted(pdir.glob(f"*/classifier_checkpoints/{prot}/**/*")):
                    if f.is_file():
                        items.append((f, f"sleep/{f.relative_to(sl_root).as_posix()}"))
            for f in sorted(pdir.glob("*/manifest.json")):
                items.append((f, f"sleep/{f.relative_to(sl_root).as_posix()}"))
    return items


def _materialize_bundle(
    items: List[Tuple[Path, str]],
    dest_dir: Path,
    repo_id: str,
    title: str,
    dry_run: bool,
) -> Dict[str, object]:
    total_bytes = sum(src.stat().st_size for src, _ in items)
    summary = {
        "repo_id": repo_id,
        "dest_dir": str(dest_dir),
        "n_files": len(items),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "dry_run": dry_run,
    }
    if not dry_run:
        raise ValueError("The archived inventory is read-only")
    return summary


def main() -> None:
    """Retired: this v1 exporter included raw arrays and must not stage v3."""
    if "--dry-run" not in __import__("sys").argv:
        raise SystemExit("Archived v1 inventory only. Use --dry-run. Never publish this legacy bundle.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-root", type=Path, default=paths().cache_root)
    p.add_argument("--output-dir", type=Path, default=paths().output_root / "hub_release_v1")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", nargs="+", default=["baselines", "decoders_core", "decoders_sleep_sw", "decoders_sleep_cn"])
    args = p.parse_args()

    bundles = {
        "baselines": (_collect_baselines(args.legacy_root), "archived/baselines", "MTB-EEG Reference Denoisers"),
        "decoders_core": (_collect_core_decoders(args.legacy_root), "archived/decoders", "MTB-EEG Frozen P1/P2 Decoders (MI, DEAP, SSVEP)"),
        "decoders_sleep_sw": (_collect_sleep_decoders(args.legacy_root, ("subject_wise",)), "archived/decoders-sleep-sw", "MTB-EEG Frozen P1/P2 Sleep Subject-Wise Decoders"),
        "decoders_sleep_cn": (_collect_sleep_decoders(args.legacy_root, ("cross_night",)), "archived/decoders-sleep-cn", "MTB-EEG Frozen P1/P2 Sleep Cross-Night Decoders"),
    }
    report = {}
    for key in args.only:
        items, repo_id, title = bundles[key]
        report[key] = _materialize_bundle(items, args.output_dir / key, repo_id, title, args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
