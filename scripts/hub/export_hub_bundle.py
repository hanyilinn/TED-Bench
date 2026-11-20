"""Assemble modular HuggingFace Hub release bundles for MTB-EEG.

Splits checkpoints cleanly under HuggingFace's per-repo size guidance:
  1. `baselines/`         (`hanyilinn/mtb-eeg-baselines-v1`, ~3.2 GiB): reference denoisers + noise_source
  2. `decoders_core/`     (`hanyilinn/mtb-eeg-decoders-v1`, ~3.3 GiB): MI + DEAP + SSVEP frozen P1/P2 decoders
  3. `decoders_sleep_sw/` (`hanyilinn/mtb-eeg-decoders-sleep-sw-v1`, ~12.3 GiB): MASS-SS3 + Sleep-EDF subject-wise P1/P2
  4. `decoders_sleep_cn/` (`hanyilinn/mtb-eeg-decoders-sleep-cn-v1`, ~44.9 GiB): Sleep-EDF cross-night (150 splits) P1/P2

Supports `--dry-run` to inventory file counts and sizes without copying files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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

    noise_dir = legacy_root / "denoisers" / "noise_source"
    if noise_dir.is_dir():
        for f in sorted(noise_dir.rglob("*")):
            if f.is_file():
                items.append((f, f"noise_source/{f.relative_to(noise_dir).as_posix()}"))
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

    deap_full = legacy_root / "experiments" / "benchmark_deap_matched_20261104" / "run_r1" / "full"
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
    if dry_run:
        return summary

    dest_dir.mkdir(parents=True, exist_ok=True)
    checksums: Dict[str, str] = {}
    for src, rel in items:
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        checksums[rel] = _sha256(dst)

    (dest_dir / "SHA256SUMS.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")
    readme = (
        f"---\nlicense: apache-2.0\ntags:\n- eeg\n- bci\n- denoising\n- benchmark\n---\n\n"
        f"# {title} (`{repo_id}`)\n\n"
        f"Part of **MTB-EEG** (Multi-Task Downstream Benchmark for EEG Denoising Models).\n\n"
        f"- Files: `{len(items)}` (`{summary['total_gb']} GiB`)\n"
        f"- Integrity manifest: `SHA256SUMS.json`\n\n"
        f"## Upload Command\n\n```bash\nhuggingface-cli upload {repo_id} {dest_dir} . --repo-type model\n```\n"
    )
    (dest_dir / "README.md").write_text(readme, encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--legacy-root", type=Path, default=Path("/data2/ylhan2026/09_Benchmark_EEGDenoise"))
    p.add_argument("--output-dir", type=Path, default=Path("/data2/ylhan2026/MTB-EEG/hub_release_v1"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", nargs="+", default=["baselines", "decoders_core", "decoders_sleep_sw", "decoders_sleep_cn"])
    args = p.parse_args()

    bundles = {
        "baselines": (_collect_baselines(args.legacy_root), "hanyilinn/mtb-eeg-baselines-v1", "MTB-EEG Reference Denoisers & Noise Source"),
        "decoders_core": (_collect_core_decoders(args.legacy_root), "hanyilinn/mtb-eeg-decoders-v1", "MTB-EEG Frozen P1/P2 Decoders (MI, DEAP, SSVEP)"),
        "decoders_sleep_sw": (_collect_sleep_decoders(args.legacy_root, ("subject_wise",)), "hanyilinn/mtb-eeg-decoders-sleep-sw-v1", "MTB-EEG Frozen P1/P2 Sleep Subject-Wise Decoders"),
        "decoders_sleep_cn": (_collect_sleep_decoders(args.legacy_root, ("cross_night",)), "hanyilinn/mtb-eeg-decoders-sleep-cn-v1", "MTB-EEG Frozen P1/P2 Sleep Cross-Night Decoders"),
    }
    report = {}
    for key in args.only:
        items, repo_id, title = bundles[key]
        report[key] = _materialize_bundle(items, args.output_dir / key, repo_id, title, args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
