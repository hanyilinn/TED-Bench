"""Allowlist-only TED-Bench staging. No network unless --upload is explicitly selected."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil

from mtb_eeg.hub import CATALOG, REPOS, describe, digest


def plan(manifest):
    """Accept the private five-field audit or a public list of canonical records."""
    rows = manifest.get("weights", manifest)["files"]
    lookup = {v[1]: key for key, v in CATALOG.items()}
    selected = {}
    excluded = 0
    for entry in rows:
        if isinstance(entry, list):
            source, size, group, model, tag = entry
            dest = lookup.get(hashlib.sha256(source.encode()).hexdigest())
        else:
            dest = entry["path"]
            source = entry.get("source", dest)
            size = entry["bytes"]
            group = entry.get("group")
        if dest not in CATALOG:
            excluded += 1
            continue
        row = describe(dest)
        if source != dest and hashlib.sha256(source.encode()).hexdigest() != CATALOG[dest][1]:
            raise ValueError(f"Source does not match allowlist: {dest}")
        if group and row["group"] != group or size != row["bytes"] or dest in selected:
            raise ValueError(f"Unexpected group, size or duplicate: {dest}")
        if PurePosixPath(source).is_absolute() or ".." in PurePosixPath(source).parts:
            raise ValueError("Only relative source paths are supported")
        selected[dest] = source
    return selected, excluded


def checked_source(root, rel, dest):
    file = root / rel
    if (
        file.resolve() != file
        or not file.is_relative_to(root)
        or not file.is_file()
        or file.stat().st_size != CATALOG[dest][0]
    ):
        raise ValueError(f"Missing, redirected or wrong size: {dest}")
    return file


def card(group, rows):
    total = sum(r["bytes"] for r in rows)
    flag = "decoders" if group == "decoders" else "baselines-" + group
    return f"""---
license: apache-2.0
library_name: pytorch
tags:
- eeg
- denoising
- ted-bench
---
# {REPOS[group]}

TED-Bench v3.0 {group} weights. This release contains {len(rows)} files ({total:,} bytes).
See manifest.json and SHA256SUMS.json for the exact inventory.

Use the [TED-Bench CLI](https://github.com/hanyilinn/TED-Bench) to select weights with
`ted-bench download --{flag}`. Run `ted-bench download --verify` after installation.
Only load trusted PyTorch and pickle files. Hashes check integrity, not authorship.

These research weights are derived from EEG studies. No recordings or artifact arrays
are distributed. Obtain your own data under each provider's terms, including DEAP
and MASS approvals. Respect privacy, ethics review and restrictions on reuse.
These models have no clinical validation.

Cite Yilin Han, Aiping Liu, Heng Cui, Jin Yin and Xun Chen,
*A Unified Task-Oriented Benchmark for Evaluating EEG Denoising in Downstream Decoding*,
submitted to IEEE JBHI. Cite the original datasets and model implementations as well.
See the repository NOTICE for third-party attribution.
"""


def stage(selected, root, out, link, jobs):
    if out.exists():
        raise ValueError("Stage into a new directory")
    files = {k: checked_source(root, v, k) for k, v in selected.items()}
    for dest, src in files.items():
        target = out / describe(dest)["group"] / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        if link == "hard":
            os.link(src, target)
        elif link == "soft":
            target.symlink_to(src)
        else:
            shutil.copyfile(src, target)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        hashes = dict(zip(files, pool.map(digest, [out / describe(p)["group"] / p for p in files])))
    for group in REPOS:
        folder = out / group
        keys = sorted(p for p in files if describe(p)["group"] == group)
        if not keys:
            continue
        for k in keys:
            expected = CATALOG[k][2]
            if expected and expected != hashes[k]:
                raise ValueError(f"Historical digest mismatch: {k}")
        rows = [describe(k) for k in keys]
        for name, obj in (
            ("manifest.json", dict(version="3.0.0", repo_id=REPOS[group], files=rows)),
            ("SHA256SUMS.json", {k: hashes[k] for k in keys}),
        ):
            (folder / name).write_text(json.dumps(obj, indent=2), encoding="utf8")
        (folder / "README.md").write_text(card(group, rows), encoding="utf8")


def upload(selected, out, jobs):
    """Revalidate all three inventories before any write. Only named paths can be sent."""
    if set(selected) != set(CATALOG):
        raise ValueError("Upload requires all 3525 approved files")
    batches = {}
    for group in REPOS:
        folder = out / group
        keys = sorted(k for k in selected if describe(k)["group"] == group)
        rows = [describe(k) for k in keys]
        if (folder / "README.md").read_text(encoding="utf8") != card(group, rows):
            raise ValueError("Changed card")
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
        if manifest != dict(version="3.0.0", repo_id=REPOS[group], files=rows):
            raise ValueError("Changed inventory")
        sums = json.loads((folder / "SHA256SUMS.json").read_text(encoding="utf8"))
        if set(sums) != set(keys):
            raise ValueError("Unexpected checksum inventory")
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for k, sha in zip(keys, pool.map(digest, [folder / k for k in keys])):
                size, _, expected = CATALOG[k]
                if (
                    (folder / k).stat().st_size != size
                    or sha != sums[k]
                    or (expected and expected != sha)
                ):
                    raise ValueError(f"Changed staged file: {k}")
        batches[group] = keys
    from huggingface_hub import HfApi

    api = HfApi(endpoint="https://huggingface.co")
    for group, keys in batches.items():
        repo = REPOS[group]
        api.create_repo(repo_id=repo, repo_type="model", private=False, exist_ok=True)
        for batch in [keys[i : i + 100] for i in range(0, len(keys), 100)] + [
            ["manifest.json", "SHA256SUMS.json", "README.md"]
        ]:
            api.upload_folder(
                repo_id=repo, folder_path=str(out / group), allow_patterns=batch, repo_type="model"
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--source-root", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--link", choices=["hard", "soft", "copy"], default="hard")
    p.add_argument("--jobs", type=int, default=4)
    action = p.add_mutually_exclusive_group(required=True)
    for name in ("dry-run", "stage", "upload"):
        action.add_argument("--" + name, action="store_true")
    args = p.parse_args()
    chosen, excluded = plan(json.loads(args.manifest.read_text(encoding="utf-8-sig")))
    if not chosen:
        p.error("No approved files")
    if args.jobs < 1:
        p.error("--jobs must be positive")
    preview = {}
    for group, repo in REPOS.items():
        keys = sorted(k for k in chosen if describe(k)["group"] == group)
        preview[repo] = dict(files=len(keys), bytes=sum(CATALOG[k][0] for k in keys), sample=keys[:2])
    print(json.dumps(dict(repositories=preview, excluded=excluded), indent=2))
    if args.dry_run:
        if args.source_root:
            for k, v in chosen.items():
                checked_source(args.source_root.resolve(), v, k)
        return
    if not args.output or (args.stage and not args.source_root):
        p.error("Provide --output and, when staging, --source-root")
    if args.stage:
        stage(chosen, args.source_root.resolve(), args.output.resolve(), args.link, args.jobs)
    else:
        upload(chosen, args.output.resolve(), args.jobs)


if __name__ == "__main__":
    main()
