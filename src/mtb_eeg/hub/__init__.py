"""Public weight inventory. No server locations or data are stored in this package."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from mtb_eeg.config import load_v3, paths

SPEC = load_v3()
REPOS = SPEC["hf"]
CATALOG = json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf8"))
MODELS = SPEC["methods"]["deep"]


def describe(path):
    size, _, _ = CATALOG[path]
    parts = path.split("/")
    group = "decoders"
    model = None
    if parts[0] in ("decoders", "finetuned"):
        group, cohort = parts[:2]
        if group == "finetuned":
            model = parts[2]
    elif parts[0] == "deap":
        cohort = "deap"
    else:
        group, cohort = "pretrained", None
        if parts[0] == "denoisers":
            name = parts[1].split("_", 1)[1].split("_best.")[0]
            model = "EEGIFNet" if name in ("INet", "MNet") else name
        else:
            model = next(m for m in MODELS if m.lower().replace("_", "") == parts[0].replace("_", ""))
    return dict(path=path, bytes=size, group=group, model=model, cohort=cohort)


def digest(file):
    h = hashlib.sha256()
    with Path(file).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def select(group, cohort="all", models="all"):
    names = MODELS if models == "all" else models.split(",")
    if set(names) - set(MODELS):
        raise ValueError("Unknown model. Run ted-bench list-baselines for supported names.")
    return [
        row
        for row in map(describe, CATALOG)
        if row["group"] == group
        and (not row["cohort"] or cohort in ("all", row["cohort"]))
        and (not row["model"] or row["model"] in names)
    ]


def check(file, row, sha):
    ref = CATALOG[row["path"]][2]
    if (
        not file.is_file()
        or file.stat().st_size != row["bytes"]
        or (ref and ref != sha)
        or digest(file) != sha
    ):
        raise ValueError(f"Size or SHA-256 mismatch: {row['path']}")


def local(root, path):
    if path not in CATALOG:
        raise ValueError("Unlisted checkpoint")
    file = root / path
    if file.resolve() != file:
        raise ValueError("Symlink in weights destination")
    return file


def fetch(group, filename, revision):
    try:
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=REPOS[group],
                filename=filename,
                endpoint=os.environ.get("HF_ENDPOINT") or "https://huggingface.co",
                revision=revision,
            )
        )
    except ImportError:
        raise ValueError("Install the full extra for Hub downloads") from None
    except Exception:
        raise ValueError(
            f"Cannot fetch {REPOS[group]}/{filename}. Check release availability, "
            "HF_ENDPOINT, TLS/proxy and hf auth login for restricted endpoints."
        ) from None


def download(args):
    root = paths().weights_root.resolve()
    groups = [k for k in REPOS if args.all or getattr(args, k)]
    if not groups and not args.verify:
        raise ValueError("Choose a repository, --all or --verify")
    count = 0
    for group in groups or REPOS:
        rows = select(group, args.cohort, args.models)
        receipt = root / f"{group}.SHA256SUMS.json"
        known = json.loads(receipt.read_text(encoding="utf8")) if receipt.exists() else {}
        if args.verify:
            for row in rows:
                path = row["path"]
                file = local(root, path)
                if path in known or file.exists():
                    check(file, row, known.get(path, CATALOG[path][2]))
                    count += 1
            continue
        sums = json.loads(fetch(group, "SHA256SUMS.json", args.revision).read_text(encoding="utf8"))
        for row in rows:
            path = row["path"]
            sha = sums.get(path)
            if not isinstance(sha, str) or len(sha) != 64:
                raise ValueError(f"Missing SHA-256 for {path}")
            if sha != CATALOG[path][2]:
                raise ValueError(f"Hub SHA-256 differs from the pinned catalog: {path}")
            target = local(root, path)
            if not target.exists() or digest(target) != sha:
                source = fetch(group, path, args.revision)
                check(source, row, sha)
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temp = Path(stream.name)
                try:
                    shutil.copyfile(source, temp)
                    check(temp, row, sha)
                    temp.replace(target)
                finally:
                    temp.unlink(missing_ok=True)
            else:
                check(target, row, sha)
            known[path] = sha
            count += 1
        if rows:
            tmp = receipt.with_suffix(".part")
            tmp.write_text(json.dumps(known, sort_keys=True, indent=2), encoding="utf8")
            tmp.replace(receipt)
    if not count:
        raise ValueError("No matching installed weights to verify")
    print(f"{count} checkpoints verified")
    return 0


def register(sub):
    p = sub.add_parser("download", help="Install selected weights or verify local files offline")
    for group, flag in zip(
        ("decoders", "pretrained", "finetuned"),
        ("decoders", "baselines-pretrained", "baselines-finetuned"),
    ):
        p.add_argument("--" + flag, dest=group, action="store_true")
    p.add_argument("--all", action="store_true")
    p.add_argument("--verify", action="store_true", help="Offline verification only")
    p.add_argument("--models", default="all")
    p.add_argument("--cohort", choices=["all", *SPEC["datasets"]], default="all")
    p.add_argument("--revision", default="main")
    p.set_defaults(func=download)
