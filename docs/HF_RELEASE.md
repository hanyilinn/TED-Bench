# Maintainer release procedure

Release only checkpoints listed in the packaged catalog. Each public relative path maps to its byte count, the SHA-256 of its original relative path for private audit matching, and the verified SHA-256 of the checkpoint contents. A path digest is a routing key. It never substitutes for hashing weight contents. The three inventories total 3,525 files and 31,326,026,170 bytes.

The tool accepts the private audit's weights.files rows or an object with a files list. A standard entry has path (canonical destination), bytes and optionally source (relative path under the source root) and group. Source defaults to path. A different source must match the pinned audit path digest. Never check the private audit into Git.

## Published weights

| Public model repository | Checkpoints | Pinned hashes |
|---|---:|---|
| [hhhhuyslc/TED-Bench-decoders](https://huggingface.co/hhhhuyslc/TED-Bench-decoders) | 3,027 | [Decoder checksums](../releases/TED-Bench-decoders/SHA256SUMS.json) |
| [hhhhuyslc/TED-Bench-baselines-pretrained](https://huggingface.co/hhhhuyslc/TED-Bench-baselines-pretrained) | 80 | [Pretraining checksums](../releases/TED-Bench-baselines-pretrained/SHA256SUMS.json) |
| [hhhhuyslc/TED-Bench-baselines-finetuned](https://huggingface.co/hhhhuyslc/TED-Bench-baselines-finetuned) | 418 | [Transfer checksums](../releases/TED-Bench-baselines-finetuned/SHA256SUMS.json) |

## Preview

Run on a trusted machine with the package installed. No network or writes are needed for this step.

```sh
python scripts/hub/build_release.py --manifest audit.json --dry-run
```

Supply `--source-root` to check actual file sizes and reject redirected source files. Without it the preview checks metadata only. Extra rows outside the catalog are counted and excluded. Wrong sizes, source substitutions and duplicate destinations fail the build. The inventory excludes raw data, artifact banks, cross-night decoders, legacy Sleep checkpoints and excluded models.

## Stage and review

Only run this step when staging writes are authorized. Use an empty, previously nonexistent destination and an immutable source snapshot.

```sh
python scripts/hub/build_release.py --manifest audit.json --source-root /path/to/snapshot --stage --output /path/to/release --link hard --jobs 4
```

Hard links require the same filesystem. Use `--link soft` to refer to a fixed source snapshot on another filesystem or `--link copy` for an independent copy. Never edit a linked checkpoint. The tool hashes every file in parallel and checks every digest against the packaged catalog. Each staged repository contains `manifest.json`, `SHA256SUMS.json` and a model card.

Review the full hash list, access terms and attribution and test the published layout against frozen inference before release. No source paths belong in public manifests.

## Publish only with approval

`--upload` is a separate network-writing operation. It requires the complete inventory, validates all three staged folders before writing to the Hub, creates missing public model repositories and sends batches of up to 100 allowlisted weights, followed by metadata. It targets the official Hugging Face endpoint. Authenticate as the repository owner with a write token using the Hub CLI outside this project. Never place credentials in arguments, manifests or tracked files.

```sh
python scripts/hub/build_release.py --manifest audit.json --upload --output /path/to/release --jobs 4
```

The three repositories are updated sequentially. Publication is not atomic. Verify all three revisions before announcing the release. Keep the approved snapshot immutable throughout staging and upload. Clients can pass `--revision` for a specific repository revision and `--verify` for offline local verification.
