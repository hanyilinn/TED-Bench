#!/usr/bin/env python3
"""Download the complete OpenBMI/GigaDB dataset with resume support.

The downloader reads the public S3 object listing rather than relying on a
hard-coded subject list. Files are first written with a ``.part`` suffix and
atomically renamed only after their size matches the S3 manifest.
"""

from __future__ import annotations

from mtb_eeg.config import paths
import argparse
import csv
from mtb_eeg._runtime import file_lock as fcntl
import hashlib
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


BUCKET_URL = "https://s3.ap-northeast-1.wasabisys.com/gigadb-datasets"
PREFIX = "live/pub/10.5524/100001_101000/100542/"
DEFAULT_DEST = paths().data_root / "openbmi/raw"


@dataclass(frozen=True)
class ObjectInfo:
    key: str
    size: int
    etag: str
    last_modified: str

    @property
    def relative_path(self) -> str:
        return self.key[len(PREFIX) :]

    @property
    def url(self) -> str:
        return f"{BUCKET_URL}/{urllib.parse.quote(self.key, safe='/')}"


def _xml_text(node: ET.Element, name: str) -> str:
    child = node.find(f"{{http://s3.amazonaws.com/doc/2006-03-01/}}{name}")
    if child is None or child.text is None:
        return ""
    return child.text


def list_objects() -> list[ObjectInfo]:
    objects: list[ObjectInfo] = []
    token: str | None = None

    while True:
        query = {"list-type": "2", "prefix": PREFIX, "max-keys": "1000"}
        if token:
            query["continuation-token"] = token
        url = f"{BUCKET_URL}?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=60) as response:
            root = ET.fromstring(response.read())

        namespace = "{http://s3.amazonaws.com/doc/2006-03-01/}"
        for entry in root.findall(f"{namespace}Contents"):
            key = _xml_text(entry, "Key")
            size = int(_xml_text(entry, "Size"))
            if key and not key.endswith("/"):
                objects.append(
                    ObjectInfo(
                        key=key,
                        size=size,
                        etag=_xml_text(entry, "ETag").strip('"'),
                        last_modified=_xml_text(entry, "LastModified"),
                    )
                )

        if _xml_text(root, "IsTruncated").lower() != "true":
            break
        token = _xml_text(root, "NextContinuationToken")
        if not token:
            raise RuntimeError("S3 listing is truncated but has no continuation token")

    objects.sort(key=lambda item: item.relative_path)
    if not objects:
        raise RuntimeError("The OpenBMI S3 listing returned no files")
    return objects


def write_manifest(objects: list[ObjectInfo], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["relative_path", "size_bytes", "etag", "last_modified", "url"])
        for item in objects:
            writer.writerow(
                [item.relative_path, item.size, item.etag, item.last_modified, item.url]
            )
    os.replace(temporary, path)


def human_size(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.2f} {unit}"
        value /= 1024
    raise AssertionError("unreachable")


def required_bytes(objects: list[ObjectInfo], destination: Path) -> int:
    required = 0
    for item in objects:
        final_path = destination / item.relative_path
        part_path = final_path.with_name(final_path.name + ".part")
        if final_path.exists() and final_path.stat().st_size == item.size:
            continue
        partial_size = part_path.stat().st_size if part_path.exists() else 0
        if partial_size > item.size:
            raise RuntimeError(
                f"Partial file is larger than expected: {part_path} "
                f"({partial_size} > {item.size})"
            )
        required += item.size - partial_size
    return required


def download_one(item: ObjectInfo, destination: Path, limit_rate: str) -> None:
    final_path = destination / item.relative_path
    part_path = final_path.with_name(final_path.name + ".part")
    final_path.parent.mkdir(parents=True, exist_ok=True)

    if final_path.exists():
        actual = final_path.stat().st_size
        if actual == item.size:
            return
        raise RuntimeError(
            f"Existing completed file has the wrong size: {final_path} "
            f"({actual} != {item.size})"
        )

    if part_path.exists() and part_path.stat().st_size == item.size:
        os.replace(part_path, final_path)
        return

    command = [
        "curl",
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--continue-at",
        "-",
        "--retry",
        "30",
        "--retry-delay",
        "10",
        "--retry-all-errors",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "120",
        "--limit-rate",
        limit_rate,
        "--output",
        str(part_path),
        item.url,
    ]
    while True:
        try:
            subprocess.run(command, check=True)
            break
        except subprocess.CalledProcessError as error:
            print(
                f"curl exited with status {error.returncode}; "
                "retrying this file in 60 seconds",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(60)

    actual = part_path.stat().st_size
    if actual != item.size:
        raise RuntimeError(
            f"Downloaded file has the wrong size: {part_path} ({actual} != {item.size})"
        )
    os.replace(part_path, final_path)


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_checksums(
    destination: Path, manifest_dir: Path, object_paths: set[str]
) -> None:
    checksum_file = destination / "100542.md5"
    if not checksum_file.exists():
        raise RuntimeError("Official checksum file was not downloaded")

    report_path = manifest_dir / "md5_verification.tsv"
    temporary = report_path.with_suffix(report_path.suffix + ".tmp")
    failures = 0
    checked = 0

    with checksum_file.open(encoding="utf-8") as source, temporary.open(
        "w", newline="", encoding="utf-8"
    ) as report:
        writer = csv.writer(report, delimiter="\t")
        writer.writerow(["relative_path", "expected_md5", "actual_md5", "status"])
        for line in source:
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue
            expected, raw_path = fields
            relative_path = raw_path.removeprefix("./")

            # GigaDB's checksum file contains a self-checksum for an empty
            # manifest and a backup readme that is not present in the bucket.
            if relative_path == "100542.md5":
                writer.writerow([relative_path, expected, "", "SKIP_SELF_REFERENCE"])
                continue
            if relative_path not in object_paths:
                writer.writerow([relative_path, expected, "", "SKIP_NOT_IN_S3"])
                continue

            path = destination / relative_path
            actual = md5_file(path)
            status = "OK" if actual == expected else "MISMATCH"
            writer.writerow([relative_path, expected, actual, status])
            checked += 1
            failures += status != "OK"
            print(f"[MD5 {checked}] {status} {relative_path}", flush=True)

    os.replace(temporary, report_path)
    if failures:
        raise RuntimeError(f"MD5 verification failed for {failures} file(s)")
    print(f"MD5 verification passed for {checked} files", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument(
        "--limit-rate",
        default="10M",
        help="curl transfer limit, for example 10M (default: %(default)s)",
    )
    parser.add_argument(
        "--list-only", action="store_true", help="write the S3 manifest and exit"
    )
    parser.add_argument(
        "--skip-md5", action="store_true", help="skip final official MD5 verification"
    )
    args = parser.parse_args()

    destination = args.dest.resolve()
    dataset_root = destination.parent
    manifest_dir = dataset_root / "manifests"
    lock_path = dataset_root / "download.lock"
    dataset_root.mkdir(parents=True, exist_ok=True)

    with lock_path.open("a+", encoding="utf-8") as lock_handle:
        try:
            fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another OpenBMI downloader holds {lock_path}", file=sys.stderr)
            return 2
        lock_handle.seek(0)
        lock_handle.truncate()
        lock_handle.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
        lock_handle.flush()

        print("Reading the official OpenBMI S3 object listing...", flush=True)
        objects = list_objects()
        total_size = sum(item.size for item in objects)
        manifest_path = manifest_dir / "s3_manifest.tsv"
        write_manifest(objects, manifest_path)
        print(
            f"Manifest: {len(objects)} files, {human_size(total_size)} "
            f"({total_size} bytes)",
            flush=True,
        )
        print(f"Manifest written to {manifest_path}", flush=True)
        if args.list_only:
            return 0

        destination.mkdir(parents=True, exist_ok=True)
        needed = required_bytes(objects, destination)
        available = shutil.disk_usage(destination).free
        reserve = 5 * 1024**3
        print(
            f"Remaining download: {human_size(needed)}; free space: {human_size(available)}",
            flush=True,
        )
        if available < needed + reserve:
            raise RuntimeError(
                f"Insufficient free space: need {human_size(needed + reserve)}, "
                f"have {human_size(available)}"
            )

        started = time.monotonic()
        for index, item in enumerate(objects, start=1):
            final_path = destination / item.relative_path
            if final_path.exists() and final_path.stat().st_size == item.size:
                print(
                    f"[{index}/{len(objects)}] SKIP {item.relative_path} "
                    f"({human_size(item.size)})",
                    flush=True,
                )
                continue
            print(
                f"[{index}/{len(objects)}] GET  {item.relative_path} "
                f"({human_size(item.size)})",
                flush=True,
            )
            download_one(item, destination, args.limit_rate)
            print(f"[{index}/{len(objects)}] OK   {item.relative_path}", flush=True)

        if not args.skip_md5:
            verify_checksums(
                destination,
                manifest_dir,
                {item.relative_path for item in objects},
            )

        elapsed = time.monotonic() - started
        completion_path = dataset_root / "DOWNLOAD_COMPLETE.txt"
        completion_path.write_text(
            "\n".join(
                [
                    f"completed_utc={datetime.now(timezone.utc).isoformat()}",
                    f"files={len(objects)}",
                    f"bytes={total_size}",
                    f"elapsed_seconds={elapsed:.3f}",
                    f"md5_verified={not args.skip_md5}",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        print(f"OpenBMI download complete in {elapsed / 3600:.2f} hours", flush=True)
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted; rerun the same command to resume", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise SystemExit(1)
