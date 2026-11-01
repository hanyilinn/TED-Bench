#!/usr/bin/env python3
"""
Parallel PhysioNet dataset downloader with skip-existing and resume support.
Usage:
    python download_parallel.py --dataset sleep-edfx --workers 6
    python download_parallel.py --dataset chbmit --workers 6
    python download_parallel.py --dataset erpbci --workers 6
"""
import argparse
import os
import sys
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BASE_URL = "https://physionet.org/files"
DATA_DIR = Path("/data2/ylhan2026/09_Benchmark_EEGDenoise/data")


def fetch_file_list(dataset, version, prefix=""):
    """Fetch list of file paths from PhysioNet RECORDS or directory listing."""
    records_url = f"{BASE_URL}/{dataset}/{version}/RECORDS"
    try:
        req = urllib.request.Request(records_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            files = [line.decode().strip() for line in resp if line.decode().strip()]
            if files:
                print(f"  Found {len(files)} files from RECORDS")
                return files
    except Exception:
        print(f"  RECORDS not available, trying directory listing...")

    # Fallback: parse directory listing
    dir_url = f"{BASE_URL}/{dataset}/{version}/{prefix}"
    try:
        req = urllib.request.Request(dir_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode()
            import re
            files = re.findall(r'href="([^"]+\.edf)"', html)
            files = list(set(files))  # dedup
            # Add prefix
            files = [f"{prefix}{f}" for f in files]
            print(f"  Found {len(files)} files from directory listing")
            return files
    except Exception as e:
        print(f"  Error fetching file list: {e}")
        return []


def fetch_sleep_edfx_files():
    """Get all Sleep-EDFx files (cassette + telemetry)."""
    files = []
    # Sleep cassette
    cassette_url = f"{BASE_URL}/sleep-edfx/1.0.0/sleep-cassette/"
    try:
        req = urllib.request.Request(cassette_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            import re
            html = resp.read().decode()
            edfs = list(set(re.findall(r'href="([^"]+\.edf)"', html)))
            for f in edfs:
                files.append(f"sleep-cassette/{f}")
            print(f"  Sleep cassette: {len(edfs)} files")
    except Exception as e:
        print(f"  Error: {e}")

    # Sleep telemetry
    telem_url = f"{BASE_URL}/sleep-edfx/1.0.0/sleep-telemetry/"
    try:
        req = urllib.request.Request(telem_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            import re
            html = resp.read().decode()
            edfs = list(set(re.findall(r'href="([^"]+\.edf)"', html)))
            for f in edfs:
                files.append(f"sleep-telemetry/{f}")
            print(f"  Sleep telemetry: {len(edfs)} files")
    except Exception as e:
        print(f"  Error: {e}")

    return files


def fetch_chbmit_files(max_subjects=None):
    """Get CHB-MIT files. Optionally limit to N subjects with most seizures."""
    records_url = f"{BASE_URL}/chbmit/1.0.0/RECORDS"
    try:
        req = urllib.request.Request(records_url)
        with urllib.request.urlopen(req, timeout=30) as resp:
            all_files = [line.decode().strip() for line in resp if line.decode().strip()]
    except Exception as e:
        print(f"  Error: {e}")
        return []

    if max_subjects:
        # Get subjects with most seizures
        seizure_url = f"{BASE_URL}/chbmit/1.0.0/RECORDS-WITH-SEIZURES"
        try:
            req = urllib.request.Request(seizure_url)
            with urllib.request.urlopen(req, timeout=30) as resp:
                seizure_files = set(line.decode().strip() for line in resp if line.decode().strip())
        except Exception:
            seizure_files = set()

        # Count seizures per subject
        from collections import Counter
        subj_counts = Counter()
        for f in seizure_files:
            subj = f.split("/")[0]
            subj_counts[subj] += 1

        # Select top subjects
        top_subjects = [s for s, _ in subj_counts.most_common(max_subjects)]
        files = [f for f in all_files if f.split("/")[0] in top_subjects]
        print(f"  Selected {len(files)} files from top {max_subjects} subjects")
        print(f"  Subjects: {', '.join(top_subjects)}")
        print(f"  Seizure files among selected: {sum(1 for f in files if f in seizure_files)}")
        return files
    else:
        print(f"  Total {len(all_files)} files")
        return all_files


def download_file(args):
    """Download a single file. Returns (filepath, success, message)."""
    url, dest, retries = args
    dest = Path(dest)

    # Skip if already downloaded and has reasonable size (>1KB)
    if dest.exists():
        size = dest.stat().st_size
        if size > 1024:
            return (str(dest), True, f"exists ({size//1024}KB)")
        else:
            dest.unlink()  # Remove truncated file

    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(retries):
        try:
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            dest.write_bytes(data)
            size_kb = len(data) // 1024
            return (str(dest), True, f"OK ({size_kb}KB)")
        except urllib.error.HTTPError as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return (str(dest), False, f"HTTP {e.code}")
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return (str(dest), False, str(e)[:80])

    return (str(dest), False, "max retries exceeded")


def main():
    parser = argparse.ArgumentParser(description="Parallel PhysioNet downloader")
    parser.add_argument("--dataset", required=True,
                        choices=["sleep-edfx", "chbmit", "erpbci"],
                        help="Dataset to download")
    parser.add_argument("--workers", type=int, default=6,
                        help="Parallel download workers (default: 6)")
    parser.add_argument("--retries", type=int, default=3,
                        help="Retry count per file (default: 3)")
    parser.add_argument("--max-chbmit-subjects", type=int, default=10,
                        help="Max CHB-MIT subjects to download (default: 10)")
    args = parser.parse_args()

    # --- Prepare file list ---
    print(f"\n{'='*60}")
    print(f" Preparing {args.dataset} download...")
    print(f"{'='*60}")

    if args.dataset == "sleep-edfx":
        files = fetch_sleep_edfx_files()
        version = "1.0.0"
        dataset_name = "sleep-edfx"
        out_dir = DATA_DIR / "sleep" / "sleep-edfx"
    elif args.dataset == "chbmit":
        files = fetch_chbmit_files(max_subjects=args.max_chbmit_subjects)
        version = "1.0.0"
        dataset_name = "chbmit"
        out_dir = DATA_DIR / "epilepsy" / "chbmit"
    elif args.dataset == "erpbci":
        files = fetch_file_list("erpbci", "1.0.0")
        version = "1.0.0"
        dataset_name = "erpbci"
        out_dir = DATA_DIR / "erp" / "erpbci"

    if not files:
        print("  No files found! Aborting.")
        sys.exit(1)

    # Count existing files
    existing = 0
    for f in files:
        if (out_dir / f).exists() and (out_dir / f).stat().st_size > 1024:
            existing += 1

    print(f"\n  Total files: {len(files)}")
    print(f"  Already downloaded: {existing}")
    print(f"  Remaining: {len(files) - existing}")
    print(f"  Workers: {args.workers}")
    print(f"  Output: {out_dir}")

    # --- Build download tasks ---
    tasks = []
    total_size_est = 0
    for f in files:
        url = f"{BASE_URL}/{dataset_name}/{version}/{f}"
        dest = out_dir / f
        if dest.exists() and dest.stat().st_size > 1024:
            continue  # Skip existing
        tasks.append((url, str(dest), args.retries))

    if not tasks:
        print("\n  All files already downloaded!")
        return

    print(f"\n{'='*60}")
    print(f" Downloading {len(tasks)} files with {args.workers} workers...")
    print(f"{'='*60}\n")

    # --- Download ---
    start_time = time.time()
    completed = 0
    failed = 0
    total_bytes = 0

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download_file, task): task for task in tasks}

        for future in as_completed(futures):
            path, success, msg = future.result()
            completed += 1
            if success:
                total_bytes += Path(path).stat().st_size
            else:
                failed += 1

            elapsed = time.time() - start_time
            speed = total_bytes / elapsed / 1024 if elapsed > 0 else 0
            pct = completed * 100 // len(tasks)
            filename = os.path.basename(path)

            status = "✓" if success else "✗"
            print(f"  [{completed}/{len(tasks)} {pct}%] {status} {filename} - {msg} "
                  f"({speed:.0f} KB/s)")

    # --- Summary ---
    elapsed = time.time() - start_time
    total_mb = total_bytes / (1024 * 1024)
    print(f"\n{'='*60}")
    print(f" Download Complete!")
    print(f"  Time: {elapsed/60:.1f} min")
    print(f"  Downloaded: {total_mb:.0f} MB")
    print(f"  Failed: {failed}/{completed}")
    print(f"  Output: {out_dir}")
    du_cmd = f"du -sh {out_dir}"
    os.system(du_cmd)
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
