"""Fail closed on private paths, secrets, datasets and model files in Git's publishable tree."""

from pathlib import Path
import re
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BLOCK = set(
    ".npy .npz .edf .bdf .gdf .vhdr .eeg .mat .h5 .hdf .hdf5 .fif .pkl .joblib .ckpt .pth .pt .onnx .safetensors .bin .dat .hea .pem .key .ppk .zip .rar .tar .gz .7z .whl".split()
)
RULES = {
    "private path": r"/data[2]/|[A-Z]:[\\/](?:Users|Documents)[\\/]|/hom[e]/[^/\s]+/|[.]ssh[\\/]|id_(?:rsa|ed25519)\b",
    "legacy tree": r"09[_]Benchmark_EEGDenoise|10[_]TSception-main|05[_]Deep_Learning_EEGDenoising|asset_registry[.]json",
    "IP": r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    "credential": r"""-----BEGIN [^-\n]*PRIVATE KEY-----|(?:gh[pousr]|hf)_[A-Za-z0-9]{22,}|github_pat_[a-zA-Z0-9_]{22,}|(?:password|token)\s*=\s*['"][^'"\s]{8,}|https?://[^/\s:@]+:[^/\s@]+@""",
}


def scan(files):
    issues = []
    for p in files:
        if p.is_symlink() or p.suffix.lower() in BLOCK or p.stat().st_size > 10_000_000:
            issues.append((p, "forbidden asset or link"))
            continue
        blob = p.read_bytes()
        if b"\0" in blob:
            if p.suffix.lower() not in (".png", ".jpg", ".jpeg", ".pdf", ".gif", ".ico"):
                issues.append((p, "unknown binary"))
            continue
        s = blob.decode("utf-8", errors="replace")
        for kind, pattern in RULES.items():
            if re.search(pattern, s, re.I):
                issues.append((p, kind))
    return issues


if __name__ == "__main__":
    files = subprocess.check_output(["git", "ls-files", "-co", "--exclude-standard", "-z"], cwd=ROOT)
    paths = [ROOT / p for p in files.decode().split("\0") if p and (ROOT / p).is_file()]
    problems = scan(paths)
    for path, kind in problems:
        print(kind, path.relative_to(ROOT))
    print(f"{len(paths)} files scanned, {len(problems)} findings")
    sys.exit(bool(problems))
