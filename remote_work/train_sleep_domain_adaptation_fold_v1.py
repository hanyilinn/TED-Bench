#!/usr/bin/env python3
"""Train one fold-specific sleep target-domain denoiser adaptation arm."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, required=True)
    ap.add_argument("--corpus-dir", type=Path, required=True)
    ap.add_argument("--arm", choices=("all", "quality"), default="all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    pbytes = a.protocol.read_bytes()
    p = json.loads(pbytes)
    manifest = json.loads((a.corpus_dir / "manifest.json").read_text())
    if manifest["protocol_sha256"] != hashlib.sha256(pbytes).hexdigest():
        raise RuntimeError("corpus/protocol mismatch")
    corpus_path = a.corpus_dir / "corpus.npz"
    if hashlib.sha256(corpus_path.read_bytes()).hexdigest() != manifest["corpus_sha256"]:
        raise RuntimeError("corpus hash mismatch")

    sys.path.insert(0, str(a.project))
    sys.path.insert(0, str(a.project / "emotion_libeer" / "stage1_idea2_ft"))
    from ft_common import train_one

    with np.load(corpus_path) as z:
        X = np.asarray(z[f"X_{a.arm}"], dtype=np.float32)
        V = np.asarray(z["X_val"], dtype=np.float32)
    cfg = p["training"]
    fold = int(p["fold"])
    out_dir = (
        a.project / "denoisers" / "checkpoints_finetuned"
        / f"sleep_sleepedf78_fold{fold:02d}_shared_{a.tag}"
    )
    checkpoint = out_dir / f"{p['noise_type']}_{p['model']}_finetuned.pkl"
    metadata = a.corpus_dir / f"train_{a.tag}.json"
    if checkpoint.exists() or metadata.exists():
        raise SystemExit(
            f"refusing overwrite checkpoint={checkpoint.exists()} metadata={metadata.exists()}"
        )
    best, seconds = train_one(
        X,
        V,
        p["model"],
        p["noise_type"],
        seed=p["seed"],
        epochs=cfg["epochs"],
        lr=cfg["lr"],
        batch_size=cfg["batch_size"],
        lam_band=cfg["lambda_band"],
        lam_id=cfg["lambda_identity"],
        band_weights=cfg["band_weights"],
        device=a.device,
        out_path=checkpoint,
        label=f"sleep-fold{fold:02d}-domain-{a.arm}",
    )
    result = {
        "protocol_id": p["protocol_id"],
        "protocol_sha256": hashlib.sha256(pbytes).hexdigest(),
        "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "corpus_sha256": manifest["corpus_sha256"],
        "fold": fold,
        "arm": a.arm,
        "tag": a.tag,
        "train_shape": list(X.shape),
        "val_shape": list(V.shape),
        "best_validation_mse": float(best),
        "seconds": float(seconds),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    metadata.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
