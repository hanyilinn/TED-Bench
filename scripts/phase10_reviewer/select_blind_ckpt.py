"""Select one official checkpoint per denoiser using EEGdenoiseNet source test windows."""
from mtb_eeg.config import paths, package_root, runtime_root, ensure_runtime_on_path
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

MTB = Path(__file__).resolve().parents[2]
SOURCE = paths().data_root / "pretraining"
LEGACY = paths().cache_root


def metrics(pred, target):
    """Per-window Pearson CC and temporal relative RMSE (source evaluator conventions)."""
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError(f"Prediction shape {pred.shape} differs from target {target.shape}")
    rrmse = np.sqrt(np.mean((pred - target)**2, axis=1)) / np.maximum(
        np.sqrt(np.mean(target**2, axis=1)), 1e-8)
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = target - target.mean(axis=1, keepdims=True)
    cc = (pc * tc).sum(axis=1) / np.maximum(
        np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1), 1e-12)
    if not (np.isfinite(cc).all() and np.isfinite(rrmse).all()):
        raise ValueError("Nonfinite source metric")
    return cc, rrmse


def windows(path):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.ndim < 2 or np.prod(x.shape[1:]) != 512 or not len(x):
        raise ValueError(f"Expected nonempty single-channel 512-sample windows in {path}: {x.shape}")
    return x.reshape(len(x), 512)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--models", default="all14", help="all14 or comma-separated model names")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    sys.path[:0] = [str(MTB / "src"), str(MTB / "scripts/phase9_snr10_v21")]
    import torch
    from snr10_pools import ALL_14_1D_MODELS, ARTIFACTS, SAFE_INFER_BATCH
    from model_factory import forward_1d_model, load_pretrained_eegdn_model

    models = ALL_14_1D_MODELS if args.models == "all14" else [m.strip() for m in args.models.split(",")]
    if set(models) - set(ALL_14_1D_MODELS) or len(set(models)) != len(models):
        p.error("expected distinct official 1D model names")
    device = torch.device(f"cuda:{args.gpu}")
    data = {art: (windows(SOURCE / f"{art}_test_input.npy"), windows(SOURCE / f"{art}_test_output.npy"))
            for art in ARTIFACTS}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, mapping = [], {}
    with torch.inference_mode():
        for name in models:
            scores = {}
            for checkpoint in ARTIFACTS:
                net = load_pretrained_eegdn_model(name, checkpoint, legacy_root=LEGACY,
                                                  mtb_root=MTB, device=device)
                cell_scores = []
                batch = min(SAFE_INFER_BATCH[name], 64)
                for art, (x, y) in data.items():
                    if x.shape != y.shape:
                        raise ValueError(f"Mismatched source pair for {art}: {x.shape}, {y.shape}")
                    torch.manual_seed(0)
                    sums = np.zeros(2)
                    for start in range(0, len(x), batch):
                        sl = slice(start, start + batch)
                        xb = torch.tensor(x[sl], dtype=torch.float32, device=device)
                        pred = forward_1d_model(net, name, xb).cpu().numpy()
                        cc, rr = metrics(pred, y[sl])
                        sums += (cc.sum(), rr.sum())
                    cc, rr = sums / len(x)
                    cell_scores.append((cc, rr))
                    rows.append(dict(model=name, checkpoint=checkpoint, test_artifact=art,
                                     n_windows=len(x), cc=cc, rrmse=rr))
                scores[checkpoint] = np.mean(cell_scores, axis=0)
                del net
            mapping[name] = min(ARTIFACTS, key=lambda a: (-scores[a][0], scores[a][1]))
            print(f"{name}: {mapping[name]}", flush=True)
    matrix = args.out_dir / "blind_ckpt_matrix.csv"
    with matrix.with_suffix(".csv.tmp").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    matrix.with_suffix(".csv.tmp").replace(matrix)
    selection = args.out_dir / "blind_ckpt_selection.json"
    selection.with_suffix(".json.tmp").write_text(json.dumps(mapping, indent=2) + "\n", encoding="utf-8")
    selection.with_suffix(".json.tmp").replace(selection)


if __name__ == "__main__":
    main()
