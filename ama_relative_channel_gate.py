#!/usr/bin/env python3
"""Build and train a split-safe AMA-relative channel-gating intervention.

This is intentionally a narrow *mechanism experiment*, not a replacement for
the benchmark.  It tests whether the target-domain fine-tuning target is harmed
by sustained high-amplitude channels as detected by the self-contained rule in
``github_reference/Detect/AMA-EEG-main/data_preprocess/
nt_find_bad_channels_custom.m``.

Scope fixed before execution
----------------------------
* dataset/protocol: SEED, subject-dependent (within subject-session),
  classifier-trial-held-out;
* denoiser/noise: EEGDnet / EMG;
* detector: the AMA *relative* bad-channel rule only, calculated separately
  within each train or validation trial.  The detector uses
  ``abs(x) > 3 * median(abs(x))`` and flags a channel when that holds for more
  than 40% of its samples;
* no absolute 30-uV rule, ICA, ICLabel, EEGLAB, FieldTrip, or the AMA 125-Hz
  preprocessing is claimed or invoked here.  This is therefore called an
  ``AMA-relative bad-channel-rule port``, never a full AMA audit.

The intervention has three equal-size, within-trial arms:

``good``
    Keep the non-flagged channel identities.
``blind``
    A quality-blind, topology-spread channel set with the same channel count.
``random``
    A fixed-seed random channel set with the same channel count.

All arms use exactly the same source trials, source windows, number of channel
rows, optimization seed, model, noise type, learning rate, batch size and epoch
count.  No test waveform or test quality measurement is read while building the
protocol or fitting a checkpoint.  The persistent protocol JSON contains every
mask, seed, split identity and a SHA256 fingerprint, allowing later reviewers to
reconstruct the intervention exactly.

The corpus itself was already built from the current S6-fixed
``stage1_idea2_ft/corpus/seed`` split.  This tool refuses any protocol in which
train/validation and test trial identities overlap.  It creates new checkpoints
only; it never changes the published benchmark checkpoints or feature caches.

Typical use on the server::

  # 1) Frozen masks/protocol; this only reads train/validation corpus files.
  python3 ama_relative_channel_gate.py --mode build

  # 2) Train the three precommitted arms one at a time on an otherwise idle GPU.
  CUDA_VISIBLE_DEVICES=0 python3 ama_relative_channel_gate.py --mode train \
      --arm good --tag amarel_good_v1 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 python3 ama_relative_channel_gate.py --mode train \
      --arm blind --tag amarel_blind_v1 --device cuda:0
  CUDA_VISIBLE_DEVICES=0 python3 ama_relative_channel_gate.py --mode train \
      --arm random --tag amarel_random_v1 --device cuda:0

The validation-only signal gate is deliberately a separate later step.  Test
trials must not be used to choose between the arms.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DEFAULT_PROTOCOL = HERE / "results" / "ama_rel_gate_v1_protocol.json"

# Fixed before looking at the new arm's validation or test outcomes.  The
# selected channel count varies only because the documented detector's output
# varies, while each control uses that exact same count within the exact same
# subject/session/trial.
CONFIG = {
    "protocol_version": "ama_relative_channel_gate_v1",
    "dataset": "seed",
    "paradigm": "dep_trial_heldout",
    "parts": list(range(1, 46)),
    "model": "EEGDnet",
    "noise_type": "EMG",
    "epochs": 25,
    "lr": 1e-5,
    "batch_size": 256,
    "lam_band": 0.05,
    "lam_id": 1.0,
    "band_weights": [1.0, 1.0, 1.0, 1.0, 1.0],
    # The historical 8k-window shared model sees 7965*62 = 493,830 training
    # channel rows and 2880*62 = 178,560 validation rows.  Keeping 250 / 90
    # windows per part yields a comparable row budget after good-channel
    # selection while preserving every trial proportionally.
    "train_windows_per_part": 250,
    "val_windows_per_part": 90,
    "selection_seed": 20260917,
    "training_seed": 20260917,
    "detector": {
        "name": "AMA-relative bad-channel-rule port",
        "source_file": (
            "github_reference/Detect/AMA-EEG-main/data_preprocess/"
            "nt_find_bad_channels_custom.m"
        ),
        "input": (
            "each original corpus trial separately; raw200-to-256Hz model "
            "input represented by its retained contiguous 512-point windows"
        ),
        "relative_threshold_multiplier": 3.0,
        "bad_fraction_threshold": 0.40,
        "absolute_threshold_uv": None,
        "not_performed": [
            "AMA absolute 30-uV rule",
            "AMA 0.5-47Hz plus 200-to-125Hz preprocessing",
            "ICA/ICLabel/EEGLAB/FieldTrip/NoiseTools",
        ],
    },
}


def _canonical_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(obj: Any) -> str:
    return hashlib.sha256(_canonical_bytes(obj)).hexdigest()


def _token_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:16], 16)


def _protocol_digest(protocol: dict) -> str:
    body = dict(protocol)
    body.pop("protocol_sha256", None)
    return _sha256(body)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_new_json(path: Path, obj: dict) -> None:
    """Write a provenance artifact once; overwriting requires explicit action."""
    if path.exists():
        raise SystemExit(
            f"[ama-gate] refusing to overwrite existing artifact: {path}\n"
            "Choose a new protocol path after inspecting the old artifact.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True,
                               ensure_ascii=False) + "\n", encoding="utf-8")


def _allocate_proportional(capacities: list[int], total: int) -> list[int]:
    """Allocate a fixed window budget proportionally, with deterministic ties."""
    if not capacities or any(n <= 0 for n in capacities):
        raise ValueError(f"invalid capacities: {capacities}")
    if total > sum(capacities):
        raise ValueError(f"budget {total} exceeds capacity {sum(capacities)}")
    raw = np.asarray(capacities, dtype=np.float64) * total / sum(capacities)
    out = np.floor(raw).astype(int)
    remainder = total - int(out.sum())
    # Stable descending fractional remainder then original order.
    order = sorted(range(len(capacities)), key=lambda i: (-(raw[i] - out[i]), i))
    for i in order[:remainder]:
        out[i] += 1
    if np.any(out > np.asarray(capacities)):
        raise AssertionError((capacities, total, out.tolist()))
    return out.tolist()


def _strided_indices(n: int, k: int) -> list[int]:
    """Time-spread rows without consulting signal amplitude or labels."""
    if not 0 < k <= n:
        raise ValueError((n, k))
    if k == n:
        return list(range(n))
    # Midpoints of k equal temporal strata; unique by construction for k <= n.
    idx = np.floor((np.arange(k, dtype=np.float64) + 0.5) * n / k).astype(int)
    if len(np.unique(idx)) != k:
        raise AssertionError((n, k, idx))
    return idx.tolist()


def _blind_spread_channels(n_channels: int, k: int, token: str) -> list[int]:
    """Quality-blind and montage-spread channel control of size k."""
    if not 0 < k <= n_channels:
        raise ValueError((n_channels, k))
    offset = _token_seed("blind/" + token) % n_channels
    base = np.floor((np.arange(k, dtype=np.float64) + 0.5)
                    * n_channels / k).astype(int)
    out = np.sort((base + offset) % n_channels)
    if len(np.unique(out)) != k:
        raise AssertionError((n_channels, k, out))
    return out.astype(int).tolist()


def _random_channels(n_channels: int, k: int, token: str, seed: int) -> list[int]:
    """Fixed-seed quality-blind matched control of size k."""
    rng = np.random.default_rng(_token_seed(f"random/{seed}/{token}"))
    return np.sort(rng.choice(n_channels, size=k, replace=False)).astype(int).tolist()


def _ama_relative_bad_channels(block: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Exact relative rule algebra on one trial's retained model windows.

    ``block`` is [windows, channels, 512].  Concatenating all windows puts the
    time x channel matrix in the same orientation-independent form used by the
    MATLAB rule's ``median(abs(x(:)))`` and per-channel exceedance proportion.
    """
    if block.ndim != 3 or block.shape[-1] != 512:
        raise ValueError(f"expected [N,C,512], got {block.shape}")
    channel_time = np.transpose(block, (1, 0, 2)).reshape(block.shape[1], -1)
    median_abs = float(np.median(np.abs(channel_time, dtype=np.float64)))
    # Zero would make every nonzero sample an outlier.  Such a trial is not a
    # valid EEG source; fail loudly rather than invent a detector behaviour.
    if not np.isfinite(median_abs) or median_abs <= 0:
        raise ValueError(f"non-positive/non-finite median abs: {median_abs}")
    frac = np.mean(np.abs(channel_time) > 3.0 * median_abs, axis=1)
    bad = frac > 0.40  # MATLAB uses strictly greater: mean(1-w)>proportion.
    return bad.astype(bool), median_abs, frac.astype(np.float64)


def _part_blocks(x: np.ndarray, meta: dict, split: str) -> Iterable[tuple[int, np.ndarray]]:
    trials = [int(t) for t in meta[f"{split}_trials"]]
    per = meta[f"windows_per_trial_{split}"]
    pos = 0
    for trial in trials:
        n = int(per[str(trial)])
        yield trial, x[pos:pos + n]
        pos += n
    if pos != len(x):
        raise AssertionError((split, pos, len(x), meta["part"]))


def _build_protocol(corpus_dir: Path, parts: list[int]) -> dict:
    splits_path = corpus_dir / "splits.json"
    splits = _load_json(splits_path)
    if sorted(map(int, splits)) != parts:
        raise SystemExit("[ama-gate] corpus parts do not exactly equal frozen parts")

    blocks: list[dict] = []
    summary: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for part in parts:
        pfile = corpus_dir / f"p{part}.npz"
        mfile = corpus_dir / f"p{part}.json"
        if not pfile.exists() or not mfile.exists():
            raise SystemExit(f"[ama-gate] missing corpus input for part {part}")
        meta = _load_json(mfile)
        if meta != splits[str(part)]:
            raise SystemExit(f"[ama-gate] p{part}.json differs from splits.json")
        tr, va, te = (set(map(int, meta[k])) for k in
                      ("train_trials", "val_trials", "test_trials"))
        if tr & va or tr & te or va & te or len(tr | va | te) != meta["n_trials_file"]:
            raise SystemExit(f"[ama-gate] split overlap/coverage failure in part {part}")

        with np.load(pfile) as z:
            arrays = {"train": np.asarray(z["X_train"]),
                      "val": np.asarray(z["X_val"])}
        for split, x in arrays.items():
            candidates = []
            for trial, trial_x in _part_blocks(x, meta, split):
                bad, med, frac = _ama_relative_bad_channels(trial_x)
                good = np.flatnonzero(~bad).astype(int)
                # Do not selectively drop a trial: it would confound the
                # channel intervention with trial/class/session content.
                if len(good) == 0:
                    raise SystemExit(
                        f"[ama-gate] part={part} {split} trial={trial}: "
                        "all channels flagged; cannot make matched controls")
                candidates.append((trial, trial_x, bad, med, frac, good))
            budget = (CONFIG["train_windows_per_part"] if split == "train"
                      else CONFIG["val_windows_per_part"])
            counts = _allocate_proportional([c[1].shape[0] for c in candidates], budget)
            for (trial, trial_x, bad, med, frac, good), nwin in zip(candidates, counts):
                token = f"p{part}/{split}/t{trial}"
                nchan = int(trial_x.shape[1])
                good_list = good.tolist()
                rec = {
                    "part": part,
                    "session": int(meta["session"]),
                    "subject": int(meta["subject"]),
                    "split": split,
                    "trial": int(trial),
                    "source_windows": int(trial_x.shape[0]),
                    "selected_window_indices": _strided_indices(int(trial_x.shape[0]), nwin),
                    "n_channels": nchan,
                    "ama_relative_median_abs": med,
                    "ama_relative_exceed_fraction_per_channel": frac.tolist(),
                    "ama_relative_bad_channels": np.flatnonzero(bad).astype(int).tolist(),
                    "good_channels": good_list,
                    "blind_channels": _blind_spread_channels(nchan, len(good_list), token),
                    "random_channels": _random_channels(
                        nchan, len(good_list), token, CONFIG["selection_seed"]),
                }
                blocks.append(rec)
                key = f"p{part}/{split}"
                summary[key]["trials"] += 1
                summary[key]["selected_windows"] += nwin
                summary[key]["selected_channel_rows"] += nwin * len(good_list)
                summary[key]["all_channel_rows"] += nwin * nchan
                summary[key]["flagged_channels"] += int(bad.sum())
                summary[key]["channels_total"] += nchan
        del arrays
        gc.collect()

    # Every arm uses the same nwin * n_good channel rows.  Check that before
    # training rather than trusting the selection construction by inspection.
    arm_rows = {arm: 0 for arm in ("good", "blind", "random")}
    for r in blocks:
        nwin = len(r["selected_window_indices"])
        for arm, key in (("good", "good_channels"), ("blind", "blind_channels"),
                         ("random", "random_channels")):
            arm_rows[arm] += nwin * len(r[key])
    if len(set(arm_rows.values())) != 1:
        raise AssertionError(arm_rows)

    config = dict(CONFIG)
    config["corpus_splits_sha256"] = hashlib.sha256(splits_path.read_bytes()).hexdigest()
    try:
        config["builder_code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except OSError:
        config["builder_code_sha256"] = None
    protocol = {
        "config": config,
        "scope_note": (
            "Only SEED dependent (within subject-session, trial-held-out) "
            "target-domain fine-tuning. It is not a subject-independent or "
            "cross-session result and it is not a full AMA/ICLabel audit."
        ),
        "test_trials_excluded_from_protocol_build": True,
        "row_count_per_arm": arm_rows,
        "part_split_summary": {k: dict(v) for k, v in sorted(summary.items())},
        "blocks": blocks,
    }
    protocol["protocol_sha256"] = _protocol_digest(protocol)
    return protocol


def _read_protocol(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"[ama-gate] protocol not found: {path}")
    protocol = _load_json(path)
    supplied = protocol.get("protocol_sha256")
    actual = _protocol_digest(protocol)
    if supplied != actual:
        raise SystemExit(
            f"[ama-gate] protocol SHA mismatch: supplied={supplied}, actual={actual}")
    if protocol.get("config", {}).get("protocol_version") != CONFIG["protocol_version"]:
        raise SystemExit("[ama-gate] unsupported protocol version")
    return protocol


def _record_index(protocol: dict) -> dict[tuple[int, str, int], dict]:
    out = {}
    for r in protocol["blocks"]:
        key = (int(r["part"]), r["split"], int(r["trial"]))
        if key in out:
            raise AssertionError(f"duplicate protocol block {key}")
        out[key] = r
    return out


def _build_rows_for_arm(protocol: dict, corpus_dir: Path, arm: str) -> tuple[np.ndarray, np.ndarray, dict]:
    key_for_arm = {"good": "good_channels", "blind": "blind_channels",
                   "random": "random_channels"}[arm]
    records = _record_index(protocol)
    parts = protocol["config"]["parts"]
    xs: dict[str, list[np.ndarray]] = {"train": [], "val": []}
    counts: dict[str, int] = {"train": 0, "val": 0}
    for part in parts:
        meta = _load_json(corpus_dir / f"p{part}.json")
        with np.load(corpus_dir / f"p{part}.npz") as z:
            arrays = {"train": np.asarray(z["X_train"]),
                      "val": np.asarray(z["X_val"])}
        for split, x in arrays.items():
            for trial, block in _part_blocks(x, meta, split):
                rec = records[(part, split, trial)]
                wi = np.asarray(rec["selected_window_indices"], dtype=np.int64)
                ci = np.asarray(rec[key_for_arm], dtype=np.int64)
                if block.shape[1] != rec["n_channels"]:
                    raise AssertionError((part, split, trial, block.shape, rec["n_channels"]))
                selected = np.ascontiguousarray(block[wi][:, ci, :])
                rows = selected.reshape(-1, 1, selected.shape[-1]).astype(np.float32,
                                                                            copy=False)
                expected = len(wi) * len(ci)
                if len(rows) != expected:
                    raise AssertionError((part, split, trial, len(rows), expected))
                xs[split].append(rows)
                counts[split] += len(rows)
        del arrays
        gc.collect()
    X = np.concatenate(xs["train"], axis=0)
    V = np.concatenate(xs["val"], axis=0)
    if X.shape[1:] != (1, 512) or V.shape[1:] != (1, 512):
        raise AssertionError((X.shape, V.shape))
    if counts["train"] + counts["val"] != protocol["row_count_per_arm"][arm]:
        raise AssertionError((counts, protocol["row_count_per_arm"][arm]))
    return X, V, counts


def _training_metadata(protocol: dict, arm: str, tag: str, counts: dict,
                       best: float | None = None, seconds: float | None = None) -> dict:
    return {
        "protocol_path": str(DEFAULT_PROTOCOL),
        "protocol_sha256": protocol["protocol_sha256"],
        "tag": tag,
        "arm": arm,
        "dataset": protocol["config"]["dataset"],
        "paradigm": protocol["config"]["paradigm"],
        "model": protocol["config"]["model"],
        "noise_type": protocol["config"]["noise_type"],
        "train_channel_rows": int(counts["train"]),
        "val_channel_rows": int(counts["val"]),
        "best_validation_mse": None if best is None else float(best),
        "training_seconds": None if seconds is None else float(seconds),
        "test_waveforms_read_during_training": False,
        "claim_limit": (
            "SEED dependent, trial-held-out target-domain FT only; no "
            "cross-subject/cross-session claim and no full AMA claim."
        ),
    }


def _print_protocol_summary(protocol: dict) -> None:
    rows = protocol["row_count_per_arm"]
    print("[ama-gate] protocol", protocol["protocol_sha256"])
    print("[ama-gate] rows per arm:", rows)
    all_rows = sum(v["all_channel_rows"] for v in protocol["part_split_summary"].values())
    selected_rows = sum(v["selected_channel_rows"] for v in protocol["part_split_summary"].values())
    flagged = sum(v["flagged_channels"] for v in protocol["part_split_summary"].values())
    total_ch = sum(v["channels_total"] for v in protocol["part_split_summary"].values())
    print(f"[ama-gate] detector selected {selected_rows}/{all_rows} retained "
          f"channel-window rows; flagged channels={flagged}/{total_ch}")
    for split in ("train", "val"):
        vals = [len(r["good_channels"]) for r in protocol["blocks"]
                if r["split"] == split]
        print(f"[ama-gate] {split}: n_trial_blocks={len(vals)} "
              f"good_channels median={np.median(vals):.1f} "
              f"range={min(vals)}..{max(vals)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("build", "train", "dry-run"), required=True)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--arm", choices=("good", "blind", "random"))
    parser.add_argument("--tag", help="new shared checkpoint tag; required for --mode train")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)

    corpus_dir = HERE / "corpus" / CONFIG["dataset"]
    if args.mode == "build":
        protocol = _build_protocol(corpus_dir, CONFIG["parts"])
        _write_new_json(args.protocol, protocol)
        _print_protocol_summary(protocol)
        print(f"[ama-gate] wrote frozen protocol: {args.protocol}")
        return 0

    if not args.arm:
        raise SystemExit("[ama-gate] --arm is required for train/dry-run")
    protocol = _read_protocol(args.protocol)
    _print_protocol_summary(protocol)
    X, V, counts = _build_rows_for_arm(protocol, corpus_dir, args.arm)
    print(f"[ama-gate] arm={args.arm}: X={X.shape}, V={V.shape}")
    if args.mode == "dry-run":
        return 0

    if not args.tag:
        raise SystemExit("[ama-gate] --tag is required for --mode train")
    cfg = protocol["config"]
    ckpt_dir = PROJECT / "denoisers" / "checkpoints_finetuned" / (
        f"emotion_{cfg['dataset']}_shared_{args.tag}")
    ckpt = ckpt_dir / f"{cfg['noise_type']}_{cfg['model']}_finetuned.pkl"
    meta_out = HERE / "results" / f"ama_rel_gate_v1_train_{args.tag}.json"
    if ckpt.exists() or meta_out.exists():
        raise SystemExit(
            "[ama-gate] refusing to overwrite a checkpoint or training metadata:\n"
            f"  checkpoint={ckpt} exists={ckpt.exists()}\n"
            f"  metadata={meta_out} exists={meta_out.exists()}")

    # Import only after the immutable protocol and no-overwrite preflight pass.
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(PROJECT))
    sys.path.insert(0, str(PROJECT / "denoisers"))
    from ft_common import train_one

    stable = zlib.crc32(f"{cfg['model']}/{cfg['noise_type']}/ama-rel-v1".encode()) % 997
    seed = int(cfg["training_seed"]) + stable
    print(f"[ama-gate] TRAIN start arm={args.arm} tag={args.tag} seed={seed} "
          f"device={args.device}")
    best, seconds = train_one(
        X, V, cfg["model"], cfg["noise_type"], seed=seed,
        epochs=int(cfg["epochs"]), lr=float(cfg["lr"]),
        batch_size=int(cfg["batch_size"]), lam_band=float(cfg["lam_band"]),
        lam_id=float(cfg["lam_id"]), band_weights=cfg["band_weights"],
        device=args.device, out_path=ckpt, label=f"ama-rel/{args.arm}",
    )
    if not ckpt.exists() or ckpt.stat().st_size == 0:
        raise SystemExit(f"[ama-gate] checkpoint missing/empty after training: {ckpt}")
    metadata = _training_metadata(protocol, args.arm, args.tag, counts, best, seconds)
    _write_new_json(meta_out, metadata)
    print(f"[ama-gate] DONE checkpoint={ckpt}\n[ama-gate] metadata={meta_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
