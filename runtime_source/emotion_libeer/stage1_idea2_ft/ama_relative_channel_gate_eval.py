#!/usr/bin/env python3
"""Per-trial signal readout for the frozen AMA-relative gate experiment.

This evaluator is separate from ``ama_relative_channel_gate.py`` so that the
training protocol cannot accidentally read a validation or test waveform.  It
uses the benchmark's own raw200-to-256Hz conversion, deterministic
``NoiseInjectorV2`` seed, overlap-add inference and the signal metrics already
used by ``signal_quality_ft.py``.

Use ``--partition val`` to choose whether the precommitted AMA-good candidate
may advance to a downstream readout.  The validation rows may be used for this
development decision because no classifier-test raw waveform, label, or quality
metric is read.  Use ``--partition test`` only once afterwards, as a held-out
confirmation; it must never be used to revise the recipe, threshold, epochs or
candidate choice.

The CSV is deliberately *per trial and per band*.  Downstream analysis must
first aggregate trials within the independent subject-session part; treating
all windows or all trials as independent subjects would be pseudo-replication.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
INJECT_BASE_SEED = 20240904
DENOISE_BS = 16
EVALUATOR_VERSION = "ama-relative-gate-eval-v2"


def _canonical_bytes(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _protocol_digest(protocol: dict) -> str:
    body = dict(protocol)
    body.pop("protocol_sha256", None)
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_new_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise SystemExit(f"[ama-eval] refusing to overwrite provenance: {path}")
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def _load_protocol(path: Path) -> dict:
    p = json.loads(path.read_text(encoding="utf-8"))
    if p.get("protocol_sha256") != _protocol_digest(p):
        raise SystemExit("[ama-eval] protocol SHA mismatch")
    return p


def _trial_seed(session: int, subject: int, trial: int, cond_tag: str) -> int:
    # ``cond_tag`` is supplied by libeer_common.condtag below, exactly as in
    # prep_ft_features.py / signal_quality_ft.py; hand-joining the tuple would
    # silently change the deterministic artifact realization.
    raw = f"emotion_v1/{session}/{subject}/{trial}/{cond_tag}"
    return int(hashlib.sha256(raw.encode()).hexdigest()[:8], 16)


def _write_new_csv(path: Path, rows: list[dict]) -> None:
    if path.exists():
        raise SystemExit(f"[ama-eval] refusing to overwrite existing result: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["evaluator_version", "protocol_sha256", "splits_sha256",
              "artifact_partition", "training_metadata_sha256", "partition",
              "part", "session", "subject", "trial", "kind", "tag",
              "denoiser", "noise", "snr", "band", "CC", "RRMSE", "SNR_in",
              "SNR_out", "SNR_improvement"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path,
                    default=HERE / "results" / "ama_rel_gate_v1_protocol.json")
    ap.add_argument("--tags", nargs="+", required=True,
                    help="frozen shared-checkpoint tags, e.g. amarel_good_v1")
    ap.add_argument("--partition", choices=("val", "test"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--window-batch", type=int, default=256)
    args = ap.parse_args(argv)

    protocol = _load_protocol(args.protocol)
    cfg = protocol["config"]
    if cfg["dataset"] != "seed" or cfg["paradigm"] != "dep_trial_heldout":
        raise SystemExit("[ama-eval] this evaluator is frozen to the SEED dep protocol")
    if args.out.exists():
        raise SystemExit(f"[ama-eval] output already exists: {args.out}")
    provenance_path = args.out.with_suffix(args.out.suffix + ".provenance.json")
    if provenance_path.exists():
        raise SystemExit(f"[ama-eval] provenance already exists: {provenance_path}")
    if len(args.tags) != 3 or len(set(args.tags)) != 3:
        raise SystemExit("[ama-eval] require exactly three distinct arm tags")
    metadata_sha: dict[str, str] = {}
    checkpoint_sha: dict[str, str] = {}
    tag_to_arm: dict[str, str] = {}
    for tag in args.tags:
        ckpt_dir = (PROJECT / "denoisers" / "checkpoints_finetuned" /
                    f"emotion_{cfg['dataset']}_shared_{tag}")
        ckpt = ckpt_dir / f"{cfg['noise_type']}_{cfg['model']}_finetuned.pkl"
        if not ckpt.exists() or ckpt.stat().st_size == 0:
            raise SystemExit(f"[ama-eval] checkpoint missing/empty for tag={tag}: {ckpt}")
        meta_path = HERE / "results" / f"ama_rel_gate_v1_masked_train_{tag}.json"
        if not meta_path.exists():
            raise SystemExit(f"[ama-eval] masked-training metadata missing for tag={tag}: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected = {
            "protocol_sha256": protocol["protocol_sha256"],
            "tag": tag,
            "dataset": cfg["dataset"],
            "paradigm": cfg["paradigm"],
            "model": cfg["model"],
            "noise_type": cfg["noise_type"],
            "test_waveforms_read_during_training": False,
        }
        bad = {k: (meta.get(k), v) for k, v in expected.items() if meta.get(k) != v}
        if bad:
            raise SystemExit(f"[ama-eval] training metadata mismatch for tag={tag}: {bad}")
        arm = meta.get("arm")
        if arm not in {"good", "blind", "random"}:
            raise SystemExit(f"[ama-eval] invalid training arm for tag={tag}: {arm!r}")
        metadata_sha[tag] = _file_sha256(meta_path)
        checkpoint_sha[tag] = _file_sha256(ckpt)
        tag_to_arm[tag] = arm
    if set(tag_to_arm.values()) != {"good", "blind", "random"}:
        raise SystemExit(f"[ama-eval] tags must cover each arm exactly once: {tag_to_arm}")

    sys.path.insert(0, str(HERE.parent))           # emotion_libeer
    sys.path.insert(0, str(PROJECT))
    import libeer_common as lc
    from evaluation.metrics import compute_all_signal_metrics
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from denoisers.inference import clear_cache
    from signal_quality_ft import _band_metrics

    lc.set_dataset(cfg["dataset"])
    dmod = lc.load_libeer_modules()[1]
    corpus = HERE / "corpus" / cfg["dataset"]
    splits_path = corpus / "splits.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    splits_sha = _file_sha256(splits_path)
    if splits_sha != cfg.get("corpus_splits_sha256"):
        raise SystemExit("[ama-eval] corpus splits SHA differs from frozen training protocol")
    protocol_trials: dict[tuple[int, str], set[int]] = {}
    for b in protocol["blocks"]:
        key = (int(b["part"]), str(b["split"]))
        protocol_trials.setdefault(key, set()).add(int(b["trial"]))
    if set(protocol_trials) != {(int(p), s) for p in cfg["parts"] for s in ("train", "val")}:
        raise SystemExit("[ama-eval] protocol blocks do not exactly cover frozen train/val part keys")
    artifact_partition = "validation" if args.partition == "val" else "test"
    # Keep the development candidate-selection artifacts disjoint from the
    # held-out confirmation artifacts, matching the train/validation pools
    # used by the masked trainer.
    injector = NoiseInjectorV2(sfreq=256.0, seed=INJECT_BASE_SEED,
                               artifact_partition=artifact_partition)
    rows: list[dict] = []
    keys = ("CC", "RRMSE", "SNR_in", "SNR_out", "SNR_improvement")

    def emit(part: int, session: int, subject: int, trial: int, kind: str,
             tag: str, snr: float | None, metrics_by_band: dict[str, dict]) -> None:
        for band, metric in metrics_by_band.items():
            row = {
                "evaluator_version": EVALUATOR_VERSION,
                "protocol_sha256": protocol["protocol_sha256"],
                "splits_sha256": splits_sha,
                "artifact_partition": artifact_partition,
                "training_metadata_sha256": "" if not tag else metadata_sha[tag],
                "partition": args.partition,
                "part": part,
                "session": session,
                "subject": subject,
                "trial": trial,
                "kind": kind,
                "tag": tag,
                "denoiser": cfg["model"],
                "noise": cfg["noise_type"],
                "snr": "" if snr is None else f"{snr:.1f}",
                "band": band,
            }
            row.update({k: float(metric[k]) for k in keys})
            rows.append(row)

    for part in cfg["parts"]:
        meta = splits[str(part)]
        session, subject = int(meta["session"]), int(meta["subject"])
        split_ids = {s: set(map(int, meta[f"{s}_trials"]))
                     for s in ("train", "val", "test")}
        if any(split_ids[a] & split_ids[b]
               for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
            raise AssertionError((part, "overlapping split trial IDs", split_ids))
        if split_ids["train"] != protocol_trials[(int(part), "train")]:
            raise AssertionError((part, "train split differs from frozen protocol"))
        if split_ids["val"] != protocol_trials[(int(part), "val")]:
            raise AssertionError((part, "val split differs from frozen protocol"))
        trial_ids = sorted(split_ids[args.partition])
        # The assertions make it mechanically impossible for a validation
        # invocation to accidentally use test IDs, or vice versa.
        other = set(map(int, meta["test_trials" if args.partition == "val"
                                  else "val_trials"]))
        if set(trial_ids) & other:
            raise AssertionError((part, args.partition, trial_ids, other))
        if not trial_ids:
            raise AssertionError((part, args.partition, "no trial IDs"))
        trials = lc.read_subject_trials(session, subject, dmod)
        if set().union(*split_ids.values()) != set(range(len(trials))):
            raise AssertionError((part, "splits do not exactly cover source trials",
                                  split_ids, len(trials)))
        for trial in trial_ids:
            raw256 = lc.resample_to_256(trials[trial])
            seed = _trial_seed(session, subject, trial,
                               lc.condtag(("noisy", cfg["noise_type"], 0.0)))
            field = injector.inject_dB(
                raw256[None], cfg["noise_type"], snr_db=[0.0], seed=seed
            )["noise"][0]
            noisy = raw256 + field  # fixed 0 dB primary gate
            emit(part, session, subject, trial, "raw_noisy", "", 0.0,
                 _band_metrics(compute_all_signal_metrics, noisy, noisy, raw256,
                               sfreq=256.0))
            for tag in args.tags:
                task = f"emotion_{cfg['dataset']}_shared_{tag}"
                identity = denoise_overlap_add(
                    raw256[None], cfg["model"], cfg["noise_type"], task, True,
                    args.device, trial_batch_size=DENOISE_BS,
                    window_batch=args.window_batch,
                )[0]
                clear_cache()
                emit(part, session, subject, trial, "identity", tag, None,
                     _band_metrics(compute_all_signal_metrics, raw256, identity,
                                   raw256, sfreq=256.0))
                denoised = denoise_overlap_add(
                    noisy[None], cfg["model"], cfg["noise_type"], task, True,
                    args.device, trial_batch_size=DENOISE_BS,
                    window_batch=args.window_batch,
                )[0]
                clear_cache()
                emit(part, session, subject, trial, "denoised", tag, 0.0,
                     _band_metrics(compute_all_signal_metrics, noisy, denoised,
                                   raw256, sfreq=256.0))
        print(f"[ama-eval] {args.partition} part {part}: {len(trial_ids)} trials done",
              flush=True)

    _write_new_csv(args.out, rows)
    _write_new_json(provenance_path, {
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_sha256": _file_sha256(Path(__file__).resolve()),
        "csv_path": str(args.out),
        "csv_sha256": _file_sha256(args.out),
        "protocol_path": str(args.protocol),
        "protocol_sha256": protocol["protocol_sha256"],
        "splits_path": str(splits_path),
        "splits_sha256": splits_sha,
        "partition": args.partition,
        "artifact_partition": artifact_partition,
        "injector_base_seed": INJECT_BASE_SEED,
        "tags": list(args.tags),
        "tag_to_arm": tag_to_arm,
        "checkpoint_sha256": checkpoint_sha,
        "training_metadata_sha256": metadata_sha,
        "row_count": len(rows),
        "nominal_snr_db": 0.0,
        "note": (
            "Nominal 0 dB is set by the injector's 1--45 Hz calibration; "
            "report observed SNR_in rather than assuming it is exactly zero."
        ),
    })
    print(f"[ama-eval] wrote {args.out} rows={len(rows)} "
          f"artifact_partition={artifact_partition} splits_sha256={splits_sha}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
