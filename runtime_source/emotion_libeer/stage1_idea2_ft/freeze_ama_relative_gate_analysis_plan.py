"""Create the one-time, immutable validation-analysis plan for AMA gate v2.

Run this only after all three masked checkpoints exist and before any
validation waveform is evaluated.  It freezes the tag-to-arm mapping, endpoint
definitions, aggregation unit, decision rule, and exact evaluator/analyzer
code hashes.  Existing plans are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def _canonical_bytes(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _digest(obj: dict, key: str) -> str:
    body = dict(obj)
    body.pop(key, None)
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_protocol(path: Path) -> dict:
    protocol = json.loads(path.read_text(encoding="utf-8"))
    supplied = protocol.get("protocol_sha256")
    if supplied != _digest(protocol, "protocol_sha256"):
        raise SystemExit("[ama-freeze-plan] protocol SHA mismatch")
    return protocol


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path,
                    default=HERE / "results" / "ama_rel_gate_v1_protocol.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"[ama-freeze-plan] refusing to overwrite: {args.out}")
    protocol = _load_protocol(args.protocol)
    cfg = protocol["config"]
    if cfg["dataset"] != "seed" or cfg["paradigm"] != "dep_trial_heldout":
        raise SystemExit("[ama-freeze-plan] only the frozen SEED dependent protocol is supported")
    corpus = HERE / "corpus" / cfg["dataset"]
    splits_path = corpus / "splits.json"
    splits_sha = _file_sha256(splits_path)
    if splits_sha != cfg.get("corpus_splits_sha256"):
        raise SystemExit("[ama-freeze-plan] corpus splits differ from training protocol")
    evaluator = HERE / "ama_relative_channel_gate_eval.py"
    analyzer = HERE / "analyze_ama_relative_gate_subject.py"
    tags_by_arm = {
        "good": "amarel_mask_good_v1",
        "blind": "amarel_mask_blind_v1",
        "random": "amarel_mask_random_v1",
    }
    plan = {
        "analysis_plan_version": "ama-relative-gate-v2",
        "protocol_path": str(args.protocol),
        "protocol_sha256": protocol["protocol_sha256"],
        "splits_path": str(splits_path),
        "splits_sha256": splits_sha,
        "parts": [int(p) for p in cfg["parts"]],
        "tags_by_arm": tags_by_arm,
        "evaluation_partition": "val",
        "evaluation_artifact_partition": "validation",
        "primary_band": "eeg1_50",
        "sessions_per_subject": 3,
        "expected_subjects": 15,
        "endpoints": [
            {"kind": "identity", "metric": "CC", "label": "identity_CC_eeg1_50"},
            {"kind": "denoised", "metric": "SNR_improvement", "label": "denoised_SNRimp_eeg1_50"},
        ],
        "multiplicity": "four one-sided paired good>control Wilcoxon tests, Holm across all four",
        "aggregation": "trial mean -> subject-session(part) mean -> equal mean of three sessions per subject",
        "decision_rule": (
            "All four subject-level Holm-adjusted paired candidate>control tests have "
            "positive mean delta and q<0.05, and the AMA-good subject-median nominal-0-dB "
            "1--50 Hz SNR improvement is >0."
        ),
        "scope_limit": (
            "Exploratory SEED dependent, trial-held-out EMG/EEGDnet target-domain "
            "fine-tuning mechanism study only; not cross-subject, cross-session, "
            "full-AMA, or multi-seed evidence."
        ),
        "code_sha256": {
            "evaluator": _file_sha256(evaluator),
            "analyzer": _file_sha256(analyzer),
        },
    }
    plan["analysis_plan_sha256"] = _digest(plan, "analysis_plan_sha256")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ama-freeze-plan] wrote {args.out} sha={plan['analysis_plan_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
