"""Apply the frozen AMA-relative *development* gate at subject level.

The evaluator emits one record per trial.  SEED has repeated sessions, so the
independent inferential unit is a subject, not a trial or subject-session part:
trial metric -> part mean -> equal-weight mean of that subject's three sessions.
This script accepts validation output only.  Test output is deliberately
outside its scope so a held-out confirmation cannot be used to change selection.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np


def _canonical_bytes(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _digest(obj: dict, key: str) -> str:
    body = dict(obj)
    body.pop(key, None)
    return hashlib.sha256(_canonical_bytes(body)).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _holm(pvals: list[float]) -> list[float]:
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    out, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pvals) - rank) * pvals[i])
        out[i] = min(1.0, running)
    return out


def _wilcoxon_greater(delta: np.ndarray) -> float:
    from scipy.stats import wilcoxon
    if len(delta) < 3 or np.allclose(delta, 0.0):
        return 1.0
    try:
        return float(wilcoxon(delta, alternative="greater", zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def _bootstrap_mean_ci(delta: np.ndarray, seed_text: str, draws: int = 20_000) -> list[float]:
    seed = zlib.crc32(seed_text.encode()) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), size=(draws, len(delta)))].mean(axis=1)
    return [float(x) for x in np.quantile(means, (0.025, 0.975))]


def _require_complete_primary_rows(rows: list[dict], plan: dict) -> tuple[dict[int, int], dict[int, int]]:
    """Validate exact trial/tag/kind coverage and return part metadata maps."""
    required = {
        "protocol_sha256", "splits_sha256", "artifact_partition", "partition",
        "part", "session", "subject", "trial", "kind", "tag", "band",
        "CC", "SNR_improvement",
    }
    if not rows or not required.issubset(rows[0]):
        raise SystemExit("[ama-analyze-subject] CSV lacks required evaluator columns")
    pband = plan["primary_band"]
    primary = [r for r in rows if r["band"] == pband]
    if not primary:
        raise SystemExit(f"[ama-analyze-subject] no {pband} rows")
    if {r["partition"] for r in rows} != {"val"}:
        raise SystemExit("[ama-analyze-subject] development gate accepts validation rows only")
    if {r["artifact_partition"] for r in rows} != {"validation"}:
        raise SystemExit("[ama-analyze-subject] validation rows must use validation artifacts")
    if {r["protocol_sha256"] for r in rows} != {plan["protocol_sha256"]}:
        raise SystemExit("[ama-analyze-subject] CSV protocol does not match frozen plan")
    if {r["splits_sha256"] for r in rows} != {plan["splits_sha256"]}:
        raise SystemExit("[ama-analyze-subject] CSV splits do not match frozen plan")

    parts = [int(p) for p in plan["parts"]]
    parts_set = set(parts)
    splits = _read_json(Path(plan["splits_path"]))
    expected: set[tuple[int, int, str, str]] = set()
    for part in parts:
        for trial in map(int, splits[str(part)]["val_trials"]):
            expected.add((part, trial, "raw_noisy", ""))
            for tag in plan["tags_by_arm"].values():
                expected.add((part, trial, "identity", tag))
                expected.add((part, trial, "denoised", tag))

    observed: set[tuple[int, int, str, str]] = set()
    subject_by_part: dict[int, int] = {}
    session_by_part: dict[int, int] = {}
    for r in primary:
        part, trial = int(r["part"]), int(r["trial"])
        key = (part, trial, r["kind"], r["tag"])
        if key in observed:
            raise SystemExit(f"[ama-analyze-subject] duplicate primary row: {key}")
        observed.add(key)
        if part not in parts_set:
            raise SystemExit(f"[ama-analyze-subject] unexpected part: {part}")
        subject_by_part.setdefault(part, int(r["subject"]))
        session_by_part.setdefault(part, int(r["session"]))
        if subject_by_part[part] != int(r["subject"]) or session_by_part[part] != int(r["session"]):
            raise SystemExit(f"[ama-analyze-subject] inconsistent part metadata: {part}")
    if observed != expected:
        missing, extra = expected - observed, observed - expected
        raise SystemExit(f"[ama-analyze-subject] primary coverage mismatch: "
                         f"missing={len(missing)} extra={len(extra)}")
    return subject_by_part, session_by_part


def _part_values(rows: list[dict], *, kind: str, tag: str, metric: str,
                 parts: list[int], band: str) -> dict[int, float]:
    acc: dict[int, list[float]] = defaultdict(list)
    for r in rows:
        if r["kind"] == kind and r["tag"] == tag and r["band"] == band:
            value = float(r[metric])
            if not np.isfinite(value):
                raise SystemExit(f"[ama-analyze-subject] non-finite {metric} row: {r}")
            acc[int(r["part"])].append(value)
    if set(acc) != set(parts):
        raise SystemExit(f"[ama-analyze-subject] incomplete part values for {kind}/{tag}/{metric}")
    return {p: float(np.mean(acc[p])) for p in parts}


def _subject_values(part_values: dict[int, float], subject_by_part: dict[int, int],
                    session_by_part: dict[int, int], expected_sessions: int) -> dict[int, float]:
    grouped: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for part, value in part_values.items():
        grouped[subject_by_part[part]].append((session_by_part[part], value))
    out = {}
    for subject, items in grouped.items():
        sessions = [s for s, _ in items]
        if len(items) != expected_sessions or len(set(sessions)) != expected_sessions:
            raise SystemExit(f"[ama-analyze-subject] subject {subject} lacks unique sessions: {items}")
        out[subject] = float(np.mean([v for _, v in items]))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"[ama-analyze-subject] refusing to overwrite: {args.out}")
    plan = _read_json(args.plan)
    if plan.get("analysis_plan_sha256") != _digest(plan, "analysis_plan_sha256"):
        raise SystemExit("[ama-analyze-subject] analysis-plan SHA mismatch")
    if _file_sha256(Path(__file__).resolve()) != plan["code_sha256"]["analyzer"]:
        raise SystemExit("[ama-analyze-subject] analyzer code differs from frozen plan")
    if _file_sha256(Path(plan["splits_path"])) != plan["splits_sha256"]:
        raise SystemExit("[ama-analyze-subject] splits file differs from frozen plan")

    sidecar = args.input.with_suffix(args.input.suffix + ".provenance.json")
    prov = _read_json(sidecar)
    if prov.get("csv_sha256") != _file_sha256(args.input):
        raise SystemExit("[ama-analyze-subject] CSV/sidecar SHA mismatch")
    if prov.get("protocol_sha256") != plan["protocol_sha256"] or prov.get("partition") != "val":
        raise SystemExit("[ama-analyze-subject] evaluator provenance is not this validation plan")
    if prov.get("artifact_partition") != "validation":
        raise SystemExit("[ama-analyze-subject] validation used a non-validation artifact pool")
    if prov.get("evaluator_sha256") != plan["code_sha256"]["evaluator"]:
        raise SystemExit("[ama-analyze-subject] evaluator code differs from frozen plan")
    if prov.get("tag_to_arm") != {tag: arm for arm, tag in plan["tags_by_arm"].items()}:
        raise SystemExit("[ama-analyze-subject] tag-to-arm mapping differs from frozen plan")

    rows = _read_csv(args.input)
    subject_by_part, session_by_part = _require_complete_primary_rows(rows, plan)
    parts = [int(p) for p in plan["parts"]]
    tags = plan["tags_by_arm"]
    endpoints = plan["endpoints"]
    tests = []
    for endpoint in endpoints:
        candidate_part = _part_values(rows, kind=endpoint["kind"], tag=tags["good"],
                                      metric=endpoint["metric"], parts=parts,
                                      band=plan["primary_band"])
        candidate_subject = _subject_values(candidate_part, subject_by_part, session_by_part,
                                            int(plan["sessions_per_subject"]))
        for arm in ("blind", "random"):
            control_part = _part_values(rows, kind=endpoint["kind"], tag=tags[arm],
                                        metric=endpoint["metric"], parts=parts,
                                        band=plan["primary_band"])
            control_subject = _subject_values(control_part, subject_by_part, session_by_part,
                                              int(plan["sessions_per_subject"]))
            if set(candidate_subject) != set(control_subject):
                raise SystemExit("[ama-analyze-subject] unpaired subject values")
            subjects = sorted(candidate_subject)
            delta = np.asarray([candidate_subject[s] - control_subject[s] for s in subjects])
            tests.append({
                "endpoint": endpoint["label"],
                "control": arm,
                "n_subjects": len(subjects),
                "n_positive_subject_deltas": int(np.sum(delta > 0)),
                "n_nonzero_subject_deltas": int(np.sum(delta != 0)),
                "mean_delta": float(np.mean(delta)),
                "median_delta": float(np.median(delta)),
                "mean_delta_bootstrap_95ci": _bootstrap_mean_ci(delta, endpoint["label"] + arm),
                "p_one_sided_wilcoxon_greater": _wilcoxon_greater(delta),
                "candidate_subject_values": {str(s): candidate_subject[s] for s in subjects},
                "control_subject_values": {str(s): control_subject[s] for s in subjects},
                "candidate_part_values": {str(p): candidate_part[p] for p in parts},
                "control_part_values": {str(p): control_part[p] for p in parts},
            })
    adjusted = _holm([t["p_one_sided_wilcoxon_greater"] for t in tests])
    for test, q in zip(tests, adjusted):
        test["p_holm_4"] = q
        test["passes_pairwise"] = bool(test["mean_delta"] > 0 and q < 0.05)

    snr_endpoint = next(e for e in endpoints if e["kind"] == "denoised" and e["metric"] == "SNR_improvement")
    good_snr_part = _part_values(rows, kind=snr_endpoint["kind"], tag=tags["good"],
                                 metric=snr_endpoint["metric"], parts=parts,
                                 band=plan["primary_band"])
    good_snr_subject = _subject_values(good_snr_part, subject_by_part, session_by_part,
                                       int(plan["sessions_per_subject"]))
    if len(good_snr_subject) != int(plan["expected_subjects"]):
        raise SystemExit(f"[ama-analyze-subject] expected {plan['expected_subjects']} subjects, "
                         f"found {len(good_snr_subject)}")
    candidate_median = float(np.median(list(good_snr_subject.values())))
    decision = bool(all(t["passes_pairwise"] for t in tests) and candidate_median > 0)
    output = {
        "analysis_plan_path": str(args.plan),
        "analysis_plan_sha256": plan["analysis_plan_sha256"],
        "input": str(args.input),
        "input_sha256": _file_sha256(args.input),
        "protocol_sha256": plan["protocol_sha256"],
        "partition": "val",
        "unit_of_inference": "subject: trial mean -> session(part) mean -> equal-session subject mean",
        "n_subjects": len(good_snr_subject),
        "n_parts": len(parts),
        "tags_by_arm": tags,
        "primary_band": plan["primary_band"],
        "tests": tests,
        "candidate_subject_median_denoised_SNRimprovement_eeg1_50": candidate_median,
        "development_gate_pass": decision,
        "decision_rule": plan["decision_rule"],
        "next_action": ("May perform one held-out test signal confirmation and predeclared all-45-part classifier readout"
                        if decision else "Do not select the AMA-good arm for classifier readout; report the negative development mechanism test."),
        "scope_limit": plan["scope_limit"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[ama-analyze-subject] n_subjects={output['n_subjects']} n_parts={output['n_parts']}")
    for test in tests:
        print(f"{test['endpoint']:31s} > {test['control']:6s} mean={test['mean_delta']:+.6f} "
              f"median={test['median_delta']:+.6f} p={test['p_one_sided_wilcoxon_greater']:.4g} "
              f"q={test['p_holm_4']:.4g} pass={test['passes_pairwise']}")
    print(f"candidate subject-median SNR_imp={candidate_median:+.6f}; gate_pass={decision}")
    print(f"[ama-analyze-subject] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
