#!/usr/bin/env python3
"""Development-only FACED self-rating threshold-margin diagnostic."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path


THRESHOLD = 3.5
ENDPOINTS = ("V", "A")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        stop = start + 1
        while stop < len(order) and values[order[stop]] == values[order[start]]:
            stop += 1
        rank = (start + 1 + stop) / 2.0
        for index in order[start:stop]:
            result[index] = rank
        start = stop
    return result


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    xm, ym = statistics.mean(x), statistics.mean(y)
    xv = sum((v - xm) ** 2 for v in x)
    yv = sum((v - ym) ** 2 for v in y)
    if xv == 0 or yv == 0:
        return None
    return sum((a - xm) * (b - ym) for a, b in zip(x, y)) / math.sqrt(xv * yv)


def run(args: argparse.Namespace) -> None:
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    ratings = json.loads(args.ratings.read_text(encoding="utf-8"))
    scores = json.loads(args.scores.read_text(encoding="utf-8"))
    if plan["plan_id"] != "emotion_faced_v1_rating_margin_diagnostic_20260927":
        raise RuntimeError("wrong fixed plan")
    if not ratings["all_pass"] or ratings["subject_count"] != 20 or ratings["endpoint_joins"] != 1120:
        raise RuntimeError("ratings source audit not complete")
    if ratings["author_bids_matches"] != 1120 or ratings["author_cache_float32_matches"] != 1120 or ratings["label_matches"] != 1120:
        raise RuntimeError("ratings provenance failed")
    subjects = ratings["subjects"]
    if len(subjects) != 20 or set(subjects) != set(scores["subjects"]):
        raise RuntimeError("development subject list mismatch")
    bands = [float(v) for v in plan["margin_bands"]]
    per_subject = {}
    for row in ratings["rows"]:
        sid = row["subject"]
        if sid not in subjects or row["video_count"] != 28 or len(row["joins"]) != 56:
            raise RuntimeError("invalid subject/video count")
        by_endpoint = {endpoint: {} for endpoint in ENDPOINTS}
        for join in row["joins"]:
            endpoint, vid = join["endpoint"], int(join["video_id"])
            if endpoint not in ENDPOINTS or vid in by_endpoint[endpoint]:
                raise RuntimeError("duplicate or invalid video/endpoint join")
            if not (join["author_bids_match"] and join["author_cache_float32_match"] and join["label_match"]):
                raise RuntimeError("rating join mismatch")
            value = float(join["author"])
            if not math.isfinite(value) or int(value >= THRESHOLD) != int(join["cache_label"]):
                raise RuntimeError("frozen label rule mismatch")
            by_endpoint[endpoint][vid] = value
        if any(set(by_endpoint[e]) != set(range(1, 29)) for e in ENDPOINTS):
            raise RuntimeError("missing author video ID")
        per_subject[sid] = {}
        for endpoint in ENDPOINTS:
            margins = [abs(value - THRESHOLD) for value in by_endpoint[endpoint].values()]
            labels = [int(value >= THRESHOLD) for value in by_endpoint[endpoint].values()]
            counts = [labels.count(0), labels.count(1)]
            per_subject[sid][endpoint] = {
                "class_counts": counts,
                "eligible": min(counts) >= 4,
                "median_absolute_margin": statistics.median(margins),
                "near_counts": {str(b): sum(m < b for m in margins) for b in bands},
                "near_fractions": {str(b): sum(m < b for m in margins) / 28 for b in bands},
            }
    if set(per_subject) != set(subjects):
        raise RuntimeError("missing subject rows")

    endpoint_summary = {}
    for endpoint in ENDPOINTS:
        eligible = [sid for sid in subjects if per_subject[sid][endpoint]["eligible"]]
        expected = set(scores["families"][endpoint + "_TS"]["eligible_subjects"])
        if set(eligible) != expected:
            raise RuntimeError("score eligibility mismatch")
        endpoint_summary[endpoint] = {
            "n_subjects_all": len(subjects), "n_subjects_eligible": len(eligible),
            "subject_equal_median_margin_all": statistics.median(per_subject[s][endpoint]["median_absolute_margin"] for s in subjects),
            "all_subjects": {
                str(b): {
                    "n_near_of_560": sum(per_subject[s][endpoint]["near_counts"][str(b)] for s in subjects),
                    "mean_subject_fraction": statistics.mean(per_subject[s][endpoint]["near_fractions"][str(b)] for s in subjects),
                    "median_subject_fraction": statistics.median(per_subject[s][endpoint]["near_fractions"][str(b)] for s in subjects),
                } for b in bands
            },
            "eligible_only": {
                str(b): {
                    "n_near": sum(per_subject[s][endpoint]["near_counts"][str(b)] for s in eligible),
                    "n_trials": 28 * len(eligible),
                    "mean_subject_fraction": statistics.mean(per_subject[s][endpoint]["near_fractions"][str(b)] for s in eligible),
                } for b in bands
            },
        }

    associations = {}
    for family in FAMILIES:
        endpoint = family[0]
        cell = scores["families"][family]["cells"]["z_segment"]
        eligible = cell["scores"]
        if set(eligible) != {s for s in subjects if per_subject[s][endpoint]["eligible"]}:
            raise RuntimeError("family score rows mismatch")
        sids = sorted(eligible)
        x = [per_subject[s][endpoint]["near_fractions"]["0.5"] for s in sids]
        y = [float(eligible[s]["macro_f1"]) for s in sids]
        associations[family] = {
            "n_subjects": len(sids),
            "spearman_near_0p5_vs_clean_macro_f1": pearson(ranks(x), ranks(y)),
            "score_mean_recomputed": statistics.mean(y),
            "score_mean_source": cell["macro_f1"]["mean"],
        }
        if abs(associations[family]["score_mean_recomputed"] - cell["macro_f1"]["mean"]) > 1e-12:
            raise RuntimeError("archived score mean mismatch")

    output = {
        "plan_id": plan["plan_id"],
        "scope": "FACED frozen 20-person development only; descriptive and post hoc to prior decoder outcomes",
        "input_sha256": {"plan": digest(args.plan), "ratings": digest(args.ratings), "scores": digest(args.scores)},
        "threshold": THRESHOLD, "margin_bands": bands,
        "endpoint_summary": endpoint_summary,
        "associations": associations,
        "per_subject": per_subject,
        "confirmation_access": False, "reserve_access": False,
        "interpretation_limit": "No label/eligibility/gate change, no causal inference, no denoising or external-confirmation evidence."
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for endpoint in ENDPOINTS:
        summary = endpoint_summary[endpoint]
        print(endpoint, "near0.5", summary["all_subjects"]["0.5"]["n_near_of_560"],
              "/560", "eligible", summary["n_subjects_eligible"])
    for family in FAMILIES:
        print(family, "spearman", associations[family]["spearman_near_0p5_vs_clean_macro_f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, default=Path("emotion_faced_v1_rating_margin_diagnostic_plan_20260927.json"))
    parser.add_argument("--ratings", type=Path, default=Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/author_rating_provenance_float32_20260927.json"))
    parser.add_argument("--scores", type=Path, default=Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/factorial_clean_dev_summary.json"))
    parser.add_argument("--output", type=Path, default=Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/rating_margin_20260927/summary.json"))
    run(parser.parse_args())
