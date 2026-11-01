#!/usr/bin/env python3
"""Independent trial/fold arithmetic audit of exported FACED channel-cap JSONs."""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
AMENDMENT = "emotion_faced_v1_channel_cap_dev_20260927"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, label: str) -> None:
    if not ok:
        raise AssertionError(label)


def macro_f1(y: list[int], p: list[int]) -> float:
    scores = []
    for label in (0, 1):
        tp = sum(a == label and b == label for a, b in zip(y, p))
        fp = sum(a != label and b == label for a, b in zip(y, p))
        fn = sum(a == label and b != label for a, b in zip(y, p))
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    return statistics.mean(scores)


def seed_from(*parts: object) -> int:
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--allocation", type=Path, required=True)
    p.add_argument("--summary-root", type=Path, required=True)
    p.add_argument("--aggregate", type=Path, required=True)
    args = p.parse_args()
    subjects = json.loads(args.allocation.read_text(encoding="utf-8"))["development_subjects"]
    manifest_path = args.summary_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aggregate = json.loads(args.aggregate.read_text(encoding="utf-8"))
    require(manifest["amendment_id"] == aggregate["amendment_id"] == AMENDMENT, "amendment")
    require(manifest["confirmation_access"] is False and manifest["reserve_access"] is False, "partition")
    require(len(subjects) == 20 and len(set(subjects)) == 20, "allocation")
    checks = 3
    eligible = ineligible = 0
    for family in FAMILIES:
        scores = []
        for subject in subjects:
            path = args.summary_root / family / f"{subject}.json"
            require(sha256(path) == manifest["summary_sha256"][f"{family}/{subject}"], "subject hash")
            row = json.loads(path.read_text(encoding="utf-8"))
            require(row["amendment_id"] == AMENDMENT and row["family"] == family
                    and row["subject"] == subject, "subject identity")
            require(sum(row["class_counts"]) == 28, "class count total")
            checks += 3
            if row["status"] == "ineligible":
                require(min(row["class_counts"]) < 4, "ineligible definition")
                require(subject not in aggregate["families"][family]["subjects"], "ineligible omitted")
                ineligible += 1
                checks += 2
                continue
            require(row["status"] == "complete" and min(row["class_counts"]) >= 4, "eligible definition")
            y, pred = row["labels"], row["predictions"]
            require(len(y) == len(pred) == 28 and set(y) == {0, 1}
                    and set(pred).issubset({0, 1}), "prediction geometry")
            require([y.count(0), y.count(1)] == row["class_counts"], "class counts")
            require(len(row["folds"]) == 4, "fold count")
            checks += 4
            seen = []
            for i, fold in enumerate(row["folds"]):
                train, test = fold["train_idx"], fold["test_idx"]
                require(fold["fold"] == i and len(train) == 21 and len(test) == 7
                        and len(set(train)) == 21 and len(set(test)) == 7
                        and not (set(train) & set(test))
                        and set(train) | set(test) == set(range(28)), "fold indices")
                require(fold["seed"] == seed_from(20260926, "FACED", family, subject, i), "model seed")
                require([pred[j] for j in test] == fold["test_predictions"], "fold predictions")
                rms, gain, median = fold["channel_rms_uv"], fold["channel_gain"], fold["median_rms_uv"]
                require(len(rms) == len(gain) == 30 and median > 0
                        and all(v > 0 for v in rms), "fold RMS")
                require(all(0 < g <= 1 for g in gain), "no amplification")
                require(all(abs(g - min(1.0, 2.0 * median / r)) < 1e-6
                            for r, g in zip(rms, gain)), "channel-cap formula")
                seen.extend(test)
                checks += 6
            require(sorted(seen) == list(range(28)), "held-out coverage")
            score = macro_f1(y, pred)
            require(abs(score - row["macro_f1"]) < 1e-12, "subject score")
            require(abs(score - aggregate["families"][family]["subjects"][subject]["channel_cap_macro_f1"]) < 1e-12,
                    "aggregate subject score")
            checks += 3
            scores.append(score)
            eligible += 1
        require(abs(statistics.mean(scores) - aggregate["families"][family]["channel_cap_mean"]) < 1e-12,
                "family mean")
        checks += 1
    require(eligible == manifest["n_complete"] == 68, "eligible coverage")
    require(ineligible == manifest["n_ineligible"] == 12, "ineligible coverage")
    require(len(manifest["summary_sha256"]) == 80, "manifest coverage")
    checks += 3
    print(json.dumps({"status": "PASS", "checks": checks, "eligible": eligible,
                      "ineligible": ineligible, "manifest_sha256": sha256(manifest_path),
                      "aggregate_sha256": sha256(args.aggregate)}, indent=2))


if __name__ == "__main__":
    main()
