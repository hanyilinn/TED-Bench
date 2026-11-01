#!/usr/bin/env python3
"""Independent local source-to-cell audit for the FACED clean-screen table."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path


BASE = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926")
TABLE = BASE / "clean_screen_inventory_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok: bool, description: str) -> None:
    if not ok:
        raise AssertionError(description)


def source_value(row_id: str, source: dict, family: str) -> tuple[float, int]:
    item = source["families"][family]
    if row_id == "corrected_fixed":
        return item["corrected_mean_macro_f1"], item["n_eligible"]
    if row_id.startswith("factorial_"):
        cell = item["cells"][row_id.removeprefix("factorial_")]
        return cell["macro_f1"]["mean"], cell["n_eligible"]
    if row_id == "ts_trial_loss":
        return item["overall"]["mean_trial_loss_macro_f1"], item["overall"]["n_subjects"]
    if row_id == "train_fold_scalar":
        return item["overall"]["mean_fold_scale_macro_f1"], item["overall"]["n_subjects"]
    if row_id == "stimulus_disjoint_transfer":
        return item["transfer"]["mean"], item["n_eligible"]
    if row_id == "two_second_segments":
        return item["macro_f1_2s"]["mean"], item["n_eligible"]
    if row_id.startswith("trial_window_"):
        cell = item["lengths"][row_id.removeprefix("trial_window_")]
        return cell["macro_f1"]["mean"], cell["n_eligible"]
    if row_id.startswith("epoch_"):
        return item["means"][row_id.removeprefix("epoch_").removesuffix("x")], item["n"]
    if row_id == "snapshot_vote":
        return item["vote_mean_macro_f1"], item["n"]
    if row_id in ("four_x_loso_threshold", "channel_norm_loso_threshold"):
        return item["crossfit_threshold_mean_macro_f1"], item["n"]
    if row_id == "soft":
        return item["soft_mean"], item["n_eligible"]
    if row_id == "channel_norm":
        return item["channel_norm_mean"], item["n_eligible"]
    if row_id == "channel_cap":
        return item["channel_cap_mean"], item["n_eligible"]
    if row_id == "spectral_teacher":
        return item["mean_candidate_clean"], item["n_eligible_subjects"]
    raise AssertionError(f"unrecognized table row {row_id}")


def main() -> None:
    manifest = json.loads((TABLE / "SOURCE_AUDIT.json").read_text(encoding="utf-8"))
    with (TABLE / "clean_screens.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    checks = 0
    require(len(rows) == manifest["n_rows"] == 21, "row total")
    require(sum(row["scope"] == "full" for row in rows) == manifest["n_full_four_family_rows"] == 20,
            "full-row total")
    require(manifest["confirmation_access"] is False and manifest["reserve_access"] is False,
            "external partition boundary")
    checks += 3
    seen = set()
    for row in rows:
        row_id = row["row_id"]
        require(row_id not in seen, "duplicate row")
        seen.add(row_id)
        source_id = row["source_id"]
        path = BASE / manifest["source_paths"][source_id]
        require(row["source_path"] == manifest["source_paths"][source_id], "source path")
        require(sha256(path) == row["source_sha256"] == manifest["source_sha256"][source_id],
                "source hash")
        source = json.loads(path.read_text(encoding="utf-8"))
        require(source["confirmation_access"] is False, "source partition boundary")
        require(row["eligible_V"] == "18" and row["eligible_A"] == "16", "table denominators")
        checks += 5
        present = 0
        for family in FAMILIES:
            cell = row[family]
            if cell == "":
                require(row["scope"] == "partial" and family.endswith("DC"), "not-run marker")
                checks += 1
                continue
            number = float(cell)
            expected, n = source_value(row_id, source, family)
            require(abs(number - expected) < 1e-12, f"score {row_id}/{family}")
            require(n == (18 if family.startswith("V") else 16), f"denominator {row_id}/{family}")
            present += number >= 0.55
            checks += 2
        require(int(row["n_families_at_0_55"]) == present, "threshold count")
        require(present < 3 or row["scope"] != "full", "progression screen")
        checks += 2
    print(json.dumps({"status": "PASS", "checks": checks, "rows": len(rows),
                      "source_files": len(manifest["source_sha256"]),
                      "csv_sha256": sha256(TABLE / "clean_screens.csv")}, indent=2))


if __name__ == "__main__":
    main()
