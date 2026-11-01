#!/usr/bin/env python3
"""Evidence-bound internal supplement table for completed FACED development screens."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


BASE = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926")
OUT = BASE / "clean_screen_inventory_20260927"
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
EXPECTED_N = {"V_TS": 18, "A_TS": 16, "V_DC": 18, "A_DC": 16}
SOURCES = {
    "filter": "filter_first_clean_screen_summary.json",
    "factorial": "factorial_clean_dev_summary.json",
    "trial_ts": "corrected_ts_trial_loss_summary.json",
    "train_scale": "corrected_train_scale_summary.json",
    "transfer": "corrected_transfer_dev_20260927/summary.json",
    "two_sec": "corrected_2s_segment_dev_20260927/summary.json",
    "window": "window_length_dev_summary.json",
    "epoch": "epoch_curve_dev_20260927/summary.json",
    "vote": "epoch_vote_dev_20260927_v2/summary.json",
    "loso_4x": "loso_threshold_dev_20260927/summary.json",
    "soft": "soft_margin_dev_20260927/summary.json",
    "channel_norm": "channel_fold_norm_dev_20260927/summary.json",
    "channel_cap": "channel_cap_dev_20260927/final/summary.json",
    "channel_norm_loso": "channel_norm_loso_threshold_dev_20260927/summary.json",
    "spectral_teacher": "spectral_teacher_dev_20260927/summary.json",
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_sources() -> tuple[dict, dict]:
    data = {}
    hashes = {}
    for source_id, relative in SOURCES.items():
        path = BASE / relative
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("confirmation_access") is not False:
            raise RuntimeError(f"confirmation boundary not established: {relative}")
        if not isinstance(entry.get("families"), dict):
            raise RuntimeError(f"family results missing: {relative}")
        data[source_id] = entry
        hashes[source_id] = digest(path)
    return data, hashes


def checked_scores(scores: dict, n: dict, source_id: str) -> dict:
    if set(scores) - set(FAMILIES):
        raise RuntimeError(f"unknown family: {source_id}")
    for family, value in scores.items():
        if (not isinstance(value, (int, float)) or not math.isfinite(value)
                or not 0 <= value <= 1 or n[family] != EXPECTED_N[family]):
            raise RuntimeError(f"invalid score/denominator: {source_id}/{family}")
    return {family: float(scores[family]) for family in FAMILIES if family in scores}


def main() -> None:
    data, hashes = load_sources()
    rows = []

    def add(row_id: str, label: str, source_id: str, scores: dict, n: dict,
            kind: str, note: str = "") -> None:
        checked = checked_scores(scores, n, source_id)
        if kind == "full" and len(checked) != 4:
            raise RuntimeError(f"incomplete full-family row: {row_id}")
        if kind == "partial" and set(checked) != {"V_TS", "A_TS"}:
            raise RuntimeError(f"unexpected partial row: {row_id}")
        rows.append({"row_id": row_id, "setting": label, "source_id": source_id,
                     "source_path": SOURCES[source_id], "source_sha256": hashes[source_id],
                     "scope": kind, "eligible_V": 18, "eligible_A": 16,
                     **{f: checked.get(f) for f in FAMILIES},
                     "n_families_at_0_55": sum(v >= 0.55 for v in checked.values()),
                     "note": note})

    a = data["filter"]
    add("corrected_fixed", "Corrected fixed-epoch global z", "filter",
        {f: a["families"][f]["corrected_mean_macro_f1"] for f in FAMILIES},
        {f: a["families"][f]["n_eligible"] for f in FAMILIES}, "full")

    a = data["factorial"]
    for config in ("z_segment", "z_trial", "rms_segment", "rms_trial"):
        scores = {f: a["families"][f]["cells"][config]["macro_f1"]["mean"] for f in FAMILIES}
        n = {f: a["families"][f]["cells"][config]["n_eligible"] for f in FAMILIES}
        for f in FAMILIES:
            if abs(scores[f] - a["configs"][config]["family_means"][f]) > 1e-12:
                raise RuntimeError(f"factorial cross-record mismatch: {config}/{f}")
        add(f"factorial_{config}", f"2×2 {config}", "factorial", scores, n, "full",
            "The z_segment cell is a contextual replicate of the corrected fixed-epoch carrier.")

    a = data["trial_ts"]
    add("ts_trial_loss", "Trial-mean loss (TSception only)", "trial_ts",
        {f: a["families"][f]["overall"]["mean_trial_loss_macro_f1"] for f in ("V_TS", "A_TS")},
        {f: a["families"][f]["overall"]["n_subjects"] for f in ("V_TS", "A_TS")},
        "partial", "DeepConvNet not run in this full-development replication; not a four-family gate.")

    a = data["train_scale"]
    add("train_fold_scalar", "Train-fold scalar RMS", "train_scale",
        {f: a["families"][f]["overall"]["mean_fold_scale_macro_f1"] for f in FAMILIES},
        {f: a["families"][f]["overall"]["n_subjects"] for f in FAMILIES}, "full")

    a = data["transfer"]
    add("stimulus_disjoint_transfer", "Stimulus-disjoint within-FACED transfer", "transfer",
        {f: a["families"][f]["transfer"]["mean"] for f in FAMILIES},
        {f: a["families"][f]["n_eligible"] for f in FAMILIES}, "full",
        "Matched scratch, not contextual factorial z_segment, is the paired transfer control.")

    a = data["two_sec"]
    add("two_second_segments", "2-s segment loss", "two_sec",
        {f: a["families"][f]["macro_f1_2s"]["mean"] for f in FAMILIES},
        {f: a["families"][f]["n_eligible"] for f in FAMILIES}, "full")

    a = data["window"]
    for length in ("8s", "16s"):
        add(f"trial_window_{length}", f"{length} window, trial-mean loss", "window",
            {f: a["families"][f]["lengths"][length]["macro_f1"]["mean"] for f in FAMILIES},
            {f: a["families"][f]["lengths"][length]["n_eligible"] for f in FAMILIES}, "full")

    a = data["epoch"]
    for multiplier in ("1", "2", "4"):
        add(f"epoch_{multiplier}x", f"Global z, {multiplier}× epochs", "epoch",
            {f: a["families"][f]["means"][multiplier] for f in FAMILIES},
            {f: a["families"][f]["n"] for f in FAMILIES}, "full",
            "The 1× arm exactly reproduces the archived clean-control predictions.")

    a = data["vote"]
    add("snapshot_vote", "1×/2×/4× snapshot vote", "vote",
        {f: a["families"][f]["vote_mean_macro_f1"] for f in FAMILIES},
        {f: a["families"][f]["n"] for f in FAMILIES}, "full",
        "Reuses development predictions; no new training.")

    a = data["loso_4x"]
    add("four_x_loso_threshold", "4× leave-one-subject-out threshold", "loso_4x",
        {f: a["families"][f]["crossfit_threshold_mean_macro_f1"] for f in FAMILIES},
        {f: a["families"][f]["n"] for f in FAMILIES}, "full",
        "Threshold for each target subject fitted on other development subjects; no new training.")

    for source_id, score_key in (("soft", "soft_mean"),
                                 ("channel_norm", "channel_norm_mean"),
                                 ("channel_cap", "channel_cap_mean")):
        a = data[source_id]
        label = {"soft": "2× rating-margin soft targets",
                 "channel_norm": "2× train-fold per-channel z",
                 "channel_cap": "2× train-fold 2×-median channel cap"}[source_id]
        add(source_id, label, source_id,
            {f: a["families"][f][score_key] for f in FAMILIES},
            {f: a["families"][f]["n_eligible"] for f in FAMILIES}, "full")

    a = data["channel_norm_loso"]
    add("channel_norm_loso_threshold", "Channel-z leave-one-subject-out threshold",
        "channel_norm_loso",
        {f: a["families"][f]["crossfit_threshold_mean_macro_f1"] for f in FAMILIES},
        {f: a["families"][f]["n"] for f in FAMILIES}, "full",
        "Threshold selection is subject-disjoint but repeatedly used development data; no new training.")

    a = data["spectral_teacher"]
    add("spectral_teacher", "2× cross-fitted spectral-teacher loss", "spectral_teacher",
        {f: a["families"][f]["mean_candidate_clean"] for f in FAMILIES},
        {f: a["families"][f]["n_eligible_subjects"] for f in FAMILIES}, "full",
        "Teacher fitted only on outer-training videos; four waveform families remain exploratory.")

    if len({r["row_id"] for r in rows}) != len(rows):
        raise RuntimeError("duplicate table row")
    if any(r["n_families_at_0_55"] >= 3 for r in rows if r["scope"] == "full"):
        raise RuntimeError("a full protocol requires separate progression review")
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ("row_id", "setting", "scope", "eligible_V", "eligible_A", *FAMILIES,
              "n_families_at_0_55", "source_id", "source_path", "source_sha256", "note")
    with (OUT / "clean_screens.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    audit = {"status": "internal_draft_human_verification_pending",
             "display_id": "FACED-CLEAN-SCREEN-INVENTORY-20260927",
             "analysis_population": "same 20 allocated development participants; 18 V and 16 A eligible per family",
             "independent_unit": "participant",
             "metric": "participant-equal mean of held-out 28-video binary macro-F1",
             "clean_threshold": 0.55,
             "n_rows": len(rows), "n_full_four_family_rows": sum(r["scope"] == "full" for r in rows),
             "source_sha256": hashes, "source_paths": SOURCES,
             "confirmation_access": False, "reserve_access": False,
             "not_included": ["pre-correction early32/late32 arms", "three-person pilots",
                              "non-waveform bandpower diagnostic", "superseded epoch-vote v1",
                              "post-outcome diagnostics with no new clean-setting score"],
             "limit": "Rows share subjects and are highly correlated; no multiple-comparison claim or independent validation follows."}
    (OUT / "SOURCE_AUDIT.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    lines = ["# FACED corrected-cache clean-carrier screens — internal supplement candidate", "",
             "All listed outcomes are **exploratory development-only** participant-mean video-trial macro-F1.",
             "The same 20 allocated participants were repeatedly examined; 18 are V-eligible and 16 A-eligible",
             "under the original ≥4-videos-per-class rule. The four model families are V/A × TSception/DeepConvNet.",
             "A dash means that family was **not run** in that full-development arm, not a score of zero.",
             "Scores from different training schedules or inputs are **not** isolated causal contrasts.", "",
             "| Setting | V–TS | A–TS | V–DC | A–DC | Families ≥0.55 | Source |",
             "|---|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        values = ["—" if row[f] is None else f"{row[f]:.4f}" for f in FAMILIES]
        source_link = f"[{row['source_id']}](../{row['source_path']})"
        lines.append(f"| {row['setting']} | {' | '.join(values)} | "
                     f"{row['n_families_at_0_55']}/{'4' if row['scope']=='full' else '2'} | {source_link} |")
    lines += ["", "The ≥0.55 count is descriptive for each complete setting; progression required a",
              "predeclared **common** method reaching at least 3/4 families with both endpoints and",
              "both decoders represented, followed by a separately frozen denoising grid.",
              "No row met that prerequisite. The two-family row cannot satisfy the four-family rule.",
              "None is a noisy-versus-clean or denoised-versus-noisy comparison; FACED confirmation",
              "and reserve EEG/ratings remained unopened. DEAP's frozen independent four-family gate",
              "remains 1/4. This table is **not submission-ready** until accountable human verification.", "",
              "Source-file paths and SHA-256 values are in [SOURCE_AUDIT.json](SOURCE_AUDIT.json);",
              "machine-readable exact values are in [clean_screens.csv](clean_screens.csv).",
              "The independent unit, denominator disclosure, and negative-result reporting follow",
              "[Kassis et al., *Scientific Agent Skills* (2026)](https://doi.org/10.48550/arXiv.2609.00065)",
              "as a procedural reference, not as validation of the EEG effects.", ""]
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "full": audit["n_full_four_family_rows"],
                      "all_full_below_progression": True}, indent=2))


if __name__ == "__main__":
    main()
