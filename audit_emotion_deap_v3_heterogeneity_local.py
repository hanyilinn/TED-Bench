#!/usr/bin/env python3
"""Independent CSV/visual-file checks for the DEAP heterogeneity supplement."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path

from PIL import Image
from pypdf import PdfReader


FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")
DENOISERS = ("EEGDnet", "EEGIFNet", "SimpleCNN")
ARTIFACTS = ("EOG", "EMG", "ECG", "motion")
SNRS = (-5.0, 0.0, 5.0)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--figure-dir", type=Path, required=True)
    p.add_argument("--frozen-summary", type=Path, required=True)
    args = p.parse_args()
    directory = args.figure_dir
    subject_path = directory / "subject_condition_effects.csv"
    display_path = directory / "denoiser_artifact_summary.csv"
    pdf_path = directory / "fig_deap_v3_recovery_heterogeneity.pdf"
    png_path = directory / "fig_deap_v3_recovery_heterogeneity.png"
    frozen = json.loads(args.frozen_summary.read_text(encoding="utf-8"))
    require(frozen["passed_families"] == 1
            and frozen["task_level_confirmation_pass"] is False,
            "strict gate mismatch")
    with subject_path.open(encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    with display_path.open(encoding="utf-8", newline="") as stream:
        display = list(csv.DictReader(stream))
    require(len(raw) == 2880 and len(display) == 48, "CSV inventory mismatch")
    ids = {int(row["subject"]) for row in raw}
    require(ids == set(frozen["subjects"]), "participant coverage mismatch")
    unique = {(int(r["subject"]), r["family"], r["denoiser"], r["artifact"],
               float(r["snr_db"])) for r in raw}
    require(len(unique) == 2880, "duplicate condition observation")
    expected = {(s, f, d, a, n) for s in ids for f in FAMILIES
                for d in DENOISERS for a in ARTIFACTS for n in SNRS}
    require(unique == expected, "missing subject-condition cell")
    grouped = defaultdict(list)
    for row in raw:
        noisy = float(row["noisy_macro_f1"])
        clean = float(row["clean_macro_f1"])
        processed = float(row["processed_macro_f1"])
        require(abs(float(row["degradation"]) - (clean - noisy)) < 1e-12
                and abs(float(row["recovery"]) - (processed - noisy)) < 1e-12,
                "effect arithmetic mismatch")
        grouped[(row["family"], row["denoiser"], row["artifact"],
                 int(row["subject"]))].append(float(row["recovery"]))
    for row in display:
        key = (row["family"], row["denoiser"], row["artifact"])
        participant_values = [statistics.mean(grouped[(*key, subject)])
                              for subject in sorted(ids)]
        require(all(len(grouped[(*key, subject)]) == 3 for subject in ids),
                f"SNR coverage mismatch: {key}")
        require(abs(statistics.mean(participant_values) - float(row["mean_recovery"])) < 1e-12
                and sum(v > 0 for v in participant_values) == int(row["positive_subjects"])
                and int(row["n_subjects"]) == 20,
                f"display arithmetic mismatch: {key}")
    with Image.open(png_path) as image:
        require(image.size == (4370, 3070), "PNG raster geometry changed")
        alpha_extrema = image.getchannel("A").getextrema() if image.mode == "RGBA" else None
        require(alpha_extrema in (None, (255, 255)),
                "PNG contains actual transparent pixels")
        png_mode = image.mode
        png_size = image.size
    reader = PdfReader(pdf_path)
    require(len(reader.pages) == 1, "expected a one-page PDF figure")
    box = reader.pages[0].mediabox
    width_mm = float(box.width) * 25.4 / 72
    height_mm = float(box.height) * 25.4 / 72
    require(abs(width_mm - 185) < 0.01 and abs(height_mm - 130) < 0.01,
            "PDF physical dimensions changed")
    result = {"status": "PASS", "scope": "independent full-grid CSV arithmetic, PNG opacity and raster size, PDF page dimensions; no checkpoint or raw EEG reevaluation",
              "n_participants": 20, "n_condition_rows": len(raw),
              "n_display_cells": len(display),
              "png": {"mode": png_mode, "pixel_size": png_size,
                      "alpha_extrema": alpha_extrema,
                      "note": "An RGBA storage mode with alpha fixed at 255 is visually opaque, though a no-alpha publisher export may still be required."},
              "pdf": {"pages": 1, "width_mm": width_mm, "height_mm": height_mm},
              "sha256": {"subject_table": sha256(subject_path),
                         "display_table": sha256(display_path),
                         "pdf": sha256(pdf_path), "png": sha256(png_path),
                         "frozen_summary": sha256(args.frozen_summary)}}
    output = directory / "QA_AUDIT.json"
    if output.exists():
        raise FileExistsError("QA audit already exists; inspect before rerunning")
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
