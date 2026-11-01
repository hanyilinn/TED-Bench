#!/usr/bin/env python3
"""Check every rendered supplementary table number against the audited CSV."""
import csv
import hashlib
import json
from pathlib import Path


BASE = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926/clean_screen_inventory_20260927")
TEX = Path("EEG_Artifact_Removal_Overleaf_20260916_185151/supplement_faced_clean_screens_internal.tex")
FAMILIES = ("V_TS", "A_TS", "V_DC", "A_DC")


with (BASE / "clean_screens.csv").open(encoding="utf-8", newline="") as handle:
    source_rows = list(csv.DictReader(handle))
tex_rows = []
for line in TEX.read_text(encoding="utf-8").splitlines():
    parts = line.split(" & ")
    if len(parts) != 6 or not parts[-1].endswith("\\\\"):
        continue
    values = [value.strip().removesuffix("\\\\").strip() for value in parts[1:]]
    if not (values[0].replace(".", "", 1).isdigit() or values[0] == "---"):
        continue
    tex_rows.append(values)
assert len(source_rows) == len(tex_rows) == 21
checks = 0
for source, shown in zip(source_rows, tex_rows):
    for family, rendered in zip(FAMILIES, shown[:4]):
        expected = "---" if source[family] == "" else f"{float(source[family]):.4f}"
        assert rendered == expected, (source["row_id"], family, rendered, expected)
        checks += 1
    expected_count = f"{source['n_families_at_0_55']}/{'4' if source['scope']=='full' else '2'}"
    assert shown[4] == expected_count, (source["row_id"], shown[4], expected_count)
    checks += 1
print(json.dumps({"status": "PASS", "rows": len(source_rows), "checks": checks,
                  "tex_sha256": hashlib.sha256(TEX.read_bytes()).hexdigest()}, indent=2))
