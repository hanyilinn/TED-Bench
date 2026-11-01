#!/usr/bin/env python3
"""Read-only schema inventory for existing FACED full-development summaries."""
import json
from pathlib import Path

BASE = Path("paper_outputs/emotion_faced_v1_development_diagnosis_20260926")
NAMES = (
    "filter_first_clean_screen_summary.json",
    "factorial_clean_dev_summary.json",
    "corrected_ts_trial_loss_summary.json",
    "corrected_train_scale_summary.json",
    "epoch_curve_dev_20260927/summary.json",
    "epoch_vote_dev_20260927_v2/summary.json",
    "corrected_2s_segment_dev_20260927/summary.json",
    "window_length_dev_summary.json",
    "soft_margin_dev_20260927/summary.json",
    "channel_fold_norm_dev_20260927/summary.json",
    "channel_cap_dev_20260927/final/summary.json",
    "channel_norm_loso_threshold_dev_20260927/summary.json",
)

for name in NAMES:
    path = BASE / name
    data = json.loads(path.read_text(encoding="utf-8"))
    print(name)
    print(" TOP:", list(data)[:20])
    for key in ("families", "configs", "arms", "conditions", "results"):
        if key in data and isinstance(data[key], dict):
            print(" ", key, "keys:", list(data[key])[:10])
            first = next(iter(data[key].values()))
            if isinstance(first, dict):
                print("  first item keys:", list(first)[:20])
                for nested in ("overall", "cells", "lengths", "means"):
                    if nested in first and isinstance(first[nested], dict):
                        print("   ", nested, "keys:", list(first[nested])[:15])
                        first_nested = next(iter(first[nested].values()))
                        if isinstance(first_nested, dict):
                            print("    first nested keys:", list(first_nested)[:15])
    print()
    if name == "factorial_clean_dev_summary.json":
        value = data["families"]["V_TS"]["cells"]["z_segment"]["macro_f1"]
        print(" factorial macro_f1:", value if not isinstance(value, dict) else list(value.items())[:5])
    if name == "corrected_2s_segment_dev_20260927/summary.json":
        print(" 2s macro_f1:", data["families"]["V_TS"]["macro_f1_2s"])
