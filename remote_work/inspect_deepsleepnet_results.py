from pathlib import Path

import pandas as pd


root = Path(__file__).resolve().parents[1] / "paper_outputs" / "deepsleepnet_full_grid_v1"
primary = pd.read_csv(root / "table_primary_recovery.csv")
baseline = pd.read_csv(root / "table_baseline_degradation.csv")

print("PRIMARY_COLUMNS")
print(primary.columns.tolist())
print("\nPRIMARY")
cols = [
    "dataset", "paradigm", "protocol", "mode", "denoiser", "n_independent_units",
    "mean_noisy_macro_f1", "mean_processed_macro_f1", "mean_recovery_macro_f1",
    "ci95_low_recovery_macro_f1", "ci95_high_recovery_macro_f1",
    "q_recovery_bh30", "paired_dz_recovery",
    "rank_biserial_recovery", "positive_recovery_fraction_units",
]
print(primary[cols].to_string(index=False))

print("\nBASELINE_COLUMNS")
print(baseline.columns.tolist())
print("\nBASELINE")
print(baseline.to_string(index=False))
