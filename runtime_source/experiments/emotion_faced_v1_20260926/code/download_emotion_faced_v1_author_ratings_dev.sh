#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
OUT="$EXP/original_author_ratings_dev_20260927"
BASE=https://raw.githubusercontent.com/Rmin-cmd/FACED_Code/master/Validation/Classification_validation/Svm_analysis/After_remarks
mkdir -p "$OUT"
subjects=(sub-000 sub-001 sub-006 sub-041 sub-044 sub-051 sub-053 sub-055
          sub-057 sub-070 sub-071 sub-088 sub-089 sub-091 sub-093 sub-099
          sub-100 sub-108 sub-115 sub-119)
for sid in "${subjects[@]}"; do
  plain="${sid/sub-/sub}"
  target="$OUT/$sid.mat"
  if [[ ! -f "$target" ]]; then
    curl --fail --location --silent --show-error --retry 3 --max-time 60 \
      "$BASE/$plain/After_remarks.mat" --output "$target"
  fi
  if [[ ! -s "$target" ]]; then
    echo "empty author rating file: $sid" >&2
    exit 1
  fi
  printf '[author-rating-download] %s %s bytes\n' "$sid" "$(stat -c %s "$target")"
done
