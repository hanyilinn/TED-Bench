#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/dsn_alpha_pilot_20260923
task_file=$1
while read -r dataset split; do
  [[ -n $dataset ]] || continue
  out_dir=aware_outputs/$dataset/$split
  if [[ -f $out_dir/summary.json ]]; then
    echo SKIP_COMPLETE $dataset/$split
    continue
  fi
  echo START $dataset/$split $(date -Is)
  python dsn_aware_alpha_pilot_20260923.py --project /data2/ylhan2026/09_Benchmark_EEGDenoise --dataset "$dataset" --split "$split" --out-dir "$out_dir"
  echo DONE $dataset/$split $(date -Is)
done < "$task_file"
echo QUEUE_COMPLETE $(date -Is)
