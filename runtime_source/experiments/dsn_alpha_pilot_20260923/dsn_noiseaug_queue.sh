#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/dsn_alpha_pilot_20260923
task_file=$1
while IFS= read -r split; do
  [[ -n $split ]] || continue
  out_dir=noiseaug_outputs/sleepedf78/$split
  if [[ -f $out_dir/summary.json ]]; then echo SKIP_COMPLETE $split; continue; fi
  echo START $split $(date -Is)
  python dsn_noiseaug_alpha_pilot_20260923.py --project /data2/ylhan2026/09_Benchmark_EEGDenoise --dataset sleepedf78 --split "$split" --noise EOG --snr 0 --out-dir "$out_dir"
  echo DONE $split $(date -Is)
done < "$task_file"
echo QUEUE_COMPLETE $(date -Is)
