#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/dsn_alpha_pilot_20260923
task_file=$1
while IFS= read -r split; do
  [[ -n $split ]] || continue
  echo START $split $(date -Is)
  python dsn_crossnight_fixed_alpha_v1.py --dataset sleepedf78 --paradigm cross_night --split "$split" --gpu 0 --alpha 0.2 --noise-types EOG --snr-levels 0 --denoisers EEGDnet
  echo DONE $split $(date -Is)
done < "$task_file"
echo QUEUE_COMPLETE $(date -Is)
