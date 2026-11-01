#!/usr/bin/env bash
set -uo pipefail
project=/data2/ylhan2026/09_Benchmark_EEGDenoise
experiment="$project/experiments/dsn_alpha_pilot_20260923"
taskfile="$1"
failures=0
while read -r dataset split; do
  [[ -z "$dataset" ]] && continue
  out="$experiment/generic_outputs/$dataset/$split"
  logfile="$experiment/logs/generic_${dataset}_${split}.log"
  if [[ -f "$out/summary.json" ]]; then
    echo "SKIP complete $dataset/$split"
    continue
  fi
  echo "START $dataset/$split $(date -Is)"
  if python "$experiment/dsn_generic_alpha_pilot_20260923.py" --project "$project" --dataset "$dataset" --split "$split" --out-dir "$out" > "$logfile" 2>&1; then
    echo "DONE $dataset/$split $(date -Is)"
  else
    echo "FAIL $dataset/$split $(date -Is) log=$logfile"
    failures=$((failures+1))
  fi
done < "$taskfile"
echo "QUEUE_COMPLETE failures=$failures"
if (( failures > 0 )); then exit 1; fi
