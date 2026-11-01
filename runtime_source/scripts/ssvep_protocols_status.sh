#!/usr/bin/env bash
# SSVEP protocol-equivalence queue / result status (Route B).
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
root="${1:-$project_root/results_ssvep_artifact_eval_win1p0_protocols}"
queue="${2:-$project_root/queue_ssvep_protocols}"

echo "== result completeness: $root"
for task in ssvep_bench ssvep_beta; do
  if [[ "$task" == "ssvep_bench" ]]; then expected=35; else expected=70; fi
  n_complete=0; n_total=0; n_fail=0
  for subject_dir in "$root/$task/cross_block/"*/; do
    [[ -d "$subject_dir" ]] || continue
    n_total=$((n_total+1))
    if [[ -f "$subject_dir/manifest.json" ]]; then
      st=$(python -c 'import json,sys;print(json.load(open(sys.argv[1])).get("status",""))' \
           "$subject_dir/manifest.json" 2>/dev/null)
      [[ "$st" == "complete" ]] && n_complete=$((n_complete+1))
      [[ "$st" == "failed" ]] && n_fail=$((n_fail+1))
    fi
  done
  echo "$task: complete=$n_complete/$expected total_dirs=$n_total failed=$n_fail"
done

echo "== queue states: $queue"
if [[ -d "$queue/state" ]]; then
  echo "complete:   $(grep -l 'status=complete' "$queue"/state/*.state 2>/dev/null | wc -l)"
  echo "starting:   $(grep -l 'status=starting' "$queue"/state/*.state 2>/dev/null | wc -l)"
  echo "failed:     $(grep -l 'status=failed' "$queue"/state/*.state 2>/dev/null | wc -l)"
else
  echo "no state dir yet"
fi
