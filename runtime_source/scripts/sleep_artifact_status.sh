#!/usr/bin/env bash
# Sleep artifact-eval status: per (dataset, paradigm) completeness across the
# expected splits, manifest status tallies, and queue worker state.
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"

result_root="${RESULT_BASE:-$project_root/results_sleep_artifact_eval_v1}"
queue_dir="${QUEUE_DIR:-$project_root/queue_sleep_artifact_eval}"

echo "== manifest status tally =="
if [[ -d "$result_root" ]]; then
  find "$result_root" -name manifest.json -print0 | while IFS= read -r -d '' m; do
    "$python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status","?"))' "$m"
  done | sort | uniq -c
else
  echo "(no results tree yet: $result_root)"
fi

echo
echo "== expected vs complete per (dataset, paradigm) =="
for combo in "sleepedf78 subject_wise" "mass_ss3 subject_wise" "sleepedf78 cross_night"; do
  set -- $combo
  dataset="$1"; paradigm="$2"
  root="$result_root/$dataset/$paradigm"
  n_done=0
  if [[ -d "$root" ]]; then
    while IFS= read -r -d '' m; do
      if "$python" -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' "$m"; then
        n_done=$((n_done+1))
      fi
    done < <(find "$root" -maxdepth 2 -name manifest.json -print0 2>/dev/null)
  fi
  n_expected=$("$python" -c '
import sys
from tasks.sleep import loader_npz as s
dataset, paradigm = sys.argv[1], sys.argv[2]
if paradigm == "subject_wise":
    print(len(list(s.subject_wise_folds(dataset))))
else:
    print(len(s.cross_night_plan()["splits"]))
' "$dataset" "$paradigm")
  echo "  $dataset/$paradigm  complete=$n_done expected=$n_expected"
done

echo
echo "== queue worker state (gpu_slot locks) =="
if [[ -d "$queue_dir" ]]; then
  if compgen -G "$queue_dir"/gpu_*.lock > /dev/null; then
    for f in "$queue_dir"/gpu_*.lock; do
      holder=$(fuser "$f" 2>/dev/null | tr -d ' ')
      echo "  $(basename "$f")  holder_pid=${holder:-free}"
    done
  else
    echo "  (no workers holding locks)"
  fi
  echo "  state files:"
  for f in "$queue_dir"/state/*.state; do
    [[ -e "$f" ]] && echo "    $(basename "$f" .state): $(cat "$f")"
  done | sort
else
  echo "  (no queue dir yet)"
fi
