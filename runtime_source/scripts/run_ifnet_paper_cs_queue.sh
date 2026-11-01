#!/usr/bin/env bash
# Full paper-protocol IFNet cross-session reproduction on all 9 BCIC subjects
# (RTA + block CV + retrain + 10-model ensemble), scheduled across 4 GPUs.
set -uo pipefail
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export MKL_NUM_THREADS=2

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
save_root="$project_root/results_ifnet_paper_cs"
mkdir -p "$save_root/state" "$save_root/logs"

subjects=(A01 A02 A03 A04 A05 A06 A07 A08 A09)
# GPU slots: 2 processes per GPU, GPU = index % 4
task_file="$save_root/tasks.tsv"
: > "$task_file"
i=0
for s in "${subjects[@]}"; do
  printf '%s\t%s\n' "$((i % 4))" "$s" >> "$task_file"
  i=$((i + 1))
done

run_subject() {
  local gpu="$1" subject="$2"
  local out="$save_root/subject_${subject}.json"
  local state="$save_root/state/${subject}.state"
  if [[ -f "$out" ]] && python -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$out"; then
    printf 'status=complete subject=%s\n' "$subject" > "$state"
    return 0
  fi
  printf 'status=running gpu=%s started_at=%s\n' "$gpu" "$(date -Is)" > "$state"
  if CUDA_VISIBLE_DEVICES="$gpu" python -u run_ifnet_paper_cs.py \
      --subject "$subject" --gpu 0 --save-dir "$save_root"; then
    printf 'status=complete finished_at=%s\n' "$(date -Is)" > "$state"
    return 0
  fi
  printf 'status=failed\n' > "$state"
  return 1
}
export -f run_subject
export save_root

cat "$task_file" | while IFS=$'\t' read -r gpu subject; do
  echo "$gpu|$subject"
done | xargs -P 8 -n 1 -I{} bash -c '
  IFS="|" read -r gpu subject <<< "{}"
  run_subject "$gpu" "$subject" >> "$save_root/logs/${subject}.log" 2>&1
'
echo "$(date -Is) paper_cs_queue_complete"
