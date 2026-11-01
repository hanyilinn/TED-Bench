#!/usr/bin/env bash
# EEGNet heavy-protocol matrix (RTA + 600 ep, single model) — both datasets,
# cross-session paradigm, to reach the paper-level EEGNet baseline.
set -uo pipefail
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
save_root="$project_root/results_eegnet_paper_fast"
queue_dir="$save_root/queue"
mkdir -p "$queue_dir/state" "$queue_dir/logs"
mi_subjects=(A01 A02 A03 A04 A05 A06 A07 A08 A09)
openbmi_subjects=($(seq -f 'S%02g' 1 54))
task_file="$queue_dir/tasks.tsv"
: > "$task_file"
emit() { printf '%s\t%s\n' "$1" "$2" >> "$task_file"; }
for s in "${mi_subjects[@]}"; do emit mi_bci "$s"; done
for s in "${openbmi_subjects[@]}"; do emit openbmi_mi "$s"; done
total=$(wc -l < "$task_file")
echo "eegnet_fast total_tasks=$total"
pick_gpu() {
  local best=-1 best_free=0 free
  for g in 0 1 2 3; do
    free=$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [[ -n "$free" ]] || continue
    (( free > best_free )) && { best_free=$free; best=$g; }
  done
  if (( best < 0 )) || (( best_free < 4000 )); then echo -1; else echo "$best"; fi
}
run_task() {
  local task="$1" subject="$2"
  local out="$save_root/subject_${subject}_fast.json"
  local state="$queue_dir/state/${task}_${subject}.state"
  if [[ -f "$out" ]] && python -c 'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' "$out"; then
    printf 'status=complete\n' > "$state"; return 0
  fi
  local gpu=""; for _ in $(seq 1 90); do gpu=$(pick_gpu); [[ "$gpu" != "-1" ]] && break; sleep 20; done
  if [[ "$gpu" == "-1" ]]; then printf 'status=failed stage=gpu_wait\n' > "$state"; return 1; fi
  printf 'status=running gpu=%s started_at=%s\n' "$gpu" "$(date -Is)" > "$state"
  local cache=""
  [[ "$task" == "openbmi_mi" ]] && cache="--cache-dir prepared_cache_clean_cross_session_sm20"
  # subject names: BCIC A01...; OpenBMI S01... (cache holds both)
  local subj="$subject"
  if CUDA_VISIBLE_DEVICES="$gpu" python -u run_eegnet_paper_cs.py \
      --task "$task" --subject "$subj" --gpu 0 --fast $cache \
      --save-dir "$save_root"; then
    printf 'status=complete finished_at=%s\n' "$(date -Is)" > "$state"; return 0
  fi
  printf 'status=failed\n' > "$state"; return 1
}
export -f run_task pick_gpu
export save_root queue_dir
cat "$task_file" | while IFS=$'\t' read -r task subject; do
  echo "$task|$subject"
done | xargs -P 8 -n 1 -I{} bash -c '
  line="{}"; IFS="|" read -r task subject <<< "$line"
  run_task "$task" "$subject" >> "$queue_dir/logs/${task}_${subject}.log" 2>&1
'
echo "$(date -Is) eegnet_fast_queue_complete"
