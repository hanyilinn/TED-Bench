#!/usr/bin/env bash
# Requeue dispatcher for splits that failed with CUDA OOM under the main dispatcher.
#
# Conservative policy to avoid re-OOM: one job per GPU slot, dispatched only when
# the GPU has >= MIN_FREE_MIB free. Original main/extra dispatchers keep running
# their remaining unstarted tasks; min_free gating keeps both from stacking jobs
# onto a nearly-full GPU.
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

save_root="${SAVE_ROOT:-$project_root/results_mi_v2_artifact_eval}"
queue_dir="$save_root/queue_requeue"
workers="${WORKERS:-3}"
min_free_mib="${MIN_FREE_MIB:-5500}"
max_util_pct="${MAX_UTIL_PCT:-98}"
gpu_list_string="${GPU_LIST:-2 3 1}"
slots_per_gpu="${SLOTS_PER_GPU:-1}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

# splits that crashed (OOM) and have no live worker — full requeue required
emit() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"; }
emit mi_bci cross_session A05
emit mi_bci zero_cal 0
emit mi_bci zero_cal 5
emit mi_bci zero_cal 6
emit mi_bci zero_cal 7
emit openbmi_mi cross_session S22
emit openbmi_mi cross_session S36
emit openbmi_mi cross_session S38
emit openbmi_mi cross_session S41
emit openbmi_mi cross_session S44
emit openbmi_mi cross_session S47
emit openbmi_mi cross_session S52
emit openbmi_mi zero_cal 1
emit openbmi_mi zero_cal 3
emit openbmi_mi zero_cal 4

total=$(wc -l < "$task_file")
echo "mi_v2_artifact_eval_requeue total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu min_free=$min_free_mib"

run_task() {
  local task="$1" paradigm="$2" split="$3"
  local split_name state manifest gpu slot free util lockfile rc cache_arg=()
  split_name="$split"
  if [[ "$paradigm" == "zero_cal" ]]; then
    split_name="fold_${split}"
  fi
  manifest="$save_root/$task/$paradigm/$split_name/manifest.json"
  state="$queue_dir/state/${task}_${paradigm}_${split_name}.state"
  if [[ -f "$manifest" ]] && python -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$manifest"; then
    printf 'status=complete\n' > "$state"
    return 0
  fi
  if [[ "$task" == "openbmi_mi" && "$paradigm" == "cross_session" ]]; then
    cache_arg=(--cache-dir prepared_cache_clean_cross_session_sm20/openbmi_mi)
  fi
  for _ in $(seq 1 180); do
    local gpu_list=($gpu_list_string)
    for gpu in "${gpu_list[@]}"; do
      free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      util=$(nvidia-smi --id="$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      [[ -n "$free" && -n "$util" ]] || continue
      (( free >= min_free_mib && util <= max_util_pct )) || continue
      for slot in $(seq 1 "$slots_per_gpu"); do
        lockfile="$queue_dir/gpu_${gpu}_slot_${slot}.lock"
        printf 'status=starting gpu=%s slot=%s started_at=%s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
        if [[ "$paradigm" == "zero_cal" ]]; then
          flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" python -u run_mi_v2_artifact_eval.py \
            --task "$task" --paradigm zero_cal --fold "$split" --gpu 0 \
            --save-dir "$save_root" "${cache_arg[@]}"
          rc=$?
        else
          flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" python -u run_mi_v2_artifact_eval.py \
            --task "$task" --paradigm cross_session --subject "$split" --gpu 0 \
            --save-dir "$save_root" "${cache_arg[@]}"
          rc=$?
        fi
        if [[ "$rc" == "0" ]]; then
          printf 'status=complete gpu=%s slot=%s finished_at=%s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
          return 0
        fi
        if [[ "$rc" != "75" ]]; then
          printf 'status=failed gpu=%s slot=%s exit_code=%s finished_at=%s\n' "$gpu" "$slot" "$rc" "$(date -Is)" > "$state"
          return "$rc"
        fi
      done
    done
    sleep 20
  done
  printf 'status=failed stage=gpu_wait finished_at=%s\n' "$(date -Is)" > "$state"
  return 1
}

export -f run_task
export save_root queue_dir min_free_mib max_util_pct slots_per_gpu
export gpu_list_string

while IFS=$'\t' read -r task paradigm split; do
  echo "$task|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r task paradigm split <<< "$line"
  run_task "$task" "$paradigm" "$split" \
    >> "$queue_dir/logs/${task}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) mi_v2_artifact_eval_requeue_complete"
