#!/usr/bin/env bash
# Supplemental MI v2 artifact-removal queue.
#
# This queue runs the same task matrix in reverse order and occupies an
# additional fixed slot per GPU. It is intended to be launched while the main
# forward queue is already running.
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

save_root="${SAVE_ROOT:-$project_root/results_mi_v2_artifact_eval}"
queue_dir="$save_root/queue_extra"
lock_dir="$save_root/queue"
workers="${WORKERS:-3}"
min_free_mib="${MIN_FREE_MIB:-3000}"
max_util_pct="${MAX_UTIL_PCT:-98}"
gpu_list_string="${GPU_LIST:-1 2 3}"
slot="${SLOT:-3}"

mkdir -p "$queue_dir/state" "$queue_dir/logs" "$lock_dir"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() {
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"
}

for subject in $(seq -f 'S%02g' 54 -1 1); do
  emit openbmi_mi cross_session "$subject"
done
for subject in A09 A08 A07 A06 A05 A04 A03 A02 A01; do
  emit mi_bci cross_session "$subject"
done
for fold in 4 3 2 1 0; do
  emit openbmi_mi zero_cal "$fold"
done
for fold in 8 7 6 5 4 3 2 1 0; do
  emit mi_bci zero_cal "$fold"
done

total=$(wc -l < "$task_file")
echo "mi_v2_artifact_eval_extra total_tasks=$total workers=$workers gpus=$gpu_list_string slot=$slot"

manifest_status() {
  local manifest="$1"
  if [[ ! -f "$manifest" ]]; then
    echo missing
    return 0
  fi
  python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status","unknown"))' "$manifest"
}

run_task() {
  local task="$1" paradigm="$2" split="$3"
  local split_name state manifest status cache_arg=()
  local gpu free util lockfile rc
  if [[ "$paradigm" == "zero_cal" ]]; then
    split_name="fold_${split}"
  else
    split_name="$split"
  fi
  manifest="$save_root/$task/$paradigm/$split_name/manifest.json"
  state="$queue_dir/state/${task}_${paradigm}_${split_name}.state"
  status=$(manifest_status "$manifest")
  if [[ "$status" == "complete" || "$status" == "training" || "$status" == "evaluating" ]]; then
    printf 'status=skipped manifest_status=%s checked_at=%s\n' "$status" "$(date -Is)" > "$state"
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
      lockfile="$lock_dir/gpu_${gpu}_slot_${slot}.lock"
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
    sleep 20
  done
  printf 'status=failed stage=gpu_wait finished_at=%s\n' "$(date -Is)" > "$state"
  return 1
}

export -f run_task manifest_status
export save_root queue_dir lock_dir min_free_mib max_util_pct gpu_list_string slot

while IFS=$'\t' read -r task paradigm split; do
  echo "$task|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r task paradigm split <<< "$line"
  run_task "$task" "$paradigm" "$split" \
    >> "$queue_dir/logs/${task}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) mi_v2_artifact_eval_extra_queue_complete"
