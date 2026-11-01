#!/usr/bin/env bash
# Final cleanup dispatcher for run_mi_v2_artifact_eval splits that no dispatcher
# will retry (requeue + original dispatchers consume a task line on failure and
# never re-emit it). Guarantees convergence: every task is retried until its
# manifest is "complete" or MAX_ATTEMPTS is exhausted.
#
# Usage: run_mi_v2_artifact_eval_cleanup.sh <tasks.tsv> [workers]
#   tasks.tsv lines: <task>\t<paradigm>\t<split>   (split = subject id or fold index)
#
# Policy: 1 slot per GPU, dispatched only when >= MIN_FREE_MIB free on that GPU.
# Intended to run only after the main + requeue dispatchers have drained, so it
# gets full GPUs; MAX_ATTEMPTS makes it resilient to transient GPU pressure.
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

task_file="${1:?usage: run_mi_v2_artifact_eval_cleanup.sh <tasks.tsv> [workers]}"
workers="${2:-3}"
save_root="$project_root/results_mi_v2_artifact_eval"
queue_dir="$save_root/queue_cleanup"
min_free_mib="${MIN_FREE_MIB:-5500}"
max_util_pct="${MAX_UTIL_PCT:-98}"
gpu_list_string="${GPU_LIST:-2 3 1}"
slots_per_gpu="${SLOTS_PER_GPU:-1}"
max_attempts="${MAX_ATTEMPTS:-8}"
retry_sleep_s="${RETRY_SLEEP_S:-90}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
if [[ ! -f "$task_file" ]]; then echo "task file not found: $task_file" >&2; exit 2; fi

total=$(wc -l < "$task_file")
echo "$(date -Is) cleanup_start total_tasks=$total workers=$workers gpus=$gpu_list_string min_free=$min_free_mib max_attempts=$max_attempts"

run_task() {
  local task="$1" paradigm="$2" split="$3" attempt=0
  local split_name="$split"
  if [[ "$paradigm" == "zero_cal" ]]; then split_name="fold_${split}"; fi
  local manifest="$save_root/$task/$paradigm/$split_name/manifest.json"
  local state="$queue_dir/state/${task}_${paradigm}_${split_name}.state"
  local cache_arg=()
  if [[ "$task" == "openbmi_mi" && "$paradigm" == "cross_session" ]]; then
    cache_arg=(--cache-dir prepared_cache_clean_cross_session_sm20/openbmi_mi)
  fi
  while true; do
    if [[ -f "$manifest" ]] && python -c \
        'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
        "$manifest"; then
      printf 'status=complete finished_at=%s\n' "$(date -Is)" > "$state"
      return 0
    fi
    attempt=$((attempt+1))
    if (( attempt > max_attempts )); then
      printf 'status=failed attempts_exhausted=%s finished_at=%s\n' "$max_attempts" "$(date -Is)" > "$state"
      return 1
    fi
    local gpu slot rc free util found=0
    for _ in $(seq 1 360); do   # up to ~2 h of gpu_wait per attempt
      local gpu_list=($gpu_list_string)
      for gpu in "${gpu_list[@]}"; do
        free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        util=$(nvidia-smi --id="$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
        [[ -n "$free" && -n "$util" ]] || continue
        (( free >= min_free_mib && util <= max_util_pct )) || continue
        for slot in $(seq 1 "$slots_per_gpu"); do
          local lockfile="$queue_dir/gpu_${gpu}_slot_${slot}.lock"
          printf 'status=attempt_%s starting gpu=%s slot=%s at=%s\n' "$attempt" "$gpu" "$slot" "$(date -Is)" > "$state"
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
          if [[ "$rc" == "75" ]]; then continue; fi   # flock lost -> try next gpu/slot
          # real runner failure: log, back off, retry whole task
          printf 'status=attempt_%s_failed gpu=%s exit_code=%s at=%s (will retry %s more)\n' \
            "$attempt" "$gpu" "$rc" "$(date -Is)" "$((max_attempts-attempt))" > "$state"
          found=0
          break 2
        done
      done
      sleep 20
    done
    # reached after gpu_wait timeout without a launch; treat as transient, retry attempt
    printf 'status=attempt_%s_gpu_wait_timeout at=%s\n' "$attempt" "$(date -Is)" > "$state"
    sleep "$retry_sleep_s"
  done
}
export -f run_task
export save_root queue_dir min_free_mib max_util_pct slots_per_gpu gpu_list_string max_attempts retry_sleep_s

# NOTE: do not sort this file — task order in the file is dispatch priority
# (e.g. a heavy fold listed first should grab the first free GPU).
# Deduplicate only, preserving order (awk first-seen).
awk '!seen[$0]++' "$task_file" > "$task_file.tmp" && mv "$task_file.tmp" "$task_file"

while IFS=$'\t' read -r task paradigm split; do
  echo "$task|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r task paradigm split <<< "$line"
  run_task "$task" "$paradigm" "$split" \
    >> "$queue_dir/logs/${task}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) cleanup_complete"
