#!/usr/bin/env bash
# SSVEP protocol-equivalence queue (Route B): 105 shards, window_s=1.0 only.
#
# One shard = one (task, subject) -> writes a manifest under
#   results_ssvep_artifact_eval_win1p0_protocols/{task}/cross_block/{subject}/manifest.json
# carrying the noise_augmented + denoiser_aware leaves of the subject-specific
# CNN-Former. The Phase-1 roots results_ssvep_artifact_eval_win{0p5,1p0,1p5} and
# the LOSO root results_ssvep_artifact_eval_win1p0_loso are NOT touched.
#
# Env overrides: GPU_LIST (default "0 1 2 3"), WORKERS, SLOTS_PER_GPU,
# MIN_FREE_MIB, MAX_UTIL_PCT, PY (default /usr/local/anaconda3/bin/python).
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

result_base="${RESULT_BASE:-$project_root}"
queue_dir="${QUEUE_DIR:-$project_root/queue_ssvep_protocols}"
py="${PY:-/usr/local/anaconda3/bin/python}"
workers="${WORKERS:-5}"
min_free_mib="${MIN_FREE_MIB:-5200}"
max_util_pct="${MAX_UTIL_PCT:-75}"
gpu_list_string="${GPU_LIST:-0 1 2 3}"
slots_per_gpu="${SLOTS_PER_GPU:-2}"
save_root="${SAVE_ROOT:-$result_base/results_ssvep_artifact_eval_win1p0_protocols}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() {
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"
}

for task in ssvep_bench ssvep_beta; do
  if [[ "$task" == "ssvep_bench" ]]; then max_subj=35; else max_subj=70; fi
  for i in $(seq 1 "$max_subj"); do
    subject=$(printf 'S%02d' "$i")
    emit "$task" "$subject" "1p0"
  done
done

total=$(wc -l < "$task_file")
echo "ssvep_protocols total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu"

run_task() {
  local task="$1" subject="$2" label="$3"
  local manifest="$save_root/$task/cross_block/$subject/manifest.json"
  local state="$queue_dir/state/${task}_${subject}.state"
  if [[ -f "$manifest" ]] && python -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$manifest"; then
    printf 'status=complete\n' > "$state"
    return 0
  fi
  for _ in $(seq 1 180); do
    local gpu_list=($gpu_list_string)
    for gpu in "${gpu_list[@]}"; do
      local free util lockfile
      free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      util=$(nvidia-smi --id="$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      [[ -n "$free" && -n "$util" ]] || continue
      (( free >= min_free_mib && util <= max_util_pct )) || continue
      for slot in $(seq 1 "$slots_per_gpu"); do
        lockfile="$queue_dir/gpu_${gpu}_slot_${slot}.lock"
        printf 'status=starting gpu=%s slot=%s started_at=%s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
        flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" "$py" -u run_ssvep_protocol_eval.py \
          --task "$task" --subject "$subject" --gpu 0 \
          --save-dir "$save_root"
        rc=$?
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
export result_base queue_dir min_free_mib max_util_pct slots_per_gpu gpu_list_string py save_root

while IFS=$'\t' read -r task subject label; do
  echo "$task|$subject|$label"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r task subject label <<< "$line"
  run_task "$task" "$subject" "$label" \
    >> "$queue_dir/logs/${task}_${subject}.log" 2>&1
'

echo "$(date -Is) ssvep_protocols_queue_complete"
