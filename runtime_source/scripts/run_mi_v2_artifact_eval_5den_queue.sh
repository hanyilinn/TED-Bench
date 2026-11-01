#!/usr/bin/env bash
# Full MI v2 artifact-removal queue for the SECOND denoiser batch:
#   SimpleCNN, ResCNN, CT_DCENet   (added alongside the EEGIFNet+EEGDnet sweep)
#
# Results go to a SEPARATE save root (results_mi_v2_artifact_eval_5den) so the
# identity_sha256 (which includes the denoiser list) stays self-consistent and the
# original 2-denoiser tree is left untouched. Analysis merges both roots.
#
# GPU policy: never GPU0 (user processes). Default GPUs 1 2 (free at time of writing);
# GPU3 is shared with other users' jobs and is gated out by default.
#   GPU_LIST="1 2 3" WORKERS=6 bash scripts/run_mi_v2_artifact_eval_5den_queue.sh
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

save_root="${SAVE_ROOT:-$project_root/results_mi_v2_artifact_eval_5den}"
queue_dir="$save_root/queue"
workers="${WORKERS:-8}"
min_free_mib="${MIN_FREE_MIB:-5200}"
max_util_pct="${MAX_UTIL_PCT:-75}"
gpu_list_string="${GPU_LIST:-1 2 3}"
slots_per_gpu="${SLOTS_PER_GPU:-3}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() {
  printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"
}

for fold in 0 1 2 3 4 5 6 7 8; do
  emit mi_bci zero_cal "$fold"
done
for fold in 0 1 2 3 4; do
  emit openbmi_mi zero_cal "$fold"
done
for subject in A01 A02 A03 A04 A05 A06 A07 A08 A09; do
  emit mi_bci cross_session "$subject"
done
for subject in $(seq -f 'S%02g' 1 54); do
  emit openbmi_mi cross_session "$subject"
done

# Shuffle so short BCIC tasks interleave with long OpenBMI cross-session ones,
# keeping GPUs busy instead of draining a same-length front-run of the queue.
shuf -o "$task_file" "$task_file"
total=$(wc -l < "$task_file")
echo "mi_v2_artifact_eval_5den total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu"

run_task() {
  local task="$1" paradigm="$2" split="$3"
  local split_name state manifest gpu slot free util rc lockfile cache_arg=()
  if [[ "$paradigm" == "zero_cal" ]]; then
    split_name="fold_${split}"
  else
    split_name="$split"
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
            --denoisers SimpleCNN ResCNN CT_DCENet \
            --save-dir "$save_root" "${cache_arg[@]}"
          rc=$?
        else
          flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" python -u run_mi_v2_artifact_eval.py \
            --task "$task" --paradigm cross_session --subject "$split" --gpu 0 \
            --denoisers SimpleCNN ResCNN CT_DCENet \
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

echo "$(date -Is) mi_v2_artifact_eval_5den_queue_complete"
