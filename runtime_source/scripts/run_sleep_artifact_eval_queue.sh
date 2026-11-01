#!/usr/bin/env bash
# Sleep artifact-eval queue (frozen_clean).
#
# One shard = one (dataset, paradigm, split) -> writes a resumable manifest under
#   results_sleep_artifact_eval_v1/{dataset}/{paradigm}/{split}/manifest.json
#
# Stages (STAGE env, whitespace list; default all):
#   edf_sw      sleepedf78 subject_wise   fold_01..fold_10
#   mass_sw     mass_ss3   subject_wise   fold_01..fold_31
#   cross_night sleepedf78 cross_night    {person}_N1|N2  (needs edf_sw fold ckpts
#                                          first -- DeepSleepNet warm-starts from
#                                          the leave-person-out fold checkpoint)
#
# Env overrides: GPU_LIST (default "1 2 3"; GPU 0 is reserved for the owner's
# emotion runs), WORKERS, SLOTS_PER_GPU, MIN_FREE_MIB, MAX_UTIL_PCT,
# STAGE="edf_sw mass_sw cross_night", per-stage split restrictions
# EDF_SW_SPLITS / MASS_SW_SPLITS / CN_SPLITS (space lists of split ids), and
# EXTRA_ARGS appended to every runner invocation (e.g. EXTRA_ARGS="--phase-a"
# for a clean-baseline-only pass; a later full pass resumes those shards).
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"

result_base="${RESULT_BASE:-$project_root}"
queue_dir="${QUEUE_DIR:-$result_base/queue_sleep_artifact_eval}"
workers="${WORKERS:-4}"
min_free_mib="${MIN_FREE_MIB:-4800}"
max_util_pct="${MAX_UTIL_PCT:-75}"
gpu_list_string="${GPU_LIST:-1 2 3}"
slots_per_gpu="${SLOTS_PER_GPU:-2}"
stages="${STAGE:-edf_sw mass_sw cross_night}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"; }

# Deterministic split lists come from tasks/sleep/loader_npz (single source of truth).
edf_sw_splits="${EDF_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("sleepedf78")))')}"
mass_sw_splits="${MASS_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("mass_ss3")))')}"
cn_splits="${CN_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("%s_%s" % (sp["person"], sp["direction"]) for sp in s.cross_night_plan()["splits"]))')}"

for stage in $stages; do
  case "$stage" in
    edf_sw)      for split in $edf_sw_splits;      do emit sleepedf78 subject_wise  "$split"; done ;;
    mass_sw)     for split in $mass_sw_splits;     do emit mass_ss3   subject_wise  "$split"; done ;;
    cross_night) for split in $cn_splits;          do emit sleepedf78 cross_night   "$split"; done ;;
    *) echo "unknown STAGE=$stage" >&2; exit 2 ;;
  esac
done

total=$(wc -l < "$task_file")
echo "sleep_artifact_eval total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu stages=$stages"

run_task() {
  local dataset="$1" paradigm="$2" split="$3"
  local extra_args="${EXTRA_ARGS:-}"
  local save_root="$result_base/results_sleep_artifact_eval_v1"
  local manifest="$save_root/$dataset/$paradigm/$split/manifest.json"
  local state="$queue_dir/state/${dataset}_${paradigm}_${split}.state"
  if [[ -f "$manifest" ]] && "$python" -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$manifest"; then
    printf 'status=complete\n' > "$state"
    return 0
  fi
  # Park until a card is genuinely available.  xargs never re-dispatches a task
  # that has been handed back, so the `stage=gpu_wait` failure below costs a
  # whole split permanently -- waiting is far cheaper than losing it.  Budget
  # defaults to PARK_HOURS=24 (4320 x 20 s), and the state file is rewritten
  # every 30 min so a parked worker cannot be mistaken for a hung one.  (6 h was
  # the original default; it provably loses folds under third-party contention
  # -- see the same note in run_sleep_phase2_queue.sh.)
  local park_iterations=$(( ${PARK_HOURS:-24} * 180 ))
  local parked=0
  for _ in $(seq 1 "$park_iterations"); do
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
        # --save-dir is passed explicitly, and that is load-bearing.  Without it
        # the runner falls back to its own default (results_sleep_artifact_eval_v1
        # under the CWD) while this script's done-gate reads
        # "$result_base/results_sleep_artifact_eval_v1" -- so RESULT_BASE moved
        # only the gate, not the output, and a relocated run re-read the headline
        # manifests, saw status=complete and skipped every task in seconds.
        # Found 2026-09-14 when the AttnSleep tuning pilot "completed" 6 folds in
        # 13 s with no arm manifest written.  With --save-dir pinned to the same
        # root the gate reads, the two cannot disagree; when RESULT_BASE is unset
        # the value equals the runner's default, so the chain is unaffected.
        flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" "$python" -u run_sleep_artifact_eval.py \
          --dataset "$dataset" --paradigm "$paradigm" --split "$split" --gpu 0 \
          --save-dir "$save_root" \
          $extra_args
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
    parked=$((parked + 1))
    if (( parked % 90 == 0 )); then
      printf 'status=waiting_for_gpu parked_min=%s gate=free>=%sMiB util<=%s%% updated_at=%s\n' \
        "$((parked / 3))" "$min_free_mib" "$max_util_pct" "$(date -Is)" > "$state"
    fi
    sleep 20
  done
  printf 'status=failed stage=gpu_wait waited_min=%s gate=free>=%sMiB finished_at=%s\n' \
    "$((parked / 3))" "$min_free_mib" "$(date -Is)" > "$state"
  return 1
}

export -f run_task
export result_base queue_dir min_free_mib max_util_pct slots_per_gpu gpu_list_string python EXTRA_ARGS

while IFS=$'\t' read -r dataset paradigm split; do
  echo "$dataset|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r dataset paradigm split <<< "$line"
  run_task "$dataset" "$paradigm" "$split" \
    >> "$queue_dir/logs/${dataset}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) sleep_artifact_eval_queue_complete"
