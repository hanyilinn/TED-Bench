#!/usr/bin/env bash
# Sleep *replay* queue: per-epoch predictions + the denoise(clean) preservation arm.
#
# One shard = one (dataset, paradigm, split) with a results_sleep_artifact_eval_v1
# manifest that has at least a clean block (a Phase-A shard is enough for the
# preservation arm; only the noisy/denoised arms need a completed grid).
# Replays it read-only via
# scripts/sleep_replay_predictions.py into
#   results_sleep_replay_v1/{dataset}/{paradigm}/{split}/manifest.json
#
# Stages (STAGE env, whitespace list; default all):
#   edf_sw      sleepedf78 subject_wise   fold_01..fold_10
#   mass_sw     mass_ss3   subject_wise   fold_01..fold_31
#   cross_night sleepedf78 cross_night    {person}_N1|N2   (Phase-A clean ckpts
#                                          suffice -- the fidelity arm needs no grid)
#
# ARMS (default "clean clean_denoised") is forwarded to the replay script.  The
# preservation arm is noise-independent, so it runs on every shard; add
# ARMS="clean clean_denoised noisy denoised" (+ CONDS="...") to also dump grid
# predictions, which costs about another Phase B in denoiser time.
#
# Env overrides: GPU_LIST (default "1 2 3"; GPU 0 is the owner's), WORKERS,
# SLOTS_PER_GPU, MIN_FREE_MIB, MAX_UTIL_PCT, STAGE, ARMS, CONDS, and per-stage
# split restrictions EDF_SW_SPLITS / MASS_SW_SPLITS / CN_SPLITS.
#
# RAM: each worker holds the 100 Hz test set + its 256 Hz image (~1 GB) and one
# denoise batch; keep SLOTS_PER_GPU=1 and WORKERS<=3 on this 125 GB host.
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"

queue_dir="${QUEUE_DIR:-$project_root/queue_sleep_replay}"
workers="${WORKERS:-3}"
min_free_mib="${MIN_FREE_MIB:-4800}"
max_util_pct="${MAX_UTIL_PCT:-75}"
gpu_list_string="${GPU_LIST:-1 2 3}"
slots_per_gpu="${SLOTS_PER_GPU:-1}"
stages="${STAGE:-edf_sw mass_sw cross_night}"
arms="${ARMS:-clean clean_denoised}"
conditions="${CONDS:-}"
noise_request="${NOISE:-EOG EMG ECG motion}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"; }

edf_sw_splits="${EDF_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("sleepedf78")))')}"
mass_sw_splits="${MASS_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("mass_ss3")))')}"
cn_splits="${CN_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("%s_%s" % (sp["person"], sp["direction"]) for sp in s.cross_night_plan()["splits"]))')}"

for stage in $stages; do
  case "$stage" in
    edf_sw)      for split in $edf_sw_splits;  do emit sleepedf78 subject_wise "$split"; done ;;
    mass_sw)     for split in $mass_sw_splits; do emit mass_ss3   subject_wise "$split"; done ;;
    cross_night) for split in $cn_splits;      do emit sleepedf78 cross_night  "$split"; done ;;
    *) echo "unknown STAGE=$stage" >&2; exit 2 ;;
  esac
done

total=$(wc -l < "$task_file")
echo "sleep_replay total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu stages=$stages arms='$arms' noise='$noise_request'"

run_task() {
  local dataset="$1" paradigm="$2" split="$3"
  local extra_args="${EXTRA_ARGS:-}"
  local save_root="$project_root/results_sleep_replay_v1"
  local source_root="${SOURCE_ROOT:-$project_root/results_sleep_artifact_eval_v1}"
  local manifest="$save_root/$dataset/$paradigm/$split/manifest.json"
  local source_manifest="$source_root/$dataset/$paradigm/$split/manifest.json"
  local state="$queue_dir/state/${dataset}_${paradigm}_${split}.state"
  # Skip only when the replay is complete AND already covers every requested arm,
  # every requested noise type, and -- for the grid arms -- every (condition,
  # denoiser, classifier) cell the source shard stores.  Arms/noise-types alone
  # are not enough: a shard first replayed against a condition subset would record
  # the full arm list yet still be missing cells, and would be skipped forever.
  if [[ -f "$manifest" ]] && "$python" -c '
import json,sys
m=json.load(open(sys.argv[1]))
want_arms=set(sys.argv[2].split())
want_noise=set(sys.argv[3].split())
ok=(m.get("status")=="complete"
    and want_arms <= set(m.get("arms",[]))
    and want_noise <= set(m.get("noise_types",[])))
if ok and ({"noisy","denoised"} & want_arms):
    src_path=sys.argv[4]
    if not src_path or not __import__("os").path.exists(src_path):
        ok=False
    else:
        src=json.load(open(src_path))
        cells=set(m.get("cells",{}))
        want_clf=set(m.get("classifiers",[]))
        for cond,cv in src.get("conditions",{}).items():
            if "noisy" in want_arms:
                for clf in want_clf:
                    ok &= f"conditions/{cond}/noisy/{clf}" in cells
            if "denoised" in want_arms:
                for den in cv.get("denoisers",{}):
                    for clf in want_clf:
                        ok &= f"conditions/{cond}/denoisers/{den}/{clf}" in cells
raise SystemExit(0 if ok else 1)
' "$manifest" "$arms" "$noise_request" "$source_manifest"; then
    printf 'status=complete\n' > "$state"
    return 0
  fi
  for _ in $(seq 1 360); do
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
        flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" "$python" -u \
          scripts/sleep_replay_predictions.py \
          --dataset "$dataset" --paradigm "$paradigm" --split "$split" --gpu 0 \
          --arms $arms --noise-types $noise_request \
          ${conditions:+--conditions $conditions} $extra_args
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
export project_root queue_dir min_free_mib max_util_pct slots_per_gpu gpu_list_string \
       python EXTRA_ARGS arms conditions noise_request SOURCE_ROOT

while IFS=$'\t' read -r dataset paradigm split; do
  echo "$dataset|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r dataset paradigm split <<< "$line"
  run_task "$dataset" "$paradigm" "$split" \
    >> "$queue_dir/logs/${dataset}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) sleep_replay_queue_complete"
