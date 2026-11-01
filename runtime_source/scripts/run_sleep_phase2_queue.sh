#!/usr/bin/env bash
# Sleep Phase-2 queue (noise_augmented + denoiser_aware).
#
# One shard = one (dataset, paradigm, split) -> appends Phase-2 training records
# and protocol cells to the *same* manifest run_sleep_artifact_eval.py wrote:
#   results_sleep_artifact_eval_v1/{dataset}/{paradigm}/{split}/manifest.json
#
# A shard is only eligible when its frozen_clean grid is complete (status
# complete) -- run run_sleep_artifact_eval_queue.sh for the stage first.
#
# Stages (STAGE env, whitespace list; default edf_sw mass_sw cross_night):
#   edf_sw     sleepedf78 subject_wise  fold_01..fold_10
#   mass_sw    mass_ss3   subject_wise  fold_01..fold_31
#   cross_night sleepedf78 cross_night  {person}_N1 / _N2 (150 splits)
#
# cross_night used to be absent because its Phase-1 shards were clean-only, so
# the frozen grid had to be laid down first.  That grid finished 2026-09-13
# 00:13 (chain stage 2, 150/150), so the stage is eligible now and is included
# by default: complete shards are skipped anyway, which keeps a relaunch
# self-healing rather than silently one-regime-short.
#
# cross_night shards warm-start from the person's subject_wise fold
# checkpoint, so the edf_sw stage must have run for that fold (it has).  A
# cross_night finetune is ~15 s against a single night's data, so the cost here
# is the denoise+decode grid, not the training: measured 1m24s for
# 1 condition x 2 denoisers x 2 classifiers (6 trainings) in the 2026-09-14
# smoke, i.e. ~15-18 min for the full 12 conditions x 5 denoisers, ~14 h wall
# for all 150 splits on 3 GPUs.
#
# Env overrides: GPU_LIST (default "1 2 3"; GPU 0 belongs to the owner),
# WORKERS, SLOTS_PER_GPU, MIN_FREE_MIB, MAX_UTIL_PCT, STAGE, RESULT_BASE,
# EDF_SW_SPLITS / MASS_SW_SPLITS, and EXTRA_ARGS appended to every invocation.
#
# Cost: ~12 training passes per split (1 aug + 5 DA per classifier) on top of
# the training-set denoising, so an EDF subject_wise fold is ~7-8 GPU.h and a
# MASS fold ~2.5 GPU.h.  Start with STAGE=edf_sw.
set -uo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"

result_base="${RESULT_BASE:-$project_root}"
queue_dir="${QUEUE_DIR:-$result_base/queue_sleep_phase2}"
workers="${WORKERS:-4}"
min_free_mib="${MIN_FREE_MIB:-4800}"
max_util_pct="${MAX_UTIL_PCT:-90}"
gpu_list_string="${GPU_LIST:-1 2 3}"
slots_per_gpu="${SLOTS_PER_GPU:-1}"
stages="${STAGE:-edf_sw mass_sw cross_night}"
protocols="${PROTOCOLS:-noise_augmented denoiser_aware}"
denoisers="${DENOISERS:-EEGIFNet EEGDnet SimpleCNN ResCNN CT_DCENet}"
classifiers="${CLASSIFIERS:-DeepSleepNet AttnSleep}"

mkdir -p "$queue_dir/state" "$queue_dir/logs"
task_file="$queue_dir/tasks.tsv"
: > "$task_file"

emit() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$task_file"; }

edf_sw_splits="${EDF_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("sleepedf78")))')}"
mass_sw_splits="${MASS_SW_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("fold_%02d" % e["fold"] for e in s.subject_wise_folds("mass_ss3")))')}"
cross_night_splits="${CROSS_NIGHT_SPLITS:-$($python -c 'from tasks.sleep import loader_npz as s; print(" ".join("%d_%s" % (e["person"], e["direction"]) for e in s.cross_night_plan()["splits"]))')}"

for stage in $stages; do
  case "$stage" in
    edf_sw)     for split in $edf_sw_splits;     do emit sleepedf78 subject_wise  "$split"; done ;;
    mass_sw)    for split in $mass_sw_splits;    do emit mass_ss3   subject_wise  "$split"; done ;;
    cross_night) for split in $cross_night_splits; do emit sleepedf78 cross_night "$split"; done ;;
    *) echo "unknown STAGE=$stage" >&2; exit 2 ;;
  esac
done

total=$(wc -l < "$task_file")
echo "sleep_phase2 total_tasks=$total workers=$workers gpus=$gpu_list_string slots_per_gpu=$slots_per_gpu stages=$stages protocols=$protocols"

# A shard is done when the frozen grid is complete AND every requested
# (protocol, denoiser, classifier) cell is already stored.  Mirrors
# _phase2_covers/_clean_covers in run_sleep_phase2_eval.py.
phase2_done() {
  "$python" -c '
import json, sys
manifest_path, protocols, denoisers, classifiers = sys.argv[1:5]
protocols = protocols.split()
denoisers = denoisers.split()
classifiers = classifiers.split()
try:
    m = json.load(open(manifest_path))
except Exception:
    raise SystemExit(1)
if m.get("status") != "complete" or m.get("phase2_status") != "complete":
    raise SystemExit(1)
identity = m.get("phase2_identity") or {}
if not set(protocols) <= set(identity.get("protocols", [])):
    raise SystemExit(1)
if not set(denoisers) <= set(identity.get("denoisers", [])):
    raise SystemExit(1)
if not set(classifiers) <= set(identity.get("classifiers", [])):
    raise SystemExit(1)
for clf in classifiers:
    clean = (m.get("clean") or {}).get(clf) or {}
    if "noise_augmented" in protocols and clean.get("noise_augmented") is None:
        raise SystemExit(1)
    if "denoiser_aware" in protocols:
        for den in denoisers:
            if (clean.get("denoiser_aware") or {}).get(den) is None:
                raise SystemExit(1)
for cond in (m.get("conditions") or {}).values():
    for clf in classifiers:
        if "noise_augmented" in protocols:
            if (cond.get("noisy") or {}).get(clf, {}).get("noise_augmented") is None:
                raise SystemExit(1)
    for den in denoisers:
        entry = (cond.get("denoisers") or {}).get(den) or {}
        for clf in classifiers:
            cells = (entry.get("classifiers") or {}).get(clf) or {}
            if "noise_augmented" in protocols and cells.get("noise_augmented") is None:
                raise SystemExit(1)
            if "denoiser_aware" in protocols and cells.get("denoiser_aware") is None:
                raise SystemExit(1)
raise SystemExit(0)
' "$manifest" "$protocols" "$denoisers" "$classifiers" 2>/dev/null
}

run_task() {
  local dataset="$1" paradigm="$2" split="$3"
  local extra_args="${EXTRA_ARGS:-}"
  local save_root="$result_base/results_sleep_artifact_eval_v1"
  local manifest="$save_root/$dataset/$paradigm/$split/manifest.json"
  local state="$queue_dir/state/${dataset}_${paradigm}_${split}.state"

  if [[ ! -f "$manifest" ]]; then
    printf 'status=blocked reason=no_frozen_manifest\n' > "$state"
    return 0
  fi
  if phase2_done "$manifest"; then
    printf 'status=complete (already)\n' > "$state"
    return 0
  fi
  if ! "$python" -c \
      'import json,sys; raise SystemExit(0 if json.load(open(sys.argv[1])).get("status")=="complete" else 1)' \
      "$manifest"; then
    printf 'status=blocked reason=frozen_grid_incomplete\n' > "$state"
    return 0
  fi

  # Park until a card is genuinely available.  xargs never re-dispatches a task
  # that has been handed back, so the `stage=gpu_wait` failure below costs a
  # whole fold permanently -- waiting is far cheaper than losing it.  Budget
  # defaults to PARK_HOURS=24 (4320 x 20 s), and the state file is rewritten
  # every 30 min so a parked worker cannot be mistaken for a hung one.
  #
  # 6 h was the original default and it was not enough: on 2026-09-14 mass_sw
  # fold_13 parked from 12:43 to 18:49 on the one card the gate would hand out
  # (a third party held the other three), spent exactly the 360 min budget, and
  # was handed back to xargs and lost; it had to be re-queued by hand.  A day is
  # the right order of magnitude for "wait for the machine to free up".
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
        # --save-dir is passed explicitly, and that is load-bearing: without it the
        # runner falls back to its own default (results_sleep_artifact_eval_v1
        # under the CWD) while this script's done-gate reads
        # "$result_base/results_sleep_artifact_eval_v1" -- so RESULT_BASE moved
        # only the gate, not the output.  Found on the artifact queue on
        # 2026-09-14 (a relocated AttnSleep arm "completed" 6 folds in 13 s having
        # read the headline manifests) and fixed here on the same day, once the
        # chain had exited -- editing a running script is unsafe, because bash
        # re-reads it by byte offset.  With both pinned to the same root, the gate
        # and the output cannot disagree; when RESULT_BASE is unset the value
        # equals the runner's default, so the chain is unaffected.
        flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" "$python" -u run_sleep_phase2_eval.py \
          --dataset "$dataset" --paradigm "$paradigm" --split "$split" --gpu 0 \
          --save-dir "$save_root" \
          --protocols $protocols --denoisers $denoisers --classifiers $classifiers \
          $extra_args
        rc=$?
        if [[ "$rc" == "0" ]]; then
          if phase2_done "$manifest"; then
            printf 'status=complete gpu=%s slot=%s finished_at=%s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
            return 0
          fi
          printf 'status=failed reason=incomplete_after_exit0 gpu=%s slot=%s finished_at=%s\n' \
            "$gpu" "$slot" "$(date -Is)" > "$state"
          return 1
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

export -f run_task phase2_done
export result_base queue_dir min_free_mib max_util_pct slots_per_gpu gpu_list_string
export python EXTRA_ARGS protocols denoisers classifiers

while IFS=$'\t' read -r dataset paradigm split; do
  echo "$dataset|$paradigm|$split"
done < "$task_file" | xargs -P "$workers" -n 1 -I{} bash -c '
  line="{}"
  IFS="|" read -r dataset paradigm split <<< "$line"
  run_task "$dataset" "$paradigm" "$split" \
    >> "$queue_dir/logs/${dataset}_${paradigm}_${split}.log" 2>&1
'

echo "$(date -Is) sleep_phase2_queue_complete"
