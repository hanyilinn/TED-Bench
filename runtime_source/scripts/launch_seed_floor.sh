#!/usr/bin/env bash
# Seed noise floor for the sleep branch's headline claims.
#
# Why this exists.  Every number published so far comes from one training seed
# (42).  The headline is a difference-of-conditions claim -- "the sign of the
# denoising effect is set by the decoder" -- and several cells are already
# described as not significant (denoiser_aware at +5 dB on MASS is +0.69 pp ns).
# "Not significant" cannot be distinguished from "smaller than training noise"
# without an across-seed standard deviation, and a +6 pp effect cannot be
# distinguished from a lucky draw.  This measures that floor.
#
# Scope, stated precisely because it is easy to overclaim:
#   * `--model-seed` feeds `_stable_seed(split_seed, name, "frozen", "none",
#     model_seed)` -- the classifier's training seed.  The noise realisation is
#     built from `split_seed` (a function of dataset/paradigm/split, plus a
#     fixed injector seed of 43) and does NOT see model_seed, so re-running with
#     a new seed redraws the model and not the noise.  That is the right scope:
#     re-running the same protocol does not redraw the noise either.
#   * seed 42 is NOT re-run -- it is the headline manifest, and the summary
#     script re-derives its family-mean recovery from those manifests so a
#     definition mismatch shows up as a script bug.
#
# Breadth, chosen from measured cost rather than from a round number: one fold
# per regime (EDF fold_01, MASS fold_01), three new seeds (43/44/45), two
# conditioning cells (ECG_0.0dB, the branch's one positive exception, and
# EOG_0.0dB, its worst), both classifiers.  A seed costs ~2.5 GPU.h (EDF fold
# dominates: 19 min AttnSleep + 50 min DeepSleepNet training, plus a 2-condition
# grid), so ~7.5 GPU.h at 2 workers, ~5 h of wall clock.  One fold per regime is
# enough to size an order-of-magnitude floor; a second fold only if the spread
# turns out to be large enough to make the point estimates unsafe.
#
# It waits for the AttnSleep pilot to finish first so that no card ends up with
# three runners.  GPU2/GPU3 carry one cross_night Phase-2 runner each, which the
# measurements in launch_attn_tuning_pilot.sh show is ~1.7 GB of a 10 GB card.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"
log_dir="$project_root/queue_seed_floor"
log="$log_dir/launch.log"
mkdir -p "$log_dir"

logline() { echo "$(date -Is) $*" | tee -a "$log"; }

logline "seed floor armed; waiting for the AttnSleep pilot to finish"
# The wait is on *process liveness*, and deliberately not on the "pilot done"
# marker in pilot.log.  That marker is not trustworthy: the first pilot
# invocation (the save-dir-broken one) wrote "pilot done" at 10:51:56 after
# "completing" six folds in 13 s with no manifests, and the marker is never
# rewritten or cleared, so grepping it starts this script the moment the log
# file is touched -- with the real pilot still training and a third runner
# landing on cards 2/3.  The launcher process is what sequences the two arms, so
# its exit is the signal that the pilot is genuinely finished.
polls=0
while :; do
  # Bracket trick keeps these patterns from matching this script's own cmdline.
  launcher_alive=$(pgrep -f "[l]aunch_attn_tuning_pilot" >/dev/null 2>&1 && echo yes || echo no)
  runner_alive=$(pgrep -f "[l]r-override" >/dev/null 2>&1 && echo yes || echo no)
  if [[ "$launcher_alive" == "no" && "$runner_alive" == "no" ]]; then
    logline "pilot finished after $polls polls (launcher gone, no --lr-override runner)"
    break
  fi
  polls=$((polls + 1))
  sleep 120
done
if ! "$python" "$project_root/scripts/attn_tuning_summary.py" --arms lr3e-4 lr1e-4 2>/dev/null \
     | grep -q "MEAN"; then
  logline "WARNING: pilot left no summarisable arm manifests -- read queue_attn_tuning/pilot.log before trusting the seed floor's clean baselines"
fi

run_seed() {
  local seed="$1"
  logline "seed $seed: clean re-train + ECG_0.0dB / EOG_0.0dB grid on both folds"
  # RESULT_BASE relocates BOTH the done-gate and (since 2026-09-14) the runner's
  # --save-dir, which the queue now passes explicitly; the two cannot disagree.
  local arm_dir="$project_root/seed_floor/seed_$seed"
  local qdir="$project_root/queue_seed_floor/seed_$seed"
  mkdir -p "$qdir"
  RESULT_BASE="$arm_dir" QUEUE_DIR="$qdir" \
  STAGE="edf_sw mass_sw" \
  EDF_SW_SPLITS="fold_01" \
  MASS_SW_SPLITS="fold_01" \
  WORKERS=2 SLOTS_PER_GPU=1 MIN_FREE_MIB=6000 MAX_UTIL_PCT=100 PARK_HOURS=24 \
  GPU_LIST="2 3" \
  EXTRA_ARGS="--model-seed $seed --noise-types ECG EOG --snr-levels 0.0" \
  bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" >> "$log" 2>&1
  logline "seed $seed exited rc=$?"
}

for seed in 43 44 45; do
  run_seed "$seed"
done

logline "all seeds done; floor summary follows"
"$python" "$project_root/scripts/seed_floor_summary.py" 2>&1 | tee -a "$log"
logline "seed floor complete -- claims whose |effect| is under ~2x the SD must be"
logline "re-worded as within-noise, and the rest can be stated as effects."
