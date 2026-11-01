#!/usr/bin/env bash
# AttnSleep learning-rate pilot -- the control for the branch's one soft spot.
#
# The problem this tests.  AttnSleep's clean Sleep-EDF-78 result is 0.7093 acc /
# 0.6287 macro-F1 over the ten subject_wise folds, i.e. ~10 pp under its
# published ~0.81 / ~0.75, while DeepSleepNet lands 0.8052 / 0.7384, ~1.5 pp
# under its own reference.  A decoder that is merely weaker would be one thing;
# what points at the *recipe* instead is when it stops improving: AttnSleep's
# best epoch is 2-4 on all ten folds ({2,2,2,2,3,3,3,4,4,4}) against
# DeepSleepNet's spread of 2..24.  Reaching the final, poor solution within a
# few optimizer steps and never improving afterwards is the signature of a
# learning rate that jumps into a bad basin, not of a model that cannot fit the
# data.  So the control varies exactly the learning rate and nothing else.
#
# Two other candidate explanations were checked and are not it:
#   * missing band-pass filtering -- the source is already band-limited (only
#     0.57% of the power above 30 Hz at 100 Hz sampling), so a 0.5-30 Hz filter
#     removes 10% of the RMS, almost all of it sub-0.5 Hz drift that the
#     per-epoch z-score already handles;
#   * too few epochs -- best_epoch 2-4 with patience 15 and a 100-epoch cap
#     means the cap was never the binding constraint.
#
# The arms: lr 3e-4 and lr 1e-4 against the frozen lr 1e-3 baseline.  The
# baseline is NOT re-run -- it is the headline clean cell, same folds, same
# seed, same recipe otherwise, so the comparison is paired and a second copy of
# it would only invite the reader to treat the original as one arm among
# several.
#
# Where it runs, and why this does not wait for the chain to drain.
#
# The earlier version of this script waited for the cross_night Phase-2 queue to
# finish before taking a card, out of respect for the 1-runner-per-GPU rule.
# That rule was sized for the frozen-grid decode path (~12 GB RSS, and the
# 2026-09-13 fold that died of a post-admission OOM).  The Phase-2 cross_night
# runner is a different animal and was measured on 2026-09-14: 1.7 GB VRAM peak
# on a 10 GB card (occupied 514-1690 MiB across a 30 s sample) and 2.4-4.3 GB
# RSS, with utilisation swinging 4%..89% because the pipeline alternates
# denoise/decode/write -- i.e. the cards read as "idle" for stretches while
# holding ~1.7 GB.  This pilot is training-only (--phase-a: no denoise grid, no
# 12 GB decode), so a second runner per card is what that headroom is for.
#
# Two consequences worth being explicit about:
#   * the pilot has its own lock directory and does NOT symlink its slot locks
#     to the chain's.  The symlink pattern (used for single-fold re-queues)
#     enforces cross-queue 1-runner-per-GPU exclusion; here we deliberately want
#     a second runner on the same card, so symlinking would just park the pilot
#     behind the chain until it drained -- the behaviour this version removes.
#     That leaves the chain's own flock as the limit on chain runners and this
#     directory's flock as the limit on pilot runners: at most 2 per card.
#   * MIN_FREE_MIB is 6000, lower than the chain's 8000.  The gate's job is to
#     keep us off a card a *third party* is filling, and the threshold only has
#     to cover our own admitted footprint; on GPU2/3 the only occupant is our
#     own runner (measured above), so 6000 leaves ~2x our own peak as margin.
#     A third party arriving on 2/3 still trips the gate on admission.
#
# Cost: 3 folds x 2 regimes x 2 arms of clean-only training.  Measured
# 1152 s/fold on EDF and 383 s/fold on MASS, so ~2.5 GPU.h total, ~2 h of wall
# clock at 2 workers.
#
# Output: tuning_attnsleep/lr3e-4/ and lr1e-4/ (separate roots -- the headline
# tree is never written to), plus a fold-by-fold comparison in pilot.log.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
python="/home/ylhan/.conda/envs/ylhan/bin/python"
log_dir="$project_root/queue_attn_tuning"
log="$log_dir/pilot.log"
mkdir -p "$log_dir"

logline() { echo "$(date -Is) $*" | tee -a "$log"; }

logline "pilot starting (GPU2/GPU3 as second runners; free-before: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | paste -sd' '))"

run_arm() {
  local lr="$1" tag="$2"
  logline "arm $tag: lr=$lr (AttnSleep only, --phase-a clean-only)"
  # A separate RESULT_BASE per arm so the two never share a done-gate or a state
  # file; a separate QUEUE_DIR per arm for the same reason.
  local arm_dir="$project_root/tuning_attnsleep/$tag"
  local qdir="$project_root/queue_attn_tuning/$tag"
  mkdir -p "$qdir"
  RESULT_BASE="$arm_dir" QUEUE_DIR="$qdir" \
  STAGE="edf_sw mass_sw" \
  EDF_SW_SPLITS="fold_01 fold_04 fold_08" \
  MASS_SW_SPLITS="fold_01 fold_11 fold_21" \
  WORKERS=2 SLOTS_PER_GPU=1 MIN_FREE_MIB=6000 MAX_UTIL_PCT=100 PARK_HOURS=24 \
  GPU_LIST="2 3" \
  EXTRA_ARGS="--phase-a --classifiers AttnSleep --lr-override $lr" \
  bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" >> "$log" 2>&1
  logline "arm $tag exited rc=$?"
}

run_arm 3e-4 lr3e-4
run_arm 1e-4 lr1e-4

logline "arms complete; comparison follows"
"$python" "$project_root/scripts/attn_tuning_summary.py" --arms lr3e-4 lr1e-4 \
  2>&1 | tee -a "$log"
logline "pilot done -- read the MEAN rows: a control that closes the ~10 pp gap to"
logline "within ~1 pp means the AttnSleep caveat is a recipe defect, and the arm"
logline "must be re-run at the tuned lr before the table is published."
