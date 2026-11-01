#!/usr/bin/env bash
# Chain the remaining sleep runs onto the three shared GPUs, one queued job at a
# time so the host never exceeds its safe concurrent-runner count.
#
# Queue order and why:
#   1. wait for the running Phase-2 EDF subject_wise queue to drain
#   2. Phase-1 cross_night frozen grid (150 splits, ~15 GPU.h)
#      -- cross_night currently has a clean baseline and NO denoising arm at
#      all, so it is a structural hole in the branch rather than a refinement,
#      and it is by far the cheapest GPU.h per unit of coverage.  Its DeepSleepNet
#      warm-start reads the edf_sw fold checkpoints, which are all on disk.
#   3. Phase-2 mass_ss3 subject_wise (~173 GPU.h)
#      -- protocol depth on a regime that already has frozen results, so it
#      follows rather than precedes step 2.
#
# cross_night Phase-2 is deliberately NOT chained: its frozen grid has to exist
# and be reviewed before extending it, and its cost per split is a different
# regime (one night of training data) that has not been measured yet.
#
# Usage: nohup scripts/launch_sleep_crossnight_then_mass.sh &
set -uo pipefail

project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"

log="$project_root/queue_sleep_chain/launcher.log"
mkdir -p "$project_root/queue_sleep_chain"

wait_drain() {
  # Bracket trick: pgrep runs under a `sh -c` wrapper that carries the pattern in
  # its own cmdline, so a literal pattern matches itself and never drains.
  local pattern="$1" label="$2" polls=0
  while :; do
    local running
    running=$(pgrep -fc "$pattern" || true)
    if [[ "${running:-0}" == "0" ]]; then
      echo "$(date -Is) $label drained after $polls polls" >> "$log"
      return 0
    fi
    polls=$((polls + 1))
    sleep 120
  done
}

echo "$(date -Is) chain started" >> "$log"

wait_drain "[r]un_sleep_phase2_eval.py" "phase-2 edf_sw"

echo "$(date -Is) stage 2: cross_night frozen grid (150 splits)" >> "$log"
STAGE=cross_night WORKERS=3 SLOTS_PER_GPU=1 MIN_FREE_MIB=4800 MAX_UTIL_PCT=90 \
  GPU_LIST="1 2 3" bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" \
  >> "$log" 2>&1
echo "$(date -Is) cross_night grid exited rc=$?" >> "$log"

wait_drain "[r]un_sleep_artifact_eval.py" "cross_night grid"

echo "$(date -Is) stage 3: phase-2 mass_ss3 subject_wise" >> "$log"
STAGE=mass_sw WORKERS=3 SLOTS_PER_GPU=1 MIN_FREE_MIB=4800 MAX_UTIL_PCT=90 \
  bash "$project_root/scripts/run_sleep_phase2_queue.sh" >> "$log" 2>&1
echo "$(date -Is) phase-2 mass_sw exited rc=$? -- chain done" >> "$log"
