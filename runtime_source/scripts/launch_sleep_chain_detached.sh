#!/usr/bin/env bash
# Detached, session-independent driver for the remaining sleep-branch GPU work.
#
# Why detached: the previous chain was parented to an interactive shell tree and
# was reaped wholesale between 17:00 and 17:10 on 2026-09-11 -- all three
# runners, the queue script and the launcher died together, the three state
# files were left stuck at `status=starting` with no `status=failed` ever
# written, and there was no OOM trace in dmesg.  That signature is an external
# process-group kill, not a crash.  `setsid` makes this script a session leader
# with no controlling terminal, so it no longer dies with the shell that
# spawned it -- which is what an unattended multi-day chain requires.
#
# GPU policy: one runner per GPU, enforced by the queue's own
# `flock -n -E 75 gpu_<n>_slot_1.lock`.  The nvidia-smi memory gate is only there
# to stay off a card another user is filling, so the threshold only has to clear
# our own footprint plus whatever a third party might still grow into.
#
# MIN_FREE_MIB was 6000 and is now 8000.  The gate is an *admission* test: it
# says nothing about the card afterwards.  On 2026-09-13 00:13 GPU2 had >=6000
# MiB free, so mass_sw fold_01 was admitted; six minutes later liqinfeng
# (6670 MiB) and zjp0212 (2780 MiB) landed on the same card and our runner died
# in its first training step with `torch.cuda.OutOfMemoryError` (exit_code=1).
# 8000 covers our ~4.6 GB Phase-2 footprint with ~3.4 GB of headroom, which is
# what keeps a post-admission arrival from OOM-killing either side.  Note the
# consequence on 10 GB cards: a card with a 2.5-3 GB tenant is excluded, so an
# otherwise-idle GPU1 does not get used until the tenant leaves.
#
# MAX_UTIL_PCT is deliberately 100 (i.e. off).  A util ceiling cannot tell our
# own runner from someone else's job, and our runner pins its card at 95-99%,
# so any ceiling below that permanently disqualifies every card we are already
# using -- the gate then has no card to hand out even though the flock would
# have serialised correctly.  Worse, `run_task` parks until its budget runs out
# and then writes `status=failed stage=gpu_wait`, handing the task back to xargs
# -- which never re-dispatches it.  Concurrency is capped by the flock, not util.
#
# WORKERS must equal the number of cards the gate can actually hand out.  With
# more workers than usable cards the surplus ones can only park and time out;
# with exactly as many, every worker takes a slot the moment it asks and the
# park budget is never spent.  3 is the value for the usual case (GPU0/1/3, with
# GPU2 held by zjp0212), but the machine changes underneath us -- on 2026-09-13
# it was liqinfeng + zjp0212 filling 0/1/3, which left GPU2 as the only card that
# passed the gate and serialised three workers onto one card, and fold_13 burned
# the whole 6 h budget that way before being handed back and lost (re-queued by
# hand the next day).  PARK_HOURS=24 below is the response: a fold that waits a
# day is still recoverable, a fold handed back is gone.
#
# Host memory: a Phase-2 fold measured ~4.6 GB RSS (4 concurrent = ~19 GB); the
# frozen-grid decode path is the heavy one at ~12 GB per runner.  Both are well
# clear of the 6-concurrent run that OOM-killed the host.
#
# Stage 2b (cross_night Phase 2) was added 2026-09-14.  cross_night is the last
# regime whose three-protocol grid was incomplete: its Phase-1 shards are
# clean-only, so Phase 2 could not extend them until the frozen grid landed
# (stage 2, 2026-09-13 00:13).  It is inside the chain rather than launched by
# hand so that the watchdog -- which reads the manifests and relaunches THIS
# script -- restarts the identical command if the run dies.  A by-hand queue and
# a watchdog-relaunched one would otherwise diverge.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
log="$project_root/queue_sleep_chain/chain2.log"
mkdir -p "$project_root/queue_sleep_chain"

logline() { echo "$(date -Is) $*" >> "$log"; }

wait_drain() {
  # Bracket trick: the pgrep wrapper carries the pattern in its own cmdline, so
  # a literal pattern would match itself and the loop would never drain.
  local pattern="$1" label="$2" polls=0 running
  while :; do
    running=$(pgrep -fc "$pattern" || true)
    if [[ "${running:-0}" == "0" ]]; then
      logline "$label drained after $polls polls"
      return 0
    fi
    polls=$((polls + 1))
    sleep 120
  done
}

export WORKERS=3 SLOTS_PER_GPU=1 MIN_FREE_MIB=8000 MAX_UTIL_PCT=100 PARK_HOURS=24
# GPU0 belongs to the owner's DGCNN/GCBNet emotion work and is not ours to take.
# This list used to include it ("0 1 2 3"), and the only thing that actually kept
# us off GPU0 was the free>=8000MiB gate -- which holds while the owner's job is
# resident and stops holding the moment it finishes.  The queue scripts' own
# default is "1 2 3" and their comments already say GPU0 is the owner's; this line
# now agrees with them instead of relying on a coincidence of occupancy.
export GPU_LIST="1 2 3"

logline "chain2 started (pid $$) -- detached, 3 workers, gate: free>=8000MiB, park budget ${PARK_HOURS}h (1 runner/GPU via flock)"

logline "stage 1: phase-2 edf_sw (10 folds; resumes folds 01-03 from ckpt)"
STAGE=edf_sw bash "$project_root/scripts/run_sleep_phase2_queue.sh" >> "$log" 2>&1
logline "stage 1 exited rc=$?"

wait_drain "[r]un_sleep_phase2_eval.py" "phase-2 edf_sw"

logline "stage 2: cross_night frozen grid (150 splits; resumes from Phase-A ckpt)"
STAGE=cross_night bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" >> "$log" 2>&1
logline "stage 2 exited rc=$?"

wait_drain "[r]un_sleep_artifact_eval.py" "cross_night grid"

logline "stage 2b: phase-2 cross_night (150 splits; warm-starts from the subject_wise fold ckpt)"
STAGE=cross_night bash "$project_root/scripts/run_sleep_phase2_queue.sh" >> "$log" 2>&1
logline "stage 2b exited rc=$?"

wait_drain "[r]un_sleep_phase2_eval.py" "phase-2 cross_night"

logline "stage 3: phase-2 mass_sw (31 folds)"
STAGE=mass_sw bash "$project_root/scripts/run_sleep_phase2_queue.sh" >> "$log" 2>&1
logline "stage 3 exited rc=$? -- chain2 done"
