#!/usr/bin/env bash
# Complete the lr=3e-4 AttnSleep arm on Sleep-EDF: the 7 folds the pilot did not run.
#
# Why this and not the full 10.  The pilot ran folds 01/04/08 into
# tuning_attnsleep/lr3e-4 and produced a +5.00 pp mean gain whose honesty is
# compromised by fold_08: that fold's baseline is 0.5115 against ~0.72 for the
# other two, so a single fold contributes +9.37 pp of the +5.00 and the mean
# collapses to +2.82 pp without it.  Three folds cannot tell a real ~3 pp recipe
# effect from one anomalous fold, and the whole point of the arm is to decide
# whether the lr=1e-3 default is a recipe defect -- a decision that would cost
# ~80 GPU.h (a full AttnSleep re-run across every condition cell) if answered
# "yes".  Seven more folds, at ~1152 s each, buys that decision for ~2.2 GPU.h.
#
# Same arm root as the pilot on purpose.  The folds already there are the same
# experiment -- same recipe, same seed, same code path -- so writing the new
# folds alongside them makes `tuning_attnsleep/lr3e-4` a complete 10-fold EDF arm
# and lets attn_tuning_summary.py print all ten in one table.  A fresh root would
# re-run the pilot's three folds for nothing and split one experiment across two
# directories.  (The queue's done-gate will not skip them anyway: --phase-a
# leaves status=evaluating, not complete, by design, so a re-run would retrain.)
#
# Runs alongside the chain rather than waiting for it.  Measured on 2026-09-14:
# the cross_night Phase-2 runner holds ~520 MiB of a 10 GB card and leaves GPU2
# idle 75% of the time (utilisation samples 2..89%, mean under 25%), so a second
# runner per card costs almost nothing.  This arm is --phase-a: training only, no
# denoise grid, no 12 GB decode.  Its own QUEUE_DIR means its own flock, i.e. at
# most one chain runner + one tuning runner per card; the slot locks are NOT
# symlinked to the chain's, because symlinking would park this behind the chain
# until it drained -- the behaviour this deliberately avoids.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
log_dir="$project_root/queue_attn_tuning"
log="$log_dir/lr3e4_full.log"
mkdir -p "$log_dir"
logline() { echo "$(date -Is) $*" | tee -a "$log"; }

logline "completing the lr3e-4 EDF arm (7 folds: 02 03 05 06 07 09 10); free-before: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ')"
RESULT_BASE="$project_root/tuning_attnsleep/lr3e-4" \
QUEUE_DIR="$project_root/queue_attn_tuning/lr3e-4_full" \
STAGE="edf_sw" \
EDF_SW_SPLITS="fold_02 fold_03 fold_05 fold_06 fold_07 fold_09 fold_10" \
WORKERS=2 SLOTS_PER_GPU=1 MIN_FREE_MIB=6000 MAX_UTIL_PCT=100 PARK_HOURS=24 \
GPU_LIST="2 3" \
EXTRA_ARGS="--phase-a --classifiers AttnSleep --lr-override 3e-4" \
bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" >> "$log" 2>&1
logline "arm exited rc=$?"
logline "10-fold EDF table follows"
python "$project_root/scripts/attn_tuning_summary.py" --arms lr3e-4 lr1e-4 2>&1 | tee -a "$log"
logline "read it as: a stable ~3 pp across all ten folds means the lr default is a"
logline "real recipe defect worth re-running the arm for; a mean still carried by"
logline "fold_08 means the caveat stays and no 80 GPU.h re-run is justified."
