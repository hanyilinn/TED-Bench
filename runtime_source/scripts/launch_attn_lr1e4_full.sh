#!/usr/bin/env bash
# Complete the lr=1e-4 AttnSleep arm on Sleep-EDF: the 7 folds the pilot did not run.
#
# Why, given lr=3e-4 already answered the headline question.  The 10-fold lr=3e-4
# run settled the main point (mean +5.46 pp, 10/10 folds up) but it also left the
# summary table with an apples-to-oranges MEAN row: `splits` is the union over
# arms, so the baseline MEAN (0.6287) and the lr3e-4 MEAN (0.6833) are over ten
# folds while the lr1e-4 MEAN (0.6883) is over the pilot's three.  Those two
# columns look comparable and are not -- and the delta column, which *is* paired,
# gives no hint of the asymmetry.  The three-fold arm mean is also the only
# evidence for "is 1e-3 merely too high, or is 3e-4 specifically better?", which
# decides what recipe the branch should adopt.  Seven folds at ~1152 s is ~2.2
# GPU.h on cards that are otherwise idle, and it removes a misleading cell rather
# than adding a new claim.
#
# Same arm root, same reasoning as the lr3e-4 continuation: the folds already
# there are the same experiment.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
log_dir="$project_root/queue_attn_tuning"
log="$log_dir/lr1e4_full.log"
mkdir -p "$log_dir"
logline() { echo "$(date -Is) $*" | tee -a "$log"; }

logline "completing the lr1e-4 EDF arm (7 folds: 02 03 05 06 07 09 10); free-before: $(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ' ' | paste -sd' ')"
RESULT_BASE="$project_root/tuning_attnsleep/lr1e-4" \
QUEUE_DIR="$project_root/queue_attn_tuning/lr1e-4_full" \
STAGE="edf_sw" \
EDF_SW_SPLITS="fold_02 fold_03 fold_05 fold_06 fold_07 fold_09 fold_10" \
WORKERS=2 SLOTS_PER_GPU=1 MIN_FREE_MIB=6000 MAX_UTIL_PCT=100 PARK_HOURS=24 \
GPU_LIST="2 3" \
EXTRA_ARGS="--phase-a --classifiers AttnSleep --lr-override 1e-4" \
bash "$project_root/scripts/run_sleep_artifact_eval_queue.sh" >> "$log" 2>&1
logline "arm exited rc=$?"
logline "both arms now ten folds; final table follows"
python "$project_root/scripts/attn_tuning_summary.py" --arms lr3e-4 lr1e-4 2>&1 | tee -a "$log"
logline "read the MEAN row only now that both arms cover the same ten folds; the"
logline "delta columns were always paired and are unchanged by this run."
