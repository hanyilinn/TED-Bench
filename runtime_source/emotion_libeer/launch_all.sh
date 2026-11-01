#!/bin/bash
# Launch all 4 LibEER emotion baseline configs.
#   dep    -> sharded into 3 processes (each part is RNG-independent: splits are
#             drawn from a fresh seed-2024 python-random state every round).
#   indep  -> single big round per model.
# GPUs: 0 (lightly shared), 1 and 3 idle at launch time.
set -u
cd /data2/ylhan2026/09_Benchmark_EEGDenoise
LOGDIR=results_emotion_libeer/logs
mkdir -p "$LOGDIR"
PIDFILE=results_emotion_libeer/pids.txt
: > "$PIDFILE"

launch () {  # gpu out_name extra_args...
    local gpu=$1 name=$2; shift 2
    CUDA_VISIBLE_DEVICES=$gpu nohup python3 emotion_libeer/run_baseline.py \
        --out-name "$name" "$@" \
        > "$LOGDIR/$name.log" 2>&1 &
    echo "$name gpu$gpu pid=$!" >> "$PIDFILE"
}

# --- GCBNet subject-dependent (3 shards) ---
launch 1 GCBNet_dep_s1 --model GCBNet --paradigm dep --first 1  --last 15
launch 3 GCBNet_dep_s2 --model GCBNet --paradigm dep --first 16 --last 30
launch 0 GCBNet_dep_s3 --model GCBNet --paradigm dep --first 31 --last 45

# --- DGCNN subject-dependent (3 shards) ---
launch 1 DGCNN_dep_s1 --model DGCNN --paradigm dep --first 1  --last 15
launch 3 DGCNN_dep_s2 --model DGCNN --paradigm dep --first 16 --last 30
launch 0 DGCNN_dep_s3 --model DGCNN --paradigm dep --first 31 --last 45

# --- subject-independent (single round each) ---
launch 1 DGCNN_indep  --model DGCNN  --paradigm indep
launch 3 GCBNet_indep --model GCBNet --paradigm indep

echo "launched all; pids:"; cat "$PIDFILE"
