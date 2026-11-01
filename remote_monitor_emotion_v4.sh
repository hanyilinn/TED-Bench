#!/usr/bin/env bash
set -u

root=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_feature_norm_v3_20260925
date
tail -n 80 "$root/logs_expansion/queue.log" 2>/dev/null || true
echo GPU
nvidia-smi --query-gpu=index,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader
echo PROCS
pgrep -af 'run_emotion_feature_norm_v3_expansion.py|run_artifact_split_v3.py' || true
