#!/usr/bin/env bash
set -u

root=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_chanz_simplecnn_v5_20260925
date
tail -n 60 "$root/logs/queue.log" 2>/dev/null || true
echo GPU
nvidia-smi --query-gpu=index,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader
echo PROCS
pgrep -af 'run_emotion_chanz_simplecnn_v5.py|run_artifact_split_v3.py' || true
