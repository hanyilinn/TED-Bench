#!/usr/bin/env bash
set -u

root=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_chanz_residual_v6_20260925
date
tail -n 80 "$root/logs/queue.log" 2>/dev/null || true
echo GPU
nvidia-smi --query-gpu=index,temperature.gpu,memory.used,utilization.gpu --format=csv,noheader
echo PROCS
pgrep -af 'run_emotion_chanz_residual_v6.py|eval_emotion_chanz_residual_v6.py' || true
