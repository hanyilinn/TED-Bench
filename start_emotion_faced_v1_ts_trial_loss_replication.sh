#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
nohup bash "$EXP/code/run_emotion_faced_v1_ts_trial_loss_replication.sh" \
  >"$EXP/logs/ts_trial_loss_replication_launcher.log" 2>&1 </dev/null &
echo $!
