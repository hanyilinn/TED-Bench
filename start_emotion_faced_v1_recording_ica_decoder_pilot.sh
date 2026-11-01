#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
test -f "$EXP/RECORDING_ICA_FOLDS_COMPLETE"
nohup bash "$EXP/code/run_emotion_faced_v1_recording_ica_decoder_pilot.sh" \
  >"$EXP/logs/recording_ica_decoder_pilot_launcher.log" 2>&1 </dev/null &
echo "recording_ica_decoder_pilot_pid=$!"
