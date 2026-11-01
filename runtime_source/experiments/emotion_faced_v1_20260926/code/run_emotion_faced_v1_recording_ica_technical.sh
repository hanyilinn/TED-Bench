#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
test -f "$EXP/RAW32_TECHNICAL_PILOT_COMPLETE"
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 "$EXP/code/audit_emotion_faced_v1_recording_ica_technical.py" \
  --raw32-root "$EXP/cache_raw32_technical_pilot" \
  --output-root "$EXP/analysis_recording_ica_technical"
test -f "$EXP/analysis_recording_ica_technical/summary.json"
touch "$EXP/RECORDING_ICA_TECHNICAL_COMPLETE"
