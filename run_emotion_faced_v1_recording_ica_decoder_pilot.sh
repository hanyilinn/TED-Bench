#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
test -f "$EXP/RECORDING_ICA_FOLDS_COMPLETE"
mkdir -p "$EXP/logs/recording_ica_decoder_pilot"
pids=()
job=0
for family in V_TS A_TS V_DC A_DC; do
  for sid in sub-000 sub-001 sub-041; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_recording_ica_decoder_pilot.py" \
      --source-root "$SOURCE" \
      --fold-cache-root "$EXP/cache_recording_ica_fold_pilot" \
      --allocation "$EXP/code/emotion_faced_v1_usable_allocation_20260926.json" \
      --output-root "$EXP/models_recording_ica_decoder_pilot" \
      --subject "$sid" --family "$family" --device cuda:0 \
      >"$EXP/logs/recording_ica_decoder_pilot/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'Recording-ICA waveform model failed; inspect per-family logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
python3 "$EXP/code/analyze_emotion_faced_v1_recording_ica_decoder_pilot.py" \
  --pilot-root "$EXP/models_recording_ica_decoder_pilot" \
  --baseline-root "$EXP/models_fixed_epoch_late32" \
  --output-root "$EXP/analysis_recording_ica_decoder_pilot"
touch "$EXP/RECORDING_ICA_DECODER_PILOT_COMPLETE"
