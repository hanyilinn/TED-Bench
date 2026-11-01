#!/usr/bin/env bash
set -euo pipefail
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
DEN=$ROOT/experiments/emotion_deap_v3_confirmation_20260926/checkpoints
ALPHA=$ROOT/experiments/emotion_deap_v3_crossfit_20260926/analysis/summary.json
mkdir -p "$EXP/logs/noise_pilot_grid"
subjects=(sub-000 sub-001 sub-041)
noises=(EOG EMG ECG motion)
snrs=(-5 0 5)
pids=()
job=0
for sid in "${subjects[@]}"; do
  for noise in "${noises[@]}"; do
    for snr in "${snrs[@]}"; do
      target=$EXP/analysis_pilot_noise_probe/${sid}_${noise}_${snr}.json
      if [[ -s "$target" ]]; then continue; fi
      gpu=$((job % 4))
      PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=$gpu python3 \
        "$EXP/code/run_emotion_faced_v1_noise_probe.py" \
        --benchmark-root "$ROOT" --source-root "$SOURCE" \
        --cache-root "$EXP/cache_pilot_canonical" \
        --model-root "$EXP/models_pilot_fold0" \
        --denoiser-root "$DEN" --deap-alpha-summary "$ALPHA" \
        --output-root "$EXP/analysis_pilot_noise_probe" \
        --subject "$sid" --noise "$noise" --snr "$snr" --device cuda:0 \
        >"$EXP/logs/noise_pilot_grid/${sid}_${noise}_${snr}.log" 2>&1 &
      pids+=("$!")
      job=$((job+1))
      if (( ${#pids[@]} == 4 )); then
        status=0
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        if (( status != 0 )); then exit 1; fi
        pids=()
      fi
    done
  done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi
touch "$EXP/DEVELOPMENT_NOISE_PILOT_GRID_COMPLETE"
