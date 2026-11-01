#!/usr/bin/env bash
set -euo pipefail
EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_faced_v1_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
test -f "$EXP/LOWCUT_TECHNICAL_PILOT_COMPLETE"
mkdir -p "$EXP/models_lowcut_pilot" "$EXP/logs/lowcut_decoder_pilot"
pids=()
job=0
for family in V_TS A_TS V_DC A_DC; do
  for sid in sub-000 sub-001 sub-041; do
    gpu=$((job % 4))
    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CUDA_VISIBLE_DEVICES=$gpu python3 \
      "$EXP/code/run_emotion_faced_v1_fixed_epoch_dev.py" \
      --source-root "$SOURCE" \
      --cache-root "$EXP/cache_lowcut_pilot" \
      --variant-root "$EXP/variants_pilot" \
      --development-allocation "$EXP/code/emotion_faced_v1_usable_allocation_20260926.json" \
      --output-root "$EXP/models_lowcut_pilot" \
      --subject "$sid" --family "$family" --arm clean --device cuda:0 \
      >"$EXP/logs/lowcut_decoder_pilot/${family}_${sid}.log" 2>&1 &
    pids+=("$!")
    job=$((job + 1))
    if (( ${#pids[@]} == 4 )); then
      status=0
      for pid in "${pids[@]}"; do wait "$pid" || status=1; done
      if (( status != 0 )); then
        echo 'Low-cut decoder batch failed; inspect per-subject logs' >&2
        exit 1
      fi
      pids=()
    fi
  done
done
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$EXP/code/analyze_emotion_faced_v1_lowcut_decoder_pilot.py" \
  --cache-root "$EXP/cache_lowcut_pilot" \
  --model-root "$EXP/models_lowcut_pilot" \
  --corrected-screen "$EXP/analysis_filter_first_clean_screen/summary.json" \
  --output-root "$EXP/analysis_lowcut_decoder_pilot"
touch "$EXP/LOWCUT_DECODER_PILOT_COMPLETE"
