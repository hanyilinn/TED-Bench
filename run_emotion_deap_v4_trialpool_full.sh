#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v4_trialpool_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
RUN=$EXP/code/run_emotion_deap_v4_trialpool_dev.py
ANALYZE=$EXP/code/analyze_emotion_deap_v4_trialpool_dev.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
BASELINE=$ROOT/experiments/emotion_deap_v3_crossfit_20260926/analysis/summary.json

mkdir -p "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json"

# One deterministic three-subject queue per GPU. All 12 subjects are development data.
groups=("17 0 13" "30 21 9" "25 14 1" "16 29 5")
pids=()
for gpu in 0 1 2 3; do
  read -r -a subjects <<<"${groups[$gpu]}"
  CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --base-code "$BASE" --mix-code "$MIX" \
    --subjects "${subjects[@]}" --device cuda:0 \
    >"$EXP/logs/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
if (( status != 0 )); then
  echo "At least one GPU worker failed; inspect logs/gpu*.log" >&2
  exit 1
fi

python3 "$ANALYZE" --experiment-root "$EXP" \
  --baseline-summary "$BASELINE" >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json"
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
touch "$EXP/DEVELOPMENT_SCREEN_COMPLETE"
