#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v6_a_ts_ensemble_dev_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
V2=$ROOT/experiments/emotion_deap_v2_20260926
GATE=$ROOT/experiments/emotion_deap_v2_method_gate_20260926
RUN=$EXP/code/run_emotion_deap_v6_a_ts_ensemble_dev.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py

mkdir -p "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json"

groups=("0 14 16" "30 1 5" "9 13 17" "21 25 29")
pids=()
for gpu in 0 1 2 3; do
  read -r -a subjects <<<"${groups[$gpu]}"
  CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" --stage run \
    --source-root "$SOURCE" --experiment-root "$EXP" \
    --v2-root "$V2" --gate-root "$GATE" \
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

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --v2-root "$V2" --gate-root "$GATE" \
  --base-code "$BASE" --mix-code "$MIX" >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json"
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
touch "$EXP/DEVELOPMENT_SCREEN_COMPLETE"
