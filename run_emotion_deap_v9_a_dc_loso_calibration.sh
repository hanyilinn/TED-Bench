#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP=$ROOT/experiments/emotion_deap_v9_a_dc_loso_calibration_20260927
MODEL=$ROOT/experiments/emotion_deap_v2_method_gate_20260926
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode
BASE=$ROOT/experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py
MIX=$ROOT/experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py
GATE=$MODEL/code/run_emotion_deap_v2_method_gate.py
RUN=$EXP/code/run_emotion_deap_v9_a_dc_loso_calibration.py
AUDIT=$ROOT/experiments/emotion_deap_v1_20260926/code/audit_deap_readonly.py
mkdir -p "$EXP/outputs" "$EXP/logs"
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_before.json" \
  >"$EXP/logs/source_audit_before.log" 2>&1
subjects=(1 5 9 13 17 21 25 29)
for offset in 0 4; do
  pids=()
  for gpu in 0 1 2 3; do
    subject=${subjects[$((offset + gpu))]}
    CUDA_VISIBLE_DEVICES=$gpu python3 "$RUN" \
      --source-root "$SOURCE" --model-root "$MODEL" \
      --base-code "$BASE" --mix-code "$MIX" --gate-code "$GATE" \
      --out "$EXP/outputs" --subject "$subject" --device cuda:0 \
      >"$EXP/logs/sub${subject}.log" 2>&1 &
    pids+=("$!")
  done
  status=0
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  if (( status != 0 )); then exit 1; fi
done
python3 "$RUN" --source-root "$SOURCE" --model-root "$MODEL" \
  --base-code "$BASE" --mix-code "$MIX" --gate-code "$GATE" \
  --out "$EXP/outputs" --device cpu >"$EXP/logs/analyze.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json" \
  >"$EXP/logs/source_audit_after.log" 2>&1
cmp "$EXP/source_audit_before.json" "$EXP/source_audit_after.json"
touch "$EXP/COMPLETE"
