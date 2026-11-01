#!/usr/bin/env bash
set -euo pipefail

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
EXP="$ROOT/experiments/emotion_deap_v1_20260926"
RUN="$EXP/code/run_emotion_deap_v1.py"
AUDIT="$EXP/code/audit_deap_readonly.py"
SOURCE=/data2/ylhan2025/10_TSception-main/train_decode

while [[ ! -s "$EXP/launch_dev.pid" ]]; do sleep 30; done
pid=$(cat "$EXP/launch_dev.pid")
while kill -0 "$pid" 2>/dev/null; do sleep 30; done

for endpoint in V A; do
  for decoder in TSception DeepConvNet; do
    for subject in 0 14 16 30; do
      manifest="$EXP/train_manifests/$endpoint/$decoder/sub$(printf '%02d' "$subject").json"
      [[ -s "$manifest" ]] || { printf 'missing %s\n' "$manifest" >&2; exit 2; }
    done
  done
done

subjects=(0 14 16 30)
pids=()
for gpu in 0 1 2 3; do
  subject="${subjects[$gpu]}"
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    export OMP_NUM_THREADS=1
    cd "$ROOT"
    python3 "$RUN" --stage eval --source-root "$SOURCE" \
      --experiment-root "$EXP" --subjects "$subject" --device cuda:0
  ) >"$EXP/log_eval_sub${subject}.log" 2>&1 &
  pids+=("$!")
done

rc=0
for epid in "${pids[@]}"; do wait "$epid" || rc=1; done
if [[ "$rc" -ne 0 ]]; then exit "$rc"; fi

python3 "$RUN" --stage analyze --source-root "$SOURCE" \
  --experiment-root "$EXP" --subjects 0 14 16 30 --device cpu \
  >"$EXP/log_analyze_dev.log" 2>&1
python3 "$AUDIT" --source "$SOURCE" --out "$EXP/source_audit_after.json" \
  >"$EXP/log_source_audit_after.log" 2>&1
cmp "$EXP/source_audit.json" "$EXP/source_audit_after.json"
printf 'deap_v1_development_complete_source_unchanged\n'
