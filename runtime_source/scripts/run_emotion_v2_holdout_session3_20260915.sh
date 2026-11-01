#!/usr/bin/env bash
# Post-pilot, independent SEED confirmation cohort.  See the matching local
# EMOTION_HOLDOUT_CONFIRMATION_PROTOCOL.md before changing any argument.
set -uo pipefail

PROJECT=/data2/ylhan2026/09_Benchmark_EEGDenoise
RUNNER="$PROJECT/emotion_v2_causal_probe_20260914/run_causal_probe.py"
OUT_ROOT="$PROJECT/results_emotion_v2_confirm_session3_20260915"
LOG_DIR="$PROJECT/logs/emotion_v2_confirm_session3_20260915"
STATUS_TSV="$LOG_DIR/status.tsv"
PARTS=(32 33 34 35 36 37 38 39 40 42 43 44 45)

mkdir -p "$OUT_ROOT" "$LOG_DIR"
printf 'part\tstarted_utc\tfinished_utc\tresult\n' > "$STATUS_TSV"
failed=0

for part in "${PARTS[@]}"; do
  started=$(date -u +%FT%TZ)
  log="$LOG_DIR/part_${part}.log"
  if (
    cd "$PROJECT" &&
    CUDA_VISIBLE_DEVICES=3 python3 "$RUNNER" \
      --dataset seed --part "$part" --classifier GCBNet --denoiser EEGDnet \
      --noise-types EOG --snr -5 0 5 --gpu cuda:0 \
      --out-root "$OUT_ROOT" --run-gpu
  ) >"$log" 2>&1; then
    printf '%s\t%s\t%s\tcomplete\n' "$part" "$started" "$(date -u +%FT%TZ)" >> "$STATUS_TSV"
  else
    printf '%s\t%s\t%s\tfailed\n' "$part" "$started" "$(date -u +%FT%TZ)" >> "$STATUS_TSV"
    failed=1
  fi
done

exit "$failed"
