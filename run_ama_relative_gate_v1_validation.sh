#!/usr/bin/env bash
# Wait for the fixed three-arm training queue, then run the frozen validation
# signal readout and subject-level development gate.  It never reads test
# waveforms, never runs a classifier, and stops after recording the gate.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
QUEUE_PID="${1:?pass the three-arm training-queue PID}"
PLAN="results/ama_rel_gate_v2_analysis_plan.json"
VAL="results/ama_rel_gate_v1_val_per_trial.csv"
DECISION="results/ama_rel_gate_v1_val_subject_decision.json"
LOG="logs/ama_rel_gate_v1_validation_queue.log"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
require_nonempty() { [[ -s "$1" ]] || { log "MISSING: $1"; exit 1; }; }

log "validation queue start; waiting for training queue PID=$QUEUE_PID"
while [[ ! -s "$PLAN" ]]; do
  if ! kill -0 "$QUEUE_PID" 2>/dev/null; then
    log "training queue ended before a valid analysis plan appeared"
    exit 1
  fi
  sleep 60
done
require_nonempty "$PLAN"

for TAG in amarel_mask_good_v1 amarel_mask_blind_v1 amarel_mask_random_v1; do
  require_nonempty "../../denoisers/checkpoints_finetuned/emotion_seed_shared_${TAG}/EMG_EEGDnet_finetuned.pkl"
  require_nonempty "results/ama_rel_gate_v1_masked_train_${TAG}.json"
done
for PATH_TO_GUARD in "$VAL" "${VAL}.provenance.json" "$DECISION"; do
  if [[ -e "$PATH_TO_GUARD" ]]; then
    log "REFUSE pre-existing validation artifact: $PATH_TO_GUARD"
    exit 1
  fi
done

log "all training arms and immutable plan verified; starting validation-only signal readout"
CUDA_VISIBLE_DEVICES=0 python3 -u ama_relative_channel_gate_eval.py \
  --tags amarel_mask_good_v1 amarel_mask_blind_v1 amarel_mask_random_v1 \
  --partition val --out "$VAL" --device cuda:0 --window-batch 256 \
  > logs/ama_rel_gate_v1_val_eval.log 2>&1
require_nonempty "$VAL"
require_nonempty "${VAL}.provenance.json"

python3 -u analyze_ama_relative_gate_subject.py \
  --input "$VAL" --plan "$PLAN" --out "$DECISION" \
  > logs/ama_rel_gate_v1_val_analyze.log 2>&1
require_nonempty "$DECISION"
PASS="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1], encoding="utf-8"))["development_gate_pass"]).lower())' "$DECISION")"
log "validation development_gate_pass=$PASS; test and classifier readouts intentionally not run by this queue"
