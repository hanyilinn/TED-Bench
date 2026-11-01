#!/usr/bin/env bash
# Adaptive three-GPU continuation.  Good already runs on physical GPU0 and
# blind already runs on physical GPU1.  This controller starts random on the
# newly free physical GPU2, waits for all arms, then runs the frozen validation
# gate.  It never stops or modifies another user's process.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
GOOD_PID="${1:?pass good PID}"
BLIND_PID="${2:?pass blind PID}"
LOG="logs/ama_rel_gate_v1_parallel_queue_v2.log"
RANDOM_LOG="logs/ama_rel_gate_mask_random_v1_gpu2_run2.log"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG"; }
require_nonempty() { [[ -s "$1" ]] || { log "MISSING: $1"; exit 1; }; }
require_absent() { [[ ! -e "$1" ]] || { log "REFUSE pre-existing artifact: $1"; exit 1; }; }

GOOD_CKPT="../../denoisers/checkpoints_finetuned/emotion_seed_shared_amarel_mask_good_v1/EMG_EEGDnet_finetuned.pkl"
BLIND_CKPT="../../denoisers/checkpoints_finetuned/emotion_seed_shared_amarel_mask_blind_v1/EMG_EEGDnet_finetuned.pkl"
RANDOM_CKPT="../../denoisers/checkpoints_finetuned/emotion_seed_shared_amarel_mask_random_v1/EMG_EEGDnet_finetuned.pkl"
GOOD_META="results/ama_rel_gate_v1_masked_train_amarel_mask_good_v1.json"
BLIND_META="results/ama_rel_gate_v1_masked_train_amarel_mask_blind_v1.json"
RANDOM_META="results/ama_rel_gate_v1_masked_train_amarel_mask_random_v1.json"
PLAN="results/ama_rel_gate_v2_analysis_plan.json"
VAL="results/ama_rel_gate_v1_val_per_trial.csv"
DECISION="results/ama_rel_gate_v1_val_subject_decision.json"

for path in "$RANDOM_CKPT" "$RANDOM_META" "$PLAN" "$VAL" \
            "${VAL}.provenance.json" "$DECISION" "$RANDOM_LOG"; do
  require_absent "$path"
done
if ! kill -0 "$GOOD_PID" 2>/dev/null && [[ ! -s "$GOOD_CKPT" ]]; then
  log "good process absent without checkpoint"
  exit 1
fi
if ! kill -0 "$BLIND_PID" 2>/dev/null && [[ ! -s "$BLIND_CKPT" ]]; then
  log "blind process absent without checkpoint"
  exit 1
fi

log "v2 queue start; good PID=$GOOD_PID GPU0; blind PID=$BLIND_PID GPU1"
CUDA_VISIBLE_DEVICES=2 python3 -u ama_relative_channel_gate_masked_train.py \
  --mode train --arm random --tag amarel_mask_random_v1 --device cuda:0 \
  >"$RANDOM_LOG" 2>&1 &
RANDOM_PID=$!
log "started random PID=$RANDOM_PID on physical GPU2"

while true; do
  RUNNING=0
  if kill -0 "$GOOD_PID" 2>/dev/null; then RUNNING=1; fi
  if kill -0 "$BLIND_PID" 2>/dev/null; then RUNNING=1; fi
  if [[ -n "$(jobs -pr)" ]]; then RUNNING=1; fi
  if [[ "$RUNNING" -eq 0 ]]; then break; fi
  sleep 60
done

RANDOM_STATUS=0
wait "$RANDOM_PID" || RANDOM_STATUS=$?
if [[ "$RANDOM_STATUS" -ne 0 ]]; then
  log "random training failure: status=$RANDOM_STATUS"
  exit 1
fi
for path in "$GOOD_CKPT" "$BLIND_CKPT" "$RANDOM_CKPT" \
            "$GOOD_META" "$BLIND_META" "$RANDOM_META"; do
  require_nonempty "$path"
done
log "all three training arms verified"

python3 freeze_ama_relative_gate_analysis_plan.py --out "$PLAN" | tee -a "$LOG"
require_nonempty "$PLAN"
log "immutable plan frozen; starting validation-only readout on physical GPU0"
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
log "validation development_gate_pass=$PASS; test and classifiers remain gated"
