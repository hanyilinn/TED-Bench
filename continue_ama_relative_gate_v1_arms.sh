#!/usr/bin/env bash
# Continue the predeclared blind/random controls after the already-running good
# arm succeeds.  This launcher never evaluates validation/test waveforms; it
# only serializes the fixed training jobs on GPU0 and freezes the analysis plan
# after all three valid checkpoints/metadata files are present.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
QUEUE_LOG="logs/ama_rel_gate_v1_queue.log"
GOOD_PID="${1:?pass the already-running good-arm PID}"

log() { printf '[%(%F %T)T] %s\n' -1 "$*" | tee -a "$QUEUE_LOG"; }
require_nonempty() { [[ -s "$1" ]] || { log "MISSING: $1"; exit 1; }; }

log "queue start; waiting for good PID=$GOOD_PID"
while kill -0 "$GOOD_PID" 2>/dev/null; do
  sleep 60
done

GOOD_CKPT="../../denoisers/checkpoints_finetuned/emotion_seed_shared_amarel_mask_good_v1/EMG_EEGDnet_finetuned.pkl"
GOOD_META="results/ama_rel_gate_v1_masked_train_amarel_mask_good_v1.json"
require_nonempty "$GOOD_CKPT"
require_nonempty "$GOOD_META"
log "good arm verified: $(sha256sum "$GOOD_CKPT" | awk '{print $1}')"

run_arm() {
  local arm="$1" tag="$2"
  local ckpt="../../denoisers/checkpoints_finetuned/emotion_seed_shared_${tag}/EMG_EEGDnet_finetuned.pkl"
  local meta="results/ama_rel_gate_v1_masked_train_${tag}.json"
  local runlog="logs/ama_rel_gate_mask_${arm}_v1_run1.log"
  if [[ -e "$ckpt" || -e "$meta" ]]; then
    log "REFUSE pre-existing artifact for ${arm}: ckpt=$ckpt meta=$meta"
    exit 1
  fi
  log "starting ${arm} arm tag=${tag}"
  CUDA_VISIBLE_DEVICES=0 python3 -u ama_relative_channel_gate_masked_train.py \
    --mode train --arm "$arm" --tag "$tag" --device cuda:0 >"$runlog" 2>&1
  require_nonempty "$ckpt"
  require_nonempty "$meta"
  log "${arm} arm verified: $(sha256sum "$ckpt" | awk '{print $1}')"
}

run_arm blind amarel_mask_blind_v1
run_arm random amarel_mask_random_v1

PLAN="results/ama_rel_gate_v2_analysis_plan.json"
if [[ -e "$PLAN" ]]; then
  log "REFUSE pre-existing analysis plan: $PLAN"
  exit 1
fi
python3 freeze_ama_relative_gate_analysis_plan.py --out "$PLAN" | tee -a "$QUEUE_LOG"
require_nonempty "$PLAN"
log "training queue completed; validation/test have not been evaluated"
