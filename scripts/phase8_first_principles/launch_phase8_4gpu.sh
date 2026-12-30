#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 8 Overnight First-Principles Exploration Suite (4 GPUs in parallel, zero mutation of Phase 7 v2.0)
set -euo pipefail

mkdir -p logs/phase8 runs/phase8_exploration

PY="env PYTHONPATH=src python3"

# GPU 0: SSVEP Track 2 Pipeline Rescue (clean-identity reg + 4000 steps + per_channel + gentle spec=0.10)
nohup bash -c "
  set -euo pipefail
    $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task ssvep --exp-name ssvep_clean_reg_4k \
    --models ResCNN,GCTNet,BandRouteNet,CT_DCENet,DenoFlow_1D,Diff_ADN,MTGNet \
    --steps 4000 --p-clean 0.30 --clean-reg 0.5 --spec-weight 0.10 --gpu 0
  echo '[P8 GPU0 COMPLETE]'
" > logs/phase8/p8_gpu0_ssvep_rescue.log 2>&1 < /dev/null &

# GPU 1: EEGDfus Fair Diffusion Budget Rescue (10,000 steps, lr=1e-4, EMA=0.999) across Sleep, SSVEP, MI
nohup bash -c "
  set -euo pipefail
    $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task sleep --exp-name eegdfus_10k --models EEGDfus \
    --steps 10000 --lr 1e-4 --p-clean 0.25 --clean-reg 0.25 --spec-weight 0.0 --ema-decay 0.999 --gpu 1
  $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task ssvep --exp-name eegdfus_10k --models EEGDfus \
    --steps 10000 --lr 1e-4 --p-clean 0.25 --clean-reg 0.25 --spec-weight 0.0 --ema-decay 0.999 --gpu 1
  $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task mi --exp-name eegdfus_10k --models EEGDfus \
    --steps 8000 --lr 1e-4 --p-clean 0.25 --clean-reg 0.25 --spec-weight 0.0 --ema-decay 0.999 --gpu 1
  echo '[P8 GPU1 COMPLETE]'
" > logs/phase8/p8_gpu1_eegdfus_rescue.log 2>&1 < /dev/null &

# GPU 2: Track 1 Zero-Shot Pretraining Fix (Wide-SNR [-7,+10] + 25% Clean + Blind Multi-Art + Slow-Wave Aug on EEGdenoiseNet ONLY!)
nohup bash -c "
  set -euo pipefail
    $PY scripts/phase8_first_principles/train_eval_wide_clean_zs.py \
    --models ResCNN,EEGDnet,GCTNet,Diff_ADN --steps 6000 --gpu 2
  echo '[P8 GPU2 COMPLETE]'
" > logs/phase8/p8_gpu2_zs_wide_clean.log 2>&1 < /dev/null &

# GPU 3: Sleep Track 2 EOG-Safe Clean Regularization + MTGNet Official LoRA Adaptation on SSVEP & MI
nohup bash -c "
  set -euo pipefail
    $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task sleep --exp-name sleep_clean_reg_4k \
    --models EEGDnet,ResCNN,EEGIFNet,CT_DCENet,GCTNet,Diff_ADN \
    --steps 4000 --p-clean 0.30 --clean-reg 0.5 --spec-weight 0.05 --gpu 3
  $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task ssvep --exp-name mtgnet_lora_ssvep --models MTGNet \
    --steps 2500 --lr 5e-4 --p-clean 0.30 --clean-reg 0.5 --spec-weight 0.0 --lora-only --gpu 3
  $PY scripts/phase8_first_principles/run_overnight_exploration.py \
    --task mi --exp-name mtgnet_lora_mi --models MTGNet \
    --steps 2000 --lr 5e-4 --p-clean 0.30 --clean-reg 0.5 --spec-weight 0.0 --lora-only --gpu 3
  echo '[P8 GPU3 COMPLETE]'
" > logs/phase8/p8_gpu3_sleep_and_lora.log 2>&1 < /dev/null &

sleep 4
ps -eo pid,etime,cmd | grep -E "phase8_first_principles" | grep -v grep || true
