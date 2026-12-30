#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 7 Unified Multi-Task Benchmark: 4-GPU Parallel Campaign Launcher (Optimized Shared-Subject)
set -euo pipefail

mkdir -p logs/phase7 runs/phase7_unified

MODE="${1:-wave1}"
PY="env PYTHONPATH=src python3 scripts/phase7_unified_benchmark/run_unified_4task.py"
ALL_11="SimpleCNN,ResCNN,EEGDnet,EEGIFNet,CT_DCENet,DuoCL,GCTNet,EEGDiR,BandRouteNet,EEGDfus,STAND_Net"
AB5="ResCNN,EEGDnet,EEGIFNet,CT_DCENet,GCTNet"

if [[ "$MODE" == "wave1" ]]; then
  echo "=== Launching Phase 7 Wave 1 (Optimized Shared-Subject Track 1 + Ablation) across 4 GPUs ==="

  # GPU 0: MI Track 1 (all 11 neural + 3 classical) + MI Preprocessing Ablation
  nohup bash -c "
    set -e
    $PY --task mi --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag track1_zs_aligned --passband task --gpu 0
    $PY --task mi --track zeroshot --models $ALL_11 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 0
    $PY --task mi --track zeroshot --models $AB5 --run-tag ablation_zs_raw --passband none --norm-mode per_channel --gpu 0
    $PY --task mi --track finetuned --models $AB5 --run-tag ablation_ft_mse_pc --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 0
    $PY --task mi --track finetuned --models $AB5 --run-tag ablation_ft_spec_trms --passband task --norm-mode trial_rms --spec-weight 0.25 --gpu 0
    echo '[GPU0 WAVE1 COMPLETE]'
  " > logs/phase7/wave1_gpu0.log 2>&1 < /dev/null &

  # GPU 1: SSVEP Benchmark-40 Track 1 (all 11 neural + 3 classical) + SSVEP Preprocessing Ablation
  nohup bash -c "
    set -e
    $PY --task ssvep --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag track1_zs_aligned --passband task --gpu 1
    $PY --task ssvep --track zeroshot --models $ALL_11 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 1
    $PY --task ssvep --track zeroshot --models $AB5 --run-tag ablation_zs_raw --passband none --norm-mode per_channel --gpu 1
    $PY --task ssvep --track finetuned --models $AB5 --run-tag ablation_ft_mse_pc --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 1
    $PY --task ssvep --track finetuned --models $AB5 --run-tag ablation_ft_spec_trms --passband task --norm-mode trial_rms --spec-weight 0.25 --gpu 1
    echo '[GPU1 WAVE1 COMPLETE]'
  " > logs/phase7/wave1_gpu1.log 2>&1 < /dev/null &

  # GPU 2: Sleep (MASS-SS3 5-fold cross-dataset) Track 1 + Sleep Ablation
  nohup bash -c "
    set -e
    $PY --task sleep --track classical --models BandpassNotch,WaveletBayes --run-tag track1_zs_aligned --passband task --sleep-directions sleepedf2mass --gpu 2
    $PY --task sleep --track zeroshot --models $ALL_11 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --sleep-directions sleepedf2mass --gpu 2
    $PY --task sleep --track zeroshot --models $AB5 --run-tag ablation_zs_raw --passband none --norm-mode per_channel --sleep-directions sleepedf2mass --gpu 2
    $PY --task sleep --track finetuned --models $AB5 --run-tag ablation_ft_mse_pc --passband task --norm-mode per_channel --spec-weight 0.0 --sleep-directions sleepedf2mass --gpu 2
    echo '[GPU2 WAVE1 COMPLETE]'
  " > logs/phase7/wave1_gpu2.log 2>&1 < /dev/null &

  # GPU 3: Emotion DEAP (all 20 subjects) Track 1 (all 11 neural + 3 classical)
  nohup bash -c "
    set -e
    $PY --task emotion --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag track1_zs_aligned --passband task --gpu 3
    $PY --task emotion --track zeroshot --models $ALL_11 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 3
    echo '[GPU3 WAVE1 COMPLETE]'
  " > logs/phase7/wave1_gpu3.log 2>&1 < /dev/null &

elif [[ "$MODE" == "wave2_ft" ]]; then
  NORM_MI="${2:-per_channel}"
  NORM_SSVEP="${3:-per_channel}"
  NORM_DEAP="${4:-per_channel}"
  SPEC_W="${5:-0.0}"
  echo "=== Launching Phase 7 Wave 2 (Full Track 2 Cross-Subject Task-Domain Fine-Tuned, norm=per_channel, spec_weight=$SPEC_W) across 4 GPUs ==="

  nohup bash -c "
    set -e
    $PY --task mi --track finetuned --models $ALL_11 --run-tag track2_ft_aligned --passband task --norm-mode $NORM_MI --spec-weight $SPEC_W --gpu 0
    echo '[GPU0 WAVE2 MI COMPLETE]'
  " > logs/phase7/wave2_gpu0_mi.log 2>&1 < /dev/null &

  nohup bash -c "
    set -e
    $PY --task ssvep --track finetuned --models $ALL_11 --run-tag track2_ft_aligned --passband task --norm-mode $NORM_SSVEP --spec-weight $SPEC_W --gpu 1
    echo '[GPU1 WAVE2 SSVEP COMPLETE]'
  " > logs/phase7/wave2_gpu1_ssvep.log 2>&1 < /dev/null &

  nohup bash -c "
    set -e
    $PY --task sleep --track finetuned --models $ALL_11 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight $SPEC_W --sleep-directions sleepedf2mass --gpu 2
    echo '[GPU2 WAVE2 SLEEP COMPLETE]'
  " > logs/phase7/wave2_gpu2_sleep.log 2>&1 < /dev/null &

  nohup bash -c "
    set -e
    $PY --task emotion --track finetuned --models $ALL_11 --run-tag track2_ft_aligned --passband task --norm-mode $NORM_DEAP --spec-weight $SPEC_W --gpu 3
    echo '[GPU3 WAVE2 DEAP COMPLETE]'
  " > logs/phase7/wave2_gpu3_deap.log 2>&1 < /dev/null &
else
  echo "Unknown mode: $MODE (use wave1 or wave2_ft)"
  exit 1
fi

sleep 3
ps aux | grep run_unified_4task | grep -v grep || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
