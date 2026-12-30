#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 9 (MTB-EEG v2.1) Wave 2: DEAP Emotion (20 subjects, 5 folds) 10-Point SNR [-7..+2 dB]
# Sharded cleanly across all 4 RTX 3080 GPUs by model/fold.
set -euo pipefail

ROOT="$TED_SOURCE"
LOGDIR="$ROOT/logs/phase9_v21"
mkdir -p "$LOGDIR"

RUN="env PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/phase9_snr10_v21/run_snr10_benchmark.py"

FAST10="SimpleCNN,ResCNN,EEGDnet,EEGIFNet,CT_DCENet,DuoCL,GCTNet,EEGDiR,DenoFlow_1D,Diff_ADN"
HEAVY4="BandRouteNet,EEGDfus,STAND_Net,MTGNet"

# GPU 0: DEAP Classical + Track1 ZS fast10 (folds 0,1,2) + Track2 FT fast10+DenoFlow_MC (folds 0,1)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag classical_snr10 --gpu 0
  $RUN --task emotion --track zeroshot  --models $FAST10 --deap-folds 0,1,2 --run-tag track1_zs_snr10 --gpu 0
  $RUN --task emotion --track finetuned --models $FAST10,DenoFlow_MC --deap-folds 0,1 --run-tag track2_ft_snr10_cleanreg --gpu 0
  echo '[P9 WAVE2 GPU0 COMPLETE]'
" > "$LOGDIR/w2_gpu0_deap_fast_a.log" 2>&1 &

# GPU 1: DEAP Track1 ZS fast10 (folds 3,4) + Track2 FT fast10+DenoFlow_MC (folds 2,3,4)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track zeroshot  --models $FAST10 --deap-folds 3,4 --run-tag track1_zs_snr10 --gpu 1
  $RUN --task emotion --track finetuned --models $FAST10,DenoFlow_MC --deap-folds 2,3,4 --run-tag track2_ft_snr10_cleanreg --gpu 1
  echo '[P9 WAVE2 GPU1 COMPLETE]'
" > "$LOGDIR/w2_gpu1_deap_fast_b.log" 2>&1 &

# GPU 2: DEAP Track1 ZS heavy4 (folds 0..4)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track zeroshot  --models $HEAVY4 --run-tag track1_zs_snr10 --gpu 2
  echo '[P9 WAVE2 GPU2 COMPLETE]'
" > "$LOGDIR/w2_gpu2_deap_heavy_zs.log" 2>&1 &

# GPU 3: DEAP Track2 FT heavy4 (folds 0..4)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track finetuned --models $HEAVY4 --run-tag track2_ft_snr10_cleanreg --gpu 3
  echo '[P9 WAVE2 GPU3 COMPLETE]'
" > "$LOGDIR/w2_gpu3_deap_heavy_ft.log" 2>&1 &

sleep 2
echo "Launched Phase 9 Wave 2 DEAP (4 GPUs):"
ps -ef | grep run_snr10_benchmark.py | grep -v grep || true
