#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 9 (MTB-EEG v2.1) Wave 1: Full 18-Model x Dual-Track 10-Point SNR [-7..+2 dB]
# Covers MI (9 subj), Sleep (5 folds), and SSVEP In-Band [8-80 Hz] (35 subj) across 4x RTX 3080.
set -euo pipefail

ROOT="$TED_SOURCE"
LOGDIR="$ROOT/logs/phase9_v21"
mkdir -p "$LOGDIR"

RUN="env PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/phase9_snr10_v21/run_snr10_benchmark.py"

FAST11="SimpleCNN,ResCNN,EEGDnet,EEGIFNet,CT_DCENet,DuoCL,GCTNet,EEGDiR,BandRouteNet,DenoFlow_1D,Diff_ADN"
HEAVY3="EEGDfus,STAND_Net,MTGNet"

# GPU 0: MI full (Classical + Track1 ZS all14 + Track2 FT fast11 + DenoFlow_MC) + Sleep Classical & Track1 ZS all14
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task mi --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag classical_snr10 --gpu 0
  $RUN --task mi --track zeroshot  --models all14 --run-tag track1_zs_snr10 --gpu 0
  $RUN --task mi --track finetuned --models $FAST11,DenoFlow_MC --run-tag track2_ft_snr10_cleanreg --gpu 0
  $RUN --task sleep --track classical --models BandpassNotch,WaveletBayes --run-tag classical_snr10 --gpu 0
  $RUN --task sleep --track zeroshot  --models all14 --run-tag track1_zs_snr10 --gpu 0
  echo '[P9 WAVE1 GPU0 COMPLETE]'
" > "$LOGDIR/w1_gpu0_mi_sleep_zs.log" 2>&1 &

# GPU 1: Sleep Track2 FT (all14 + DenoFlow_MC) + MI Track2 heavy3 (EEGDfus, STAND_Net, MTGNet)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task sleep --track finetuned --models $FAST11,DenoFlow_MC --run-tag track2_ft_snr10_cleanreg --gpu 1
  $RUN --task sleep --track finetuned --models $HEAVY3 --run-tag track2_ft_snr10_cleanreg --gpu 1
  $RUN --task mi    --track finetuned --models $HEAVY3 --run-tag track2_ft_snr10_cleanreg --gpu 1
  echo '[P9 WAVE1 GPU1 COMPLETE]'
" > "$LOGDIR/w1_gpu1_sleep_ft_mi_heavy.log" 2>&1 &

# GPU 2: SSVEP In-Band Classical + Track1 ZS fast11 + Track2 FT fast11 + DenoFlow_MC
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task ssvep --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag classical_snr10 --gpu 2
  $RUN --task ssvep --track zeroshot  --models $FAST11 --run-tag track1_zs_snr10 --gpu 2
  $RUN --task ssvep --track finetuned --models $FAST11,DenoFlow_MC --run-tag track2_ft_snr10_cleanreg --gpu 2
  echo '[P9 WAVE1 GPU2 COMPLETE]'
" > "$LOGDIR/w1_gpu2_ssvep_fast.log" 2>&1 &

# GPU 3: SSVEP In-Band heavy3 (Track1 ZS + Track2 FT: EEGDfus, STAND_Net, MTGNet)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task ssvep --track zeroshot  --models $HEAVY3 --run-tag track1_zs_snr10 --gpu 3
  $RUN --task ssvep --track finetuned --models $HEAVY3 --run-tag track2_ft_snr10_cleanreg --gpu 3
  echo '[P9 WAVE1 GPU3 COMPLETE]'
" > "$LOGDIR/w1_gpu3_ssvep_heavy.log" 2>&1 &

sleep 2
echo "Launched Phase 9 Wave 1 (4 GPUs):"
ps -ef | grep run_snr10_benchmark.py | grep -v grep || true
