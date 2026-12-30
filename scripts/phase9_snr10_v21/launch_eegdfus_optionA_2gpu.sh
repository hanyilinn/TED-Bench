#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Re-evaluate EEGDfus across all 5 TED-Bench datasets (Track 2 + Track 1)
# using Option A: 25-step stochastic DDIM (eta=1.0, K=2 posterior mean = 50 NFEs).
# Strictly reuses all 21 existing Track 2 checkpoints (zero retraining).
set -euo pipefail

ROOT="$TED_SOURCE"
LOGDIR="$ROOT/logs/phase9_v21_eegdfus_optA"
mkdir -p "$LOGDIR"

RUN4="env PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u scripts/phase9_snr10_v21/run_snr10_benchmark.py"
RUNO="env PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 -u scripts/phase9_snr10_v21/run_openbmi_snr10.py"
OPT="--models EEGDfus --ddim-steps 25 --ddim-eta 1.0 --ddim-k-avg 2"

# GPU 0: Track 2 (MI + Sleep + OpenBMI f0,1) -> Track 1 (MI + Sleep + OpenBMI f0,1)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  echo '[GPU0 START]' \$(date)
  $RUN4 --task mi    --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --gpu 0
  $RUN4 --task sleep --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --gpu 0
  $RUNO              --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --cv-folds 0,1 --gpu 0
  echo '[GPU0 TRACK2 DONE]' \$(date)
  $RUN4 --task mi    --track zeroshot  $OPT --run-tag track1_zs_snr10 --gpu 0
  $RUN4 --task sleep --track zeroshot  $OPT --run-tag track1_zs_snr10 --gpu 0
  $RUNO              --track zeroshot  $OPT --run-tag track1_zs_snr10 --cv-folds 0,1 --gpu 0
  echo '[GPU0 ALL DONE]' \$(date)
" > "$LOGDIR/gpu0_mi_sleep_openbmi01.log" 2>&1 &

# GPU 1: Track 2 (SSVEP + DEAP + OpenBMI f2,3,4) -> Track 1 (SSVEP + DEAP + OpenBMI f2,3,4)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  echo '[GPU1 START]' \$(date)
  $RUN4 --task ssvep   --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --gpu 1
  $RUN4 --task emotion --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --gpu 1
  $RUNO                --track finetuned $OPT --run-tag track2_ft_snr10_cleanreg --cv-folds 2,3,4 --gpu 1
  echo '[GPU1 TRACK2 DONE]' \$(date)
  $RUN4 --task ssvep   --track zeroshot  $OPT --run-tag track1_zs_snr10 --gpu 1
  $RUN4 --task emotion --track zeroshot  $OPT --run-tag track1_zs_snr10 --gpu 1
  $RUNO                --track zeroshot  $OPT --run-tag track1_zs_snr10 --cv-folds 2,3,4 --gpu 1
  echo '[GPU1 ALL DONE]' \$(date)
" > "$LOGDIR/gpu1_ssvep_deap_openbmi234.log" 2>&1 &

sleep 2
echo "Launched EEGDfus Option A (25-step DDIM eta=1.0, K=2) across GPU 0 & GPU 1:"
ps -ef | grep -E 'run_snr10_benchmark.py|run_openbmi_snr10.py' | grep EEGDfus | grep -v grep || true
