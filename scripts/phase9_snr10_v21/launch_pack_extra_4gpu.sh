#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 9 (MTB-EEG v2.1) Multi-Process Packing Boost:
# Adds 1 disjoint Worker B on each of the 4x RTX 3080 GPUs (2 workers/GPU = 8 parallel workers)
# to saturate remaining GPU compute & VRAM headroom without colliding with Wave 1 Worker A.
set -euo pipefail

ROOT="$TED_SOURCE"
LOGDIR="$ROOT/logs/phase9_v21"
mkdir -p "$LOGDIR"

RUN="env PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 scripts/phase9_snr10_v21/run_snr10_benchmark.py"

FAST10="SimpleCNN,ResCNN,EEGDnet,EEGIFNet,CT_DCENet,DuoCL,GCTNet,EEGDiR,DenoFlow_1D,Diff_ADN"

# GPU 0 Worker B (~1.5 GB VRAM): MI Track1 ZS tail subjects (A06..A09) -> Sleep Classical + ZS -> DEAP Classical + ZS f0,1
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task mi      --track zeroshot  --models all14 --subjects A06,A07,A08,A09 --run-tag track1_zs_snr10 --gpu 0
  $RUN --task sleep   --track classical --models BandpassNotch,WaveletBayes --run-tag classical_snr10 --gpu 0
  $RUN --task sleep   --track zeroshot  --models all14 --run-tag track1_zs_snr10 --gpu 0
  $RUN --task emotion --track classical --models BandpassNotch,WaveletBayes,ASR --run-tag classical_snr10 --gpu 0
  $RUN --task emotion --track zeroshot  --models $FAST10 --deap-folds 0,1 --run-tag track1_zs_snr10 --gpu 0
  echo '[P9 PACK GPU0_B COMPLETE]'
" > "$LOGDIR/pack_gpu0_b.log" 2>&1 &

# GPU 1 Worker B (~2.0 GB VRAM): MI Track2 FT tail subjects (A06..A09, fast10+DenoFlow_MC) -> DEAP Track1 ZS f2,3,4
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task mi      --track finetuned --models $FAST10,DenoFlow_MC --subjects A06,A07,A08,A09 --run-tag track2_ft_snr10_cleanreg --gpu 1
  $RUN --task emotion --track zeroshot  --models $FAST10 --deap-folds 2,3,4 --run-tag track1_zs_snr10 --gpu 1
  echo '[P9 PACK GPU1_B COMPLETE]'
" > "$LOGDIR/pack_gpu1_b.log" 2>&1 &

# GPU 2 Worker B (~2.0 GB VRAM): Start Wave 2 DEAP Track2 FT early (fast10, folds 0,1,2)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track finetuned --models $FAST10 --deap-folds 0,1,2 --run-tag track2_ft_snr10_cleanreg --gpu 2
  echo '[P9 PACK GPU2_B COMPLETE]'
" > "$LOGDIR/pack_gpu2_b.log" 2>&1 &

# GPU 3 Worker B (~2.0 GB VRAM): Wave 2 DEAP Track2 FT (fast10 folds 3,4 + DenoFlow_MC all 5 folds)
nohup bash -c "
  set -euo pipefail
  cd $ROOT
  $RUN --task emotion --track finetuned --models $FAST10 --deap-folds 3,4 --run-tag track2_ft_snr10_cleanreg --gpu 3
  $RUN --task emotion --track finetuned --models DenoFlow_MC --deap-folds 0,1,2,3,4 --run-tag track2_ft_snr10_cleanreg --gpu 3
  echo '[P9 PACK GPU3_B COMPLETE]'
" > "$LOGDIR/pack_gpu3_b.log" 2>&1 &

sleep 3
echo "Launched 4 packed Worker B processes (now 8 parallel workers across 4 GPUs):"
ps -ef | grep run_snr10_benchmark.py | grep -v grep | wc -l
