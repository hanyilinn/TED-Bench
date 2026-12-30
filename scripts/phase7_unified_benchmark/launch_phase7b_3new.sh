#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
# Phase 7b: 4-GPU Parallel Pretraining & Dual-Track 4-Task Benchmark for 3 New Published Models:
#   - DenoFlow_1D (He et al., 2026/2027, 1D single-channel counterpart to DenoFlow_MC)
#   - Diff_ADN    (Jamil et al., J. Neural Eng. 2026, DOI 10.1088/1741-2552/aeab36)
#   - MTGNet      (Hu et al., J. Neural Eng. 2026, DOI 10.1088/1741-2552/ae9ef1)
#
# Launch ONLY after Phase 7 core 11-model 4-GPU queue completes!
set -euo pipefail

mkdir -p logs/phase7b weights/denoflow1d weights/diff_adn weights/mtgnet

STAGE="${1:-pretrain}"
PY="env PYTHONPATH=src python3"
NEW3="DenoFlow_1D,Diff_ADN,MTGNet"

if [[ "$STAGE" == "pretrain" ]]; then
  echo "=== Phase 7b Stage 1: Pretraining DenoFlow_1D, Diff_ADN, MTGNet on EEGdenoiseNet 4 artifacts across 4 GPUs ==="
  ARTS=(EOG EMG ECG motion)
  for i in 0 1 2 3; do
    ART="${ARTS[$i]}"
    nohup bash -c "
      set -e
      $PY scripts/phase7_unified_benchmark/train_diff_adn_eegdnet.py --artifact $ART --gpu $i
      $PY scripts/phase7_unified_benchmark/train_denoflow1d_eegdnet.py --artifact $ART --gpu $i
      $PY scripts/phase7_unified_benchmark/train_mtgnet_eegdnet.py --artifact $ART --gpu $i
      echo '[GPU$i PRETRAIN $ART COMPLETE]'
    " > "logs/phase7b/pretrain_gpu${i}_${ART}.log" 2>&1 < /dev/null &
  done
elif [[ "$STAGE" == "eval" ]]; then
  echo "=== Phase 7b Stage 2: Evaluating DenoFlow_1D, Diff_ADN, MTGNet across ALL 4 tasks x BOTH tracks ==="
  RUN="$PY scripts/phase7_unified_benchmark/run_unified_4task.py"
  # GPU 0: MI (Track 1 + Track 2) -> DEAP fold 2 (Track 1 + Track 2)
  nohup bash -c "
    set -e
    $RUN --task mi --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 0
    $RUN --task mi --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 0
    $RUN --task emotion --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 2 --gpu 0
    $RUN --task emotion --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 2 --gpu 0
    echo '[P7B GPU0 COMPLETE]'
  " > logs/phase7b/eval_gpu0.log 2>&1 < /dev/null &

  # GPU 1: SSVEP (Track 1 + Track 2) -> DEAP fold 4 (Track 1 + Track 2)
  nohup bash -c "
    set -e
    $RUN --task ssvep --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 1
    $RUN --task ssvep --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 1
    $RUN --task emotion --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 4 --gpu 1
    $RUN --task emotion --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 4 --gpu 1
    echo '[P7B GPU1 COMPLETE]'
  " > logs/phase7b/eval_gpu1.log 2>&1 < /dev/null &

  # GPU 2: Sleep MASS-SS3 (Track 1 + Track 2) -> DEAP fold 3 (Track 1 + Track 2)
  nohup bash -c "
    set -e
    $RUN --task sleep --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --sleep-directions sleepedf2mass --gpu 2
    $RUN --task sleep --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --sleep-directions sleepedf2mass --gpu 2
    $RUN --task emotion --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 3 --gpu 2
    $RUN --task emotion --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 3 --gpu 2
    echo '[P7B GPU2 COMPLETE]'
  " > logs/phase7b/eval_gpu2.log 2>&1 < /dev/null &

  # GPU 3: DEAP folds 0,1 (Track 1 + Track 2)
  nohup bash -c "
    set -e
    $RUN --task emotion --track zeroshot --models $NEW3 --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 0,1 --gpu 3
    $RUN --task emotion --track finetuned --models $NEW3 --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 0,1 --gpu 3
    echo '[P7B GPU3 COMPLETE]'
  " > logs/phase7b/eval_gpu3.log 2>&1 < /dev/null &
else
  echo "Usage: $0 [pretrain|eval]"
  exit 1
fi
sleep 2
ps aux | grep -E "train_.*_eegdnet|run_unified_4task" | grep -v grep || true
