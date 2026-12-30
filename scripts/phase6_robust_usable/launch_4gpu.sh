#!/usr/bin/env bash
TED_SOURCE="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$TED_SOURCE"
set -euo pipefail

export PYTHONPATH=$TED_SOURCE/src
PY=python3
RUNNER=scripts/phase6_robust_usable/run_phase6_4gpu.py
LOGDIR=runs/phase6_robust_usable/logs
mkdir -p "$LOGDIR"

B2B_FIRST=$($PY -c 'print(",".join(f"S{i:02d}" for i in range(1, 36)))')
B2B_SECOND=$($PY -c 'print(",".join(f"S{i:02d}" for i in range(36, 71)))')
OB_FIRST=$($PY -c 'print(",".join(f"S{i:02d}" for i in range(1, 31)))')
OB_SECOND=$($PY -c 'print(",".join(f"S{i:02d}" for i in range(31, 55)))')

# GPU 0: SSVEP beta2bench (train + 35) -> SSVEP bench2beta (train + S01..S35) -> Sleep EDF78 fold_02
nohup bash -c "
  set -euo pipefail
  $PY $RUNNER --mode ssvep --gpu 0 --directions beta2bench
  $PY $RUNNER --mode ssvep --gpu 0 --directions bench2beta --subjects $B2B_FIRST
  $PY $RUNNER --mode sleep --gpu 0 --sleep-direction mass2sleepedf --folds fold_02 --train-only-wait
  echo '[GPU0] ALL TASKS COMPLETE'
" > "$LOGDIR/gpu0.log" 2>&1 &
echo "Launched GPU 0 PID=$!"

# GPU 1: MI BCIC-2a LOSO (A01..A09) -> SSVEP bench2beta (S36..S70) -> Sleep EDF78 fold_03
nohup bash -c "
  set -euo pipefail
  $PY $RUNNER --mode mi --gpu 1
  $PY $RUNNER --mode ssvep --gpu 1 --directions bench2beta --subjects $B2B_SECOND --train-only-wait
  $PY $RUNNER --mode sleep --gpu 1 --sleep-direction mass2sleepedf --folds fold_03 --train-only-wait
  echo '[GPU1] ALL TASKS COMPLETE'
" > "$LOGDIR/gpu1.log" 2>&1 &
echo "Launched GPU 1 PID=$!"

# GPU 2: Emotion DEAP (5 folds, 20 subj) -> OpenBMI (5 CV folds + S01..S30) -> Sleep EDF78 fold_04
nohup bash -c "
  set -euo pipefail
  $PY $RUNNER --mode deap --gpu 2
  $PY $RUNNER --mode openbmi --gpu 2 --subjects $OB_FIRST
  $PY $RUNNER --mode sleep --gpu 2 --sleep-direction mass2sleepedf --folds fold_04 --train-only-wait
  echo '[GPU2] ALL TASKS COMPLETE'
" > "$LOGDIR/gpu2.log" 2>&1 &
echo "Launched GPU 2 PID=$!"

# GPU 3: Sleep MASS-SS3 (train + 5 folds) -> Sleep EDF78 (train + fold_01) -> OpenBMI (S31..S54) -> Sleep EDF78 fold_05
nohup bash -c "
  set -euo pipefail
  $PY $RUNNER --mode sleep --gpu 3 --sleep-direction sleepedf2mass
  $PY $RUNNER --mode sleep --gpu 3 --sleep-direction mass2sleepedf --folds fold_01
  $PY $RUNNER --mode openbmi --gpu 3 --subjects $OB_SECOND --train-only-wait
  $PY $RUNNER --mode sleep --gpu 3 --sleep-direction mass2sleepedf --folds fold_05 --train-only-wait
  echo '[GPU3] ALL TASKS COMPLETE'
" > "$LOGDIR/gpu3.log" 2>&1 &
echo "Launched GPU 3 PID=$!"
