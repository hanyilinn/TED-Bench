#!/usr/bin/env bash
# Phase 7b v2: Balanced 4-GPU Relay using Triton-accelerated MTGNet (bs=32, epochs=25)
# Preserves all running Phase 7 DEAP Track 2 jobs and smoothly transitions each GPU upon completion.
set -euo pipefail

cd /data2/ylhan2026/MTB-EEG
mkdir -p logs/phase7b weights/denoflow1d weights/diff_adn weights/mtgnet

wait12_fn() {
  while true; do
    local n
    n=$(ls weights/diff_adn/*_best.pt weights/denoflow1d/*_best.pt weights/mtgnet/*_best.pt 2>/dev/null | wc -l)
    if [[ "$n" -ge 12 ]]; then
      break
    fi
    sleep 20
  done
  echo "[WAIT12] All 12 pretrained weights ready!"
}
export -f wait12_fn

# GPU 1 (free immediately): MTGNet EOG -> Diff_ADN motion -> DenoFlow_1D motion -> SSVEP T1+T2 -> DEAP f4 T1+T2
nohup bash -c '
  set -euo pipefail
  cd /data2/ylhan2026/MTB-EEG
  PY="env PYTHONPATH=src python3"
  RUN="$PY scripts/phase7_unified_benchmark/run_unified_4task.py"
  NEW3="DenoFlow_1D,Diff_ADN,MTGNet"
  echo "[P7B-v2 GPU1] Starting Triton MTGNet EOG -> motion Diff_ADN + DenoFlow_1D..."
  [[ -f weights/mtgnet/EOG_MTGNet_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_mtgnet_eegdnet.py --artifact EOG --gpu 1 --batch-size 32 --epochs 25
  [[ -f weights/diff_adn/motion_Diff_ADN_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_diff_adn_eegdnet.py --artifact motion --gpu 1
  [[ -f weights/denoflow1d/motion_DenoFlow_1D_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_denoflow1d_eegdnet.py --artifact motion --gpu 1
  wait12_fn
  $RUN --task ssvep --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 1
  $RUN --task ssvep --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 1
  $RUN --task emotion --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 4 --gpu 1
  $RUN --task emotion --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 4 --gpu 1
  echo "[P7B-v2 GPU1 COMPLETE]"
' > logs/phase7b/p7b_v2_gpu1.log 2>&1 < /dev/null &

# GPU 0: wait for DEAP Fold 2 Track 2 (PID 3781081) -> ECG all 3 -> MI T1+T2 -> DEAP f2 T1+T2
nohup bash -c '
  set -euo pipefail
  cd /data2/ylhan2026/MTB-EEG
  PY="env PYTHONPATH=src python3"
  RUN="$PY scripts/phase7_unified_benchmark/run_unified_4task.py"
  NEW3="DenoFlow_1D,Diff_ADN,MTGNet"
  echo "[P7B-v2 GPU0] Waiting for PID 3781081 (DEAP Fold 2 Track 2)..."
  while kill -0 3781081 2>/dev/null; do sleep 15; done
  echo "[P7B-v2 GPU0] Starting ECG pretraining..."
  [[ -f weights/diff_adn/ECG_Diff_ADN_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_diff_adn_eegdnet.py --artifact ECG --gpu 0
  [[ -f weights/denoflow1d/ECG_DenoFlow_1D_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_denoflow1d_eegdnet.py --artifact ECG --gpu 0
  [[ -f weights/mtgnet/ECG_MTGNet_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_mtgnet_eegdnet.py --artifact ECG --gpu 0 --batch-size 32 --epochs 25
  wait12_fn
  $RUN --task mi --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --gpu 0
  $RUN --task mi --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --gpu 0
  $RUN --task emotion --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 2 --gpu 0
  $RUN --task emotion --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 2 --gpu 0
  echo "[P7B-v2 GPU0 COMPLETE]"
' > logs/phase7b/p7b_v2_gpu0.log 2>&1 < /dev/null &

# GPU 2: wait for DEAP Fold 3 Track 2 (PID 3774433) -> EMG all 3 -> Sleep MASS T1+T2 -> DEAP f3 T1+T2
nohup bash -c '
  set -euo pipefail
  cd /data2/ylhan2026/MTB-EEG
  PY="env PYTHONPATH=src python3"
  RUN="$PY scripts/phase7_unified_benchmark/run_unified_4task.py"
  NEW3="DenoFlow_1D,Diff_ADN,MTGNet"
  echo "[P7B-v2 GPU2] Waiting for PID 3774433 (DEAP Fold 3 Track 2)..."
  while kill -0 3774433 2>/dev/null; do sleep 15; done
  echo "[P7B-v2 GPU2] Starting EMG pretraining..."
  [[ -f weights/diff_adn/EMG_Diff_ADN_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_diff_adn_eegdnet.py --artifact EMG --gpu 2
  [[ -f weights/denoflow1d/EMG_DenoFlow_1D_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_denoflow1d_eegdnet.py --artifact EMG --gpu 2
  [[ -f weights/mtgnet/EMG_MTGNet_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_mtgnet_eegdnet.py --artifact EMG --gpu 2 --batch-size 32 --epochs 25
  wait12_fn
  $RUN --task sleep --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --sleep-directions sleepedf2mass --gpu 2
  $RUN --task sleep --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --sleep-directions sleepedf2mass --gpu 2
  $RUN --task emotion --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 3 --gpu 2
  $RUN --task emotion --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 3 --gpu 2
  echo "[P7B-v2 GPU2 COMPLETE]"
' > logs/phase7b/p7b_v2_gpu2.log 2>&1 < /dev/null &

# GPU 3: wait for DEAP Fold 0,1 Track 2 (PID 3751982) -> motion MTGNet -> DEAP f0,1 T1+T2
nohup bash -c '
  set -euo pipefail
  cd /data2/ylhan2026/MTB-EEG
  PY="env PYTHONPATH=src python3"
  RUN="$PY scripts/phase7_unified_benchmark/run_unified_4task.py"
  NEW3="DenoFlow_1D,Diff_ADN,MTGNet"
  echo "[P7B-v2 GPU3] Waiting for PID 3751982 (DEAP Fold 0,1 Track 2)..."
  while kill -0 3751982 2>/dev/null; do sleep 15; done
  echo "[P7B-v2 GPU3] Starting motion MTGNet pretraining..."
  [[ -f weights/mtgnet/motion_MTGNet_best.pt ]] || $PY scripts/phase7_unified_benchmark/train_mtgnet_eegdnet.py --artifact motion --gpu 3 --batch-size 32 --epochs 25
  wait12_fn
  $RUN --task emotion --track zeroshot --models "$NEW3" --run-tag track1_zs_aligned --passband task --norm-mode per_channel --deap-folds 0,1 --gpu 3
  $RUN --task emotion --track finetuned --models "$NEW3" --run-tag track2_ft_aligned --passband task --norm-mode per_channel --spec-weight 0.0 --deap-folds 0,1 --gpu 3
  echo "[P7B-v2 GPU3 COMPLETE]"
' > logs/phase7b/p7b_v2_gpu3.log 2>&1 < /dev/null &

sleep 3
echo "=== LAUNCHED P7B-v2 ==="
ps -eo pid,etime,cmd | grep -E "P7B-v2|train_mtgnet" | grep -v grep || true
