#!/usr/bin/env bash
set -euo pipefail

cd /data2/ylhan2026/MTB-EEG
PY=/usr/local/anaconda3/bin/python3
LOG_DIR=/data2/ylhan2026/MTB-EEG/runs/phase3/logs
mkdir -p "$LOG_DIR"

VARIANTS=(
  "V1_SingleCh_PB_MSE"
  "V2_DenoFlow_MC_Flow"
  "V3_DenoFlow_MC_ComplexSpec"
  "V4_DenoFlow_MC_CLS"
)

for GPU in 0 1 2 3; do
  VARIANT="${VARIANTS[$GPU]}"
  LOG_FILE="$LOG_DIR/gpu${GPU}_pipeline.log"
  cat > "$LOG_DIR/run_gpu${GPU}.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
cd /data2/ylhan2026/MTB-EEG
export PYTHONPATH=src
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

echo "=== [GPU ${GPU}] START \$(date '+%F %T') ==="

echo "=== [GPU ${GPU}] STAGE 3.1: SSVEP interface & in-band SNR audit (shard ${GPU}/4) ==="
$PY -u scripts/phase3/run_ssvep_interface_audit.py --gpu ${GPU} --shard-idx ${GPU} --num-shards 4

echo "=== [GPU ${GPU}] STAGE 3.2: Cross-dataset SSVEP DenoFlow (${VARIANT}) ==="
$PY -u scripts/phase3/train_eval_ssvep_denoflow.py --gpu ${GPU} --variant ${VARIANT} --directions bench2beta beta2bench --steps 5000 --batch-size 64

echo "=== [GPU ${GPU}] STAGE 3.3: Within-subject DenoFlow bridge (shard ${GPU}/4) ==="
$PY -u scripts/phase3/train_eval_ssvep_within_subject_bridge.py --gpu ${GPU} --shard-idx ${GPU} --num-shards 4 --steps 900

echo "=== [GPU ${GPU}] STAGE 3.4: Cross-task DenoFlow validation ==="
if [ "${GPU}" = "0" ]; then
  $PY -u scripts/phase3/train_eval_cross_task_denoflow.py --task mi --gpu 0 --shard-idx 0 --num-shards 2 --mi-steps 1800
elif [ "${GPU}" = "1" ]; then
  $PY -u scripts/phase3/train_eval_cross_task_denoflow.py --task mi --gpu 1 --shard-idx 1 --num-shards 2 --mi-steps 1800
elif [ "${GPU}" = "2" ]; then
  $PY -u scripts/phase3/train_eval_cross_task_denoflow.py --task sleep --gpu 2 --sleep-direction mass2sleepedf --sleep-steps 3500
else
  $PY -u scripts/phase3/train_eval_cross_task_denoflow.py --task sleep --gpu 3 --sleep-direction sleepedf2mass --sleep-steps 3500
fi

echo "=== [GPU ${GPU}] ALL PHASE 3 STAGES COMPLETE \$(date '+%F %T') ==="
EOF
  chmod +x "$LOG_DIR/run_gpu${GPU}.sh"
  nohup bash "$LOG_DIR/run_gpu${GPU}.sh" > "$LOG_FILE" 2>&1 < /dev/null &
  echo "Launched GPU ${GPU} pipeline (PID=$!) -> ${LOG_FILE}"
done
