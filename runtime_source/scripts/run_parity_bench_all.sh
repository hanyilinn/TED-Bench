#!/usr/bin/env bash
# Fidelity anchor: SSVEPformer LOSO full-subject accuracy on ALL Benchmark subjects
# (paper Dataset 2 anchor 80.40 % @1 s). Runs dev_ssvepformer_parity.py usage B
# (full 34-other-subject pool, 100 epochs) over S06..S35 split across 4 GPUs.
# Usage A / S01-S05 already done (mean 0.9242). Read-only wrt result trees.
set -uo pipefail
project_root="/data2/ylhan2026/09_Benchmark_EEGDenoise"
cd "$project_root"
py="${PY:-/usr/local/anaconda3/bin/python}"
logdir="${1:-$project_root/queue_ssvepformer_loso}"
mkdir -p "$logdir"

p0="S06 S10 S14 S18 S22 S26 S30 S34"
p1="S07 S11 S15 S19 S23 S27 S31 S35"
p2="S08 S12 S16 S20 S24 S28 S32"
p3="S09 S13 S17 S21 S25 S29 S33"

env CUDA_VISIBLE_DEVICES=0 "$py" -u scripts/dev_ssvepformer_parity.py --task ssvep_bench \
  --subjects $p0 --gpu 0 > "$logdir/parity_bench_gpu0.log" 2>&1 &
env CUDA_VISIBLE_DEVICES=1 "$py" -u scripts/dev_ssvepformer_parity.py --task ssvep_bench \
  --subjects $p1 --gpu 0 > "$logdir/parity_bench_gpu1.log" 2>&1 &
env CUDA_VISIBLE_DEVICES=2 "$py" -u scripts/dev_ssvepformer_parity.py --task ssvep_bench \
  --subjects $p2 --gpu 0 > "$logdir/parity_bench_gpu2.log" 2>&1 &
env CUDA_VISIBLE_DEVICES=3 "$py" -u scripts/dev_ssvepformer_parity.py --task ssvep_bench \
  --subjects $p3 --gpu 0 > "$logdir/parity_bench_gpu3.log" 2>&1 &
wait
echo "$(date -Is) parity_bench_all_done"
grep 'PARITY task=' "$logdir"/parity_bench_gpu*.log | sort
