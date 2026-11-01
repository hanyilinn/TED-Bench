#!/usr/bin/env bash
# Train the shared SEED-adapted denoiser arm, one noise per process.
#
# Why now, and why on these GPUs: stage 1 of the fp0.05 readout is CPU-bound
# (prep_ft_features.py sits at 100% of one core and ~284 MiB of CUDA context),
# so the GPUs are carrying only the per-part fine-tune queue while the readout
# runs.  Starting the shared arm here uses capacity that the readout does not
# want, and it is the arm to have in hand if the per-part verdict comes back
# negative.
#
# GPU0 is skipped deliberately (another user holds memory there); GPU1 carries
# two noises rather than touching it.
#
# EEGDnet only: it is the model the primary A1 verdict is stated on, and it is
# ~4x cheaper per epoch than CT_DCENet.
#
# MEMORY BUDGET -- this is the binding constraint, not FLOPs.  build_union()
# holds the whole union in RAM per process: at --max-windows 16000 that measured
# 8.6-13.4 GB RSS per process, and four concurrent runs plus the rest of the box
# put the machine into global OOM -- the kernel killed the EOG run at
# 2026-09-12T01:11:37 with 21 GB anon-RSS, and the ensuing swap thrash (swap
# fully consumed, load 54) stalled the fp0.05 readout's stage 1 to 2 files in 9
# minutes.  The budget is therefore 8000 windows (~5 GB per process, ~20 GB for
# four), which leaves the readout and the rest of the box room.  8000 windows is
# still 8x the 1004-window per-part train set and ~13x the gradient steps.
# Epoch cost is linear in window count: 15975 windows measured 1072 s for
# EEGDnet/ECG, so 8000 is ~9 min/epoch, ~3.7 h for 25 epochs.
#
# All four noises must use the SAME budget: a per-noise difference in training
# set size would make the four cells of the family non-comparable.
#
# Resumable: finetune_shared.py skips a (model, noise) whose checkpoint exists.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
cd "$HERE" || exit 1

TAG=sh8k
EPOCHS=25
MAXWIN=8000
PARTS=$(seq 1 45)

# Refuse to start into a machine that is already short of memory: an OOM kill
# mid-run wastes the whole run, and the failure mode (a process silently gone)
# is easy to miss.
AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
NEED_GB=28
if [ "$AVAIL_GB" -lt "$NEED_GB" ]; then
  echo "[sh] refusing to start: ${AVAIL_GB} GB available, need ${NEED_GB} GB"
  exit 1
fi
echo "[sh] preflight: ${AVAIL_GB} GB available"

declare -A GPU=( [EOG]=1 [EMG]=2 [ECG]=3 [motion]=1 )

echo "[sh] launching shared arm tag=$TAG epochs=$EPOCHS maxwin=$MAXWIN at $(date -Is)"
for n in EOG EMG ECG motion; do
  env CUDA_VISIBLE_DEVICES=${GPU[$n]} python3 -u finetune_shared.py \
    --parts $PARTS --models EEGDnet --noise-types "$n" \
    --max-windows $MAXWIN --epochs $EPOCHS --tag "$TAG" --device cuda:0 \
    > "logs/shared_${TAG}_${n}.log" 2>&1 &
  echo "[sh]   $n -> GPU${GPU[$n]} pid $!"
done
wait
echo "[sh] DONE at $(date -Is)"
ls -la "$HERE/../../denoisers/checkpoints_finetuned/emotion_seed_shared_${TAG}/" 2>/dev/null
