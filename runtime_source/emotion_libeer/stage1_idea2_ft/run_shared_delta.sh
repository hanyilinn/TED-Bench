#!/usr/bin/env bash
# The delta-preservation experiment, end to end: train the shared arm with the
# band weight moved onto delta, then read it out over the full family.
#
#   bash run_shared_delta.sh
#
# Why this arm exists
# -------------------
# sh8k is the first arm in this project to pass A1 anywhere: GCBNet/ECG
# +12.08 pp against a bar of +9.38, p_holm 0.0019 over 20 tests (section 3.13).
# Its A2 row on that same cell is the lead: the ECG checkpoint leaves the delta
# band essentially untouched (SNR_improvement -0.012 dB, i.e. it passes delta
# through) while the EMG checkpoint attenuates delta by 20.1 dB -- and EMG is
# exactly the noise type whose A1 fails (+7.34, p_holm 0.58).
#
# So the hypothesis is that delta preservation is what made the ECG cell work,
# and it is a PREDICTION, not a result: a shared arm with the band weight on
# delta should beat sh8k on the EMG cells and leave the ECG cell roughly alone
# (that checkpoint already preserves delta, so it has nothing to gain).
#
# It is cheap to test here. The per-part recipe would need 120 checkpoints
# (~5.6 h at the 4-part lambda pilots); the shared recipe needs four.
#
# What is held fixed: everything else about sh8k, so this is a one-flag A/B.
# Same parts (1..45), same union cap (8000 windows), same epochs (25), same
# lam-band 0.05 and lam-id 1.0, same seed derivation, only
# `--band-weights 4 1 1 1 1` differs.  Order is (delta, theta, alpha, beta,
# gamma) -- verified against finetune_featpres.py's
# BANDS = ((1,4),(4,8),(8,14),(14,31),(31,50)), so index 0 is delta.  That is
# the same knob fpg0.5 used at index 4, which is why the gamma arm is tagged
# "g" and this one is tagged "d".
#
# Tag `shd8k`: shared + delta + 8k, matching the `sh8k` convention, so the
# checkpoint directory is emotion_seed_shared_shd8k/ and the readout's feature
# tag is shared_shd8k.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
TAG=shd8k
EPOCHS=25
MAXWIN=8000
PARTS=$(seq 1 45)
cd "$HERE" || exit 1

AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$AVAIL_GB" -lt 28 ]; then
  echo "[d] refusing to start: ${AVAIL_GB} GB available, need 28 GB"
  exit 1
fi
echo "[d] preflight: ${AVAIL_GB} GB available"

# GPU3 carries the busiest sleep job (79% util); GPU0 is idle and takes two of
# the four noises, GPU1/2 one each.  EEGDnet fine-tuning is light (a small 1-D
# conv), so this leaves the other tenant's jobs essentially undisturbed.
declare -A GPU=( [EOG]=0 [EMG]=0 [ECG]=1 [motion]=2 )

echo "[d] training tag=$TAG epochs=$EPOCHS maxwin=$MAXWIN band-weights 4 1 1 1 1 at $(date -Is)"
for n in EOG EMG ECG motion; do
  env CUDA_VISIBLE_DEVICES=${GPU[$n]} python3 -u finetune_shared.py \
    --parts $PARTS --models EEGDnet --noise-types "$n" \
    --band-weights 4 1 1 1 1 \
    --max-windows $MAXWIN --epochs $EPOCHS --tag "$TAG" --device cuda:0 \
    > "logs/shared_${TAG}_${n}.log" 2>&1 &
  echo "[d]   $n -> GPU${GPU[$n]} pid $!"
done
wait
echo "[d] training done at $(date -Is)"
ls -la "../../denoisers/checkpoints_finetuned/emotion_seed_shared_${TAG}/" 2>/dev/null

AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$AVAIL_GB" -lt 20 ]; then
  echo "[d] readout deferred: only ${AVAIL_GB} GB available"
  exit 1
fi

echo "[d] readout at $(date -Is)"
bash readout_shared_full.sh "$TAG"
echo "[d] ALL DONE at $(date -Is)"
