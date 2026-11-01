#!/usr/bin/env bash
# The SEED-IV counterpart of the sh8k shared arm: same recipe, second dataset.
#
#   bash run_shared_seediv.sh          # waits for run_shared_delta.sh first
#   SKIP_WAIT=1 bash run_shared_seediv.sh
#
# Why this arm
# ------------
# Section 3.17 made SEED-IV a second full grid, so the published-denoiser
# negative is now a two-dataset result.  The ADAPTED side is still SEED-only:
# every A1/A2 number in sections 3.13-3.18 comes from arms trained on SEED.  A
# claim about the benchmark therefore has one arm of evidence, and the cheapest
# way to give it the other is to train the same recipe on SEED-IV and read it
# out through the same code path.
#
# It is also the first test of a specific worry: section 3.18's whole finding is
# that the A1 verdict is part-set dependent, and the part set is a function of
# each dataset's own degeneracy map.  SEED-IV/DGCNN selects 23 informative parts
# against SEED's 30 (informative_parts.py, asserted), so if the arm's sign is
# stable across datasets on THEIR OWN part sets -- rather than only on the one
# set that happened to be selected -- the "pass" story gets weaker but the
# mechanism story gets much stronger.
#
# What is held fixed: everything about sh8k.  Same parts (1..45, the full corpus
# union rather than the informative subset), same union cap (8000 windows), same
# epochs (25), same default band weights, same seed derivation, same EEGDnet.
# Only --dataset differs.  COST COMPARABILITY: the 8000-window cap is what makes
# this a like-for-like comparison -- SEED-IV has 24 trials/part against SEED's
# 15, so a proportional budget would be 12800 windows and the two arms would no
# longer be trained on the same amount of data.  The cap also bounds RSS, which
# is the binding constraint (see run_shared.sh's memory budget: four concurrent
# 8000-window unions measured ~5 GB each).
#
# TAG = sh8kiv, and the tag must be dataset-unique
# ------------------------------------------------
# The readout CSV has no `dataset` column and load_arm() pools every
# downstream_pilot_*.csv by `ft{tag}_...` condition label; part indices run
# 1..45 on both datasets, so reusing `sh8k` here would put two different
# readings of part p into one arm.  Hence `iv`.  The full reasoning, including
# why the real fix is not applied yet, is in readout_shared_full.sh's header.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
TAG=sh8kiv
DS=seediv
EPOCHS=25
MAXWIN=8000
PARTS=$(seq 1 45)
cd "$HERE" || exit 1

# Serialise behind the running experiment rather than contending with it: the
# delta arm's four fine-tunes plus its readout already hold GPUs 0/1/2, and
# stage 2 of that readout trains 60 decoders on 2/3.  Starting four more
# fine-tunes into that would slow both and risk the OOM that run_shared.sh's
# header documents.  Skippable so this script can also be run by hand.
#
# The pattern is ANCHORED, and that is the point.  A loose `pgrep -f` matches any
# process whose command line merely CONTAINS the string -- including a stale
# shell wrapper left over from whatever launched the job, and including this
# script's own invocation if it were named in an argument.  /tmp/post_readout.sh
# is the live example: its guard is `pgrep -f "[p]ost_arms"`, which matches a
# wrapper process that has been alive for 13 h, so that chain has been sleeping
# in a loop that can never exit and its two outputs were never written.  `^...$`
# matches only a process whose whole command line is that script, which is the
# job itself and nothing else.
if [ -z "${SKIP_WAIT:-}" ]; then
  echo "[shiv] waiting for run_shared_delta.sh to drain at $(date -Is)"
  while pgrep -f "^bash run_shared_delta\.sh$" > /dev/null; do sleep 60; done
  echo "[shiv] delta arm drained at $(date -Is)"
fi

AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$AVAIL_GB" -lt 28 ]; then
  echo "[shiv] refusing to start: ${AVAIL_GB} GB available, need 28 GB"
  exit 1
fi
echo "[shiv] preflight: ${AVAIL_GB} GB available"

# GPU0 carries two noises (the sleep jobs there are the lightest of the three),
# GPU1 and GPU2 one each.  GPU3 is left alone: it holds the busiest tenant job.
declare -A GPU=( [EOG]=0 [EMG]=0 [ECG]=1 [motion]=2 )

echo "[shiv] training tag=$TAG dataset=$DS epochs=$EPOCHS maxwin=$MAXWIN at $(date -Is)"
for n in EOG EMG ECG motion; do
  env CUDA_VISIBLE_DEVICES=${GPU[$n]} python3 -u finetune_shared.py \
    --dataset "$DS" --parts $PARTS --models EEGDnet --noise-types "$n" \
    --max-windows $MAXWIN --epochs $EPOCHS --tag "$TAG" --device cuda:0 \
    > "logs/shared_${TAG}_${n}.log" 2>&1 &
  echo "[shiv]   $n -> GPU${GPU[$n]} pid $!"
done
wait
echo "[shiv] training done at $(date -Is)"
ls -la "/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned/emotion_${DS}_shared_${TAG}/" 2>/dev/null

AVAIL_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo)
if [ "$AVAIL_GB" -lt 20 ]; then
  echo "[shiv] readout deferred: only ${AVAIL_GB} GB available"
  exit 1
fi

echo "[shiv] readout at $(date -Is)"
bash readout_shared_full.sh "$TAG" "$DS"
echo "[shiv] ALL DONE at $(date -Is)"
