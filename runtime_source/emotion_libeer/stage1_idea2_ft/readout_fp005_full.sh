#!/usr/bin/env bash
# Full-family downstream readout for the fp0.05 arm: all 30 informative parts,
# all four noises, all three SNRs, EEGDnet only.
#
# This is the run that produces the headline A1 verdict for the arm.
# pooled_a1.py judges delta over the whole noise x SNR family against a ceiling
# and a bar recomputed on the same cells, so all 12 cells per part must exist.
#
# WHY THIS WAS REWRITTEN (2026-09-12)
# -----------------------------------
# The first version of this script said stage 1 was "CPU-bound, not GPU-bound"
# and sized the shard count off that.  That was wrong, and it was wrong in the
# expensive direction: it projected ~6 h for a stage that now takes minutes.
#
# Measured, one SEED trial / EEGDnet / EOG, on this box:
#     resample_to_256                     0.25 s
#     extract_de_lds (clean)              2.01 s
#     inject                              0.39 s
#     denoise_overlap_add               118.00 s   <-- 97% of the cell
#     extract_de_lds (denoised)           0.89 s
#     ---------------------------------------------------
#     total per cell                    121.53 s
#
# The denoise step was not slow because of FLOPs.  denoise_multichannel_ft
# loops over the 62 channels and calls the model once per channel, and
# denoise_overlap_add called it once per 512-point window -- so a single trial
# cost 235 windows x 62 channels = 14,570 forward calls, each with its own
# host<->device transfer, all queued behind ~17 other CUDA processes.  The
# arithmetic is trivial; the launch and transfer overhead was the whole cost.
#
# utils/denoising_windows.py::denoise_overlap_add now takes window_batch=N,
# which flattens (window, trial, channel) into one tall series batch.  Same
# trial: 0.17-0.27 s instead of 127.08 s, i.e. ~500x, and the two agree to
# 5.1e-07 relative (float32 rounding) -- the same operator, not an
# approximation.  End to end through prep_ft_features.py the DE-LDS features
# agree to 4.8e-07 absolute on values reaching 6.1.
#
# Because it is only float32-equal and not bit-equal, the 256 files the old
# path had already written for this arm were deleted and are being rebuilt
# here, so the arm's cache has one provenance instead of two.
#
# The old script's other recorded finding still stands: prep_ft_features.py
# used to cap the materialisation at 6 of the 12 cells (a hardcoded
# [EEGDnet|CT_DCENet] x [EOG, EMG] list), which would have quietly produced a
# 6-cell family and a verdict about a different quantity.
#
# Stage 2 is sharded for a different reason: eval_downstream_pilot trains the
# frozen_clean decoder once per (part, clf), ~168 s, so 30 parts x 2 clf is
# ~2.8 h serially.  Shards write distinct --out-tag files; load_arm() globs
# downstream_pilot_*_<clf>.csv and selects on the *condition* label, and the
# shards hold disjoint part sets, so they merge correctly and cannot collide.
#
# EEGDnet only -- that is the denoiser the primary verdict and the signal-domain
# probes are stated on; CT_DCENet is a robustness arm and would double the
# readout for no change to the verdict.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
CKPT=/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned
FEAT=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_features_v1
TAG=fp0.05
DEN=EEGDnet
NOISES="EOG EMG ECG motion"
cd "$HERE" || exit 1

# 15 shards x 2 parts, disjoint, covering the 30 informative parts exactly.
PREP_SHARDS=(
  "3 5"    "6 8"    "9 10"   "11 12"  "14 18"  "21 22"  "23 25"  "26 28"
  "29 30"  "31 33"  "34 37"  "38 39"  "40 41"  "42 43"  "44 45"
)
# 10 shards x 3 parts, disjoint, same 30 parts.
EVAL_SHARDS=(
  "3 5 6"      "8 9 10"    "11 12 14"  "18 21 22"  "23 25 26"
  "28 29 30"   "31 33 34"  "37 38 39"  "40 41 42"  "43 44 45"
)

ALL_PARTS=""
for s in "${EVAL_SHARDS[@]}"; do ALL_PARTS="$ALL_PARTS $s"; done

echo "[rd] waiting for 120 $DEN/$TAG checkpoints at $(date -Is)"
for _ in $(seq 1 720); do
  have=0
  for p in $ALL_PARTS; do
    for n in $NOISES; do
      [[ -s "$CKPT/emotion_seed_p${p}_${TAG}/${n}_${DEN}_finetuned.pkl" ]] && have=$((have+1))
    done
  done
  [[ "$have" -eq 120 ]] && break
  sleep 60
done
echo "[rd] barrier: $have/120 checkpoints present at $(date -Is)"
[[ "$have" -eq 120 ]] || { echo "[rd] incomplete after 12h; stopping"; exit 1; }

echo "[rd] stage 1: materialise ft features (${#PREP_SHARDS[@]} shards) at $(date -Is)"
i=0
for SP in "${PREP_SHARDS[@]}"; do
  # GPUs 1 and 3 only, alternating.  GPU0 is another user's.  GPU2 is excluded
  # on purpose: it runs at ~9445/10240 MiB held by other work, so a shard that
  # lands there starts with ~800 MiB and dies with CUDA OOM the moment the
  # denoiser allocates -- which is exactly what happened at 01:48 to the two
  # shards the i%3 rule put on it.  GPU1 and GPU3 have ~8 GB and ~5.8 GB free.
  env CUDA_VISIBLE_DEVICES=$(( i % 2 == 0 ? 1 : 3 )) python3 -u prep_ft_features.py \
    --parts $SP --tag "$TAG" --noise-types $NOISES \
    --denoisers $DEN --snr -5 0 5 --device cuda:0 \
    > "logs/prep_ft_${TAG}s$((i+1)).log" 2>&1 &
  i=$((i+1))
done
echo "[rd] launched $i prep shards"
wait
echo "[rd] stage 1 done at $(date -Is)"
echo "[rd] ft files now: $(find $FEAT -maxdepth 2 -path "*ft_p*_${TAG}_${DEN}_*" -name '*.npy' | wc -l)/1080"

echo "[rd] stage 2: downstream readout (${#EVAL_SHARDS[@]} shards x 2 clf) at $(date -Is)"
i=0
j=0                     # per-PROCESS counter: two processes launch per shard,
for SP in "${EVAL_SHARDS[@]}"; do   # so the shard index alone would pin both
  for CLF in DGCNN GCBNet; do       # classifiers of a shard to the same GPU.
    env CUDA_VISIBLE_DEVICES=$(( j % 2 == 0 ? 1 : 3 )) python3 -u eval_downstream_pilot.py \
      --model "$CLF" --parts $SP --ft-tag "$TAG" --denoisers $DEN \
      --noise-types $NOISES --snr -5 0 5 --out-tag "_${TAG}e$((i+1))" \
      > "logs/down_${TAG}e$((i+1))_${CLF}.log" 2>&1 &
    j=$((j+1))
  done
  i=$((i+1))
done
echo "[rd] launched $j eval processes ($i shards x2 classifiers)"
wait
echo "[rd] DONE at $(date -Is)"
echo "[rd] verdict, both classifiers:"
echo "  python3 analysis_emotion_artifact_eval/emotion_mi_parity/pooled_a1.py --tags $TAG --denoiser $DEN --parts$ALL_PARTS --noises $NOISES --snrs -5 0 5 --clf DGCNN"
echo "  ... --clf GCBNet"
