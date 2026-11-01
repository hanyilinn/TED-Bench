#!/usr/bin/env bash
# End-to-end Stage-1 readout for one fine-tune tag.
#
#   bash readout_ft.sh <tag> <gpu> <parts...>
#
# Two stages, both resumable:
#   1. prep_ft_features.py   -- denoise each part's TEST trials with that part's
#      fine-tuned checkpoint and cache the DE-LDS features under ft_p{p}<tag>_*.
#   2. eval_downstream_pilot -- train the frozen_clean decoder on the part's
#      train windows (bit-identical to the published grid) and re-read the SAME
#      model on every cached test condition.
#
# Both stages read the split through run_artifact_split's own helpers, so the
# numbers are directly comparable to paper_baselines/emotion_artifact/long_dep.csv.
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:?usage: readout_ft.sh <tag> <gpu> <parts...>}"; GPU="${2:?}"; shift 2
PARTS="$*"
[ -z "$PARTS" ] && { echo "no parts given"; exit 1; }

NOISES="${NOISES:-EMG}"
MODELS="${MODELS:-EEGDnet CT_DCENet}"
SNR="${SNR:-0}"
mkdir -p "$HERE/logs" "$HERE/results"
cd "$HERE" || exit 1

echo "[readout tag=$TAG] stage 1: materialise ft features"
env CUDA_VISIBLE_DEVICES="$GPU" python3 prep_ft_features.py \
  --parts $PARTS --tag "$TAG" --noise-types $NOISES --denoisers $MODELS \
  --snr "$SNR" --device cuda:0 > "$HERE/logs/prep_ft_${TAG}.log" 2>&1
tail -2 "$HERE/logs/prep_ft_${TAG}.log"

for CLF in DGCNN GCBNet; do
  echo "[readout tag=$TAG] stage 2: downstream $CLF"
  env CUDA_VISIBLE_DEVICES="$GPU" python3 eval_downstream_pilot.py \
    --model "$CLF" --parts $PARTS --ft-tag "$TAG" --noise-types $NOISES \
    --snr "$SNR" --out-tag "_${TAG}" > "$HERE/logs/down_${TAG}_${CLF}.log" 2>&1
  tail -1 "$HERE/logs/down_${TAG}_${CLF}.log"
done
echo "[readout tag=$TAG] DONE -> results/downstream_pilot_${TAG}_{DGCNN,GCBNet}.csv"
