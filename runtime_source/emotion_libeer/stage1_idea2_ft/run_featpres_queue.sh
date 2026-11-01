#!/usr/bin/env bash
# Feature-preserving fine-tuning queue: one (part, model, noise) job per step,
# sharded across GPUs.  Resumable -- finetune_featpres.py skips a checkpoint
# that already exists, so a re-run only fills the gaps.
#
# Usage:
#   bash run_featpres_queue.sh <tag> <lam-band> <lam-id> <gpu> <parts...>
# e.g.
#   bash run_featpres_queue.sh fp0.05 0.05 1.0 1 $(seq 1 15)   &
#   bash run_featpres_queue.sh fp0.05 0.05 1.0 3 $(seq 16 30)  &
#   bash run_featpres_queue.sh fp0.05 0.05 1.0 1 $(seq 31 45)  &
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:?usage: run_featpres_queue.sh <tag> <lam-band> <lam-id> <gpu> <parts...>}"
LAM_BAND="${2:?}"; LAM_ID="${3:?}"; GPU="${4:?}"; shift 4
PARTS="$*"
[ -z "$PARTS" ] && { echo "no parts given"; exit 1; }

MODELS="${MODELS:-EEGDnet CT_DCENet}"
NOISES="${NOISES:-EMG}"
EPOCHS="${EPOCHS:-15}"
# Optional per-band weights (delta theta alpha beta gamma).  The informative-part
# band attribution says gamma (31-50 Hz) alone carries essentially all of the
# denoiser-induced damage, so a gamma-heavy arm is worth having.
BANDW="${BANDW:-}"
LOGDIR="${LOGDIR:-$HERE/logs}"
mkdir -p "$LOGDIR"

cd "$HERE" || exit 1
for P in $PARTS; do
  for N in $NOISES; do
    for M in $MODELS; do
      CK="$HERE/../../denoisers/checkpoints_finetuned/emotion_seed_p${P}_${TAG}/${N}_${M}_finetuned.pkl"
      [ -s "$CK" ] && { echo "skip p$P $M/$N"; continue; }
      LOG="$LOGDIR/fp_${TAG}_p${P}_${M}_${N}.log"
      env CUDA_VISIBLE_DEVICES="$GPU" python3 finetune_featpres.py \
        --parts "$P" --models "$M" --noise-types "$N" --epochs "$EPOCHS" \
        --lam-band "$LAM_BAND" --lam-id "$LAM_ID" --tag "$TAG" --device cuda:0 \
        ${BANDW:+--band-weights $BANDW} \
        > "$LOG" 2>&1
      echo "done p$P $M/$N -> $(tail -1 "$LOG")"
    done
  done
done
echo "[queue tag=$TAG gpu=$GPU] DONE"
