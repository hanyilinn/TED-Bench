#!/usr/bin/env bash
# GPU-gated, resumable scale-out for the feature-preserving fine-tune arms.
#
#   bash run_featpres_sharded.sh <tag> <lam-band> <lam-id> [band-weights...]
#
# Same discipline as scripts/run_mi_v2_artifact_eval_5den_queue.sh: one task per
# (part, denoiser, noise), a free-memory + utilisation gate re-checked before
# every launch, one flock per GPU slot so two workers never share a card slot,
# and a per-task state file under queue_featpres/state/.
#
# Resumable by construction: a task whose checkpoint already exists and is
# non-empty is skipped, so re-running after an interruption only fills gaps.
# That skip is why the run must be re-launched once more after any external
# deletion of a checkpoint -- the skip test reads the file system at launch
# time, not the state file.
#
# Environment (all optional):
#   PARTS            parts to run            (default: the 30 informative dep parts)
#   MODELS           default "EEGDnet CT_DCENet"
#   NOISES           default "EMG motion"
#   EPOCHS           default 15
#   GPU_LIST         default "0 1 2 3"
#   WORKERS          default 4
#   SLOTS_PER_GPU    default 2
#   MIN_FREE_MIB     default 5000
#   MAX_UTIL_PCT     default 100   (the gate exists to avoid OOM, not to idle)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TAG="${1:?usage: run_featpres_sharded.sh <tag> <lam-band> <lam-id> [bandw x5]}"
LAM_BAND="${2:?}"; LAM_ID="${3:?}"; shift 3
BANDW=("$@")

PROJ="$(cd "$HERE/../.." && pwd)"
CKPT_ROOT="$PROJ/denoisers/checkpoints_finetuned"
QUEUE_DIR="${QUEUE_DIR:-$HERE/queue_featpres}"
mkdir -p "$QUEUE_DIR/state" "$QUEUE_DIR/logs"

# The 30 informative parts (EMOTION_MI_PARITY_OBJECTIVE.md section 3.4).  The 11
# degenerate parts are excluded by default: with 3 test trials and window-level
# pooling their frozen decoders collapse to a constant, so they cannot show an
# effect either way and only add noise to a mean.
PARTS="${PARTS:-3 5 6 8 9 10 11 12 14 18 21 22 23 25 26 28 29 30 31 33 34 37 38 39 40 41 42 43 44 45}"
MODELS="${MODELS:-EEGDnet CT_DCENet}"
NOISES="${NOISES:-EMG motion}"
EPOCHS="${EPOCHS:-15}"
GPU_LIST="${GPU_LIST:-0 1 2 3}"
WORKERS="${WORKERS:-4}"
SLOTS_PER_GPU="${SLOTS_PER_GPU:-2}"
MIN_FREE_MIB="${MIN_FREE_MIB:-5000}"
MAX_UTIL_PCT="${MAX_UTIL_PCT:-100}"

task_file="$QUEUE_DIR/tasks_${TAG}.tsv"
: > "$task_file"
for P in $PARTS; do
  for N in $NOISES; do
    for M in $MODELS; do
      printf '%s\t%s\t%s\n' "$P" "$M" "$N" >> "$task_file"
    done
  done
done
echo "[shard tag=$TAG] tasks=$(wc -l < "$task_file") workers=$WORKERS gpus=$GPU_LIST slots=$SLOTS_PER_GPU"

cd "$HERE" || exit 1

run_task() {
  local part="$1" model="$2" noise="$3"
  local state="$QUEUE_DIR/state/${TAG}_p${part}_${model}_${noise}.state"
  local ck="$CKPT_ROOT/emotion_seed_p${part}_${TAG}/${noise}_${model}_finetuned.pkl"
  if [[ -s "$ck" ]]; then
    printf 'status=complete reason=checkpoint_present %s\n' "$(date -Is)" > "$state"
    return 0
  fi
  local log="$QUEUE_DIR/logs/${TAG}_p${part}_${model}_${noise}.log"
  local gpu_list=($GPU_LIST) gpu slot free util lockfile rc
  local extra=()
  (( ${#BANDW[@]} > 0 )) && extra=(--band-weights "${BANDW[@]}")
  for _ in $(seq 1 240); do
    for gpu in "${gpu_list[@]}"; do
      free=$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      util=$(nvidia-smi --id="$gpu" --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
      [[ -n "$free" && -n "$util" ]] || continue
      (( free >= MIN_FREE_MIB && util <= MAX_UTIL_PCT )) || continue
      for slot in $(seq 1 "$SLOTS_PER_GPU"); do
        lockfile="$QUEUE_DIR/gpu_${gpu}_slot_${slot}.lock"
        printf 'status=starting gpu=%s slot=%s %s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
        flock -n -E 75 "$lockfile" env CUDA_VISIBLE_DEVICES="$gpu" \
          python3 finetune_featpres.py --parts "$part" --models "$model" \
          --noise-types "$noise" --epochs "$EPOCHS" --lam-band "$LAM_BAND" \
          --lam-id "$LAM_ID" --tag "$TAG" --device cuda:0 \
          ${extra[@]+"${extra[@]}"} > "$log" 2>&1
        rc=$?
        if [[ "$rc" == "0" ]]; then
          printf 'status=complete gpu=%s slot=%s %s\n' "$gpu" "$slot" "$(date -Is)" > "$state"
          return 0
        fi
        if [[ "$rc" != "75" ]]; then
          printf 'status=failed gpu=%s slot=%s exit_code=%s %s\n' "$gpu" "$slot" "$rc" "$(date -Is)" > "$state"
          return "$rc"
        fi
      done
    done
    sleep 20
  done
  printf 'status=failed stage=gpu_wait %s\n' "$(date -Is)" > "$state"
  return 1
}

export -f run_task
export QUEUE_DIR CKPT_ROOT TAG LAM_BAND LAM_ID EPOCHS GPU_LIST WORKERS SLOTS_PER_GPU MIN_FREE_MIB MAX_UTIL_PCT HERE
export BANDW_STR="${BANDW[*]:-}"
export MODELS NOISES

# BANDW cannot be exported as an array through xargs' bash -c, so rebuild it.
run_task_wrapper() {
  local part="$1" model="$2" noise="$3"
  BANDW=()
  [[ -n "$BANDW_STR" ]] && BANDW=($BANDW_STR)
  run_task "$part" "$model" "$noise"
}
export -f run_task_wrapper

# Shuffle so the long CT_DCENet jobs do not all land at the end of the queue.
sort -k2,2r -k1,1n -o "$task_file" "$task_file"
# -d '\n' keeps whole tab-separated lines intact; the wrapper re-splits them.
xargs -P "$WORKERS" -d '\n' -I{} bash -c '
  set -- {}
  run_task_wrapper "$1" "$2" "$3" >> "$QUEUE_DIR/logs/${TAG}_driver.log" 2>&1
' _ < "$task_file"
echo "[shard tag=$TAG] DONE $(date -Is)"
