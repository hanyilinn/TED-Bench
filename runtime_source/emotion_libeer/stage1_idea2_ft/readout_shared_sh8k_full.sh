#!/usr/bin/env bash
# Full-family downstream readout for the SHARED arm (finetune_shared.py, tag
# sh8k): all 30 informative parts, four noises, three SNRs, EEGDnet only.
#
# WHY THIS ARM EXISTS (EMOTION_MI_PARITY_OBJECTIVE.md section 3.12)
# -----------------------------------------------------------------
# The per-part arm adapts a denoiser on ONE subject-session's 1004 train
# windows, and the fp0.05 full-family verdict was negative: -6.10 pp pooled on
# DGCNN (t = -3.16) and +0.85 pp on GCBNet (t = 0.44), against a bar of
# +5.12 / +6.48 pp.  Section 3.12 named two levers, and this is the first:
# train ONE EEGDnet per noise type on a union of all 45 parts' train/val
# windows (15975 strided windows here, 15.9x the per-part set) for 25 epochs
# rather than 15.  It is a *different claim* from per-part adaptation -- a
# shared SEED-adapted denoiser applied to every part -- and the two must be
# reported side by side, never averaged together.
#
# The red line holds: no part's train/val partition contains any part's test
# trials, so a denoiser trained on the union has seen no test trial of the part
# it is scored on.
#
# WHAT IS DIFFERENT FROM readout_fp005_full.sh
# --------------------------------------------
# --shared on both stages.  prep_ft_features.py writes feature tag
# "shared_sh8k" instead of "p{p}_sh8k", and eval_downstream_pilot.py reads it;
# the CSV *condition* label is still ft{tag}_... so pooled_a1.py --tags sh8k
# consumes this readout unchanged.
#
# Stage 2 is now nearly free: the 60 frozen_clean decoders (30 parts x 2
# classifiers) are all in results/decoder_cache and hit on this code
# fingerprint, so no decoder is retrained -- this run is inference only.
# Stage 1 is the cost, and only because none of the 1080 shared feature files
# exist yet.
#
# STAGE 1 TIMING, from the fp0.05 run on this box: 1080 cells through 15 shards
# took 2.4 min, i.e. ~2 s/cell once denoise_overlap_add's window_batch path
# removed the per-window-per-channel call overhead.  Shard count is set by
# memory, not by that number: WINDOW_BATCH=256 keeps EEGDnet's O(rows x 512^2)
# score tensor at ~270 MB per process, and eleven of those plus the model died
# with CUDA OOM at 2026-09-12T01:48.  Five per GPU is the measured-safe point.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
FEAT=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_features_v1
TAG=sh8k
DEN=EEGDnet
NOISES="EOG EMG ECG motion"
SNRS="-5 0 5"
cd "$HERE" || exit 1

# 10 shards x 3 parts, disjoint, covering the 30 informative parts exactly.
PREP_SHARDS=(
  "3 5 6"      "8 9 10"    "11 12 14"  "18 21 22"  "23 25 26"
  "28 29 30"   "31 33 34"  "37 38 39"  "40 41 42"  "43 44 45"
)
# Same 10 shards on the readout side; one CSV per (shard, classifier), and the
# shards hold disjoint part sets, so load_arm()'s glob-and-merge is sound.
EVAL_SHARDS=("${PREP_SHARDS[@]}")

ALL_PARTS=""
for s in "${EVAL_SHARDS[@]}"; do ALL_PARTS="$ALL_PARTS $s"; done

# GPU0 and GPU1 each hold a sleep Phase-2 job at ~75% util; GPU3 holds a third
# at ~95%.  GPU2 is the idle one.  Stage 1 is memory-limited rather than
# compute-limited, so it goes on 2 and 3 (2 is free, 3 has ~5.3 GB spare).
# GPU0/1 are left alone: they already cost the fp0.05 run two shards.
GPUS=(2 3)

echo "[sh8k] stage 1: materialise shared ft features (${#PREP_SHARDS[@]} shards) at $(date -Is)"
i=0
for SP in "${PREP_SHARDS[@]}"; do
  env CUDA_VISIBLE_DEVICES=${GPUS[$(( i % 2 ))]} python3 -u prep_ft_features.py \
    --parts $SP --shared --tag "$TAG" --noise-types $NOISES \
    --denoisers $DEN --snr $SNRS --device cuda:0 \
    > "logs/prep_shared_${TAG}s$((i+1)).log" 2>&1 &
  i=$((i+1))
done
echo "[sh8k] launched $i prep shards"
wait
echo "[sh8k] stage 1 done at $(date -Is)"
n=$(find $FEAT -maxdepth 2 -path "*ft_shared_${TAG}_${DEN}_*" -name '*.npy' | wc -l)
echo "[sh8k] shared feature files now: $n/1080"
[[ "$n" -eq 1080 ]] || echo "[sh8k] WARNING: expected 1080"

echo "[sh8k] stage 2: downstream readout (${#EVAL_SHARDS[@]} shards x 2 clf) at $(date -Is)"
i=0
j=0                     # per-PROCESS counter: two processes launch per shard,
for SP in "${EVAL_SHARDS[@]}"; do   # so the shard index alone would pin both
  for CLF in DGCNN GCBNet; do       # classifiers of a shard to the same GPU.
    env CUDA_VISIBLE_DEVICES=${GPUS[$(( j % 2 ))]} python3 -u eval_downstream_pilot.py \
      --model "$CLF" --parts $SP --shared --ft-tag "$TAG" --denoisers $DEN \
      --noise-types $NOISES --snr $SNRS --out-tag "_${TAG}e$((i+1))" \
      > "logs/down_${TAG}e$((i+1))_${CLF}.log" 2>&1 &
    j=$((j+1))
  done
  i=$((i+1))
done
echo "[sh8k] launched $j eval processes ($i shards x2 classifiers)"
wait
echo "[sh8k] DONE at $(date -Is)"

# ---- invariant check -----------------------------------------------------
# The pilot delegates split and label construction to run_artifact_split, so
# its `clean` and `noisy_*` rows are the *grid's own* frozen_clean rows and must
# match bit for bit.  That equality is what detects a broken pairing, and it is
# checked here rather than assumed.  It cannot detect a bad shared denoiser --
# nothing can, the ft_* rows are the arm -- but it does pin every row the arm
# is differenced against.
#
# Do NOT read repeated accs as contamination; see
# readout_fp005_stage2.sh's header for why those are genuine here.
python3 - "$TAG" $ALL_PARTS <<'PY'
import csv, glob, json, sys
from pathlib import Path
tag, parts = sys.argv[1], [int(p) for p in sys.argv[2:]]
grid = {}
for mp in (Path('../../results_emotion_artifact5/dep')).glob('dep_*/manifest.json'):
    m = json.loads(mp.read_text())
    for clf in ('DGCNN', 'GCBNet'):
        grid[(m['dep_part'], clf)] = {
            k: (v['acc'], v['macro-f1'])
            for k, v in m['results'][clf]['frozen_clean'].items()}
bad = 0
for clf in ('DGCNN', 'GCBNet'):
    got = {}
    for f in glob.glob(f'results/downstream_pilot_{tag}e*_{clf}.csv'):
        for r in csv.DictReader(open(f)):
            got[(int(r['part']), r['condition'])] = (float(r['acc']),
                                                     float(r['macro_f1']))
    print(f'[check] {clf}: {len(got)} rows over '
          f'{len({p for p, _ in got})}/{len(parts)} parts')
    if {p for p, _ in got} != set(parts):
        print(f'[check] {clf}: PART MISMATCH '
              f'missing={sorted(set(parts) - {p for p, _ in got})}'); bad += 1
    for cond in ('clean',) + tuple(
            f'noisy_{n}_{s:+d}dB' for n in ('EOG', 'EMG', 'ECG', 'motion')
            for s in (-5, 0, 5)):
        diff = [p for p in parts
                if grid.get((p, clf), {}).get(cond) is not None
                and got.get((p, cond)) != grid[(p, clf)][cond]]
        if diff:
            bad += 1
            print(f'[check] {clf}: {cond}: {len(diff)} part(s) DISAGREE with '
                  f'the grid: {sorted(diff)}')
    # every ft cell of the 12-cell family must be present, or pooled_a1 answers
    # a question about a smaller family
    ft = sorted({c for (p, c) in got if c.startswith(f'ft{tag}_')})
    print(f'[check] {clf}: {len(ft)} distinct ft family cells '
          f'(expect 12) -> {ft}')
    if len(ft) != 12:
        bad += 1
print('[check] INVARIANTS HOLD' if bad == 0
      else '[check] SUSPECT -- inspect above')
PY

echo "[sh8k] verdict, both classifiers:"
echo "  python3 analysis_emotion_artifact_eval/emotion_mi_parity/pooled_a1.py --tags $TAG --denoiser $DEN --parts$ALL_PARTS --noises $NOISES --snrs $SNRS --clf DGCNN"
echo "  ... --clf GCBNet"
