#!/usr/bin/env bash
# Full-family downstream readout for a SHARED arm: the informative parts, four
# noises, three SNRs, EEGDnet, both classifiers.
#
#   bash readout_shared_full.sh <shared-tag> [dataset] [probe-clf]
#     dataset    default seed    ('seed' | 'seediv')
#     probe-clf  default DGCNN   which classifier's probe selects the parts
#
# This is the generalised form of readout_shared_sh8k_full.sh, which produced
# the first A1 pass on this arm (section 3.13 of EMOTION_MI_PARITY_OBJECTIVE.md:
# GCBNet/ECG +12.08 pp against a bar of +9.38, p_holm 0.0019 over 20 tests).
# That script's header is the record of that run; this one is what further
# shared tags are read with, so the two must not drift -- only the tag and the
# GPU line differ.
#
# --shared on both stages: prep_ft_features.py writes feature tag
# "shared_<tag>" instead of "p{p}_<tag>", and eval_downstream_pilot.py reads it.
# The CSV *condition* label is still ft{tag}_..., so pooled_a1.py --tags <tag>
# consumes the readout unchanged.
#
# Stage 2 is inference only whenever the frozen_clean decoders are already in
# results/decoder_cache (keyed on the training-code fingerprint), which is why
# the sh8k readout took 67 s for 30 parts x 2 classifiers.
#
# 2026-09-12: the part list and the shards are now DERIVED, not listed
# -------------------------------------------------------------------
# This script used to open with ten literal shards ("3 5 6" "8 9 10" ...), i.e.
# SEED's 30 informative parts written down as a constant -- the seventh instance
# of the per-dataset-constant defect family of section 3.17.  It was wrong for
# SEED-IV in the sharpest way: the rule is a function of the dataset AND the
# probe classifier, and SEED-IV/DGCNN selects 23 parts (2, 4, 6, 9, 13, 15, 17,
# 19, 20, 21, 23, 27, 29, 30, 33, 34, 35, 36, 37, 38, 40, 42, 45), of which the
# SEED literal covers only some -- so reusing the literal would have read a
# SEED-IV arm out on parts chosen by SEED's degeneracy map.
#
# informative_parts.py implements the rule once and asserts it reproduces
# SEED's 30 under DGCNN, which is what licenses deriving rather than listing.
# For --dataset seed the derivation is byte-identical to the literal it
# replaced, in the same ascending order, so every existing shard, out-tag and
# CSV filename is unchanged.
#
# The tag must be DATASET-UNIQUE, and that is not optional
# -------------------------------------------------------
# The readout CSV has no `dataset` column (eval_downstream_pilot.py writes
# part,clf,condition,acc,macro_f1) and summarize_arms.load_arm() globs *every*
# downstream_pilot_*.csv and selects on the `ft{tag}_...` condition label.  Part
# indices run 1..45 on both datasets, so reusing one tag across SEED and SEED-IV
# would put two different readings of part p into one arm.  load_arm does raise
# on conflicting values for the same (part,clf,denoiser), so this fails loudly
# rather than silently -- but a collision detector is not a design.  Give the
# SEED-IV arm its own tag.  The out-tag below also carries a dataset suffix so
# the CSV *files* cannot overwrite each other, which is necessary but not
# sufficient.  The real fix is a `dataset` column, and it is deliberately not
# done here: eval_downstream_pilot.py is inside the decoder-cache code
# fingerprint, so editing it retires all 60 cached frozen_clean decoders
# (~2.8 h to retrain) -- a change to make on purpose, not as a side effect.
set -u
TAG="${1:?usage: readout_shared_full.sh <shared-tag> [dataset] [probe-clf]}"
DS="${2:-seed}"
PROBE_CLF="${3:-DGCNN}"
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
CKPT=/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned
ANALYSIS=/data2/ylhan2026/09_Benchmark_EEGDenoise/analysis_emotion_artifact_eval/emotion_mi_parity
FEAT=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_features_v1$([ "$DS" = seed ] && echo '' || echo "_$DS")
GRID=$([ "$DS" = seed ] && echo ../../results_emotion_artifact5 || echo ../../results_seediv_artifact5)
DEN=EEGDnet
NOISES="EOG EMG ECG motion"
SNRS="-5 0 5"
CHUNK=3
cd "$HERE" || exit 1

PARTS=$(python3 "$ANALYSIS/informative_parts.py" --dataset "$DS" \
          --clf "$PROBE_CLF" --print-parts) || exit 1
[[ -n "$PARTS" ]] || { echo "[$TAG] no informative parts for $DS/$PROBE_CLF"; exit 1; }
read -r -a PARTS_ARR <<< "$PARTS"
N=${#PARTS_ARR[@]}

# Ten shards of three for SEED's 30; ceil(N/3) generally.  One formula, so the
# shard count cannot drift from the part count.
PREP_SHARDS=()
for ((i=0; i<N; i+=CHUNK)); do
  PREP_SHARDS+=("$(printf '%s ' "${PARTS_ARR[@]:i:CHUNK}")")
done
EVAL_SHARDS=("${PREP_SHARDS[@]}")
ALL_PARTS=" $PARTS"
echo "[$TAG] dataset=$DS probe=$PROBE_CLF: $N informative parts in "
echo "[$TAG]   ${#PREP_SHARDS[@]} shards of <=$CHUNK: ${PREP_SHARDS[*]}"

# Output-tag suffix.  Empty for SEED so every existing readout filename is
# character-for-character what it was; `_<dataset>` otherwise, with the
# underscore so `<tag>e1` can never be a prefix-match for `<tag>_seedive1`.
DSSUF=$([ "$DS" = seed ] && echo '' || echo "_$DS")
OUTBASE="_${TAG}${DSSUF}"

# GPU0 and GPU1 each hold a sleep Phase-2 job; GPU3 holds a third.  GPU2 is the
# idle one.  Stage 1 is memory-limited rather than compute-limited, so it goes
# on 2 and 3 (2 is free, 3 has spare capacity).  Override with GPUS="0 1".
GPUS=(${GPUS:-2 3})

echo "[$TAG] barrier: 4 $DEN checkpoints"
for _ in $(seq 1 720); do
  have=0
  for n in $NOISES; do
    [[ -s "$CKPT/emotion_${DS}_shared_${TAG}/${n}_${DEN}_finetuned.pkl" ]] && have=$((have+1))
  done
  [[ "$have" -eq 4 ]] && break
  sleep 60
done
echo "[$TAG] barrier: $have/4 checkpoints at $(date -Is)"
[[ "$have" -eq 4 ]] || { echo "[$TAG] incomplete after 12h; stopping"; exit 1; }

echo "[$TAG] stage 1: materialise shared ft features (${#PREP_SHARDS[@]} shards) at $(date -Is)"
i=0
for SP in "${PREP_SHARDS[@]}"; do
  env CUDA_VISIBLE_DEVICES=${GPUS[$(( i % ${#GPUS[@]} ))]} python3 -u prep_ft_features.py \
    --dataset "$DS" --parts $SP --shared --tag "$TAG" --noise-types $NOISES \
    --denoisers $DEN --snr $SNRS --device cuda:0 \
    > "logs/prep_shared_${TAG}${DSSUF}s$((i+1)).log" 2>&1 &
  i=$((i+1))
done
echo "[$TAG] launched $i prep shards"
wait
echo "[$TAG] stage 1 done at $(date -Is)"
# Expected count is DERIVED, not a constant: the shared feature tags hold this
# arm's TEST trials only, and SEED contributes 3 per part while SEED-IV
# contributes 4 (splits.json).  "1080" was SEED's answer written down as a
# number, which is section 3.17's defect one more time.
EXPECT=$(python3 - "$DS" "${PARTS_ARR[@]}" <<'PY'
import json, sys
from pathlib import Path
ds, parts = sys.argv[1], [int(p) for p in sys.argv[2:]]
splits = json.loads(Path(f'corpus/{ds}/splits.json').read_text())
n = sum(len(splits[str(p)]['test_trials']) for p in parts)
print(n * 12)
PY
)
n=$(find $FEAT -maxdepth 2 -path "*ft_shared_${TAG}_${DEN}_*" -name '*.npy' | wc -l)
echo "[$TAG] shared feature files now: $n/$EXPECT"
[[ "$n" -eq "$EXPECT" ]] || echo "[$TAG] WARNING: expected $EXPECT"

echo "[$TAG] stage 2: downstream readout (${#EVAL_SHARDS[@]} shards x 2 clf) at $(date -Is)"
i=0
j=0
for SP in "${EVAL_SHARDS[@]}"; do
  for CLF in DGCNN GCBNet; do
    env CUDA_VISIBLE_DEVICES=${GPUS[$(( j % ${#GPUS[@]} ))]} python3 -u eval_downstream_pilot.py \
      --dataset "$DS" --model "$CLF" --parts $SP --shared --ft-tag "$TAG" \
      --denoisers $DEN --noise-types $NOISES --snr $SNRS \
      --out-tag "${OUTBASE}e$((i+1))" \
      > "logs/down_${TAG}${DSSUF}e$((i+1))_${CLF}.log" 2>&1 &
    j=$((j+1))
  done
  i=$((i+1))
done
echo "[$TAG] launched $j eval processes"
wait
echo "[$TAG] DONE at $(date -Is)"

# ---- invariant check -----------------------------------------------------
# The pilot delegates split and label construction to run_artifact_split, so its
# `clean` and `noisy_*` rows are the grid's own frozen_clean rows and must match
# bit for bit.  That is what detects a broken pairing.  Repeated accs are NOT a
# contamination signature here -- see readout_fp005_stage2.sh's header.
python3 - "$TAG" "$DS" "$GRID" "$OUTBASE" $ALL_PARTS <<'PY'
import csv, glob, json, sys
from pathlib import Path
tag, ds, grid_root, outbase = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
parts = [int(p) for p in sys.argv[5:]]
grid = {}
for mp in Path(grid_root, 'dep').glob('dep_*/manifest.json'):
    m = json.loads(mp.read_text())
    for clf in ('DGCNN', 'GCBNet'):
        grid[(m['dep_part'], clf)] = {
            k: (v['acc'], v['macro-f1'])
            for k, v in m['results'][clf]['frozen_clean'].items()}
bad = 0
for clf in ('DGCNN', 'GCBNet'):
    got = {}
    for f in glob.glob(f'results/downstream_pilot{outbase}e*_{clf}.csv'):
        for r in csv.DictReader(open(f)):
            got[(int(r['part']), r['condition'])] = (float(r['acc']),
                                                     float(r['macro_f1']))
    print(f'[check] {ds} {clf}: {len(got)} rows over '
          f'{len({p for p, _ in got})}/{len(parts)} parts')
    if {p for p, _ in got} != set(parts):
        print(f'[check] {ds} {clf}: PART MISMATCH '
              f'missing={sorted(set(parts) - {p for p, _ in got})}'); bad += 1
    for cond in ('clean',) + tuple(
            f'noisy_{n}_{s:+d}dB' for n in ('EOG', 'EMG', 'ECG', 'motion')
            for s in (-5, 0, 5)):
        diff = [p for p in parts
                if grid.get((p, clf), {}).get(cond) is not None
                and got.get((p, cond)) != grid[(p, clf)][cond]]
        if diff:
            bad += 1
            print(f'[check] {ds} {clf}: {cond}: {len(diff)} part(s) DISAGREE '
                  f'with the grid: {sorted(diff)}')
    ft = sorted({c for (p, c) in got if c.startswith(f'ft{tag}_')})
    print(f'[check] {ds} {clf}: {len(ft)} distinct ft family cells (expect 12)')
    if len(ft) != 12:
        bad += 1
# Cross-dataset tag reuse: a readout file for this tag whose rows belong to a
# DIFFERENT dataset would mean the tag is not dataset-unique.  There is no
# dataset column to test directly, so this uses the grid the `clean` row was
# just checked against: it held for this dataset and cannot hold for the other,
# so a tag reused across datasets shows up as a mismatch above, not here.  The
# check is therefore the one above -- this comment is the honest statement that
# no independent detector exists, and that is why the tag must be unique.
print('[check] INVARIANTS HOLD' if bad == 0
      else '[check] SUSPECT -- inspect above')
PY

echo "[$TAG] verdict, both classifiers (grid-dataset is not optional: without "
echo "  it the published side is read from SEED and every comparison is wrong):"
echo "  python3 $ANALYSIS/a1_family.py --clf GCBNet --grid-dataset $DS --arms${ALL_PARTS}"
echo "  # then a1_vs_published.py, a1_by_cell.py, pooled_a1.py with the same --grid-dataset $DS"
