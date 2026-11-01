#!/usr/bin/env bash
# Extend a SHARED arm's readout from the 30-part set to the four alternative
# part sets of EMOTION_MI_PARITY_OBJECTIVE.md section 3.17/3.18.
#
#   bash readout_shared_extra.sh [shared-tag] [dataset]   # sh8k seed
#
# Why
# ---
# Section 3.18 found the project's only A1 pass to be part-set dependent: on ECG
# the arm's delta is stable (+10.3 to +12.1 pp on three of four sets) but the
# bar = 2*sd/sqrt(n) moves with the subset, so it clears the bar on exactly one
# of four defensible part sets -- the 30 that section 3.4 selected, using the
# OTHER classifier's probe.  That check could only intersect each alternative set
# with the 30 already read out, which left them at 18, 17 and 9 parts instead of
# 21, 24, 16 and 12.  This script reads the missing parts so the check can be
# redone at full size.
#
# The parts read here are the ones the alternative sets need and the readout's
# own set does not cover:
#
#   base   = informative(chosen probe, DGCNN)          -- what the readout covered
#   extras = (EMG-5/DGCNN | EMG-5/GCBNet | ECG-5/DGCNN | ECG-5/GCBNet) - base
#
# For SEED that is nine parts (4, 13, 17, 19, 20, 24, 27, 35, 36).  It is
# DERIVED from informative_parts.extra_parts(), which asserts it reproduces that
# literal before printing -- the list used to be a constant here, i.e. a SEED
# answer written down, and SEED-IV's is a different ten parts.
#
# Parts are DISJOINT from the 30-part readout on purpose: load_arm() globs every
# downstream_pilot_*_<clf>.csv and selects rows by the condition pattern, so a
# second readout over new parts adds rows to the same arm without colliding, and
# a1_by_noise.py --arms <tag>:EEGDnet --parts <full set> then pools over both
# files.  An overlapping part would silently take whichever file globbed last.
#
# Cost (SEED): 9 parts x 12 cells x 3 test trials = 324 stage-1 feature files
# (~1.5 min) plus 9 parts x 2 classifiers = 18 frozen_clean decoders to train
# (the decoder cache is keyed on a hash of the train/val tensors, so these parts
# are all misses) at ~168 s each -- about 25 min sharded over two GPUs.  The
# other parts of each set are already in results/, so nothing is recomputed.
set -u
TAG="${1:-sh8k}"
DS="${2:-seed}"
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
CKPT=/data2/ylhan2026/09_Benchmark_EEGDenoise/denoisers/checkpoints_finetuned
ANALYSIS=/data2/ylhan2026/09_Benchmark_EEGDenoise/analysis_emotion_artifact_eval/emotion_mi_parity
FEAT=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_features_v1$([ "$DS" = seed ] && echo '' || echo "_$DS")
DEN=EEGDnet
NOISES="EOG EMG ECG motion"
SNRS="-5 0 5"
CHUNK=3
# Output-tag suffix, same convention as readout_shared_full.sh: empty for
# SEED (so existing filenames are unchanged), `_<dataset>` otherwise, with
# the underscore so `<tag>x1` can never prefix-match `<tag>_seedivx1`.
DSSUF=$([ "$DS" = seed ] && echo '' || echo "_$DS")
OUTBASE="_${TAG}${DSSUF}"
cd "$HERE" || exit 1

# DERIVED, not listed (2026-09-12).  This was a hand-computed record of
# `informative_parts.extra_parts()` -- the union of section 3.18's four
# alternative part sets minus the readout's own set -- and it was a SEED answer
# written down as a constant, the tenth instance of the family of section 3.17.
# The rule now lives in one place and asserts it reproduces the literal
# `4 13 17 19 20 24 27 35 36` for SEED before printing anything, so deriving is
# licensed rather than assumed.  SEED-IV's extra set is a different 10 parts.
read -r -a EXTRA <<< "$(python3 "$ANALYSIS/informative_parts.py" \
  --dataset "$DS" --print-extra)"
[[ "${#EXTRA[@]}" -gt 0 ]] || { echo "[extra:$TAG] empty extra set for $DS"; exit 1; }

# Shards are ceil(N/3) chunks of the derived list, in the order it comes out --
# the same formula readout_shared_full.sh uses, so the grouping cannot drift
# from the list.  Stage 1 is memory-limited (it holds the 62ch trial at 256 Hz
# plus the window stack), so it goes on the idle GPUs; stage 2 trains decoders
# and is compute-limited, so it gets the same two.
SHARDS=()
for ((i=0; i<${#EXTRA[@]}; i+=CHUNK)); do
  SHARDS+=("$(printf '%s ' "${EXTRA[@]:i:CHUNK}")")
done
GPUS=(${GPUS:-0 1})
ALL=""
for s in "${SHARDS[@]}"; do ALL="$ALL $s"; done
echo "[extra:$TAG] dataset=$DS: ${#EXTRA[@]} extra parts in ${#SHARDS[@]} shards:" \
     "${EXTRA[*]}"

echo "[extra:$TAG] barrier: 4 $DEN checkpoints"
for _ in $(seq 1 720); do
  have=0
  for n in $NOISES; do
    [[ -s "$CKPT/emotion_${DS}_shared_${TAG}/${n}_${DEN}_finetuned.pkl" ]] \
      && have=$((have+1))
  done
  [[ "$have" -eq 4 ]] && break
  sleep 60
done
[[ "$have" -eq 4 ]] || { echo "[extra:$TAG] incomplete after 12h; stopping"; exit 1; }

echo "[extra:$TAG] stage 1: features for ${#EXTRA[@]} extra parts at $(date -Is)"
i=0
for SP in "${SHARDS[@]}"; do
  env CUDA_VISIBLE_DEVICES=${GPUS[$(( i % ${#GPUS[@]} ))]} python3 -u prep_ft_features.py \
    --dataset "$DS" --parts $SP --shared --tag "$TAG" --noise-types $NOISES \
    --denoisers $DEN --snr $SNRS --device cuda:0 \
    > "logs/prep_shared_${TAG}${DSSUF}x$((i+1)).log" 2>&1 &
  i=$((i+1))
done
wait
echo "[extra:$TAG] stage 1 done at $(date -Is)"
# Expected count is per-part and derived, not a constant: the shared feature
# tags hold this arm's TEST trials only, and SEED contributes 3 per part while
# SEED-IV contributes 4 (splits.json).  A hardcoded total is the per-dataset
# constant defect of section 3.17 one step further on.
python3 - "$DS" "${EXTRA[@]}" <<'PY'
import json, sys
from pathlib import Path
ds, parts = sys.argv[1], [int(p) for p in sys.argv[2:]]
splits = json.loads(Path(f'corpus/{ds}/splits.json').read_text())
n = sum(len(splits[str(p)]['test_trials']) for p in parts)
print(f'[extra] {len(parts)} parts x 4 noises x 3 SNRs x {n // len(parts)} '
      f'test trials = {n * 12} feature files expected')
PY
# The feature tag does not carry the part, so this count is the arm's whole
# total (the readout's own parts plus these), not the increment -- the derived
# number above is the increment.  The whole-arm expectation is derived from
# splits.json over the union of the two part sets, for the same reason every
# other count here is: "1080 + 324 = 1404" was SEED's answer written as
# arithmetic, and SEED-IV's is a different number.
WHOLE=$(python3 - "$DS" "${EXTRA[@]}" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, '/data2/ylhan2026/09_Benchmark_EEGDenoise/'
                   'analysis_emotion_artifact_eval/emotion_mi_parity')
from informative_parts import PROBE_CELL, informative
ds, extra = sys.argv[1], [int(p) for p in sys.argv[2:]]
base = [r['part'] for r in informative(ds, 'DGCNN', PROBE_CELL)
        if r['informative']]
splits = json.loads(Path(f'corpus/{ds}/splits.json').read_text())
n = sum(len(splits[str(p)]['test_trials']) for p in sorted(set(base) | set(extra)))
print(n * 12)
PY
)
n=$(find $FEAT -maxdepth 2 -path "*ft_shared_${TAG}_${DEN}_*" -name '*.npy' | wc -l)
echo "[extra:$TAG] shared feature files for the whole arm now: $n (expected $WHOLE)"
[[ "$n" -eq "$WHOLE" ]] || echo "[extra:$TAG] NOTE: $n != $WHOLE -- expected only" \
  "if the readout's own parts were materialised first"

echo "[extra:$TAG] stage 2: downstream readout at $(date -Is)"
j=0
for SP in "${SHARDS[@]}"; do
  for CLF in DGCNN GCBNet; do
    env CUDA_VISIBLE_DEVICES=${GPUS[$(( j % ${#GPUS[@]} ))]} python3 -u eval_downstream_pilot.py \
      --dataset "$DS" --model "$CLF" --parts $SP --shared --ft-tag "$TAG" \
      --denoisers $DEN --noise-types $NOISES --snr $SNRS \
      --out-tag "${OUTBASE}x$((j+1))" \
      > "logs/down_${TAG}${DSSUF}x$((j+1))_${CLF}.log" 2>&1 &
    j=$((j+1))
  done
done
wait
echo "[extra:$TAG] DONE at $(date -Is)"

# ---- invariant check, same contract as readout_shared_full.sh --------------
# The `clean` and `noisy_*` rows must be EXACT against the grid on these parts
# too: the readout delegates split and label construction to run_artifact_split,
# so they are the grid's own frozen_clean rows.  A disagreement here means the
# new parts were paired with the wrong split, which would invalidate the whole
# point of extending the set.
GRID=$([[ "$DS" == seed ]] && echo ../../results_emotion_artifact5 \
       || echo ../../results_seediv_artifact5)
python3 - "$DS" "$GRID" "$TAG" "$DSSUF" $ALL <<'PY'
import csv, glob, json, sys
from pathlib import Path
ds, grid_root, ds_tag, dssuf = (sys.argv[1], sys.argv[2], sys.argv[3],
                                sys.argv[4])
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
    for f in glob.glob(f'results/downstream_pilot_{ds_tag}{dssuf}x*_{clf}.csv'):
        for r in csv.DictReader(open(f)):
            got[(int(r['part']), r['condition'])] = (float(r['acc']),
                                                     float(r['macro_f1']))
    have = {p for p, _ in got}
    print(f'[check] {ds} {clf}: {len(got)} rows over {len(have)}/{len(parts)} parts')
    if have != set(parts):
        print(f'[check] {ds} {clf}: PART MISMATCH missing='
              f'{sorted(set(parts) - have)} extra={sorted(have - set(parts))}')
        bad += 1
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
    ft = sorted({c for (p, c) in got if c.startswith('ft')})
    print(f'[check] {ds} {clf}: {len(ft)} distinct ft cells (expect 12)')
    if len(ft) != 12:
        bad += 1
print('[check] INVARIANTS HOLD' if bad == 0
      else '[check] SUSPECT -- inspect above')
PY

echo "[extra:$TAG] now re-run section 3.18's four-set check at full size:"
echo "  python3 ../../analysis_emotion_artifact_eval/emotion_mi_parity/a1_by_noise.py \\"
echo "    --clf GCBNet --arms ${TAG}:${DEN} --parts <21 or 24 or 16 or 12 parts>"
