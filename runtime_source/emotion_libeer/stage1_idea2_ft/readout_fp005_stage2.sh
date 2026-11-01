#!/usr/bin/env bash
# Stage-2-only rerun of the fp0.05 downstream readout.
#
# WHY THIS EXISTS (2026-09-12)
# ---------------------------
# `eval_downstream_pilot.py` passed `ustore.make_output_dir(a, clf)` as the
# `output_dir` argument of `training.train`.  That path keys on
# (output_dir, model, setting) -- none of which vary across parts or across the
# --out-tag shards -- so every part of every shard wrote the SAME
# `checkpoint-best{metric_choose}`, and LibEER's training.train ends by
# reloading exactly that file (Trainer/training.py:61) to produce the metric it
# returns.  `readout_fp005_full.sh` runs 10 shards x 2 classifiers, i.e. 20
# processes racing on one path per classifier: a process reported a peer's
# model, or a tensor half-written by a concurrent torch.save, as its own.
#
# Measured on the quarantined run (results/_contaminated_fp0.05/): 17 of the 30
# DGCNN parts had a degenerate clean acc, and the identical value 0.3487
# appeared on 5 different parts -- impossible for independent trainings, and the
# same value the concurrent cache test produced.
#
# The fix puts the part and seed in that path (.../p{sp}_seed{seed}).  The
# EVAL_SHARDS below hold disjoint part sets, so the paths are disjoint by
# construction.  Nothing else needed changing: the decoder cache is keyed on a
# fingerprint of the training code, so the fix retired the poisoned entries
# automatically.
#
# The grid (run_artifact_split.py) was never affected -- it keys the same path
# on the split: result_dir/_ckpt/<clf>/<protocol>.
#
# Stage 1 (FT feature materialisation) is NOT redone: the 1080 ft_*.npy files
# are untouched by this bug, which lived entirely in the classifier decoder.
set -u
HERE=/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/stage1_idea2_ft
TAG=fp0.05
DEN=EEGDnet
NOISES="EOG EMG ECG motion"
cd "$HERE" || exit 1

# Same shards as readout_fp005_full.sh, same 30 informative parts.
EVAL_SHARDS=(
  "3 5 6"      "8 9 10"    "11 12 14"  "18 21 22"  "23 25 26"
  "28 29 30"   "31 33 34"  "37 38 39"  "40 41 42"  "43 44 45"
)
ALL_PARTS=""
for s in "${EVAL_SHARDS[@]}"; do ALL_PARTS="$ALL_PARTS $s"; done

# GPU3 is excluded: it is at ~100% utilisation holding ~6.8 GB for the
# finetune_shared arms.  GPU0 is currently idle but is another user's card and
# the earlier run already lost two shards to it; GPU1/GPU2 have the headroom.
GPUS=(1 2)

echo "[s2] stage 2 rerun (fixed checkpoint path) at $(date -Is)"
i=0
j=0
for SP in "${EVAL_SHARDS[@]}"; do
  for CLF in DGCNN GCBNet; do
    env CUDA_VISIBLE_DEVICES=${GPUS[$(( j % 2 ))]} python3 -u eval_downstream_pilot.py \
      --model "$CLF" --parts $SP --ft-tag "$TAG" --denoisers $DEN \
      --noise-types $NOISES --snr -5 0 5 --out-tag "_${TAG}e$((i+1))" \
      > "logs/down_${TAG}e$((i+1))_${CLF}.log" 2>&1 &
    j=$((j+1))
  done
  i=$((i+1))
done
echo "[s2] launched $j eval processes ($i shards x2 classifiers)"
wait
echo "[s2] readout DONE at $(date -Is)"

# ---- contamination check -------------------------------------------------
# The reliable detector is the invariant the pilot was built to satisfy: its
# frozen_clean@clean must equal the grid's, bit for bit (the pilot delegates
# split/label construction to run_artifact_split precisely so it cannot drift).
# A shared checkpoint path breaks exactly that equality.
#
# Do NOT use "two parts share a clean acc" as the detector.  It looks like a
# fingerprint but is not one: these classifiers are frequently near-degenerate
# (dep_6 DGCNN predicts only classes 0 and 2, never 1), and a collapsed model
# returns one fixed prediction vector for every condition, so identical accs
# across parts are genuine.  The grid itself carries 0.6543... on 14 parts and
# 1.0 on 14; a correct rerun reproduces those ties exactly.  Ties are therefore
# reported as informational only.
python3 - "$TAG" $ALL_PARTS <<'PY'
import csv, glob, json, sys
from collections import defaultdict
from pathlib import Path
tag, parts = sys.argv[1], [int(p) for p in sys.argv[2:]]
grid = {}
for mp in (Path('../../results_emotion_artifact5/dep')).glob('dep_*/manifest.json'):
    m = json.loads(mp.read_text())
    for clf in ('DGCNN', 'GCBNet'):
        c = m['results'][clf]['frozen_clean']['clean']
        grid[(m['dep_part'], clf)] = (c['acc'], c['macro-f1'])
bad = 0
for clf in ('DGCNN', 'GCBNet'):
    clean = {}
    for f in glob.glob(f'results/downstream_pilot_{tag}e*_{clf}.csv'):
        for r in csv.DictReader(open(f)):
            if r['condition'] == 'clean':
                clean[int(r['part'])] = (float(r['acc']), float(r['macro_f1']))
    print(f'[check] {clf}: {len(clean)}/{len(parts)} parts have a clean row')
    if set(clean) != set(parts):
        print(f'[check] {clf}: PART MISMATCH '
              f'missing={sorted(set(parts) - set(clean))} '
              f'extra={sorted(set(clean) - set(parts))}'); bad += 1
    diff = [p for p in clean if grid.get((p, clf)) is not None
            and clean[p] != grid[(p, clf)]]
    if diff:
        bad += 1
        print(f'[check] {clf}: {len(diff)} part(s) DISAGREE with the grid '
              f'frozen_clean@clean: {sorted(diff)}  <-- shared-checkpoint signature')
    else:
        print(f'[check] {clf}: all parts EXACT vs grid frozen_clean@clean')
    seen = defaultdict(list)
    for p, (a, _) in clean.items():
        seen[round(a, 6)].append(p)
    ties = {a: ps for a, ps in seen.items() if len(ps) > 1}
    if ties:
        print(f'[check] {clf}: (informational) repeated clean accs '
              f'{ {a: ps for a, ps in sorted(ties.items())} }')
    deg = sorted(p for p, (a, _) in clean.items() if a < 0.40)
    if deg:
        print(f'[check] {clf}: (informational) degenerate (<0.40) parts {deg}')
print('[check] CONTAMINATION-FREE' if bad == 0 else '[check] SUSPECT -- inspect above')
PY
