#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925
AN="$EXP/code/analyze_emotion_waveform_artifact_alpha_dev.py"

run_one() {
  local name=$1 source=$2 alpha=$3 classifier=$4
  python3 "$AN" --source-root "$source" --alpha-root "$alpha" \
    --out "$EXP/analysis_dev_artifact_${name}.json" \
    --classifiers "$classifier"
}

for norm in train_channel_z window_global_z; do
  for clf in TSception DeepConvNet; do
    run_one "preprocess_${norm}_${clf}" \
      "$EXP/results_dev_preprocess_${norm}" \
      "$EXP/results_dev_preprocess_alpha_${norm}" "$clf"
  done
done

for tag in lr3e-4_bs16 lr3e-4_bs32 lr1e-3_bs32; do
  run_one "hyper_TSception_${tag}" \
    "$EXP/results_dev_hyper_TSception_${tag}" \
    "$EXP/results_dev_hyper_alpha_TSception_${tag}" TSception
done

for tag in lr3e-4_bs32 lr3e-4_bs64 lr1e-3_bs64; do
  run_one "hyper_DeepConvNet_${tag}" \
    "$EXP/results_dev_hyper_DeepConvNet_${tag}" \
    "$EXP/results_dev_hyper_alpha_DeepConvNet_${tag}" DeepConvNet
done

python3 - "$EXP" <<'PY'
import json
import pathlib
import sys

exp = pathlib.Path(sys.argv[1])
candidates = []
for path in sorted(exp.glob('analysis_dev_artifact_*.json')):
    data = json.loads(path.read_text())
    for clf, result in data['results'].items():
        row = dict(result['overall'])
        row['classifier'] = clf
        row['alpha_by_noise'] = result['alpha_by_noise']
        row['source_analysis'] = str(path)
        stem = path.stem.removeprefix('analysis_dev_artifact_')
        if stem.startswith('preprocess_'):
            tail = stem.removeprefix('preprocess_')
            norm = tail.removesuffix('_' + clf)
            row['source_root'] = str(exp / f'results_dev_preprocess_{norm}')
            row['alpha_root'] = str(exp / f'results_dev_preprocess_alpha_{norm}')
            row['wave_norm'] = norm
            row['lr'] = 1e-3
            row['batch_size'] = 16 if clf == 'TSception' else 32
        elif stem.startswith('hyper_'):
            tag = stem.removeprefix('hyper_' + clf + '_')
            row['source_root'] = str(exp / f'results_dev_hyper_{clf}_{tag}')
            row['alpha_root'] = str(exp / f'results_dev_hyper_alpha_{clf}_{tag}')
            row['wave_norm'] = 'window_global_z'
            lr, bs = tag.removeprefix('lr').split('_bs')
            row['lr'] = float(lr)
            row['batch_size'] = int(bs)
        candidates.append(row)

selected = {}
for clf in ('TSception', 'DeepConvNet'):
    pool = [x for x in candidates if x['classifier'] == clf]
    eligible = [x for x in pool if x['mean_clean'] >= .45 and
                x['mean_degradation'] >= .03]
    choose = eligible or pool
    selected[clf] = max(
        choose,
        key=lambda x: (x['development_gate_pass'],
                       x['mean_recovery'], x['mean_clean']))

out = {
    'development_only': True,
    'secondary_rule': 'one alpha per artifact shared across SNR and denoisers',
    'selection_rule': ('among clean/degradation-eligible candidates prefer '
                       'full gate, then recovery and clean score'),
    'selected': selected,
    'any_gate_pass': any(x['development_gate_pass'] for x in selected.values()),
    'both_gate_pass': all(x['development_gate_pass'] for x in selected.values()),
}
(exp / 'selected_dev_artifact.json').write_text(
    json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
PY
