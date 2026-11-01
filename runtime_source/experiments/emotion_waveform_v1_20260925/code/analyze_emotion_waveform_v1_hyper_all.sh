#!/usr/bin/env bash
set -euo pipefail

EXP=/data2/ylhan2026/09_Benchmark_EEGDenoise/experiments/emotion_waveform_v1_20260925

for tag in lr3e-4_bs16 lr3e-4_bs32 lr1e-3_bs32; do
  python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
    --source-root "$EXP/results_dev_hyper_TSception_${tag}" \
    --alpha-root "$EXP/results_dev_hyper_alpha_TSception_${tag}" \
    --out-dir "$EXP/analysis_dev_hyper_TSception_${tag}" \
    --classifiers TSception
done

for tag in lr3e-4_bs32 lr3e-4_bs64 lr1e-3_bs64; do
  python3 "$EXP/code/analyze_emotion_waveform_v1_dev.py" \
    --source-root "$EXP/results_dev_hyper_DeepConvNet_${tag}" \
    --alpha-root "$EXP/results_dev_hyper_alpha_DeepConvNet_${tag}" \
    --out-dir "$EXP/analysis_dev_hyper_DeepConvNet_${tag}" \
    --classifiers DeepConvNet
done

python3 - "$EXP" <<'PY'
import json
import pathlib
import sys

exp = pathlib.Path(sys.argv[1])
candidates = []
for path in sorted(exp.glob('analysis_dev_hyper_*/summary.json')):
    data = json.loads(path.read_text())
    for row in data['aggregates']:
        row = dict(row)
        row['source_analysis'] = str(path)
        row['source_root'] = str(pathlib.Path(str(path).replace(
            'analysis_dev_hyper_', 'results_dev_hyper_')).parent)
        row['alpha_root'] = str(pathlib.Path(str(path).replace(
            'analysis_dev_hyper_', 'results_dev_hyper_alpha_')).parent)
        candidates.append(row)

selected = {}
for clf in ('TSception', 'DeepConvNet'):
    pool = [x for x in candidates if x['classifier'] == clf]
    eligible = [x for x in pool if x['clean']['mean'] >= .45 and
                x['degradation']['mean'] >= .03]
    choose = eligible or pool
    selected[clf] = max(
        choose,
        key=lambda x: (x['development_gate_pass'],
                       x['recovery']['mean'],
                       x['clean']['mean'], -x['alpha']))

out = {
    'development_only': True,
    'selection_rule': ('among clean/degradation-eligible hyperparameter '
                       'candidates prefer full gate, then recovery, clean, '
                       'and smaller alpha'),
    'selected': selected,
    'any_gate_pass': any(x['development_gate_pass'] for x in selected.values()),
    'both_gate_pass': all(x['development_gate_pass'] for x in selected.values()),
}
(exp / 'selected_dev_hyper.json').write_text(
    json.dumps(out, indent=2), encoding='utf-8')
print(json.dumps(out, indent=2))
PY
