#!/usr/bin/env bash
set -u

ROOT=/data2/ylhan2026/09_Benchmark_EEGDenoise
cd "$ROOT"

echo '[wave-result-roots]'
find . -maxdepth 2 -type d -name '*wave*' -printf '%TY-%Tm-%Td %TH:%TM %p\n' 2>/dev/null | sort

echo '[manifest-summary]'
python3 - <<'PY'
import json
from pathlib import Path

root = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
for name in ['results_emotion_wave5', 'results_seediv_wave5',
             'results_emotion_wave4', 'results_seediv_wave4']:
    p = root / name
    if not p.exists():
        continue
    mans = list(p.rglob('manifest.json'))
    status = {}
    classifiers = {}
    nonempty = 0
    for m in mans:
        try:
            d = json.loads(m.read_text())
        except Exception as exc:
            status[f'INVALID:{type(exc).__name__}'] = status.get(f'INVALID:{type(exc).__name__}', 0) + 1
            continue
        s = str(d.get('status'))
        status[s] = status.get(s, 0) + 1
        rs = d.get('results') or {}
        if rs:
            nonempty += 1
        for k in rs:
            classifiers[k] = classifiers.get(k, 0) + 1
    print(name, 'manifests=', len(mans), 'nonempty=', nonempty,
          'status=', status, 'classifiers=', classifiers)
PY

echo '[recent-wave-results]'
find results_emotion_wave5 results_seediv_wave5 -type f -printf '%T@ %TY-%Tm-%Td %TH:%TM %s %p\n' 2>/dev/null | sort -nr | head -100

echo '[wave-caches]'
du -sh emotion_waveforms_v1 emotion_waveforms_v1_seediv emotion_waveforms_v2* emotion_waveforms_v3* 2>/dev/null || true

echo '[wave-processes]'
pgrep -af 'run_artifact_split|roll_dep_grid|run_indep_seeds|prepare_denoised_features|chain_stage4|wave' || true

echo '[runner-help]'
python3 emotion_libeer/run_artifact_split.py --help 2>&1 | head -160
