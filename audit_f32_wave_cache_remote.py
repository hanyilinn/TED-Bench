#!/usr/bin/env python3
from pathlib import Path
import json
import numpy as np

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
roots = [
    ROOT / 'emotion_waveforms_v3_f32_residual_dev',
    ROOT / 'emotion_waveforms_v3_f32_residual_dev_seediv',
    ROOT / 'emotion_waveforms_v2_f32_numeric_gate',
]

for root in roots:
    if not root.exists():
        continue
    print(f'[{root.name}]')
    total = 0
    for cond in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(cond.glob('*.npy'))
        total += len(files)
        dtypes = set()
        shapes = set()
        finite = True
        minv = None
        maxv = None
        # Deterministic bounded audit: first, middle and last file per condition.
        sample = []
        if files:
            sample = [files[0], files[len(files)//2], files[-1]]
        for f in sample:
            a = np.load(f, mmap_mode='r')
            dtypes.add(str(a.dtype))
            shapes.add(tuple(a.shape))
            finite = finite and bool(np.isfinite(a).all())
            vmin = float(np.nanmin(a))
            vmax = float(np.nanmax(a))
            minv = vmin if minv is None else min(minv, vmin)
            maxv = vmax if maxv is None else max(maxv, vmax)
        print(json.dumps({
            'condition': cond.name,
            'n_files': len(files),
            'sample_dtypes': sorted(dtypes),
            'sample_shapes': sorted(shapes),
            'sample_finite': finite,
            'sample_min': minv,
            'sample_max': maxv,
        }, sort_keys=True))
    print('TOTAL', total)
