#!/usr/bin/env python3
from collections import Counter
from pathlib import Path
import re

ROOT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise')
for root_name in ['emotion_waveforms_v3_f32_residual_dev',
                  'emotion_waveforms_v3_f32_residual_dev_seediv']:
    root = ROOT / root_name
    print(f'[{root_name}]')
    for cond_name in ['noisy_EOG_+0dB', 'den_SimpleCNN_EOG_+0dB',
                      'den_EEGDnet_EOG_+0dB',
                      'ft_shared_sh8k_EEGDnet_EOG_+0dB',
                      'ft_shared_sh8kiv_EEGDnet_EOG_+0dB']:
        cond = root / cond_name
        if not cond.exists():
            continue
        by_block = Counter()
        files = sorted(cond.glob('*.npy'))
        for f in files:
            m = re.fullmatch(r'(\d+)_(\d+)_t(\d+)\.npy', f.name)
            if not m:
                raise ValueError(f.name)
            by_block[(int(m.group(1)), int(m.group(2)))] += 1
        print(cond_name, 'n=', len(files), 'blocks=', sorted(by_block.items()))
