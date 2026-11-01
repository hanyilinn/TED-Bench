#!/usr/bin/env python3
import json
import statistics
import sys

for name in sys.argv[1:]:
    m = json.load(open(name, encoding='utf-8'))
    print(name, m.get('status'))
    for clf, protocols in m.get('results', {}).items():
        cells = protocols['frozen_clean']
        clean = cells['clean']['macro-f1']
        noisy = statistics.mean(v['macro-f1'] for k, v in cells.items()
                                if k.startswith('noisy_'))
        den = statistics.mean(v['macro-f1'] for k, v in cells.items()
                              if k.startswith('den_'))
        print(clf, f'clean={clean:.4f}', f'noisy={noisy:.4f}',
              f'degradation={clean-noisy:+.4f}',
              f'full_recovery={den-noisy:+.4f}')
