#!/usr/bin/env python3
"""Keep unique noisy-condition records from a waveform grid needs file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--inputs', type=Path, nargs='+', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    unique = {}
    for path in a.inputs:
        for row in json.loads(path.read_text(encoding='utf-8')):
            if row.get('kind') != 'noisy':
                continue
            key = (row['session0'], row['subject0'], row['trial0'],
                   row['noise'], float(row['snr']))
            unique[key] = row
    rows = [unique[key] for key in sorted(unique)]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rows, indent=2), encoding='utf-8')
    print(f'noisy needs: {len(rows)}')


if __name__ == '__main__':
    main()
