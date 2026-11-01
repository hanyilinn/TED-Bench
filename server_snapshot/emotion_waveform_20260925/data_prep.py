#!/usr/bin/env python3
"""Prepare the LibEER-readable SEED DE-LDS data root for emotion baselines.

LibEER's ``data_utils/load_data.read_seed_feature`` hard-codes 45 date-named
files (3 sessions x 15 subjects) plus a ``label.mat`` inside an
``ExtractedFeatures/`` folder, and indexes the 12 per-trial feature arrays with
``keys[i*12 + fi]`` where ``fi=1`` selects ``de_LDS``.

On this server the official SEED pre-extracted features live at
``/data2/ch/emotion/data/SEED_EEG/ExtractedFeatures/`` but were renamed to the
flat convention ``{subject}_{session}.mat``.  This script symlinks each
LibEER date-name to the matching index file so the unmodified LibEER reader can
load them.

Session mapping: we verified by re-deriving DE-LDS from the raw date-named
waveforms with LibEER's own ``de_extraction``+``lds`` and correlating against
each ``{sub}_{sess}`` file; the assignment ``idx_session == LibEER session``
(chronological) reproduced a clean diagonal for subjects 1/6/15
(corr ~0.90 for the true session).  Subject-dependent aggregates are invariant
to this choice anyway; only the subject-independent run (session 1) depends on
it.
"""
from __future__ import annotations

import json
from pathlib import Path

# LibEER date names, rows = sessions 1..3, columns = subjects 1..15.
LIBEER_DATES = [
    ['1_20131027.mat', '2_20140404.mat', '3_20140603.mat', '4_20140621.mat',
     '5_20140411.mat', '6_20130712.mat', '7_20131027.mat', '8_20140511.mat',
     '9_20140620.mat', '10_20131130.mat', '11_20140618.mat', '12_20131127.mat',
     '13_20140527.mat', '14_20140601.mat', '15_20130709.mat'],
    ['1_20131030.mat', '2_20140413.mat', '3_20140611.mat', '4_20140702.mat',
     '5_20140418.mat', '6_20131016.mat', '7_20131030.mat', '8_20140514.mat',
     '9_20140627.mat', '10_20131204.mat', '11_20140625.mat', '12_20131201.mat',
     '13_20140603.mat', '14_20140615.mat', '15_20131016.mat'],
    ['1_20131107.mat', '2_20140419.mat', '3_20140629.mat', '4_20140705.mat',
     '5_20140506.mat', '6_20131113.mat', '7_20131106.mat', '8_20140521.mat',
     '9_20140704.mat', '10_20131211.mat', '11_20140630.mat', '12_20131207.mat',
     '13_20140610.mat', '14_20140627.mat', '15_20131105.mat'],
]

SEED_FEATURE_SRC = Path('/data2/ch/emotion/data/SEED_EEG/ExtractedFeatures')
DATADIR = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/seed_libeer_datadir')
MAP_OUT = Path('/data2/ylhan2026/09_Benchmark_EEGDenoise/emotion_libeer/'
               'idx_to_libeer_session_mapping.json')


def main() -> None:
    out = DATADIR / 'ExtractedFeatures'
    out.mkdir(parents=True, exist_ok=True)

    mapping: dict[str, str] = {}
    n_linked = 0
    for sess in range(3):                      # LibEER session index 0..2
        for sub in range(1, 16):               # subject 1..15
            date_name = LIBEER_DATES[sess][sub - 1]
            idx_name = f'{sub}_{sess + 1}.mat'
            src = SEED_FEATURE_SRC / idx_name
            if not src.exists():
                raise FileNotFoundError(f'missing source feature file: {src}')
            link = out / date_name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(src)
            mapping[date_name] = idx_name
            n_linked += 1

    # label.mat
    label_src = SEED_FEATURE_SRC / 'label.mat'
    link = out / 'label.mat'
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(label_src)

    # sanity: every symlink resolves
    bad = [str(p) for p in out.glob('*.mat') if not p.exists()]
    if bad:
        raise RuntimeError(f'unresolved symlinks: {bad}')

    MAP_OUT.write_text(json.dumps(mapping, indent=2, sort_keys=True))
    print(f'linked {n_linked} date-named feature files + label.mat -> {out}')
    print(f'mapping written to {MAP_OUT}')
    assert n_linked == 45
    assert len(list(out.glob('*.mat'))) == 46


if __name__ == '__main__':
    main()
