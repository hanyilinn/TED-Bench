"""Copy only compact development manifests for an independent local audit."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--allocation', type=Path, required=True)
    p.add_argument('--model-root', type=Path, required=True)
    p.add_argument('--baseline-root', type=Path, required=True)
    p.add_argument('--output-root', type=Path, required=True)
    a = p.parse_args()
    subjects = json.loads(a.allocation.read_text(encoding='utf-8'))['development_subjects']
    assert len(subjects) == len(set(subjects)) == 20
    manifest = {'scope': 'FACED allocated development 20 only', 'files': []}
    for family in ('V_TS', 'A_TS', 'V_DC', 'A_DC'):
        for sid in subjects:
            for lane, root in (('candidate', a.model_root), ('baseline', a.baseline_root)):
                src = root / family / sid / 'summary.json'
                if not src.is_file():
                    raise FileNotFoundError(src)
                dest = a.output_root / lane / family / f'{sid}.json'
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                manifest['files'].append({'lane': lane, 'family': family, 'subject': sid,
                                          'source': str(src), 'export': str(dest),
                                          'sha256': hashlib.sha256(src.read_bytes()).hexdigest()})
    assert len(manifest['files']) == 160
    (a.output_root / 'export_manifest.json').write_text(
        json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('exported 160 development-only JSON manifests')


if __name__ == '__main__':
    main()
