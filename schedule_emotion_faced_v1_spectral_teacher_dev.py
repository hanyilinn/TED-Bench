"""Deterministic complete FACED development schedule, including exclusions."""

import argparse
import json
import random
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--allocation', type=Path, required=True)
    p.add_argument('--amendment', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    allocation = json.loads(a.allocation.read_text(encoding='utf-8'))
    plan = json.loads(a.amendment.read_text(encoding='utf-8'))
    subjects = allocation['development_subjects']
    families = plan['families']
    assert len(subjects) == len(set(subjects)) == 20
    assert families == ['V_TS', 'A_TS', 'V_DC', 'A_DC']
    assert plan['confirmation_access'] is False and plan['reserve_access'] is False
    jobs = [(family, sid) for family in families for sid in subjects]
    rng = random.Random(20260927)
    rng.shuffle(jobs)
    rows = [{'order': i, 'family': family, 'subject': sid, 'gpu': i % 4}
            for i, (family, sid) in enumerate(jobs)]
    assert len(rows) == len({(r['family'], r['subject']) for r in rows}) == 80
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps({'amendment_id': plan['amendment_id'],
                                    'seed': 20260927, 'jobs': rows}, indent=2), encoding='utf-8')
    for row in rows:
        print(row['subject'], row['family'], row['gpu'])


if __name__ == '__main__':
    main()
