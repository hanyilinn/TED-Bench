"""Create once or verify an immutable evaluation-rule digest."""
import argparse, hashlib, json
from pathlib import Path

def digest(path):
    value=json.loads(Path(path).read_text(encoding='utf-8'))
    canonical=json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(canonical).hexdigest()

def verify(path=None):
    path=Path(path) if path else Path(__file__).with_name('contract.json')
    lock=json.loads(path.with_suffix('.lock.json').read_text(encoding='utf-8'))
    actual=digest(path)
    if actual != lock['sha256']: raise ValueError('Frozen contract changed: create a separately versioned amendment, not an overwrite.')
    for amendment in path.parent.glob('amendment_*.json'):
        if '.lock.' in amendment.name:continue
        amendment_lock=amendment.with_suffix('.lock.json')
        if not amendment_lock.exists():raise ValueError('Amendment must have its own immutable lock: '+str(amendment))
        if digest(amendment)!=json.loads(amendment_lock.read_text())['sha256']:raise ValueError('Frozen amendment changed')
    return actual

def main():
    p=argparse.ArgumentParser(); p.add_argument('--create',action='store_true');p.add_argument('--create-amendment',type=Path); a=p.parse_args()
    path=Path(__file__).with_name('contract.json'); lock=path.with_suffix('.lock.json')
    if a.create:
        with lock.open('x',encoding='utf-8') as f:
            json.dump({'version':'mtb-eeg-v1-contract-20261102','sha256':digest(path),'frozen_on':'2026-11-02','scope':'rules, not completed results; retrospective historical cohort'},f,indent=2)
    if a.create_amendment:
        with a.create_amendment.with_suffix('.lock.json').open('x',encoding='utf-8') as f:
            json.dump({'sha256':digest(a.create_amendment),'frozen_on':'2026-11-02'},f,indent=2)
    print(verify(path))
if __name__=='__main__': main()
