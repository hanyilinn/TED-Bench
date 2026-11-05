"""Frozen, additive SNR extension: helpers shared by CPU audit and GPU workers."""
import argparse, os, time
from pathlib import Path
from benchmark_v1.control_common import read, atomic, file_sha

SPEC=Path(__file__).with_name('snr_extension.json')

def spec():
    p=read(SPEC)
    if file_sha(SPEC)!=read(SPEC.with_suffix('.lock.json'))['sha256']:raise ValueError('SNR specification changed')
    if set(p['new_snr_db'])&set(p['reuse_snr_db']) or sorted(p['new_snr_db']+p['reuse_snr_db'])!=list(range(-7,3)):raise ValueError('SNR partition')
    return p

def verify_files(files):
    for path,sha in files.items():
        if file_sha(path)!=sha:raise ValueError('Frozen input changed: '+str(path))

def arguments():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',default='0');return p.parse_args()

def begin(a):
    import fcntl
    spec();r=read(a.registry)
    if r['spec_sha256']!=file_sha(SPEC):raise ValueError('Wrong registry spec')
    j=next(j for j in r['jobs'] if j['id']==a.job)
    verify_files(r['code']);verify_files(r['assets']);verify_files(j['assets'])
    a.output.parent.mkdir(parents=True,exist_ok=True)
    lock=a.output.with_suffix('.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    ident={'registry_sha256':file_sha(a.registry),'job_id':a.job,'spec_sha256':file_sha(SPEC)}
    d=read(a.output) if a.output.exists() else {'identity':ident,'job':j,'status':'running','started_at':time.time(),'conditions':{},'parity':{}}
    if d['identity']!=ident:raise ValueError('Changed resume identity')
    atomic(a.output,d)
    return r,j,d,lock

def finish(a,d):
    expected={f'{n}_{s:.1f}dB' for n in spec()['artifacts'] for s in spec()['new_snr_db']}
    if set(d['conditions'])!=expected:raise ValueError('Incomplete SNR conditions')
    d.update(status='complete',finished_at=time.time());atomic(a.output,d)

def cache_path(cache,name):
    """Only files below this worker's dedicated cache; reject symlink escapes."""
    cache=Path(cache).resolve();p=cache/(name+'.npy')
    if cache not in p.resolve().parents or any(x.is_symlink() for x in [p,*p.parents] if x!=cache.parent):
        raise ValueError('Unsafe cache path')
    return p

def retire_cache(cache,files):
    """Delete only individually registered, unchanged generated arrays."""
    receipt=[]
    for name,sha in files.items():
        p=cache_path(cache,name)
        if not p.exists():continue  # interrupted cleanup resumes safely
        if file_sha(p)!=sha:raise ValueError('Cache changed before cleanup: '+str(p))
        receipt.append({'name':name,'sha256':sha,'bytes':p.stat().st_size});p.unlink()
    return receipt
