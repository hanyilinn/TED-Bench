"""Conservative server cleanup: exact empty failed dirs and regenerable bytecode.

No dataset, waveform, checkpoint, result, log, source, backup or credential is a
deletion candidate. A failed score is scientific evidence, not disposable data.
"""
import argparse,datetime,json,os
from pathlib import Path

EMPTY_FAILURES=[
 'sleep_domain_adaptation_fold04_v1.failed_valcap64_20260917',
 'sleep_domain_adaptation_fold06_v1.failed_valcap64_20260917',
 'sleep_domain_adaptation_fold04_v1.failed_valpool256_20260917',
 'sleep_domain_adaptation_fold06_v1.failed_valpool256_20260917']
CODE_ROOTS=['utils','denoisers','classifiers','evaluation','tasks']

def checked(root,path):
    if path.is_symlink() or root not in path.resolve().parents:raise ValueError('Unsafe cleanup path '+str(path))
    for p in path.parents:
        if p==root:break
        if p.is_symlink():raise ValueError('Symlink ancestor')
    return path

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args();root=a.root.resolve()
    if root.name!='09_Benchmark_EEGDenoise':raise ValueError('Wrong target project')
    import psutil
    active=[]
    for proc in psutil.process_iter(['pid','cmdline']):
        cmd=' '.join(proc.info['cmdline'] or [])
        if proc.pid!=os.getpid() and str(root) in cmd and any(t in cmd for t in ['train.py','snr_mi','snr_sleep','snr_deap','replay_mi','replay_sleep','replay_emotion','queue_deap_extension']):active.append(proc.pid)
    if active and a.apply:raise RuntimeError('Benchmark active; refuse bytecode cleanup')
    candidates=[]
    for name in EMPTY_FAILURES:
        path=checked(root,root/name)
        if path.is_dir() and not any(path.iterdir()):candidates.append({'path':str(path),'kind':'empty_failed_directory','logical_bytes':0,'allocated_bytes':path.stat().st_blocks*512})
    caches=[root/'__pycache__']
    for name in CODE_ROOTS:
        base=root/name
        if not base.exists() or base.is_symlink():continue
        for current,dirs,files in os.walk(base,followlinks=False):
            dirs[:]=[d for d in dirs if not (Path(current)/d).is_symlink() and d not in ['checkpoints','data','.git']]
            if Path(current).name=='__pycache__':caches.append(Path(current));dirs[:]=[]
    for folder in caches:
        if not folder.exists():continue
        checked(root,folder)
        for path in folder.iterdir():
            if path.is_file() and path.suffix=='.pyc' and not path.is_symlink():
                checked(root,path);s=path.stat();candidates.append({'path':str(path),'kind':'regenerable_python_bytecode','logical_bytes':s.st_size,'allocated_bytes':s.st_blocks*512})
    result={'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'root':str(root),'apply':a.apply,'candidates':candidates,'preserved':['all weights and source datasets','all scientific results including negative results and failure diagnostics','legacy float16 waveform trees: documented invalid cells exist but file-level disposability has not been established','prepared_cache_v4/v5 and sleep caches: references and links remain','all historical archives/backups and transfer credentials'],'deleted':[]}
    a.report.parent.mkdir(parents=True,exist_ok=True)
    def save():a.report.write_text(json.dumps(result,indent=2),encoding='utf-8')
    save()
    if a.apply:
        for rec in candidates:
            path=checked(root,Path(rec['path']))
            if rec['kind']=='empty_failed_directory':path.rmdir()
            else:
                if path.stat().st_size!=rec['logical_bytes']:raise ValueError('Candidate changed')
                path.unlink()
            result['deleted'].append(rec);save()
    result['deleted_logical_bytes']=sum(v['logical_bytes'] for v in result['deleted']);result['deleted_allocated_bytes']=sum(v['allocated_bytes'] for v in result['deleted']);save()
    print(json.dumps({k:v for k,v in result.items() if k not in ['candidates','deleted']},indent=2))

if __name__=='__main__':main()
