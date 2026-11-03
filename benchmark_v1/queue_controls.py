"""Persistent four-GPU queue for frozen sleep/emotion supplemental controls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from benchmark_v1.control_common import read, atomic, file_sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--gpus',nargs='+',default=['0','1','2','3']);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    import fcntl
    registry=a.registry.resolve();out=a.output_root.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'queue.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    all_jobs=read(registry)['jobs']
    sleep=[j for j in all_jobs if j['task']=='sleep'];emotion=[j for j in all_jobs if j['task']=='emotion']
    if a.pilot:
        selected=[next(j for j in sleep if j['decoder']==decoder and j['paradigm']=='cross_night') for decoder in ['AttnSleep','DeepSleepNet']]+emotion[:2]
    else:
        # Interleave tasks; a completed worker immediately takes the next shard.
        selected=[]
        attn=[j for j in sleep if j['decoder']=='AttnSleep'];dsn=[j for j in sleep if j['decoder']=='DeepSleepNet']
        for i in range(max(len(attn),len(dsn))):
            if i<len(attn):selected.append(attn[i])
            if i<len(dsn):selected.append(dsn[i])
            if i<len(emotion):selected.append(emotion[i])
    jobs=[];reused=[]
    for job in selected:
        dest=out/job['id']/'manifest.json'
        if dest.exists() and read(dest)['status']=='complete':
            if read(dest)['identity']['registry_sha256']!=file_sha(registry) or read(dest)['identity']['pilot']!=a.pilot:raise ValueError('Changed queue identity')
            reused.append(job['id'])
        else:jobs.append(job)
    active={};complete=[];failed=[];not_started=[]
    def status():
        atomic(out/'queue_status.json',{'registry_sha256':file_sha(registry),'pilot':a.pilot,'expected_jobs':len(selected),'reused_complete':reused,'complete':complete,'pending':len(jobs),'running':{g:{'pid':v[0].pid,'job':v[2]['id']} for g,v in active.items()},'failed':failed,'not_started':not_started,'updated_at':time.time()})
    while jobs or active:
        for gpu,(proc,log,job) in list(active.items()):
            if proc.poll() is not None:
                log.close();record={'job':job['id'],'returncode':proc.returncode}
                (complete if proc.returncode==0 else failed).append(record);del active[gpu]
        if len(failed)>=4 or (out/'STOP_AFTER_CURRENT').exists():not_started.extend(j['id'] for j in jobs);jobs.clear()
        memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={r.split(',')[0].strip():int(r.split(',')[1]) for r in memory.strip().splitlines()}
        for gpu in a.gpus:
            if not jobs or gpu in active or free.get(gpu,0)<7000:continue
            job=jobs.pop(0);dest=out/job['id']/'manifest.json';dest.parent.mkdir(parents=True,exist_ok=True);log=dest.with_suffix('.log').open('a')
            cmd=[sys.executable,'-m','benchmark_v1.replay_'+job['task'],'--registry',str(registry),'--job',job['id'],'--output',str(dest),'--gpu',gpu]
            if a.pilot:cmd.append('--pilot')
            env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            proc=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,env=env)
            active[gpu]=(proc,log,job)
        status()
        if jobs or active:time.sleep(5)
    status()
    if not a.pilot and not failed and not not_started:
        from benchmark_v1.accept_controls import validate
        acceptance=validate(registry,out)
        if acceptance['errors']:raise RuntimeError('Final control coverage failed; see acceptance.json')
    return bool(failed)


if __name__=='__main__':raise SystemExit(main())
