"""Persistent four-GPU queue for frozen sleep/emotion supplemental controls."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
from benchmark_v1.control_common import read, atomic, file_sha


def resource_slot(gpus, active, free, available_mb, workers_per_gpu, min_free_mb, reserve_host_mb, now):
    """Admit one worker at a time; reserve GPU headroom during startup."""
    if available_mb < reserve_host_mb:return None
    for gpu in gpus:
        members=[v for slot,v in active.items() if slot.split(':')[0]==gpu]
        if len(members)>=workers_per_gpu:continue
        # Loading checkpoints may precede CUDA allocations. Avoid filling a card
        # based on misleadingly empty startup memory measurements.
        if any(now-v[3]<30 for v in members):continue
        startup_reserve=sum(min_free_mb for v in members if now-v[3]<90)
        if free.get(gpu,0)-startup_reserve<min_free_mb:continue
        for index in range(workers_per_gpu):
            slot=f'{gpu}:{index}'
            if slot not in active:return slot
    return None


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--gpus',nargs='+',default=['0','1','2','3']);p.add_argument('--pilot',action='store_true')
    p.add_argument('--workers-per-gpu',type=int,default=1);p.add_argument('--min-free-gpu-mb',type=int,default=3000);p.add_argument('--reserve-host-mb',type=int,default=20000);p.add_argument('--runtime-config',type=Path)
    a=p.parse_args()
    if not 1<=a.workers_per_gpu<=4:raise ValueError('workers-per-gpu must be 1..4')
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
    active={};complete=[];failed=[];not_started=[];limit=a.workers_per_gpu
    def status():
        atomic(out/'queue_status.json',{'registry_sha256':file_sha(registry),'pilot':a.pilot,'expected_jobs':len(selected),'reused_complete':reused,'complete':complete,'pending':len(jobs),'running':{g:{'pid':v[0].pid,'job':v[2]['id'],'gpu':g.split(':')[0],'started_at':v[3]} for g,v in active.items()},'failed':failed,'not_started':not_started,'workers_per_gpu':limit,'scheduler_sha256':file_sha(__file__),'updated_at':time.time()})
    while jobs or active:
        for slot,(proc,log,job,started) in list(active.items()):
            if proc.poll() is not None:
                log.close();record={'job':job['id'],'returncode':proc.returncode}
                (complete if proc.returncode==0 else failed).append(record);del active[slot]
        if len(failed)>=4 or (out/'STOP_AFTER_CURRENT').exists():not_started.extend(j['id'] for j in jobs);jobs.clear()
        memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={r.split(',')[0].strip():int(r.split(',')[1]) for r in memory.strip().splitlines()}
        if a.runtime_config and a.runtime_config.exists():
            requested=read(a.runtime_config).get('workers_per_gpu',limit)
            if type(requested) is not int or not 1<=requested<=4:raise ValueError('Runtime workers-per-gpu must be 1..4')
            limit=requested
        available_mb=int(next(r.split()[1] for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith('MemAvailable:')))//1024
        slot=resource_slot(a.gpus,active,free,available_mb,limit,a.min_free_gpu_mb,a.reserve_host_mb,time.time()) if jobs else None
        if slot is not None:
            gpu=slot.split(':')[0]
            job=jobs.pop(0);dest=out/job['id']/'manifest.json';dest.parent.mkdir(parents=True,exist_ok=True);log=dest.with_suffix('.log').open('a')
            cmd=[sys.executable,'-m','benchmark_v1.replay_'+job['task'],'--registry',str(registry),'--job',job['id'],'--output',str(dest),'--gpu',gpu]
            if a.pilot:cmd.append('--pilot')
            env=os.environ.copy();env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            proc=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,env=env)
            active[slot]=(proc,log,job,time.time())
        status()
        if jobs or active:time.sleep(5)
    status()
    if not a.pilot and not failed and not not_started:
        from benchmark_v1.accept_controls import validate
        acceptance=validate(registry,out)
        if acceptance['errors']:raise RuntimeError('Final control coverage failed; see acceptance.json')
    return bool(failed)


if __name__=='__main__':raise SystemExit(main())
