"""Four-GPU MI control replay queue with durable logs and failure accounting."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('--project-root',type=Path,required=True); p.add_argument('--output-root',type=Path,required=True); p.add_argument('--gpus',nargs='+',default=['0','1','2','3']); p.add_argument('--limit',type=int); a=p.parse_args()
    root=a.project_root.resolve(); out=a.output_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(out/'queue.lock').open('a+'); fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[]
    for name in ['results_mi_v2_artifact_eval','results_mi_v2_artifact_eval_5den']:
        for src in sorted((root/name).glob('*/*/*/manifest.json')):
            target=out/name/src.relative_to(root/name)
            if target.exists() and json.loads(target.read_text()).get('status')=='complete': continue
            jobs.append((src,target))
    if a.limit: jobs=jobs[:a.limit]
    active={}; finished=[]; failed=[]; aborted=[]
    def status():
        value={'pending':len(jobs),'running':{g:{'pid':v[0].pid,'source':str(v[2])} for g,v in active.items()},'complete':finished,'failed':failed,'not_started':aborted,'updated_at':time.time()}
        temp=out/'queue_status.tmp'; temp.write_text(json.dumps(value,indent=2)); temp.replace(out/'queue_status.json')
    while jobs or active:
        if (out/'STOP_AFTER_CURRENT').exists():
            aborted.extend(str(src) for src,_ in jobs);jobs.clear()
        for gpu,(proc,log,src) in list(active.items()):
            if proc.poll() is not None:
                log.close(); (finished if proc.returncode==0 else failed).append({'source':str(src),'returncode':proc.returncode}); del active[gpu]
        memory=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={row.split(',')[0].strip():int(row.split(',')[1]) for row in memory.strip().splitlines()}
        for gpu in a.gpus:
            if not jobs or gpu in active or free.get(gpu,0)<4500: continue
            src,target=jobs.pop(0); target.parent.mkdir(parents=True,exist_ok=True)
            log=target.with_suffix('.log').open('a')
            env=os.environ.copy(); env.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            cmd=[sys.executable,'-m','benchmark_v1.replay_mi','--project-root',str(root),'--source',str(src),'--output',str(target),'--gpu',gpu]
            proc=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,env=env)
            active[gpu]=(proc,log,src)
        status()
        # Do not repeat a systemic failure across all 154 historical shards.
        if len(failed)>=4:
            aborted.extend(str(src) for src,_ in jobs)
            jobs.clear()
        if jobs or active: time.sleep(5)
    status()
    return bool(failed)
if __name__=='__main__': raise SystemExit(main())
