"""Run cache -> engineering pilot -> matched-budget training on four GPUs."""
import argparse,os,random,subprocess,sys,time
from pathlib import Path
from benchmark_v1.control_common import read,atomic,file_sha
from benchmark_v1.deap_extension import spec
from benchmark_v1.queue_controls import resource_slot

def training_jobs(p,root,pilot=False):
    jobs=[]
    for subject in p['subjects']:
        for family in p['families']:
            for seed in p['seeds']:
                for arm in p['arms']:
                    if pilot and not(subject==2 and seed==1104 and (family=='V_TS' or (family=='A_DC' and arm=='DA_WaveletBayes'))):continue
                    name=f'sub{subject:02d}/{family}/seed{seed}/{arm}'
                    jobs.append({'id':name,'subject':subject,'family':family,'seed':seed,'arm':arm,'output':root/('pilot' if pilot else 'full')/name})
    random.Random(20261104).shuffle(jobs)
    return jobs

def run_stage(stage,jobs,args):
    root=args.output_root;active={};done=[];failed=[];pending=[];gpus=['0','1','2','3']
    for j in jobs:
        mp=j['output']/'manifest.json'
        if mp.exists() and read(mp).get('status')=='complete':
            obj=read(mp)
            if obj['identity']['registry_sha256']!=file_sha(args.registry):raise ValueError('Completed shard identity differs')
            done.append(j['id'])
        else:pending.append(j)
    while active or pending:
        for slot,(proc,log,j,started) in list(active.items()):
            if proc.poll() is not None:
                log.close()
                if proc.returncode==0:done.append(j['id'])
                else:failed.append({'job':j['id'],'returncode':proc.returncode})
                del active[slot]
        stopped=len(failed)>=4 or (root/'STOP_AFTER_CURRENT').exists()
        mem=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        free={s.split(',')[0].strip():int(s.split(',')[1]) for s in mem.strip().splitlines()}
        ram=int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))//1024
        limit=args.workers_per_gpu
        config=root/'runtime_resources.json'
        if config.exists():limit=read(config)['workers_per_gpu']
        if type(limit)!=int or not 1<=limit<=4:raise ValueError('Invalid concurrency')
        slot=resource_slot(gpus,active,free,ram,limit,3000,20000,time.time()) if pending and not stopped else None
        if slot:
            j=pending.pop(0);j['output'].mkdir(parents=True,exist_ok=True);log=(j['output']/'worker.log').open('a')
            cmd=[sys.executable,'-m','benchmark_v1.deap_extension','prepare' if stage=='prepare' else 'train','--registry',str(args.registry),'--subject',str(j['subject']),'--output',str(j['output']),'--gpu',slot.split(':')[0]]
            if stage!='prepare':
                cmd+=['--cache',str(root/f'cache/sub{j["subject"]:02d}'),'--family',j['family'],'--arm',j['arm'],'--seed',str(j['seed'])]
                if stage=='pilot':cmd+=['--pilot']
            env=os.environ.copy();env.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
            proc=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],env=env,stdout=log,stderr=subprocess.STDOUT)
            active[slot]=(proc,log,j,time.time())
        atomic(root/'queue_status.json',{'stage':stage,'expected':len(jobs),'complete':done,'failed':failed,'pending':len(pending),'running':{s:{'pid':v[0].pid,'job':v[2]['id'],'gpu':s.split(':')[0]} for s,v in active.items()},'workers_per_gpu':limit,'stop_dispatch':stopped,'updated_at':time.time()})
        if stopped and not active:break
        if active or pending:time.sleep(5)
    if failed or pending:raise RuntimeError('Stage incomplete; see queue_status.json')

def main():
    import fcntl
    ap=argparse.ArgumentParser();ap.add_argument('--registry',type=Path,required=True);ap.add_argument('--output-root',type=Path,required=True);ap.add_argument('--workers-per-gpu',type=int,default=3);a=ap.parse_args()
    a.registry=a.registry.resolve();a.output_root=a.output_root.resolve();a.output_root.mkdir(parents=True,exist_ok=True)
    lock=(a.output_root/'queue.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    p=spec()
    prep=[{'id':f'sub{s:02d}','subject':s,'output':a.output_root/f'cache/sub{s:02d}'} for s in p['subjects']]
    run_stage('prepare',prep,a)
    run_stage('pilot',training_jobs(p,a.output_root,True),a)
    from benchmark_v1.report_deap_extension import validate
    validate(a.output_root,pilot=True)
    run_stage('train',training_jobs(p,a.output_root),a)
    validate(a.output_root,pilot=False)
    subprocess.run([sys.executable,'-m','benchmark_v1.report_deap_extension','--root',str(a.output_root)],check=True)

if __name__=='__main__':main()
