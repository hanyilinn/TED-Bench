"""Durable finite queue: external gate or explicit authorization -> pilot -> full."""
import argparse,os,random,shutil,subprocess,sys,time,traceback
from pathlib import Path
from benchmark_v1.control_common import read,atomic,file_sha
from benchmark_v1.snr_common import spec,verify_files
from benchmark_v1.queue_controls import resource_slot
from benchmark_v1.report_snr import validate_job,report

def completion_evidence(run):
    run=Path(run)
    if (run/'execution_failed.json').exists():return False,'external_execution_failed'
    if not (run/'execution_complete.json').exists():return False,'external_still_running'
    if not (run/'terminal_audit.json').exists():return False,'external_audit_missing'
    d=read(run/'execution_complete.json');audit=read(run/'terminal_audit.json')
    if not audit.get('integrity_passed') or d.get('terminal_audit_sha256')!=file_sha(run/'terminal_audit.json'):return False,'external_audit_not_verified'
    return True,'external_complete_verified'

def other_active(root):
    import psutil
    found=[];root=Path(root).resolve()
    for p in psutil.process_iter(['pid','cmdline','cwd','status']):
        try:
            if p.pid==os.getpid() or p.info['status']==psutil.STATUS_ZOMBIE:continue
            cwd=Path(p.info['cwd'] or '/')
            scripts=[Path(s) for s in p.info['cmdline'] or [] if s.endswith('.py') and s.startswith('/')]
            if cwd==root or root in cwd.parents or any(root in s.parents for s in scripts):found.append(p.pid)
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return found

def gpu_snapshot():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=15)
    return {v[0].strip():{'free':int(v[1]),'util':int(v[2])} for v in (line.split(',') for line in s.strip().splitlines())}

def authorized_start(path,registry):
    if path is None:return False
    d=read(path)
    if d.get('action')!='start_without_external_gate' or d.get('registry_sha256')!=file_sha(registry) or not d.get('user_instruction'):
        raise ValueError('Missing or mismatched explicit scheduling authorization')
    return True

def wait_gate(a,r):
    root=Path(r['project_root']).parent/'11_Network_EEGDN';other=root/spec()['gate']['other_run'];first=None
    if a.external_authorized:
        atomic(a.run/'external_gate_waived.json',{'time':time.time(),'authorization':str(a.start_authorization),'authorization_sha256':file_sha(a.start_authorization),'external_pids_observed':other_active(root),'gpus':gpu_snapshot(),'resource_limits_retained':True})
        return
    while True:
        good,reason=completion_evidence(other);active=other_active(root);g=gpu_snapshot()
        ready=good and not active and set(g)=={'0','1','2','3'} and all(v['free']>=9000 and v['util']<10 for v in g.values())
        first=(first or time.time()) if ready else None
        atomic(a.run/'queue_status.json',{'stage':'waiting_external_project','reason':reason,'external_pids':active,'gpus':g,'idle_since':first,'updated_at':time.time()})
        if first and time.time()-first>=60:
            atomic(a.run/'external_gate_passed.json',{'time':time.time(),'run':str(other),'completion_sha256':file_sha(other/'execution_complete.json'),'audit_sha256':file_sha(other/'terminal_audit.json'),'two_idle_samples':True});return
        if (a.run/'STOP_AFTER_CURRENT').exists():raise RuntimeError('Stopped while waiting')
        time.sleep(30)

def pilot_jobs(jobs):
    selected=[]
    for rel in ['results_mi_v2_artifact_eval/','results_mi_v2_artifact_eval_5den/']:
        selected.append(next(j for j in jobs if j['task']=='mi' and rel in j['id'] and j['dataset']=='mi_bci' and j['paradigm']=='cross_session'))
    for decoder in ['AttnSleep','DeepSleepNet']:
        selected.append(next(j for j in jobs if j['task']=='sleep' and j['decoder']==decoder and j['paradigm']=='cross_night'))
    selected.append(next(j for j in jobs if j['task']=='emotion' and j['subject']==2))
    return selected

def run_stage(stage,jobs,a,r):
    sha=file_sha(a.registry);pending=[];done=[];failed=[];active={};root=Path(r['project_root']);other=root.parent/'11_Network_EEGDN'
    for j in jobs:
        path=a.run/'outputs'/j['id']/'manifest.json'
        if path.exists() and read(path).get('status')=='complete':validate_job(j,path,sha);done.append(j['id'])
        else:pending.append(j)
    random.Random(20261105).shuffle(pending)
    # Long sleep jobs go first, while MI/DEAP are interspersed deterministically.
    while pending or active:
        for slot,(p,log,j,started) in list(active.items()):
            if p.poll() is None:continue
            log.close();del active[slot]
            try:
                if p.returncode:raise RuntimeError('Worker exit '+str(p.returncode))
                validate_job(j,a.run/'outputs'/j['id']/'manifest.json',sha);done.append(j['id'])
            except Exception as exc:failed.append({'job':j['id'],'error':str(exc)})
        stopped=len(failed)>=4 or (a.run/'STOP_AFTER_CURRENT').exists()
        observed=other_active(other);blocked=[] if a.external_authorized else observed
        disk=shutil.disk_usage(root).free;g=gpu_snapshot();ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
        slot=resource_slot(['0','1','2','3'],active,{k:v['free'] for k,v in g.items()},ram,a.workers_per_gpu,3000,20000,time.time()) if pending and not stopped and not blocked and disk>spec()['cache']['minimum_free_disk_gib']*2**30 else None
        if slot:
            j=pending.pop(0);dest=a.run/'outputs'/j['id'];dest.mkdir(parents=True,exist_ok=True);log=(dest/'worker.log').open('a')
            worker={'mi':'snr_mi','sleep':'snr_sleep','emotion':'snr_deap'}[j['task']]
            cmd=[sys.executable,'-u','-m','benchmark_v1.'+worker,'--registry',str(a.registry),'--job',j['id'],'--output',str(dest/'manifest.json'),'--gpu',slot.split(':')[0]]
            env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
            p=subprocess.Popen(cmd,cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True);active[slot]=(p,log,j,time.time())
        atomic(a.run/'queue_status.json',{'stage':stage,'expected':len(jobs),'complete':done,'pending':len(pending),'failed':failed,'running':{s:{'pid':v[0].pid,'job':v[2]['id']} for s,v in active.items()},'external_pids':observed,'external_gate_waived':a.external_authorized,'gpus':g,'host_available_mb':ram,'disk_free':disk,'workers_per_gpu':a.workers_per_gpu,'stop_dispatch':stopped,'updated_at':time.time()})
        if stopped and not active:break
        if pending or active:time.sleep(5)
    if failed or pending:raise RuntimeError('Stage incomplete; no cells excluded')

def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--workers-per-gpu',type=int,default=3);p.add_argument('--start-authorization',type=Path);a=p.parse_args()
    if not 1<=a.workers_per_gpu<=3:raise ValueError('Concurrency outside frozen cache envelope')
    a.registry=a.registry.resolve();a.run=a.run.resolve();a.run.mkdir(parents=True,exist_ok=True)
    lock=(a.run/'queue.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    r=read(a.registry);spec();verify_files(r['code']);verify_files(r['assets'])
    a.external_authorized=authorized_start(a.start_authorization,a.registry)
    try:
        wait_gate(a,r)
        run_stage('pilot',pilot_jobs(r['jobs']),a,r)
        atomic(a.run/'pilot_passed.json',{'status':'passed','registry_sha256':file_sha(a.registry),'jobs':[j['id'] for j in pilot_jobs(r['jobs'])],'time':time.time()})
        run_stage('full',r['jobs'],a,r);report(a.registry,a.run)
        atomic(a.run/'queue_status.json',{'stage':'complete','jobs':len(r['jobs']),'acceptance_sha256':file_sha(a.run/'acceptance.json'),'updated_at':time.time()})
    except Exception:
        atomic(a.run/'queue_failed.json',{'time':time.time(),'error':traceback.format_exc(),'all_evidence_preserved':True});raise

if __name__=='__main__':main()
