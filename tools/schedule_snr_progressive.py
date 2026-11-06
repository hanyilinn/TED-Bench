"""Supplement a draining pilot queue, then finish its frozen registry in place.

The legacy coordinator is never restarted and its live workers are never killed.
Only cohorts with a fully validated pilot are released. All workers keep the
original code, registry and output identities; this file is scheduling only.
"""
import argparse
from collections import Counter
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback


def cohort(job):
    if job['task']=='mi':return 'mi/'+job['id'].split('/')[1]
    if job['task']=='sleep':return 'sleep/'+job['decoder']
    return 'emotion'


def gpu_order(active,gpus):
    counts=Counter(slot.split(':')[0] for slot in active)
    return sorted(gpus,key=lambda g:(counts[g],gpus[g]['util'],-gpus[g]['free'],g))


def is_cuda_oom(log):
    return 'CUDA out of memory' in log or 'CUDA error: out of memory' in log


def recovery_slot(job_id,live,gpus,ram,retries,now):
    from benchmark_v1.queue_controls import resource_slot
    active={}
    for jid,v in live.items():
        index=sum(s.split(':')[0]==v['gpu'] for s in active)
        active[v['gpu']+':'+str(index)]=(None,None,None,v['started_at'])
    reserved={v['gpu'] for jid,v in live.items() if retries.get(jid,0)>0}
    occupied={v['gpu'] for v in live.values()}
    eligible={g:v for g,v in gpus.items() if g not in reserved and (not retries.get(job_id,0) or g not in occupied)}
    return resource_slot(gpu_order(active,eligible),active,{g:v['free'] for g,v in eligible.items()},ram,2,6000 if retries.get(job_id,0) else 5000,20000,now)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--code',type=Path,required=True)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
    p.add_argument('--resume-stopped',action='store_true')
    a=p.parse_args()
    sys.path.insert(0,str(a.code.resolve()))
    import fcntl,psutil
    from benchmark_v1.control_common import read,atomic,file_sha
    from benchmark_v1.snr_common import spec,verify_files
    from benchmark_v1.queue_snr import pilot_jobs,gpu_snapshot
    from benchmark_v1.queue_controls import resource_slot
    from benchmark_v1.report_snr import validate_job,report
    a.run=a.run.resolve();a.registry=a.registry.resolve()
    lock=(a.run/'progressive_queue.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    auth=read(a.authorization);sha=file_sha(a.registry)
    action='resume_after_cuda_oom' if a.resume_stopped else 'progressive_cohort_dispatch'
    if auth.get('action')!=action or auth.get('registry_sha256')!=sha or not auth.get('user_instruction'):raise ValueError('Authorization mismatch')
    r=read(a.registry);spec();verify_files(r['code']);verify_files(r['assets'])
    jobs={j['id']:j for j in r['jobs']};pilots={cohort(j):j['id'] for j in pilot_jobs(r['jobs'])}
    legacy=read(a.run/'queue_status.json')
    if not a.resume_stopped and (legacy.get('stage')!='pilot' or legacy.get('pending')!=0 or not legacy.get('stop_dispatch') or legacy.get('failed') or time.time()-legacy['updated_at']>60):
        raise ValueError('Legacy queue must acknowledge drain with no pending jobs or failures')
    if not (a.run/'STOP_AFTER_CURRENT').exists():raise ValueError('Missing legacy drain marker')
    legacy_ids=set() if a.resume_stopped else {v['job'] for v in legacy['running'].values()}
    if not legacy_ids<=set(pilots.values()):raise ValueError('Unexpected legacy worker')
    order=list(jobs);random.Random(20261105).shuffle(order)
    done=set();failed={};managed={};seen=set(legacy_ids);queue_lock=None
    retries={jid:1 for jid in auth.get('initial_oom_jobs',[])};retry_ready={}
    status_file='recovery_status.json' if a.resume_stopped else 'progressive_status.json'
    failure_file='recovery_failed.json' if a.resume_stopped else 'progressive_failed.json'
    attempts_file=a.run/'recovery_attempts.json'
    if a.resume_stopped and attempts_file.exists():raise ValueError('Recovery attempt already exists; inspect before another resume')
    modules={'benchmark_v1.snr_mi','benchmark_v1.snr_sleep','benchmark_v1.snr_deap'}

    def workers():
        found={}
        for proc in psutil.process_iter(['pid','cmdline','create_time','status']):
            v=proc.info;cmd=v['cmdline'] or []
            if v['status']==psutil.STATUS_ZOMBIE or not modules.intersection(cmd):continue
            if '--registry' not in cmd or cmd[cmd.index('--registry')+1]!=str(a.registry):continue
            jid=cmd[cmd.index('--job')+1];gpu=cmd[cmd.index('--gpu')+1]
            if jid not in jobs or jid in found:raise ValueError('Unexpected or duplicate worker '+jid)
            output=cmd[cmd.index('--output')+1]
            if output!=str(a.run/'outputs'/jid/'manifest.json'):raise ValueError('Worker output mismatch')
            found[jid]={'pid':proc.pid,'gpu':gpu,'started_at':v['create_time']}
        return found

    try:
        if a.resume_stopped:
            if workers():raise ValueError('Cannot resume while workers remain active')
            queue_lock=(a.run/'queue.lock').open('a+');fcntl.flock(queue_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            atomic(attempts_file,{'retry_counts':retries,'events':[]})
        while True:
            for jid,(proc,log,offset) in list(managed.items()):
                if proc.poll() is None:continue
                log.close();del managed[jid]
                if proc.returncode:
                    with (a.run/'outputs'/jid/'worker.log').open('r') as handle:handle.seek(offset);attempt_log=handle.read()
                    if a.resume_stopped and is_cuda_oom(attempt_log) and retries.get(jid,0)<3:
                        retries[jid]=retries.get(jid,0)+1;retry_ready[jid]=time.time()+60;seen.discard(jid)
                        record=read(attempts_file);record['retry_counts']=retries;record['events'].append({'job':jid,'time':time.time(),'reason':'CUDA OOM','retry_exclusive':True,'log_offset':offset});atomic(attempts_file,record)
                    else:failed[jid]='Worker exit '+str(proc.returncode)
            live=workers()
            for jid in jobs.keys()-done-failed.keys():
                if jid in live:continue
                path=a.run/'outputs'/jid/'manifest.json'
                if path.exists() and read(path).get('status')=='complete':
                    try:validate_job(jobs[jid],path,sha);done.add(jid)
                    except Exception as exc:failed[jid]=str(exc)
                elif jid in seen:failed[jid]='Worker exited without validated completion'
            seen.update(live)
            released={key for key,jid in pilots.items() if jid in done}
            if len(released)==len(pilots) and not (a.run/'pilot_passed.json').exists():
                atomic(a.run/'pilot_passed.json',{'status':'passed','registry_sha256':sha,'jobs':list(pilots.values()),'time':time.time(),'scheduler':'progressive_r4'})
            # The old queue retains its lock until its original pilots drain.
            # Only then may this supplementary scheduler become sole owner.
            if queue_lock is None:
                candidate=(a.run/'queue.lock').open('a+')
                try:fcntl.flock(candidate,fcntl.LOCK_EX|fcntl.LOCK_NB);queue_lock=candidate
                except BlockingIOError:candidate.close()
            pending=[jid for jid in order if jid not in done and jid not in failed and jid not in live]
            eligible=[jid for jid in pending if cohort(jobs[jid]) in released]
            eligible=[jid for jid in eligible if time.time()>=retry_ready.get(jid,0)]
            # Mix released task groups so long sleep jobs start while MI fills gaps.
            running_counts=Counter(cohort(jobs[j]) for j in live)
            eligible.sort(key=lambda j:(not bool(retries.get(j)),running_counts[cohort(jobs[j])]))
            active={}
            for jid,v in live.items():
                index=sum(s.split(':')[0]==v['gpu'] for s in active)
                active[v['gpu']+':'+str(index)]=(None,None,jobs[jid],v['started_at'])
            if any(n>3 for n in Counter(v['gpu'] for v in live.values()).values()):raise ValueError('Concurrency exceeded')
            g=gpu_snapshot();ram=psutil.virtual_memory().available//2**20;disk=shutil.disk_usage(r['project_root']).free
            stopped=bool(failed) or (a.run/'STOP_PROGRESSIVE_AFTER_CURRENT').exists()
            slot=resource_slot(gpu_order(active,g),active,{k:v['free'] for k,v in g.items()},ram,3,3000,20000,time.time()) if eligible and not stopped and disk>spec()['cache']['minimum_free_disk_gib']*2**30 else None
            selected=eligible[0] if eligible else None
            if a.resume_stopped:
                slot=None
                if not stopped and disk>spec()['cache']['minimum_free_disk_gib']*2**30:
                    for candidate in eligible:
                        slot=recovery_slot(candidate,live,g,ram,retries,time.time())
                        if slot:selected=candidate;break
            if slot:
                jid=selected;j=jobs[jid];dest=a.run/'outputs'/jid;dest.mkdir(parents=True,exist_ok=True)
                log=(dest/'worker.log').open('a')
                offset=log.tell()
                worker={'mi':'snr_mi','sleep':'snr_sleep','emotion':'snr_deap'}[j['task']]
                cmd=[sys.executable,'-u','-m','benchmark_v1.'+worker,'--registry',str(a.registry),'--job',jid,'--output',str(dest/'manifest.json'),'--gpu',slot.split(':')[0]]
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
                proc=subprocess.Popen(cmd,cwd=a.code,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                managed[jid]=(proc,log,offset);seen.add(jid)
                live[jid]={'pid':proc.pid,'gpu':slot.split(':')[0],'started_at':time.time()}
            status={'stage':'full' if len(released)==len(pilots) else 'progressive','scheduler':'progressive_r4','scheduler_sha256':file_sha(__file__),'registry_sha256':sha,'expected':len(jobs),'complete_count':len(done),'complete':sorted(done),'pending':len(jobs)-len(done)-len(live)-len(failed),'failed':failed,'running':live,'gpu_process_counts':dict(Counter(v['gpu'] for v in live.values())),'released_cohorts':sorted(released),'pilot_complete':len(released),'pilot_expected':len(pilots),'legacy_queue_draining':queue_lock is None,'gpus':g,'host_available_mb':ram,'disk_free':disk,'workers_per_gpu':3,'stop_dispatch':stopped,'updated_at':time.time()}
            if a.resume_stopped:status.update(scheduler='recovery_r5',workers_per_gpu=2,oom_retry_counts=retries,exclusive_retry_jobs=[jid for jid in live if retries.get(jid,0)],retry_ready_at=retry_ready)
            atomic(a.run/status_file,status)
            if len(done)==len(jobs):
                if queue_lock is None:time.sleep(5);continue
                report(a.registry,a.run)
                status.update(stage='complete',acceptance_sha256=file_sha(a.run/'acceptance.json'));atomic(a.run/status_file,status);break
            if stopped and not live:raise RuntimeError('Dispatch stopped; all evidence retained')
            time.sleep(5)
    except Exception:
        atomic(a.run/failure_file,{'time':time.time(),'error':traceback.format_exc(),'all_evidence_preserved':True});raise


if __name__=='__main__':main()
