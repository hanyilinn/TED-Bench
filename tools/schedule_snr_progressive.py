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


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--code',type=Path,required=True)
    p.add_argument('--registry',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--authorization',type=Path,required=True)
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
    if auth.get('action')!='progressive_cohort_dispatch' or auth.get('registry_sha256')!=sha or not auth.get('user_instruction'):raise ValueError('Authorization mismatch')
    r=read(a.registry);spec();verify_files(r['code']);verify_files(r['assets'])
    jobs={j['id']:j for j in r['jobs']};pilots={cohort(j):j['id'] for j in pilot_jobs(r['jobs'])}
    legacy=read(a.run/'queue_status.json')
    if legacy.get('stage')!='pilot' or legacy.get('pending')!=0 or not legacy.get('stop_dispatch') or legacy.get('failed') or time.time()-legacy['updated_at']>60:
        raise ValueError('Legacy queue must acknowledge drain with no pending jobs or failures')
    if not (a.run/'STOP_AFTER_CURRENT').exists():raise ValueError('Missing legacy drain marker')
    legacy_ids={v['job'] for v in legacy['running'].values()}
    if not legacy_ids<=set(pilots.values()):raise ValueError('Unexpected legacy worker')
    order=list(jobs);random.Random(20261105).shuffle(order)
    done=set();failed={};managed={};seen=set(legacy_ids);queue_lock=None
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
        while True:
            for jid,(proc,log) in list(managed.items()):
                if proc.poll() is None:continue
                log.close();del managed[jid]
                if proc.returncode:failed[jid]='Worker exit '+str(proc.returncode)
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
            # Mix released task groups so long sleep jobs start while MI fills gaps.
            running_counts=Counter(cohort(jobs[j]) for j in live)
            eligible.sort(key=lambda j:running_counts[cohort(jobs[j])])
            active={}
            for jid,v in live.items():
                index=sum(s.split(':')[0]==v['gpu'] for s in active)
                active[v['gpu']+':'+str(index)]=(None,None,jobs[jid],v['started_at'])
            if any(n>3 for n in Counter(v['gpu'] for v in live.values()).values()):raise ValueError('Concurrency exceeded')
            g=gpu_snapshot();ram=psutil.virtual_memory().available//2**20;disk=shutil.disk_usage(r['project_root']).free
            stopped=bool(failed) or (a.run/'STOP_PROGRESSIVE_AFTER_CURRENT').exists()
            slot=resource_slot(gpu_order(active,g),active,{k:v['free'] for k,v in g.items()},ram,3,3000,20000,time.time()) if eligible and not stopped and disk>spec()['cache']['minimum_free_disk_gib']*2**30 else None
            if slot:
                jid=eligible[0];j=jobs[jid];dest=a.run/'outputs'/jid;dest.mkdir(parents=True,exist_ok=True)
                log=(dest/'worker.log').open('a')
                worker={'mi':'snr_mi','sleep':'snr_sleep','emotion':'snr_deap'}[j['task']]
                cmd=[sys.executable,'-u','-m','benchmark_v1.'+worker,'--registry',str(a.registry),'--job',jid,'--output',str(dest/'manifest.json'),'--gpu',slot.split(':')[0]]
                env=dict(os.environ,OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2',PYTHONDONTWRITEBYTECODE='1')
                proc=subprocess.Popen(cmd,cwd=a.code,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                managed[jid]=(proc,log);seen.add(jid)
                live[jid]={'pid':proc.pid,'gpu':slot.split(':')[0],'started_at':time.time()}
            status={'stage':'full' if len(released)==len(pilots) else 'progressive','scheduler':'progressive_r4','scheduler_sha256':file_sha(__file__),'registry_sha256':sha,'expected':len(jobs),'complete_count':len(done),'complete':sorted(done),'pending':len(jobs)-len(done)-len(live)-len(failed),'failed':failed,'running':live,'gpu_process_counts':dict(Counter(v['gpu'] for v in live.values())),'released_cohorts':sorted(released),'pilot_complete':len(released),'pilot_expected':len(pilots),'legacy_queue_draining':queue_lock is None,'gpus':g,'host_available_mb':ram,'disk_free':disk,'workers_per_gpu':3,'stop_dispatch':stopped,'updated_at':time.time()}
            atomic(a.run/'progressive_status.json',status)
            if len(done)==len(jobs):
                if queue_lock is None:time.sleep(5);continue
                report(a.registry,a.run)
                status.update(stage='complete',acceptance_sha256=file_sha(a.run/'acceptance.json'));atomic(a.run/'progressive_status.json',status);break
            if stopped and not live:raise RuntimeError('Dispatch stopped; all evidence retained')
            time.sleep(5)
    except Exception:
        atomic(a.run/'progressive_failed.json',{'time':time.time(),'error':traceback.format_exc(),'all_evidence_preserved':True});raise


if __name__=='__main__':main()
