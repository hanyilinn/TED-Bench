"""Finite, locked queue for a separately versioned sleep signal-metric repair.

One worker per GPU. Original R3 assets, task results, and manifests are read-only.
The worker validates its own per-condition waveform parity before saving metrics.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(temporary, path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resources(gpus):
    import psutil
    text = subprocess.check_output([
        'nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True, timeout=15)
    available = {}
    for line in text.splitlines():
        index, free, util = [x.strip() for x in line.split(',')]
        if index in gpus:
            available[index] = {'free_mb': int(free), 'util_percent': int(util)}
    return available, psutil.virtual_memory().available


def active_workers(worker, run):
    import psutil
    found = []
    for proc in psutil.process_iter(['pid', 'cmdline', 'create_time']):
        command = proc.info['cmdline'] or []
        if str(worker) in command and '--output' in command:
            output = Path(command[command.index('--output') + 1]).resolve()
            if run.resolve() in output.parents:
                found.append({'pid': proc.pid, 'create_time': proc.info['create_time'], 'output': str(output)})
    return found


def load_worker(path):
    specification = importlib.util.spec_from_file_location('signal_repair_worker_validation', path)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def validate_manifest(path, job, registry_sha, worker_sha, worker_module):
    doc = read(path)
    if doc.get('status') != 'complete':
        raise ValueError('Worker did not mark complete: ' + job['id'])
    identity = doc.get('identity', {})
    if (identity.get('registry_sha256') != registry_sha or identity.get('job_id') != job['id']
            or identity.get('worker_sha256') != worker_sha or identity.get('signal_sfreq_hz') != 100):
        raise ValueError('Wrong completion identity: ' + job['id'])
    expected = {f'{n}_{s:.1f}dB' for n in ['EOG', 'EMG', 'ECG', 'motion'] for s in [-5, 0]}
    if set(doc.get('conditions', {})) != expected:
        raise ValueError('Repair condition coverage: ' + job['id'])
    if identity.get('source_sha256') != digest(job['source']) or identity.get('control_sha256') != digest(job['controls']):
        raise ValueError('Repair source identity changed: ' + job['id'])
    worker_module.validate_complete(doc, read(job['source']), read(job['controls']), worker_module.spec())
    return doc


def main():
    import fcntl
    import shutil
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--worker', type=Path, required=True)
    p.add_argument('--python', default=sys.executable)
    p.add_argument('--gpus', default='0,1,2,3')
    p.add_argument('--pilot-only', action='store_true')
    args = p.parse_args()
    args.run.mkdir(parents=True, exist_ok=True)
    lock = (args.run / 'queue.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    registry_sha, worker_sha = digest(args.registry), digest(args.worker)
    module = load_worker(args.worker)
    orphaned = active_workers(args.worker, args.run)
    if orphaned:
        raise RuntimeError('Prior workers still active; do not restart: ' + json.dumps(orphaned))
    jobs = [j for j in read(args.registry)['jobs'] if j['task'] == 'sleep']
    if len(jobs) != 382 or len({j['id'] for j in jobs}) != 382:
        raise ValueError('Expected exact frozen set of 382 sleep jobs')
    identity = {'registry_sha256': registry_sha, 'worker_sha256': worker_sha,
                'job_ids': [j['id'] for j in jobs], 'gpus': args.gpus.split(',')}
    identfile = args.run / 'queue_identity.json'
    if identfile.exists() and read(identfile) != identity:
        raise ValueError('Changed queue identity')
    atomic(identfile, identity)
    # Fixed first registered split for each decoder/dataset/paradigm; selection never
    # examines denoising quality or task outcomes.
    pilots = {}
    for j in jobs:
        pilots.setdefault((j['decoder'], j['dataset'], j['paradigm']), j['id'])
    pilot_ids = set(pilots.values())
    complete, failed, running = {}, {}, {}
    for j in jobs:
        path = args.run / 'outputs' / j['id'] / 'manifest.json'
        if path.exists() and read(path).get('status') == 'complete':
            validate_manifest(path, j, registry_sha, worker_sha, module)
            complete[j['id']] = digest(path)
    byid = {j['id']: j for j in jobs}
    while True:
        for jid, entry in list(running.items()):
            code = entry['proc'].poll()
            if code is None:
                continue
            entry['log'].close()
            path = args.run / 'outputs' / jid / 'manifest.json'
            try:
                if code:
                    raise RuntimeError('Worker exit ' + str(code))
                validate_manifest(path, byid[jid], registry_sha, worker_sha, module)
                complete[jid] = digest(path)
            except Exception as exc:
                failed[jid] = str(exc)
            del running[jid]
        passed = pilot_ids.issubset(complete)
        pilot_identity = {'pilots': sorted(pilot_ids), 'worker_sha256': worker_sha, 'registry_sha256': registry_sha}
        if (args.run / 'pilot_passed.json').exists() and read(args.run / 'pilot_passed.json') != pilot_identity:
            failed['scheduler_pilot_identity'] = 'Existing pilot identity differs'
        elif passed:
            atomic(args.run / 'pilot_passed.json', pilot_identity)
        pending = [j for j in jobs if j['id'] not in complete and j['id'] not in running and j['id'] not in failed]
        try:
            gpu_info, memory = resources(identity['gpus'])
            disk = shutil.disk_usage(args.run).free
        except Exception as exc:
            failed['scheduler_resource_probe'] = str(exc)
            gpu_info, memory, disk = {}, 0, 0
        stop = bool(failed) or (args.run / 'STOP_AFTER_CURRENT').exists()
        if not stop and not (args.pilot_only and passed):
            allowed = pending if passed else [j for j in pending if j['id'] in pilot_ids]
            for gpu in identity['gpus']:
                if not allowed or any(v['gpu'] == gpu for v in running.values()):
                    continue
                if gpu_info.get(gpu, {}).get('free_mb', 0) < 5000 or memory < 20 * 1024**3 or disk < 200 * 1024**3:
                    continue
                job = allowed.pop(0)
                out = args.run / 'outputs' / job['id']
                out.mkdir(parents=True, exist_ok=True)
                log = (out / 'worker.log').open('a')
                command = [args.python, str(args.worker), '--registry', str(args.registry), '--job', job['id'], '--output', str(out / 'manifest.json'), '--gpu', gpu]
                proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ))
                running[job['id']] = {'proc': proc, 'log': log, 'gpu': gpu, 'started_at': time.time()}
                memory -= 8 * 1024**3
        state = {'stage': 'pilot' if not passed else 'full', 'expected': len(jobs), 'complete_count': len(complete),
                 'pending': len([j for j in jobs if j['id'] not in complete and j['id'] not in running and j['id'] not in failed]),
                 'running': {j: {'pid': v['proc'].pid, 'gpu': v['gpu'], 'started_at': v['started_at']} for j, v in running.items()},
                 'failed': failed, 'gpus': gpu_info, 'available_ram_bytes': memory, 'free_disk_bytes': disk, 'updated_at': time.time()}
        if len(complete) == len(jobs):
            try:
                for jid, previous_hash in complete.items():
                    path = args.run / 'outputs' / jid / 'manifest.json'
                    if digest(path) != previous_hash:
                        raise ValueError('Completed repair changed: ' + jid)
                    validate_manifest(path, byid[jid], registry_sha, worker_sha, module)
                if failed:
                    raise ValueError('Scheduler errors require review')
                state['stage'] = 'complete'
                atomic(args.run / 'acceptance.json', {'status': 'passed', **identity, 'jobs': len(jobs), 'manifest_sha256': complete,
                       'scope': 'Sleep neural signal metrics at 100 Hz for reused -5/0 dB; task scores and original results unchanged.'})
            except Exception as exc:
                failed['final_validation'] = str(exc)
                state['stage'] = 'failed'
        elif not running and (stop or (args.pilot_only and passed)):
            state['stage'] = 'failed' if failed else 'pilot_complete' if passed else 'stopped'
        atomic(args.run / 'queue_status.json', state)
        if state['stage'] in ['complete', 'failed', 'pilot_complete', 'stopped']:
            return 1 if failed else 0
        time.sleep(10)


if __name__ == '__main__':
    raise SystemExit(main())
