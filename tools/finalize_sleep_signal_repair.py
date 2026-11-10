"""Finish one finite signal-repair batch after its full acceptance.

This server-side batch step does not call a model, create recurring tasks or
restart workers. It stops on failed/stopped repair states and preserves logs.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from benchmark_v1.control_common import atomic, file_sha, read


def completion_ready(state, acceptance, registry_sha, worker_sha):
    if state.get('failed') or state.get('stage') in ['failed', 'stopped', 'pilot_complete']:
        raise ValueError('Repair stopped or failed; review before finalization')
    if state.get('stage') != 'complete':
        return False
    if state.get('expected') != 382 or state.get('complete_count') != 382 or state.get('running') or state.get('pending'):
        raise ValueError('Repair completion status lacks full coverage')
    if (acceptance is None or acceptance.get('status') != 'passed' or acceptance.get('jobs') != 382
            or acceptance.get('registry_sha256') != registry_sha
            or acceptance.get('worker_sha256') != worker_sha):
        raise ValueError('Repair completion lacks matching acceptance')
    return True


def main():
    import fcntl
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--repair-run', type=Path, required=True)
    parser.add_argument('--worker', type=Path, required=True)
    parser.add_argument('--expected-worker-sha256', required=True)
    parser.add_argument('--original-report', type=Path, required=True)
    parser.add_argument('--corrected-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--code-receipt', type=Path, required=True)
    args = parser.parse_args()
    args.repair_run = args.repair_run.resolve()
    lock = (args.repair_run / 'finalization.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_file = args.repair_run / 'finalization_status.json'
    registry_sha = file_sha(args.registry)
    identity = {'registry_sha256': registry_sha, 'worker_sha256': args.expected_worker_sha256,
                'script_sha256': file_sha(__file__), 'source': str(args.corrected_source), 'output': str(args.output)}
    try:
        for path, expected in read(args.code_receipt)['code_sha256'].items():
            if file_sha(path) != expected:
                raise ValueError('Finalization code changed: ' + path)
        if file_sha(args.worker) != args.expected_worker_sha256:
            raise ValueError('Repair worker code changed')
        old = read(status_file) if status_file.exists() else None
        if old is not None and old.get('identity') != identity:
            raise ValueError('Changed finalization identity')
        if old is not None and old.get('stage') == 'complete':
            if file_sha(args.output / 'correction_receipt.json') != old['report_receipt_sha256']:
                raise ValueError('Finalized report receipt changed')
            return
        while True:
            state_file = args.repair_run / 'queue_status.json'
            state = read(state_file) if state_file.exists() else {}
            acceptance_file = args.repair_run / 'acceptance.json'
            acceptance = read(acceptance_file) if acceptance_file.exists() else None
            if completion_ready(state, acceptance, registry_sha, args.expected_worker_sha256):
                break
            atomic(status_file, {'stage': 'waiting_for_full_repair', 'identity': identity,
                                 'complete_count': state.get('complete_count', 0), 'expected': 382,
                                 'updated_at': time.time()})
            time.sleep(30)
        atomic(status_file, {'stage': 'merging', 'identity': identity, 'updated_at': time.time()})
        # Freeze-check the code again immediately before performing the merge.
        for path, expected in read(args.code_receipt)['code_sha256'].items():
            if file_sha(path) != expected:
                raise ValueError('Finalization code changed while waiting: ' + path)
        if not args.corrected_source.exists():
            subprocess.run([sys.executable, '-m', 'benchmark_v1.revise_snr_report',
                            '--source', str(args.original_report), '--output', str(args.corrected_source),
                            '--registry', str(args.registry)], check=True)
        command = [sys.executable, '-m', 'benchmark_v1.merge_sleep_signal_repair',
                   '--source', str(args.corrected_source), '--registry', str(args.registry),
                   '--repair-run', str(args.repair_run), '--worker', str(args.worker),
                   '--expected-worker-sha256', args.expected_worker_sha256,
                   '--original-report', str(args.original_report), '--output', str(args.output)]
        subprocess.run(command, check=True)
        receipt = read(args.output / 'correction_receipt.json')
        if (receipt.get('status') != 'passed' or receipt.get('replaced_signal_records') != 30560
                or receipt.get('task_tables_byte_identical') is not True):
            raise ValueError('Merged report did not pass its declared scope')
        atomic(status_file, {'stage': 'complete', 'identity': identity, 'updated_at': time.time(),
                             'report_receipt_sha256': file_sha(args.output / 'correction_receipt.json'),
                             'repaired_signal_records': 30560, 'task_tables_byte_identical': True})
    except Exception as exc:
        atomic(status_file, {'stage': 'failed', 'identity': identity, 'updated_at': time.time(),
                             'error': type(exc).__name__ + ': ' + str(exc)})
        raise


if __name__ == '__main__':
    main()
