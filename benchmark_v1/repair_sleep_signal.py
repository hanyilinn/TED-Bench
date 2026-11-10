"""Replay only reused sleep signal metrics on the decoder's 100 Hz grid.

Reads the immutable SNR registry and historical manifests; never trains or
loads a decoder. Each waveform must match its historical hash before metrics
are written to a separate signal_repair*/sleep_signal_repair* directory.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from benchmark_v1.control_common import atomic, file_sha, module, read
from benchmark_v1.snr_common import SPEC, spec, verify_files

VERSION = 'sleep-reused-signal-100hz-v1-20261109'
MODES = ('generic', 'residual')
METRICS = {'RRMSE', 'CC', 'SNR_in', 'SNR_out', 'SNR_improvement',
           'PSD_delta', 'PSD_theta', 'PSD_alpha', 'PSD_beta', 'PSD_low_gamma'}


def output_location(output, registry):
    """Require a dedicated experiment child; never target old run/source trees."""
    output, experiment = Path(output).resolve(), Path(registry).resolve().parent
    try:
        relative = output.relative_to(experiment)
    except ValueError:
        raise ValueError('Repair output must be inside the registry experiment') from None
    if (len(relative.parts) < 2 or output.suffix != '.json' or
            not relative.parts[0].startswith(('signal_repair', 'sleep_signal_repair'))):
        raise ValueError('Use a separate signal_repair* or sleep_signal_repair* directory')
    return output


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def expected_processed(source_den):
    return {'generic': source_den['current_denoised_sha256'],
            'residual': source_den['residual']['mixed_sha256']}


def validate_entry(entry, source_den, batch):
    if set(entry) != {'batch_size', 'signal_sfreq_hz', 'modes', 'entry_sha256'}:
        raise ValueError('Invalid saved repair entry')
    payload = {key: value for key, value in entry.items() if key != 'entry_sha256'}
    if entry['entry_sha256'] != payload_hash(payload):
        raise ValueError('Saved repair entry checksum mismatch')
    if entry['batch_size'] != batch or entry['signal_sfreq_hz'] != 100.:
        raise ValueError('Saved repair batch or signal grid differs')
    if set(entry['modes']) != set(MODES):
        raise ValueError('Incomplete saved interfaces')
    for mode, expected in expected_processed(source_den).items():
        value = entry['modes'][mode]
        if set(value) != {'processed_sha256', 'signal_metrics'} or value['processed_sha256'] != expected:
            raise ValueError('Saved repair waveform hash differs: ' + mode)
        metrics = value['signal_metrics']
        if set(metrics) != METRICS or any(not math.isfinite(float(v)) for v in metrics.values()):
            raise ValueError('Invalid or incomplete signal metrics')


def repair_condition(out, key, source_cell, control, denoisers, alpha,
                     clean, noisy100, noisy256, hash_array, to100,
                     denoise, compute_signal, save):
    """One condition, atomically committing only hash-verified whole models.

    Callbacks keep the parity/commit mechanism independently testable on CPU.
    The production caller supplies the frozen runtime implementations.
    """
    noisy_hash = hash_array(noisy100)
    if noisy_hash != source_cell['current_noisy_sha256']:
        raise ValueError('Sleep contamination parity failed: ' + key)
    noise = source_cell['noise_type']
    cell = out['conditions'].setdefault(key, {
        'noise': noise, 'snr_db': float(source_cell['snr_db']),
        'noisy_sha256': noisy_hash, 'signal_sfreq_hz': 100., 'methods': {},
    })
    if (cell['noisy_sha256'] != noisy_hash or cell['signal_sfreq_hz'] != 100. or
            cell['noise'] != noise or float(cell['snr_db']) != float(source_cell['snr_db'])):
        raise ValueError('Changed resume contamination/grid: ' + key)
    if set(cell['methods']) - set(denoisers):
        raise ValueError('Unexpected denoiser in repair output')
    for den in denoisers:
        batch = int(control['parity'][den + '/' + noise]['batch_size'])
        expected = source_cell['denoisers'][den]
        if den in cell['methods']:
            validate_entry(cell['methods'][den], expected, batch)
            continue
        restored = denoise(noisy256, den, noise, batch)
        modes = {'generic': to100(restored[:, 0, :]),
                 'residual': to100((noisy256 + alpha * (restored - noisy256))[:, 0, :])}
        hashes = {mode: hash_array(value) for mode, value in modes.items()}
        if hashes != expected_processed(expected):
            raise ValueError('Sleep denoised parity failed: ' + key + '/' + den)
        # No signal calculation or success record occurs before both hashes pass.
        payload = {'batch_size': batch, 'signal_sfreq_hz': 100., 'modes': {
            mode: {'processed_sha256': hashes[mode], 'signal_metrics': compute_signal(
                noisy100[:, None, :], value[:, None, :], clean[:, None, :], sfreq=100.)}
            for mode, value in modes.items()
        }}
        entry = {**payload, 'entry_sha256': payload_hash(payload)}
        validate_entry(entry, expected, batch)
        cell['methods'][den] = entry
        save()
        print('REPAIRED_SIGNAL', out['identity']['job_id'], key, den, flush=True)
        del restored, modes


def validate_complete(out, source, control, configuration):
    if out.get('input_hashes') != control['input_hashes']:
        raise ValueError('Repair input hashes do not match control')
    expected = {f'{noise}_{snr:.1f}dB' for noise in configuration['artifacts']
                for snr in configuration['reuse_snr_db']}
    if set(out['conditions']) != expected:
        raise ValueError('Incomplete reused sleep signal conditions')
    denoisers = source['identity']['denoisers']
    for key, cell in out['conditions'].items():
        original = source['conditions'][key]
        if (set(cell['methods']) != set(denoisers) or
                cell['noisy_sha256'] != original['current_noisy_sha256'] or
                cell['signal_sfreq_hz'] != 100. or cell['noise'] != original['noise_type'] or
                float(cell['snr_db']) != float(original['snr_db'])):
            raise ValueError('Incomplete or changed repair condition: ' + key)
        for den, entry in cell['methods'].items():
            validate_entry(entry, original['denoisers'][den],
                           int(control['parity'][den + '/' + original['noise_type']]['batch_size']))


def begin(args):
    import fcntl
    configuration = spec()
    registry = read(args.registry)
    if registry['spec_sha256'] != file_sha(SPEC):
        raise ValueError('Registry differs from frozen SNR specification')
    jobs = [j for j in registry['jobs'] if j['id'] == args.job]
    if len(jobs) != 1 or jobs[0]['task'] != 'sleep':
        raise ValueError('Exactly one registered sleep job is required')
    job = jobs[0]
    args.output = output_location(args.output, args.registry)
    # Deliberately preserve the original worker's complete verification scope.
    # Optimizing repeated unrelated DEAP hashes requires a separate audited gate.
    verify_files(registry['code'])
    verify_files(registry['assets'])
    verify_files(job['assets'])
    source, control = read(job['source']), read(job['controls'])
    if source['status'] != 'complete' or control['status'] != 'complete':
        raise ValueError('Historical source/control is incomplete')
    if (len(source['identity']['denoisers']) != 5 or
            set(source['identity']['denoisers']) != {'EEGDnet', 'EEGIFNet', 'SimpleCNN', 'ResCNN', 'CT_DCENet'}):
        raise ValueError('Unexpected frozen sleep denoiser set')
    identity = {'version': VERSION, 'registry_sha256': file_sha(args.registry),
                'job_id': args.job, 'spec_sha256': file_sha(SPEC),
                'worker_sha256': file_sha(__file__), 'source_sha256': file_sha(job['source']),
                'control_sha256': file_sha(job['controls']), 'signal_sfreq_hz': 100.}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lock = args.output.with_suffix('.lock').open('a+')
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    out = read(args.output) if args.output.exists() else {
        'identity': identity, 'job': job, 'status': 'running', 'started_at': time.time(),
        'purpose': 'Recompute reused sleep neural signal metrics at 100 Hz only; no task metrics or training',
        'asset_verification': 'full registry code + global assets + job assets',
        'conditions': {},
    }
    if out['identity'] != identity:
        raise ValueError('Changed repair resume identity')
    if out['status'] == 'complete':
        validate_complete(out, source, control, configuration)
    else:
        atomic(args.output, out)
    return registry, job, source, control, out, lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    registry, job, source, control, out, lock = begin(args)
    if out['status'] == 'complete':
        print('ALREADY_COMPLETE', args.job, flush=True)
        return
    root = Path(registry['project_root'])
    os.chdir(root)
    sys.path.insert(0, str(root))
    import torch
    import run_sleep_artifact_eval as runtime
    from denoisers.inference import clear_cache
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from tasks.sleep import loader_npz as sleep
    torch.set_num_threads(2)
    helper = module('sleep_signal_repair_helpers', root / 'run_sleep_attnsleep_residual_grid_v1.py')
    x, labels, recording_ids = helper.load_test_only(
        SimpleNamespace(dataset=job['dataset'], cache_dir=root / 'prepared_cache_sleep_v1', verify_cache_hashes=True),
        runtime._resolve_split(job['dataset'], job['paradigm'], job['split']))
    old_path = root / source['source_manifest']
    record = read(old_path)['array_records']['y_true']
    saved_labels = np.load(old_path.parent / record['path'], allow_pickle=False)
    if not np.array_equal(labels, saved_labels) or runtime.sha256_array(saved_labels) != record['sha256']:
        raise ValueError('Sleep test labels differ')
    clean256 = runtime._to256(x)[:, None, :]
    clean100 = runtime._to100(clean256[:, 0, :])
    del x
    input_hashes = {key: runtime.sha256_array(value) for key, value in [
        ('clean100', clean100), ('clean256', clean256), ('labels', labels), ('recording_ids', recording_ids)]}
    if any(control['input_hashes'][key] != value for key, value in input_hashes.items()):
        raise ValueError('Sleep test input parity failed')
    out['input_hashes'] = input_hashes
    out['runtime'] = runtime._runtime()
    save = lambda: atomic(args.output, out)
    save()
    alpha = float(source['identity']['alpha'])
    seed = runtime._stable_seed(runtime.BASE_SPLIT_SEED, job['dataset'], job['paradigm'], job['split'])
    injector = NoiseInjectorV2(sfreq=256, seed=43, artifact_partition='test',
                              channel_names=[sleep.DECODE_CHANNEL[job['dataset']]['name']])
    device = 'cuda:' + args.gpu

    def denoise(data, den, noise, batch):
        try:
            return denoise_overlap_add(data, den, noise, job['dataset'], False, device,
                                       trial_batch_size=batch)
        finally:
            clear_cache()

    for noise in spec()['artifacts']:
        injection = injector.inject_dB(clean256, noise, snr_db=[0.],
                                        seed=runtime._stable_seed(seed, 'test', noise))
        for snr in spec()['reuse_snr_db']:
            key = f'{noise}_{snr:.1f}dB'
            noisy256 = clean256 + injection['noise'] * (10. ** (-.05 * snr))
            noisy100 = runtime._to100(noisy256[:, 0, :])
            repair_condition(out, key, source['conditions'][key], control,
                             source['identity']['denoisers'], alpha, clean100,
                             noisy100, noisy256, runtime.sha256_array, runtime._to100,
                             denoise, runtime.compute_all_signal_metrics, save)
            del noisy256, noisy100
    validate_complete(out, source, control, spec())
    out.update(status='complete', finished_at=time.time(), metric_records=80)
    save()
    print('COMPLETE', args.job, flush=True)


if __name__ == '__main__':
    main()
