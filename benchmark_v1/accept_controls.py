"""Validate full supplemental-control coverage without selecting by performance."""
import argparse
from pathlib import Path
from benchmark_v1.control_common import read, file_sha, atomic


def validate(registry_path, output_root):
    registry=read(registry_path);root=Path(output_root);registry_sha=file_sha(registry_path)
    counts={'sleep_shards':0,'emotion_shards':0,'sleep_clean_task_cells':0,'sleep_wavelet_task_cells':0,'emotion_clean_task_cells':0,'emotion_wavelet_task_cells':0}
    errors=[]
    conditions={f'{a}_{s:.1f}dB' for a in ['EOG','EMG','ECG','motion'] for s in [-5.,0.,5.]}
    for job in registry['jobs']:
        path=root/job['id']/'manifest.json'
        if not path.exists():errors.append(job['id']+': missing');continue
        d=read(path)
        if d['status']!='complete':errors.append(job['id']+': incomplete');continue
        try:
            if d['identity']['pilot'] or d['identity']['registry_sha256']!=registry_sha:raise ValueError('pilot/registry mismatch')
            if set(d['conditions'])!=conditions:raise ValueError('condition grid mismatch')
            if job['task']=='sleep':
                expected={f'{den}/{noise}' for den in ['EEGDnet','EEGIFNet','SimpleCNN','ResCNN','CT_DCENet'] for noise in ['EOG','EMG','ECG','motion']}
                if set(d['parity'])!=expected or not all(v['exact_generic'] and v['exact_residual'] for v in d['parity'].values()):raise ValueError('sleep parity incomplete')
                if set(d['clean_processed'])!=expected|{'WaveletBayes'}:raise ValueError('clean grid mismatch')
                for key in expected:
                    for mode in ['generic','residual']:
                        keys={'frozen_clean/none','noise_augmented/none','denoiser_aware/'+key.split('/')[0]}
                        if set(d['clean_processed'][key][mode]['metrics'])!=keys:raise ValueError('missing clean protocol')
                        counts['sleep_clean_task_cells']+=len(keys)
                for c in d['conditions'].values():
                    for mode in ['generic','residual']:
                        if set(c['WaveletBayes'][mode]['metrics'])!={'frozen_clean/none','noise_augmented/none'}:raise ValueError('wavelet protocol mismatch')
                        counts['sleep_wavelet_task_cells']+=2
                counts['sleep_shards']+=1
            else:
                expected={f'{den}/{noise}' for den in ['EEGDnet','EEGIFNet','SimpleCNN'] for noise in ['EOG','EMG','ECG','motion']}
                families={'V_TS','A_TS','V_DC','A_DC'}
                if set(d['clean_processed'])!=expected|{'WaveletBayes'}:raise ValueError('clean grid mismatch')
                for key in expected:
                    if set(d['clean_processed'][key]['metrics'])!=families:raise ValueError('family mismatch')
                    counts['emotion_clean_task_cells']+=4
                for ck,c in d['conditions'].items():
                    if not d['parity'][ck]['metrics_match'] or set(c['historical_parity'])!={'EEGDnet','EEGIFNet','SimpleCNN'}:raise ValueError('historical replay incomplete')
                    if not all(v['all_family_metrics_match'] for v in c['historical_parity'].values()):raise ValueError('historical mismatch')
                    if set(c['WaveletBayes']['metrics'])!=families:raise ValueError('wavelet family mismatch')
                    counts['emotion_wavelet_task_cells']+=4
                counts['emotion_shards']+=1
        except (KeyError,ValueError) as e:errors.append(job['id']+': '+str(e))
    result={'registry_sha256':registry_sha,'status':'passed' if not errors else 'incomplete_or_invalid','expected_jobs':len(registry['jobs']),**counts,'errors':errors}
    atomic(root/'acceptance.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
    result=validate(a.registry,a.output_root);print(result)
    return bool(result['errors'])


if __name__=='__main__':raise SystemExit(main())
