"""Read-only historical MI replay; writes new controls into a separate root.

Run on the trusted experiment server; its own hashed classifier pickles are loaded.
No training, parameter search, source-result overwrite, or test-subset selection.
"""
from __future__ import annotations
import argparse, importlib, json, os, sys, time
from pathlib import Path
import numpy as np
from benchmark_v1.freeze import verify
from benchmark_v1.classical import wavelet_bayes

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project-root',type=Path,required=True)
    ap.add_argument('--source',type=Path,required=True,help='Historical split manifest')
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--gpu',default='0')
    ap.add_argument('--batch-size',type=int,default=128)
    args=ap.parse_args()
    root=args.project_root.resolve(); source=args.source.resolve(); output=args.output.resolve()
    if root not in source.parents: raise ValueError('Source must be inside project root')
    if output==source or output.parent==source.parent: raise ValueError('Controls require a separate output root')
    os.chdir(root); sys.path.insert(0,str(root))
    R=importlib.import_module('run_mi_v2_artifact_eval')
    import torch
    torch.set_num_threads(2)
    contract_sha=verify()
    src=R._read_json(source)
    if src['status']!='complete': raise ValueError('Incomplete source')
    identity={'source_sha256':R.sha256_file(source),'contract_sha256':contract_sha,'worker_sha256':R.sha256_file(Path(__file__)), 'classical_sha256':R.sha256_file(Path(__file__).with_name('classical.py'))}
    output.parent.mkdir(parents=True,exist_ok=True)
    lock=R._hold_process_lock(output.with_suffix('.run.lock'))
    if output.exists():
        out=R._read_json(output)
        if out['identity']!=identity: raise ValueError('Replay identity changed; use a new output root')
        if out['status']=='complete': print('SKIP',output,flush=True); return
    else:
        out={'schema_version':1,'identity':identity,'task':src['task'],'paradigm':src['paradigm'],'split':src['split'],'status':'running','clean':{},'clean_processed':{},'conditions':{},'started_at':time.time(),'runtime':R._runtime()}
    # Reject changed prediction, corruption or denoising semantics. The old runner
    # itself had a later denoiser-list extension and is recorded, not byte-gated.
    protected=['classifiers/external/eegnet_ref.py','classifiers/external/ifnet.py','run_decoder_v2.py','utils/noise_injector_v2.py','utils/denoising_windows.py','denoisers/inference.py','evaluation/metrics.py']
    compatibility=[]
    for name in protected:
        actual=R.sha256_file(root/name); expected=src['code_sha256'][name]
        if actual!=expected:
            # Reviewed addition: window_batch is an opt-in fine-tuned-only
            # branch. This replay uses generic inference and window_batch=0.
            # Exact historical noisy-denoised hashes are still required below.
            if (name,expected,actual)!=('utils/denoising_windows.py','bbdfa6fe94a57757f51d9ae4c4616a26fa445a5d757ac118dd8ce18537a1b082','361a635814553558b851ced94f9cee22fcd880a37b8a2c687dec03d8ebd83b0a'):
                raise ValueError('Historical dependency changed: '+name)
            compatibility.append({'path':name,'historical_sha256':expected,'current_sha256':actual,'reason':'reviewed opt-in fine-tuned window batching; generic path unchanged; requires exact 0-dB denoised hashes for every artifact/model/split'})
    out['compatibility']=compatibility
    out['code_sha256']=R._code_identity()
    meta=src['split_meta']; cache=root/meta['cache_root']
    if src['paradigm']=='zero_cal':
        folder=cache/'folds'/src['split']; cm=R._read_json(folder/'manifest.json'); names=('test_clean','test_labels')
    else:
        folder=cache/src['split']; cm=R._read_json(folder/'manifest.json'); names=('session2_clean','session2_labels')
    X=np.asarray(R.load_array(folder,cm['arrays'][names[0]],verify_hash=True),dtype=np.float32)
    y=np.asarray(R.load_array(folder,cm['arrays'][names[1]],verify_hash=True))
    recorded_y=R.load_array(source.parent,src['array_records']['y_true'],verify_hash=True)
    if not np.array_equal(y,recorded_y): raise ValueError('Historical test labels differ')
    if src['noise_types']!=['EOG','EMG','ECG','motion'] or src['snr_levels']!=[-5.0,0.0,5.0]: raise ValueError('Unexpected conditions')
    window=R._Window(*src['window']); device='cuda:'+args.gpu
    classifiers={}
    for key,train in src['training'].items():
        classifiers[key]=R._load_pickle(source.parent/'classifier_checkpoints'/key,train['checkpoint'])
    def predict(key,x): return R._predict_metrics(classifiers[key],x,y,device,window)
    def save(): R.atomic_json_dump(out,output)
    for key in classifiers:
        if key in out['clean']: continue
        protocol,den,clf=key.split('/')
        got=predict(key,X)
        expected=src['clean'][clf][protocol]
        if protocol=='denoiser_aware': expected=expected[den]
        if abs(got['balanced_accuracy']-expected['balanced_accuracy'])>1e-7: raise ValueError('Clean checkpoint parity failed: '+key)
        out['clean'][key]=got; save()
    injector=R.NoiseInjectorV2(sfreq=256,seed=43,artifact_partition='test',channel_names=meta.get('channels'))
    # Bind clean-preservation controls to verified historical denoising semantics.
    # A code-hash exception alone never establishes equivalence.
    out.setdefault('denoising_parity',{})
    for noise in src['noise_types']:
        injected=injector.inject_dB(X,noise,snr_db=[0.0],seed=R._stable_seed(meta['fold_seed'],'test',noise))
        noisy=X+injected['noise']
        condition=src['conditions'][noise+'_0.0dB']
        if R.sha256_array(noisy)!=condition['noisy_sha256']:raise ValueError('Parity noisy hash mismatch')
        for den in src['denoisers']:
            key=den+'/'+noise
            if key in out['denoising_parity']:continue
            restored=R.denoise_overlap_add(noisy,den,noise,src['task'],False,device,trial_batch_size=args.batch_size)
            actual=R.sha256_array(restored); expected=condition['denoisers'][den]['denoised_sha256']
            if actual!=expected:raise ValueError('Historical denoised output hash mismatch: '+key)
            out['denoising_parity'][key]={'sha256':actual,'exact_match':True};save()
            from denoisers.inference import clear_cache
            clear_cache();del restored
    del noisy,injected
    # One clean processed control per artifact-specific denoiser checkpoint.
    # Wavelet has no artifact-dependent parameters; compute it only once.
    for den in list(src['denoisers'])+['WaveletBayes']:
        noises=['all'] if den=='WaveletBayes' else src['noise_types']
        for noise in noises:
            key=den+'/'+noise
            if key in out['clean_processed']: continue
            processed=wavelet_bayes(X) if den=='WaveletBayes' else R.denoise_overlap_add(X,den,noise,src['task'],False,device,trial_batch_size=args.batch_size)
            metrics={}
            for ck in classifiers:
                protocol,trained_den,clf=ck.split('/')
                if protocol=='denoiser_aware' and trained_den!=den: continue
                metrics[ck]=predict(ck,processed)
            out['clean_processed'][key]={'metrics':metrics,'processed_sha256':R.sha256_array(processed)}; save()
            from denoisers.inference import clear_cache
            clear_cache(); del processed
    for noise in src['noise_types']:
        injected=injector.inject_dB(X,noise,snr_db=[0.0],seed=R._stable_seed(meta['fold_seed'],'test',noise))
        for snr in src['snr_levels']:
            ck=f'{noise}_{float(snr):.1f}dB'
            if ck in out['conditions']: continue
            noisy=X+injected['noise']*(10.0**(-0.05*snr))
            expected=src['conditions'][ck]
            if R.sha256_array(noisy)!=expected['noisy_sha256']: raise ValueError('Noisy input hash mismatch: '+ck)
            if injected['spatial_mixing_sha256']!=expected['spatial_mixing_sha256']: raise ValueError('Spatial hash mismatch')
            raw={key:predict(key,noisy) for key in classifiers}
            for key,got in raw.items():
                protocol,den,clf=key.split('/')
                if protocol!='denoiser_aware' and abs(got['balanced_accuracy']-expected['noisy'][clf][protocol]['balanced_accuracy'])>1e-7: raise ValueError('Noisy baseline parity failed: '+key)
            wave=wavelet_bayes(noisy)
            wave_metrics={key:predict(key,wave) for key in classifiers if not key.startswith('denoiser_aware/')}
            out['conditions'][ck]={'noisy_sha256':expected['noisy_sha256'],'spatial_mixing_sha256':expected['spatial_mixing_sha256'],'noisy':raw,'WaveletBayes':{'metrics':wave_metrics,'signal_metrics':R.compute_all_signal_metrics(noisy,wave,X,sfreq=256.0)}}
            save(); print('CELL',src['task'],src['paradigm'],src['split'],ck,flush=True)
            del noisy,wave
    out['status']='complete'; out['finished_at']=time.time(); save()
    print('COMPLETE',output,flush=True)

if __name__=='__main__': main()
