"""Supplement latest sleep cohorts with clean preservation and fixed classical controls."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
from benchmark_v1.control_common import begin, read, module, atomic, finish, close, fixed_f1
from benchmark_v1.classical import wavelet_bayes


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',default='0');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    registry,job,out,lock=begin(a.registry,a.job,a.output,__file__,a.pilot)
    if out['status']=='complete':return
    root=Path(registry['project_root']);os.chdir(root);sys.path.insert(0,str(root))
    import torch
    from sklearn.metrics import f1_score
    import run_sleep_artifact_eval as R
    from denoisers.inference import clear_cache
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from tasks.sleep import loader_npz as sleep
    torch.set_num_threads(2)
    H=module('sleep_control_helpers',root/'run_sleep_attnsleep_residual_grid_v1.py')
    src=read(job['source']);decoder=job['decoder'];identity=src['identity'];alpha=float(identity['alpha']);device='cuda:'+a.gpu
    save=lambda:atomic(a.output,out)
    out['runtime']=R._runtime();out['decode_sfreq']=100;out['wavelet_sfreq']=100
    classifiers={}
    for key,record in src['checkpoints'].items():classifiers[key.rsplit('/',1)[0]]=R._pickle_load_cpu(root/record['path'])
    spec=R._resolve_split(job['dataset'],job['paradigm'],job['split'])
    args=SimpleNamespace(dataset=job['dataset'],cache_dir=root/'prepared_cache_sleep_v1',verify_cache_hashes=True)
    x,y,rec_ids=H.load_test_only(args,spec)
    old=read(root/src['source_manifest']);yrec=old['array_records']['y_true']
    recorded=np.load((root/src['source_manifest']).parent/yrec['path'],allow_pickle=False)
    if not np.array_equal(y,recorded) or R.sha256_array(recorded)!=yrec['sha256']:raise ValueError('Sleep test labels changed')
    clean256=R._to256(x)[:,None,:];clean=R._to100(clean256[:,0,:]);del x
    out['input_hashes']={'clean100':R.sha256_array(clean),'clean256':R.sha256_array(clean256),'labels':R.sha256_array(y),'recording_ids':R.sha256_array(rec_ids)}
    def predict(key,data):
        clf=classifiers[key];R._to_device(clf,device)
        try:proba=R._predict_proba(clf,decoder,data,rec_ids)
        finally:R._to_device(clf,'cpu');torch.cuda.empty_cache()
        pred=proba.argmax(axis=1);f1=f1_score(y,pred,labels=np.arange(5),average=None,zero_division=0)
        return {'macro_f1':float(f1.mean()),'accuracy':float(np.mean(pred==y)),**{f'f1_class_{i}':float(v) for i,v in enumerate(f1)}}
    for key in classifiers:
        if key in out['clean']:continue
        protocol,den=key.split('/');expected=src['clean_current'][decoder][protocol]
        if protocol=='denoiser_aware':expected=expected[den]
        value=predict(key,clean);close(value['macro_f1'],fixed_f1(expected,5),'clean/'+key)
        out['clean'][key]=value;save()
    noises=['EOG'] if a.pilot else identity['noise_types'];dens=['EEGDnet'] if a.pilot else identity['denoisers'];snrs=[0.] if a.pilot else identity['snr_levels']
    split_seed=R._stable_seed(R.BASE_SPLIT_SEED,job['dataset'],job['paradigm'],job['split'])
    injector=NoiseInjectorV2(sfreq=256,seed=43,artifact_partition='test',channel_names=[sleep.DECODE_CHANNEL[job['dataset']]['name']])
    def denoise(data,den,noise,batch):
        result=denoise_overlap_add(data,den,noise,job['dataset'],False,device,trial_batch_size=batch);clear_cache();return result
    # Fixed waveform outputs for the clean native-rate classical reference.
    if 'WaveletBayes' not in out['clean_processed']:
        wave=wavelet_bayes(clean[:,None,:])[:,0,:];entries={}
        for mode,value in [('generic',wave),('residual',clean+alpha*(wave-clean))]:
            entries[mode]={'metrics':{key:predict(key,value) for key in ['frozen_clean/none','noise_augmented/none']},'processed_sha256':R.sha256_array(value),'signal_metrics':{'RRMSE':float(np.sqrt(np.mean((value-clean)**2)/np.mean(clean**2)))}}
        out['clean_processed']['WaveletBayes']=entries;save()
    for noise in noises:
        injected=injector.inject_dB(clean256,noise,snr_db=[0.],seed=R._stable_seed(split_seed,'test',noise))
        source0=next(c for c in src['conditions'].values() if c['noise_type']==noise and float(c['snr_db'])==0.)
        noisy0=clean256+injected['noise']
        if R.sha256_array(R._to100(noisy0[:,0,:]))!=source0['current_noisy_sha256']:raise ValueError('Latest sleep cohort noisy hash differs')
        for den in dens:
            key=den+'/'+noise
            if key not in out['parity']:
                expected=source0['denoisers'][den]
                for batch in [16,8]:
                    restored=denoise(noisy0,den,noise,batch)
                    actual=R.sha256_array(R._to100(restored[:,0,:]))
                    if actual==expected['current_denoised_sha256']:break
                else:raise ValueError('Latest sleep cohort denoised hash differs: '+key)
                mixed=R._to100((noisy0+alpha*(restored-noisy0))[:,0,:])
                if R.sha256_array(mixed)!=expected['residual']['mixed_sha256']:raise ValueError('Residual hash differs: '+key)
                out['parity'][key]={'exact_generic':True,'exact_residual':True,'batch_size':batch};save();del restored,mixed
            if key not in out['clean_processed']:
                restored=denoise(clean256,den,noise,out['parity'][key]['batch_size']);entries={}
                for mode,value256 in [('generic',restored),('residual',clean256+alpha*(restored-clean256))]:
                    value=R._to100(value256[:,0,:]);keys=['frozen_clean/none','noise_augmented/none','denoiser_aware/'+den]
                    entries[mode]={'metrics':{k:predict(k,value) for k in keys},'processed_sha256':R.sha256_array(value),'signal_metrics':{'RRMSE':float(np.sqrt(np.mean((value-clean)**2)/np.mean(clean**2)))}}
                out['clean_processed'][key]=entries;save();del restored
                print('CLEAN',a.job,key,flush=True)
        del noisy0
        for snr in snrs:
            ck=f'{noise}_{float(snr):.1f}dB'
            if ck in out['conditions']:continue
            expected=next(c for c in src['conditions'].values() if c['noise_type']==noise and float(c['snr_db'])==float(snr))
            noisy=R._to100((clean256+injected['noise']*(10.**(-.05*float(snr))))[:,0,:])
            if R.sha256_array(noisy)!=expected['current_noisy_sha256']:raise ValueError('Noisy hash mismatch: '+ck)
            metrics={k:predict(k,noisy) for k in ['frozen_clean/none','noise_augmented/none']}
            for k,v in metrics.items():close(v['macro_f1'],fixed_f1(expected['noisy'][decoder][k.split('/')[0]],5),'noisy/'+ck+'/'+k)
            wave=wavelet_bayes(noisy[:,None,:])[:,0,:];waveforms={}
            for mode,value in [('generic',wave),('residual',noisy+alpha*(wave-noisy))]:
                waveforms[mode]={'metrics':{k:predict(k,value) for k in metrics},'processed_sha256':R.sha256_array(value),'signal_metrics':R.compute_all_signal_metrics(noisy[:,None,:],value[:,None,:],clean[:,None,:],sfreq=100.)}
            out['conditions'][ck]={'noisy_sha256':R.sha256_array(noisy),'noisy':metrics,'WaveletBayes':waveforms};save()
            print('CELL',a.job,ck,flush=True)
    finish(a.output,out)


if __name__=='__main__':main()
