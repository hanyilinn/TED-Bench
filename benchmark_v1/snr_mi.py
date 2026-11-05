"""Inference-only MI extension, preserving original contamination arithmetic."""
import os,sys
from pathlib import Path
import numpy as np
from benchmark_v1.control_common import read,atomic,close
from benchmark_v1.snr_common import arguments,begin,finish,spec
from benchmark_v1.classical import wavelet_bayes

def main():
    a=arguments();r,j,out,lock=begin(a)
    if out['status']=='complete':return
    root=Path(r['project_root']);os.chdir(root);sys.path.insert(0,str(root))
    import torch
    import run_mi_v2_artifact_eval as R
    from denoisers.inference import clear_cache
    torch.set_num_threads(2);src=read(j['source']);control=read(j['controls']);meta=src['split_meta']
    cache=root/meta['cache_root'];source=Path(j['source']);device='cuda:'+a.gpu
    folder=cache/'folds'/src['split'] if src['paradigm']=='zero_cal' else cache/src['split']
    names=('test_clean','test_labels') if src['paradigm']=='zero_cal' else ('session2_clean','session2_labels')
    cm=read(folder/'manifest.json');X=np.asarray(R.load_array(folder,cm['arrays'][names[0]],verify_hash=True),dtype=np.float32);y=np.asarray(R.load_array(folder,cm['arrays'][names[1]],verify_hash=True))
    if not np.array_equal(y,R.load_array(source.parent,src['array_records']['y_true'],verify_hash=True)):raise ValueError('MI label parity')
    window=R._Window(*src['window']);clfs={key:R._load_pickle(source.parent/'classifier_checkpoints'/key,tr['checkpoint']) for key,tr in src['training'].items()}
    def predict(key,data):return R._predict_metrics(clfs[key],data,y,device,window)
    def save():atomic(a.output,out)
    for key in clfs:close(predict(key,X)['balanced_accuracy'],control['clean'][key]['balanced_accuracy'],'MI clean/'+key)
    injector=R.NoiseInjectorV2(sfreq=256,seed=43,artifact_partition='test',channel_names=meta.get('channels'))
    for noise in spec()['artifacts']:
        inj=injector.inject_dB(X,noise,snr_db=[0.],seed=R._stable_seed(meta['fold_seed'],'test',noise))
        for s in spec()['reuse_snr_db']:
            old=src['conditions'][f'{noise}_{s:.1f}dB'];x=X+inj['noise']*(10.**(-.05*s))
            if R.sha256_array(x)!=old['noisy_sha256'] or inj['spatial_mixing_sha256']!=old['spatial_mixing_sha256']:raise ValueError('MI contamination parity')
        for den in src['denoisers']:
            pk=den+'/'+noise
            if pk in out['parity']:continue
            z=R.denoise_overlap_add(X+inj['noise'],den,noise,src['task'],False,device,trial_batch_size=128)
            if R.sha256_array(z)!=src['conditions'][f'{noise}_0.0dB']['denoisers'][den]['denoised_sha256']:raise ValueError('MI denoised parity '+pk)
            out['parity'][pk]=True;save();del z;clear_cache()
        for snr in spec()['new_snr_db']:
            ck=f'{noise}_{snr:.1f}dB';x=X+inj['noise']*(10.**(-.05*snr))
            cell=out['conditions'].setdefault(ck,{'noise':noise,'snr_db':snr,'methods':{}})
            if 'noisy' not in cell:
                cell.update(noisy={k:predict(k,x) for k in clfs},noisy_sha256=R.sha256_array(x),spatial_mixing_sha256=inj['spatial_mixing_sha256']);save()
            for den in src['denoisers']+['WaveletBayes']:
                if den in cell['methods']:continue
                z=wavelet_bayes(x) if den=='WaveletBayes' else R.denoise_overlap_add(x,den,noise,src['task'],False,device,trial_batch_size=128)
                keys=[k for k in clfs if not k.startswith('denoiser_aware/') or k.split('/')[1]==den]
                cell['methods'][den]={'native':{'metrics':{k:predict(k,z) for k in keys},'processed_sha256':R.sha256_array(z),'signal_metrics':R.compute_all_signal_metrics(x,z,X,sfreq=256.)}};save();del z;clear_cache()
            print('CELL',j['id'],ck,flush=True)
    finish(a,out)

if __name__=='__main__':main()
