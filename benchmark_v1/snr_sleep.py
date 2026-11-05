"""Inference-only sleep SNR extension with exact historical interface parity."""
import os,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from benchmark_v1.control_common import read,atomic,module,close
from benchmark_v1.snr_common import arguments,begin,finish,spec
from benchmark_v1.classical import wavelet_bayes

def main():
    a=arguments();r,j,out,lock=begin(a)
    if out['status']=='complete':return
    root=Path(r['project_root']);os.chdir(root);sys.path.insert(0,str(root))
    import torch
    from sklearn.metrics import f1_score
    import run_sleep_artifact_eval as R
    from denoisers.inference import clear_cache
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from tasks.sleep import loader_npz as sleep
    torch.set_num_threads(2);H=module('snr_sleep_helpers',root/'run_sleep_attnsleep_residual_grid_v1.py')
    src=read(j['source']);control=read(j['controls']);identity=src['identity'];alpha=float(identity['alpha']);decoder=j['decoder'];device='cuda:'+a.gpu
    clfs={key.rsplit('/',1)[0]:R._pickle_load_cpu(root/rec['path']) for key,rec in src['checkpoints'].items()}
    x,y,rec_ids=H.load_test_only(SimpleNamespace(dataset=j['dataset'],cache_dir=root/'prepared_cache_sleep_v1',verify_cache_hashes=True),R._resolve_split(j['dataset'],j['paradigm'],j['split']))
    old=read(root/src['source_manifest']);record=old['array_records']['y_true'];yp=np.load((root/src['source_manifest']).parent/record['path'],allow_pickle=False)
    if not np.array_equal(y,yp) or R.sha256_array(yp)!=record['sha256']:raise ValueError('Sleep label parity')
    clean256=R._to256(x)[:,None,:];clean=R._to100(clean256[:,0,:]);del x
    def predict(key,data):
        clf=clfs[key];R._to_device(clf,device)
        try:proba=R._predict_proba(clf,decoder,data,rec_ids)
        finally:R._to_device(clf,'cpu');torch.cuda.empty_cache()
        pred=proba.argmax(axis=1);f=f1_score(y,pred,labels=np.arange(5),average=None,zero_division=0)
        return {'macro_f1':float(f.mean()),'accuracy':float(np.mean(pred==y)),**{f'f1_class_{i}':float(v) for i,v in enumerate(f)}}
    def save():atomic(a.output,out)
    def denoise(x,den,noise,batch):
        z=denoise_overlap_add(x,den,noise,j['dataset'],False,device,trial_batch_size=batch);clear_cache();return z
    for key in clfs:close(predict(key,clean)['macro_f1'],control['clean'][key]['macro_f1'],'sleep clean/'+key)
    if any(R.sha256_array(v)!=control['input_hashes'][k] for k,v in [('clean100',clean),('clean256',clean256),('labels',y),('recording_ids',rec_ids)]):raise ValueError('Sleep test data changed')
    seed=R._stable_seed(R.BASE_SPLIT_SEED,j['dataset'],j['paradigm'],j['split']);injector=NoiseInjectorV2(sfreq=256,seed=43,artifact_partition='test',channel_names=[sleep.DECODE_CHANNEL[j['dataset']]['name']])
    for noise in spec()['artifacts']:
        inj=injector.inject_dB(clean256,noise,snr_db=[0.],seed=R._stable_seed(seed,'test',noise))
        for s in spec()['reuse_snr_db']:
            old=src['conditions'][f'{noise}_{s:.1f}dB']
            if R.sha256_array(R._to100((clean256+inj['noise']*(10.**(-.05*s)))[:,0,:]))!=old['current_noisy_sha256']:raise ValueError('Sleep contamination parity')
        for den in identity['denoisers']:
            pk=den+'/'+noise
            if pk in out['parity']:continue
            batch=control['parity'][pk]['batch_size'];x0=clean256+inj['noise'];z=denoise(x0,den,noise,batch);old=src['conditions'][f'{noise}_0.0dB']['denoisers'][den]
            if R.sha256_array(R._to100(z[:,0,:]))!=old['current_denoised_sha256'] or R.sha256_array(R._to100((x0+alpha*(z-x0))[:,0,:]))!=old['residual']['mixed_sha256']:raise ValueError('Sleep denoised parity '+pk)
            out['parity'][pk]={'batch_size':batch};save();del z,x0
        for snr in spec()['new_snr_db']:
            ck=f'{noise}_{snr:.1f}dB';x256=clean256+inj['noise']*(10.**(-.05*snr));x=R._to100(x256[:,0,:]);cell=out['conditions'].setdefault(ck,{'noise':noise,'snr_db':snr,'methods':{}})
            if 'noisy' not in cell:cell.update(noisy={k:predict(k,x) for k in clfs},noisy_sha256=R.sha256_array(x));save()
            for den in identity['denoisers']+['WaveletBayes']:
                if den in cell['methods']:continue
                if den=='WaveletBayes':
                    z=wavelet_bayes(x[:,None,:])[:,0,:];modes={'generic':z,'residual':x+alpha*(z-x)}
                else:
                    z=denoise(x256,den,noise,out['parity'][den+'/'+noise]['batch_size']);modes={'generic':R._to100(z[:,0,:]),'residual':R._to100((x256+alpha*(z-x256))[:,0,:])}
                keys=[k for k in clfs if not k.startswith('denoiser_aware/') or k.split('/')[1]==den]
                cell['methods'][den]={mode:{'metrics':{k:predict(k,v) for k in keys},'processed_sha256':R.sha256_array(v),'signal_metrics':R.compute_all_signal_metrics(x[:,None,:],v[:,None,:],clean[:,None,:],sfreq=100.)} for mode,v in modes.items()}
                save();del z,modes
            print('CELL',j['id'],ck,flush=True)
    finish(a,out)

if __name__=='__main__':main()
