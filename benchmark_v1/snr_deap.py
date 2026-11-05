"""Reuse all 7,200 matched-budget DEAP checkpoints; never train or copy them."""
from pathlib import Path
import time
import numpy as np
from benchmark_v1.control_common import read,atomic,file_sha,close
from benchmark_v1.snr_common import arguments,begin,finish,spec,cache_path,retire_cache
from benchmark_v1.deap_extension import runtime,assert_splits,metric
from benchmark_v1.classical import wavelet_bayes

def main():
    a=arguments();r,j,out,lock=begin(a)
    if out['status']=='complete':return
    import torch
    dr=read(r['deap_registry']);base,source,device=runtime(dr,a.gpu)
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from utils.prepared_cache_v4 import sha256_array
    from evaluation.metrics import compute_all_signal_metrics
    import denoisers.inference_finetuned as ft
    ft._FINETUNED_DIR=Path(dr['checkpoint_root']);ft.clear_ft_cache()
    subject=j['subject'];oldcache=Path(j['cache']);cm=read(oldcache/'manifest.json');newcache=a.output.parent/'new_test_cache'
    out.setdefault('cache_files',{});out.setdefault('models',{});out.setdefault('reused_signal',{})
    save=lambda:atomic(a.output,out)
    def load_old(name):
        path=oldcache/(name+'.npy')
        if file_sha(path)!=cm['files'][name]:raise ValueError('Original DEAP cache changed '+name)
        return np.load(path,mmap_mode='r',allow_pickle=False)
    clean=load_old('clean');labels={e:load_old('labels_'+e) for e in ['V','A']}
    v,lv=base.load_subject(source,'V',subject);raw=base.segments_to_continuous(v)
    if not np.array_equal(lv,labels['V']):raise ValueError('DEAP labels changed')
    previous=read(j['reference']['controls']);alphas=read(j['reference']['evaluation'])['locked_alpha'];dens=['EEGDnet','EEGIFNet','SimpleCNN','WaveletBayes']
    injector=NoiseInjectorV2(sfreq=128.,seed=base.stable_seed(20260926,'v2_test_injector',subject),noise_dir=Path(dr['noise_root']),artifact_partition='test',split_seed=1,channel_names=list(base.CHANNELS))
    def restored(x,den,noise):
        if den=='WaveletBayes':return wavelet_bayes(x)
        z=denoise_overlap_add(x,den,noise,task_name='final12',use_finetuned=True,device=str(device),window_size=512,hop_size=256,trial_batch_size=8,window_batch=2048)
        return x+np.float32(alphas[den+'|'+noise])*(z-x)
    def put(name,array):
        p=cache_path(newcache,name);p.parent.mkdir(parents=True,exist_ok=True)
        with p.with_suffix('.tmp').open('wb') as f:np.save(f,array,allow_pickle=False)
        p.with_suffix('.tmp').replace(p);out['cache_files'][name]=file_sha(p)
    # A completed model cohort can resume an interrupted cache retirement without
    # recreating large test waveforms. Acceptance below still hashes predictions.
    if len(out['models'])!=len(j['models']):
        for noise in spec()['artifacts']:
            if noise not in out['parity']:
                inj=injector.inject_dB(raw,noise,snr_db=[-5.,0.],seed=base.stable_seed(20260926,subject,noise))
                for si,s in enumerate([-5,0]):
                    x=inj['noisy'][si*40:(si+1)*40]
                    if sha256_array(x)!=previous['conditions'][f'{noise}_{s:.1f}dB']['noisy_sha256']:raise ValueError('DEAP contamination parity')
                    ck=f'{noise}_{s:.1f}dB';out['reused_signal'][ck]={}
                    for den in dens:
                        cached=load_old('test/'+den+'/'+ck)
                        out['reused_signal'][ck][den]={'processed_sha256':sha256_array(cached),'signal_metrics':compute_all_signal_metrics(x,cached,clean,sfreq=128.)}
                for den in dens:
                    z=restored(x,den,noise);old=previous['conditions'][f'{noise}_0.0dB']
                    h=old['WaveletBayes']['processed_sha256'] if den=='WaveletBayes' else old['historical_parity'][den]['processed_sha256']
                    if sha256_array(z)!=h:raise ValueError('DEAP denoising parity '+den)
                    del z;ft.clear_ft_cache()
                out['parity'][noise]=True;save();del inj
            for snr in spec()['new_snr_db']:
                ck=f'{noise}_{snr:.1f}dB';keys=['test/'+den+'/'+ck for den in ['Identity']+dens]
                if ck in out['conditions'] and all(k in out['cache_files'] and cache_path(newcache,k).exists() for k in keys):continue
                inj=injector.inject_dB(raw,noise,snr_db=[float(snr)],seed=base.stable_seed(20260926,subject,noise));x=inj['noisy'];cell={'noise':noise,'snr_db':snr,'noisy_sha256':sha256_array(x),'signal':{}}
                put('test/Identity/'+ck,x)
                for den in dens:
                    z=restored(x,den,noise);put('test/'+den+'/'+ck,z)
                    cell['signal'][den]={'processed_sha256':sha256_array(z),'signal_metrics':compute_all_signal_metrics(x,z,clean,sfreq=128.)};del z;ft.clear_ft_cache()
                out['conditions'][ck]=cell;save();del inj,x
                print('CACHE',subject,ck,flush=True)
        for name,sha in out['cache_files'].items():
            if file_sha(cache_path(newcache,name))!=sha:raise ValueError('New DEAP cache corrupted')
        for model_spec in j['models']:
            family,seed,arm=[model_spec[k] for k in ['family','seed','arm']];mid=f'{family}/seed{seed}/{arm}'
            if mid in out['models']:continue
            oldpath=Path(model_spec['manifest']);old=read(oldpath);ep,short=family.split('_');decoder={'TS':'TSception','DC':'DeepConvNet'}[short]
            folds=cm['splits'][family];assert_splits(folds)
            methods=['Identity']+dens if arm in ['FC','NA'] else ['Identity',arm[3:]]
            keys=['test/'+den+'/'+ck for ck in out['conditions'] for den in methods]
            logits={k:np.empty((40,15,2),np.float32) for k in keys};parity=np.empty((40,15,2),np.float32)
            def segments(x):return np.asarray(x).reshape(len(x),28,15,512).transpose(0,2,1,3)
            for fold,ids in enumerate(folds):
                cp=oldpath.parent/f'fold{fold}.pt'
                if file_sha(cp)!=old['checkpoint_hashes'][str(fold)]:raise ValueError('Checkpoint changed')
                saved=torch.load(cp,map_location='cpu',weights_only=False)
                if saved['identity']!=old['identity'] or saved['fold']!=fold or saved['ids']!=ids:raise ValueError('DEAP checkpoint split/identity mismatch')
                model=base.make_model(source,decoder).to(device);model.load_state_dict(saved['state_dict']);model.eval();ids=ids['test_idx']
                parity[ids]=base.logits_for_trials(model,segments(clean[ids]),device)
                for key in keys:
                    x=np.load(cache_path(newcache,key),mmap_mode='r',allow_pickle=False)
                    logits[key][ids]=base.logits_for_trials(model,segments(x[ids]),device)
                del model,saved;torch.cuda.empty_cache()
            close(metric(parity,labels[ep])['macro_f1'],old['metrics']['clean']['macro_f1'],'DEAP clean/'+mid)
            md={'identity':out['identity'],'model':model_spec,'source_manifest_sha256':file_sha(oldpath),'metrics':{k:metric(v,labels[ep]) for k,v in logits.items()},'status':'complete'}
            dest=a.output.parent/'models'/mid;dest.mkdir(parents=True,exist_ok=True)
            with (dest/'predictions.tmp').open('wb') as f:np.savez_compressed(f,**logits)
            (dest/'predictions.tmp').replace(dest/'predictions.npz');md['predictions_sha256']=file_sha(dest/'predictions.npz');atomic(dest/'manifest.json',md)
            out['models'][mid]={'manifest':str(dest/'manifest.json'),'sha256':file_sha(dest/'manifest.json')};save();del logits
            print('MODEL',subject,mid,flush=True)
    if len(out['models'])!=72:raise ValueError('DEAP model coverage')
    for rec in out['models'].values():
        p=Path(rec['manifest']);m=read(p)
        if file_sha(p)!=rec['sha256'] or file_sha(p.parent/'predictions.npz')!=m['predictions_sha256']:raise ValueError('DEAP output corrupted')
    out.setdefault('cache_retired',[]).extend(retire_cache(newcache,out['cache_files']));save();finish(a,out)

if __name__=='__main__':main()
