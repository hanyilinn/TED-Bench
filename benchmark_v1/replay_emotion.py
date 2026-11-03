"""Replay the frozen DEAP confirmation bundles and add paired controls only."""
import argparse
import os
from pathlib import Path
import sys
import numpy as np
from benchmark_v1.control_common import begin, read, module, atomic, finish, close
from benchmark_v1.classical import wavelet_bayes


def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--job',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',default='0');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    registry,job,out,lock=begin(a.registry,a.job,a.output,__file__,a.pilot)
    if out['status']=='complete':return
    root=Path(registry['project_root']);os.chdir(root);sys.path.insert(0,str(root))
    import torch
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from utils.prepared_cache_v4 import sha256_array
    from evaluation.metrics import compute_all_signal_metrics
    import denoisers.inference_finetuned as ft
    torch.set_num_threads(1);device=torch.device('cuda:'+a.gpu)
    base=module('control_deap_base',root/'experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py')
    mix=module('control_deap_mix',root/'experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py')
    gate=module('control_deap_gate',root/'experiments/emotion_deap_v2_method_gate_20260926/code/run_emotion_deap_v2_method_gate.py')
    src=read(job['source']);subject=job['subject'];exp=Path(job['experiment_root']);source_root=Path(job['emotion_source_root'])
    ft._FINETUNED_DIR=exp/'checkpoints';ft.clear_ft_cache()
    raw_v,labels_v=base.load_subject(source_root,'V',subject);raw_a,labels_a=base.load_subject(source_root,'A',subject)
    if not np.array_equal(raw_v,raw_a):raise ValueError('Endpoint waveform copies differ')
    labels={'V':labels_v,'A':labels_a};raw=base.segments_to_continuous(raw_v);clean_segments=base.clean_filter(raw_v);clean=base.segments_to_continuous(clean_segments)
    bundles={};splits={}
    for family in gate.FAMILIES:
        train=read(gate.train_manifest_path(exp,family,subject));test_coverage=[]
        for fold in range(5):
            saved=torch.load(gate.checkpoint_path(exp,family,subject,fold),map_location='cpu',weights_only=False)
            row=train['folds'][fold];sets=[]
            for name in ['train_idx','val_idx','test_idx']:
                if list(saved[name])!=row[name]:raise ValueError('Saved trial split differs from training manifest')
                ids=[int(i) for i in row[name]]
                if len(ids)!=len(set(ids)):raise ValueError('Duplicate trial index')
                sets.append(set(ids))
            if any(sets[i]&sets[j] for i in range(3) for j in range(i)) or set.union(*sets)!=set(range(40)):raise ValueError('Train/validation/test trial leakage or missing coverage')
            test_coverage+=row['test_idx']
        if sorted(test_coverage)!=list(range(40)):raise ValueError('Five-fold test trials must cover each trial exactly once')
        splits[family]=[r['test_idx'] for r in train['folds']]
        bundles[family]=gate.load_bundle(base,mix,source_root,exp,family,subject,device)
    out['fold_test_indices']=splits;out['historical_provenance_limit']='Historical manifests contain metrics, not waveform or checkpoint digests; current digests frozen before control replay.'
    out['input_hashes']={'raw':sha256_array(raw),'clean':sha256_array(clean),'labels_V':sha256_array(labels_v),'labels_A':sha256_array(labels_a)}
    out['runtime']={'torch':torch.__version__,'numpy':np.__version__,'wavelet_sfreq':128,'device':str(device)}
    save=lambda:atomic(a.output,out)
    def metrics(continuous):
        segments=base.continuous_to_segments(continuous)
        return {f:base.evaluate_bundle(bundles[f],segments,labels[gate.FAMILIES[f][0]],device) for f in gate.FAMILIES}
    def parity(got,expected,label):
        for family in gate.FAMILIES:
            for metric in ['macro_f1','accuracy','segment_macro_f1']:
                close(got[family][metric],expected[family][metric],label+'/'+family+'/'+metric)
    if not out['clean']:
        out['clean']=metrics(clean);parity(out['clean'],src['clean'],'clean');save()
    if 'WaveletBayes' not in out['clean_processed']:
        wave=wavelet_bayes(clean)
        out['clean_processed']['WaveletBayes']={'metrics':metrics(wave),'processed_sha256':sha256_array(wave),'signal_metrics':{'RRMSE':float(np.sqrt(np.mean((wave-clean)**2)/np.mean(clean**2)))}};save();del wave
    noises=['EOG'] if a.pilot else ['EOG','EMG','ECG','motion'];dens=['EEGDnet'] if a.pilot else ['EEGDnet','EEGIFNet','SimpleCNN'];snrs=[0.] if a.pilot else [-5.,0.,5.]
    injector=NoiseInjectorV2(sfreq=128.,seed=base.stable_seed(20260926,'v2_test_injector',subject),artifact_partition='test',split_seed=1,channel_names=list(base.CHANNELS))
    def denoise(data,den,noise):
        return denoise_overlap_add(data,den,noise,task_name='final12',use_finetuned=True,device=str(device),window_size=512,hop_size=256,trial_batch_size=8,window_batch=2048)
    for noise in noises:
        # Always retain original three-SNR injection call even in pilot mode.
        injected=injector.inject_dB(raw,noise,snr_db=[-5.,0.,5.],seed=base.stable_seed(20260926,subject,noise))
        if not np.allclose(injected['clean'][:40],clean,rtol=2e-5,atol=2e-5):raise ValueError('Injector clean differs')
        for den in dens:
            key=den+'/'+noise
            if key not in out['clean_processed']:
                restored=denoise(clean,den,noise);alpha=src['locked_alpha'][den+'|'+noise];processed=clean+np.float32(alpha)*(restored-clean)
                out['clean_processed'][key]={'alpha':alpha,'metrics':metrics(processed),'processed_sha256':sha256_array(processed),'signal_metrics':{'RRMSE':float(np.sqrt(np.mean((processed-clean)**2)/np.mean(clean**2)))}};save()
                print('CLEAN',a.job,key,flush=True);del restored,processed
        for snr in snrs:
            ck=f'{noise}_{snr:.1f}dB'
            if ck in out['conditions']:continue
            index=[-5.,0.,5.].index(snr);noisy=injected['noisy'][index*40:(index+1)*40];raw_metrics=metrics(noisy)
            checks={}
            for den in dens:
                key=f'{den}|{noise}|{snr:g}';historical=src['cells'][key]
                parity(raw_metrics,historical['noisy'],'noisy/'+key)
                restored=denoise(noisy,den,noise);processed=noisy+np.float32(historical['alpha'])*(restored-noisy)
                got=metrics(processed);parity(got,historical['processed'],'processed/'+key)
                checks[den]={'all_family_metrics_match':True,'processed_sha256':sha256_array(processed)};del restored,processed
            wave=wavelet_bayes(noisy)
            out['conditions'][ck]={'noisy_sha256':sha256_array(noisy),'noisy':raw_metrics,'historical_parity':checks,'WaveletBayes':{'metrics':metrics(wave),'processed_sha256':sha256_array(wave),'signal_metrics':compute_all_signal_metrics(noisy,wave,clean,sfreq=128.)}}
            out['parity'][ck]={'metrics_match':True};save();print('CELL',a.job,ck,flush=True)
        ft.clear_ft_cache()
    finish(a.output,out)


if __name__=='__main__':main()
