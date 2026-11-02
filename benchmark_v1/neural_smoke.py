"""Real EEG + recorded corruption + existing EEGNetRef: bounded CPU/GPU integration."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from benchmark_v1.quickstart import validate,score,array_hash
from benchmark_v1.classical import wavelet_bayes
from benchmark_v1.effects import effects
from benchmark_v1.report import write_csv
from benchmark_v1.freeze import verify

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--runtime-source',type=Path,default=Path(__file__).resolve().parents[1]/'runtime_source');a=p.parse_args()
    import torch
    torch.set_num_threads(2);torch.manual_seed(20261102);np.random.seed(20261102);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    sys.path.insert(0,str(a.runtime_source.resolve()))
    from classifiers.external.eegnet_ref import EEGNetRefClassifier
    with np.load(a.data,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    validate(d)
    if bool(d.get('synthetic',True)) or str(d['task'])!='mi':raise ValueError('Real MI fixture required')
    if float(d['sfreq'])!=256.:raise ValueError('This EEGNet smoke profile requires 256 Hz')
    for split in ['train','validation','test']:
        if d['noisy_'+split].shape!=d['X_'+split].shape or not np.isfinite(d['noisy_'+split]).all():raise ValueError('Invalid recorded corruption')
    cut=lambda x:x[...,128:896].copy()
    x={s:cut(d['X_'+s]) for s in ['train','validation','test']};noisy={s:cut(d['noisy_'+s]) for s in x};classes=d['classes']
    params={'n_channels':x['train'].shape[1],'n_timepoints':768,'n_classes':len(classes),'device':a.device,'C1':128,'epochs':2,'patience':2,'batch_size':16,'lr':.001}
    def train(trainx,valx):
        torch.manual_seed(20261102);model=EEGNetRefClassifier(**params);model.fit(trainx,d['y_train'],X_val=valx,y_val=d['y_validation']);return model
    def mix(clean,variant):
        out=clean.copy();out[::2]=variant[::2];return out
    models={'frozen_clean':train(x['train'],x['validation']),'noise_augmented':train(mix(x['train'],noisy['train']),mix(x['validation'],noisy['validation']))}
    fc_noisy=score(d['y_test'],models['frozen_clean'].predict(noisy['test']),classes,'mi');rows=[]
    for name,denoise in [('Identity',lambda v:v.copy()),('WaveletBayes',wavelet_bayes)]:
        da=train(mix(x['train'],denoise(noisy['train'])),mix(x['validation'],denoise(noisy['validation'])))
        for protocol,model in {**models,'denoiser_aware':da}.items():
            get=lambda v:score(d['y_test'],model.predict(v),classes,'mi')
            rows.append({'task':'mi','decoder':'EEGNetRef','model':name,'protocol':protocol,'artifact':str(d['artifact']),'snr_db':float(d['snr_db']),**effects(get(x['test']),get(noisy['test']),get(denoise(noisy['test'])),fc_noisy,get(denoise(x['test'])))})
    a.output.mkdir(parents=True,exist_ok=True);write_csv(a.output/'standard_results.csv',rows)
    meta={'purpose':'real-data neural integration only; 2-epoch budget, no scientific ranking','contract_sha256':verify(),'data_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),'group_disjoint':True,'train_samples':len(x['train']),'validation_samples':len(x['validation']),'test_samples':len(x['test']),'torch':torch.__version__,'numpy':np.__version__,'device':a.device,'decoder_parameters':params,'decoder_source_sha256':hashlib.sha256((a.runtime_source/'classifiers/external/eegnet_ref.py').read_bytes()).hexdigest(),'cells':len(rows)}
    (a.output/'run.json').write_text(json.dumps(meta,indent=2));print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
