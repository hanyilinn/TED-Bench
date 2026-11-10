"""Portable CPU smoke pipeline. Synthetic runs are engineering tests, not EEG evidence."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from benchmark_v1.classical import wavelet_bayes
from benchmark_v1.effects import effects
from benchmark_v1.report import write_csv
from benchmark_v1.freeze import verify

def array_hash(a):
    a=np.ascontiguousarray(a); h=hashlib.sha256();h.update(str(a.shape).encode());h.update(a.dtype.str.encode());h.update(a.tobytes());return h.hexdigest()

def validate(data):
    required={'sfreq','classes','task','synthetic'} | {f'{prefix}_{split}' for prefix in ['X','y','group'] for split in ['train','validation','test']}
    if required-set(data):raise ValueError('Missing data fields: '+', '.join(sorted(required-set(data))))
    if np.asarray(data['sfreq']).ndim!=0:raise ValueError('Sampling frequency must be a scalar')
    if np.asarray(data['task']).ndim!=0 or str(data['task']) not in ['mi','sleep','emotion']:raise ValueError('Invalid task')
    synthetic=np.asarray(data['synthetic'])
    if synthetic.ndim!=0 or synthetic.dtype.kind!='b':raise ValueError('synthetic must be an explicit scalar boolean')
    sfreq=float(data['sfreq']);classes=np.asarray(data['classes'])
    if sfreq<=0 or not np.isfinite(sfreq):raise ValueError('Invalid sampling frequency')
    if classes.ndim!=1 or classes.dtype.kind not in 'iuUS' or len(classes)<2 or len(np.unique(classes))!=len(classes):raise ValueError('Invalid fixed class vocabulary; use one-dimensional integer or string labels')
    ids=[];shape=None
    for split in ['train','validation','test']:
        x=np.asarray(data['X_'+split]);y=np.asarray(data['y_'+split]);groups=np.asarray(data['group_'+split])
        if x.ndim!=3 or min(x.shape)==0 or x.dtype.kind!='f':raise ValueError('Expected nonempty floating [sample,channel,time] signal '+split)
        if y.ndim!=1 or y.dtype.kind not in 'iuUS':raise ValueError('Expected one-dimensional integer or string labels '+split)
        if groups.ndim!=1 or groups.dtype.kind not in 'iuUS':raise ValueError('Expected one-dimensional integer or string groups '+split)
        if len(x)!=len(y) or len(x)!=len(groups):raise ValueError('Mismatched signal/label/group lengths '+split)
        if not np.isfinite(x).all() or not set(np.unique(y)).issubset(set(classes)):raise ValueError('Invalid signal or labels '+split)
        if shape is not None and shape!=x.shape[1:]:raise ValueError('Incompatible channel/time grids')
        shape=x.shape[1:];ids.append(set(groups.astype(str)))
    if any(ids[i]&ids[j] for i in range(3) for j in range(i)):raise ValueError('Group leakage across train/validation/test')
    if set(np.unique(data['y_train']))!=set(classes):raise ValueError('Training is missing a declared class')

def synthetic(path,task):
    rng=np.random.default_rng(20261102); nclass={'mi':4,'sleep':5,'emotion':2}[task];sfreq=128.;t=np.arange(512)/sfreq
    data={'sfreq':np.array(sfreq),'classes':np.arange(nclass),'task':np.array(task),'synthetic':np.array(True)}
    for split,n in [('train',60),('validation',20),('test',30)]:
        y=np.arange(n)%nclass
        x=np.stack([np.sin(2*np.pi*(7+3*c)*t+rng.uniform(0,2*np.pi))+0.2*rng.normal(size=len(t)) for c in y])[:,None,:]
        data.update({'X_'+split:x.astype(np.float32),'y_'+split:y,'group_'+split:np.array([f'{split}_trial_{i}' for i in range(n)])})
    validate(data);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,**data)

def prepare(source,dest):
    with np.load(source,allow_pickle=False) as f:data={k:f[k] for k in f.files}
    validate(data)
    dest.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(dest,**data)
    meta={'input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'prepared_arrays':{k:array_hash(v) for k,v in data.items()},'group_disjoint':True,'synthetic':bool(data['synthetic'])}
    dest.with_suffix('.json').write_text(json.dumps(meta,indent=2))

def features(x,sfreq):
    power=np.abs(np.fft.rfft(x,axis=-1))**2;freq=np.fft.rfftfreq(x.shape[-1],1/sfreq)
    bands=[(1,4),(4,8),(8,12),(12,18),(18,30),(30,min(45,sfreq/2))]
    masks=[(freq>=a)&(freq<b) for a,b in bands]
    if not all(mask.any() for mask in masks):
        raise ValueError('CPU reference requires at least one Fourier bin in each 1–45 Hz band; increase sample rate or epoch length')
    return np.stack([np.log1p(power[...,mask].mean(axis=-1)) for mask in masks],axis=-1).reshape(len(x),-1)

def train(x,y,sfreq,classes):
    z=features(x,sfreq);mean=z.mean(axis=0);scale=np.maximum(z.std(axis=0),1e-8);z=(z-mean)/scale
    return mean,scale,np.stack([z[y==c].mean(axis=0) for c in classes])

def predict(model,x,sfreq,classes):
    mean,scale,centroids=model;z=(features(x,sfreq)-mean)/scale
    return classes[((z[:,None,:]-centroids[None,:,:])**2).sum(axis=-1).argmin(axis=1)]

def score(y,pred,classes,task):
    y=np.asarray(y);pred=np.asarray(pred)
    if y.ndim!=1 or pred.ndim!=1 or y.shape!=pred.shape:raise ValueError('Scores require matching one-dimensional true/predicted labels')
    recalls=[];f1=[]
    for c in classes:
        tp=np.sum((y==c)&(pred==c));fp=np.sum((y!=c)&(pred==c));fn=np.sum((y==c)&(pred!=c))
        recalls.append(tp/(tp+fn) if tp+fn else 0.);f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.)
    return float(np.mean(recalls if task=='mi' else f1))

def corrupt(x,sfreq,artifact,snr,seed):
    rng=np.random.default_rng(seed);t=np.arange(x.shape[-1])/sfreq;noise=rng.normal(size=x.shape)
    if artifact=='EOG':noise=np.sin(2*np.pi*1.5*t+rng.uniform(0,6.28,size=x.shape[:-1]+(1,)))
    elif artifact=='ECG':noise=np.exp(-((np.mod(t,0.8)-0.15)/0.035)**2)*rng.uniform(.7,1.3,size=x.shape[:-1]+(1,))
    elif artifact=='motion':noise=np.cumsum(noise,axis=-1)
    elif artifact=='EMG':noise=noise-np.roll(noise,1,axis=-1)
    else:raise ValueError(artifact)
    power=lambda a:np.sqrt(np.mean(a*a,axis=(1,2),keepdims=True))
    return (x+noise*power(x)/np.maximum(power(noise),1e-12)*10**(-snr/20)).astype(np.float32)

def training_augmentation(x,sfreq,seed=20261109):
    """Assign corruption independently of label/order and retain clean examples.

    Each artifact receives a random subset; every other item *within* that
    subset is replaced. A global even-index mask would drop two artifacts and,
    for class-sorted input, can make contamination perfectly label-dependent.
    """
    rng=np.random.default_rng(seed);mix=x.copy();replace=np.zeros(len(x),dtype=bool)
    assignments=np.empty(len(x),dtype='U6')
    for i,(artifact,indices) in enumerate(zip(['EOG','EMG','ECG','motion'],np.array_split(rng.permutation(len(x)),4))):
        if not len(indices):continue
        mix[indices]=corrupt(x[indices],sfreq,artifact,0.,100+i)
        replace[indices[::2]]=True;assignments[indices]=artifact
    return mix,replace,assignments

def run(path,out):
    sha=verify()
    with np.load(path,allow_pickle=False) as f:d={k:f[k] for k in f.files}
    validate(d);task=str(d['task']);sfreq=float(d['sfreq']);classes=d['classes'];x=d['X_train'];y=d['y_train'];test=d['X_test'];yt=d['y_test']
    # Deliberately fixed, small CPU reference: no validation/test-driven search.
    artifacts=['EOG','EMG','ECG','motion'];snrs=[-5.,0.,5.]
    mix,replace,assignments=training_augmentation(x,sfreq);aug=x.copy();aug[replace]=mix[replace]
    base=train(x,y,sfreq,classes);robust=train(aug,y,sfreq,classes)
    rows=[];signals=[]
    for name,denoise in [('Identity',lambda a:a.copy()),('WaveletBayes',wavelet_bayes)]:
        adapted=x.copy();adapted[replace]=denoise(mix)[replace];da=train(adapted,y,sfreq,classes)
        clean_processed=denoise(test)
        for ai,artifact in enumerate(artifacts):
            for snr in snrs:
                noisy=corrupt(test,sfreq,artifact,snr,10000+ai);processed=denoise(noisy)
                frozen_noisy=score(yt,predict(base,noisy,sfreq,classes),classes,task)
                for protocol,model in [('frozen_clean',base),('noise_augmented',robust),('denoiser_aware',da)]:
                    get=lambda a:score(yt,predict(model,a,sfreq,classes),classes,task)
                    rows.append({'task':task,'synthetic':bool(d['synthetic']),'decoder':'fixed_bandpower_nearest_centroid','model':name,'protocol':protocol,'artifact':artifact,'snr_db':snr,'noisy_sha256':array_hash(noisy),**effects(get(test),get(noisy),get(processed),frozen_noisy,get(clean_processed))})
                err=np.mean((processed-test)**2);rawerr=np.mean((noisy-test)**2)
                signals.append({'task':task,'model':name,'artifact':artifact,'snr_db':snr,'rrmse':float(np.sqrt(err/np.mean(test**2))),'snr_improvement_db':float(10*np.log10(max(rawerr,1e-30)/max(err,1e-30)))})
    out.mkdir(parents=True,exist_ok=True);write_csv(out/'standard_results.csv',rows);write_csv(out/'signal_results.csv',signals)
    info={'contract_sha256':sha,'input_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'synthetic':bool(d['synthetic']),'task':task,'cells':len(rows),'purpose':'CPU integration smoke; not the neural benchmark or publication evidence','selection':'no hyperparameter search; held-out validation retained unused','train_test_group_disjoint':True,'smoke_augmentation_version':'20261109','training_augmented_samples_by_artifact':{artifact:int(np.sum(replace&(assignments==artifact))) for artifact in artifacts}}
    (out/'run.json').write_text(json.dumps(info,indent=2));print(json.dumps(info,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='cmd',required=True)
    s=sub.add_parser('synthetic');s.add_argument('--task',choices=['mi','sleep','emotion'],required=True);s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('prepare');s.add_argument('--input',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    s=sub.add_parser('run');s.add_argument('--data',type=Path,required=True);s.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.cmd=='synthetic':synthetic(a.output,a.task)
    elif a.cmd=='prepare':prepare(a.input,a.output)
    else:run(a.data,a.output)
if __name__=='__main__':main()
