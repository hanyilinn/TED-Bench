"""Export a bounded, hash-verified real MI integration fixture from an existing cache."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from benchmark_v1.quickstart import array_hash,validate

def main():
    p=argparse.ArgumentParser();p.add_argument('--cache',type=Path,required=True,help='One cross-session subject cache directory');p.add_argument('--noise-dir',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--runtime-source',type=Path,default=Path(__file__).resolve().parents[1]/'runtime_source');a=p.parse_args()
    sys.path.insert(0,str(a.runtime_source.resolve()))
    from utils.noise_injector_v2 import NoiseInjectorV2
    from sklearn.model_selection import train_test_split
    m=json.loads((a.cache/'manifest.json').read_text())
    if m['status']!='complete':raise ValueError('Cache incomplete')
    def load(name):
        rec=m['arrays'][name];path=(a.cache/rec['path']).resolve()
        if a.cache.resolve() not in path.parents:raise ValueError('Array path outside cache')
        x=np.load(path,allow_pickle=False)
        if array_hash(x)!=rec['sha256']:raise ValueError('Cached array hash mismatch: '+name)
        return x
    x1,y1=load('session1_clean'),load('session1_labels');x2,y2=load('session2_clean'),load('session2_labels')
    fit,val=train_test_split(np.arange(len(y1)),test_size=.2,random_state=42,stratify=y1)
    classes=np.unique(y1)
    # Fixed per-class counts, declared before seeing model scores; integration only.
    take=lambda idx,y,n:np.sort(np.concatenate([np.sort(idx[y[idx]==c])[:n] for c in classes]))
    fit=take(fit,y1,12);val=take(val,y1,4);test=take(np.arange(len(y2)),y2,6)
    d={'sfreq':np.array(256.),'classes':classes,'task':np.array('mi'),'synthetic':np.array(False),'artifact':np.array('EOG'),'snr_db':np.array(0.)}
    for j,(split,x,y,idx,session) in enumerate([('train',x1,y1,fit,'session1'),('validation',x1,y1,val,'session1'),('test',x2,y2,test,'session2')]):
        clean=np.asarray(x[idx],dtype=np.float32)
        injector=NoiseInjectorV2(sfreq=256,seed=20261102+j,noise_dir=a.noise_dir,artifact_partition='test' if split=='test' else 'train',channel_names=m.get('channels'))
        injected=injector.inject_dB(clean,'EOG',snr_db=[0.],seed=20261102+j)
        noisy=clean+injected['noise']
        d.update({'X_'+split:clean,'noisy_'+split:noisy.astype(np.float32),'y_'+split:y[idx],'group_'+split:np.array([f'{session}_trial_{i}' for i in idx])})
    validate(d);a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**d)
    metadata={'purpose':'real-data integration smoke, not benchmark outcome evidence','cache_manifest_sha256':hashlib.sha256((a.cache/'manifest.json').read_bytes()).hexdigest(),'artifact':'EOG','snr_db':0.,'partition_rule':'train/validation artifact pool=train; test pool=test','sampling':'first 12/4/6 trials per class within frozen train/validation/test split; no score selection','array_hashes':{k:array_hash(v) for k,v in d.items()},'npz_sha256':hashlib.sha256(a.output.read_bytes()).hexdigest()}
    a.output.with_suffix('.json').write_text(json.dumps(metadata,indent=2));print(json.dumps({'output':str(a.output),'samples':{s:len(d['y_'+s]) for s in ['train','validation','test']}}))
if __name__=='__main__':main()
