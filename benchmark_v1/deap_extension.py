"""Matched-budget DEAP decoder protocol extension; historical outputs stay read-only."""
import argparse, hashlib, json, os, random, sys, time
from pathlib import Path
import numpy as np
from benchmark_v1.control_common import read, atomic, file_sha, module

SPEC=Path(__file__).with_name('deap_protocol_extension.json')

def spec():
    p=read(SPEC)
    expected=SPEC.with_suffix('.lock.json')
    if read(expected)['sha256']!=file_sha(SPEC):raise ValueError('Protocol changed')
    return p

def digest_seed(*parts):
    return int(hashlib.sha256('|'.join(map(str,parts)).encode()).hexdigest()[:8],16)

def assert_splits(folds):
    if len(folds)!=5:raise ValueError('Expected five folds')
    tests=[]
    for f in folds:
        sets=[]
        for key in ['train_idx','val_idx','test_idx']:
            ids=f[key]
            if len(ids)!=len(set(ids)) or not ids:raise ValueError('Empty or duplicate split')
            sets.append(set(ids))
        if any(sets[i]&sets[j] for i in range(3) for j in range(i)):raise ValueError('Trial leakage')
        if set.union(*sets)!=set(range(40)):raise ValueError('Missing trials')
        tests.extend(f['test_idx'])
    if sorted(tests)!=list(range(40)):raise ValueError('Test coverage differs')

def assignment(subject,partition):
    rng=np.random.RandomState(digest_seed(20261104,subject,partition))
    order=rng.permutation(40);conditions=np.empty(40,dtype=np.int64)
    conditions[order]=np.arange(40)%12
    contaminated=np.zeros(40,dtype=bool);contaminated[rng.permutation(40)[:20]]=True
    return conditions,contaminated

def metric(logits,labels):
    from sklearn.metrics import f1_score,accuracy_score
    if logits.shape!=(len(labels),15,2) or not np.isfinite(logits).all():raise ValueError('Invalid logits')
    pred=logits.mean(axis=1).argmax(axis=1)
    return {'macro_f1':float(f1_score(labels,pred,labels=[0,1],average='macro',zero_division=0)), 'accuracy':float(accuracy_score(labels,pred)), 'n_trials':len(labels)}

def runtime(registry,gpu):
    import torch
    root=Path(registry['project_root']);source=Path(registry['source_root'])
    os.chdir(root);sys.path.insert(0,str(root))
    torch.set_num_threads(1)
    base=module('extension_deap_base',root/'experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py')
    return base,source,torch.device('cuda:'+gpu)

def verify_registry(registry_path):
    r=read(registry_path)
    if r['protocol_sha256']!=file_sha(SPEC):raise ValueError('Registry protocol mismatch')
    for path,sha in r['code'].items():
        if file_sha(path)!=sha:raise ValueError('Runtime source changed: '+path)
    return r

def prepare(args):
    import fcntl
    p=spec();r=verify_registry(args.registry);sj=r['subjects'][str(args.subject)]
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'prepare.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity={'protocol_sha256':file_sha(SPEC),'registry_sha256':file_sha(args.registry),'worker_sha256':file_sha(__file__)}
    mp=out/'manifest.json'
    m=read(mp) if mp.exists() else {'identity':identity,'subject':args.subject,'status':'running','files':{},'started_at':time.time()}
    if m['identity']!=identity:raise ValueError('Changed preparation identity')
    if m['status']=='complete':return
    for path,sha in {**r['assets'],**sj['assets']}.items():
        if file_sha(path)!=sha:raise ValueError('Frozen input changed: '+path)
    base,source,device=runtime(r,args.gpu)
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.denoising_windows import denoise_overlap_add
    from utils.prepared_cache_v4 import sha256_array
    from benchmark_v1.classical import wavelet_bayes
    import denoisers.inference_finetuned as ft
    ft._FINETUNED_DIR=Path(r['checkpoint_root']);ft.clear_ft_cache()
    v,lv=base.load_subject(source,'V',args.subject);a,la=base.load_subject(source,'A',args.subject)
    if not np.array_equal(v,a):raise ValueError('V/A source mismatch')
    raw=base.segments_to_continuous(v);clean=base.segments_to_continuous(base.clean_filter(v))
    previous=read(sj['controls']);alphas=read(sj['evaluation'])['locked_alpha']
    if sha256_array(clean)!=previous['input_hashes']['clean']:raise ValueError('Clean historical parity')
    def put(name,array):
        dest=out/(name+'.npy');dest.parent.mkdir(parents=True,exist_ok=True)
        if name in m['files']:
            if file_sha(dest)!=m['files'][name]:raise ValueError('Cache bytes changed: '+name)
            return
        temp=dest.with_suffix('.tmp')
        with temp.open('wb') as f:np.save(f,np.asarray(array),allow_pickle=False)
        temp.replace(dest);m['files'][name]=file_sha(dest);atomic(mp,m)
    def restored(data,den,noise):
        if den=='WaveletBayes':return wavelet_bayes(data)
        y=denoise_overlap_add(data,den,noise,task_name='final12',use_finetuned=True,device=str(device),window_size=512,hop_size=256,trial_batch_size=8,window_batch=2048)
        return data+np.float32(alphas[den+'|'+noise])*(y-data)
    put('clean',clean);put('labels_V',lv);put('labels_A',la)
    m['splits']={f:read(path)['folds'] for f,path in sj['splits'].items()}
    for fs in m['splits'].values():assert_splits(fs)
    partitions={}
    for part in ['train','validation','test']:
        seed=base.stable_seed(20260926,'v2_test_injector',args.subject) if part=='test' else digest_seed(20261104,part,args.subject)
        injector=NoiseInjectorV2(sfreq=128.,seed=seed,noise_dir=Path(r['noise_root']),artifact_partition=part,split_seed=1,channel_names=list(base.CHANNELS))
        partitions[part]={k:set(map(int,v)) for k,v in injector._artifact_indices.items()}
        if part!='test':
            conditions,mask=assignment(args.subject,part);mixed=clean.copy()
            for ni,noise in enumerate(p['artifacts']):
                inj=injector.inject_dB(raw,noise,snr_db=p['snr_db'],seed=digest_seed(20261104,part,args.subject,noise))
                for si in range(3):
                    ids=np.flatnonzero((conditions==ni*3+si)&mask)
                    mixed[ids]=inj['noisy'][si*40:(si+1)*40][ids]
                del inj
            put(part+'/NA',mixed);m[part+'_assignment']={'conditions':conditions.tolist(),'corrupted':mask.tolist()}
            for den in p['denoisers']:
                if part+'/DA_'+den in m['files']:continue
                result=np.empty_like(mixed)
                for ni,noise in enumerate(p['artifacts']):
                    ids=np.flatnonzero(conditions//3==ni);result[ids]=restored(mixed[ids],den,noise)
                put(part+'/DA_'+den,result);del result
            del mixed
        else:
            for noise in p['artifacts']:
                inj=injector.inject_dB(raw,noise,snr_db=p['snr_db'],seed=base.stable_seed(20260926,args.subject,noise))
                for den in p['denoisers']:
                    key='clean_processed/'+den+'/'+noise
                    if key not in m['files']:
                        z=restored(clean,den,noise)
                        old=previous['clean_processed']['WaveletBayes' if den=='WaveletBayes' else den+'/'+noise]
                        if sha256_array(z)!=old['processed_sha256']:raise ValueError('Clean denoiser parity '+key)
                        put(key,z);del z
                for si,snr in enumerate(p['snr_db']):
                    ck=f'{noise}_{snr:.1f}dB';x=inj['noisy'][si*40:(si+1)*40]
                    if sha256_array(x)!=previous['conditions'][ck]['noisy_sha256']:raise ValueError('Test corruption parity '+ck)
                    put('test/Identity/'+ck,x)
                    for den in p['denoisers']:
                        key='test/'+den+'/'+ck
                        if key not in m['files']:
                            z=restored(x,den,noise)
                            old=previous['conditions'][ck]
                            expected=old['WaveletBayes']['processed_sha256'] if den=='WaveletBayes' else old['historical_parity'][den]['processed_sha256']
                            if sha256_array(z)!=expected:raise ValueError('Test denoiser parity '+key)
                            put(key,z);del z
                del inj;ft.clear_ft_cache();print('PREPARED',args.subject,noise,flush=True)
    for noise in p['artifacts']:
        for i,part in enumerate(partitions):
            for other in list(partitions)[:i]:
                if partitions[part][noise]&partitions[other][noise]:raise ValueError('Artifact source leakage')
    m.update(status='complete',finished_at=time.time(),artifact_partition_indices={k:{a:sorted(v) for a,v in d.items()} for k,d in partitions.items()})
    atomic(mp,m)

def train(args):
    import fcntl,torch
    from torch import nn
    from torch.utils.data import DataLoader,TensorDataset
    p=spec();r=verify_registry(args.registry);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    lock=(out/'worker.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    cache=Path(args.cache);cm=read(cache/'manifest.json')
    if cm['status']!='complete' or cm['identity']['registry_sha256']!=file_sha(args.registry):raise ValueError('Cache identity/incomplete')
    ident={'protocol_sha256':file_sha(SPEC),'registry_sha256':file_sha(args.registry),'worker_sha256':file_sha(__file__),'cache_manifest_sha256':file_sha(cache/'manifest.json'),'family':args.family,'arm':args.arm,'seed':args.seed,'subject':args.subject,'pilot':args.pilot}
    mp=out/'manifest.json';m=read(mp) if mp.exists() else {'identity':ident,'status':'running','started_at':time.time(),'folds':[]}
    if m['identity']!=ident:raise ValueError('Training identity changed')
    if m['status']=='complete':return
    base,source,device=runtime(r,args.gpu)
    def load(name):
        path=cache/(name+'.npy')
        if file_sha(path)!=cm['files'][name]:raise ValueError('Cache corrupted: '+name)
        return np.load(path,mmap_mode='r',allow_pickle=False)
    ep,short=args.family.split('_');decoder={'TS':'TSception','DC':'DeepConvNet'}[short]
    labels=load('labels_'+ep);folds=cm['splits'][args.family];assert_splits(folds)
    train_name='clean' if args.arm=='FC' else 'train/'+args.arm
    val_name='clean' if args.arm=='FC' else 'validation/'+args.arm
    tx=load(train_name);vx=load(val_name)
    def segments(x):return np.asarray(x).reshape(len(x),28,15,512).transpose(0,2,1,3)
    n_epochs=2 if args.pilot else p['epochs']
    for fold,ids in enumerate(folds):
        cp=out/f'fold{fold}.pt'
        if cp.exists():
            saved=torch.load(cp,map_location='cpu',weights_only=False)
            if saved['identity']!=ident:raise ValueError('Checkpoint identity differs')
            if saved['fold']!=fold or saved['ids']!=ids:raise ValueError('Checkpoint split differs')
            if not any(f['fold']==fold for f in m['folds']):
                m['folds'].append({k:v for k,v in saved.items() if k not in ['state_dict','history','identity','ids']});atomic(mp,m)
            continue
        seed=digest_seed(p['version'],args.seed,args.subject,args.family,fold)
        base.seed_all(seed);model=base.make_model(source,decoder).to(device)
        initial=hashlib.sha256(b''.join(t.detach().cpu().numpy().tobytes() for t in model.state_dict().values())).hexdigest()
        train_ids=ids['train_idx'];val_ids=ids['val_idx']
        x=base.window_global_z(segments(tx[train_ids])).reshape(-1,28,512)
        y=np.repeat(labels[train_ids],15).astype(np.int64)
        counts=np.bincount(labels[train_ids],minlength=2)
        weights=len(train_ids)/(2*np.maximum(counts,1))
        loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
        optimizer=torch.optim.AdamW(model.parameters(),lr=p['learning_rates'][decoder],weight_decay=p['weight_decay'])
        loader=DataLoader(TensorDataset(torch.from_numpy(x[:,None]),torch.from_numpy(y)),batch_size=p['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(seed),num_workers=0,pin_memory=True)
        validation=segments(vx[val_ids]);best=-1.;best_state=None;history=[];steps=0;best_epoch=0
        for epoch in range(1,n_epochs+1):
            model.train();loss_sum=0.
            for bx,by in loader:
                optimizer.zero_grad(set_to_none=True);loss=loss_fn(model(bx.to(device)),by.to(device))
                if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
                loss.backward();optimizer.step();loss_sum+=loss.item();steps+=1
            score=metric(base.logits_for_trials(model,validation,device),labels[val_ids])['macro_f1']
            history.append({'epoch':epoch,'loss':loss_sum/len(loader),'validation_macro_f1':score})
            if score>best+1e-8:
                best=score;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if epoch%10==0:print('TRAIN',args.subject,args.family,args.arm,args.seed,fold,epoch,flush=True)
        saved={'identity':ident,'fold':fold,'ids':ids,'paired_seed':seed,'initial_state_sha256':initial,'steps':steps,'epochs':n_epochs,'best_epoch':best_epoch,'best_validation_macro_f1':best,'state_dict':best_state,'history':history}
        temp=cp.with_suffix('.tmp');torch.save(saved,temp);temp.replace(cp)
        m['folds'].append({k:v for k,v in saved.items() if k not in ['state_dict','history','identity','ids']});atomic(mp,m)
        del model,optimizer;torch.cuda.empty_cache()
    # Test data are only opened after every fold's validation selection is saved.
    keys=['clean']
    methods=['Identity']+p['denoisers'] if args.arm in ['FC','NA'] else ['Identity',args.arm[3:]]
    for noise in p['artifacts']:
        for den in methods:
            if den!='Identity':keys.append('clean_processed/'+den+'/'+noise)
        for snr in p['snr_db']:
            keys.extend('test/'+den+f'/{noise}_{snr:.1f}dB' for den in methods)
    all_logits={k:np.empty((40,15,2),np.float32) for k in keys};m['checkpoint_hashes']={}
    for fold,ids in enumerate(folds):
        cp=out/f'fold{fold}.pt';saved=torch.load(cp,map_location='cpu',weights_only=False)
        model=base.make_model(source,decoder).to(device);model.load_state_dict(saved['state_dict']);model.eval()
        test_ids=ids['test_idx'];m['checkpoint_hashes'][str(fold)]=file_sha(cp)
        for key in keys:
            data=load(key);all_logits[key][test_ids]=base.logits_for_trials(model,segments(data[test_ids]),device)
        del model;torch.cuda.empty_cache()
    m['metrics']={k:metric(v,labels) for k,v in all_logits.items()}
    temp=out/'predictions.tmp'
    with temp.open('wb') as f:np.savez_compressed(f,**all_logits)
    temp.replace(out/'predictions.npz');m.update(status='complete',finished_at=time.time(),predictions_sha256=file_sha(out/'predictions.npz'))
    atomic(mp,m);print('COMPLETE',args.subject,args.family,args.arm,args.seed,flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['prepare','train']);a.add_argument('--registry',type=Path,required=True);a.add_argument('--subject',type=int,required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--gpu',default='0');a.add_argument('--cache',type=Path);a.add_argument('--family');a.add_argument('--arm');a.add_argument('--seed',type=int);a.add_argument('--pilot',action='store_true');args=a.parse_args()
    if args.stage=='train':
        p=spec()
        if args.family not in p['families'] or args.arm not in p['arms'] or args.seed not in p['seeds']:raise ValueError('Unregistered training cell')
        train(args)
    else:prepare(args)

if __name__=='__main__':main()
