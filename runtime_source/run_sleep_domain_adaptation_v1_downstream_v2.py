#!/usr/bin/env python3
"""Self-contained fold-1 downstream comparison under one current noise field."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()): raise SystemExit(f'refusing non-empty output directory: {a.out_dir}')
    a.out_dir.mkdir(parents=True,exist_ok=True)
    planbytes=a.plan.read_bytes();plan=json.loads(planbytes);sys.path.insert(0,str(a.project))
    import torch
    import run_sleep_artifact_eval as rs
    from evaluation.metrics import compute_all_signal_metrics,compute_task_metrics
    from protocols.experiment_v2 import _stable_seed
    from tasks.sleep import loader_npz as sleep
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array,sha256_file

    dataset,paradigm,split=plan['dataset'],plan['paradigm'],plan['split']
    source_dir=a.project/'results_sleep_artifact_eval_v1'/dataset/paradigm/split
    source_path=source_dir/'manifest.json';source=json.loads(source_path.read_text())
    spec=rs._resolve_split(dataset,paradigm,split)
    test_recs=rs._recordings_of_persons(dataset,spec['entry']['test_persons'])
    test=rs._assemble(dataset,test_recs,a.project/'prepared_cache_sleep_v1',True)
    X100,y,rec_ids=test['X'],test['y'],test['rec_ids']
    if not np.array_equal(y,np.load(source_dir/'y_true.npy')): raise RuntimeError('test labels differ')
    X256=rs._to256(X100)[:,None,:];clean100=rs._to100(X256[:,0,:])
    split_seed=_stable_seed(rs.BASE_SPLIT_SEED,dataset,paradigm,split)
    inj=NoiseInjectorV2(sfreq=256,seed=43,artifact_partition='test',channel_names=[sleep.DECODE_CHANNEL[dataset]['name']])
    injected=inj.inject_dB(X256,'EOG',snr_db=[0.0],seed=_stable_seed(split_seed,'test','EOG'))
    noisy256=X256+injected['noise'];noisy100=rs._to100(noisy256[:,0,:])
    historical_hash=source['conditions']['EOG_0.0dB']['noisy_sha256'];current_hash=sha256_array(noisy100)
    print(f'[downstream-v2] historical_noisy={historical_hash} current_noisy={current_hash}',flush=True)

    generic256=denoise_overlap_add(noisy256,'EEGDnet','EOG','',False,a.device,trial_batch_size=128)
    generic100=rs._to100(generic256[:,0,:])
    print('[downstream-v2] generic denoising complete',flush=True)
    target256=denoise_overlap_add(noisy256,'EEGDnet','EOG','sleep_sleepedf78_fold01_shared_domainall_v1',True,a.device,trial_batch_size=128,window_batch=512)
    target100=rs._to100(target256[:,0,:])
    print('[downstream-v2] target denoising complete',flush=True)
    signal={
      'generic':compute_all_signal_metrics(noisy256,generic256,X256,sfreq=256.0),
      'target_adapted':compute_all_signal_metrics(noisy256,target256,X256,sfreq=256.0)}
    conditions={'clean_roundtrip':clean100,'noisy':noisy100,'generic':generic100,'target_adapted':target100}
    np.save(a.out_dir/'y_true.npy',y)
    summaries={};person_rows=[]
    for clf_name in plan['classifiers']:
        ckpt=rs._classifier_ckpt_path(source_dir,clf_name);recorded=source['training'][rs._training_key(clf_name)]['checkpoint']
        if sha256_file(ckpt)!=recorded['sha256']: raise RuntimeError(f'classifier hash mismatch {clf_name}')
        clf=rs._load_ckpt(source_dir,clf_name);summaries[clf_name]={}
        for condition,wave in conditions.items():
            rs._to_device(clf,a.device)
            try: proba=rs._predict_proba(clf,clf_name,wave,rec_ids)
            finally:
                rs._to_device(clf,'cpu')
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            pred=np.argmax(proba,axis=1).astype(np.int64);metrics=compute_task_metrics(y,pred,proba)
            summaries[clf_name][condition]=metrics
            np.save(a.out_dir/f'{clf_name}_{condition}_y_pred.npy',pred)
            for rec_id,meta in enumerate(test['per_rec']):
                mask=rec_ids==rec_id;rm=compute_task_metrics(y[mask],pred[mask],proba[mask])
                person_rows.append({'classifier':clf_name,'condition':condition,'recording':meta['recording'],'person':meta['person'],'night':meta['night'],**rm})
            print(f'[downstream-v2] {clf_name} {condition} macro_f1={metrics["macro_f1"]:.6f}',flush=True)
        clean=summaries[clf_name]['clean_roundtrip']['macro_f1'];noisy=summaries[clf_name]['noisy']['macro_f1'];headroom=clean-noisy
        for condition in ('generic','target_adapted'):
            summaries[clf_name][condition]['macro_f1_recovery_ratio']=(summaries[clf_name][condition]['macro_f1']-noisy)/headroom if headroom>0 else None
    checks=[]
    for clf in plan['classifiers']:
        s=summaries[clf]
        checks.append({'classifier':clf,'target_minus_generic':s['target_adapted']['macro_f1']-s['generic']['macro_f1'],'target_minus_noisy':s['target_adapted']['macro_f1']-s['noisy']['macro_f1']})
    expand=all(x['target_minus_generic']>0 for x in checks) and any(x['target_minus_noisy']>0 for x in checks) and all(x['target_minus_noisy']>-0.02 for x in checks)
    with (a.out_dir/'person_recording_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(person_rows[0]));w.writeheader();w.writerows(person_rows)
    payload={'plan_sha256':hashlib.sha256(planbytes).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'source_manifest_sha256':hashlib.sha256(source_path.read_bytes()).hexdigest(),'n_test_epochs':len(y),'noise_seed':_stable_seed(split_seed,'test','EOG'),
      'historical_noisy_sha256':historical_hash,'current_noisy_sha256':current_hash,'signal_metrics':signal,'classifiers':summaries,
      'expansion_checks':checks,'pilot_expansion_pass':bool(expand),'scope':plan['scope_guardrail']}
    (a.out_dir/'summary.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2),flush=True)
    return 0
if __name__=='__main__':raise SystemExit(main())
