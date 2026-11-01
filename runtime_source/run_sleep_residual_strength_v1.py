#!/usr/bin/env python3
"""Select residual denoising strength on validation, then test once."""
from __future__ import annotations
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--plan',type=Path,required=True)
    ap.add_argument('--out-dir',type=Path,required=True);ap.add_argument('--device',default='cuda:0')
    a=ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):raise SystemExit(f'refusing non-empty output directory: {a.out_dir}')
    a.out_dir.mkdir(parents=True,exist_ok=True);pbytes=a.plan.read_bytes();plan=json.loads(pbytes);sys.path.insert(0,str(a.project))
    import torch
    import run_sleep_artifact_eval as rs
    from evaluation.metrics import compute_task_metrics
    from protocols.experiment_v2 import _stable_seed
    from tasks.sleep import loader_npz as sleep
    from utils.denoising_windows import denoise_overlap_add
    from utils.noise_injector_v2 import NoiseInjectorV2
    from utils.prepared_cache_v4 import sha256_array,sha256_file

    source_dir=a.project/'results_sleep_artifact_eval_v1'/'sleepedf78'/'subject_wise'/'fold_01'
    source=json.loads((source_dir/'manifest.json').read_text());spec=rs._resolve_split('sleepedf78','subject_wise','fold_01')
    split_seed=_stable_seed(rs.BASE_SPLIT_SEED,'sleepedf78','subject_wise','fold_01')
    classifiers={}
    for name in plan.get('classifiers',['AttnSleep','DeepSleepNet']):
        ckpt=rs._classifier_ckpt_path(source_dir,name);recorded=source['training'][rs._training_key(name)]['checkpoint']
        if sha256_file(ckpt)!=recorded['sha256']:raise RuntimeError(f'classifier hash mismatch {name}')
        classifiers[name]=rs._load_ckpt(source_dir,name)

    def assemble(person_key):
        recs=rs._recordings_of_persons('sleepedf78',spec['entry'][person_key])
        return rs._assemble('sleepedf78',recs,a.project/'prepared_cache_sleep_v1',True)
    def waveforms(data,partition,seed):
        X=rs._to256(data['X'])[:,None,:]
        inj=NoiseInjectorV2(sfreq=256,seed=seed,artifact_partition=partition,channel_names=[sleep.DECODE_CHANNEL['sleepedf78']['name']])
        mixed=inj.inject_dB(X,'EOG',snr_db=[0.0],seed=seed);noisy=X+mixed['noise']
        den=denoise_overlap_add(noisy,'EEGDnet','EOG','sleep_sleepedf78_fold01_shared_domainall_v1',True,a.device,trial_batch_size=128,window_batch=512)
        return rs._to100(noisy[:,0,:]),rs._to100(den[:,0,:])
    def predict(name,clf,wave,data):
        rs._to_device(clf,a.device)
        try:proba=rs._predict_proba(clf,name,wave,data['rec_ids'])
        finally:
            rs._to_device(clf,'cpu')
            if torch.cuda.is_available():torch.cuda.empty_cache()
        return compute_task_metrics(data['y'],np.argmax(proba,axis=1),proba)

    val=assemble('val_persons');vseed=_stable_seed(split_seed,'residual_strength_v1','validation','EOG')
    vnoisy,vden=waveforms(val,'validation',vseed);alphas=[float(x) for x in plan['candidate_alpha']]
    validation={}
    for alpha in alphas:
        wave=vnoisy+alpha*(vden-vnoisy);key=f'{alpha:.2f}';validation[key]={}
        for name,clf in classifiers.items():
            validation[key][name]=predict(name,clf,wave,val)
        validation[key]['mean_macro_f1']=float(np.mean([validation[key][n]['macro_f1'] for n in classifiers]))
        print(f'[residual] val alpha={alpha:.2f} mean_macro_f1={validation[key]["mean_macro_f1"]:.6f}',flush=True)
    best=max(v['mean_macro_f1'] for v in validation.values())
    eligible=[alpha for alpha in alphas if validation[f'{alpha:.2f}']['mean_macro_f1']>=best-0.002]
    selected=max(eligible);print(f'[residual] selected alpha={selected:.2f}',flush=True)

    test=assemble('test_persons');tseed=_stable_seed(split_seed,'test','EOG');tnoisy,tden=waveforms(test,'test',tseed)
    v2=json.loads((a.project/'results_sleep_domain_adaptation_v1'/'downstream_fold01_eog0db_v2'/'summary.json').read_text())
    if sha256_array(tnoisy)!=v2['current_noisy_sha256']:raise RuntimeError('test noisy waveform differs from contemporaneous v2 baseline')
    twave=tnoisy+selected*(tden-tnoisy);test_metrics={}
    for name,clf in classifiers.items():test_metrics[name]=predict(name,clf,twave,test)
    checks={name:test_metrics[name]['macro_f1']-v2['classifiers'][name]['noisy']['macro_f1'] for name in classifiers}
    success=selected>0 and all(delta>0 for delta in checks.values())
    payload={'plan_sha256':hashlib.sha256(pbytes).hexdigest(),'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
      'validation_noise_seed':vseed,'test_noise_seed':tseed,'validation':validation,'selected_alpha':selected,
      'test_selected_alpha':test_metrics,'test_macro_f1_delta_vs_noisy':checks,'success':bool(success),
      'test_noisy_sha256':sha256_array(tnoisy),'test_mixed_sha256':sha256_array(twave)}
    (a.out_dir/'summary.json').write_text(json.dumps(payload,indent=2)+'\n');print(json.dumps(payload,indent=2),flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
