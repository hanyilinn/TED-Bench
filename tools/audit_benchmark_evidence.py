"""Recompute coverage and principal effect sizes from local frozen aggregates.

Read-only for evidence inputs. Writes audit/2026-11-01/evidence_checks.json.
This verifies aggregate arithmetic, not the fidelity of every raw EEG sample.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'audit/2026-11-01'
checks=[]

def check(name, ok, **detail):
    checks.append({'check':name,'passed':bool(ok),**detail})

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    mi_path=ROOT/'EEG_Artifact_Removal_Overleaf_20260916_185151/figure_sources/mi_pipeline_matrix/balanced_accuracy_long.csv'
    mi=pd.read_csv(mi_path,keep_default_na=False)
    mi['balanced_accuracy']=pd.to_numeric(mi.balanced_accuracy,errors='coerce')
    structural_na=(mi.input=='clean')&mi.train_protocol.isin(['frozen_clean','noise_augmented'])&(mi.test_denoiser!='none')
    check('MI.structural_missing_clean_processed_cells',np.array_equal(mi.balanced_accuracy.isna().to_numpy(),structural_na.to_numpy()),structural_missing=int(structural_na.sum()),interpretation='1540 explicit unmeasured clean-through-denoiser placeholders; excludes these only, with exact mask validation.')
    keys=[c for c in mi if c!='balanced_accuracy']
    check('MI.unique_cells',not mi.duplicated(keys).any(),rows=len(mi))
    observed=mi.loc[~structural_na,'balanced_accuracy']
    check('MI.measured_metrics_finite_and_bounded',np.isfinite(observed).all() and observed.between(0,1).all(),observed_rows=len(observed))
    splits=mi[['task','paradigm','split']].drop_duplicates()
    expected={('mi_bci','cross_session'):9,('mi_bci','zero_cal'):9,('openbmi_mi','cross_session'):54,('openbmi_mi','zero_cal'):5}
    for k,n in expected.items():
        actual=len(splits[(splits.task==k[0])&(splits.paradigm==k[1])])
        check('MI.splits.'+'.'.join(k),actual==n,actual=actual,expected=n)
    cell_sizes=mi.groupby(['task','paradigm','split','classifier']).size()
    check('MI.complete_17_pipelines',len(cell_sizes)==154 and (cell_sizes==221).all(),per_decoder_split_rows=sorted(cell_sizes.unique().tolist()))
    ids=['task','paradigm','split','classifier']
    noisy=mi[mi.input=='noisy']
    baseline=noisy[(noisy.train_protocol=='frozen_clean')&(noisy.test_denoiser=='none')].groupby(ids).balanced_accuracy.mean()
    clean=mi[(mi.input=='clean')&(mi.train_protocol=='frozen_clean')&(mi.test_denoiser=='none')].set_index(ids).balanced_accuracy
    da=noisy[(noisy.train_protocol=='denoiser_aware')].groupby(ids).balanced_accuracy.mean()
    fc=noisy[(noisy.train_protocol=='frozen_clean')&(noisy.test_denoiser!='none')].groupby(ids).balanced_accuracy.mean()
    effects=pd.DataFrame({'clean':clean,'noisy_frozen':baseline,'processed_da':da,'processed_frozen':fc})
    effects['loss']=effects.clean-effects.noisy_frozen
    effects['da_system_gain']=effects.processed_da-effects.noisy_frozen
    effects['frozen_plugin_gain']=effects.processed_frozen-effects.noisy_frozen
    unit=effects.groupby(['task','paradigm','split']).mean()
    mi_summary=unit.groupby(['task','paradigm']).mean().reset_index().to_dict('records')
    check('MI.DA_raw_noisy_anchor_absent',len(mi[(mi.input=='noisy')&(mi.train_protocol=='denoiser_aware')&(mi.test_denoiser=='none')])==0,
          interpretation='Confirmed absence: DA effect uses frozen-clean noisy baseline; this is system gain, not within-decoder denoising gain.')
    sp=ROOT/'paper_outputs/sleep_unified_attnsleep_deepsleepnet_v1'
    sleep=pd.read_csv(sp/'paired_cells.csv')
    sk=['decoder','dataset','paradigm','split','noise','snr_db','denoiser','mode','protocol']
    check('Sleep.unique_cells',not sleep.duplicated(sk).any(),rows=len(sleep))
    check('Sleep.grid_count',len(sleep)==2*191*4*3*5*2*3,expected=137520)
    each=sleep.groupby(['decoder','dataset','paradigm','split']).size()
    check('Sleep.complete_each_split',(each==360).all(),split_decoder_count=len(each))
    vals=['clean_macro_f1','noisy_macro_f1','processed_macro_f1']
    check('Sleep.metric_finite_bounded',np.isfinite(sleep[vals].to_numpy()).all() and sleep[vals].ge(0).all().all() and sleep[vals].le(1).all().all())
    check('Sleep.recovery_arithmetic',np.allclose(sleep.processed_macro_f1-sleep.noisy_macro_f1,sleep.recovery_macro_f1,atol=1e-12))
    check('Sleep.degradation_sign',np.allclose(sleep.noisy_macro_f1-sleep.clean_macro_f1,sleep.degradation_macro_f1,atol=1e-12),interpretation='Stored degradation is negative (noisy-clean); manuscript loss is positive (clean-noisy).')
    uk=['decoder','residual_alpha','dataset','paradigm','unit_id','unit_kind','mode','protocol']
    value_cols=vals+['degradation_macro_f1','recovery_macro_f1','remaining_gap_macro_f1']
    recomputed=sleep.groupby(uk,dropna=False)[value_cols].mean().sort_index()
    saved=pd.read_csv(sp/'independent_unit_decoder_mean.csv').set_index(uk).sort_index()
    check('Sleep.independent_unit_means',recomputed.index.equals(saved.index) and np.allclose(recomputed[value_cols],saved[value_cols],atol=1e-12),independent_rows=len(recomputed))
    sums=pd.read_csv(sp/'table_decoder_summary.csv')
    summary_keys=['decoder','residual_alpha','dataset','paradigm','mode','protocol']
    rec=recomputed.reset_index().groupby(summary_keys).recovery_macro_f1.agg(['mean','count'])
    merged=rec.join(sums.set_index(summary_keys)[['mean','n_independent_units']],lsuffix='_recomputed',rsuffix='_stored')
    check('Sleep.summary_means_and_n',np.allclose(merged.mean_recomputed,merged.mean_stored,atol=1e-12) and (merged['count']==merged.n_independent_units).all())
    sleep_summary=sums[(sums['mode']=='residual')&(sums.protocol=='denoiser_aware')][['decoder','dataset','paradigm','n_independent_units','mean','ci95_low','ci95_high','mean_clean_macro_f1','mean_noisy_macro_f1','closure_ratio_of_means']].to_dict('records')
    dp=ROOT/'paper_outputs/emotion_deap_v3_confirmation_20260926/authoritative_server_summary.json'
    d=json.loads(dp.read_text())
    plan=json.loads((ROOT/'emotion_deap_v3_final_confirmation_amendment_20260926.json').read_text())
    dev=set(plan['seen_development_subjects']); test=set(plan['confirmation_subjects'])
    check('DEAP.development_confirmation_disjoint',not dev&test and len(dev)==12 and len(test)==20 and len(dev|test)==32)
    deap_summary={}; pvals={}
    for k,f in d['families'].items():
        rows=f['subject_rows']; check('DEAP.subjects.'+k,set(map(int,rows))==test)
        for col in ['clean','degradation','recovery']:
            check('DEAP.mean.'+k+'.'+col,np.isclose(np.mean([v[col] for v in rows.values()]),f['mean_'+col],atol=1e-12))
        v=np.array([r['recovery'] for r in rows.values()]); pvals[k]=float(wilcoxon(v,alternative='two-sided').pvalue)
        check('DEAP.positive_subjects.'+k,int((v>0).sum())==f['positive_subjects'])
        deap_summary[k]={n:f[n] for n in ['mean_clean','mean_degradation','mean_recovery','recovery_ci95','positive_subjects','positive_denoisers','confirmation_pass']}
    ordered=sorted(pvals,key=pvals.get); last=0; passed=0
    for i,k in enumerate(ordered):
        adj=max(last,min(1,pvals[k]*(len(ordered)-i))); last=adj
        f=d['families'][k]
        check('DEAP.holm.'+k,np.isclose(adj,f['recovery_wilcoxon_p_holm'],atol=1e-12))
        gate=(f['mean_clean']>=.55 and f['mean_degradation']>=.03 and f['degradation_ci95'][0]>0 and f['mean_recovery']>=.015 and f['recovery_ci95'][0]>0 and adj<.05 and f['positive_subjects']>=15 and f['positive_denoisers']>=2)
        check('DEAP.frozen_gate.'+k,gate==f['confirmation_pass'])
        passed+=gate
    check('DEAP.task_gate',passed==1 and not d['task_level_confirmation_pass'],passed_families=passed,required=3)
    hashes={str(p.relative_to(ROOT)):sha(p) for p in [mi_path,sp/'paired_cells.csv',sp/'table_decoder_summary.csv',dp]}
    serverpath=OUT/'server_result_audit_private.json'
    if serverpath.exists():
        obj=json.loads(serverpath.read_text())
        if obj.get('exit_code')==0:
            server=json.loads(obj['stdout'])
            for remote,local in [('analysis_mi_v2_artifact_eval/balanced_accuracy_long.csv',mi_path),('analysis_sleep_unified_attnsleep_deepsleepnet_v1/table_decoder_summary.csv',sp/'table_decoder_summary.csv')]:
                check('Server_local_hash.'+remote,server['hashes'][remote].get('sha256')==sha(local))
    result={'audit_date':'2026-11-01','scope':'Aggregate coverage and arithmetic; no experimental rerun; no raw EEG or checkpoint verification','checks':checks,'failed_checks':[x for x in checks if not x['passed']],'mi_summary':mi_summary,'sleep_residual_da_summary':sleep_summary,'deap_summary':deap_summary,'input_hashes':hashes}
    (OUT/'evidence_checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ['checks','input_hashes']},ensure_ascii=False,indent=2))
    print('CHECKS',len(checks),'FAILED',len(result['failed_checks']))
    return bool(result['failed_checks'])

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
