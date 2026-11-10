"""Merge referenced -5/0 dB cells with eight new bins, with complete coverage gates."""
import argparse,copy
from pathlib import Path
from collections import defaultdict
import numpy as np
from benchmark_v1.control_common import read,atomic,file_sha,fixed_f1
from benchmark_v1.snr_common import spec
from benchmark_v1.effects import effects,recovery_fraction
from benchmark_v1.report import summarize,write_csv,STRATA,MEASURES
from benchmark_v1.signal_domains import annotate_signal_rows,input_snr_audit

def validate_job(j,path,registry_sha):
    m=read(path)
    if m['status']!='complete' or m['identity']['job_id']!=j['id'] or m['identity']['registry_sha256']!=registry_sha:raise ValueError('Invalid completed job '+j['id'])
    expected={f'{n}_{s:.1f}dB' for n in spec()['artifacts'] for s in spec()['new_snr_db']}
    if set(m['conditions'])!=expected:raise ValueError('Condition coverage '+j['id'])
    if j['task']=='emotion':
        expected_models={f"{v['family']}/seed{v['seed']}/{v['arm']}" for v in j['models']}
        if set(m['models'])!=expected_models or len(m['parity'])!=4:raise ValueError('DEAP model coverage')
        if set(m['reused_signal'])!={f'{n}_{s:.1f}dB' for n in spec()['artifacts'] for s in spec()['reuse_snr_db']}:raise ValueError('Reused signal coverage')
        for key,rec in m['models'].items():
            p=Path(rec['manifest']);d=read(p);arm=d['model']['arm'];methods=['Identity','EEGDnet','EEGIFNet','SimpleCNN','WaveletBayes'] if arm in ['FC','NA'] else ['Identity',arm[3:]]
            if file_sha(p)!=rec['sha256'] or file_sha(p.parent/'predictions.npz')!=d['predictions_sha256']:raise ValueError('DEAP outputs changed')
            if set(d['metrics'])!={'test/'+den+'/'+ck for den in methods for ck in expected}:raise ValueError('DEAP condition/model grid')
            for value in d['metrics'].values():
                if value['n_trials']!=40 or not np.isfinite(value['macro_f1']) or not 0<=value['macro_f1']<=1:raise ValueError('Invalid DEAP metric')
    else:
        src=read(j['source']);control=read(j['controls']);dens=src['denoisers'] if j['task']=='mi' else src['identity']['denoisers']
        if set(m['parity'])!={den+'/'+n for den in dens for n in spec()['artifacts']}:raise ValueError('Denoised parity coverage')
        keys=set(control['clean']);modes=['native'] if j['task']=='mi' else ['generic','residual']
        for cell in m['conditions'].values():
            if set(cell['noisy'])!=keys or set(cell['methods'])!=set(dens+['WaveletBayes']):raise ValueError('Missing model/raw decoder')
            for den,ms in cell['methods'].items():
                if set(ms)!=set(modes):raise ValueError('Interface coverage')
                expected_keys={k for k in keys if not k.startswith('denoiser_aware/') or k.split('/')[1]==den}
                for value in ms.values():
                    if set(value['metrics'])!=expected_keys:raise ValueError('Protocol coverage')
                    for v in value['metrics'].values():
                        metric='balanced_accuracy' if j['task']=='mi' else 'macro_f1'
                        if not np.isfinite(v[metric]) or not 0<=v[metric]<=1:raise ValueError('Invalid task metric')
    return m

def historical_cell(j,src,ctrl,noise,snr):
    ck=f'{noise}_{snr:.1f}dB';c=src['conditions'][ck];cc=ctrl['conditions'][ck]
    out={'noise':noise,'snr_db':snr,'methods':{},'noisy':dict(cc['noisy'])}
    if j['task']=='mi':
        for den,v in c['denoisers'].items():
            metrics={f'{p}/{den if p=="denoiser_aware" else "none"}/{dec}':m for dec,ps in v['classifiers'].items() for p,m in ps.items()}
            out['methods'][den]={'native':{'metrics':metrics,'signal_metrics':v['signal_metrics']}}
        out['methods']['WaveletBayes']={'native':cc['WaveletBayes']}
    else:
        dec=j['decoder']
        for den,v in c['denoisers'].items():
            out['noisy']['denoiser_aware/'+den]=v['noisy_denoiser_aware']
            out['methods'][den]={mode:{'metrics':{f'{p}/{den if p=="denoiser_aware" else "none"}':m for p,m in v[mode]['classifiers'][dec].items()},'signal_metrics':v[mode]['signal_metrics']} for mode in ['generic','residual']}
        out['methods']['WaveletBayes']=cc['WaveletBayes']
    return out

def rows_neural(j,m):
    src=read(j['source']);ctrl=read(j['controls']);rows=[];signals=[]
    score=(lambda v:float(v['balanced_accuracy'])) if j['task']=='mi' else (lambda v:fixed_f1(v,5))
    cells=dict(m['conditions'])
    for n in spec()['artifacts']:
        for s in spec()['reuse_snr_db']:cells[f'{n}_{s:.1f}dB']=historical_cell(j,src,ctrl,n,s)
    for ck,c in cells.items():
        noise,snr=c['noise'],c['snr_db'];origin='reused' if snr in spec()['reuse_snr_db'] else 'new'
        for den,ms in c['methods'].items():
            for mode,value in ms.items():
                signal={'job':j['id'],'artifact':noise,'snr_db':snr,'model':den,'interface':mode,'origin':origin,'signal_metrics':value.get('signal_metrics',{})};signals.append(signal)
                for key,metrics in value['metrics'].items():
                    protocol,trained=key.split('/')[:2];decoder=key.split('/')[2] if j['task']=='mi' else j['decoder']
                    fc='frozen_clean/none'+('/'+decoder if j['task']=='mi' else '')
                    clean=score(ctrl['clean'][key]);raw=score(c['noisy'][key]);nf=score(c['noisy'][fc]);processed=score(metrics)
                    if j['task']=='mi':pc=ctrl['clean_processed'][den+('/all' if den=='WaveletBayes' else '/'+noise)]['metrics'][key];interface='native';unit=j['split']
                    else:
                        pc=ctrl['clean_processed'][den if den=='WaveletBayes' else den+'/'+noise][mode]['metrics'][key]
                        interface=mode if mode=='generic' else mode+'_alpha'+str(src['identity']['alpha'])
                        unit=str((src.get('split_meta') or {}).get('person',j['split'].split('_')[0])) if j['paradigm']=='cross_night' else j['split']
                    meta={'task':j['task'],'dataset':j['dataset'],'paradigm':j['paradigm'],'decoder':decoder,'endpoint':'MI' if j['task']=='mi' else 'sleep5','protocol':protocol,'interface':interface,'cohort':'fixed_weights_snr_extension','metric':'balanced_accuracy' if j['task']=='mi' else 'macro_f1_fixed5','unit':unit,'split':j['split'],'artifact':noise,'snr_db':snr,'model':den,'origin':origin}
                    rows.append({**meta,**effects(clean,raw,processed,nf,score(pc))})
                # Identity belongs only to P1/P2. For P3 it remains the matched
                # raw-input anchor of each separately adapted denoiser decoder.
                if den=='WaveletBayes':
                    for key in value['metrics']:
                        protocol=key.split('/')[0];decoder=key.split('/')[2] if j['task']=='mi' else j['decoder'];fc='frozen_clean/none'+('/'+decoder if j['task']=='mi' else '')
                        raw=score(c['noisy'][key]);clean=score(ctrl['clean'][key]);meta=dict(rows[-1]);meta.update(protocol=protocol,decoder=decoder,model='Identity')
                        rows.append({**meta,**effects(clean,raw,raw,score(c['noisy'][fc]),clean)})
    return rows,signals

def rows_deap(j,m,snrs=None):
    records={};rows=[]
    for model in j['models']:
        mid=f"{model['family']}/seed{model['seed']}/{model['arm']}";old=read(model['manifest']);new=read(m['models'][mid]['manifest'])
        records[(model['family'],model['seed'],model['arm'])]={**old['metrics'],**new['metrics']}
    for (family,seed,arm),metrics in records.items():
        ep,short=family.split('_');fc=records[(family,seed,'FC')];methods=['Identity','EEGDnet','EEGIFNet','SimpleCNN','WaveletBayes'] if arm in ['FC','NA'] else [arm[3:]]
        for noise in spec()['artifacts']:
            for snr in spec()['target_snr_db'] if snrs is None else snrs:
                ck=f'{noise}_{snr:.1f}dB';clean=metrics['clean']['macro_f1'];raw=metrics['test/Identity/'+ck]['macro_f1'];nf=fc['test/Identity/'+ck]['macro_f1']
                for den in methods:
                    pc=clean if den=='Identity' else metrics['clean_processed/'+den+'/'+noise]['macro_f1'];processed=metrics['test/'+den+'/'+ck]['macro_f1']
                    meta={'task':'emotion','dataset':'DEAP','paradigm':'subject_dependent_trial_cv','decoder':{'TS':'TSception','DC':'DeepConvNet'}[short],'endpoint':ep,'protocol':{'FC':'frozen_clean','NA':'noise_augmented'}.get(arm,'denoiser_aware'),'interface':'locked_development_alpha','cohort':'matched_budget_fixed_weights_snr_extension','metric':'macro_f1_fixed2','unit':str(j['subject']),'split':str(j['subject']),'artifact':noise,'snr_db':snr,'model':den,'origin':'reused' if snr in spec()['reuse_snr_db'] else 'new','seed':seed}
                    rows.append({**meta,**effects(clean,raw,processed,nf,pc)})
    return rows

def deduplicate(rows):
    unique={}
    for r in rows:
        k=tuple(r[x] for x in STRATA+['unit','split','artifact','snr_db','model'])
        if k in unique:
            if any(abs(unique[k][m]-r[m])>1e-7 for m in MEASURES):raise ValueError('Duplicate source disagreement')
        else:unique[k]=r
    return list(unique.values())

def average_deap_seeds(values):
    """Average paired seed scores before computing the nonlinear recovery ratio.

    A mean of seed-wise ratios is not the ratio of the reported mean effects,
    and a small loss in one seed must not blank a well-defined mean-cell ratio.
    """
    if sorted(v['seed'] for v in values)!=[1104,1105,1106]:
        raise ValueError('DEAP paired seeds incomplete')
    v=dict(values[0]);v.pop('seed')
    for key in MEASURES:
        v[key]=float(np.mean([x[key] for x in values])) if all(x[key] is not None for x in values) else None
    v['recovery_fraction']=recovery_fraction(v['corruption_loss'],v['plugin_gain'])
    return v

def report(registry,run):
    r=read(registry);sha=file_sha(registry);rows=[];seeds=[];signals=[]
    for j in r['jobs']:
        m=validate_job(j,run/'outputs'/j['id']/'manifest.json',sha)
        if j['task']=='emotion':
            seeds.extend(rows_deap(j,m))
            for ck,cell in m['conditions'].items():
                for den,value in cell['signal'].items():signals.append({'job':j['id'],'artifact':cell['noise'],'snr_db':cell['snr_db'],'model':den,'interface':'locked_development_alpha','origin':'new','signal_metrics':value['signal_metrics']})
            for noise in spec()['artifacts']:
                for snr in spec()['reuse_snr_db']:
                    for den,value in m['reused_signal'][f'{noise}_{snr:.1f}dB'].items():signals.append({'job':j['id'],'artifact':noise,'snr_db':snr,'model':den,'interface':'locked_development_alpha','origin':'reused_waveform_recomputed_signal_metric','signal_metrics':value['signal_metrics']})
        else:
            rr,ss=rows_neural(j,m);rows.extend(rr);signals.extend(ss)
    groups=defaultdict(list)
    for v in seeds:groups[tuple(v[k] for k in STRATA+['unit','split','artifact','snr_db','model'])].append(v)
    for values in groups.values():
        rows.append(average_deap_seeds(values))
    rows=deduplicate(rows);summaries=[];coverage=[];units=[]
    # Model sets differ only by registered task/protocol. Reuse established
    # subject/fold aggregation and paired bootstrap, without changing v1 files.
    for task in ['mi','sleep','emotion']:
        for protocol in ['frozen_clean','noise_augmented','denoiser_aware']:
            c=copy.deepcopy(read(Path(__file__).with_name('contract.json')));c['snr_db']=spec()['target_snr_db']
            models=['EEGDnet','EEGIFNet','SimpleCNN'] if task=='emotion' else c['primary_models']
            if task=='emotion' or protocol!='denoiser_aware':models=models+['WaveletBayes']
            if protocol!='denoiser_aware':models=models+['Identity']
            for suite in c['formal_retrospective_suites']:
                if suite['task']==task:suite['models']=models;suite['protocols']=['frozen_clean','noise_augmented','denoiser_aware']
            subset=[v for v in rows if v['task']==task and v['protocol']==protocol];s,co,u=summarize(subset,c);summaries.extend(s);coverage.extend(co);units.extend(u)
    if any(c['status']!='complete' for c in coverage) or len(coverage)!=72:raise ValueError('Coverage/ranking failed')
    dest=run/'standard_report';dest.mkdir(exist_ok=True)
    write_csv(dest/'standard_cells.csv',rows);write_csv(dest/'standard_results.csv',summaries);write_csv(dest/'independent_units.csv',units);write_csv(dest/'deap_seed_cells.csv',seeds)
    signals,signal_audit=annotate_signal_rows(signals,r['jobs'])
    write_csv(dest/'input_snr_audit.csv',input_snr_audit(signals))
    atomic(dest/'signal_domain_audit.json',signal_audit)
    atomic(dest/'signal_cells.json',signals);atomic(run/'acceptance.json',{'status':'passed','jobs':len(r['jobs']),'cells':len(rows),'registry_sha256':sha,'coverage':coverage,'reuse_snr_db':spec()['reuse_snr_db'],'new_snr_db':spec()['new_snr_db'],'interpretation':spec()['interpretation'],'signal_comparison_status':signal_audit['full_ten_bin_sleep_neural_signal_comparison']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--run',type=Path,required=True);a=p.parse_args();report(a.registry,a.run)
