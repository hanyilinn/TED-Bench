"""Fail-closed paired-seed acceptance and descriptive extension tables."""
import argparse,csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from benchmark_v1.control_common import read,atomic,file_sha
from benchmark_v1.deap_extension import spec,SPEC

def validate(root,pilot=False):
    from benchmark_v1.queue_deap_extension import training_jobs
    p=spec();records={};paired=defaultdict(list)
    for j in training_jobs(p,Path(root),pilot):
        path=j['output']/'manifest.json';m=read(path);ident=m['identity']
        if m['status']!='complete' or ident['pilot']!=pilot or ident['protocol_sha256']!=file_sha(SPEC):raise ValueError('Invalid shard '+j['id'])
        if len(m['folds'])!=5 or len(m['checkpoint_hashes'])!=5:raise ValueError('Incomplete folds '+j['id'])
        if file_sha(j['output']/'predictions.npz')!=m['predictions_sha256']:raise ValueError('Predictions changed')
        for f in m['folds']:
            if f['epochs']!=(2 if pilot else 120):raise ValueError('Training budget differs')
            paired[(j['subject'],j['family'],j['seed'],f['fold'])].append((f['initial_state_sha256'],f['steps']))
        methods=p['denoisers'] if j['arm'] in ['FC','NA'] else [j['arm'][3:]]
        expected={'clean'}
        for noise in p['artifacts']:
            expected|={'clean_processed/'+den+'/'+noise for den in methods}
            for snr in p['snr_db']:expected|={'test/'+den+f'/{noise}_{snr:.1f}dB' for den in ['Identity']+methods}
        if set(m['metrics'])!=expected:raise ValueError('Evaluation matrix incomplete')
        if any(v['n_trials']!=40 or not 0<=v['macro_f1']<=1 for v in m['metrics'].values()):raise ValueError('Metric invalid')
        records[(j['subject'],j['family'],j['seed'],j['arm'])]=m
    if any(len(set(v))!=1 for v in paired.values()):raise ValueError('Paired initialization or update budget mismatch')
    atomic(Path(root)/('pilot_acceptance.json' if pilot else 'acceptance.json'),{'status':'passed','pilot':pilot,'shards':len(records),'protocol_sha256':file_sha(SPEC),'paired_initialization_and_steps':True})
    return records

def report(root):
    p=spec();rs=validate(root);cells=[]
    for (subject,family,seed,arm),m in rs.items():
        fc=rs[(subject,family,seed,'FC')]['metrics'];metrics=m['metrics'];clean=metrics['clean']['macro_f1']
        methods=['Identity']+p['denoisers'] if arm in ['FC','NA'] else [arm[3:]]
        for noise in p['artifacts']:
            for snr in p['snr_db']:
                ck=f'{noise}_{snr:.1f}dB';n=metrics['test/Identity/'+ck]['macro_f1'];nf=fc['test/Identity/'+ck]['macro_f1']
                for den in methods:
                    d=metrics['test/'+den+'/'+ck]['macro_f1'];dc=clean if den=='Identity' else metrics['clean_processed/'+den+'/'+noise]['macro_f1']
                    na=rs[(subject,family,seed,'NA')]['metrics']['test/'+den+'/'+ck]['macro_f1']
                    cells.append({'subject':subject,'family':family,'seed':seed,'arm':arm,'model':den,'artifact':noise,'snr_db':snr,'clean_score':clean,'noisy_score':n,'system_score':d,'corruption_loss':clean-n,'plugin_gain':d-n,'system_gain_vs_frozen':d-nf,'clean_preservation_gain':dc-clean,'remaining_gap':clean-d,'adaptation_gain_vs_NA':d-na if arm.startswith('DA_') else None})
    dest=Path(root)/'standard_report';dest.mkdir(exist_ok=True)
    with (dest/'standard_cells.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(cells[0]));w.writeheader();w.writerows(cells)
    groups=defaultdict(list);measures=['clean_score','noisy_score','system_score','corruption_loss','plugin_gain','system_gain_vs_frozen','clean_preservation_gain','remaining_gap','adaptation_gain_vs_NA']
    for c in cells:groups[(c['family'],c['arm'],c['model'],c['subject'])].append(c)
    units=[]
    for (family,arm,model,subject),group in groups.items():
        if len(group)!=36:raise ValueError('Incomplete condition/seed grid')
        units.append({'family':family,'arm':arm,'model':model,'subject':subject,**{k:None if group[0][k] is None else float(np.mean([r[k] for r in group])) for k in measures}})
    with (dest/'subject_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(units[0]));w.writeheader();w.writerows(units)
    summary=[];groups=defaultdict(list)
    for r in units:groups[(r['family'],r['arm'],r['model'])].append(r)
    draws=np.random.RandomState(20261104).randint(0,20,(10000,20))
    for (family,arm,model),group in groups.items():
        if len(group)!=20:raise ValueError('Incomplete subject cohort')
        group.sort(key=lambda r:r['subject']);row={'family':family,'arm':arm,'model':model,'n_subjects':20,'training_seeds':3}
        for k in measures:
            vals=[r[k] for r in group]
            if vals[0] is None:row[k]=row[k+'_ci_low']=row[k+'_ci_high']=None
            else:
                v=np.asarray(vals);lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975]);row.update({k:float(v.mean()),k+'_ci_low':float(lo),k+'_ci_high':float(hi)})
        summary.append(row)
    with (dest/'standard_results.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    atomic(dest/'coverage.json',{'status':'complete','shards':len(rs),'cells':len(cells),'summary_rows':len(summary),'scope':'separate matched-decoder-budget retrospective extension; no cross-task ranking or confirmatory significance claims'})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();report(a.root)
