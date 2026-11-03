"""Attach complete sleep/emotion control replays without changing historical scores."""
import copy
from pathlib import Path
from benchmark_v1.control_common import read, close, file_sha
from benchmark_v1.freeze import verify
from benchmark_v1.adapters import record


def load_controls(root, task):
    result={}
    if root is None:return result
    for path in Path(root).rglob('manifest.json'):
        d=read(path)
        if d.get('task')!=task or d.get('status')!='complete':continue
        if d['identity']['pilot']:raise ValueError('Pilot control outputs cannot enter formal tables')
        if d['identity']['contract_sha256']!=verify():raise ValueError('Control contract differs')
        if d['identity']['amendment_sha256']!=file_sha(Path(__file__).with_name('amendment_002.json')):raise ValueError('Supplement amendment differs')
        job=d['job']
        if task=='sleep':
            key=(job['decoder'],job['dataset'],job['paradigm'],job['split'])
            if len(d['parity'])!=20 or not all(v['exact_generic'] and v['exact_residual'] for v in d['parity'].values()):raise ValueError('Incomplete sleep waveform parity')
        else:
            key=str(job['subject'])
            if len(d['parity'])!=12 or not all(v['metrics_match'] for v in d['parity'].values()):raise ValueError('Incomplete DEAP metric parity')
        if len(d['conditions'])!=12:raise ValueError('Incomplete control grid')
        if key in result:raise ValueError('Duplicate control shard')
        result[key]=d
    return result


def shard_for(row, controls):
    if row['task']=='sleep':return controls.get((row['decoder'],row['dataset'],row['paradigm'],row['split']))
    return controls.get(str(row['unit']))


def family(row):
    return row['endpoint']+'_'+{'TSception':'TS','DeepConvNet':'DC'}[row['decoder']]


def attach_clean(rows, root, task):
    controls=load_controls(root,task)
    for row in rows:
        d=shard_for(row,controls)
        if d is None:continue
        if task=='sleep':
            key=row['protocol']+'/'+(row['model'] if row['protocol']=='denoiser_aware' else 'none')
            mode='generic' if row['interface']=='generic' else 'residual'
            clean=d['clean'][key]['macro_f1']
            pc=d['clean_processed'][row['model']+'/'+row['artifact']][mode]['metrics'][key]['macro_f1']
        else:
            key=family(row);clean=d['clean'][key]['macro_f1']
            pc=d['clean_processed'][row['model']+'/'+row['artifact']]['metrics'][key]['macro_f1']
        close(clean,row['clean_score'],'supplement clean baseline')
        row['clean_preservation_gain']=pc-clean
    return rows


def classical_rows(rows, root, task):
    controls=load_controls(root,task)
    selected=[r for r in rows if r['task']==task and r['protocol']!='denoiser_aware']
    result=[];representatives={}
    fields=['task','dataset','paradigm','decoder','endpoint','protocol','interface','split','artifact','snr_db']
    for row in selected:
        updated=dict(row);updated['cohort']+='_with_fixed_classical_controls';result.append(updated)
        representatives[tuple(row[k] for k in fields)]=row
    effect_fields={'clean_score','noisy_score','system_score','corruption_loss','plugin_gain','system_gain_vs_frozen','clean_preservation_gain','remaining_gap','recovery_fraction'}
    for row in representatives.values():
        meta={k:v for k,v in row.items() if k not in effect_fields};meta['cohort']+='_with_fixed_classical_controls'
        frozen=None if row['system_gain_vs_frozen'] is None else row['system_score']-row['system_gain_vs_frozen']
        result.append(record({**meta,'model':'Identity'},row['clean_score'],row['noisy_score'],row['noisy_score'],frozen,row['clean_score']))
        d=shard_for(row,controls)
        if d is None:continue
        ck=f"{row['artifact']}_{row['snr_db']:.1f}dB";condition=d['conditions'][ck]
        if task=='sleep':
            key=row['protocol']+'/none';mode='generic' if row['interface']=='generic' else 'residual'
            noisy=condition['noisy'][key]['macro_f1'];processed=condition['WaveletBayes'][mode]['metrics'][key]['macro_f1'];pc=d['clean_processed']['WaveletBayes'][mode]['metrics'][key]['macro_f1']
        else:
            key=family(row);noisy=condition['noisy'][key]['macro_f1'];processed=condition['WaveletBayes']['metrics'][key]['macro_f1'];pc=d['clean_processed']['WaveletBayes']['metrics'][key]['macro_f1']
        close(noisy,row['noisy_score'],'supplement noisy baseline')
        result.append(record({**meta,'model':'WaveletBayes'},row['clean_score'],noisy,processed,frozen,pc))
    return result


def classical_contract(base,task):
    contract=copy.deepcopy(base);contract['primary_models']+=['Identity','WaveletBayes']
    contract['formal_retrospective_suites']=[s for s in contract['formal_retrospective_suites'] if s['task']==task]
    for suite in contract['formal_retrospective_suites']:
        suite['protocols']=[p for p in suite['protocols'] if p!='denoiser_aware']
        if isinstance(suite['models'],list):suite['models']+=['Identity','WaveletBayes']
    return contract
