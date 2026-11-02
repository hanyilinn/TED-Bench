"""Normalize already computed historical outputs without changing their values."""
import csv,hashlib,json
from pathlib import Path
from benchmark_v1.effects import effects
from benchmark_v1.freeze import verify

def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def f(value): return None if value in ('',None,'nan') else float(value)

def record(meta,clean,noisy,processed,frozen=None,processed_clean=None):
    return {**meta,**effects(clean,noisy,processed,frozen,processed_clean)}

def mi_rows(path,controls=None):
    data=read_csv(path)
    def key(r,protocol=None,den=None,clean=False):
        return (r['task'],r['paradigm'],r['split'],r['classifier'],protocol or r['train_protocol'],den or r['test_denoiser'],'clean' if clean else r['input'],'' if clean else r['noise_type'],'' if clean else r['snr_db'])
    values={key(r):f(r['balanced_accuracy']) for r in data}
    if len(values)!=len(data): raise ValueError('Duplicate MI cells')
    replay={}
    if controls:
        contract_sha=verify()
        for p in Path(controls).glob('*/*/*/*/manifest.json'):
            d=json.loads(p.read_text())
            if d.get('status')!='complete':continue
            if d['identity']['contract_sha256']!=contract_sha:raise ValueError('Replay contract mismatch')
            expected_parity={den+'/'+noise for den in {k.split('/')[1] for k in d['clean'] if k.startswith('denoiser_aware/')} for noise in ['EOG','EMG','ECG','motion']}
            if set(d.get('denoising_parity',{}))!=expected_parity or not all(v['exact_match'] for v in d['denoising_parity'].values()):raise ValueError('Incomplete historical denoising parity')
            for den in {k.split('/')[1] for k in d['clean'] if k.startswith('denoiser_aware/')}:
                replay[(d['task'],d['paradigm'],d['split'],den)]=d
    rows=[]
    for r in data:
        if r['input']!='noisy' or r['test_denoiser']=='none':continue
        den=r['test_denoiser']; protocol=r['train_protocol']; clf=r['classifier']; snr=float(r['snr_db'].removesuffix('dB'))
        clean=values[key(r,den=den if protocol=='denoiser_aware' else 'none',clean=True)]
        noisy=None if protocol=='denoiser_aware' else values[key(r,den='none')]
        baseline=values[key(r,protocol='frozen_clean',den='none')]
        d=replay.get((r['task'],r['paradigm'],r['split'],den)); pc=None
        if d:
            ck=f"{r['noise_type']}_{snr:.1f}dB"; modelkey=f'{protocol}/{den if protocol=="denoiser_aware" else "none"}/{clf}'
            value=d['conditions'][ck]['noisy'][modelkey]['balanced_accuracy']
            if noisy is not None and abs(noisy-value)>1e-7:raise ValueError('Replay baseline mismatch')
            noisy=value
            pc=d['clean_processed'][den+'/'+r['noise_type']]['metrics'][modelkey]['balanced_accuracy']
        meta={'task':'mi','dataset':r['task'],'paradigm':r['paradigm'],'decoder':clf,'endpoint':'MI','protocol':protocol,'interface':'native','cohort':'historical_generic','unit':r['split'],'split':r['split'],'artifact':r['noise_type'],'snr_db':snr,'model':den,'metric':'balanced_accuracy'}
        rows.append(record(meta,clean,noisy,f(r['balanced_accuracy']),baseline,pc))
    return rows

def sleep_rows(path):
    data=read_csv(path); refs={}
    profiles=json.loads(Path(__file__).with_name('amendment_001.json').read_text())['historical_profiles']
    for r in data:
        if float(r['residual_alpha'])!=profiles['sleep_residual_alpha'][r['decoder']]:raise ValueError('Historical sleep interface strength changed')
        if r['protocol']=='frozen_clean':
            key=tuple(r[k] for k in ['decoder','dataset','paradigm','split','noise','snr_db'])
            val=float(r['noisy_macro_f1'])
            if key in refs and abs(refs[key]-val)>1e-10: raise ValueError('Sleep baseline mismatch')
            refs[key]=val
    rows=[]
    for r in data:
        key=tuple(r[k] for k in ['decoder','dataset','paradigm','split','noise','snr_db'])
        interface=r['mode'] if r['mode']=='generic' else r['mode']+'_alpha'+r['residual_alpha']
        meta={'task':'sleep','dataset':r['dataset'],'paradigm':r['paradigm'],'decoder':r['decoder'],'endpoint':'sleep5','protocol':r['protocol'],'interface':interface,'cohort':'historical_generic','unit':r['unit_id'],'split':r['split'],'artifact':r['noise'],'snr_db':float(r['snr_db']),'model':r['denoiser'],'metric':'macro_f1_fixed5'}
        rows.append(record(meta,float(r['clean_macro_f1']),float(r['noisy_macro_f1']),float(r['processed_macro_f1']),refs[key]))
    return rows

def emotion_rows(path):
    rows=[]
    for r in read_csv(path):
        endpoint,decoder=r['family'].split('_'); decoder={'TS':'TSception','DC':'DeepConvNet'}[decoder]
        meta={'task':'emotion','dataset':'DEAP','paradigm':'subject_dependent_trial_cv','decoder':decoder,'endpoint':endpoint,'protocol':'noise_augmented','interface':'locked_development_alpha','cohort':'historical_task_adapted_three_model_cohort','unit':r['subject'],'split':r['subject'],'artifact':r['artifact'],'snr_db':float(r['snr_db']),'model':r['denoiser'],'metric':'macro_f1_fixed2'}
        rows.append(record(meta,float(r['clean_macro_f1']),float(r['noisy_macro_f1']),float(r['processed_macro_f1'])))
    return rows

def file_hash(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
