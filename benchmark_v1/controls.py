"""Separate MI P1/P2 comparison of existing checkpoints and fixed classical controls."""
import copy,json
from pathlib import Path
from benchmark_v1.adapters import record

def mi_classical_rows(rows,root):
    base=[dict(r) for r in rows if r['task']=='mi' and r['protocol']!='denoiser_aware']
    fields=['dataset','paradigm','split','decoder','protocol','artifact','snr_db']
    representatives={tuple(r[k] for k in fields):r for r in base}
    wavelets={}
    for path in Path(root).glob('*/*/*/*/manifest.json'):
        d=json.loads(path.read_text())
        if d.get('status')!='complete':continue
        for condition,c in d['conditions'].items():
            artifact,snr=condition.rsplit('_',1);snr=float(snr.removesuffix('dB'))
            for ck,value in c['WaveletBayes']['metrics'].items():
                protocol,_,decoder=ck.split('/')
                key=(d['task'],d['paradigm'],d['split'],decoder,protocol,artifact,snr)
                vals=(value['balanced_accuracy'],d['clean_processed']['WaveletBayes/all']['metrics'][ck]['balanced_accuracy'],c['noisy'][ck]['balanced_accuracy'])
                if key in wavelets and any(abs(a-b)>1e-7 for a,b in zip(wavelets[key],vals)):raise ValueError('Classical duplicate roots disagree')
                wavelets[key]=vals
    result=[]
    for r in base:
        r['cohort']='historical_generic_with_fixed_classical_controls';result.append(r)
    for key,r in representatives.items():
        meta={k:v for k,v in r.items() if k not in ['clean_score','noisy_score','system_score','corruption_loss','plugin_gain','system_gain_vs_frozen','clean_preservation_gain','remaining_gap','recovery_fraction']}
        meta['cohort']='historical_generic_with_fixed_classical_controls'
        frozen=r['system_score']-r['system_gain_vs_frozen']
        result.append(record({**meta,'model':'Identity'},r['clean_score'],r['noisy_score'],r['noisy_score'],frozen,r['clean_score']))
        if key in wavelets:
            processed,pc,noisy=wavelets[key]
            if abs(noisy-r['noisy_score'])>1e-7:raise ValueError('Classical baseline differs from learning-model baseline')
            result.append(record({**meta,'model':'WaveletBayes'},r['clean_score'],noisy,processed,frozen,pc))
    return result

def control_contract(base):
    contract=copy.deepcopy(base)
    contract['primary_models']+=['Identity','WaveletBayes']
    contract['formal_retrospective_suites']=[s for s in contract['formal_retrospective_suites'] if s['task']=='mi']
    for s in contract['formal_retrospective_suites']:s['protocols']=['frozen_clean','noise_augmented']
    return contract
