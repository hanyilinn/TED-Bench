"""Freeze references to existing assets, never copy weights or waveform trees."""
import argparse,time
from pathlib import Path
from benchmark_v1.control_common import read,atomic,file_sha
from benchmark_v1.snr_common import SPEC,spec,verify_files

def main():
    p=argparse.ArgumentParser();p.add_argument('--project-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    spec();root=a.project_root.resolve()
    if a.output.exists():raise FileExistsError('Frozen registry already exists')
    controls=root/'experiments/benchmark_controls_20261103';cr=read(controls/'asset_registry.json')
    deap=root/'experiments/benchmark_deap_matched_20261104';dr=read(deap/'asset_registry.json')
    code={**cr['shared_code'],**{k:v for k,v in dr['code'].items() if '/benchmark_v1/' not in k}}
    code[str(root/'run_mi_v2_artifact_eval.py')]=file_sha(root/'run_mi_v2_artifact_eval.py')
    code.update({str(p):file_sha(p) for p in Path(__file__).parent.glob('*.py')})
    code.update({str(p):file_sha(p) for p in Path(__file__).parent.glob('*.json')})
    verify_files(code)
    assets={**dr['assets'],str(deap/'asset_registry.json'):file_sha(deap/'asset_registry.json')};jobs=[]
    for sj in cr['jobs']:
        if sj['task']!='sleep':continue
        j=dict(sj);j['controls']=str(controls/'full_r4'/j['id']/'manifest.json')
        if read(j['controls'])['status']!='complete':raise ValueError('Incomplete sleep controls')
        j['assets']={**sj['assets'],j['controls']:file_sha(j['controls'])};jobs.append(j)
    weights={p:h for p,h in jobs[0]['assets'].items() if '/denoisers/checkpoints/' in p}
    for rel in ['results_mi_v2_artifact_eval','results_mi_v2_artifact_eval_5den']:
        paths=sorted((root/rel).glob('*/*/*/manifest.json'))
        if len(paths)!=77:raise ValueError('Expected 77 MI splits per source')
        for path in paths:
            d=read(path);cp=root/'experiments/benchmark_v1_20261102/mi_controls_r2'/path.relative_to(root)
            if d['status']!='complete' or read(cp)['status']!='complete':raise ValueError('Incomplete MI source')
            ja={str(path):file_sha(path),str(cp):file_sha(cp),**weights}
            for key,tr in d['training'].items():
                rec=tr['checkpoint'];ja[str(path.parent/'classifier_checkpoints'/key/rec['path'])]=rec['sha256']
            jobs.append({'id':'mi/'+str(path.parent.relative_to(root)),'task':'mi','source':str(path),'controls':str(cp),'dataset':d['task'],'paradigm':d['paradigm'],'split':d['split'],'assets':ja})
    dp=read(Path(__file__).with_name('deap_protocol_extension.json'))
    for subject in dp['subjects']:
        sj=dr['subjects'][str(subject)];cache=deap/f'run_r1/cache/sub{subject:02d}'
        cm=read(cache/'manifest.json');ja={**sj['assets'],str(cache/'manifest.json'):file_sha(cache/'manifest.json')}
        if cm['status']!='complete':raise ValueError('DEAP cache incomplete')
        models=[]
        for family in dp['families']:
            for seed in dp['seeds']:
                for arm in dp['arms']:
                    path=deap/f'run_r1/full/sub{subject:02d}/{family}/seed{seed}/{arm}/manifest.json';m=read(path)
                    if m['status']!='complete' or len(m['checkpoint_hashes'])!=5:raise ValueError('DEAP model incomplete')
                    ja[str(path)]=file_sha(path)
                    for fold,sha in m['checkpoint_hashes'].items():ja[str(path.parent/f'fold{fold}.pt')]=sha
                    models.append({'family':family,'seed':seed,'arm':arm,'manifest':str(path)})
        jobs.append({'id':f'emotion/sub{subject:02d}','task':'emotion','subject':subject,'cache':str(cache),'models':models,'assets':ja,'reference':sj})
    if len(jobs)!=556:raise ValueError('Expected 154 MI + 382 sleep + 20 DEAP jobs')
    atomic(a.output,{'spec_sha256':file_sha(SPEC),'frozen_at':time.time(),'project_root':str(root),'deap_registry':str(deap/'asset_registry.json'),'assets':assets,'code':code,'jobs':jobs})
    print('FROZEN',len(jobs),file_sha(a.output),flush=True)

if __name__=='__main__':main()
