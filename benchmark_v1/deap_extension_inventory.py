"""Freeze explicit assets for the matched DEAP extension before GPU work."""
import argparse,time
from pathlib import Path
from benchmark_v1.control_common import read,file_sha,atomic
from benchmark_v1.deap_extension import spec,SPEC,assert_splits

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--controls-registry',type=Path,required=True);ap.add_argument('--controls-root',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    if a.output.exists():raise ValueError('Registry already frozen')
    p=spec();old=read(a.controls_registry);root=Path(old['project_root'])
    jobs={j['subject']:j for j in old['jobs'] if j['task']=='emotion'}
    code=dict(old['shared_code']);assets={};subjects={}
    for f in Path(__file__).parent.glob('*.py'):code[str(f.resolve())]=file_sha(f)
    for name in ['deap_protocol_extension.json','deap_protocol_extension.lock.json']:
        f=Path(__file__).with_name(name);code[str(f.resolve())]=file_sha(f)
    for s in p['subjects']:
        j=jobs[s];exp=Path(j['experiment_root']);control=a.controls_root/f'emotion/sub{s:02d}/manifest.json'
        co=read(control)
        if co['status']!='complete' or co['identity']['pilot']:raise ValueError('Historical control incomplete')
        splits={f:str(exp/f'train_manifests/{f}/sub{s:02d}.json') for f in p['families']}
        for path in splits.values():assert_splits(read(path)['folds'])
        sa={path:sha for path,sha in j['assets'].items() if not path.endswith(('.pt','.pkl'))}
        sa[str(control.resolve())]=file_sha(control)
        assets.update({path:sha for path,sha in j['assets'].items() if path.endswith('.pkl')})
        subjects[str(s)]={'evaluation':j['source'],'controls':str(control.resolve()),'splits':splits,'assets':sa}
    for f in (root/'denoisers/noise_source').glob('*.npy'):assets[str(f)]=file_sha(f)
    for path,sha in {**code,**assets,**{k:v for s in subjects.values() for k,v in s['assets'].items()}}.items():
        if file_sha(path)!=sha:raise ValueError('Historical asset changed: '+path)
    r={'protocol_sha256':file_sha(SPEC),'frozen_at':time.time(),'project_root':str(root),'source_root':jobs[p['subjects'][0]]['emotion_source_root'],'checkpoint_root':str(Path(jobs[p['subjects'][0]]['experiment_root'])/'checkpoints'),'noise_root':str(root/'denoisers/noise_source'),'code':code,'assets':assets,'subjects':subjects}
    atomic(a.output,r);print('FROZEN',file_sha(a.output),len(subjects),flush=True)

if __name__=='__main__':main()
