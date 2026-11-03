"""Freeze supplemental replay jobs and current input assets before running them."""
import argparse
from pathlib import Path
import sys
from benchmark_v1.control_common import read, file_sha, atomic
from benchmark_v1.freeze import verify


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project-root',type=Path,required=True)
    p.add_argument('--emotion-source-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.project_root.resolve();er=a.emotion_source_root.resolve()
    if a.output.exists():raise FileExistsError('Do not overwrite a frozen asset registry')
    sys.path.insert(0,str(root))
    from denoisers.inference import _get_checkpoint_path
    rule=read(Path(__file__).with_name('amendment_002.json'))
    shared={}
    for pattern in ['utils/*.py','classifiers/**/*.py','denoisers/models/*.py','denoisers/inference*.py','evaluation/*.py','tasks/sleep/*.py']:
        shared.update({str(f):file_sha(f) for f in root.glob(pattern)})
    for rel in ['run_sleep_artifact_eval.py','run_sleep_attnsleep_residual_grid_v1.py','prepare_sleep_cache_v1.py',
                'experiments/deepsleepnet_full_grid_v1/run_sleep_deepsleepnet_residual_grid_v1.py',
                'experiments/emotion_deap_v1_20260926/code/run_emotion_deap_v1.py',
                'experiments/emotion_deap_v2_deepconv_mix_20260926/code/run_emotion_deap_v2_deepconv_mix.py',
                'experiments/emotion_deap_v2_method_gate_20260926/code/run_emotion_deap_v2_method_gate.py']:
        shared[str(root/rel)]=file_sha(root/rel)
    for name in ['networks.py','baselines.py']:shared[str(er/name)]=file_sha(er/name)
    jobs=[];weight_assets={}
    for den in read(Path(__file__).with_name('contract.json'))['primary_models']:
        for noise in ['EOG','EMG','ECG','motion']:
            paths=_get_checkpoint_path(den,noise)
            for path in paths if isinstance(paths,tuple) else [paths]:weight_assets[str(path)]=file_sha(path)
    for decoder,rel in [('AttnSleep','results_sleep_attnsleep_residual_v2'),('DeepSleepNet','experiments/deepsleepnet_full_grid_v1/outputs')]:
        paths=sorted((root/rel).glob('*/*/*/manifest.json'))
        if len(paths)!=191:raise ValueError('Expected all 191 sleep splits')
        for path in paths:
            d=read(path);i=d['identity']
            if d['status']!='complete' or len(d['conditions'])!=12:raise ValueError('Incomplete sleep source')
            if i['alpha']!=rule['sleep']['residual_alpha'][decoder]:raise ValueError('Unexpected interface alpha')
            assets={str(path):file_sha(path),str(root/d['source_manifest']):file_sha(root/d['source_manifest']),**weight_assets}
            for rec in d['checkpoints'].values():
                cp=root/rec['path']
                if not cp.is_file():raise FileNotFoundError(cp)
                # Historical digest already fixes the required bytes. The worker
                # verifies it before loading, avoiding a duplicate global read.
                assets[str(cp)]=rec['sha256']
            jobs.append({'id':f"sleep/{decoder}/{i['dataset']}/{i['paradigm']}/{i['split']}",'task':'sleep','decoder':decoder,'source':str(path),'dataset':i['dataset'],'paradigm':i['paradigm'],'split':i['split'],'assets':assets})
    exp=root/'experiments/emotion_deap_v3_confirmation_20260926'
    # EEGIFNet also has unused combined training snapshots. Freeze the exact
    # INet/MNet files consumed by inference, not every file in the directory.
    ft_paths=[exp/'checkpoints/final12'/f'{noise}_{name}_finetuned.pkl'
              for noise in ['EOG','EMG','ECG','motion']
              for name in ['EEGDnet','SimpleCNN','INet','MNet']]
    ft={str(f):file_sha(f) for f in ft_paths}
    for subject in rule['emotion']['subjects']:
        path=exp/f'eval_manifests/sub{subject:02d}.json';d=read(path)
        if d['status']!='complete' or len(d['cells'])!=36:raise ValueError('Incomplete DEAP source')
        assets={str(path):file_sha(path),**ft}
        for endpoint in ['V','A']:
            f=er/f'data_raw_DEAP_{endpoint}/sub{subject}.hdf';assets[str(f)]=file_sha(f)
        for family in rule['emotion']['families']:
            mf=exp/f'train_manifests/{family}/sub{subject:02d}.json';m=read(mf)
            if m['status']!='complete' or len(m['folds'])!=5:raise ValueError('Incomplete decoder bundle')
            assets[str(mf)]=file_sha(mf)
            for fold in range(5):
                cp=exp/f'models/{family}/sub{subject:02d}/fold{fold}.pt';assets[str(cp)]=file_sha(cp)
        jobs.append({'id':f'emotion/sub{subject:02d}','task':'emotion','subject':subject,'source':str(path),'experiment_root':str(exp),'emotion_source_root':str(er),'assets':assets})
    atomic(a.output,{'contract_sha256':verify(),'amendment_sha256':file_sha(Path(__file__).with_name('amendment_002.json')),'project_root':str(root),'shared_code':shared,'jobs':jobs})
    print('FROZEN',len(jobs),'jobs',file_sha(a.output),flush=True)


if __name__=='__main__':main()
