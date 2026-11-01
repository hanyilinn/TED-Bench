#!/usr/bin/env python3
"""Final v1/v2 baseline table (auto-run after the fixed EEGNet matrix)."""
import json, glob, numpy as np, sys
from collections import defaultdict
sys.path.insert(0, '.')
def ifnet_cs(root):
    per=defaultdict(lambda: defaultdict(list))
    for p in glob.glob(f'{root}/*/*/IFNet/seed_*/manifest.json'):
        d=json.load(open(p))
        if d.get('status')!='complete': continue
        per[d['dependency']['task']][d['dependency']['subject']].append(d['metrics']['balanced_accuracy'])
    return {t:[float(np.mean(v)) for v in sub.values()] for t,sub in per.items()}
def ifnet_zc(root):
    per=defaultdict(lambda: defaultdict(list))
    for p in glob.glob(f'{root}/*/fold_*/IFNet/manifest.json'):
        d=json.load(open(p))
        if d.get('status')!='complete': continue
        per[d['dependency']['task']][d['dependency']['fold']].append(d['metrics']['balanced_accuracy'])
    return {t:[float(np.mean(v)) for v in sub.values()] for t,sub in per.items()}
def eegnet_fast_cs():
    out=defaultdict(list)
    for p in glob.glob('results_eegnet_paper_fast/subject_*_fast.json'):
        d=json.load(open(p))
        if d.get('status')!='complete': continue
        out['mi_bci' if d['subject'].startswith('A') else 'openbmi_mi'].append(d['mean_test_acc'])
    return dict(out)
def eegnet_zc_25():
    out=defaultdict(list)
    for p in glob.glob('results_decoder_v2_eegnet25/*/fold_*/EEGNetRef/manifest.json'):
        d=json.load(open(p))
        if d.get('status')!='complete': continue
        out[d['dependency']['task']].append(d['metrics']['balanced_accuracy'])
    return dict(out)
v1={'mi_bci':{'zc':{'IFNet':0.4512,'EEGNetRef':0.5330},'cs':{'IFNet':0.6357,'EEGNetRef':0.5234}},
    'openbmi_mi':{'zc':{'IFNet':0.7252,'EEGNetRef':0.7683},'cs':{'IFNet':0.6873,'EEGNetRef':0.5588}}}
ifnet_zc_v2=ifnet_zc('results_decoder_v2_bcic'); ifnet_zc_v2.update(ifnet_zc('results_decoder_v2_sm20'))
ifnet_cs_v2=ifnet_cs('results_decoder_v2_bcic'); ifnet_cs_v2.update(ifnet_cs('results_decoder_v2_sm20'))
eeg_fast=eegnet_fast_cs(); eeg_zc25=eegnet_zc_25()
print('=== FINAL baseline table (balanced accuracy, mean over folds/subjects) ===')
print(f"{'paradigm':14s} {'task':12s} {'model':9s} {'v1':>9s} {'v2(paper)':>12s} {'delta':>8s}")
for par in ('zc','cs'):
    for t in ('mi_bci','openbmi_mi'):
        for clf in ('IFNet','EEGNetRef'):
            v1v=v1[t][par][clf]
            if clf=='IFNet':
                vals = ifnet_zc_v2.get(t,[]) if par=='zc' else ifnet_cs_v2.get(t,[])
            else:
                vals = eeg_zc25.get(t,[]) if par=='zc' else eeg_fast.get(t,[])
            if vals:
                m=float(np.mean(vals)); s=float(np.std(vals,ddof=1)) if len(vals)>1 else 0.0
                print(f"{par:14s} {t:12s} {clf:9s} {v1v:9.4f} {m:9.4f}±{s:.4f} {m-v1v:+8.4f}")
            else:
                print(f"{par:14s} {t:12s} {clf:9s} {v1v:9.4f} {'pending':>12s}")
