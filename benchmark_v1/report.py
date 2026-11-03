"""Paired, complete-cohort descriptive ranking with explicit missing controls."""
from collections import defaultdict
import argparse,csv,json
from pathlib import Path
import numpy as np
from benchmark_v1.freeze import verify
from benchmark_v1.adapters import mi_rows,sleep_rows,emotion_rows,file_hash

STRATA=['task','dataset','paradigm','decoder','endpoint','protocol','interface','cohort','metric']
MEASURES=['clean_score','noisy_score','system_score','corruption_loss','plugin_gain','system_gain_vs_frozen','clean_preservation_gain','remaining_gap']

def summarize(rows,contract):
    grouped=defaultdict(list)
    for r in rows:grouped[tuple(r[k] for k in STRATA)].append(r)
    summary=[]; coverage=[]; units=[]
    for sk,rs in sorted(grouped.items()):
        meta=dict(zip(STRATA,sk)); suite=next((s for s in contract['formal_retrospective_suites'] if s['task']==meta['task'] and s['dataset']==meta['dataset'] and s['split']==meta['paradigm']),None)
        if suite is None:raise ValueError('Unregistered ranking stratum: '+str(sk))
        if meta['protocol'] not in suite['protocols']:raise ValueError('Unregistered protocol for this cohort')
        if 'decoders' in suite and meta['decoder'] not in suite['decoders']:raise ValueError('Unregistered decoder')
        if meta['task']=='emotion' and (meta['endpoint'],meta['decoder']) not in [('V','TSception'),('A','TSception'),('V','DeepConvNet'),('A','DeepConvNet')]:raise ValueError('Unregistered emotion family')
        expected=contract['primary_models'] if suite['models']=='primary_models' else suite['models']
        if set(r['model'] for r in rs)-set(expected):raise ValueError('Unregistered model; use a separately versioned extension cohort')
        errors=[]; per_model={}; model_units={}; expected_conditions={(a,float(s)) for a in contract['artifacts'] for s in contract['snr_db']}
        for model in expected:
            mr=[r for r in rs if r['model']==model]; by_split=defaultdict(list)
            for r in mr:by_split[(r['unit'],r['split'])].append(r)
            if len(by_split)!=suite.get('splits',suite['units']):errors.append(model+': split count mismatch')
            for (unit,split),values in by_split.items():
                cs=[(r['artifact'],r['snr_db']) for r in values]
                if len(cs)!=len(set(cs)) or set(cs)!=expected_conditions:errors.append(model+': condition mismatch '+str(split))
            by_unit=defaultdict(list)
            for (unit,split),values in by_split.items():
                # Do not silently average a subset of measured anchors.
                means={k:float(np.mean([r[k] for r in values])) if all(r[k] is not None for r in values) else None for k in MEASURES}
                by_unit[unit].append(means)
            if len(by_unit)!=suite['units']:errors.append(model+': independent unit count mismatch')
            model_units[model]={}
            for unit,values in sorted(by_unit.items()):
                if meta['task']=='sleep' and meta['paradigm']=='cross_night' and len(values)!=2:errors.append(model+': unpaired night directions')
                ur={**meta,'model':model,'unit':unit,**{k:float(np.mean([r[k] for r in values])) if all(r[k] is not None for r in values) else None for k in MEASURES}}
                model_units[model][unit]=ur
            per_model[model]=set((r['unit'],r['split'],r['artifact'],r['snr_db']) for r in mr)
        if any(per_model[m]!=per_model[expected[0]] for m in expected):errors.append('Models do not share identical evaluation units and conditions')
        coverage.append({**meta,'status':'blocked' if errors else 'complete','errors':sorted(set(errors)),'missing_plugin_anchor_cells':sum(r['plugin_gain'] is None for r in rs),'missing_clean_preservation_cells':sum(r['clean_preservation_gain'] is None for r in rs)})
        if errors:continue
        unit_names=sorted(model_units[expected[0]])
        draws=np.random.default_rng(contract['ranking']['bootstrap']['seed']).integers(0,len(unit_names),size=(contract['ranking']['bootstrap']['resamples'],len(unit_names)))
        group_summary=[]
        for model in expected:
            urs=[model_units[model][u] for u in unit_names]; units.extend(urs)
            result={**meta,'model':model,'n_units':len(urs),'ranking_scope':'historical_checkpoint_pipeline_descriptive'}
            for measure in MEASURES:
                vals=[r[measure] for r in urs]
                if any(v is None for v in vals):
                    result[measure]=result[measure+'_ci_low']=result[measure+'_ci_high']=None
                else:
                    v=np.asarray(vals); lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
                    result.update({measure:float(v.mean()),measure+'_ci_low':float(lo),measure+'_ci_high':float(hi)})
            gains=[r['plugin_gain'] for r in urs]
            result['negative_gain_unit_fraction']=None if any(v is None for v in gains) else float(np.mean(np.asarray(gains)<0))
            group_summary.append(result)
        for r in group_summary:
            r['rank_system_score']=1+sum(v['system_score']>r['system_score']+1e-12 for v in group_summary)
        summary.extend(sorted(group_summary,key=lambda r:r['rank_system_score']))
    return summary,coverage,units

def write_csv(path,rows):
    if not rows:
        Path(path).write_text('',encoding='utf-8')
        return
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mi',type=Path);p.add_argument('--sleep',type=Path);p.add_argument('--emotion',type=Path);p.add_argument('--mi-controls',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sleep-controls',type=Path);p.add_argument('--emotion-controls',type=Path)
    a=p.parse_args();sha=verify();contract=json.loads(Path(__file__).with_name('contract.json').read_text())
    rows=[];sources={};registry=json.loads(Path(__file__).with_name('historical_sources.json').read_text())['sources']
    for name,adapter in [('mi',mi_rows),('sleep',sleep_rows),('emotion',emotion_rows)]:
        path=getattr(a,name)
        if path:
            input_hash=file_hash(path)
            if input_hash!=registry[name]['sha256']:raise ValueError('Historical source bytes changed; use a separately versioned source registry: '+name)
            new_rows=adapter(path,a.mi_controls) if name=='mi' else adapter(path)
            if name!='mi' and getattr(a,name+'_controls'):
                from benchmark_v1.supplement_controls import attach_clean
                new_rows=attach_clean(new_rows,getattr(a,name+'_controls'),name)
            rows.extend(new_rows);sources[str(path)]=input_hash
    if not rows:raise ValueError('At least one source CSV is required')
    summary,coverage,units=summarize(rows,contract)
    a.output.mkdir(parents=True,exist_ok=True)
    write_csv(a.output/'standard_cells.csv',rows);write_csv(a.output/'standard_results.csv',summary);write_csv(a.output/'independent_units.csv',units)
    all_tasks={r['task'] for r in rows}
    amendment_path=Path(__file__).with_name('amendment_001.json');amendment=json.loads(amendment_path.read_text())
    if amendment['base_contract_sha256']!=sha:raise ValueError('Amendment base contract mismatch')
    missing_strata={t:amendment['historical_profiles']['expected_strata'][t]-sum(c['task']==t for c in coverage) for t in all_tasks}
    overall={'contract_sha256':sha,'amendment_sha256':file_hash(amendment_path),'sources':sources,'cells':len(rows),'strata':len(coverage),'ranked_strata':sum(c['status']=='complete' for c in coverage),'tasks_present':sorted(all_tasks),'missing_tasks':sorted({'mi','sleep','emotion'}-all_tasks),'missing_strata_by_task':missing_strata,'coverage':coverage,'limitations':['descriptive ranks of historical pipelines, not equal-pretraining architecture superiority','missing control anchors remain blank','no new confirmatory significance claim on reused historical test data']}
    (a.output/'coverage.json').write_text(json.dumps(overall,indent=2),encoding='utf-8')
    if a.mi_controls and a.mi:
        from benchmark_v1.controls import mi_classical_rows,control_contract
        cr=mi_classical_rows(rows,a.mi_controls);cs,cc,cu=summarize(cr,control_contract(contract))
        write_csv(a.output/'mi_classical_cells.csv',cr);write_csv(a.output/'mi_classical_results.csv',cs)
        (a.output/'mi_classical_coverage.json').write_text(json.dumps({'scope':'separate P1/P2 control extension; no P3 classical training claimed','coverage':cc,'ranked_strata':len([c for c in cc if c['status']=='complete'])},indent=2))
    for task in ['sleep','emotion']:
        controls=getattr(a,task+'_controls')
        if controls and getattr(a,task):
            from benchmark_v1.supplement_controls import classical_rows,classical_contract
            cr=classical_rows(rows,controls,task);cs,cc,cu=summarize(cr,classical_contract(contract,task))
            write_csv(a.output/(task+'_classical_cells.csv'),cr);write_csv(a.output/(task+'_classical_results.csv'),cs)
            (a.output/(task+'_classical_coverage.json')).write_text(json.dumps({'scope':'fixed classical controls under existing decoders; no new training','coverage':cc,'ranked_strata':sum(c['status']=='complete' for c in cc)},indent=2))
    lines=['# Benchmark v1 standard report','','Historical retrospective checkpoint/pipeline ranking. All effects are scores on a 0–1 scale; multiply by 100 for percentage points. No global cross-task ranking.','','| Task | Dataset / split | Decoder / endpoint | Protocol / interface | Model | Rank | System score | Loss | Plug-in gain | System gain vs FC |','|---|---|---|---|---|---:|---:|---:|---:|---:|']
    fmt=lambda v:'missing' if v is None else f'{v:.4f}'
    for r in summary:
        lines.append('| '+' | '.join([r['task'],r['dataset']+'/'+r['paradigm'],r['decoder']+'/'+r['endpoint'],r['protocol']+'/'+r['interface'],r['model'],str(r['rank_system_score'])]+[fmt(r[k]) for k in ['system_score','corruption_loss','plugin_gain','system_gain_vs_frozen']])+' |')
    lines+=['','Confidence intervals, clean-preservation controls and failure coverage are in the CSV/JSON files. Blank anchors are unavailable, never zero. DEAP includes every frozen family regardless of its historical success gate.']
    (a.output/'README.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in overall.items() if k not in ['coverage','sources']},indent=2))
    if any(c['status']=='blocked' for c in coverage) or any(missing_strata.values()):raise SystemExit(2)
if __name__=='__main__':main()
