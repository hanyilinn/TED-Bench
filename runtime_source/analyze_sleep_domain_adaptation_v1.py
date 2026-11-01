#!/usr/bin/env python3
"""Apply the frozen person-level validation gate for sleep adaptation v1."""
from __future__ import annotations
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

def holm(ps):
    order=np.argsort(ps); out=np.empty(len(ps)); run=0.0
    for rank,i in enumerate(order):
        run=max(run,(len(ps)-rank)*ps[i]);out[i]=min(1.0,run)
    return out.tolist()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--project',type=Path,required=True);ap.add_argument('--csv',type=Path,required=True)
    ap.add_argument('--analysis-plan',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if a.out.exists(): raise SystemExit('refusing overwrite')
    planbytes=a.analysis_plan.read_bytes();plan=json.loads(planbytes)
    sys.path.insert(0,str(a.project));from tasks.sleep.loader_npz import recording_info
    with a.csv.open(newline='') as f: rows=list(csv.DictReader(f))
    # mean window -> recording, then equal recording -> person
    recg={}
    for r in rows:
        person=recording_info('sleepedf78',r['recording'])['person']
        key=(r['arm'],r['kind'],person,r['recording'])
        recg.setdefault(key,[]).append(r)
    person_rows={}
    for (arm,kind,person,rec),rs in recg.items():
        key=(arm,kind,person); person_rows.setdefault(key,[]).append({
            m:np.mean([float(r[m]) for r in rs]) for m in ('cc','rrmse','snr_in','snr_out','snr_improvement')})
    agg={k:{m:float(np.mean([r[m] for r in vals])) for m in vals[0]} for k,vals in person_rows.items()}
    people=sorted({k[2] for k in agg}); comparisons=plan['comparisons']; results=[]; ps=[]
    rng=np.random.default_rng(plan['bootstrap']['seed']); B=plan['bootstrap']['replicates']
    for comp in comparisons:
        cand,ref=comp['candidate'],comp['reference']
        dcc=np.array([agg[(cand,'identity',p)]['cc']-agg[(ref,'identity',p)]['cc'] for p in people])
        dsnr=np.array([agg[(cand,'recovery',p)]['snr_out']-agg[(ref,'recovery',p)]['snr_out'] for p in people])
        boot=np.mean(dcc[rng.integers(0,len(dcc),size=(B,len(dcc)))],axis=1)
        try: pval=float(wilcoxon(dsnr,alternative='greater').pvalue)
        except ValueError: pval=1.0
        ps.append(pval)
        abs_imp=np.array([agg[(cand,'recovery',p)]['snr_improvement'] for p in people])
        results.append({"candidate":cand,"reference":ref,"n_persons":len(people),
                        "identity_cc_delta_mean":float(dcc.mean()),
                        "identity_cc_delta_ci95_low":float(np.quantile(boot,.025)),
                        "identity_cc_delta_ci95_high":float(np.quantile(boot,.975)),
                        "recovery_snr_out_delta_mean_db":float(dsnr.mean()),
                        "recovery_p_one_sided":pval,
                        "candidate_snr_improvement_median_db":float(np.median(abs_imp))})
    adj=holm(ps);margin=plan['gate']['identity_noninferiority_margin_cc']
    for r,padj in zip(results,adj):
        r['recovery_p_holm']=padj;r['identity_noninferiority_pass']=r['identity_cc_delta_ci95_low']>margin
        r['comparative_recovery_pass']=padj<.05 and r['recovery_snr_out_delta_mean_db']>0
        r['absolute_recovery_positive']=r['candidate_snr_improvement_median_db']>0
        r['downstream_gate_pass']=r['identity_noninferiority_pass'] and r['comparative_recovery_pass']
    payload={"analysis_plan_sha256":hashlib.sha256(planbytes).hexdigest(),"csv_sha256":hashlib.sha256(a.csv.read_bytes()).hexdigest(),"people":people,"results":results}
    a.out.write_text(json.dumps(payload,indent=2)+"\n");print(json.dumps(payload,indent=2))
    return 0
if __name__=='__main__':raise SystemExit(main())
