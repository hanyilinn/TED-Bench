"""CPU-only complete historical adapter/aggregation acceptance. No new scores."""
import argparse,copy,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from benchmark_v1.control_common import read,atomic,file_sha
from benchmark_v1.snr_common import spec,verify_files
from benchmark_v1.report_snr import rows_neural,rows_deap,deduplicate
from benchmark_v1.report import STRATA,MEASURES,summarize

def main():
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r=read(a.registry)
    verify_files(r['code']);verify_files(r['assets']);rows=[];deap=[]
    for j in r['jobs']:
        if j['task']!='emotion':rows.extend(rows_neural(j,{'conditions':{}})[0])
        else:
            references={f"{v['family']}/seed{v['seed']}/{v['arm']}":{'manifest':v['manifest']} for v in j['models']}
            deap.extend(rows_deap(j,{'models':references},snrs=spec()['reuse_snr_db']))
    groups=defaultdict(list)
    for v in deap:groups[tuple(v[k] for k in STRATA+['unit','split','artifact','snr_db','model'])].append(v)
    for values in groups.values():
        if sorted(v['seed'] for v in values)!=[1104,1105,1106]:raise ValueError('Missing paired seed')
        v=dict(values[0]);v.pop('seed')
        for key in MEASURES+['recovery_fraction']:v[key]=float(np.mean([x[key] for x in values])) if all(x[key] is not None for x in values) else None
        rows.append(v)
    rows=deduplicate(rows);coverage=[]
    for task in ['mi','sleep','emotion']:
        for protocol in ['frozen_clean','noise_augmented','denoiser_aware']:
            c=copy.deepcopy(read(Path(__file__).with_name('contract.json')));c['snr_db']=spec()['reuse_snr_db']
            models=['EEGDnet','EEGIFNet','SimpleCNN'] if task=='emotion' else c['primary_models']
            if task=='emotion' or protocol!='denoiser_aware':models=models+['WaveletBayes']
            if protocol!='denoiser_aware':models=models+['Identity']
            for suite in c['formal_retrospective_suites']:
                if suite['task']==task:suite['models']=models;suite['protocols']=['frozen_clean','noise_augmented','denoiser_aware']
            _,co,_=summarize([v for v in rows if v['task']==task and v['protocol']==protocol],c);coverage.extend(co)
    if len(coverage)!=72 or any(v['status']!='complete' for v in coverage):raise ValueError('Historical aggregation coverage failed: '+str(coverage))
    atomic(a.output,{'status':'passed','registry_sha256':file_sha(a.registry),'time':time.time(),'cpu_only':True,'new_snr_inference_performed':False,'jobs':len(r['jobs']),'historical_reuse_cells':len(rows),'deap_seed_cells':len(deap),'coverage':coverage})
    print('CPU_PREFLIGHT_PASSED',len(rows),'cells',len(coverage),'strata',flush=True)

if __name__=='__main__':main()
