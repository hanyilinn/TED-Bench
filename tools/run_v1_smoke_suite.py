"""Run the documented public CLI for all three synthetic task fixtures."""
import argparse,csv,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=ROOT/'outputs/smoke_suite')
out=parser.parse_args().output.resolve()
reports=[]
for task in ['mi','sleep','emotion']:
 raw=out/f'smoke_raw_{task}.npz';prepared=out/f'smoke_prepared_{task}.npz';result=out/f'isolated_smoke_{task}'
 for args in [['synthetic','--task',task,'--output',str(raw)],['prepare','--input',str(raw),'--output',str(prepared)],['smoke','--data',str(prepared),'--output',str(result)]]:
  subprocess.run([sys.executable,'-m','benchmark_v1']+args,cwd=ROOT,check=True)
 with (result/'standard_results.csv').open(newline='',encoding='utf-8') as handle:
  cells=list(csv.DictReader(handle))
 keys={(r['model'],r['protocol'],r['artifact'],r['snr_db']) for r in cells}
 if len(cells)!=72 or len(keys)!=72:raise ValueError('Incomplete or duplicate smoke cells: '+task)
 if any(r['synthetic']!='True' for r in cells):raise ValueError('Smoke evidence lacks synthetic marker')
 with (result/'signal_results.csv').open(newline='',encoding='utf-8') as handle:
  signal_cells=list(csv.DictReader(handle))
 if len(signal_cells)!=24:raise ValueError('Incomplete signal table: '+task)
 reports.append(json.loads((result/'run.json').read_text()))
import numpy,pywt
evidence={'python':sys.executable,'python_prefix':sys.prefix,'python_base_prefix':sys.base_prefix,'numpy':numpy.__version__,'PyWavelets':pywt.__version__,'reports':reports,'scope':'synthetic CPU integration only; environment identity recorded, creation history not inferred'}
(out/'isolated_smoke_suite.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence,indent=2))
