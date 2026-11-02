"""Run the documented prepare/evaluate path for all three synthetic task fixtures."""
import json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/'audit/2026-11-02'
reports=[]
for task in ['mi','sleep','emotion']:
 raw=out/f'smoke_raw_{task}.npz';prepared=out/f'smoke_prepared_{task}.npz';result=out/f'isolated_smoke_{task}'
 for args in [['synthetic','--task',task,'--output',str(raw)],['prepare','--input',str(raw),'--output',str(prepared)],['run','--data',str(prepared),'--output',str(result)]]:
  subprocess.run([sys.executable,'-m','benchmark_v1.quickstart']+args,cwd=ROOT,check=True,capture_output=True)
 reports.append(json.loads((result/'run.json').read_text()))
import numpy,pywt
evidence={'python':sys.executable,'numpy':numpy.__version__,'PyWavelets':pywt.__version__,'reports':reports,'scope':'fresh local venv; synthetic CPU integration only'}
(out/'isolated_smoke_suite.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence,indent=2))
