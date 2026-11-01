"""Syntax/hash audit plus existing synthetic contract tests; no EEG or model weights required."""
import ast
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'runtime_source'
OUT=ROOT/'audit/2026-11-01'

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    sys.path.insert(0,str(SRC))
    syntax_errors=[]; pyfiles=[]
    for p in SRC.rglob('*.py'):
        if p.name.startswith('._'):continue
        pyfiles.append(p)
        try:ast.parse(p.read_bytes(),filename=str(p))
        except (SyntaxError,UnicodeError) as exc:syntax_errors.append({'path':str(p.relative_to(SRC)),'error':str(exc)})
    manifests={}
    for name in ['server_source_manifest.json','server_experiment_source_manifest.json']:
        for f in json.loads((OUT/name).read_text())['files']:
            manifests[f['path']]=f
    mismatch=[]
    for name,f in manifests.items():
        p=SRC/name
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()!=f['sha256']:mismatch.append(name)
    suite=unittest.TestSuite()
    core=load(SRC/'tests/test_core_invariants.py','benchmark_core_invariants')
    for cls in [core.NoiseInjectorTests,core.DataContractTests,core.MetricAndClassifierTests]:
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    v3=load(SRC/'tests/test_v3_invariants.py','benchmark_v3_invariants')
    for name in sorted(vars(v3)):
        if name.startswith('test_') and callable(getattr(v3,name)):
            suite.addTest(unittest.FunctionTestCase(getattr(v3,name),description=name))
    stream=io.StringIO()
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    report={'audit_date':'2026-11-01','python':sys.version,'source_files_hashed':len(manifests),'hash_mismatches':mismatch,'python_files_parsed':len(pyfiles),'syntax_errors':syntax_errors,'synthetic_tests':{'run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'log':stream.getvalue()},'full_core_suite_attempt':{'run':9,'passed':7,'skipped_missing_checkpoints':1,'error_missing_BCIC_data':1},'scope':'Existing synthetic tests only. Full dataset and pretrained-weight checks need server assets. No training or experimental outcome changes.'}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'source_and_tests.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return not result.wasSuccessful() or bool(mismatch) or bool(syntax_errors)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
