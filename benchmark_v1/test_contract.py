"""Scientific-contract regression tests; no experimental data required."""
import copy,json,tempfile,unittest
from pathlib import Path
import numpy as np
from benchmark_v1.effects import effects
from benchmark_v1.classical import wavelet_bayes
from benchmark_v1.freeze import verify
from benchmark_v1.quickstart import validate,synthetic,corrupt
from benchmark_v1.report import summarize

class ContractTests(unittest.TestCase):
    def test_system_and_plugin_are_distinct(self):
        r=effects(.8,.5,.6,.3,.75)
        self.assertAlmostEqual(r['plugin_gain'],.1);self.assertAlmostEqual(r['system_gain_vs_frozen'],.3);self.assertAlmostEqual(r['clean_preservation_gain'],-.05)
    def test_missing_anchor_never_becomes_frozen_anchor(self):
        r=effects(.8,None,.6,.3)
        self.assertIsNone(r['plugin_gain']);self.assertIsNone(r['corruption_loss']);self.assertAlmostEqual(r['system_gain_vs_frozen'],.3)
    def test_loss_ratio_not_defined_without_meaningful_loss(self):
        self.assertIsNone(effects(.5,.6,.7)['recovery_fraction'])
        self.assertIsNone(effects(.501,.5,.6)['recovery_fraction'])
    def test_nonfinite_score_rejected(self):
        with self.assertRaises(ValueError):effects(.5,.4,float('nan'))
    def test_frozen_rules_digest(self):self.assertEqual(len(verify()),64)
    def test_wavelet_preserves_constant_and_length(self):
        x=np.full((3,2,513),2.5,dtype=np.float32);y=wavelet_bayes(x)
        self.assertEqual(x.shape,y.shape);np.testing.assert_allclose(x,y,atol=1e-6)
    def test_vectorized_wavelet_matches_scalar_operator(self):
        import pywt
        x=np.random.default_rng(1).normal(size=(9,3,513)).astype(np.float32)
        expected=[]
        for trace in x.reshape(-1,513):
            c=pywt.wavedec(trace.astype(np.float64),'db1',mode='symmetric');sigma=np.median(np.abs(c[-1]))/.6744897501960817;d=[c[0]]
            for detail in c[1:]:
                var=max(float(np.mean(detail**2))-sigma*sigma,0)
                d.append(np.zeros_like(detail) if var<=0 else pywt.threshold(detail,sigma*sigma/np.sqrt(var),mode='soft'))
            expected.append(pywt.waverec(d,'db1',mode='symmetric')[:513])
        np.testing.assert_allclose(wavelet_bayes(x),np.array(expected).reshape(x.shape),rtol=1e-6,atol=1e-7)
    def test_train_test_group_leakage_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'x.npz';synthetic(path,'mi')
            with np.load(path) as f:d={k:f[k] for k in f.files}
            d['group_test'][0]=d['group_train'][0]
            with self.assertRaises(ValueError):validate(d)
    def test_paired_snr_uses_same_artifact_instance(self):
        x=np.ones((3,2,512),dtype=np.float32)
        a=corrupt(x,128,'EMG',0,14)-x;b=corrupt(x,128,'EMG',-5,14)-x
        np.testing.assert_allclose(b,a*10**.25,atol=1e-6)
        self.assertAlmostEqual(float(np.mean(a*a)),1.,places=6)
    def test_missing_model_blocks_ranking(self):
        contract=json.loads(Path(__file__).with_name('contract.json').read_text())
        row={'task':'mi','dataset':'mi_bci','paradigm':'cross_session','decoder':'EEGNetRef','endpoint':'MI','protocol':'frozen_clean','interface':'native','cohort':'historical_generic','metric':'balanced_accuracy','model':'EEGDnet','unit':'A01','split':'A01','artifact':'EOG','snr_db':0.,**effects(.8,.4,.5)}
        summary,coverage,_=summarize([row],contract)
        self.assertEqual(summary,[]);self.assertEqual(coverage[0]['status'],'blocked')
    def test_cross_root_merge_rejects_changed_corruption_or_baseline(self):
        import importlib.util
        path=Path(__file__).resolve().parents[1]/'runtime_source/analysis_mi_v2_artifact_eval/analyze_mi_v2_artifact_eval.py'
        spec=importlib.util.spec_from_file_location('legacy_mi_merge',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        d={'split_meta':{'fold_seed':42},'window':[.5,3.5],'clean':{'decoder':{'frozen_clean':{'balanced_accuracy':.8},'noise_augmented':{'balanced_accuracy':.7}}},'conditions':{ck:{'noisy_sha256':'same','spatial_mixing_sha256':'spatial','noisy':{'decoder':{'balanced_accuracy':.4}}} for ck in m.CONDITION_KEYS}}
        changed=copy.deepcopy(d);changed['conditions'][m.CONDITION_KEYS[0]]['noisy_sha256']='different'
        self.assertNotEqual(m._pairing_signature(d),m._pairing_signature(changed))
        changed=copy.deepcopy(d);changed['clean']['decoder']['frozen_clean']['balanced_accuracy']=.9
        self.assertNotEqual(m._pairing_signature(d),m._pairing_signature(changed))
        # Exercise the merge itself: matching roots union models, mismatches fail.
        d['status']='complete'
        for condition in d['conditions'].values():
            condition['denoisers']={'first':{'classifiers':{'decoder':{'frozen_clean':{'balanced_accuracy':.5}}}}}
        second=copy.deepcopy(d)
        for condition in second['conditions'].values():
            condition['denoisers']['second']=condition['denoisers'].pop('first')
        with tempfile.TemporaryDirectory() as tmp:
            m.RESULTS_ROOTS=[Path(tmp)/'one',Path(tmp)/'two'];m.EXPECTED_SPLITS={('task','paradigm'):['split']}
            paths=[root/'task/paradigm/split/manifest.json' for root in m.RESULTS_ROOTS]
            for path,manifest in zip(paths,[d,second]):
                path.parent.mkdir(parents=True);path.write_text(json.dumps(manifest))
            pool,_=m._load_splits()
            self.assertEqual(set(pool[('task','paradigm','split')]['denoised'][m.CONDITION_KEYS[0]]),{'first','second'})
            second['conditions'][m.CONDITION_KEYS[0]]['noisy_sha256']='changed'
            paths[1].write_text(json.dumps(second))
            with self.assertRaisesRegex(ValueError,'non-paired'):
                m._load_splits()

if __name__=='__main__':unittest.main()
