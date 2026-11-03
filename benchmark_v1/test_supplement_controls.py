import tempfile
import unittest
from pathlib import Path
from benchmark_v1.control_common import atomic, close, fixed_f1, file_sha
from benchmark_v1.effects import effects
from benchmark_v1.freeze import verify
from benchmark_v1.supplement_controls import attach_clean, classical_rows, load_controls


class SupplementTests(unittest.TestCase):
    def test_absent_sleep_stage_keeps_fixed_denominator(self):
        self.assertAlmostEqual(fixed_f1({'f1_class_0':1.,'f1_class_1':1.},5),.4)

    def test_metric_drift_fails(self):
        with self.assertRaises(ValueError):close(.5,.5001,'baseline')

    def test_pilot_cannot_enter_formal_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            atomic(Path(tmp)/'manifest.json',{'task':'emotion','status':'complete','identity':{'pilot':True}})
            with self.assertRaisesRegex(ValueError,'Pilot'):load_controls(tmp,'emotion')

    def test_emotion_controls_are_paired_to_frozen_decoder(self):
        row={'task':'emotion','dataset':'DEAP','paradigm':'subject_dependent_trial_cv','decoder':'TSception','endpoint':'V','protocol':'noise_augmented','interface':'locked_development_alpha','cohort':'historical_task_adapted_three_model_cohort','metric':'macro_f1_fixed2','model':'EEGDnet','unit':'2','split':'2','artifact':'EOG','snr_db':0.,**effects(.8,.4,.5)}
        conditions={f'{a}_{s:.1f}dB':{'noisy':{'V_TS':{'macro_f1':.4}},'WaveletBayes':{'metrics':{'V_TS':{'macro_f1':.45}}}} for a in ['EOG','EMG','ECG','motion'] for s in [-5.,0.,5.]}
        d={'task':'emotion','status':'complete','identity':{'pilot':False,'contract_sha256':verify()},'job':{'subject':2},'clean':{'V_TS':{'macro_f1':.8}},'parity':{k:{'metrics_match':True} for k in conditions},'conditions':conditions,'clean_processed':{'EEGDnet/EOG':{'metrics':{'V_TS':{'macro_f1':.75}}},'WaveletBayes':{'metrics':{'V_TS':{'macro_f1':.7}}}}}
        d['identity']['amendment_sha256']=file_sha(Path(__file__).with_name('amendment_002.json'))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'manifest.json';atomic(path,d)
            rows=attach_clean([row],tmp,'emotion')
            self.assertAlmostEqual(rows[0]['clean_preservation_gain'],-.05)
            result=classical_rows(rows,tmp,'emotion');by_model={r['model']:r for r in result}
            self.assertEqual(by_model['Identity']['plugin_gain'],0.)
            self.assertAlmostEqual(by_model['WaveletBayes']['plugin_gain'],.05)
            self.assertIsNone(by_model['WaveletBayes']['system_gain_vs_frozen'])
            d['conditions']['EOG_0.0dB']['noisy']['V_TS']['macro_f1']=.3;atomic(path,d)
            with self.assertRaisesRegex(ValueError,'parity'):classical_rows(rows,tmp,'emotion')


if __name__=='__main__':unittest.main()
