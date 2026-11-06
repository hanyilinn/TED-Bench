import unittest
from tools.schedule_snr_progressive import cohort,gpu_order,is_cuda_oom,recovery_slot
from benchmark_v1.queue_controls import resource_slot

class ProgressiveTests(unittest.TestCase):
    def test_oom_classification_does_not_retry_parity(self):
        self.assertTrue(is_cuda_oom('torch.OutOfMemoryError: CUDA out of memory.'))
        self.assertFalse(is_cuda_oom('ValueError: MI denoised parity'))
    def test_recovery_reserves_retry_card(self):
        live={'oom':{'gpu':'0','started_at':0}}
        g={i:{'free':9000,'util':0} for i in ['0','1']}
        self.assertEqual(recovery_slot('new',live,g,90000,{'oom':1},1000),'1:0')
        self.assertIsNone(recovery_slot('oom',{'normal':{'gpu':'0','started_at':0}},{'0':g['0']},90000,{'oom':1},1000))
    def test_recovery_two_worker_cap_and_headroom(self):
        live={str(i):{'gpu':'0','started_at':0} for i in range(2)}
        self.assertIsNone(recovery_slot('new',live,{'0':{'free':9000,'util':0}},90000,{},1000))
        self.assertIsNone(recovery_slot('new',{}, {'0':{'free':4999,'util':0}},90000,{},1000))
    def test_independent_pilot_families(self):
        self.assertNotEqual(cohort({'task':'sleep','decoder':'AttnSleep'}),cohort({'task':'sleep','decoder':'DeepSleepNet'}))
        self.assertNotEqual(cohort({'task':'mi','id':'mi/results_mi_v2_artifact_eval/a'}),cohort({'task':'mi','id':'mi/results_mi_v2_artifact_eval_5den/a'}))
    def test_borrowed_workers_count_and_fill_empty_card_first(self):
        active={g+':0':(None,None,None,0) for g in ['0','2','3']}
        gpus={g:{'free':9000,'util':50} for g in ['0','1','2','3']}
        self.assertEqual(resource_slot(gpu_order(active,gpus),active,{g:9000 for g in gpus},90000,3,3000,20000,1000),'1:0')
    def test_all_cards_at_three_refuse_more(self):
        active={f'{g}:{i}':(None,None,None,0) for g in range(4) for i in range(3)}
        gpus={str(g):{'free':9000,'util':50} for g in range(4)}
        self.assertIsNone(resource_slot(gpu_order(active,gpus),active,{g:9000 for g in gpus},90000,3,3000,20000,1000))

if __name__=='__main__':unittest.main()
