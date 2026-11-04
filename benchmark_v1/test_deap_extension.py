import unittest
from pathlib import Path
import numpy as np
from benchmark_v1.deap_extension import assignment,assert_splits,digest_seed,spec
from benchmark_v1.queue_deap_extension import training_jobs

class ExtensionTests(unittest.TestCase):
    def folds(self):
        result=[]
        for i in range(5):
            test=list(range(i*8,(i+1)*8));rest=[j for j in range(40) if j not in test]
            result.append({'train_idx':rest[7:],'val_idx':rest[:7],'test_idx':test})
        return result
    def test_reject_trial_leakage(self):
        f=self.folds();assert_splits(f);f[0]['train_idx'].append(f[0]['test_idx'][0])
        with self.assertRaises(ValueError):assert_splits(f)
    def test_reject_duplicate_test_coverage(self):
        f=self.folds();f[1]=f[0]
        with self.assertRaises(ValueError):assert_splits(f)
    def test_corruption_shared_balanced(self):
        x,m=assignment(2,'train');y,n=assignment(2,'train')
        self.assertTrue(np.array_equal(x,y));self.assertTrue(np.array_equal(m,n));self.assertEqual(int(m.sum()),20);self.assertEqual(set(x),set(range(12)))
    def test_partition_assignments_differ(self):
        x,m=assignment(2,'train');y,n=assignment(2,'validation')
        self.assertFalse(np.array_equal(x,y) and np.array_equal(m,n))
    def test_complete_job_matrix_and_separate_pilot(self):
        p=spec();full=training_jobs(p,Path('/run'));pilot=training_jobs(p,Path('/run'),True)
        self.assertEqual(len(full),1440);self.assertEqual(len(pilot),7);self.assertEqual(len(set(j['id'] for j in full)),1440)
        self.assertFalse(set(j['output'] for j in full)&set(j['output'] for j in pilot))
    def test_seed_reproducibility(self):
        self.assertEqual(digest_seed('pair',2,1104),digest_seed('pair',2,1104))
        self.assertNotEqual(digest_seed('pair',2,1104),digest_seed('pair',2,1105))

if __name__=='__main__':unittest.main()
