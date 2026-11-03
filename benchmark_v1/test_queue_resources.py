import unittest
from benchmark_v1.queue_controls import resource_slot

class ResourceAdmissionTests(unittest.TestCase):
    def choose(self,active=None,free=None,ram=90000,limit=3):
        return resource_slot(['0','1'],active or {},free or {'0':9000,'1':9000},ram,limit,3000,20000,1000)
    def test_reserves_host_memory(self):
        self.assertIsNone(self.choose(ram=19000))
    def test_startup_moves_to_other_card(self):
        self.assertEqual(self.choose({'0:0':(None,None,None,990)}),'1:0')
    def test_startup_memory_reservation(self):
        self.assertEqual(self.choose({'0:0':(None,None,None,950)},free={'0':5500,'1':9000}),'1:0')
    def test_capacity_and_live_reduction(self):
        active={f'0:{i}':(None,None,None,0) for i in range(3)}
        self.assertEqual(self.choose(active),'1:0')
        self.assertEqual(self.choose(active,limit=1),'1:0')
    def test_reuses_empty_slot(self):
        self.assertEqual(self.choose({'0:1':(None,None,None,0)}),'0:0')
    def test_low_gpu_memory(self):
        self.assertIsNone(self.choose(free={'0':2999,'1':2999}))

if __name__=='__main__':unittest.main()
