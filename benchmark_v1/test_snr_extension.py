import json,tempfile,unittest
from pathlib import Path
from benchmark_v1.control_common import atomic,file_sha
from benchmark_v1.snr_common import spec,cache_path,retire_cache
from benchmark_v1.queue_snr import completion_evidence,authorized_start
from benchmark_v1.report_snr import validate_job

class SNRTests(unittest.TestCase):
    def test_authorized_start_requires_registry_bound_instruction(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);registry=p/'registry.json';atomic(registry,{'jobs':[]});auth=p/'authorization.json'
            self.assertFalse(authorized_start(None,registry))
            atomic(auth,{'action':'start_without_external_gate','registry_sha256':'wrong','user_instruction':'Start now'})
            with self.assertRaises(ValueError):authorized_start(auth,registry)
            atomic(auth,{'action':'start_without_external_gate','registry_sha256':file_sha(registry),'user_instruction':'Start now'})
            self.assertTrue(authorized_start(auth,registry))
    def test_disjoint_grid(self):
        p=spec();self.assertEqual(p['reuse_snr_db'],[-5,0]);self.assertEqual(len(p['new_snr_db']),8);self.assertEqual(sorted(p['reuse_snr_db']+p['new_snr_db']),list(range(-7,3)))
    def test_idle_or_failed_is_not_success(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertFalse(completion_evidence(p)[0])
            atomic(p/'execution_complete.json',{'terminal_audit_sha256':'wrong'});atomic(p/'terminal_audit.json',{'integrity_passed':True});self.assertFalse(completion_evidence(p)[0])
            atomic(p/'execution_complete.json',{'terminal_audit_sha256':file_sha(p/'terminal_audit.json')});self.assertTrue(completion_evidence(p)[0])
            atomic(p/'execution_failed.json',{});self.assertFalse(completion_evidence(p)[0])
    def test_cache_cleanup_cannot_escape_or_remove_changed_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'dedicated';p.mkdir()
            with self.assertRaises(ValueError):cache_path(p,'../weights')
            f=cache_path(p,'test/Identity/x');f.parent.mkdir(parents=True);f.write_bytes(b'cache')
            with self.assertRaises(ValueError):retire_cache(p,{'test/Identity/x':'wrong'})
            self.assertTrue(f.exists());receipt=retire_cache(p,{'test/Identity/x':file_sha(f)});self.assertEqual(receipt[0]['bytes'],5);self.assertFalse(f.exists())
    def test_complete_label_does_not_hide_missing_cells(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'manifest.json';atomic(p,{'status':'complete','identity':{'job_id':'mi/x','registry_sha256':'x'},'conditions':{}})
            with self.assertRaises(ValueError):validate_job({'id':'mi/x','task':'mi'},p,'x')

if __name__=='__main__':unittest.main()
