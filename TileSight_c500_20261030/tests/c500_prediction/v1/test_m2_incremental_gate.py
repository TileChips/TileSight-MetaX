"""Incremental receipts bind current checks, not a renamed old whole-suite pass."""
import tempfile,json,hashlib,unittest
from pathlib import Path
from tilesight.c500_prediction.unified_workflow.validation_gate import validate_incremental
class IncrementalGateTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory(dir='/tmp');self.addCleanup(d.cleanup);self.root=Path(d.name);self.rev='a'*64;self.tests=self.root/'test.py';self.tests.write_text('contract fixture source\n');h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();self.h=h
        self.base=self.root/'baseline.json';self.base.write_text(json.dumps({'status':'pass','source_revision':'b'*64,'tests_run':480,'official_probes':[1]*7,'guard':{'x':[]}}));self.directed=self.root/'directed.json';self.directed.write_text(json.dumps({'status':'pass','source_revision':self.rev,'tests_run':1,'failures':0,'errors':0,'guards':{'x':[]},'records':[{'test':'actual.required','status':'pass'}],'test_source_hashes':{'test.py':h(self.tests)}}));self.t={'schema':'ts-c500.incremental-cpu-validation/1','status':'pass','source_revision':self.rev,'inherited_baseline':{'path':str(self.base),'sha256':h(self.base),'source_revision':'b'*64},'directed_validation':{'path':str(self.directed),'sha256':h(self.directed)},'required_tests':['actual.required'],'tests_run':1,'official_probes':[1]*7,'affected_scope':['new contract'],'change_basis':'registered disjoint family extension, inherited baseline remains old version','project_root':str(self.root),'source_files':{'test.py':h(self.tests)}}
    def test_explicit_old_baseline_and_actual_current_run(self):self.assertEqual(validate_incremental(self.t,self.rev)['tests_run'],1)
    def test_stale_current_revision_rejected(self):
        with self.assertRaises(ValueError):validate_incremental(self.t,'c'*64)
    def test_changed_baseline_receipt_rejected(self):
        self.base.write_text('{}')
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
    def test_changed_directed_receipt_rejected(self):
        self.directed.write_text('{}')
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
    def test_unrun_required_check_rejected(self):
        self.t['required_tests']=['not.actually.run']
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
    def test_changed_source_rejected(self):
        self.tests.write_text('changed')
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
    def test_no_relabelling480_as_directed_count(self):
        self.t['tests_run']=480
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
    def test_missing_scope_rejected(self):
        self.t['affected_scope']=[]
        with self.assertRaises(ValueError):validate_incremental(self.t,self.rev)
