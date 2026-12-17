import unittest,copy,tempfile,subprocess,sys,os,json,types,io
from pathlib import Path
from .common import *
from .case import validate_input,assert_configuration
class Tests(unittest.TestCase):
 def fixture(self):
  snap={'name':'p','launches':[{'name':'core','work_axes':[{'name':'bx','extent':100}]}]};analysis={'diagnostics':{'unsupported':[]},'program':{'total_s':.0002,'inter_launch_gap_s':0},'launches':[['core',{'name':'core','kernel_body_s':.0002,'total_s':.0002,'launch_overhead_s':0,'host_dispatch_s':0,'physical_ctas':100,'waves':5,'residency':1,'residency_source':'auto1'}]]};return snap,analysis
 def test_exact18(self):self.assertEqual(len(APPROVED),18);self.assertEqual(len(set(APPROVED)),18)
 def test_approved_sources(self):
  for c,s in APPROVED:self.assertTrue(authorize(c,s))
 def test_ReLU_rejected_even_with_Program(self):
  with tempfile.TemporaryDirectory() as tmp:
   (Path(tmp)/'Program.snapshot.json').write_text('{}')
   with self.assertRaises(ValueError):authorize('034_relu_s1_d1',A)
 def test_broadcast_rejected(self):
  with self.assertRaises(ValueError):authorize('001_add_s2_d1',A)
 def test_GEMM_rejected(self):
  with self.assertRaises(ValueError):authorize('109_gemm_s1_d1',B)
 def test_other_candidate_rejected(self):
  with self.assertRaises(ValueError):authorize('007_neg_s1_d1',B)
 def test_FP8_rejected(self):
  with self.assertRaises(ValueError):authorize('118_gemm_fp8_s1_d1',B)
 def test_wrong_source_rejected(self):
  with self.assertRaises(ValueError):authorize('002_sub_s1_d1',A)
 def test_units_and_full_launch(self):
  s,r=self.fixture();p=extract_duration(r,s);self.assertEqual(p['kernel_body_us'],200.);self.assertEqual(p['physical_ctas'],100)
 def test_single_CTA_substitution_rejected(self):
  s,r=self.fixture();r['launches'][0][1]['kernel_body_s']/=100
  with self.assertRaises(ValueError):extract_duration(r,s)
 def test_wrong_launch_rejected(self):
  s,r=self.fixture();r['launches'][0][0]='wrong'
  with self.assertRaises(ValueError):extract_duration(r,s)
 def test_wrong_CTA_count_rejected(self):
  s,r=self.fixture();r['launches'][0][1]['physical_ctas']=1
  with self.assertRaises(ValueError):extract_duration(r,s)
 def test_nonpositive_nonfinite_rejected(self):
  for x in [0,-1,float('inf'),float('nan')]:
   s,r=self.fixture();r['launches'][0][1]['kernel_body_s']=x
   with self.assertRaises(ValueError):extract_duration(r,s)
 def test_unsupported_rejected(self):
  s,r=self.fixture();r['diagnostics']['unsupported']=['missing capacity']
  with self.assertRaises(ValueError):extract_duration(r,s)
 def test_changed_overhead_rejected(self):
  s,r=self.fixture();r['launches'][0][1]['launch_overhead_s']=1e-6
  with self.assertRaises(ValueError):extract_duration(r,s)
 def test_wrong_options_rejected(self):
  with self.assertRaises(ValueError):assert_configuration({'Options':{'cache':'none'}},{'Options':{'cache':'fast'}})
 def test_wrong_context_rejected(self):
  with self.assertRaises(ValueError):assert_configuration({'Context':{'util':1.0}},{'Context':{'util':.9}})
 def test_source_case_subsets_and_anchors18(self):
  for row in read(self.meta/'input_index.json'):validate_input(self.out/row['archive'],row['input_sha256'])
 def test_frozen_Program_drift_rejected(self):
  row=read(self.meta/'input_index.json')[0];source=self.out/row['archive']
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'input_freeze.json').write_bytes((source/'input_freeze.json').read_bytes());(p/'Program.snapshot.json').write_text('{}')
   # Missing/changed known inputs are rejected without deserialize/analyze.
   with self.assertRaises((ValueError,FileNotFoundError)):validate_input(p,row['input_sha256'])
 def test_missing_external_anchor_rejected(self):
  with self.assertRaises(ValueError):validate_input(Path('/tmp/no_case'),None)
 def test_wrong_case_external_anchor(self):
  rows=read(self.meta/'input_index.json')
  with self.assertRaises(ValueError):validate_input(self.out/rows[0]['archive'],rows[1]['input_sha256'])
 def test_failed_new_run_never_consumes_old_success(self):
  from .case import run
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'prediction.json').write_text('old success')
   with self.assertRaises(ValueError):run(p/'new_failed_case',p,'bad',{})
   self.assertEqual((p/'prediction.json').read_text(),'old success')
 def test_guard_rejects_synthetic_target_files(self):
  script="import sys,tempfile;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from tilesight.c500_prediction.predict18_v1.guard import install;e=install();n=0\nfor name in ['result.json','samples.csv','mcpti_activities.csv','executable.so','params.pkl']:\n try:open('/tmp/'+name,'rb')\n except PermissionError:n+=1\nassert n==5\nprint('PASS')"
  r=subprocess.run([sys.executable,'-B','-c',script,str(self.root)],capture_output=True,text=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'});self.assertEqual(r.returncode,0,r.stderr)
 def test_legacy_unchanged(self):
  from .workflow import legacy_check
  self.assertTrue(legacy_check(self.out,self.root,self.meta)['original_TS_and179_baselines_unchanged'])
 def test_SubMul_correction_scoped4(self):
  for row in read(self.meta/'input_index.json'):
   if row['source_run']==B:
    p=self.out/row['archive'];correction=read(p/'binding_statement_correction.json');self.assertEqual(correction['binding_audit_sha256'],sha(p/'source/binding_audit.json'));self.assertFalse(correction['original_scientific_files_changed'])
 def test_no_comparison_command(self):
  code=(self.root/'tilesight/c500_prediction/predict18_v1/workflow.py').read_text();self.assertNotIn("'compare'",code);self.assertNotIn("'measure'",code)

def run_tests(a,root):
 Tests.root=root;Tests.out=a.output_root;Tests.meta=a.output_root/'runs'/a.run_id;suite=unittest.defaultTestLoader.loadTestsFromTestCase(Tests);buf=io.StringIO();r=unittest.TextTestRunner(stream=buf,verbosity=2).run(suite);print(buf.getvalue(),file=sys.stderr)
 if not r.wasSuccessful():raise RuntimeError('tests failed')
 return {'status':'PASS','tests':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'log':buf.getvalue()}
