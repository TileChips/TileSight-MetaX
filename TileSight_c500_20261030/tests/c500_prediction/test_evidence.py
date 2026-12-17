"""CPU static extractor regression checks; no case Program or analysis."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from tilesight.c500_prediction import workflow as w
OUT=ROOT.parent/'run/150Test_TS_predict_20261030'
RID=(OUT/'ACTIVE_STAGE1_RUN.txt').read_text().strip()

class EvidenceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.index=w.read(OUT/'runs'/RID/'extracted_index.json')
  cls.rows={r['case']:r for r in cls.index['cases']}
 def base(self,case='001_add_s1_d1'):return OUT/self.rows[case]['archive']
 def test_95_fixed_selection(self):
  r=self.rows[w.SPECIAL];self.assertEqual(r['selected_evidence'],w.FIX)
  self.assertEqual(r['measurement_scope'],'case_local_compile_fix');self.assertIn('FAIL',r['historical_root'])
 def test_fp8_excluded_no_model(self):
  for c in w.EXCLUDED:
   r=self.rows[c];self.assertEqual(r['admission'],'excluded');self.assertEqual(w.verify_case(self.base(c),RID),0)
   self.assertFalse((self.base(c)/'static_facts.json').exists())
 def test_report_parser_ignores_timing_columns(self):
  inv=w.read(OUT/'runs'/RID/'inventory.json')['cases'];lines=[]
  for r in inv:
   link=r['selected_evidence']+'/result.json'
   lines.append('| '+' | '.join([r['case'],r['operator_label'],r['dtype_label'],r['measurement_status'],'UNPARSABLE_SECRET_DURATION','UNREAD_SAMPLE','UNREAD_THREADS','UNREAD_NPT','UNREAD_TILE','UNREAD_DESCRIPTION','[e]('+link+')'])+' |')
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'report.md';p.write_text('\n'.join(lines));rows=w.parse_report(p)
   self.assertEqual(len(rows),380);self.assertNotIn('UNPARSABLE',json.dumps(rows))
   p.write_text(p.read_text().replace(w.FIX+'/result.json',w.FIX+'/../other/result.json'))
   with self.assertRaises(ValueError):w.parse_report(p)
 def test_planned_conflict_is_not_actual(self):
  a={'kernels':[{'config':{'threads':128}}],'planned_configuration':{'stages':[{'parameters':{'threads':256}}]}}
  self.assertEqual(w.plan_differences(a),[{'key':'threads','planned':256,'actual':128}])
  a['kernels'][0]['config']={};self.assertEqual(w.plan_differences(a)[0]['actual'],'__missing__')
 def test_actual_source_classification(self):
  fs=w.read(self.base()/'static_facts.json')['facts'];d={f['name']:f for f in fs}
  self.assertEqual(d['actual.num_per_thread']['kind'],'configuration_record')
  self.assertEqual(d['actual.resources.registers_per_thread']['kind'],'direct_record')
  self.assertEqual(d['actual.resources.threads']['kind'],'recorded_derived')
  self.assertTrue(any(f['name']=='tir.launch_loop_layout' for f in fs))
  self.assertTrue(any(f['name']=='source.kernel_definition' for f in fs))
 def test_math_cast_and_rounding_evidence(self):
  fs=w.read(self.base('009_sign_s1_d1')/'static_facts.json')['facts']
  self.assertTrue(any(f['name']=='llvm.math_precision' for f in fs))
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);p=b/'kernel.maca';p.write_text('float x = logf(__half2float(a));\nhalf y = __float2half_rn(x);\n')
   f=w.Facts(b);hits=f.lines('math',p,r'logf|__half2float|__float2half_rn')
   self.assertEqual(len(hits),2);self.assertTrue(all(h['sha256']==w.sha(p) for h in hits))
 def test_unrecognized_math_explicit_unknown(self):
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);p=b/'k';p.write_text('opaque_operation();')
   f=w.Facts(b);self.assertFalse(f.lines('math',p,r'logf|sqrtf|__half2float'))
   f.unknown('math','Opaque operation; cannot infer semantics')
   self.assertIsNone(f.items[-1]['value']);self.assertEqual(f.items[-1]['kind'],'unknown')
 def test_ir_association_every_candidate(self):
  candidates=[r for r in self.index['cases'] if r['admission']=='candidate']
  for r in candidates:
   base=OUT/r['archive'];bins=w.read(base/'binary_index.json');self.assertTrue(bins)
   for b in bins:
    self.assertEqual(w.sha(base/b['input']),b['input_sha256']);self.assertTrue(b['associated_symbols'])
    self.assertEqual(w.sha(base/b['output_directory']/'kernel.ll'),b['outputs']['kernel.ll'])
 def test_offline_ir_tool(self):
  b=w.read(self.base()/'binary_index.json')[0]
  with tempfile.TemporaryDirectory() as t:
   rec=w.extract_elf(self.base()/b['input'],Path(t)/'ir',w.tool_versions())
   self.assertEqual(rec['outputs']['kernel.llvmbc'],b['outputs']['kernel.llvmbc'])
 def test_hash_drift_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);w.dump(b/'run_state.json',{'run_id':RID,'state':'extracted'})
   (b/'fact.txt').write_text('changed');w.dump(b/'artifact_manifest.json',{'fact.txt':'0'*64})
   with self.assertRaisesRegex(ValueError,'hash drift'):w.verify_case(b,RID)
 def test_missing_required_evidence_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);w.dump(b/'run_state.json',{'run_id':RID,'state':'extracted'})
   w.dump(b/'artifact_manifest.json',{'missing.json':'0'*64})
   with self.assertRaises(FileNotFoundError):w.verify_case(b,RID)
 def test_failed_run_cannot_reuse_old_success(self):
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);w.dump(b/'run_state.json',{'run_id':'fresh_failure','state':'failed'})
   w.dump(b/'static_facts.json',{'facts':[]})
   with self.assertRaisesRegex(ValueError,'Not successful'):w.verify_case(b,'fresh_failure')
   with self.assertRaisesRegex(ValueError,'Wrong run'):w.verify_case(self.base(),'fresh_failure')
 def test_path_escape_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   with self.assertRaises(ValueError):w.local(Path(t),'../escape')
 def test_baseline_and_import_isolation(self):
  self.assertEqual(w.verify_baseline(ROOT,True)['files'],179)
  self.assertTrue(w.guard_imports(ROOT))
 def test_cache_exact_pair_association(self):
  for a in w.read(self.base()/'cache_associations.json'):
   self.assertTrue(a['matches'])
   for m in a['matches']:
    paths=[self.base()/n for n in m['local_files']]
    self.assertEqual(w.sha(next(p for p in paths if p.name=='device_kernel.cu')),a['sha256'])
    self.assertEqual(w.sha(next(p for p in paths if p.name=='host_kernel.cu')),a['host_sha256'])
 def test_133_mismatch_and_bias_preserved(self):
  fs=w.read(self.base('133_pointwise_conv2d_s2_d2')/'static_facts.json')['facts']
  d={f['name']:f for f in fs};self.assertEqual(d['worker.recorded_vs_snapshot']['kind'],'conflict')
  self.assertTrue(d['special133.bias_input_present']['value'])
  self.assertTrue(any(f['name']=='special133.no_bias_branch' for f in fs))
 def test_future_stage_is_error(self):
  p=subprocess.run([sys.executable,str(ROOT/'tools/c500_workflow.py'),'program','--output-root',str(OUT),'--run-id','not_allowed'],capture_output=True,text=True)
  self.assertNotEqual(p.returncode,0);self.assertIn('not implemented/authorized',p.stderr)
 def test_original_denial_hook(self):
  code='import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);from tilesight.c500_prediction.workflow import deny_original;deny_original(Path(sys.argv[1]));open(str(Path(__import__("json").loads((Path(sys.argv[1])/"provenance/baseline_manifest.json").read_text())["source_root"])/"README.md"))'
  p=subprocess.run([sys.executable,'-c',code,str(ROOT)],capture_output=True,text=True)
  self.assertNotEqual(p.returncode,0);self.assertIn('Original TS denied',p.stderr)

 def test_structured_ast_literals_and_unknowns(self):
  from tilesight.c500_prediction.structured import extract_tir
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);p=b/'tir.py'
   p.write_text('raise RuntimeError("must never execute")\ndef main(a_handle):\n    a = T.match_buffer(a_handle, (N, 4), "float16")\n    for tx in T.thread_binding(128, thread="threadIdx.x"):\n        a[tx, 0] = T.Cast("float16", 1)\n')
   fs=extract_tir(p,b);d=next(f for f in fs if f['name']=='tir.buffer_descriptor')
   self.assertEqual(d['value']['shape']['certainty'],'unknown_symbolic')
   self.assertIsNone(d['value']['shape']['value']);self.assertEqual(d['value']['dtype']['value'],'float16')
   loop=next(f for f in fs if f['name']=='tir.loop_descriptor')
   self.assertEqual(loop['value']['arguments'][0]['value'],128)
   self.assertTrue(any(f['name']=='tir.direct_store' for f in fs))
 def test_structured_ir_conversion_provenance(self):
  from tilesight.c500_prediction.structured import extract_ir
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);p=b/'k.ll';p.write_text('define void @main_kernel() {\n %x = fpext half %a to float\n %y = fptrunc float %x to half\n}\n')
   r=extract_ir(p,b);self.assertEqual([f['value']['opcode'] for f in r['facts']],['fpext','fptrunc'])
   self.assertTrue(all(f['sha256']==w.sha(p) for f in r['facts']))
 def test_planning_class_union(self):
  r=w.read(OUT/'runs'/RID/'planning_class_differences.json')
  self.assertEqual(r['count'],8);self.assertEqual(r['total_disjoint_difference_cases'],54)

if __name__=='__main__':unittest.main(verbosity=2)
