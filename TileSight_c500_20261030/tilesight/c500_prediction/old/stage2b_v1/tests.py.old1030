"""CPU contract/dataflow/count negative tests. Old runs are read-only fixtures."""
import unittest,copy,json,tempfile,types,contextlib,io,ast,hashlib
from pathlib import Path
from .common import *
from .source import extract
from .expressions import straight_input,build_dag,construct
from .review import audit,numeric,ordered_positive_zero_clause
from .native_simple import audit as normalized
from .binding import prove

class EvidenceTests(unittest.TestCase):
 root=None;out=None
 def fixture(self,name='002_sub_s1_d1'):
  op=next(r['operator'] for r in self.selected if r['case']==name);base=self.out/op/name/'runs/static_20261030_9e91a1e4';g=extract(base);s=straight_input(base,g);dag=build_dag(s)
  from tilesight import program_to_snapshot
  p,ops=construct(s,dag);snap=program_to_snapshot(p);return base,g,s,dag,snap
 def rejected(self,snap,b,g,s):
  with self.assertRaises((AssertionError,ValueError,KeyError)):audit(b,s,snap,g)
 def test_wrong_tile_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['buffers'][0]['shape'][0]*=2;self.rejected(p,b,g,s)
 def test_wrong_pricing_dtype_rejected(self):
  b,g,s,d,p=self.fixture();next(x for x in operations(p) if x['type']=='Compute')['spec']['operations'][0]['dtype']='fp32';self.rejected(p,b,g,s)
 def test_wrong_unit_rejected(self):
  b,g,s,d,p=self.fixture();next(x for x in operations(p) if x['type']=='Compute')['spec']['operations'][0]['attrs']['issue_unit']='FLOPs';self.rejected(p,b,g,s)
 def test_self_consistent_extra_unused_convert(self):
  b,g,s,d,p=self.fixture();d['nodes'].append({'id':'extra','op':'convert','inputs':[{'input':'a_reg'}],'dtype':'fp32','attrs':{},'line':1,'column':0})
  from tilesight import program_to_snapshot
  bad=program_to_snapshot(construct(s,d)[0]);self.rejected(bad,b,g,s)
 def test_shared_constant_count_from_target_def_use(self):
  from .review import shared_zero_work_clause
  rows=read(self.out/'runs/stage2a_R1_20261030_f73293cc/index.json')['cases']
  for r in rows:
   if r['operator']!='034_relu' or not r['case'].endswith('d2'):continue
   b=self.out/r['archive'];e=read(b/'independent_evidence.json');p=read(b/'Program.snapshot.json');shared_zero_work_clause(p,e)
   for op in operations(p):
    if op['type']=='Compute':
     for w in op['spec']['operations']:
      if w['attrs'].get('native_role') in ('zero_bf16_per_thread','zero_promote_per_thread'):w['count']=e['tile']
   with self.assertRaises(AssertionError):shared_zero_work_clause(p,e)
 def test_native_address_physical_identity_and_scope(self):
  from .addresses import probe
  b,g,s,d,p=self.fixture();a=probe(b,g);self.assertEqual(set(a['physical_aliases']),{'a','b','y'});self.assertTrue(all(t['result']=='rejected_requires_Projection' for t in a['direct_map_attempts']));self.assertIn('not exhaustive',a['accesses'][0]['scope'])
 def test_scan_prefix_two_tiles_separate_reference(self):
  from .references import probe
  b=self.out/'074_cumsum/074_cumsum_s2_d2/runs/static_20261030_9e91a1e4';g=extract(b);r=probe(b,g,'074_cumsum');self.assertEqual(r['elements'],256);self.assertEqual(r['serial_tiles'],2)
 def test_pool_window_separate_reference(self):
  from .references import probe
  b=self.out/'150_adaptive_max_pool2d/150_adaptive_max_pool2d_s2_d2/runs/static_20261030_9e91a1e4';g=extract(b);r=probe(b,g,'150_adaptive_max_pool2d');self.assertTrue(r['indices_checked']);self.assertEqual(r['outputs_checked'],32)
 def test_wrong_source_dtype_rejected(self):
  b,g,s,d,p=self.fixture();next(x for x in operations(p) if x['type']=='Load')['metadata']['tensor_dtype']='bf16';self.rejected(p,b,g,s)
 def test_ceil_pool_and_clipped_padding_denominator(self):
  from .references import probe
  for d in (1,2):
   b=self.out/'148_avg_pool3d'/('148_avg_pool3d_s2_d'+str(d))/'runs/static_20261030_9e91a1e4';g=extract(b);r=probe(b,g,'148_avg_pool3d');self.assertTrue(r['status'].startswith('PASS'));self.assertTrue(r['padding_and_denominator']['parameters']['ceil_mode'])
 def test_source_expression_four_precisions_shapes(self):
  for n in ['002_sub_s1_d1','002_sub_s1_d2','003_mul_s1_d1','003_mul_s1_d2','007_neg_s2_d1','007_neg_s2_d2']:
   b,g,s,d,p=self.fixture(n);self.assertTrue(audit(b,s,p,g)['status'].startswith('PASS'));numeric(b,s,p)
 def test_binary_native_SSA_and_public_binding(self):
  for n in ['002_sub_s1_d1','002_sub_s1_d2','003_mul_s1_d1','003_mul_s1_d2']:
   b,g,s,d,p=self.fixture(n);a=audit(b,s,p,g);self.assertTrue(normalized(g,s,a)['status'].startswith('PASS'));self.assertTrue(prove(b,g,s)['status'].startswith('PASS'))
 def test_wrong_self_consistent_arithmetic(self):
  b,g,s,d,p=self.fixture();d['nodes'][0]['op']='mul'
  from tilesight import program_to_snapshot
  bad=program_to_snapshot(construct(s,d)[0]);self.assertEqual(bad,program_to_snapshot(construct(s,d)[0]));self.rejected(bad,b,g,s)
 def test_wrong_self_consistent_dependency(self):
  b,g,s,d,p=self.fixture();d['nodes'][0]['inputs'][1]=d['nodes'][0]['inputs'][0]
  from tilesight import program_to_snapshot
  bad=program_to_snapshot(construct(s,d)[0]);self.rejected(bad,b,g,s)
 def test_cast_count_rejected(self):
  b,g,s,d,p=self.fixture('002_sub_s1_d2');op=next(x for x in operations(p) if x['type']=='Compute');op['spec']['operations'][0]['count']*=2;self.rejected(p,b,g,s)
 def test_missing_cast_rejected(self):
  b,g,s,d,p=self.fixture('002_sub_s1_d2');d['nodes']=d['nodes'][1:]
  from tilesight import program_to_snapshot
  with self.assertRaises((KeyError,AssertionError,ValueError)):construct(s,d)
 def test_grid_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['work_axes'][0]['extent']+=1;self.rejected(p,b,g,s)
 def test_threads_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['threads']*=2;self.rejected(p,b,g,s)
 def test_wrong_store_dependency_rejected(self):
  b,g,s,d,p=self.fixture();next(x for x in operations(p) if x['type']=='Store')['reads']=['a_reg'];self.rejected(p,b,g,s)
 def test_missing_store_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['body']['children'].pop();self.rejected(p,b,g,s)
 def test_missing_math_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['body']['children']=[x for x in p['launches'][0]['body']['children'] if x.get('type')!='Compute'];self.rejected(p,b,g,s)
 def test_missing_load_rejected(self):
  b,g,s,d,p=self.fixture();p['launches'][0]['body']['children'].pop(0);self.rejected(p,b,g,s)
 def test_wrong_constant_rejected(self):
  b,g,s,d,p=self.fixture('014_expm1_s1_d1');op=next(x for x in operations(p) if x['type']=='Compute' and x['spec']['attrs']['primitive']=='sub');a=json.loads(op['spec']['attrs']['arguments_json']);a[1]['literal']=2;op['spec']['attrs']['arguments_json']=json.dumps(a);self.rejected(p,b,g,s)
 def test_input_alias_rejected(self):
  b,g,s,d,p=self.fixture();next(x for x in operations(p) if x['type']=='Load')['access']['tensor']='b';self.rejected(p,b,g,s)
 def test_ordered_R1_receipt_positive_and_reverse(self):
  for r in read(self.out/'runs/stage2a_R1_20261030_f73293cc/index.json')['cases']:
   if r['operator']!='034_relu':continue
   e=read(self.out/r['archive']/'independent_evidence.json');self.assertGreater(ordered_positive_zero_clause(e),0);bad=copy.deepcopy(e)
   for x in bad['comparisons']:x['text']=x['text'].replace(' ogt ',' TEMP ').replace(' olt ',' ogt ').replace(' TEMP ',' olt ')
   with self.assertRaises(AssertionError):ordered_positive_zero_clause(bad)
 def test_no_broadcast_virtual_tensor(self):
  b=self.out/'002_sub/002_sub_s2_d1/runs/static_20261030_9e91a1e4';g=extract(b)
  with self.assertRaises(AddressCondition):straight_input(b,g)
 def test_no_repeat_threads_dynamic_count(self):
  b,g,s,d,p=self.fixture();a=audit(b,s,p,g);self.assertEqual(a['source_counts']['sub.fp16'],s['tile']);self.assertNotEqual(s['tile'],s['tile']*s['threads'])
 def test_ir_target_function_scope(self):
  b,g,s,d,p=self.fixture();f=g['IR']['functions'];self.assertEqual(len(f),1);self.assertEqual(f[0]['symbol'],'main_kernel');self.assertTrue(all(x['line']>f[0]['source']['line'] and x['line']<f[0]['end_line'] for x in f[0]['nodes']))
 def test_original_TS_and179_baselines(self):
  from .workflow import check_sources
  check_sources(self.out,self.root)
 def test_frozen_queue_358_exact(self):
  from .workflow import select
  self.assertEqual(len(select(self.out,self.meta)),358)
 def test_hash_drift(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);(p/'a').write_bytes(b'a');m=manifest(p);(p/'a').write_bytes(b'b')
   with self.assertRaises(ValueError):check(p,m)
 def test_new_output_never_consumes_previous_success(self):
  from .case import process
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);p.mkdir(exist_ok=True);(p/'Program.snapshot.json').write_text('old success')
   with self.assertRaises(ValueError):process(p/'nonexistent_failed_new_case',p)
   self.assertEqual((p/'Program.snapshot.json').read_text(),'old success')
 def test_workflow_no_prediction_command(self):
  t=(self.root/'tilesight/c500_prediction/stage2b_v1/workflow.py').read_text();self.assertNotIn("'analyze'",t);self.assertNotIn("'predict'",t)
 def test_snapshot_roundtrip(self):
  from tilesight import program_to_snapshot,program_from_snapshot
  b,g,s,d,p=self.fixture();self.assertEqual(program_to_snapshot(program_from_snapshot(p)),p)
 def test_freeze_SHA_mandatory(self):
  from .workflow import verify
  with self.assertRaises(ValueError):verify(types.SimpleNamespace(output_root=self.out,run_id=self.meta.name,freeze_sha256=None),self.root)
 def test_multistore_and_CFG_frontend_not_rejected(self):
  b=self.out/'084_mean_var_welford/084_mean_var_welford_s1_d1/runs/static_20261030_9e91a1e4';g=extract(b);self.assertGreater(len([n for n in g['nodes'] if n['kind']=='buffer_store']),1);self.assertGreater(len(g['collective_activities']),1)
 def test_pool_indices_and_tie_retained(self):
  b=self.out/'150_adaptive_max_pool2d/150_adaptive_max_pool2d_s2_d2/runs/static_20261030_9e91a1e4';g=extract(b);self.assertIn('indices',g['buffers']);self.assertTrue(any('isnan' in n['expression'] and '>' in n['expression'] for n in g['nodes']))

def run_tests(a,root):
 EvidenceTests.root=root;EvidenceTests.out=a.output_root;EvidenceTests.meta=a.output_root/'runs'/a.run_id;EvidenceTests.selected=read(EvidenceTests.meta/'selected358.json');suite=unittest.defaultTestLoader.loadTestsFromTestCase(EvidenceTests);buf=io.StringIO();r=unittest.TextTestRunner(stream=buf,verbosity=2).run(suite);syslog=buf.getvalue();print(syslog,file=__import__('sys').stderr)
 if not r.wasSuccessful():raise RuntimeError(syslog)
 return {'status':'PASS','tests':r.testsRun,'failures':len(r.failures),'errors':len(r.errors),'dimensions':'CPU dataflow/count/negative fixtures; source hash distinct from numerical/path checks','test_log':syslog}
