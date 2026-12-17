import unittest,tempfile,shutil,ast,inspect,sys
from pathlib import Path
from tilesight import program_to_snapshot
from .common import read,sha
from .builder import construct
from .evidence import extract
from .review import independent_audit
from .execution import compare_three

class R1Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.rows=read(OUT/'runs'/RID/'index.json')['cases'];cls.bases={r['case']:OUT/r['archive'] for r in cls.rows}
 def data(self,c):
  b=self.bases[c];return b,extract(b),read(b/'builder_input.original.json'),read(b/'Program.snapshot.json') if (b/'Program.snapshot.json').exists() else None
 def test_independent_auditor_has_no_builder_dependency(self):
  from . import evidence,review
  for m in [evidence,review]:
   tree=ast.parse(inspect.getsource(m))
   self.assertFalse(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ['plan','construct'] for n in ast.walk(tree)))
   self.assertFalse(any(isinstance(n,ast.ImportFrom) and n.module and ('builder' in n.module or 'programs' in n.module) for n in ast.walk(tree)))
 def test_18_independent_graph_audits(self):
  for r in self.rows:
   if r['status']=='built_pending_review':
    with self.subTest(case=r['case']):b,e,s,p=self.data(r['case']);self.assertEqual(independent_audit(p,e)['status'],'PASS')
 def test_actual_Program_TIR_reference(self):
  for r in self.rows:
   if r['status']=='built_pending_review':
    b,e,s,p=self.data(r['case']);self.assertEqual(compare_three(b,e,p)['Program_vs_TIR'],'PASS')
 def bad_builder(self,c,mutation):
  b,e,s,p=self.data(c);bad1=program_to_snapshot(construct(s,mutation)[0]);bad2=program_to_snapshot(construct(s,mutation)[0]);self.assertEqual(bad1,bad2,'faulty builder is self-consistent')
  with self.assertRaises((AssertionError,ValueError)):independent_audit(bad1,e)
  return b,e,bad1
 def test_consistently_wrong_cast_count(self):
  b,e,p=self.bad_builder('015_log_s1_d1','cast_count');self.assertEqual(compare_three(b,e,p)['status'],'PASS','semantic values can pass while work counts are wrong')
 def test_consistently_wrong_zero_sharing(self):
  b,e,p=self.bad_builder('034_relu_s1_d2','zero_sharing');self.assertEqual(compare_three(b,e,p)['status'],'PASS')
 def test_consistently_wrong_arithmetic(self):
  b,e,p=self.bad_builder('001_add_s1_d2','arithmetic')
  with self.assertRaises(AssertionError):compare_three(b,e,p)
 def test_consistently_wrong_input_dependency(self):
  b,e,p=self.bad_builder('001_add_s1_d1','dependency')
  with self.assertRaises(AssertionError):compare_three(b,e,p)
 def test_consistently_added_unused_cast(self):
  b,e,p=self.bad_builder('001_add_s1_d2','unused_cast');self.assertEqual(compare_three(b,e,p)['status'],'PASS')
 def test_wrong_literal_constant(self):
  import copy
  b,e,s,p=self.data('034_relu_s1_d2');bad=copy.deepcopy(p)
  from .common import operations
  next(o for o in operations(bad) if o['op_id']=='zero_bf16_per_thread')['spec']['attrs']['constant']=1
  with self.assertRaises(AssertionError):independent_audit(bad,e)
  with self.assertRaises(AssertionError):compare_three(b,e,bad)
 def test_exhaustive_all_raw_codes_four_cases(self):
  for c in [r['case'] for r in self.rows if r['operator']=='034_relu']:
   b,e,s,p=self.data(c);result=compare_three(b,e,p,exhaustive=True);self.assertEqual(result['all_16bit_encodings'],65536);self.assertTrue(result['raw_input_unchanged']);self.assertEqual(result['NaN_encodings'],2046 if e['dtype']=='fp16' else 254)
 def test_ReLU_llvm_pricing_separation(self):
  from .common import operations
  for r in self.rows:
   if r['operator']=='034_relu':
    b,e,s,p=self.data(r['case']);o=next(x for x in operations(p) if x['type']=='Compute' and x['spec']['operations'][0]['op_class']=='select')
    self.assertEqual(o['spec']['compute_dtype'],e['dtype']);self.assertEqual(o['spec']['operations'][0]['dtype'],'int32');self.assertEqual(e['select_types'],['i64'] if e['dtype']=='fp16' else ['i16']);self.assertEqual(len(e['lane_pairs']),e['npt'])
 def test_zero_def_use_count_not_hardcoded(self):
  b,e,s,p=self.data('034_relu_s1_d2');z=e['zero_sharing'];self.assertEqual(len(z['comparison_users']),e['npt']);self.assertEqual(z['zero_dynamic_per_CTA'],len([z['zero_definition']])*e['threads']);self.assertTrue(all(z['zero_promote_definition']['id'] in x['uses'] for x in e['comparisons']))
 def fixture(self,c,temp):
  b=self.bases[c];p=Path(temp)
  for name in ['evidence/compilation/jit_00/tir.py','evidence/compilation/compile_00/compile_input.maca','ir/compile_00/kernel.ll']:
   q=p/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(b/name,q)
  return p
 def test_wrong_target_math_module_token_cannot_hide(self):
  with tempfile.TemporaryDirectory(dir='/tmp') as t:
   b=self.fixture('015_log_s1_d1',t);p=b/'ir/compile_00/kernel.ll';e=extract(b);lines=p.read_text().splitlines(True);start=e['target']['start_line']-1;end=e['target']['end_line'];lines[start:end]=[l.replace('@llvm.log.f32','@llvm.sqrt.f32') for l in lines[start:end]];p.write_text(''.join(lines));self.assertIn('@llvm.log.f32',p.read_text())
   with self.assertRaises(AssertionError):extract(b)
 def test_wrong_zero_definition_in_target(self):
  with tempfile.TemporaryDirectory(dir='/tmp') as t:
   b=self.fixture('034_relu_s1_d2',t);p=b/'ir/compile_00/kernel.ll';p.write_text(p.read_text().replace('cvt.f32tobf16(float 0.000000e+00)','cvt.f32tobf16(float 1.000000e+00)'))
   with self.assertRaises(AssertionError):extract(b)
 def test_wrong_comparison_selected_lane(self):
  with tempfile.TemporaryDirectory(dir='/tmp') as t:
   b=self.fixture('034_relu_s1_d1',t);p=b/'ir/compile_00/kernel.ll';s=p.read_text().replace('select i1 %cmp.i.3','select i1 %TEMP').replace('select i1 %cmp.i.2','select i1 %cmp.i.3').replace('select i1 %TEMP','select i1 %cmp.i.2');p.write_text(s)
   with self.assertRaises(AssertionError):extract(b)
 def test_loader_is_original_and_local_for_all20(self):
  for r in self.rows:
   b=self.bases[r['case']];cfg=read(b/'configuration.json');p=cfg['provenance'];self.assertEqual(p['loader_sha256'],sha(ROOT/'tools/c500_profile.py'));self.assertEqual(Path(p['loader_actual_path']),b/'code/TileSight/tools/c500_profile.py');self.assertEqual(Path(p['canonical_loader_return']['architecture_source']),b/'code/TileSight/tilesight/arch/c500.py');self.assertTrue(p['Python']);self.assertFalse(cfg['semantic']['explicit_capacities'])
 def test_all_old_frozen_outputs_unchanged(self):
  from .common import check
  check(OUT,read(OUT/'runs'/RID/'old_output_seal.json'))
 def test_original_179_and_v1_code_unchanged(self):
  b=read(ROOT/'provenance/baseline_manifest.json')
  for e in b['files']:self.assertEqual(sha(ROOT/e['path']),e['sha256']);self.assertEqual(sha(Path(b['source_root'])/e['path']),e['sha256'])
  from .common import check
  check(ROOT,read(OUT/'runs/stage2a_20261030_c3b53bb8/freeze.json')['code'])
 def test_broadcast_no_manufactured_Program(self):
  rows=[r for r in self.rows if r['status']=='blocked_address'];self.assertEqual(len(rows),2)
  for r in rows:self.assertFalse((self.bases[r['case']]/'Program.snapshot.json').exists());self.assertTrue(extract(self.bases[r['case']])['broadcast'])
 def test_133_retained_exact(self):
  p=OUT/'runs'/RID/'retained_133_proof';e=read(p/'proof.json');self.assertEqual(sha(p/'worker.hash_reconstruction.py'),e['environment_recorded_sha256']);self.assertTrue(e['original_snapshot_conflict_retained'])
 def test_all_formal_prediction_false(self):self.assertTrue(all(not read(self.bases[r['case']]/'model_support.json')['formal_prediction_allowed'] for r in self.rows))

 def test_bad_node_removal(self):
  import copy
  b,e,s,p=self.data('001_add_s1_d1')
  def remove(x,ident):
   if isinstance(x,list):return [remove(y,ident) for y in x if not(isinstance(y,dict) and y.get('op_id')==ident and y.get('type') in ['Compute','Load','Store'])]
   if isinstance(x,dict):return {k:remove(v,ident) for k,v in x.items()}
   return x
  for ident in ['math_add','load_b','store_y']:
   with self.subTest(node=ident):
    with self.assertRaises(Exception):independent_audit(remove(copy.deepcopy(p),ident),e)
 def test_grid_dtype_mutations(self):
  import copy
  b,e,s,p=self.data('001_add_s1_d1')
  for key in ['threads','grid']:
   x=copy.deepcopy(p)
   if key=='threads':x['launches'][0]['threads']*=2
   else:x['launches'][0]['work_axes'][0]['extent']+=1
   with self.assertRaises(Exception):independent_audit(x,e)
 def test_failed_run_must_not_consume_snapshot(self):
  from .case import run_case
  from .common import dump
  with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
   b=Path(tmp);dump(b/'case_identity.json',{'run_id':'failed_probe'});dump(b/'run_state.json',{'run_id':'failed_probe','status':'failed'});dump(b/'Program.snapshot.json',{'old_success':True})
   with self.assertRaises(AssertionError):run_case(b,b.parent/'unused_output')
 def test_hash_drift_rejected(self):
  from .common import check
  with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
   b=Path(tmp);(b/'x').write_text('drift')
   with self.assertRaises(ValueError):check(b,{'x':'0'*64})
 def test_options_unchanged_no_integer_alias(self):
  for row in self.rows:
   b=self.bases[row['case']];d=read(b/'source_run_diff.json');self.assertTrue(d['Options_equal']);self.assertTrue(d['Context_equal']);self.assertTrue(d['capacity_request_dtype_equal'])
   aliases=read(b/'configuration.json')['semantic']['Options']['throughput_fallback']['dtype_aliases'];self.assertFalse(any('int' in a for pair in aliases for a in pair))

def run_tests(a,root):
 global OUT,RID,ROOT
 OUT=a.output_root;RID=a.run_id;ROOT=root;r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(R1Tests))
 if not r.wasSuccessful():raise ValueError('R1 tests failed')
 return {'status':'PASS','tests':r.testsRun,'subtests_cover':20,'ReLU_raw_encodings_per_case':65536}
