import sys,unittest,tempfile,copy,shutil,argparse
from pathlib import Path
from .semantics import read,sha,dump,overlay
from .programs import construct,audit,flat_ops,address_audit,broadcast_probes,plan
from .cpu import semantic_test
from .workflow import check_manifest,rebuild_case
from tilesight import program_to_snapshot

class Stage2Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=read(OUT/'runs'/RID/'index.json')['cases'];cls.bases={r['case']:OUT/r['archive'] for r in cls.rows}
 def s(self,c='001_add_s1_d1'):
  s=overlay(self.bases[c]);s['case']=c;return s
 def snapshot(self,c='001_add_s1_d1'):return read(self.bases[c]/'Program.snapshot.json')
 def reject(self,x,s=None):
  with self.assertRaises((AssertionError,ValueError,Exception)):audit(x,s or self.s())
 def test_20_independent_rebuilds(self):
  for r in self.rows:
   with self.subTest(case=r['case']):self.assertEqual(rebuild_case(self.bases[r['case']])['status'],r['status'])
 def test_CPU_math_paths_18(self):
  for r in self.rows:
   if r['status']=='built_pending_review':
    with self.subTest(case=r['case']):self.assertEqual(semantic_test(self.s(r['case']))['status'],'PASS')
 def test_shape_dtype_strategy_coverage(self):
  self.assertEqual({r['dtype'] for r in self.rows},{'float16','bfloat16'});self.assertEqual({r['strategy'] for r in self.rows},{'register_copy','explicit_parallel'})
  self.assertTrue(all(any('_s'+str(shape)+'_' in r['case'] for r in self.rows) for shape in [1,2]))
 def test_alias_host_order_shape(self):
  for row in self.rows:
   s=self.s(row['case']);self.assertEqual(s['bindings'][0]['public_input'],'input');self.assertEqual(s['bindings'][0]['tir_buffer'],'a' if s['kind']=='add' else 'x');self.assertEqual(s['bindings'][0]['host_argument_index'],0)
 def test_swap_host_order_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'case';shutil.copytree(self.bases['001_add_s1_d1']/'evidence',p/'evidence');shutil.copytree(self.bases['001_add_s1_d1']/'ir',p/'ir')
   h=p/'evidence/compilation/jit_00/generated_host.cpp';h.write_text(h.read_text().replace('[0].v_ptr) = a;','[0].v_ptr) = b;'))
   with self.assertRaises(AssertionError):overlay(p)
 def test_shape_change_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'case';shutil.copytree(self.bases['001_add_s1_d1']/'evidence',p/'evidence');shutil.copytree(self.bases['001_add_s1_d1']/'ir',p/'ir')
   a=read(p/'evidence/inputs.json');a['tensors'][0]['actual_shape']=[1];dump(p/'evidence/inputs.json',a)
   with self.assertRaises(AssertionError):overlay(p)
 def test_drop_cast_rejected(self):
  c='015_log_s1_d1';s=self.s(c);x=self.snapshot(c);op=next(o for o in flat_ops(x) if o['op_id']=='promote_x');op['op_id']='omitted_cast';self.reject(x,s)
 def test_wrong_dtype_rejected(self):
  x=self.snapshot();o=next(o for o in flat_ops(x) if o['type']=='Compute');o['spec']['compute_dtype']='fp32';self.reject(x)
 def test_wrong_threads_rejected(self):
  x=self.snapshot();x['launches'][0]['threads']=256;self.reject(x)
 def test_wrong_grid_rejected(self):
  x=self.snapshot();x['launches'][0]['work_axes'][0]['extent']+=1;self.reject(x)
 def test_wrong_tile_rejected(self):
  x=self.snapshot();next(o for o in flat_ops(x) if o['type']=='Load')['access']['tile_shape']=[256];self.reject(x)
 def test_double_thread_count_rejected(self):
  x=self.snapshot();next(o for o in flat_ops(x) if o['type']=='Compute')['spec']['operations'][0]['count']*=128;self.reject(x)
 def drop(self,x,target):
  if isinstance(x,list):return [self.drop(v,target) for v in x if not(isinstance(v,dict) and v.get('type') in ['Compute','Load','Store'] and v.get('op_id')==target)]
  if isinstance(x,dict):return {k:self.drop(v,target) for k,v in x.items()}
  return x
 def test_delete_math_rejected(self):self.reject(self.drop(self.snapshot(),'math_add'))
 def test_delete_load_rejected(self):self.reject(self.drop(self.snapshot(),'load_b'))
 def test_delete_store_rejected(self):self.reject(self.drop(self.snapshot(),'store_y'))
 def test_broadcast_physical_identity(self):
  for c in ['001_add_s2_d1','001_add_s2_d2']:
   s=self.s(c);a=address_audit(s);self.assertEqual(a['all_native_element_addresses_checked'],12845056);self.assertEqual(sum(a['CTA_unique_B_distribution'].values()),25088);self.assertFalse((self.bases[c]/'Program.snapshot.json').exists())
 def test_bounded_address_probes(self):
  p=broadcast_probes(self.s('001_add_s2_d1'));self.assertEqual(p['verdict'],'blocked_address');self.assertEqual([x['outcome'] for x in p['trials']],['rejected','rejected','accepted_bounded_probe'])
 def test_FP16_BF16_roundtrip_counts(self):
  for c in ['015_log_s1_d1','015_log_s1_d2','011_sqrt_s2_d1','013_exp_s2_d2']:
   s=self.s(c);p=plan(s);self.assertEqual([w['op_class'] for w in p],['convert',s['kind'],'convert']);self.assertEqual(sum(w['count']*s['grid'] for w in p if w['op_class']=='convert'),2*s['N'])
 def test_relu_ordered_select_not_max(self):
  for c in ['034_relu_s1_d1','034_relu_s1_d2']:
   s=self.s(c);self.assertIn('if_then_else',s['data_store']['value']['rhs']);self.assertEqual(semantic_test(s)['status'],'PASS');self.assertNotIn('max',[w['op_class'] for w in plan(s)])
 def test_BF16_add_not_native_half_add(self):
  p=plan(self.s('001_add_s1_d2'));self.assertEqual([w['compute'] for w in p],['fp32']*4);self.assertEqual(sum(w['count'] for w in p if w['op_class']=='convert'),1536)
 def test_BF16_relu_constant_sharing(self):
  p=plan(self.s('034_relu_s1_d2'));self.assertEqual([w['count'] for w in p if 'per_thread' in w['name']],[128,128])
 def test_hash_drift_rejected(self):
  with tempfile.TemporaryDirectory() as t:
   p=Path(t);(p/'x').write_text('new')
   with self.assertRaises(ValueError):check_manifest(p,{'x':'0'*64})
 def test_failed_run_no_snapshot_reuse(self):
  with tempfile.TemporaryDirectory() as t:
   b=Path(t);dump(b/'run_state.json',{'status':'engineering_failure'});dump(b/'Program.snapshot.json',self.snapshot())
   with self.assertRaises(ValueError):rebuild_case(b)
 def test_frozen_destination_not_writable_rebuild(self):
  with self.assertRaises(ValueError):rebuild_case(self.bases['001_add_s1_d1'],self.bases['001_add_s1_d1'])
 def test_179_original_and_copy_unchanged(self):
  b=read(ROOT/'provenance/baseline_manifest.json')
  for x in b['files']:
   self.assertEqual(sha(ROOT/x['path']),x['sha256']);self.assertEqual(sha(Path(b['source_root'])/x['path']),x['sha256'])
 def test_133_hash_and_scope(self):
  p=OUT/'runs'/RID/'overlay133';d=read(p/'proof.json');self.assertEqual(sha(p/'worker.hash_reconstruction.py'),d['environment_recorded_sha256']);self.assertNotEqual(d['original_snapshot_sha256'],d['reconstruction_sha256']);self.assertTrue(d['original_snapshot_conflict_retained'])
 def test_no_formal_prediction_allowed(self):self.assertTrue(all(not read(self.bases[r['case']]/'model_support.json')['formal_prediction_allowed'] for r in self.rows))
 def test_semantic_RHS_context_and_sources(self):
  for r in self.rows:
   s=self.s(r['case']);n=s['data_store'];self.assertTrue(n['value']['loads']);self.assertTrue(n['value']['context']);self.assertEqual(sha(self.bases[r['case']]/n['source']),n['sha256'])

def main():
 global OUT,RID,ROOT
 p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,required=True);p.add_argument('--run-id',required=True);a=p.parse_args();OUT=a.output_root.resolve();RID=a.run_id;ROOT=Path(__file__).resolve().parents[3]
 r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Stage2Tests));return 0 if r.wasSuccessful() else 1
if __name__=='__main__':raise SystemExit(main())
