"""Real24 compiler archives, physical identity mutations and prior cache regressions."""
import copy,importlib.util,json,sys,unittest
from pathlib import Path
from dataclasses import replace,asdict
R=Path('/data/c500/c500_learning');T=R/'TileSight_c500_20261030';C=R/'run/ts_c500_reduction_cache24_20261112_508a7c2e'
sys.path.insert(0,str(T));sys.path.insert(0,str(C/'code'))
import tilesight
tilesight.analyze=lambda *a,**k:(_ for _ in()).throw(AssertionError('no analyze in source tests'))
from test_sources_probe import Bundle
from tilesight.c500_prediction.execution_ir.schema import decode
from tilesight.c500_prediction.compiler_frontend.reduction_cache import make_cache_plan
from tilesight.c500_prediction.compiler_frontend.reduction_cache_audit import audit_cache_sources,audit_cache_program
from tilesight.c500_prediction.program_builder.reduction_cache import export_cache_program
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
rows=json.loads((C/'SCOPE24.json').read_text())
class CacheTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.items={}
  for row in rows:
   b=R/'run/150Test_TS_predict_20261030'/row['current_package'];i=decode(json.loads((b/'execution_ir.json').read_text()));p=make_cache_plan(i);ns={};source=(b/'program.py').read_text();exec(compile(source,str(b/'program.py'),'exec'),ns);old=ns['build_program']();src=export_cache_program(source,p);ns={};exec(compile(src,'<cache>','exec'),ns);new=ns['build_program']();cls.items[row['case']]=(Bundle(b),i,p,old,new)
 def sample(self):return self.items['063_reduce_prod_s1_d1']
 def bad(self,change,key='063_reduce_prod_s1_d1'):
  b,i,p,o,n=self.items[key];p=copy.deepcopy(p);change(p)
  with self.assertRaises((ValueError,KeyError,TypeError)):audit_cache_sources(b,i,p)
 def test_reject_same_name_disjoint_chunk_reuse(self):self.bad(lambda p:p['accesses']['next_tile_load'].update(tensor=p['accesses']['first_tile_load']['tensor']))
 def test_reject_second_pass_wrong_tile_axis(self):self.bad(lambda p:p['accesses']['p2_load_tile'].update(work_axes=['bx']),'072_reduce_var_s2_d1')
 def test_reject_second_pass_as_separate_tensor(self):self.bad(lambda p:p['accesses']['p2_load_tile'].update(tensor='x_second_pass'),'072_reduce_var_s2_d1')
 def test_reject_fake_loop_count(self):self.bad(lambda p:p['accesses']['next_tile_load'].update(source_loop_trips=2))
 def test_reject_fake_offset(self):self.bad(lambda p:p['accesses']['next_tile_load'].update(byte_start_at_row0_tile0=0))
 def test_reject_hidden_target(self):self.bad(lambda p:p.update(target_latency_us=1.))
 def test_reject_changed_numeric_policy(self):self.bad(lambda p:p.update(numeric_cost_changes=True))
 def test_reject_missing_site(self):self.bad(lambda p:p['accesses'].pop('first_tile_load'))
 def test_reject_wrong_allocation(self):self.bad(lambda p:p['accesses']['first_tile_load'].update(allocation_bytes=8192.))
 def test_reject_wrong_bytes(self):self.bad(lambda p:p['accesses']['first_tile_load'].update(transaction_bytes=1.))
 def test_reject_mask(self):self.bad(lambda p:p['accesses']['first_tile_load'].update(valid_shape=[1,1]))
 def test_reject_reference_change(self):self.bad(lambda p:p['accesses']['first_tile_load']['sources'][0].update(sha256='0'*64))
 def test_reject_root_alias(self):
  b,i,p,o,n=self.items['078_softmax_s1_d1'];bs=tuple(replace(x,alias_of='public_y')if x.id=='x'else x for x in i.buffers)
  with self.assertRaises(ValueError):make_cache_plan(replace(i,buffers=bs))
 def test_reject_nonzero_root_offset(self):
  b,i,p,o,n=self.items['078_softmax_s1_d1'];bs=tuple(replace(x,byte_offset=replace(x.byte_offset,value=2))if x.id=='x'else x for x in i.buffers)
  with self.assertRaises(ValueError):make_cache_plan(replace(i,buffers=bs))
 def test_reject_sources_tir_maca_llvm(self):
  b,i,p,o,n=self.sample()
  for key in ('tir','compile_input','llvm'):
   v=copy.copy(b);v.payload={**b.payload,key:b.payload[key]+'\n '}
   with self.subTest(artifact=key),self.assertRaises(ValueError):audit_cache_sources(v,i,p)
 def test_reject_unrelated_program_metadata(self):
  b,i,p,o,n=self.sample();l=n.launches[0]
  with self.assertRaises(ValueError):audit_cache_program(o,replace(n,launches=(replace(l,metadata=dict(l.metadata)|{'target_fit':1}),)),p)
 def test_prior12GEMM_and16Normalization_configuration_unchanged(self):
  spec=importlib.util.spec_from_file_location('cache_regression_c500',T/'tools/c500_profile.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);arch,_=m.load_c500()
  index=json.loads((C/'BASELINE_INDEX378.json').read_text());selected=[r for r in index['cases']if r['operator'].startswith(('109_','114_','117_','120_','087_','089_','091_','092_'))];self.assertEqual(len(selected),28)
  for row in selected:
   b=R/'run/150Test_TS_predict_20261030'/row['current_package'];ns={};exec(compile((b/'program.py').read_text(),str(b/'program.py'),'exec'),ns);op,ct=configuration(ns['build_program'](),arch);expected=json.loads((b/'configuration.json').read_text())
   with self.subTest(case=row['case']):self.assertEqual(json.loads(json.dumps(asdict(op))),expected['options']);self.assertEqual(json.loads(json.dumps(asdict(ct))),expected['context'])
for row in rows:
 def positive(self,key=row['case']):
  b,i,p,o,n=self.items[key];self.assertEqual(audit_cache_sources(b,i,p)['status'],'pass');self.assertEqual(audit_cache_program(o,n,p)['status'],'pass')
 setattr(CacheTests,'test_real_'+row['case'],positive)
if __name__=='__main__':unittest.main()
