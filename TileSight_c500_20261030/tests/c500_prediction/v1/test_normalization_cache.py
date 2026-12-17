"""Real source archives and hostile cache-identity/Program mutations; no analyze."""
import copy,importlib.util,json,sys,unittest
from pathlib import Path
from dataclasses import replace
R=Path('/data/c500/c500_learning');C=R/'run/ts_c500_normalization_cache16_20261112_6f4a09c3';T=R/'TileSight_c500_20261030';sys.path.insert(0,str(T));sys.path.insert(0,str(C/'code'))
import tilesight
def no_analyze(*a,**kw):raise AssertionError('no analyze in static tests')
tilesight.analyze=no_analyze
from test_sources_probe import Bundle
from tilesight.c500_prediction.execution_ir.schema import decode,Expr
from tilesight.c500_prediction.compiler_frontend.normalization_cache import make_cache_plan
from tilesight.c500_prediction.compiler_frontend.normalization_cache_audit import audit_cache_sources,audit_cache_program
from tilesight.c500_prediction.program_builder.normalization_cache import export_cache_program
from tilesight.c500_prediction.unified_workflow.cpu_prediction import configuration
rows=json.loads((C/'SCOPE16.json').read_text())
class CacheTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.items={}
  for row in rows:
   b=R/'run/150Test_TS_predict_20261030'/row['current_package'];i=decode(json.loads((b/'execution_ir.json').read_text()));bundle=Bundle(b);p=make_cache_plan(i);ns={};source=(b/'program.py').read_text();exec(compile(source,'<old>','exec'),ns);old=ns['build_program']();src=export_cache_program(source,p);ns={};exec(compile(src,'<new>','exec'),ns);new=ns['build_program']();cls.items[row['case']]=(bundle,i,p,old,new)
 def sample(self):return self.items[rows[0]['case']]
 def mutated(self,fn):
  b,i,p,o,n=self.sample();p=copy.deepcopy(p);fn(p)
  with self.assertRaises((ValueError,KeyError,TypeError)):audit_cache_sources(b,i,p)
 def test_reject_channel_row_axis(self):self.mutated(lambda p:p['accesses']['load_weight']['work_axes'].append('bx'))
 def test_reject_channel_alias(self):
  b,i,p,o,n=self.sample();bs=tuple(replace(x,alias_of='x')if x.id=='weight'else x for x in i.buffers)
  with self.assertRaises(ValueError):make_cache_plan(replace(i,buffers=bs))
 def test_reject_hidden_target_latency(self):self.mutated(lambda p:p.update(target_latency_us=1.))
 def test_reject_numeric_policy(self):self.mutated(lambda p:p.update(numeric_cost_changes=True))
 def test_reject_missing_site(self):self.mutated(lambda p:p['accesses'].pop('load_weight'))
 def test_reject_wrong_transaction_bytes(self):self.mutated(lambda p:p['accesses']['load_weight'].update(transaction_bytes=1.))
 def test_reject_wrong_allocation(self):self.mutated(lambda p:p['accesses']['load_weight'].update(allocation_bytes=1.))
 def test_reject_masked_extent(self):self.mutated(lambda p:p['accesses']['load_weight'].update(valid_shape=[1]))
 def test_reject_loop_trip(self):self.mutated(lambda p:p['accesses']['load_weight'].update(source_loop_trips=2))
 def test_reject_request_multiplicity(self):self.mutated(lambda p:p['accesses']['load_weight']['work']['actual_executions'].update(value=1))
 def test_reject_source_reference(self):self.mutated(lambda p:p['accesses']['load_weight']['sources'][0].update(sha256='0'*64))
 def test_reject_llvm_parameter_row_dependence(self):
  b,i,p,o,n=self.sample();v=copy.copy(b);v.payload=dict(b.payload);v.payload['llvm']=v.payload['llvm'].replace('%weight.coerce, i64 %91','%weight.coerce, i64 %2',1)
  self.assertNotEqual(v.payload['llvm'],b.payload['llvm'])
  with self.assertRaises(ValueError):audit_cache_sources(v,i,p)
 def test_reject_maca_row_dependence(self):
  b,i,p,o,n=self.sample();v=copy.copy(b);v.payload=dict(b.payload);v.payload['compile_input']=v.payload['compile_input'].replace('weight + (','weight + ((((int)blockIdx.x) * 4096) + ',1)
  with self.assertRaises((ValueError,SyntaxError)):audit_cache_sources(v,i,p)
 def test_reject_tir_row_dependence(self):
  b,i,p,o,n=self.sample();v=copy.copy(b);v.payload=dict(b.payload);v.payload['tir']=v.payload['tir'].replace('weight[j]','weight[j + bx]',1)
  with self.assertRaises(ValueError):audit_cache_sources(v,i,p)
 def test_reject_launch_change(self):
  b,i,p,o,n=self.sample();l=n.launches[0]
  with self.assertRaises(ValueError):audit_cache_program(o,replace(n,launches=(replace(l,metadata=dict(l.metadata)|{'unexpected_math_policy':1}),)),p)
 def test_configuration_only_allowed_cache_delta(self):
  b,i,p,o,n=self.sample();q=T/'tools/c500_profile.py';s=importlib.util.spec_from_file_location('norm_test_c500',q);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);arch,_=m.load_c500();old_opts,old_ctx=configuration(o,arch);new_opts,new_ctx=configuration(n,arch)
  self.assertEqual(replace(new_opts,cache='none'),old_opts);paths={x.path for x in n.op_sites()if getattr(x.op,'access',None)is not None};self.assertEqual(new_ctx.traffic_assumptions,tuple(v for v in old_ctx.traffic_assumptions if v[0]not in paths));self.assertEqual(replace(new_ctx,traffic_assumptions=old_ctx.traffic_assumptions,label=old_ctx.label),old_ctx)
 def test_all12_current_GEMM_configurations_unchanged(self):
  from dataclasses import asdict
  q=T/'tools/c500_profile.py';s=importlib.util.spec_from_file_location('gemm_default_regression_c500',q);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);arch,_=m.load_c500()
  index=json.loads((R/'run/150Test_TS_predict_20261030/current_prediction_index.json').read_text());gemms=[r for r in index['cases']if r['operator'].startswith(('109_','114_','117_','120_'))];self.assertEqual(len(gemms),12)
  for row in gemms:
   with self.subTest(case=row['case']):
    b=R/'run/150Test_TS_predict_20261030'/row['current_package'];ns={};exec(compile((b/'program.py').read_text(),str(b/'program.py'),'exec'),ns);o,c=configuration(ns['build_program'](),arch);f=json.loads((b/'configuration.json').read_text());self.assertEqual(json.loads(json.dumps(asdict(o))),f['options']);self.assertEqual(json.loads(json.dumps(asdict(c))),f['context'])
for row in rows:
 def positive(self,key=row['case']):
  b,i,p,o,n=self.items[key];self.assertEqual(audit_cache_sources(b,i,p)['status'],'pass');self.assertEqual(audit_cache_program(o,n,p)['status'],'pass')
 setattr(CacheTests,'test_real_'+row['case'],positive)
if __name__=='__main__':unittest.main()
