import unittest,json,importlib.util
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Sequence,Loop,Load
from tilesight.c500_prediction.program_builder.grouped_whole_tile_pipeline import export_program
from tilesight.c500_prediction.program_builder.grouped_whole_tile_pipeline_audit import audit
R=Path(__file__).resolve().parents[4];E=R/'run/150Test_TS_predict_20261030'
@lru_cache(None)
def fixture(dtype):
 p=E/'117_grouped_gemm'/('117_grouped_gemm_s1_d'+dtype)/'prediction_current';ns={};exec(compile((p/'program.py').read_text(),str(p/'program.py'),'exec'),ns);base=ns['build_program']();assert json.loads(json.dumps(program_to_snapshot(base)))==json.loads((p/'program_snapshot.json').read_text());source=export_program((p/'program.py').read_text());scope={};exec(compile(source,'<grouped_variant>','exec'),scope);candidate=scope['build_program']();return base,candidate,source

def change(program,ident,fn):
 def visit(n):
  if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
  if isinstance(n,Loop):return replace(n,body=visit(n.body),prologue=visit(n.prologue)if n.prologue is not None else None,epilogue=visit(n.epilogue)if n.epilogue is not None else None,trip_count=fn(n).trip_count if n.loop_id==ident else n.trip_count)
  return fn(n)if getattr(n,'op_id',None)==ident else n
 l=program.launches[0];return replace(program,launches=(replace(l,body=visit(l.body)),))
class TestGroupedPipeline(unittest.TestCase):
 def test_fp16(self):self.assertEqual(audit(*fixture('1')[:2])['status'],'pass')
 def test_bf16(self):self.assertEqual(audit(*fixture('2')[:2])['status'],'pass')
 def test_original_variant(self):
  for dt in('1','2'):
   b,c,s=fixture(dt);n={};exec(s,n);self.assertEqual(program_to_snapshot(n['build_variant'](**n['ORIGINAL_PARAMETERS'])),program_to_snapshot(c))
 def test_reject_domain(self):
  n={};exec(fixture('1')[2],n)
  with self.assertRaises(ValueError):n['build_variant'](grid=(1024,1,1))
 def test_preserve_first_last(self):
  b,c,_=fixture('1');x={s.op.op_id:s for s in b.op_sites()};y={s.op.op_id:s for s in c.op_sites()}
  for k in('prefetch_B0','load_A_1','last_B_ready','last_A_ready','pipeline_B_ready','pipeline_A_ready'):self.assertEqual(x[k],y[k])
 def test_reject_live_branch(self):
  b,_,s=fixture('1');n={};exec(s,n);bad=change(b,'source_false_prefetch_B_next_zero',lambda x:replace(x,trip_count=1))
  with self.assertRaises(ValueError):n['_grouped_whole_tile_pipeline'](bad)
 def test_reject_work(self):
  b,c,_=fixture('1');bad=change(c,'read_A_fragment',lambda x:replace(x,bytes=x.bytes/2))
  with self.assertRaises(ValueError):audit(b,bad)
 def test_reject_barrier(self):
  b,c,_=fixture('1');bad=change(c,'pipeline_A_ready',lambda x:replace(x,latency_extra_s=1e-9))
  with self.assertRaises(ValueError):audit(b,bad)
 def test_reject_loop(self):
  b,c,_=fixture('1');bad=change(c,'pipeline_main_loop',lambda x:replace(x,trip_count=126))
  with self.assertRaises(ValueError):audit(b,bad)
 def test_reject_cache(self):
  b,c,_=fixture('1');bad=change(c,'load_A_0',lambda x:replace(x,access=replace(x.access,tensor='public_b')))
  with self.assertRaises(ValueError):audit(b,bad)
 def test_reject_order(self):
  b,c,_=fixture('1')
  def walk(n):
   if isinstance(n,Sequence):return replace(n,children=tuple(reversed(n.children)))if n.execution_model=='whole_tile_three_stage_pipeline'else replace(n,children=tuple(walk(x)for x in n.children))
   if isinstance(n,Loop):return replace(n,body=walk(n.body))
   return n
  with self.assertRaises(ValueError):audit(b,replace(c,launches=(replace(c.launches[0],body=walk(c.launches[0].body)),)))
 def test_unrelated_current_examples(self):
  for case in('109_gemm_s1_d1','109_gemm_s1_d2','109_gemm_s2_d1','109_gemm_s2_d2'):
   p=E/'109_gemm'/case/'prediction_current';ns={};exec(compile((p/'program.py').read_text(),str(p/'program.py'),'exec'),ns);self.assertEqual(json.loads(json.dumps(program_to_snapshot(ns['build_program']()))),json.loads((p/'program_snapshot.json').read_text()))
