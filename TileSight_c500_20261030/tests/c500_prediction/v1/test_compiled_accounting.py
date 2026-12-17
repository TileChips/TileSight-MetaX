"""Real archived positive cases and independent mutation/rejection gates."""
import unittest,json,sys,copy
from pathlib import Path
from dataclasses import replace
from functools import lru_cache
R=Path('/data/c500/c500_learning');C=R/'run/ts_c500_gemm_conv_pool_gt50_20261108_251bf93d';sys.path.insert(0,str(C));sys.path.insert(0,str(R/'TileSight_c500_20261030'))
from support import bundle_for,E
from tilesight import program_to_snapshot
from tilesight.modeling.program.contract import Sequence,Loop,Load,Sync
from tilesight.c500_prediction.execution_ir.schema import decode,Expr
from tilesight.c500_prediction.execution_ir.compiled_accounting import lane_masks
from tilesight.c500_prediction.compiler_frontend.compiled_accounting import make_plan
from tilesight.c500_prediction.compiler_frontend.compiled_accounting_audit import source_audit,program_audit
from tilesight.c500_prediction.program_builder.compiled_accounting import build_accounted,native_view
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.api import build,export
from tilesight.c500_prediction.unified_workflow.api import check_export
ROWS={r['case']:r for r in json.loads((C/'STRUCTURAL_SCOPE33.json').read_text())}
@lru_cache(None)
def fixture(case):
 r=ROWS[case];p=E/r['current_package'];b=bundle_for(r);ir=decode(json.loads((p/'execution_ir.json').read_text()));raw=json.loads((p/'build_configuration.json').read_text());cfg=BuildConfig(projection_rules=tuple(raw['projection_rules']),cost_policy_version=raw['cost_policy_version']);plan=make_plan(b,ir);result=build_accounted(ir,cfg,plan);return b,ir,cfg,plan,result

def change(n,func):
 n=func(n)
 if isinstance(n,Sequence):return replace(n,children=tuple(change(c,func)for c in n.children))
 if isinstance(n,Loop):return replace(n,body=change(n.body,func),prologue=change(n.prologue,func),epilogue=change(n.epilogue,func))
 return n

def corrupt_program(result,func):
 p=result.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body,func))for l in p.launches));return replace(result,built=replace(result.built,program=p))
class CompiledAccounting(unittest.TestCase):
 def assert_gates(self,case):
  b,ir,cfg,plan,result=fixture(case);sa=source_audit(b,ir,result);self.assertEqual(sa['status'],'pass',sa);pa=program_audit(ir,result);self.assertEqual(pa['status'],'pass',pa);self.assertEqual(check_export(export(result.built, __import__('tilesight.c500_prediction.program_builder.contracts',fromlist=['ExportConfig']).ExportConfig()).source,result.built.program)['status'],'pass');return b,ir,cfg,plan,result
 def test_01_actual_maxpool_native_owner(self):
  *_,p,r=self.assert_gates('144_max_pool2d_s1_d1');self.assertTrue(p['native_regions']);self.assertEqual(r.original_ir.native_functions,r.billing_ir.native_functions)
 def test_02_actual_adaptive_four_participants(self):
  *_,p,r=self.assert_gates('150_adaptive_max_pool2d_s1_d1');self.assertEqual([v['participants']for v in p['native_regions']],[4]);self.assertEqual(len(r.billing_ir.dependencies),len(r.original_ir.dependencies))
 def test_03_actual_tail_chunk_widths_and_bytes(self):
  *_,p,r=self.assert_gates('150_adaptive_max_pool2d_s2_d1');self.assertEqual(p['chunks'][0]['chunk_counts'],[128,16]);self.assertEqual([v['participants']for v in p['native_regions']],[128,16])
  totals={}
  def walk(n,m=1):
   if isinstance(n,Loop):walk(n.body,m*n.trip_count)
   elif isinstance(n,Sequence):
    for c in n.children:walk(c,m)
   elif getattr(n,'destination',None)=='global':totals[n.op_id]=n.bytes*m
  walk(r.built.program.launches[0].body);self.assertEqual(sum(v for k,v in totals.items()if k.startswith('store_adaptive_value')),144*2);self.assertEqual(sum(v for k,v in totals.items()if k.startswith('store_adaptive_index')),144*8)
 def test_04_actual_average_proved_guards(self):
  *_,p,r=self.assert_gates('149_adaptive_avg_pool2d_s2_d2');self.assertEqual({v['node']for v in p['guards']},{'bin_guard','output_guard'});self.assertTrue(p['native_regions'])
 def test_05_matrix_independent_buffers(self):
  *_,p,r=self.assert_gates('109_gemm_s1_d2');self.assertTrue(p['matrix_phases']);self.assertEqual(r.billing_ir,r.original_ir);self.assertTrue(any(isinstance(s.op,Load)and len(s.op.reads)==len(s.op.writes)==2 for s in r.built.program.op_sites()))
 def test_06_conv_operand_phase(self):
  *_,p,r=self.assert_gates('129_conv1d_s1_d1');self.assertTrue(p['matrix_phases']);self.assertFalse(p['native_regions'])
 def test_07_depthwise_incomplete_value_region_stays_default(self):
  _,ir,cfg,p,r=fixture('132_depthwise_conv2d_s1_d2');self.assertEqual(p['mode'],'unchanged');self.assertEqual(program_to_snapshot(r.built.program),program_to_snapshot(build(ir,cfg).program))
 def test_08_original_hash_mismatch_refused(self):
  _,ir,cfg,p,_=fixture('144_max_pool2d_s1_d1');bad=copy.deepcopy(p);bad['source_IR_sha256']='0'*64
  with self.assertRaises(ValueError):build_accounted(ir,cfg,bad)
 def test_09_native_count_tamper_refused(self):
  b,ir,cfg,p,r=fixture('144_max_pool2d_s1_d1');bad=copy.deepcopy(p);bad['native_regions'][0]['primitive_work'][0]['numerator']+=1;other=build_accounted(ir,cfg,bad);self.assertEqual(source_audit(b,ir,other)['status'],'failed')
 def test_10_native_duplicate_source_refused(self):
  b,ir,cfg,p,r=fixture('144_max_pool2d_s1_d1');bad=copy.deepcopy(p);w=bad['native_regions'][0]['primitive_work'][0];w['source_instructions'].append(w['source_instructions'][0]);other=build_accounted(ir,cfg,bad)if False else replace(r,plan=bad);self.assertEqual(source_audit(b,ir,other)['status'],'failed')
 def test_11_chunk_domain_tamper_refused(self):
  b,ir,cfg,p,r=fixture('150_adaptive_max_pool2d_s2_d1');ds=list(r.billing_ir.domains);i=next(i for i,d in enumerate(ds)if d.id.endswith('__chunk1'));ds[i]=replace(ds[i],extent=Expr('const','i64',value=15));other=replace(r,billing_ir=replace(r.billing_ir,domains=tuple(ds)));self.assertEqual(source_audit(b,ir,other)['status'],'failed')
 def test_12_missing_barrier_refused(self):
  _,ir,_,_,r=fixture('150_adaptive_max_pool2d_s1_d1');other=corrupt_program(r,lambda n:replace(n,children=tuple(c for c in n.children if not isinstance(c,Sync)))if isinstance(n,Sequence)else n);self.assertEqual(program_audit(ir,other)['status'],'failed')
 def test_13_phase_byte_loss_refused(self):
  _,ir,_,p,r=fixture('109_gemm_s1_d2');ids={v['id']for v in p['matrix_phases']};other=corrupt_program(r,lambda n:replace(n,bytes=n.bytes-8)if isinstance(n,Load)and n.op_id in ids else n);self.assertEqual(program_audit(ir,other)['status'],'failed')
 def test_14_phase_buffer_loss_refused(self):
  _,ir,_,p,r=fixture('109_gemm_s1_d2');ids={v['id']for v in p['matrix_phases']};other=corrupt_program(r,lambda n:replace(n,writes=n.writes[:1])if isinstance(n,Load)and n.op_id in ids else n);self.assertEqual(program_audit(ir,other)['status'],'failed')
 def test_15_source_expression_tamper_refused(self):
  b,ir,cfg,p,r=fixture('144_max_pool2d_s1_d1');nodes=list(r.billing_ir.nodes);i=next(i for i,n in enumerate(nodes)if n.kind=='math');nodes[i]=replace(nodes[i],expression=Expr('const','fp32',value=0.));other=replace(r,billing_ir=replace(r.billing_ir,nodes=tuple(nodes)));self.assertEqual(source_audit(b,ir,other)['status'],'failed')
if __name__=='__main__':unittest.main()
