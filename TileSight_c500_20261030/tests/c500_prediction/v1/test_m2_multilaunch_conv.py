"""Original measured-core pipelines, exact auxiliary context and corruption gates."""
import json,unittest,copy
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.pipeline_contract import model
from tilesight.c500_prediction.compiler_frontend.pipeline_auxiliary import prove as auxiliary
from tilesight.c500_prediction.compiler_frontend.pipeline_spatial import packet_coordinates
from tilesight.c500_prediction.compiler_frontend.pipeline_audit import epilogue_counts
from tilesight.c500_prediction.compiler_frontend.native_thread_paths import reach,UNKNOWN
from tilesight.c500_prediction.compiler_frontend.integer_arrays import integer_callable
from tilesight.c500_prediction.compiler_frontend.parsers.stage_selection import select
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_remaining30_pipeline_20261106_c91f6a20'
class MultilaunchTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((C/'case_selection.json').read_text())['cases'];cls.bs=[bundle(r)for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bs];cls.b=cls.bs[0];cls.ir=cls.irs[0]
 def reject(self,ir,b=None):
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(a.status,'failed',a);self.assertTrue(a.diagnostics)
 def changed(self,ir,key,**kw):return replace(ir,nodes=tuple(replace(n,**kw)if n.id==key else n for n in ir.nodes))
 def test_all_six_original_static_chains(self):
  for b in self.bs:
   f,ea,p,pa,e,xa=prepare(b,FRONT,BUILD);self.assertEqual(ea.status,'pass',ea.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(xa['status'],'pass');self.assertIn('def build_program',e.source)
 def test_actual_core_is_third_not_last_for_four_stage_case(self):
  s=select(self.bs[2]);self.assertEqual(len(s.stages),4);self.assertEqual(s.core.ordinal,2);self.assertEqual(s.core.grid,(1,49,1));self.assertEqual(s.stages[-1].grid,(25,64,1));self.assertNotEqual(s.core.symbol,s.stages[-1].symbol)
  b=self.bs[2];cfg=b.artifact('actual_config');payload=copy.deepcopy(cfg.payload);payload['core_symbol']=s.stages[-1].symbol;bad=replace(b,artifacts=tuple(replace(a,payload=payload)if a.id==cfg.id else a for a in b.artifacts))
  with self.assertRaises(ValueError):select(bad)
 def test_roundtrip_true_FP32_matrix_and_bias_types(self):
  for ir in self.irs:
   self.assertEqual(ir,ExecutionIR.from_json(ir.to_json()));mat=next(n for n in ir.nodes if n.matrix);self.assertEqual(mat.matrix.accumulation_dtype,'fp32');self.assertEqual(mat.expression.dtype,'fp32');self.assertEqual(mat.types.mathematical,'fp32')
  n=next(n for n in self.ir.nodes if n.matrix);self.reject(self.changed(self.ir,n.id,types=replace(n.types,mathematical='fp16')));n=next(n for n in self.ir.nodes if '_sum_bias_'in n.id);self.reject(self.changed(self.ir,n.id,expression=replace(n.expression,dtype='fp16')))
 def test_materialized_inputs_and_core_output_are_distinct_public_identities(self):
  for b,ir in zip(self.bs,self.irs):
   data,p=model(b);bs={v.id:v for v in ir.buffers}
   for name in(p['x_materialized'],p['weight_materialized']):self.assertIsNone(bs[name].alias_of)
   self.assertEqual(bs['weight_flat'].alias_of,p['weight_materialized'])
   if p['rank']==3:self.assertIsNone(bs['out_ndhwc'].alias_of);self.assertEqual(bs['out_flat'].alias_of,'out_ndhwc')
  for name,alias in(('x_nhwc','x'),('weight_krsc','weight'),('out','x')):self.reject(replace(self.ir,buffers=tuple(replace(b,alias_of=alias,byte_offset=Expr('const','i64',value=0))if b.id==name else b for b in self.ir.buffers)))
 def test_actual_shared_arena_views_and_peak_size(self):
  bs={v.id:v for v in self.ir.buffers};self.assertEqual(bs['data_shared'].alias_of,'out_shared');self.assertEqual(bs['data_shared'].byte_offset.value,0);self.assertEqual(bs['weight_shared'].byte_offset.value,4096)
  self.reject(replace(self.ir,buffers=tuple(replace(v,byte_offset=Expr('const','i64',value=0))if v.id=='weight_shared'else v for v in self.ir.buffers)))
 def test_main_tail_serial_counts_carries_and_barrier_units(self):
  for b,ir,K in zip(self.bs,self.irs,(18,18,54,54,576,576)):
   self.assertEqual(next(d for d in ir.domains if d.id=='main_K').extent.value,K-1);self.reject(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='main_to_tail_carry')),b)
  n=next(n for n in self.ir.nodes if n.id=='main_operands_ready');self.reject(self.changed(self.ir,n.id,work=replace(n.work,domains=('main_K','threads'))));self.reject(replace(self.ir,domains=tuple(replace(d,kind='parallel_group')if d.id=='main_K'else d for d in self.ir.domains)))
 def test_prefill_next_and_tail_addresses_and_vector_widths(self):
  packets=[n for n in self.ir.nodes if n.kind=='read'and n.address.buffer=='x_nhwc'];self.assertTrue(any(n.work.per_invocation.value==16 for n in packets));self.assertTrue(any(n.work.per_invocation.value==2 for n in packets));n=packets[-1];self.reject(self.changed(self.ir,n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))));self.reject(self.changed(self.ir,n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=32))))
 def test_native_static_add_clones_not_all_thread_executions(self):
  for b,ir in zip(self.bs[:2],self.irs[:2]):
   data,p=model(b);r=epilogue_counts(ir,data,p);self.assertEqual(r['native_fadd_static_sites'],80);self.assertEqual(r['native_fadd_thread_evaluations'],64*256)
  n=next(n for n in self.ir.nodes if '_sum_bias_'in n.id);self.reject(self.changed(self.ir,n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=2))))
 def test_auxiliary_checker_rejects_value_change_without_frontend_fixture(self):
  data,p=model(self.b);by,t,m,h,ll,r=data;a=by['compile_input'];old='] = x[';self.assertIn(old,a.payload);bad=dict(by);bad['compile_input']=replace(a,payload=a.payload.replace(old,'] = weight[',1))
  with self.assertRaises(ValueError):auxiliary((bad,t,m,h,ll,r),p)
 def test_auxiliary_native_load_store_identity_rejects_mutation(self):
  data,p=model(self.b);stage=p['selection'].stages[0];native=copy.deepcopy(stage.native);fn=native['reachable'][0];load=next(v for v in fn['instructions']if v['opcode']=='load');load['opcode']='xor';badstage=replace(stage,native=native);badp={**p,'selection':replace(p['selection'],stages=(badstage,*p['selection'].stages[1:]))}
  with self.assertRaises(ValueError):auxiliary(data,badp)
 def test_complete_core_coordinate_checker_rejects_nonzero_thread_address(self):
  data,p=model(self.b);bad={**p,'projection':{**p['projection'],'MACA':p['projection']['MACA'].replace('x_nhwc +','x_nhwc + 1 +',1)}}
  with self.assertRaises((ValueError,SyntaxError)):packet_coordinates(data,bad)
 def test_all_typed_fields_extra_work_and_source_conflicts_fail(self):
  n=next(n for n in self.ir.nodes if n.matrix);self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unmapped_mma'),)));f=self.ir.native_functions[0];self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]),)))
  for key,old,new in(('compile_input','k_iter < 17','k_iter < 16'),('tir','T.serial(18','T.serial(17'),('host','void* out_nchw =','void* out_nchw_wrong =')):
   raw=self.b.artifact(key);self.assertIn(old,raw.payload);bad=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1))if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,bad)
 def test_pure_coordinate_closure_never_reads_memory(self):
  self.assertEqual(integer_callable(Expr('add','i64',(Expr('symbol','i64',symbol='tx'),Expr('const','i64',value=7))))({'tx':3}),10)
  with self.assertRaises(ValueError):integer_callable(Expr('load','i32',(),buffer='runtime'))
 def test_official_program_engine_and_output_space_corruptions_rejected(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
  built=build(self.ir,BUILD)
  def change(n,mode):
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v,mode)for v in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body,mode))
   if mode=='memory'and isinstance(n,Load):return replace(n,engine='tma')
   if mode=='matrix'and isinstance(n,Compute)and n.engine=='tensor':return replace(n,engine='cuda')
   return n
  for mode in('memory','matrix'):
   bad=replace(built.program,launches=tuple(replace(l,body=change(l.body,mode))for l in built.program.launches));self.assertEqual(audit_program(self.ir,replace(built,program=bad)).status,'failed')
