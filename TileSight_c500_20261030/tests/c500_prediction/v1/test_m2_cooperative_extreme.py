"""Real8max/min configurations and adversarial semantic/accounting cases."""
import json,re,tempfile,unittest,math
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,MatrixOperation
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class CooperativeExtremeTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows[op+'_'+s+'_'+d]) for op in ('064_reduce_max','065_reduce_min') for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_extreme_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_eight_real_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'cooperative_extreme')
 def test_source_structure_not_case_ID(self):
  b=replace(self.b,identity=replace(self.b.identity,case_id='unrelated_label'));self.assertEqual(extract(b,self.front).rule_receipt.selected_plugin,'cooperative_extreme')
 def test_native_maxnum_NaN_identity(self):
  from tilesight.c500_prediction.compiler_frontend.cpu_memory_audit import Execution
  for b in (self.b,self.bundles[4]):
   ir=extract(b,self.front).execution_ir;run=Execution(ir,{'x':lambda i:math.nan}).run();self.assertEqual(run.mem.read('out',(0,),{'tx':0}),math.inf if b is self.bundles[4] else -math.inf)
 def test_output_alias_to_input(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_input_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_input_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_wrong_workspace_alias_single(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of=None) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_wrong_workspace_alias_multi(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,buffers=tuple(replace(v,alias_of='shared_buf',byte_offset=Expr('const','i64',value=0)) if v.id=='workspace' else v for v in ir.buffers)),b)
 def test_wrong_copy_target(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,buffer_writes=('workspace',),destination_address=replace(n.destination_address,buffer='workspace')))
 def test_wrong_copy_byte_address(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_wrong_private_max_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
 def test_wrong_private_fold_operator(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,expression=replace(n.expression,op='min')))
 def test_wrong_private_fold_count(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=8)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_missing_carry(self):self.rejected(replace(self.ir,dependencies=()))
 def test_wrong_carry_distance(self):self.rejected(replace(self.ir,dependencies=tuple(replace(v,distance=2) for v in self.ir.dependencies)))
 def test_missing_cross_tile_carry(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='row_carry')),b)
 def test_missing_min_input_negation(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='negate_input');self.rejected(replace(ir,nodes=tuple(replace(v,expression=n.expression.args[0]) if v.id==n.id else v for v in ir.nodes)),b)
 def test_wrong_min_restore(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='restore_minimum');self.rejected(replace(ir,nodes=tuple(replace(v,expression=n.expression.args[0]) if v.id==n.id else v for v in ir.nodes)),b)
 def test_wrong_output_leader(self):self.rejected(self.node('output_leader',condition=Expr('const','bool',value=True)))
 def test_wrong_exchange_old(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,old_buffer='acc')))
 def test_wrong_exchange_mask(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_3');self.rejected(self.node(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_barrier_not_multiply_threads(self):
  n=next(n for n in self.ir.nodes if n.id=='private_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_barrier_scope_not_warp(self):
  n=next(n for n in self.ir.nodes if n.id=='private_ready');self.rejected(self.node(n.id,sync=replace(n.sync,scope='warp')))
 def test_wrong_final_merge_participants(self):
  n=next(n for n in self.ir.nodes if n.id=='lane_add_6');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_wrong_work_units(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,work=replace(n.work,unit='bytes')))
 def test_source_sites_not_execution_count(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,work=replace(n.work,source_sites=16)))
 def test_unproved_billing_payload(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','i64',value=0),billing_unit='scalar_evaluations')))
 def test_wrong_pricing_type(self):
  n=next(n for n in self.ir.nodes if n.id=='private_max');self.rejected(self.node(n.id,types=replace(n.types,program_pricing='fp16')))
 def test_hidden_matrix_payload(self):self.rejected(self.node('private_max',matrix=MatrixOperation(16,16,16,False,False,'fp16','fp32','unproved')))
 def test_source_hash_drift_on_domain(self):self.rejected(replace(self.ir,domains=tuple(replace(d,sources=tuple(replace(v,sha256='0'*64) for v in d.sources)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_extra_math(self):
  n=next(n for n in self.ir.nodes if n.id=='initialize_tile_extreme');ir=replace(self.ir,nodes=self.ir.nodes+(replace(n,id='hidden_compute'),));self.rejected(replace(ir,nodes=tuple(replace(v,children=v.children+('hidden_compute',)) if v.id=='thread_region' else v for v in ir.nodes)))
 def test_native_unroll_sites_preserved(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='exchange_0');self.rejected(replace(ir,nodes=tuple(replace(v,sources=n.sources[:1]) if v.id==n.id else v for v in ir.nodes)),b)
 def test_fresh_TIR_max_min_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('"max"','"min"'))
 def test_fresh_C_thread_math(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('max(acc[0], x_f32','max(acc[0] + ((float)threadIdx.x), x_f32'))
 def test_fresh_C_operand_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('max(acc[0], x_f32','min(acc[0], x_f32'))
 def test_fresh_LLVM_extra_compute(self):
  text=self.b.artifact('llvm').payload;target=next(i for fn in self.ir.native_functions for i in fn.instructions if 'llvm.maxnum.f32' in i.callees);self.source_rejected(llvm=text.replace(target.expression_syntax,target.expression_syntax+'\n  %hidden_extra = fadd float %'+target.result+', 1.000000e+00',1))
 def test_program_extra_compute(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  inserted=[False]
  def change(n):
   if isinstance(n,Sequence):
    cs=tuple(change(v) for v in n.children);hit=next((v for v in cs if isinstance(v,Compute)),None)
    if hit and not inserted[0]:inserted[0]=True;return replace(n,children=cs+(replace(hit,op_id='unmapped_extra'),))
    return replace(n,children=cs)
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')
