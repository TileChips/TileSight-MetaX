"""Real8sum/mean archives; cross-layer, source-domain and billing mutants."""
import json,tempfile,re,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,PrimitiveWork
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class CooperativeAdditiveTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows[op+'_'+s+'_'+d]) for op in ('061_reduce_sum','062_reduce_mean') for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_additive_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_eight_actual_archives(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'cooperative_additive')
 def test_source_domains_not_case_name_dispatch(self):
  b=replace(self.b,identity=replace(self.b.identity,case_id='synthetic_unrelated_label'));self.assertEqual(extract(b,self.front).rule_receipt.selected_plugin,'cooperative_additive')
 def test_arg_router_rejects_sum_as_unsupported(self):
  from tilesight.c500_prediction.compiler_frontend.arg_contract import validate_sources
  with self.assertRaises(UnsupportedSyntax):validate_sources(self.b)
 def test_output_alias(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_input_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_wrong_input_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_staged_workspace_must_alias(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of=None) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_slot_workspace_must_not_alias_input(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,buffers=tuple(replace(v,alias_of='x',byte_offset=Expr('const','i64',value=0)) if v.id=='workspace' else v for v in ir.buffers)),b)
 def test_wrong_shared_copy_destination(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,buffer_writes=('workspace',),destination_address=replace(n.destination_address,buffer='workspace')))
 def test_wrong_public_copy_coordinate(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_wrong_fold_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
 def test_wrong_fold_operator(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');self.rejected(self.node(n.id,expression=replace(n.expression,op='mul')))
 def test_wrong_fold_domain(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=8)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_missing_fold_carry(self):self.rejected(replace(self.ir,dependencies=()))
 def test_wrong_carry_distance(self):self.rejected(replace(self.ir,dependencies=tuple(replace(d,distance=2) for d in self.ir.dependencies)))
 def test_wrong_math_precision(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');self.rejected(self.node(n.id,types=replace(n.types,program_pricing='fp16')))
 def test_barrier_participants_not_serial_rounds(self):
  n=next(n for n in self.ir.nodes if n.id=='private_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_wrong_scalar_work_unit(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');self.rejected(self.node(n.id,work=replace(n.work,unit='bytes')))
 def test_wrong_final_merge_participation(self):
  n=next(n for n in self.ir.nodes if n.id=='lane_add_6');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_wrong_issued_vector_bytes(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=8))))
 def test_wrong_DPP_mask(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_3');self.rejected(self.node(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_wrong_DPP_old_value(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,old_buffer='acc')))
 def test_wrong_output_leader(self):self.rejected(self.node('output_leader',condition=Expr('const','bool',value=True)))
 def test_extra_math_node(self):
  n=next(n for n in self.ir.nodes if n.id=='initialize_local_fold');ir=replace(self.ir,nodes=self.ir.nodes+(replace(n,id='hidden_compute'),));self.rejected(replace(ir,nodes=tuple(replace(v,children=v.children+('hidden_compute',)) if v.id=='thread_region' else v for v in ir.nodes)))
 def test_fresh_TIR_sum_max_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('"sum"','"max"'))
 def test_fresh_C_nonzero_thread_math(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('acc[0] = (acc[0] + x_f32','acc[0] = (((float)threadIdx.x) + acc[0] + x_f32'))
 def test_fresh_C_math_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('acc[0] + x_f32','acc[0] - x_f32'))
 def test_fresh_LLVM_math_conflict(self):
  text=self.b.artifact('llvm').payload;m=re.search(r'^  %add61 = fadd[^\n]+',text,re.M);self.assertIsNotNone(m);self.source_rejected(llvm=text.replace(m[0],m[0].replace(' = fadd',' = fsub')))
 def test_fresh_LLVM_extra_compute(self):
  text=self.b.artifact('llvm').payload;m=re.search(r'^  (%add61) = fadd[^\n]+',text,re.M);self.assertIsNotNone(m);self.source_rejected(llvm=text.replace(m[0],m[0]+'\n  %hidden_extra = fadd float '+m[1]+', 1.000000e+00'))
 def test_wrong_mean_factor(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='mean_scale');bad=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=1/2048)));self.rejected(replace(ir,nodes=tuple(replace(v,expression=bad) if v.id==n.id else v for v in ir.nodes)),b)
 def test_slot_carry_cannot_disappear(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,dependencies=tuple(v for v in ir.dependencies if v.id!='slot_carry')),b)
 def test_program_storage_engine_mutation(self):
  from tilesight.modeling.program.contract import Sequence,Loop
  def change(n):
   if getattr(n,'op_id',None)=='input_to_shared':return replace(n,engine='tma')
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v) for v in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')
 def test_native_dynamic_counts_include_true_loop_and_leader_domains(self):
  from tilesight.c500_prediction.compiler_frontend.additive_native_audit import check_native_counts
  for b in self.bundles:
   ir=extract(b,self.front).execution_ir;x=next(v for v in ir.buffers if v.id=='x');N=x.shape[1].value;mean=any(n.id=='mean_scale' for n in ir.nodes);r=check_native_counts(ir,N,N==32768,mean);self.assertEqual(r['native_per_CTA']['fadd'],37120 if N==32768 else 5889);self.assertEqual(r['native_per_CTA']['fmul'],(256 if N==32768 else 1) if mean else 0)
 def test_native_leader_predicate_change_rejected(self):
  from tilesight.c500_prediction.compiler_frontend.additive_native_audit import check_native_counts
  fn=self.ir.native_functions[0];ins=next(i for i in fn.instructions if i.opcode=='icmp' and i.expression_syntax.endswith(', 0'));fn=replace(fn,instructions=tuple(replace(v,expression_syntax=v.expression_syntax.replace('icmp eq','icmp ne')) if v.id==ins.id else v for v in fn.instructions));ir=replace(self.ir,native_functions=(fn,))
  with self.assertRaises(ValueError):check_native_counts(ir,4096,False,False)
