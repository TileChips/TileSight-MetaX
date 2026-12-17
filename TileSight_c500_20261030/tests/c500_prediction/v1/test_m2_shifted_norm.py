"""Four archived nonpadded two-moment rows, source/view/phase/cost counterexamples."""
import json,tempfile,unittest,copy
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
class ShiftedNormTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows[op+'_s1_'+d]) for op in ('095_group_norm_fwd','097_instance_norm_fwd') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def buffer(self,key,**kw):return replace(self.ir,buffers=tuple(replace(b,**kw) if b.id==key else b for b in self.ir.buffers))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_shifted_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_four_real_archived_originals(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'shifted_two_moment_affine')
 def test_structural_not_case_name(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='renamed')),self.front).rule_receipt.selected_plugin,'shifted_two_moment_affine')
 def test_public_y_wrong_alias(self):self.rejected(self.buffer('public_y',alias_of='public_x',byte_offset=Expr('const','i64',value=0)))
 def test_core_y_wrong_public_parent(self):self.rejected(self.buffer('y',alias_of='public_x'))
 def test_original_NCHW_shape(self):self.rejected(self.buffer('public_x',shape=(Expr('const','i64',value=1048576),),strides=(Expr('const','i64',value=1),)))
 def test_original_stride(self):self.rejected(self.buffer('public_x',strides=tuple(Expr('const','i64',value=1) for _ in range(4))))
 def test_core_view_identity(self):self.rejected(self.buffer('x',identity='public_input'))
 def test_nonzero_core_offset(self):self.rejected(self.buffer('x',byte_offset=Expr('const','i64',value=2)))
 def test_view_source_proof_cannot_be_removed(self):self.rejected(self.buffer('public_x',sources=()))
 def test_same_scratch_lifetime_alias(self):self.rejected(self.buffer('workspace',alias_of=None))
 def test_two_carry_dependencies(self):self.rejected(replace(self.ir,dependencies=self.ir.dependencies[:1]))
 def test_wrong_private_RV_order(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_private_add');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],replace(n.expression.args[1],args=(Expr('const','i64',value=0),))))))
 def test_wrong_centered_math(self):
  n=next(n for n in self.ir.nodes if n.id=='center_input');self.rejected(self.node(n.id,expression=replace(n.expression,op='add')))
 def test_wrong_square_dependency(self):
  n=next(n for n in self.ir.nodes if n.id=='square_centered');self.rejected(self.node(n.id,expression=replace(n.expression,op='add')))
 def test_second_private_loop_extent(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=31)) if d.id=='p2_private_fold' else d for d in self.ir.domains)))
 def test_vector_load_is_not_four_adjacent_channels(self):
  n=next(n for n in self.ir.nodes if n.id=='load_output_weight');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=8))))
 def test_channel_cannot_be_zero(self):
  n=next(n for n in self.ir.nodes if n.id=='load_output_bias');self.rejected(self.node(n.id,address=replace(n.address,indices=(Expr('const','i64',value=0),))))
 def test_second_helper_reads_first_acc(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_workspace_store_0');self.rejected(self.node(n.id,buffer_reads=('acc',),address=replace(n.address,buffer='acc')))
 def test_exchange_old_value_mask(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_second_helper_lane_support_duplicate_phase(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_lane_identity_support');first=next(n for n in self.ir.nodes if n.id=='p1_lane_identity_support');self.rejected(self.node(n.id,native_support=first.native_support))
 def test_lane_support_hidden_compute(self):self.rejected(self.node('p1_lane_identity_support',expression=Expr('const','fp32',value=1.)))
 def test_barrier_count_not_thread_multiplied(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_private_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_two_helper_order(self):
  n=next(n for n in self.ir.nodes if n.id=='thread_region');ch=list(n.children);p=ch.index('p2_private_ready');ch[p],ch[p+1]=ch[p+1],ch[p];self.rejected(self.node(n.id,children=tuple(ch)))
 def test_mean_denominator(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_mean');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=1./1024)))))
 def test_native_first_square_zero_add_is_not_reintroduced(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_private_add');w=n.primitive_work[0];self.rejected(self.node(n.id,primitive_work=(replace(w,numerator=w.numerator+1),*n.primitive_work[1:])))
 def test_native_output_denominator(self):
  n=next(n for n in self.ir.nodes if n.id=='output_value');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],denominator=1),*n.primitive_work[1:])))
 def test_native_public_rsqrt_wrong_engine(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_rstd');work=tuple(replace(w,engine='cuda') if w.engine=='sfu' else w for w in n.primitive_work);self.assertNotEqual(work,n.primitive_work);self.rejected(self.node(n.id,primitive_work=work))
 def test_native_output_codec_cannot_disappear(self):self.rejected(self.node('output_value',primitive_work=()))
 def test_primitive_ownership_cannot_overlap(self):
  n=next(n for n in self.ir.nodes if n.id=='center_input');other=next(n for n in self.ir.nodes if n.id=='square_centered');self.rejected(self.node(n.id,primitive_work=other.primitive_work))
 def test_missing_samecase_inherited_parent(self):
  b=self.bundles[2];b=replace(b,artifacts=tuple(a for a in b.artifacts if a.id!='wrapper_norm_parent'))
  with self.assertRaises(UnsupportedSyntax):extract(b,self.front)
 def test_fresh_TIR_nonzero_thread(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('v * v','v * v + T.Cast("float32", tx)'))
 def test_fresh_C_nonzero_thread(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('acc[0] /','(acc[0] + ((float)threadIdx.x)) /',1))
 def test_fresh_LLVM_math_conflict(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fmul contract float','fadd contract float',1))
 def test_program_hidden_compute_rejected(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  inserted=[False]
  def change(n):
   if isinstance(n,Sequence):
    cs=tuple(change(c) for c in n.children);hit=next((c for c in cs if isinstance(c,Compute)),None)
    if hit and not inserted[0]:inserted[0]=True;return replace(n,children=cs+(replace(hit,op_id='unmapped_extra'),))
    return replace(n,children=cs)
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertTrue(inserted[0]);self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')

class PaddedShiftedNormTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['097_instance_norm_fwd_s2_'+d]) for d in ('d1','d2')];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.results=[prepare(b,cls.front,cls.config) for b in cls.bundles]
 def rejected(self,ir,b):
  try:validate_ir(ir)
  except IRValidationError:return
  result=audit_evidence(b,ir,ir.alignments);self.assertNotEqual(result.status,'pass');self.assertTrue(result.diagnostics)
 def test_both_real_padded_dtypes_complete_all_cpu_gates(self):
  for front,audit,built,pa,exported,ea in self.results:
   self.assertEqual((front.status,audit.status,built.status,pa.status,ea['status']),('extracted','pass','built','pass','pass'));self.assertEqual(front.rule_receipt.selected_plugin,'shifted_two_moment_affine')
 def test_valid_and_padded_work_are_separate_counts(self):
  for _front,audit,built,_pa,_exported,_ea in self.results:
   ir=_front.execution_ir;self.assertEqual(audit.status,'pass');counts={n.id:(n.work.unit,tuple(n.work.domains),tuple(n.work.incorporated_domains),n.work.actual_executions.value) for n in ir.nodes if n.work}
   self.assertEqual(counts['load_input_group'],('bytes',('active_input_vectors',),('threads','input_groups'),196));self.assertEqual(counts['center_input'],('scalar_evaluations',('active_input_values',),('threads','input_groups','input_lanes'),784));self.assertEqual(counts['square_centered'][1:],(('padded_square_values',),('threads','input_groups','input_lanes'),1024));self.assertEqual(counts['output_value'][1:],(('active_output_values',),('threads','output_groups','output_lanes'),784));self.assertEqual(counts['store_output'],('bytes',('active_output_vectors',),('threads','output_groups'),196))
 def test_load_mask_change_rejected(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;n=next(n for n in ir.nodes if n.id=='load_input_group');self.rejected(replace(ir,nodes=tuple(replace(x,address=replace(x.address,mask=Expr('const','bool',value=True))) if x.id==n.id else x for x in ir.nodes)),b)
 def test_store_mask_change_rejected(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;n=next(n for n in ir.nodes if n.id=='store_output');self.rejected(replace(ir,nodes=tuple(replace(x,destination_address=replace(x.destination_address,mask=Expr('const','bool',value=True))) if x.id==n.id else x for x in ir.nodes)),b)
 def test_output_branch_change_rejected(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;n=next(n for n in ir.nodes if n.id=='output_group_active');self.rejected(replace(ir,nodes=tuple(replace(x,condition=Expr('const','bool',value=True)) if x.id==n.id else x for x in ir.nodes)),b)
 def test_valid_scalar_domain_drift_rejected(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;self.rejected(replace(ir,domains=tuple(replace(d,extent=Expr('const','i64',value=783)) if d.id=='active_output_values' else d for d in ir.domains)),b)
 def test_square_must_include_zero_padded_values(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;self.rejected(replace(ir,domains=tuple(replace(d,extent=Expr('const','i64',value=784)) if d.id=='padded_square_values' else d for d in ir.domains)),b)
 def test_thread_factor_cannot_be_counted_twice(self):
  b=self.bundles[0];ir=self.results[0][0].execution_ir;n=next(n for n in ir.nodes if n.id=='load_input_group');self.rejected(replace(ir,nodes=tuple(replace(x,work=replace(x.work,domains=('active_input_vectors','threads'))) if x.id==n.id else x for x in ir.nodes)),b)
 def test_tir_valid_extent_conflict_is_rejected(self):
  b=self.bundles[0];payload=b.artifact('tir').payload;self.assertIn('j < 784',payload);tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_shifted_s2_tir_');self.addCleanup(tmp.cleanup);changed,_=repin(b,Path(tmp.name),tir=payload.replace('j < 784','j < 783',1));self.assertEqual(changed.status,'ready',changed.diagnostics)
  with self.assertRaises(UnsupportedSyntax):extract(changed,self.front)
 def test_native_lane_guard_conflict_is_rejected(self):
  b=self.bundles[0];payload=b.artifact('llvm').payload;self.assertIn('icmp ult i32 %2, 68',payload);tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_shifted_s2_llvm_');self.addCleanup(tmp.cleanup);changed,_=repin(b,Path(tmp.name),llvm=payload.replace('icmp ult i32 %2, 68','icmp ult i32 %2, 67',1));self.assertEqual(changed.status,'ready',changed.diagnostics)
  with self.assertRaises(UnsupportedSyntax):extract(changed,self.front)
