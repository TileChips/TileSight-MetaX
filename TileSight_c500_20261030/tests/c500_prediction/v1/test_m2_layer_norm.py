"""Actual two-pass LayerNorm private/shared domains and scientific-gate negatives."""
import json,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,Unknown
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP,RULES_GROUP,POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class LayerNormTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['087_layer_norm_fwd_'+s+'_'+d]) for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_GROUP,projection_rules=RULES_GROUP);cls.ir=extract(cls.b,cls.front).execution_ir;cls.shared=extract(cls.bundles[2],cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,ir=None,**kw):
  ir=ir or self.ir;return replace(ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in ir.nodes))
 def buffer(self,key,ir=None,**kw):
  ir=ir or self.ir;return replace(ir,buffers=tuple(replace(b,**kw) if b.id==key else b for b in ir.buffers))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_layer_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_four_real_archived_domains(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'two_pass_layer_norm')
 def test_structural_route(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='renamed')),self.front).rule_receipt.selected_plugin,'two_pass_layer_norm')
 def test_y_aliases_x(self):self.rejected(self.buffer('y',alias_of='x',byte_offset=Expr('const','i64',value=0)))
 def test_weight_shape(self):self.rejected(self.buffer('weight',shape=(Expr('const','i64',value=2048),)))
 def test_x_stride(self):self.rejected(self.buffer('x',strides=(Expr('const','i64',value=1),Expr('const','i64',value=1))))
 def test_x_public_identity(self):self.rejected(self.buffer('x',identity='workspace'))
 def test_scratch_shared_input_live(self):self.rejected(self.buffer('workspace_1',self.shared,alias_of='shared_buf',byte_offset=Expr('const','i64',value=0)),self.bundles[2])
 def test_scratch_helpers_must_alias(self):self.rejected(self.buffer('workspace',alias_of=None))
 def test_missing_second_carry(self):self.rejected(replace(self.ir,dependencies=self.ir.dependencies[:1]))
 def test_private_RV_extent(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=31)) if d.id=='p2_private_fold' else d for d in self.ir.domains)))
 def test_shared_serial_64_not_32(self):self.rejected(replace(self.shared,domains=tuple(replace(d,extent=Expr('const','i64',value=32)) if d.id=='p1_private_fold' else d for d in self.shared.domains)),self.bundles[2])
 def test_shared_read_wrong_bytes(self):
  n=next(n for n in self.shared.nodes if n.id=='p2_read_word');self.rejected(self.node(n.id,self.shared,address=replace(n.address,byte_offset=Expr('const','i64',value=0))),self.bundles[2])
 def test_shared_copy_wrong_target(self):
  n=next(n for n in self.shared.nodes if n.id=='shared_to_local');self.rejected(self.node(n.id,self.shared,destination_address=replace(n.destination_address,buffer='fold_word'),buffer_writes=('fold_word',)),self.bundles[2])
 def test_square_depends_on_firstpass_mean(self):
  n=next(n for n in self.ir.nodes if n.id=='square_deviation');self.rejected(self.node(n.id,expression=replace(n.expression,op='add')))
 def test_private_fold_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_private_add');self.rejected(self.node(n.id,expression=replace(n.expression,op='mul')))
 def test_mean_scale(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_mean');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=1./8192)))))
 def test_original_epsilon(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_rstd');arg=n.expression.args[0];self.rejected(self.node(n.id,expression=replace(n.expression,args=(replace(arg,args=(arg.args[0],Expr('const','fp32',value=1e-6))),))))
 def test_helper_barrier_not_thread_multiplied(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_private_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_shuffle_mask(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_helper_lane_support_no_wrong_scope(self):self.rejected(self.node('p2_lane_identity_support',scope='p1_fold_scope'))
 def test_helper_lane_phase_cannot_mix(self):
  a=next(n for n in self.ir.nodes if n.id=='p1_lane_identity_support');self.rejected(self.node('p2_lane_identity_support',native_support=a.native_support))
 def test_group_missing_expansion(self):self.rejected(replace(self.ir,coverage=tuple(replace(c,expanded=c.expanded[:1]) if c.macro=='p1_native_fold' else c for c in self.ir.coverage)))
 def test_group_owner_not_again_inside_serial_loop(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_native_fold');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads','p1_private_fold'))))
 def test_group_billed_native_count(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_native_fold');self.rejected(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','fp64',value=n.work.billed_amount.value*2))))
 def test_group_members_must_be_explicitly_noncharging(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_private_add');self.rejected(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','i64',value=1))))
 def test_group_unknown_is_not_elimination(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_initialize_sum');self.rejected(self.node(n.id,work=replace(n.work,billed_amount=Unknown('no proof','must reject'))))
 def test_group_owner_no_math_payload(self):self.rejected(self.node('p1_native_fold',expression=Expr('const','fp32',value=1.)))
 def test_group_native_normalizer(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_native_fold');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],denominator=32),*n.primitive_work[1:])))
 def test_group_native_missing_codec(self):self.rejected(self.node('p1_native_fold',primitive_work=()))
 def test_rsqrt_native_wrong_engine(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_rstd');w=tuple(replace(v,engine='cuda') if v.engine=='sfu' else v for v in n.primitive_work);self.assertNotEqual(w,n.primitive_work);self.rejected(self.node(n.id,primitive_work=w))
 def test_output_codec_missing(self):self.rejected(self.node('output_value',primitive_work=()))
 def test_output_native_unroll_not_thread_factor(self):
  n=next(n for n in self.ir.nodes if n.id=='output_value');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=32))))
 def test_extra_unmapped_IR_compute(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_mean');ir=replace(self.ir,nodes=self.ir.nodes+(replace(n,id='extra'),));self.rejected(replace(ir,nodes=tuple(replace(v,children=v.children+('extra',)) if v.id=='thread_region' else v for v in ir.nodes)))
 def test_fresh_TIR_thread_perturbation(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('acc[i] /','(acc[i] + T.Cast("float32", tx)) /',1))
 def test_fresh_C_thread_perturbation(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('acc[0] /','(acc[0] + ((float)threadIdx.x)) /',1))
 def test_fresh_LLVM_math_perturbation(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fmul contract float','fadd contract float',1))
 def test_old_cost_policy_cannot_hide_groups(self):
  with self.assertRaises(ValueError):build(self.ir,BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2))
 def test_program_extra_compute(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  inserted=[False]
  def change(n):
   if isinstance(n,Sequence):
    cs=tuple(change(c) for c in n.children);hit=next((c for c in cs if isinstance(c,Compute)),None)
    if hit and not inserted[0]:inserted[0]=True;return replace(n,children=cs+(replace(hit,op_id='extra_unmapped'),))
    return replace(n,children=cs)
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertTrue(inserted[0]);self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')
 def test_pure_numeric_source_loops_have_explicit_projection(self):
  loops=list(self.built.program.launches[0].loops());self.assertFalse(loops);p={v.ir_nodes[0]:v for v in self.built.projections if v.count_unit=='source serial iterations covered by native group'};self.assertEqual(set(p),{'p1_private_loop','p2_private_loop'});self.assertTrue(all(v.count_formula==Expr('const','i64',value=32) for v in p.values()));self.assertEqual(audit_program(self.ir,self.built).status,'pass')
 def test_reading_shared_source_loops_remain_official(self):
  b=build(self.shared,self.config);loops={v.loop_id:v.trip_count for v in b.program.launches[0].loops()};self.assertEqual(loops,{'p1_private_loop':64,'p2_private_loop':64});self.assertEqual(audit_program(self.shared,b).status,'pass')
 def test_missing_pure_loop_projection_rejected(self):
  wrong=replace(self.built,projections=tuple(v for v in self.built.projections if v.ir_nodes!=('p1_private_loop',)));self.assertEqual(audit_program(self.ir,wrong).status,'failed')
 def test_wrong_pure_loop_trip_projection_rejected(self):
  wrong=replace(self.built,projections=tuple(replace(v,count_formula=Expr('const','i64',value=1)) if v.ir_nodes==('p1_private_loop',) else v for v in self.built.projections));self.assertEqual(audit_program(self.ir,wrong).status,'failed')
 def test_wrong_pure_loop_owner_mapping_rejected(self):
  other=next(m.program_paths for m in self.built.node_mapping if m.ir_nodes==('compute_rstd',));wrong=replace(self.built,node_mapping=tuple(replace(m,program_paths=other) if m.ir_nodes==('p1_private_loop',) else m for m in self.built.node_mapping));self.assertEqual(audit_program(self.ir,wrong).status,'failed')
