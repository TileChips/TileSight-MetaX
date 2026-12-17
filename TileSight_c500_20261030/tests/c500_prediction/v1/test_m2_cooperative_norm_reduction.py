"""Real L1/L2 compiled domains and semantic/precision/serial/native counterexamples."""
import json,tempfile,unittest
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
class CooperativeNormReductionTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows[op+'_'+s+'_'+d]) for op in ('070_reduce_l1_norm','071_reduce_l2_norm') for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_norm_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_eight_original_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'cooperative_norm_reduction')
 def test_structural_route_not_case_name(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='unrelated')),self.front).rule_receipt.selected_plugin,'cooperative_norm_reduction')
 def test_original_threads_and_output_precision(self):
  for b in self.bundles:
   ir=extract(b,self.front).execution_ir;l2=b in self.bundles[4:];self.assertEqual(ir.stages[0].block[0].value,256 if l2 else 128);self.assertEqual(next(v.storage_dtype for v in ir.buffers if v.id=='out'),'fp32' if not l2 else next(v.storage_dtype for v in ir.buffers if v.id=='x'));self.assertEqual(next(v.extent.value for v in ir.domains if v.id=='local_fold'),15 if l2 else 31)
 def test_output_alias_to_input(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_input_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_input_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_output_dtype(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,storage_dtype='fp16') if b.id=='out' else b for b in self.ir.buffers)))
 def test_workspace_alias(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_global_input_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_held');self.rejected(self.node(n.id,address=replace(n.address,buffer='out'),buffer_reads=('out',)))
 def test_input_byte_offset(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_held');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_wrong_pointwise(self):
  n=next(n for n in self.ir.nodes if n.id=='pointwise_work');self.rejected(self.node(n.id,expression=replace(n.expression,op='neg')))
 def test_wrong_fold_permutation(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');idx=replace(n.expression.args[1],args=(Expr('symbol','i64',symbol='rv'),));self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],idx))))
 def test_zero_seed_elimination_count(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=32)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_no_extra_XOR128_phase_for128threads(self):
  n=next(n for n in self.ir.nodes if n.id=='workspace_peer_load_0');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=512))))
 def test_leader_math_activity(self):
  n=next(n for n in self.ir.nodes if n.id=='lane_add_6');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_row_carry_omitted(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='row_carry')),b)
 def test_native_unroll_source_coverage(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,nodes=tuple(replace(n,sources=n.sources[:1]) if n.id=='exchange_0' else n for n in ir.nodes)),b)
 def test_barrier_rounds_not_threads(self):
  n=next(n for n in self.ir.nodes if n.id=='workspace_ready_0');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_barrier_scope(self):
  n=next(n for n in self.ir.nodes if n.id=='workspace_ready_0');self.rejected(self.node(n.id,sync=replace(n.sync,scope='warp')))
 def test_wrong_exchange_old_value(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,old_buffer='tile_acc')))
 def test_source_hash_on_domain(self):self.rejected(replace(self.ir,domains=tuple(replace(d,sources=tuple(replace(v,sha256='0'*64) for v in d.sources)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_unknown_billing_not_zero(self):
  n=next(n for n in self.ir.nodes if n.id=='private_add');self.rejected(self.node(n.id,work=replace(n.work,billed_amount=Expr('const','i64',value=0),billing_unit='scalar_evaluations')))
 def test_hidden_matrix(self):self.rejected(self.node('pointwise_work',matrix=MatrixOperation(16,16,16,False,False,'fp16','fp32','unproven')))
 def test_fresh_TIR_L1_value_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('T.fabs(value)','value * value'))
 def test_fresh_MACA_thread_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('fabsf(__2.x)','fabsf(__2.x) + ((float)threadIdx.x)'))
 def test_fresh_LLVM_add_conflict(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fadd contract float','fsub contract float',1))
 def test_public_sqrt_ownership(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='output_sqrt');self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=()) if v.id==n.id else v for v in ir.nodes)),b)
 def test_sqrt_primitive_engine(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='output_sqrt');ws=tuple(replace(w,engine='cuda') if w.engine=='sfu' else w for w in n.primitive_work);self.assertNotEqual(ws,n.primitive_work);self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=ws) if v.id==n.id else v for v in ir.nodes)),b)
 def test_sqrt_primitive_denominator(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='output_sqrt');self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=(replace(n.primitive_work[0],denominator=256),*n.primitive_work[1:])) if v.id==n.id else v for v in ir.nodes)),b)
 def test_duplicate_sqrt_native_work(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='output_sqrt');self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='duplicate'),)) if v.id==n.id else v for v in ir.nodes)),b)
