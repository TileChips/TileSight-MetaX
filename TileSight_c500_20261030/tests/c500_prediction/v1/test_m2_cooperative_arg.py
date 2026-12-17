"""Original arg compiler evidence plus adversarial complete-domain gates."""
import json,re,tempfile,unittest
from pathlib import Path
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program,BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
class CooperativeArgTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows[op+'_'+shape+'_'+dt]) for op in ('066_argmax','067_argmin') for shape in ('s1','s2') for dt in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def change(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_arg_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_eight_actual_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics)
 def test_preserves_original_M1_route(self):self.assertNotEqual(extract(self.bundles[2],self.front).execution_ir.frontend_version,'compiled-cooperative-arg/1')
 def test_all_true_while_break_carry_domains(self):
  for b in self.bundles:
   ir=extract(b,self.front).execution_ir
   if ir.frontend_version!='compiled-cooperative-arg/1':continue
   self.assertEqual(len([n for n in ir.nodes if n.kind=='while']),2);self.assertEqual(len([n for n in ir.nodes if n.kind=='break']),2);self.assertEqual(len([d for d in ir.dependencies if d.kind=='carry']),3)
 def test_wrong_public_alias(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_public_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_wrong_public_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_missing_row_carry(self):self.rejected(replace(self.ir,dependencies=self.ir.dependencies[1:]))
 def test_wrong_row_carry_distance(self):self.rejected(replace(self.ir,dependencies=tuple(replace(d,distance=2) for d in self.ir.dependencies)))
 def test_missing_break(self):self.rejected(self.change('nan_search_if',children=('nan_search_assign',)))
 def test_true_search_predicate_changed(self):self.rejected(self.change('nan_search_if',condition=Expr('const','bool',value=True)))
 def test_helper_wrong_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='helper_crosswarp_max');self.rejected(self.change(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[0]))))
 def test_row_update_wrong_operator(self):
  n=next(n for n in self.ir.nodes if n.id=='numeric_better');self.rejected(self.change(n.id,expression=replace(n.expression,op='or')))
 def test_extra_math_rejected(self):
  n=next(n for n in self.ir.nodes if n.id=='initialize_row_index');ir=replace(self.ir,nodes=self.ir.nodes+(replace(n,id='hidden_compute'),));ir=replace(ir,nodes=tuple(replace(n,children=n.children+('hidden_compute',)) if n.id=='thread_region' else n for n in ir.nodes));self.rejected(ir)
 def test_wrong_shared_copy_destination(self):
  n=next(n for n in self.ir.nodes if n.id=='write_arg_fp32');self.rejected(self.change(n.id,buffer_writes=('workspace',),destination_address=replace(n.destination_address,buffer='workspace')))
 def test_wrong_memory_thread_address(self):
  n=next(n for n in self.ir.nodes if n.id=='read_sanitize');self.rejected(self.change(n.id,address=replace(n.address,indices=(Expr('const','i64',value=0),Expr('const','i64',value=0)))))
 def test_wrong_exchange_old_value(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_4');self.rejected(self.change(n.id,exchange=replace(n.exchange,old_buffer='tile_extreme')))
 def test_wrong_exchange_mask(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_3');self.rejected(self.change(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_wrong_exchange_lane(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_0');self.rejected(self.change(n.id,exchange=replace(n.exchange,lane_index=Expr('symbol','i64',symbol='tx'))))
 def test_barrier_multiplies_threads(self):
  n=next(n for n in self.ir.nodes if n.id=='input_ready');self.rejected(self.change(n.id,work=replace(n.work,domains=('threads','input_tiles'))))
 def test_row_math_sites_not_execution_count(self):
  n=next(n for n in self.ir.nodes if n.id=='take_tile');self.rejected(self.change(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=128))))
 def test_wrong_output_leader(self):self.rejected(self.change('output_leader',condition=Expr('const','bool',value=True)))
 def test_missing_source_guard_proof(self):self.rejected(replace(self.ir,alignments=tuple(a for a in self.ir.alignments if a.id!='source_index_bound_eliminated')))
 def test_fresh_TIR_minmax_predicate_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('tile_extreme[i] > row_extreme[i]','tile_extreme[i] < row_extreme[i]'))
 def test_fresh_TIR_extra_thread_math(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('initialized[i] = 1','initialized[i] = 1 + tx'))
 def test_fresh_C_extra_thread_math(self):
  text=self.b.artifact('compile_input').payload;m=re.search(r'row_extreme\[0\] = .*?;',text);self.assertIsNotNone(m);self.source_rejected(cxx=text.replace(m[0],m[0]+'\n row_extreme[0] += (float)threadIdx.x;'))
 def test_fresh_native_extra_compute(self):
  text=self.b.artifact('llvm').payload;m=re.search(r'^  (%[\w.$-]+) = (?:tail )?call[^\n]*float @llvm.maxnum.f32[^\n]*',text,re.M);self.assertIsNotNone(m);self.source_rejected(llvm=text.replace(m[0],m[0]+'\n  %hidden_work = fadd float '+m[1]+', 1.000000e+00'))
 def test_min_negation_cannot_disappear(self):
  b=self.bundles[4];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='argmin_negate_input');self.rejected(replace(ir,nodes=tuple(replace(v,expression=n.expression.args[0]) if v.id==n.id else v for v in ir.nodes)),b)
 def test_multi_tile_workspace_not_aliased(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='shared_buf',byte_offset=Expr('const','i64',value=16384)) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_program_extra_compute(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  inserted=[False]
  def change(n):
   if isinstance(n,Sequence):
    cs=tuple(change(c) for c in n.children)
    hit=next((c for c in cs if isinstance(c,Compute)),None)
    if hit and not inserted[0]:
     inserted[0]=True;return replace(n,children=cs+(replace(hit,op_id='unmapped_extra'),))
    return replace(n,children=cs)
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')
