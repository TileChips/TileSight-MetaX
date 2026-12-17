"""Four actual adaptive bins; public identity/full-spatial/loop/cost counterexamples."""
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
class AdaptiveAverageTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['149_adaptive_avg_pool2d_'+s+'_'+d]) for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_adaptive_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_four_actual_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'scalar_adaptive_average')
 def test_structural_route_not_case_ID(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='unrelated')),self.front).rule_receipt.selected_plugin,'scalar_adaptive_average')
 def test_real_guards_and_two_carries_preserved(self):
  for b in self.bundles:
   ir=extract(b,self.front).execution_ir;self.assertEqual({n.id for n in ir.nodes if n.kind=='if'},{'output_guard','bin_guard'});self.assertEqual(len(ir.dependencies),2);self.assertEqual(sorted(d.extent.value for d in ir.domains if d.kind=='serial'),[7,7] if b in self.bundles[:2] else [10,10]);self.assertFalse(any(n.native_support or n.sync for n in ir.nodes))
 def test_output_alias_input(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_input_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),*b.strides[1:])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_input_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(*b.shape[:-1],Expr('const','i64',value=8))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_output_dtype(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,storage_dtype='fp32') if b.id=='out' else b for b in self.ir.buffers)))
 def test_changed_global_byte_offset(self):
  n=next(n for n in self.ir.nodes if n.id=='load_bin_word');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_wrong_public_output_space(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,space='shared') if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_sum_operation(self):
  n=next(n for n in self.ir.nodes if n.id=='ordered_sum');self.rejected(self.node(n.id,expression=replace(n.expression,op='sub')))
 def test_wrong_column_extent(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=8)) if d.id=='bin_columns' else d for d in self.ir.domains)))
 def test_missing_cross_row_carry(self):self.rejected(replace(self.ir,dependencies=tuple(d for d in self.ir.dependencies if d.id!='row_sum_carry')))
 def test_wrong_source_condition(self):self.rejected(self.node('bin_guard',condition=Expr('const','bool',value=True)))
 def test_wrong_output_condition(self):self.rejected(self.node('output_guard',condition=Expr('const','bool',value=True)))
 def test_wrong_normalizer_value(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_average');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=48.)))))
 def test_native_division_is_not_multiply(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_average');self.assertEqual(n.primitive_work[0].op_class,'native_div');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],op_class='mul'),)))
 def test_normalizer_engine(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_average');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],engine='sfu'),)))
 def test_normalizer_denominator(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_average');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],denominator=49),)))
 def test_normalizer_duplicate_owner(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_average');self.rejected(self.node(n.id,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='duplicate'),)))
 def test_extra_serial_multiplier(self):
  n=next(n for n in self.ir.nodes if n.id=='ordered_sum');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=49))))
 def test_source_sites_not_execution_count(self):
  n=next(n for n in self.ir.nodes if n.id=='ordered_sum');self.rejected(self.node(n.id,work=replace(n.work,source_sites=49)))
 def test_hidden_native_support(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;from tilesight.c500_prediction.execution_ir.schema import NativeSupport
  self.rejected(replace(ir,nodes=tuple(replace(n,native_support=NativeSupport('lane_identity',(),1,'fake','fake',())) if n.id=='ordered_sum' else n for n in ir.nodes)),b)
 def test_hidden_matrix(self):self.rejected(self.node('ordered_sum',matrix=MatrixOperation(16,16,16,False,False,'fp16','fp32','unproved')))
 def test_fresh_TIR_sum_minus(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('sum_val[0] +','sum_val[0] -'))
 def test_fresh_C_nonzero_thread_value(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('sum_val /','sum_val + ((float)threadIdx.x) /'))
 def test_fresh_LLVM_sum_minus(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fadd contract float','fsub contract float',1))
 def test_default_native_interpreter_still_rejects_loop(self):
  from tilesight.c500_prediction.compiler_frontend.adaptive_average_contract import validate_sources
  from tilesight.c500_prediction.compiler_frontend.adaptive_average_spatial import check_spatial
  from tilesight.c500_prediction.compiler_frontend.direct_llvm_machine import LLVMMapValues
  from tilesight.c500_prediction.compiler_frontend.direct_machine import LazyCells
  import math
  by,t,m,h,ll,r=validate_sources(self.bundles[2])[0];facts=validate_sources(self.bundles[2])[1];proof=check_spatial(by,t,m,ll,facts);machine=LLVMMapValues(ll['reachable'][0],[(root,'half',[]) for root in m['parameters']],coordinates={'blockIdx.x':0,'blockIdx.y':0,'threadIdx.x':1},proved_address_ids=proof['proved_address_SSA'])
  for root in m['parameters']:machine.mem.roots[root]=LazyCells(math.prod(t['buffers'][root]['shape']),'half',(lambda n:1.) if root=='x' else None,root=='x')
  with self.assertRaisesRegex(ValueError,'cyclic CFG'):machine.run()
 def test_unknown_loop_bound_rejected_before_execution(self):
  from tilesight.c500_prediction.compiler_frontend.adaptive_average_contract import validate_sources
  from tilesight.c500_prediction.compiler_frontend.literal_bin_machine import LiteralBinValues
  by,t,m,h,ll,r=validate_sources(self.bundles[2])[0];fn=copy.deepcopy(ll['reachable'][0]);item=next(i for i in fn['instructions'] if i['opcode']=='icmp');item['text']=item['text'].replace(', 10',', %data_bound')
  self.assertIn('%data_bound',item['text'])
  with self.assertRaisesRegex(ValueError,'finite literal bin loop'):LiteralBinValues(fn,[(root,'half',[]) for root in m['parameters']],coordinates={'blockIdx.x':0,'blockIdx.y':0,'threadIdx.x':1},proved_address_ids=(),source_by=by)
