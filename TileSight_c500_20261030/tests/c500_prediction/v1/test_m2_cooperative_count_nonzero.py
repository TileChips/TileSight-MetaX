"""Real4nonzero-count archives; exact primitive/representation/serial/carry boundaries."""
import json,re,tempfile,unittest,hashlib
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
class CooperativeCountNonzeroTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(cls.rows[op+'_'+s+'_'+d]) for op in ('083_count_nonzero',) for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_boolean_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_four_actual_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'cooperative_count_nonzero')
 def test_expected_FP16_BF16_representation_and_cost(self):
  for b in self.bundles[:2]:
   ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='predicate_value');ops={v.op_class for v in n.primitive_work};self.assertEqual(len(n.primitive_work),3);self.assertTrue(all(v.numerator==v.denominator==16 for v in n.primitive_work));self.assertTrue(all(v.pricing_dtype=='fp32' for v in n.primitive_work))
   if next(v.storage_dtype for v in ir.buffers if v.id=='x')=='bf16':self.assertEqual(ops,{'native_and','native_icmp','native_select'});self.assertEqual({v.execution_dtype for v in n.primitive_work},{'i16','fp32'})
   else:self.assertIn('native_llvm_convert_from_fp16_f32',ops)
 def test_source_structure_not_caseID(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='not_an_operator_label')),self.front).rule_receipt.selected_plugin,'cooperative_count_nonzero')
 def test_output_int64_not_aliased(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_output_dtype(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,storage_dtype='i32') if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_output_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=2),)) if b.id=='out' else b for b in self.ir.buffers)))
 def test_wrong_input_shape(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,shape=(b.shape[0],Expr('const','i64',value=8192))) if b.id=='x' else b for b in self.ir.buffers)))
 def test_wrong_workspace_alias(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of=None) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_wrong_memory_target(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,buffer_writes=('workspace',),destination_address=replace(n.destination_address,buffer='workspace')))
 def test_wrong_predicate_shared_address(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_read');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_wrong_nonzero_value_expression(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');cond=replace(n.expression.args[0],op='eq');self.rejected(self.node(n.id,expression=replace(n.expression,args=(cond,*n.expression.args[1:]))))
 def test_wrong_predicate_arm(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],n.expression.args[2],n.expression.args[1]))))
 def test_wrong_primitive_dtype(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],execution_dtype='i16'),*n.primitive_work[1:])))
 def test_wrong_primitive_denominator(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],denominator=1),*n.primitive_work[1:])))
 def test_duplicate_primitive_charge(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');self.rejected(self.node(n.id,primitive_work=n.primitive_work+(replace(n.primitive_work[0],id='duplicate'),)))
 def test_BF16_no_extra_widening_charge(self):
  b=self.bundles[1];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='predicate_value');fake=replace(n.primitive_work[0],id='extra_cast',op_class='native_convert',execution_dtype='fp32');self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=n.primitive_work+(fake,)) if v.id==n.id else v for v in ir.nodes)),b)
 def test_native_source_reference_ownership(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');bad=replace(n.primitive_work[1],source_instructions=n.primitive_work[0].source_instructions);self.rejected(self.node(n.id,primitive_work=(n.primitive_work[0],bad,n.primitive_work[2])))
 def test_wrong_native_scalar_unit(self):
  n=next(n for n in self.ir.nodes if n.id=='predicate_value');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],unit='semantic_flops'),*n.primitive_work[1:])))
 def test_wrong_physical_thread_participation_on_multi_lastmerge(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='lane_add_6');self.rejected(replace(ir,nodes=tuple(replace(v,work=replace(v.work,domains=('source_tiles',))) if v.id==n.id else v for v in ir.nodes)),b)
 def test_wrong_row_carry(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='row_carry')),b)
 def test_wrong_domain_loop_count(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;self.rejected(replace(ir,domains=tuple(replace(v,extent=Expr('const','i64',value=1)) if v.id=='source_tiles' else v for v in ir.domains)),b)
 def test_wrong_private_reducer(self):
  n=next(n for n in self.ir.nodes if n.id=='private_reduce');self.rejected(self.node(n.id,expression=replace(n.expression,op='min')))
 def test_barrier_participant_multiplier(self):
  n=next(n for n in self.ir.nodes if n.id=='input_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_barrier_wrong_scope(self):
  n=next(n for n in self.ir.nodes if n.id=='input_ready');self.rejected(self.node(n.id,sync=replace(n.sync,scope='warp')))
 def test_wrong_exchange_old_value(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_4');self.rejected(self.node(n.id,exchange=replace(n.exchange,old_buffer='result')))
 def test_hidden_matrix_payload(self):self.rejected(self.node('predicate_value',matrix=MatrixOperation(16,16,16,False,False,'fp16','fp32','unproved')))
 def test_hidden_extra_compute(self):
  n=next(n for n in self.ir.nodes if n.id=='initialize_tile_extreme');ir=replace(self.ir,nodes=self.ir.nodes+(replace(n,id='hidden_compute'),));self.rejected(replace(ir,nodes=tuple(replace(v,children=v.children+('hidden_compute',)) if v.id=='thread_region' else v for v in ir.nodes)))
 def test_fresh_TIR_predicate_conflict(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('!= T.float32(0.0)','== T.float32(0.0)'))
 def test_fresh_C_nonzero_thread_conflict(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('bool_vals[i_1] = condval;','bool_vals[i_1] = condval + ((float)threadIdx.x);'))
 def test_fresh_LLVM_reducer_conflict(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fadd contract float','fsub contract float',1))
 def test_program_storage_engine_mutation(self):
  from tilesight.modeling.program.contract import Sequence,Loop
  def change(n):
   if getattr(n,'op_id',None)=='input_to_shared':return replace(n,engine='tma')
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v) for v in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return n
  p=self.built.program;p=replace(p,launches=tuple(replace(l,body=change(l.body)) for l in p.launches));self.assertEqual(audit_program(self.ir,replace(self.built,program=p)).status,'failed')

 def test_native_zero_seed_and_int64_output(self):
  for b in self.bundles:
   ir=extract(b,self.front).execution_ir;self.assertEqual(next(v.storage_dtype for v in ir.buffers if v.id=='out'),'i64');self.assertEqual(next(v.extent.value for v in ir.domains if v.id=='local_fold'),15);self.assertFalse(any(n.id=='output_test' for n in ir.nodes));self.assertEqual(next(n.work.per_invocation.value for n in ir.nodes if n.id=='output_store'),8)
 def test_seed_not_zero(self):
  n=next(n for n in self.ir.nodes if n.id=='initialize_tile_extreme');self.rejected(self.node(n.id,expression=Expr('const','fp32',value=0.)))
 def test_do_not_reintroduce_sixteenth_native_add(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=16)) if d.id=='local_fold' else d for d in self.ir.domains)))
 def test_count_output_not_thresholded(self):
  n=next(n for n in self.ir.nodes if n.id=='output_cast');e=n.expression;self.rejected(self.node(n.id,expression=replace(e,args=(Expr('gt','bool',(e.args[0],Expr('const','fp32',value=.5))),))))
 def test_existing_boolean_predicates_keep_exact_frozen_IR_and_Program(self):
  from tilesight import program_to_snapshot
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};index={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_index.json').read_text())}
  for op in ('068_reduce_any','069_reduce_all'):
   for size in ('s1','s2'):
    for dtype in ('d1','d2'):
     case=op+'_'+size+'_'+dtype;base=ROOT/index[case]['path'];ir=extract(real_bundle(rows[case]),self.front).execution_ir;self.assertEqual(json.loads(ir.to_json()),json.loads((base/'execution_ir.json').read_text()));self.assertEqual(json.loads(json.dumps(program_to_snapshot(build(ir,self.config).program))),json.loads((base/'program_snapshot.json').read_text()))
