"""Real four RMS domains and full buffer/control/native-codec/count negatives."""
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
class CooperativeRMSTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']};cls.bundles=[real_bundle(rows['089_rms_norm_fwd_'+s+'_'+d]) for s in ('s1','s2') for d in ('d1','d2')];cls.b=cls.bundles[0];cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2);cls.ir=extract(cls.b,cls.front).execution_ir;cls.built=build(cls.ir,cls.config)
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertNotEqual(a.status,'pass');self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw) if n.id==key else n for n in self.ir.nodes))
 def source_rejected(self,**kw):
  for k,v in kw.items():self.assertNotEqual(v,self.b.artifact({'cxx':'compile_input','tir':'tir','llvm':'llvm'}[k]).payload)
  tmp=tempfile.TemporaryDirectory(dir='/tmp',prefix='c500_rms_negative_');self.addCleanup(tmp.cleanup);b,_=repin(self.b,Path(tmp.name),**kw);self.assertEqual(b.status,'ready',b.diagnostics)
  try:f,a,p,*_=prepare(b,self.front,self.config)
  except UnsupportedSyntax:return
  self.assertNotEqual(a.status,'pass');self.assertIsNone(p)
 def test_all_four_original_configurations(self):
  for b in self.bundles:
   f,a,p,pa,e,ea=prepare(b,self.front,self.config);self.assertEqual((a.status,pa.status,ea['status']),('pass','pass','pass'),a.diagnostics);self.assertEqual(f.rule_receipt.selected_plugin,'cooperative_rms')
 def test_structural_route_not_case_ID(self):self.assertEqual(extract(replace(self.b,identity=replace(self.b.identity,case_id='other')),self.front).rule_receipt.selected_plugin,'cooperative_rms')
 def test_y_aliases_input(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='x',byte_offset=Expr('const','i64',value=0)) if b.id=='y' else b for b in self.ir.buffers)))
 def test_weight_public_identity(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,identity='workspace') if b.id=='weight' else b for b in self.ir.buffers)))
 def test_weight_storage_dtype(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,storage_dtype='fp32') if b.id=='weight' else b for b in self.ir.buffers)))
 def test_input_stride(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,strides=(Expr('const','i64',value=1),b.strides[1])) if b.id=='x' else b for b in self.ir.buffers)))
 def test_workspace_clobbers_live_input(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,alias_of='shared_buf',byte_offset=Expr('const','i64',value=0)) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_workspace_wrong_offset(self):self.rejected(replace(self.ir,buffers=tuple(replace(b,byte_offset=Expr('const','i64',value=0)) if b.id=='workspace' else b for b in self.ir.buffers)))
 def test_copy_target_wrong(self):
  n=next(n for n in self.ir.nodes if n.id=='input_to_shared');self.rejected(self.node(n.id,buffer_writes=('workspace',),destination_address=replace(n.destination_address,buffer='workspace')))
 def test_sum_shared_read_wrong_byteoffset(self):
  n=next(n for n in self.ir.nodes if n.id=='read_square_input');self.rejected(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_output_weight_read_wrong(self):
  n=next(n for n in self.ir.nodes if n.id=='load_weight');self.rejected(self.node(n.id,address=replace(n.address,buffer='x'),buffer_reads=('x',)))
 def test_missing_private_carry(self):self.rejected(replace(self.ir,dependencies=()))
 def test_wrong_square_order_extent(self):self.rejected(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=32)) if d.id=='squares' else d for d in self.ir.domains)))
 def test_wrong_square_math(self):
  n=next(n for n in self.ir.nodes if n.id=='square_input');self.rejected(self.node(n.id,expression=replace(n.expression,op='add')))
 def test_reintroduce_seed_zero_add(self):self.rejected(self.node('seed_squares',expression=Expr('const','fp32',value=0.)))
 def test_nonleader_helper_values_are_live(self):
  n=next(n for n in self.ir.nodes if n.id=='lane_add_6');self.rejected(self.node(n.id,work=replace(n.work,domains=())))
 def test_barrier_not_thread_multiplied(self):
  n=next(n for n in self.ir.nodes if n.id=='input_ready');self.rejected(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_barrier_scope(self):
  n=next(n for n in self.ir.nodes if n.id=='output_ready');self.rejected(self.node(n.id,sync=replace(n.sync,scope='warp')))
 def test_wrong_native_permutation(self):
  n=next(n for n in self.ir.nodes if n.id=='exchange_3');self.rejected(self.node(n.id,exchange=replace(n.exchange,bank_mask=15)))
 def test_wrong_normalization(self):
  n=next(n for n in self.ir.nodes if n.id=='normalize_sumsq');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=1./2048)))))
 def test_wrong_epsilon(self):
  n=next(n for n in self.ir.nodes if n.id=='add_epsilon');self.rejected(self.node(n.id,expression=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=1e-6)))))
 def test_rsqrt_native_owner_missing(self):self.rejected(self.node('compute_rrms',primitive_work=()))
 def test_output_codec_missing(self):self.rejected(self.node('output_value',primitive_work=()))
 def test_output_native_denominator(self):
  n=next(n for n in self.ir.nodes if n.id=='output_value');self.rejected(self.node(n.id,primitive_work=(replace(n.primitive_work[0],denominator=1),*n.primitive_work[1:])))
 def test_native_literal_weight_not_static_sites(self):
  b=self.bundles[2];ir=extract(b,self.front).execution_ir;n=next(n for n in ir.nodes if n.id=='output_value');w=next((v for v in n.primitive_work if v.numerator>len(v.source_instructions)),n.primitive_work[0]);wrong=replace(w,numerator=w.numerator+1);self.rejected(replace(ir,nodes=tuple(replace(v,primitive_work=tuple(wrong if x.id==w.id else x for x in n.primitive_work)) if v.id==n.id else v for v in ir.nodes)),b)
 def test_rsqrt_engine_not_cuda(self):
  n=next(n for n in self.ir.nodes if n.id=='compute_rrms');changed=tuple(replace(w,engine='cuda') if w.engine=='sfu' else w for w in n.primitive_work);self.assertNotEqual(changed,n.primitive_work);self.rejected(self.node(n.id,primitive_work=changed))
 def test_output_work_count_not_multiplied_by_native_unroll(self):
  n=next(n for n in self.ir.nodes if n.id=='output_value');self.rejected(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=32))))
 def test_wrong_output_math_operand(self):
  n=next(n for n in self.ir.nodes if n.id=='output_value');self.rejected(self.node(n.id,buffer_reads=('x_local','sumsq','weight_local_cast_1')))
 def test_hidden_matrix(self):self.rejected(self.node('output_value',matrix=MatrixOperation(16,16,16,False,False,'fp16','fp32','unproved')))
 def test_fresh_TIR_nonzero_thread_math(self):self.source_rejected(tir=self.b.artifact('tir').payload.replace('v * v','v * v + T.Cast("float32", tx)'))
 def test_fresh_C_nonzero_thread_math(self):self.source_rejected(cxx=self.b.artifact('compile_input').payload.replace('v * v','v * v + ((float)threadIdx.x)'))
 def test_fresh_LLVM_square_math(self):self.source_rejected(llvm=self.b.artifact('llvm').payload.replace('fmul contract float','fadd contract float',1))
 def test_closed_rsqrt_wrong_threshold(self):
  from tilesight.c500_prediction.compiler_frontend.rms_contract import validate_sources
  from tilesight.c500_prediction.compiler_frontend.closed_rsqrt import match_helpers
  fn=copy.deepcopy(validate_sources(self.b)[0][4]['reachable'][0]);ins=next(i for i in fn['instructions'] if '0x39B0000000000000' in i['text']);ins['text']=ins['text'].replace('0x39B0000000000000','0x39C0000000000000')
  with self.assertRaisesRegex(ValueError,'outside complete'):match_helpers(fn)
 def test_unknown_native_loop_bound_cannot_price(self):
  from tilesight.c500_prediction.compiler_frontend.rms_contract import validate_sources
  from tilesight.c500_prediction.compiler_frontend.literal_native_demands import demands_literal
  by,t,m,h,ll,r=validate_sources(self.bundles[2])[0];mut=copy.deepcopy(ll);import re
  icmp=next(i for i in mut['reachable'][0]['instructions'] if i['opcode']=='icmp' and re.search(r', \d+$',i['text']));body=icmp['text']
  icmp['text']=re.sub(r', \d+(?=,|$)',', %unproved_limit',body,1);self.assertNotEqual(icmp['text'],body)
  with self.assertRaises(ValueError):demands_literal(by,mut,mut['reachable'][0]['instructions'],64)
