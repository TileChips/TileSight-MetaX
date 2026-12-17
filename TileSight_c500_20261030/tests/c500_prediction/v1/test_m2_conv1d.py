"""Real Conv1d original-domain source/IR/Program gates and corruption controls."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.conv1d_contract import model
from tilesight.c500_prediction.compiler_frontend.parsers.c_coordinates import coordinate,guarded_lines
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_remaining30_conv1d_20261106_c91f6a20'
class Conv1dTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((C/'case_selection.json').read_text())['cases'];cls.bundles=[bundle(r)for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bundles];cls.b=cls.bundles[0];cls.ir=cls.irs[0]
 def reject(self,ir,b=None):
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(a.status,'failed',a);self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw)if n.id==key else n for n in self.ir.nodes))
 def test_all_four_original_real_static_chains(self):
  for b in self.bundles:
   f,ea,p,pa,e,xa=prepare(b,FRONT,BUILD);self.assertEqual(ea.status,'pass',ea.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(xa['status'],'pass');self.assertIn('def build_variant',e.source)
 def test_storage_math_native_and_billing_types_remain_distinct(self):
  for ir in self.irs:
   self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir);n=next(n for n in ir.nodes if n.id=='matrix_contract');self.assertEqual(n.expression.dtype,'fp32');self.assertEqual(n.types.mathematical,'fp32');self.assertEqual(n.matrix.accumulation_dtype,'fp32');self.assertIn(n.matrix.compute_dtype,('fp16','bf16'))
  for key in ('matrix_contract','lane_0_add_bias'):
   n=next(n for n in self.ir.nodes if n.id==key);self.reject(self.node(key,types=replace(n.types,mathematical='fp16')))
 def test_materialized_weight_must_not_alias_original_and_output_is_distinct(self):
  bs={b.id:b for b in self.ir.buffers};self.assertIsNone(bs['weight_flat'].alias_of);self.assertEqual(bs['weight_flat'].identity,'wrapper_materialized_kernel_input');self.assertEqual([v.value for v in bs['public_weight'].shape],[1280,80,3])
  for key,alias in [('weight_flat','public_weight'),('out','x'),('public_weight','weight_flat')]:self.reject(replace(self.ir,buffers=tuple(replace(b,alias_of=alias,byte_offset=Expr('const','i64',value=0))if b.id==key else b for b in self.ir.buffers)))
 def test_public_view_shapes_strides_and_shared_reuse_offsets_rejected(self):
  for key,kw in [('weight_flat',{'strides':(Expr('const','i64',value=1),)*2}),('public_weight',{'shape':(Expr('const','i64',value=1),)*3}),('out_shared',{'byte_offset':Expr('const','i64',value=2)}),('data_shared',{'storage_dtype':'fp32'})]:self.reject(replace(self.ir,buffers=tuple(replace(b,**kw)if b.id==key else b for b in self.ir.buffers)))
 def test_nonzero_thread_gather_spatial_masks_and_K_padding_rejected(self):
  n=next(n for n in self.ir.nodes if n.id=='read_input');self.reject(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))));self.reject(self.node('valid_input',condition=Expr('const','bool',value=True)));self.reject(self.node('valid_weight',condition=Expr('const','bool',value=True)))
 def test_real_fast_slow_control_and_phi_must_be_retained(self):
  self.reject(self.node('source_fast_path',condition=Expr('const','bool',value=False)));self.reject(replace(self.ir,dependencies=tuple(d for d in self.ir.dependencies if d.id!='fastpath_false_edge')));self.reject(replace(self.ir,nodes=tuple(n for n in self.ir.nodes if n.id!='fastpath_join')))
 def test_serial_K_threads_vectors_and_barrier_rounds_separate(self):
  n=next(n for n in self.ir.nodes if n.id=='operands_ready');self.reject(self.node(n.id,work=replace(n.work,domains=('threads','kk_domain'))));self.reject(replace(self.ir,domains=tuple(replace(d,kind='parallel_group')if d.id=='kk_domain'else d for d in self.ir.domains)));self.reject(replace(self.ir,dependencies=self.ir.dependencies[:-1]));self.reject(self.node('matrix_contract',matrix=replace(next(n for n in self.ir.nodes if n.id=='matrix_contract').matrix,transpose_b=True)))
 def test_bias_load_and_promotion_CSE_is_native_not_guessed(self):
  for b in self.bundles:
   data,p=model(b);self.assertEqual(len(set(p['bias']['promoted_values'])),32 if p['channels']==80 else 64);self.assertEqual(p['bias']['native_scalar_loads_per_thread'],32 if p['channels']==80 else 64)
  n=next(n for n in self.ir.nodes if n.id=='lane_0_read_bias');self.reject(self.node(n.id,work=replace(n.work,per_invocation=Expr('const','i64',value=4))));self.reject(self.node('lane_0_add_bias',expression=replace(next(n for n in self.ir.nodes if n.id=='lane_0_add_bias').expression,op='sub')))
 def test_scalar_conversions_and_hoisted_BF16_zero_are_not_packed_codec(self):
  for ir in self.irs[2:]:
   ns={n.id:n for n in ir.nodes};self.assertNotIn('rounding_support',ns);self.assertEqual(len([n for n in ir.nodes if n.primitive_work and n.id.endswith('_round_output')]),64)
  ir=self.irs[3];n=next(n for n in ir.nodes if n.id=='native_zero_conversion');self.assertEqual(len(n.primitive_work),1);self.assertEqual(n.primitive_work[0].numerator,1);self.reject(replace(ir,nodes=tuple(replace(v,primitive_work=(replace(n.primitive_work[0],numerator=64),))if v.id==n.id else v for v in ir.nodes)),self.bundles[3])
 def test_TIR_C_LLVM_host_wrapper_and_swizzle_conflicts_fail_closed(self):
  changes={'tir':('out_local[i, j] +','out_local[i, j] -'),'compile_input':('(i_2 % 80)','(i_2 % 79)'),'llvm':('fadd contract float','fsub contract float'),'host':('void* out = (((DLTensor*)out_handle)[0].data);','void* out = (((DLTensor*)x_handle)[0].data);'),'conv1d_impl':('weight.permute(0, 2, 1)','weight.permute(0, 1, 2)'),'tl_swizzle_header':('panel_width * gridDim.x','panel_width + gridDim.x')}
  for key,(old,new)in changes.items():
   raw=self.b.artifact(key);self.assertIn(old,raw.payload);bad=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1))if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,bad)
   with self.assertRaises((UnsupportedSyntax,ValueError)):model(bad)
 def test_all_node_fields_and_native_graph_coverage_no_extra_compute(self):
  n=next(n for n in self.ir.nodes if n.id=='lane_0_add_bias');self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='extra_compute'),)));f=self.ir.native_functions[0];self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]),)));self.reject(self.node('output_tail',condition=Expr('const','bool',value=True)))
 def test_C_coordinates_signed_division_and_guard_nesting(self):
  self.assertEqual(coordinate('(-7 / 3)',set())({}),-2);self.assertEqual(coordinate('(-7 % 3)',set())({}),-1);self.assertTrue(coordinate('(threadIdx.x >= 1) && ((threadIdx.x & 1) == 1)',{'tx'})({'tx':3}))
  for text in ('unknown + 1','f(0)','__import__(1)'):
   with self.assertRaises(UnsupportedSyntax):coordinate(text,{'tx'})
  lines=guarded_lines('void f() {\n if (x < 1) {\n y = 1;\n } else {\n y = 2;\n }\n}\n');self.assertEqual(lines[2].guards,(('x < 1',True),));self.assertEqual(lines[4].guards,(('x < 1',False),))
  with self.assertRaises(UnsupportedSyntax):guarded_lines('void f() {\n else {\n }\n}')
 def test_coordinate_memo_does_not_cache_mutable_memory_values(self):
  from tilesight.c500_prediction.compiler_frontend.families.grouped_nn import extract as grouped
  from tilesight.c500_prediction.compiler_frontend.cpu_memory_audit import Execution
  from tilesight.c500_prediction.compiler_frontend.grouped_audit import fast_moves
  row=json.loads((ROOT/'run/ts_c500_v1_m2_remaining30_grouped_20261106_c91f6a20/case_selection.json').read_text())['cases'][0];ir,_=grouped(bundle(row));ex=Execution(ir,{});fast_moves(ex);env={'bx':0,'by':0,'tx':1};condition=next(n for n in ir.nodes if n.id=='active_group_search').condition;ex.mem.write('gate_word',(0,),1,env);self.assertTrue(ex.coordinate_value(condition,env));ex.mem.write('gate_word',(0,),0,env);self.assertFalse(ex.coordinate_value(condition,env))
 def test_official_program_memory_engine_and_matrix_engine_corruptions_rejected(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
  built=build(self.ir,BUILD)
  def change(n,mode):
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v,mode)for v in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body,mode))
   if mode=='memory'and isinstance(n,Load):return replace(n,engine='tma')
   if mode=='matrix'and isinstance(n,Compute)and n.op_id=='matrix_contract':return replace(n,engine='cuda')
   return n
  for mode in ('memory','matrix'):
   p=replace(built.program,launches=tuple(replace(l,body=change(l.body,mode))for l in built.program.launches));self.assertEqual(audit_program(self.ir,replace(built,program=p)).status,'failed')
if __name__=='__main__':unittest.main()
