"""Original Grouped NN static chains plus metadata/pipeline/source controls."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.grouped_contract import model
from tilesight.c500_prediction.compiler_frontend.parsers.indirect_copies import integer
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR,Unknown
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_GROUP,POLICY_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare
BUILD=BuildConfig(projection_rules=RULES_GROUP,cost_policy_version=POLICY_GROUP)
CAMPAIGN=ROOT/'run/ts_c500_v1_m2_remaining30_grouped_20261106_c91f6a20'
class GroupedTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((CAMPAIGN/'case_selection.json').read_text())['cases'];cls.bundles=[bundle(r)for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bundles];cls.b=cls.bundles[0];cls.ir=cls.irs[0]
 def reject(self,ir,b=None):
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(a.status,'failed',a);self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw)if n.id==key else n for n in self.ir.nodes))
 def test_two_real_original_static_chains(self):
  for b in self.bundles:
   f,ea,p,pa,e,xa=prepare(b,FRONT,BUILD);self.assertEqual(ea.status,'pass',ea.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(xa['status'],'pass');self.assertIn('def build_variant',e.source)
 def test_true_metadata_reordered_device_ABI_and_eliminated_padded_input(self):
  for ir in self.irs:
   st=ir.stages[0];self.assertEqual([b.actual for b in st.bindings],['A','B','C','batch_offsets','batch_sizes']);self.assertIn('batch_padded_offsets',{b.id for b in ir.buffers});self.assertFalse(any('batch_padded_offsets'in n.buffer_reads for n in ir.nodes));self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir)
   ns={n.id:n for n in ir.nodes};self.assertIsInstance(ns['matrix'].work.actual_executions,Unknown);self.assertIsInstance(ns['pipeline_A_ready'].work.actual_executions,Unknown);self.assertEqual(ns['matrix'].types.mathematical,'fp32');self.assertEqual(ns['matrix'].matrix.accumulation_dtype,'fp32')
 def test_public_alias_shape_stride_and_metadata_dtype_corruption_rejected(self):
  for key,kw in [('C',{'alias_of':'public_a','byte_offset':Expr('const','i64',value=0)}),('A',{'alias_of':'public_b'}),('B',{'strides':(Expr('const','i64',value=1),)*3}),('batch_sizes',{'storage_dtype':'fp16'}),('B_shared',{'shape':(Expr('const','i64',value=32),Expr('const','i64',value=128))})]:self.reject(replace(self.ir,buffers=tuple(replace(b,**kw)if b.id==key else b for b in self.ir.buffers)))
 def test_group_search_prefix_and_active_conditions_rejected(self):
  self.reject(self.node('active_group_search',condition=Expr('const','bool',value=True)));n=next(n for n in self.ir.nodes if n.id=='select_search_lo');self.reject(self.node(n.id,expression=replace(n.expression,op='add')));n=next(n for n in self.ir.nodes if n.id=='read_group_tile_base');self.reject(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
 def test_pipeline_wrong_prefetch_ring_tail_and_output_masks_rejected(self):
  for key in ('prefetch_B_next','load_A_1','read_B_fragment_1','store_output'):
   n=next(n for n in self.ir.nodes if n.id==key);self.reject(self.node(key,address=replace(n.address,byte_offset=Expr('const','i64',value=0))))
  self.reject(self.node('valid_output',condition=Expr('const','bool',value=True)))
 def test_barrier_thread_multiplication_native_group_and_loop_count_rejected(self):
  n=next(n for n in self.ir.nodes if n.id=='pipeline_A_ready');self.reject(self.node(n.id,work=replace(n.work,domains=('threads','k_domain'))));self.reject(replace(self.ir,domains=tuple(replace(d,extent=Expr('const','i64',value=128))if d.id=='k_domain'else d for d in self.ir.domains)));self.reject(replace(self.ir,coverage=self.ir.coverage[:1]));self.reject(replace(self.ir,dependencies=self.ir.dependencies[:-1]))
 def test_complete_source_layer_conflicts_and_nonzero_thread_injection_rejected(self):
  changes={'tir':('batch_offsets[cur_batch_idx[0]] + row[0]','batch_offsets[cur_batch_idx[0]] - row[0]'),'compile_input':('((k + 1) & 1)','((k + 0) & 1)'),'llvm':('i64 131072','i64 131071'),'host':('void* C = (((DLTensor*)C_handle)[0].data);','void* C = (((DLTensor*)A_handle)[0].data);')}
  for key,(old,new)in changes.items():
   raw=self.b.artifact(key);self.assertIn(old,raw.payload);b=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1))if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,b)
   with self.assertRaises((UnsupportedSyntax,ValueError)):model(b)
  n=next(n for n in self.ir.nodes if n.id=='prefix_update');self.reject(self.node(n.id,expression=Expr('add','i32',(n.expression,Expr('cast','i32',(Expr('symbol','i64',symbol='tx'),))))))
 def test_indirect_scalar_registration_is_explicit(self):
  expr=integer('((int64_t)cur_batch_idx[0]) * 4096 + m_start',{'cur_batch_idx':'i32','m_start':'i32'},set());self.assertEqual(expr.op,'add')
  for text in ('unregistered[0]','threadIdx.x + unknown_name','f(0)'):
   with self.assertRaises(UnsupportedSyntax):integer(text,{'cur_batch_idx':'i32'},{'tx'})
 def test_extra_compute_native_change_and_precision_labels_rejected(self):
  n=next(n for n in self.ir.nodes if n.id=='matrix');self.reject(self.node(n.id,types=replace(n.types,mathematical='fp16')));self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='extra_unmapped'),)));f=self.ir.native_functions[0];self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]),)))
 def test_gap_interval_shift_overlap_and_program_matrix_engine_rejected(self):
  for offset in (4,67,69):
   bad=replace(self.ir,buffers=tuple(replace(b,byte_offset=Expr('const','i64',value=offset))if b.id=='shared_alignment_gap'else b for b in self.ir.buffers));self.reject(bad)
   with self.assertRaises(ValueError):build(bad,BUILD)
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  built=build(self.ir,BUILD)
  def change(n):
   if isinstance(n,Sequence):return replace(n,children=tuple(change(c)for c in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body))
   return replace(n,engine='cuda')if isinstance(n,Compute)and n.op_id=='matrix'else n
  p=replace(built.program,launches=tuple(replace(l,body=change(l.body))for l in built.program.launches));self.assertEqual(audit_program(self.ir,replace(built,program=p)).status,'failed')
if __name__=='__main__':unittest.main()
