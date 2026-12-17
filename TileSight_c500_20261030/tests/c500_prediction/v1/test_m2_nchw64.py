"""Original NN64 contracts, independent source/CPU proofs and corruption gates."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.nchw64_contract import model
from tilesight.c500_prediction.compiler_frontend.parsers.c_coordinate_ir import typed_coordinate
from tilesight.c500_prediction.compiler_frontend.nchw64_spatial import checked_geometry_normalization,to_symbolic
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_remaining30_nchw64_20261106_c91f6a20'
class NCHW64Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((C/'case_selection.json').read_text())['cases'];cls.bs=[bundle(r)for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bs];cls.b=cls.bs[0];cls.ir=cls.irs[0]
 def reject(self,ir,b=None):
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(a.status,'failed',a);self.assertTrue(a.diagnostics)
 def node(self,key,**kw):return replace(self.ir,nodes=tuple(replace(n,**kw)if n.id==key else n for n in self.ir.nodes))
 def test_six_real_static_chains_and_complete_spatial_proofs(self):
  for b in self.bs:
   f,ea,p,pa,e,xa=prepare(b,FRONT,BUILD);self.assertEqual(ea.status,'pass',ea.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(xa['status'],'pass');self.assertIn('def build_program',e.source)
 def test_roundtrip_and_true_precision(self):
  for ir in self.irs:
   self.assertEqual(ExecutionIR.from_json(ir.to_json()),ir);n=next(n for n in ir.nodes if n.matrix);self.assertEqual(n.matrix.accumulation_dtype,'fp32');self.assertEqual(n.types.mathematical,'fp32')
  n=next(n for n in self.ir.nodes if n.matrix);self.reject(self.node(n.id,types=replace(n.types,mathematical='fp16')))
 def test_public_aliases_and_shared_reuse(self):
  for key,kw in [('out',{'alias_of':'x','byte_offset':Expr('const','i64',value=0)}),('weight_flat',{'alias_of':'out'}),('out_shared',{'byte_offset':Expr('const','i64',value=2)}),('data_shared',{'storage_dtype':'fp32'})]:self.reject(replace(self.ir,buffers=tuple(replace(b,**kw)if b.id==key else b for b in self.ir.buffers)))
 def test_native_grouped_rows_are_neither_useful8_nor_source64(self):
  for b,ir in zip(self.bs[-2:],self.irs[-2:]):
   n=next(n for n in ir.nodes if n.matrix);self.assertEqual(n.matrix.m,32);self.assertEqual(next(v for v in ir.buffers if v.id=='out_local').shape[0].value,16)
   for size in(8,64):self.reject(replace(ir,nodes=tuple(replace(v,matrix=replace(v.matrix,m=size))if v.id==n.id else v for v in ir.nodes)),b)
 def test_nonzero_threads_and_padding_guards(self):
  self.reject(self.node('p0_input_0_valid',condition=Expr('const','bool',value=True)));n=next(n for n in self.ir.nodes if n.id=='p0_input_0_read');self.reject(self.node(n.id,address=replace(n.address,byte_offset=Expr('const','i64',value=0))));self.reject(self.node('copy_output_0_guard',condition=Expr('const','bool',value=True)))
 def test_K_eligible_subset_not_multiplied_by_full_threads(self):
  ir=self.irs[2];b=self.bs[2];n=next(n for n in ir.nodes if n.id=='p1_input_8_read');self.assertNotEqual(n.work.domains,('threads',));self.reject(replace(ir,nodes=tuple(replace(v,work=replace(v.work,domains=('threads',)+v.work.domains))if v.id==n.id else v for v in ir.nodes)),b)
  self.assertFalse(any(n.id=='p1_input_9_read'for n in ir.nodes));self.assertTrue(any(n.id=='p1_input_9_read_eliminated'for n in ir.nodes))
 def test_cross_phase_carry_and_barrier_units(self):
  ir=self.irs[2];self.reject(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='K_phase_carry_1')),self.bs[2]);n=next(n for n in self.ir.nodes if n.sync);self.reject(self.node(n.id,work=replace(n.work,domains=('threads',))))
 def test_hoisted_BF16_zero_exact_once_and_full_native_graph(self):
  ir=self.irs[1];n=next(n for n in ir.nodes if n.id=='materialize_bf16_zero');self.assertEqual(len(n.primitive_work),1);self.reject(replace(ir,nodes=tuple(replace(v,primitive_work=(replace(n.primitive_work[0],numerator=32),))if v.id==n.id else v for v in ir.nodes)),self.bs[1]);f=self.ir.native_functions[0];self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]),)))
 def test_source_layers_and_wrapper_identity_conflicts(self):
  changes={'tir':('oh * 2','oh * 3'),'compile_input':('threadIdx.x) & 63','threadIdx.x) & 62'),'llvm':('llvm.mxc.barrier','llvm.mxc.wrong'),'host':('void* out_flat =','void* wrong_out_flat ='),'nchw_impl':('class Conv2d','class WrongConv2d')}
  for key,(old,new)in changes.items():
   raw=self.b.artifact(key);self.assertIn(old,raw.payload,key);bad=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1))if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,bad)
 def test_extra_compute_and_changed_engine_rejected(self):
  n=next(n for n in self.ir.nodes if n.matrix);self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unmapped_matrix'),)));p=build(self.ir,BUILD)
  from tilesight.modeling.program.contract import Sequence,Loop,Load,Compute
  def change(n,mode):
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v,mode)for v in n.children))
   if isinstance(n,Loop):return replace(n,body=change(n.body,mode))
   if mode=='memory'and isinstance(n,Load):return replace(n,engine='tma')
   if mode=='matrix'and isinstance(n,Compute):return replace(n,engine='cuda')
   return n
  for mode in('memory','matrix'):
   altered=replace(p.program,launches=tuple(replace(l,body=change(l.body,mode))for l in p.program.launches));self.assertEqual(audit_program(self.ir,replace(p,program=altered)).status,'failed')
 def test_signed_coordinate_bounds_and_explicit_bool_cast(self):
  for text in('(unsigned int)threadIdx.x','(bool)threadIdx.x','threadIdx.x * 2147483647'):
   with self.assertRaises((UnsupportedSyntax,ValueError)):typed_coordinate(text,{'tx':(0,127)})
  self.assertEqual(typed_coordinate('(bool)1',{}).expression.value,True)
 def test_finite_geometry_lemma_and_SMT_counterexample(self):
  import z3
  proof=checked_geometry_normalization((16,112,112));self.assertEqual(proof['residue_cases'],12544)
  with self.assertRaises(UnsupportedSyntax):checked_geometry_normalization((16,111,111))
  tx=z3.Int('tx');actual=to_symbolic(typed_coordinate('threadIdx.x + 1',{'tx':(0,127)}).expression,{'tx':tx},z3);s=z3.Solver();s.add(tx>=1,tx<128,actual!=tx);self.assertEqual(s.check(),z3.sat)
