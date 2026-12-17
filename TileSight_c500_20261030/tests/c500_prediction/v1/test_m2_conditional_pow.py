"""Real conditional Pow, serial helpers, physical lanes and negative controls."""
import json,unittest,math
from dataclasses import replace
from test_m1 import ROOT
from test_m2_depthwise import bundle,FRONT,BUILD
from tilesight.c500_prediction.compiler_frontend.contract_paths import CONTRACTS_DIR
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence
from tilesight.c500_prediction.compiler_frontend.pow_contract import model
from tilesight.c500_prediction.compiler_frontend.public_pow_helpers import qualify
from tilesight.c500_prediction.compiler_frontend.pow_spatial import spatial
from tilesight.c500_prediction.execution_ir.schema import Expr,ExecutionIR,Unknown
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import build,audit_program
from tilesight.c500_prediction.unified_workflow.api import prepare
C=ROOT/'run/ts_c500_v1_m2_remaining30_pow_20261106_c91f6a20'
class ConditionalPowTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.rows=json.loads((C/'case_selection.json').read_text())['cases'];cls.bs=[bundle(r)for r in cls.rows];cls.irs=[extract(b,FRONT).execution_ir for b in cls.bs];cls.b=cls.bs[0];cls.ir=cls.irs[0]
 def reject(self,ir,b=None):
  a=audit_evidence(b or self.b,ir,ir.alignments);self.assertEqual(a.status,'failed',a);self.assertTrue(a.diagnostics)
 def changed(self,ir,key,**kw):return replace(ir,nodes=tuple(replace(n,**kw)if n.id==key else n for n in ir.nodes))
 def test_four_original_complete_static_chains(self):
  for b in self.bs:
   f,ea,p,pa,e,xa=prepare(b,FRONT,BUILD);self.assertEqual(ea.status,'pass',ea.diagnostics);self.assertEqual(pa.status,'pass',pa.diagnostics);self.assertEqual(xa['status'],'pass');self.assertIn('def build_variant',e.source)
 def test_typed_roundtrip_and_real_phi_while_carries(self):
  for ir in self.irs:
   self.assertEqual(ir,ExecutionIR.from_json(ir.to_json()));ns={n.id:n for n in ir.nodes};self.assertEqual(ns['fmod_while'].kind,'while');self.assertEqual(ns['fmod_nb_phi'].expression.op,'phi');self.assertEqual(ns['fmod_ax_phi'].expression.dtype,'fp32');self.assertEqual(len([d for d in ir.dependencies if d.kind=='carry']),2)
  self.reject(self.changed(self.ir,'fmod_while',condition=Expr('const','bool',value=False)));self.reject(replace(self.ir,dependencies=()))
 def test_unknown_initial_values_not_zero_and_finite_path_not_actual_count(self):
  for ir in self.irs:
   r=next(r for r in ir.resources if r.name=='native_fmod_initial_values');self.assertIsInstance(r.fact.value,Unknown);self.assertTrue(r.fact.value.reason);self.assertEqual(next(r for r in ir.resources if r.name=='fmod_finite_path_bound').fact.origin,'assumption')
  resource=next(r for r in self.ir.resources if r.name=='native_fmod_initial_values');self.reject(replace(self.ir,resources=tuple(replace(r,fact=replace(r.fact,value=0))if r.name==resource.name else r for r in self.ir.resources)))
 def test_native_body_count_one_trip_not_trip_squared(self):
  for ir,b,bound in zip(self.irs,self.bs,(1,10,1,10)):
   d=next(d for d in ir.domains if d.id=='fmod_iterations');self.assertEqual(d.extent.value,bound);self.assertEqual(d.kind,'serial');n=next(n for n in ir.nodes if n.id=='fmod_body_work');self.assertTrue(all('one native occurrence'in w.path_policy for w in n.primitive_work));self.reject(self.changed(ir,n.id,primitive_work=tuple(replace(w,numerator=w.numerator*10)for w in n.primitive_work)),b)
 def test_native_ownership_disjoint_and_no_extra_compute(self):
  refs=[(r.artifact_id,r.locator)for n in self.ir.nodes for w in n.primitive_work for r in w.source_instructions];self.assertEqual(len(refs),len(set(refs)));n=next(n for n in self.ir.nodes if n.id=='fmod_body_work');self.reject(replace(self.ir,nodes=self.ir.nodes+(replace(n,id='unmapped_native_work'),)))
  tail=next(n for n in self.ir.nodes if n.id=='scalar_value');self.reject(self.changed(self.ir,tail.id,primitive_work=tail.primitive_work+n.primitive_work))
 def test_qualified_slice_requires_exact_native_coverage_and_registry(self):
  n=next(n for n in self.ir.nodes if n.id=='fmod_body_work')
  for kw in({'instruction_ids':n.native_support.instruction_ids[:-1]},{'nominal_work':1},{'pricing_rule':'opaque.guess'}):
   bad=self.changed(self.ir,n.id,native_support=replace(n.native_support,**kw));self.reject(bad)
   with self.assertRaises((IRValidationError,ValueError)):validate_ir(bad)
 def test_public_alias_precision_and_actual_native_graph_rejected(self):
  self.reject(replace(self.ir,buffers=tuple(replace(b,alias_of='public_input',byte_offset=Expr('const','i64',value=0))if b.id=='y'else b for b in self.ir.buffers)));n=next(n for n in self.ir.nodes if n.id=='scalar_value');self.reject(self.changed(self.ir,n.id,expression=replace(n.expression,dtype='bf16')));f=self.ir.native_functions[0];self.reject(replace(self.ir,native_functions=(replace(f,instructions=f.instructions[:-1]),)))
 def test_direct_hardware_lanes_and_four_scalar_B_reads(self):
  for b,ir in zip(self.bs[2:],self.irs[2:]):
   ns={n.id:n for n in ir.nodes};self.assertEqual(ns['load_exponent'].work.per_invocation.value,2);self.assertEqual(ns['load_exponent'].work.domains,('threads','lanes'));self.assertEqual(ns['load_base'].work.domains,('threads','lanes'));self.assertEqual(ns['base_needed'].kind,'if');self.assertEqual(ns['store_output'].work.per_invocation.value,2);self.reject(self.changed(ir,'base_needed',condition=Expr('const','bool',value=True)),b)
   self.reject(self.changed(ir,'load_exponent',work=replace(ns['load_exponent'].work,domains=('threads',))),b)
   self.reject(self.changed(ir,'store_output',address=replace(ns['store_output'].address,byte_offset=Expr('const','i64',value=0))),b)
 def test_source_layer_conflicts_and_nonzero_thread_injection(self):
  for key,old,new in(('compile_input','condval_3 = condval_5;','condval_3 = condval_5 + ((float)threadIdx.x);'),('llvm','i32 504)','i32 608)'),('tir','T.log2(','T.sqrt('),('tl_common_header','0x7f800000','0x7f000000')):
   raw=self.b.artifact(key);self.assertIn(old,raw.payload);bad=replace(self.b,artifacts=tuple(replace(a,payload=a.payload.replace(old,new,1))if a.id==key else a for a in self.b.artifacts));self.reject(self.ir,bad)
 def test_spatial_checker_itself_rejects_coordinate_in_value(self):
  data,p=model(self.b);by,t,m,h,ll,r=data;bad=dict(by);a=by['compile_input'];bad['compile_input']=replace(a,payload=a.payload.replace('condval_3 = condval_5;','condval_3 = condval_5 + ((float)threadIdx.x);',1))
  with self.assertRaises(ValueError):spatial((bad,t,m,h,ll,r),p)
 def test_public_helper_provider_constants_and_internal_dataflow(self):
  data,p=model(self.b);fn=data[4]['reachable'][0];provider=json.loads((CONTRACTS_DIR / "public_pow_helpers.json").read_text());q=qualify(fn,provider);self.assertEqual(len(q['log2f']),12);self.assertEqual(len(q['exp2f']),12)
  provider['helpers']['mc_math_func_exp2f']['body']=provider['helpers']['mc_math_func_exp2f']['body'].replace('-1.260000e+02','-1.000000e+02')
  with self.assertRaises(ValueError):qualify(fn,provider)
 def test_official_serial_loop_and_native_work_corruption_rejected(self):
  from tilesight.modeling.program.contract import Sequence,Loop,Compute
  ir=self.irs[1];built=build(ir,BUILD)
  def change(n,mode):
   if isinstance(n,Sequence):return replace(n,children=tuple(change(v,mode)for v in n.children))
   if isinstance(n,Loop):return replace(n,trip_count=1)if mode=='loop'else replace(n,body=change(n.body,mode))
   if mode=='engine'and isinstance(n,Compute):return replace(n,engine='tensor')
   return n
  for mode in('loop','engine'):
   bad=replace(built.program,launches=tuple(replace(l,body=change(l.body,mode))for l in built.program.launches));self.assertEqual(audit_program(ir,replace(built,program=bad)).status,'failed')
