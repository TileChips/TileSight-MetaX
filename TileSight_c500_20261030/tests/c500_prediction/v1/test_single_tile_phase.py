"""Source-backed native ownership plus independent full-contract mutation gates."""
import sys,unittest
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_single_tile_reuse as fixtures
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_GROUP
from tilesight.c500_prediction.program_builder.phase_requests import build_phase_program
from tilesight.c500_prediction.program_builder.phase_request_audit import audit_phase_program
from tilesight.c500_prediction.compiler_frontend.single_tile_state_audit import check_states
from tilesight.c500_prediction.unified_workflow.phase_requests import build_audit_export
from tilesight.c500_prediction.execution_ir.schema import Expr

class PhaseTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  fixtures.RetainedInputTests.setUpClass();cls.fixtures=fixtures.RetainedInputTests.fixtures
  cls.cfg=BuildConfig(projection_rules=RULES_GROUP,cost_policy_version='c500.m2.fixed/2');cls.results=[]
  for _,_,front,_,_,_ in cls.fixtures:
   result,audit,ex,xa=build_audit_export(front.execution_ir,cls.cfg);assert audit.status=='pass'and xa['status']=='pass';cls.results.append(result)
 def mutate_program(self,fn):
  result=self.results[0]
  from tilesight.modeling.program.contract import Sequence,Loop
  def visit(n):
   if isinstance(n,Sequence):return replace(n,children=tuple(visit(c)for c in n.children))
   if isinstance(n,Loop):return replace(n,body=visit(n.body))
   return fn(n)
  p=replace(result.built.program,launches=tuple(replace(l,body=visit(l.body))for l in result.built.program.launches));return replace(result,built=replace(result.built,program=p))
 def audit(self,result,ir=None):return audit_phase_program(ir or self.fixtures[0][2].execution_ir,result)
 def test_six_original_native_contracts(self):
  for _,_,f,by,ll,native in self.fixtures:self.assertTrue(all(ok for _,ok,_ in check_states(by,ll,f.execution_ir,native)))
 def test_six_full_program_and_export(self):
  for data,r in zip(self.fixtures,self.results):self.assertEqual(self.audit(r,data[2].execution_ir).status,'pass');self.assertEqual(len(r.groups),1)
 def test_actual_native16_15_and_real_semantics_retained(self):
  for _,_,f,by,ll,native in self.fixtures:
   ns={n.id:n for n in f.execution_ir.nodes}
   self.assertEqual([len(native['parts'][k])for k in ('private1','private2')],[16,15])
   self.assertEqual([ns[k].work.billed_amount.value for k in ('p1_native_fold_work','p2_native_fold_work')],[4096,3840])
   self.assertTrue(all(k in ns for k in ['p1_fold_loop','p2_fold_loop','p1_private_add','p2_private_add']))
 def test_reject_wrong_phase_bytes(self):
  r=self.mutate_program(lambda n:replace(n,bytes=n.bytes/2)if getattr(n,'op_id','').endswith('staged_read_phase_load')else n);self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_hidden_barrier_change(self):
  from tilesight.modeling.program.contract import Sync
  r=self.mutate_program(lambda n:replace(n,sync_kind='wait')if isinstance(n,Sync)else n);self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_hidden_math_drop(self):
  from tilesight.modeling.program.contract import Compute
  r=self.mutate_program(lambda n:replace(n,op_id=n.op_id+'_extra')if isinstance(n,Compute)else n);self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_changed_phase_address(self):
  r=self.mutate_program(lambda n:replace(n,metadata={**dict(n.metadata),'segments':[]})if getattr(n,'op_id','').endswith('staged_read_phase_load')else n);self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_fake_receipt(self):
  r=replace(self.results[0],groups=({**self.results[0].groups[0],'bytes':4096},));self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_missing_projection(self):
  r=self.results[0];r=replace(r,built=replace(r.built,projections=tuple(p for p in r.built.projections if p.rule_id!='memory.independent_request_phase/1')));self.assertNotEqual(self.audit(r).status,'pass')
 def test_reject_overlapping_destinations(self):
  ir=self.fixtures[0][2].execution_ir;ir=replace(ir,nodes=tuple(replace(n,destination_address=replace(n.destination_address,byte_offset=Expr('const','i64',value=0)))if n.id=='p1_read_staged_1'else n for n in ir.nodes))
  with self.assertRaises(ValueError):build_phase_program(ir,self.cfg)
 def test_reject_source_overlap(self):
  ir=self.fixtures[0][2].execution_ir;first=next(n for n in ir.nodes if n.id=='p1_read_staged_0');ir=replace(ir,nodes=tuple(replace(n,address=first.address)if n.id=='p1_read_staged_1'else n for n in ir.nodes))
  with self.assertRaises(ValueError):build_phase_program(ir,self.cfg)
 def test_reject_wrong_native_owner(self):
  _,_,f,by,ll,native=self.fixtures[0];ir=replace(f.execution_ir,nodes=tuple(replace(n,primitive_work=(replace(n.primitive_work[0],numerator=99),)+n.primitive_work[1:])if n.id=='p2_native_fold_work'else n for n in f.execution_ir.nodes));self.assertTrue(any(not ok for _,ok,_ in check_states(by,ll,ir,native)))
if __name__=='__main__':unittest.main()
