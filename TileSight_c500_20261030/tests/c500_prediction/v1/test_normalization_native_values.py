"""Real current archives and independent native-cost/activity rejection gates."""
import sys,unittest
from pathlib import Path
from dataclasses import replace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_single_tile_reuse import evidence
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.api import build,audit_program,export
from tilesight.c500_prediction.program_builder.contracts import BuildConfig,ExportConfig
from tilesight.c500_prediction.program_builder.lowering import RULES_M2
from tilesight.c500_prediction.unified_workflow.api import check_export

class NativeNormalizationTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.fixtures=[]
  for op in ('077_logsumexp','078_softmax','079_log_softmax'):
   for shape in (1,2):
    for dt in (1,2):
     p,b=evidence(op,op+'_s'+str(shape)+'_d'+str(dt));f=extract(b,FrontendConfig(schema='ts-c500.frontend/2.0'));cls.fixtures.append((b,f.execution_ir))
 def changed(self,ident,fn,index=0):
  b,ir=self.fixtures[index];return b,replace(ir,nodes=tuple(fn(n)if n.id==ident else n for n in ir.nodes))
 def reject(self,pair):
  b,ir=pair;self.assertNotEqual(audit_evidence(b,ir,ir.alignments).status,'pass')
 def test_all12_real_independent_audits(self):
  for b,ir in self.fixtures:self.assertEqual(audit_evidence(b,ir,ir.alignments).status,'pass')
 def test_all12_official_build_audit_export(self):
  for b,ir in self.fixtures:
   built=build(ir,BuildConfig(projection_rules=RULES_M2,cost_policy_version='c500.m2.fixed/1'));self.assertEqual(audit_program(ir,built).status,'pass');ex=export(built,ExportConfig());self.assertEqual(check_export(ex.source,built.program)['status'],'pass')
 def test_exp2_uses_actual_sfu_and_full_native_support(self):
  for b,ir in self.fixtures:
   n=next(n for n in ir.nodes if n.id=='stabilized_tile_exp');self.assertEqual(sum(w.numerator/w.denominator for w in n.primitive_work if w.engine=='sfu'and w.op_class=='exp2'),1);self.assertTrue(any(w.op_class=='fma'for w in n.primitive_work));self.assertTrue(all(w.denominator==16 for w in n.primitive_work))
 def test_reject_sfu_omission(self):self.reject(self.changed('stabilized_tile_exp',lambda n:replace(n,primitive_work=tuple(w for w in n.primitive_work if w.engine!='sfu'))))
 def test_reject_wrong_engine(self):self.reject(self.changed('stabilized_tile_exp',lambda n:replace(n,primitive_work=tuple(replace(w,engine='cuda',unit='scalar_instruction_equivalent')if w.engine=='sfu'else w for w in n.primitive_work))))
 def test_reject_wrong_primitive_denominator(self):self.reject(self.changed('stabilized_tile_exp',lambda n:replace(n,primitive_work=tuple(replace(w,denominator=32)for w in n.primitive_work))))
 def test_reject_recount_source_expression(self):self.reject(self.changed('stabilized_tile_exp',lambda n:replace(n,primitive_work=n.primitive_work+(n.primitive_work[0],))))
 def test_reject_bad_source_reference(self):
  def mutate(n):
   w=n.primitive_work[0];r=w.source_instructions[0];return replace(n,primitive_work=(replace(w,source_instructions=(replace(r,locator='1'),)+w.source_instructions[1:]),)+n.primitive_work[1:])
  self.reject(self.changed('stabilized_tile_exp',mutate))
 def test_reject_branch_envelope_forged_as_actual(self):self.reject(self.changed('logsumexp_log_value',lambda n:replace(n,primitive_work=tuple(replace(w,actual_count=Expr('const','i64',value=w.numerator))for w in n.primitive_work))))
 def test_reject_leader_work_multiplied256(self):self.reject(self.changed('logsumexp_output_value',lambda n:replace(n,work=replace(n.work,domains=('threads',),actual_executions=Expr('const','i64',value=256)))))
 def test_reject_dropped_native_rule_marker(self):
  b,ir=self.fixtures[4];self.reject((b,replace(ir,rule_versions=tuple(k for k in ir.rule_versions if k!='m2.cooperative_normalization_native_values/1'))))
 def test_reject_wrong_new_log_value_formula(self):self.reject(self.changed('logsumexp_log_value',lambda n:replace(n,expression=replace(n.expression,op='exp'))))
 def test_reject_wrong_source_output_formula(self):self.reject(self.changed('output_element_value',lambda n:replace(n,expression=replace(n.expression,op='add')),index=4))
 def test_reject_barrier_thread_multiplier(self):self.reject(self.changed('before_max_collective',lambda n:replace(n,work=replace(n.work,domains=('threads','source_tiles')))))
 def test_reject_math_on_unreviewed_node(self):
  b,ir=self.fixtures[0];w=next(n for n in ir.nodes if n.id=='stabilized_tile_exp').primitive_work;self.reject((b,replace(ir,nodes=tuple(replace(n,primitive_work=w)if n.id=='private_sum_fold'else n for n in ir.nodes))))
 def test_reject_source_tile_trip_count_change(self):
  b,ir=self.fixtures[2];self.reject((b,replace(ir,domains=tuple(replace(d,extent=Expr('const','i64',value=50))if d.id=='source_tiles'else d for d in ir.domains))))
if __name__=='__main__':unittest.main()
