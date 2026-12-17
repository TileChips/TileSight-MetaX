"""Real archived two-pass mean/variance evidence and hostile IR controls."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig
from tilesight.c500_prediction.compiler_frontend.moments_audit import audit
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2,RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare

class TwoPassMomentsTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  selection=json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())
  rows={r['case']:r for r in selection['cases']};cls.cases=[f'084_mean_var_welford_{shape}_{dtype}' for shape in ('s1','s2') for dtype in ('d1','d2')]
  cls.bundles=[real_bundle(rows[c]) for c in cls.cases];cfg=BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2)
  cls.prepared=[prepare(b,FrontendConfig(schema='ts-c500.frontend/2.0'),cfg) for b in cls.bundles]
  cls.ir=cls.prepared[0][0].execution_ir
 def reject(self,ir,bundle=None):
  try:validate_ir(ir)
  except IRValidationError:return
  self.assertNotEqual(audit(bundle or self.bundles[0],ir,ir.alignments).status,'pass')
 def test_all_four_real_original_cases_pass_all_prepare_gates(self):
  for case,bundle,(front,evidence,program,pa,exported,ea) in zip(self.cases,self.bundles,self.prepared):
   self.assertEqual(bundle.status,'ready',case);self.assertEqual(front.rule_receipt.selected_plugin,'cooperative_moments',case)
   self.assertEqual((front.status,evidence.status,pa.status,ea['status']),('extracted','pass','pass','pass'),case)
   self.assertTrue(any(x.id=='candidate_values' and x.status=='mapped' for x in evidence.lines),case)
 def test_name_does_not_replace_observed_two_pass_algorithm(self):
  self.assertEqual(self.ir.frontend_version,'compiled-two-pass-mean-variance/1')
  self.assertTrue(any(n.id=='p2_centered_square' for n in self.ir.nodes))
  self.assertFalse(any(n.id=='welford_update' for n in self.ir.nodes))
 def test_unbiased_denominator_is_n_minus_one(self):
  node=next(n for n in self.ir.nodes if n.id=='variance_divide');expr=replace(node.expression,args=(node.expression.args[0],Expr('const','fp32',value=4096.0)))
  self.reject(replace(self.ir,nodes=tuple(replace(n,expression=expr) if n.id==node.id else n for n in self.ir.nodes)))
 def test_mean_cannot_use_wrong_reciprocal(self):
  node=next(n for n in self.ir.nodes if n.id=='mean_value');expr=replace(node.expression,args=(node.expression.args[0],Expr('const','fp32',value=2.0/4096)))
  self.reject(replace(self.ir,nodes=tuple(replace(n,expression=expr) if n.id==node.id else n for n in self.ir.nodes)))
 def test_second_pass_square_must_consume_first_mean(self):
  node=next(n for n in self.ir.nodes if n.id=='p2_centered_square');centered=node.expression.args[0];sub=replace(centered,args=(centered.args[0],Expr('const','fp32',value=0.0)));bad=replace(node,expression=replace(node.expression,args=(sub,sub)))
  self.reject(replace(self.ir,nodes=tuple(bad if n.id==node.id else n for n in self.ir.nodes)))
 def test_both_public_outputs_have_distinct_bindings(self):
  node=next(n for n in self.ir.nodes if n.id=='output_variance_store');wrong=replace(node,destination_address=replace(node.destination_address,buffer='out_mean'))
  self.reject(replace(self.ir,nodes=tuple(wrong if n.id==node.id else n for n in self.ir.nodes)))
 def test_cross_tile_carries_are_required(self):
  ir=self.prepared[2][0].execution_ir
  self.reject(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='p2_row_carry_dep')),self.bundles[2])
 def test_collective_rounds_are_not_thread_multiples(self):
  node=next(n for n in self.ir.nodes if n.id=='p1_input_reuse');wrong=replace(node,work=replace(node.work,domains=('threads',)))
  self.reject(replace(self.ir,nodes=tuple(wrong if n.id==node.id else n for n in self.ir.nodes)))
 def test_exact_native_cfg_and_host_order_are_retained(self):
  for front,*_ in self.prepared:
   self.assertEqual(len(front.execution_ir.native_functions),1)
   self.assertEqual(tuple((b.formal,b.actual,b.position) for b in front.execution_ir.stages[0].bindings),(('out_mean','out_mean',0),('out_var','out_var',1),('x','x',2)))
 def test_program_mutation_cannot_change_output_store_alias(self):
  front,evidence,program,pa,*_=self.prepared[0];built=build(front.execution_ir,BuildConfig(cost_policy_version=POLICY_M2,projection_rules=RULES_M2))
  self.assertEqual(audit_program(front.execution_ir,built).status,'pass')
  self.assertEqual({n.destination_address.buffer for n in front.execution_ir.nodes if n.id in ('output_mean_store','output_variance_store')},{'out_mean','out_var'})

