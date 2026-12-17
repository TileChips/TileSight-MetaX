"""Real archive and mutation checks for two-pass unbiased variance/std."""
import json,unittest
from dataclasses import replace
from test_m1 import ROOT,real_bundle
from tilesight.c500_prediction.compiler_frontend.api import extract,audit_evidence,FrontendConfig
from tilesight.c500_prediction.compiler_frontend.variance_audit import audit
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import validate_ir,IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig,build,audit_program
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP,RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare

class CooperativeVarianceTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  rows={r['case']:r for r in json.loads((ROOT/'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']}
  cls.bundles=[real_bundle(rows[op+'_'+shape+'_'+dtype]) for op in ('072_reduce_var','073_reduce_std') for shape in ('s1','s2') for dtype in ('d1','d2')]
  cls.front=FrontendConfig(schema='ts-c500.frontend/2.0');cls.config=BuildConfig(cost_policy_version=POLICY_GROUP,projection_rules=RULES_GROUP)
  cls.prepared=[]
  for b in cls.bundles:cls.prepared.append(prepare(b,cls.front,cls.config))
  cls.ir=cls.prepared[0][0].execution_ir
 def rejected(self,ir,b=None):
  try:validate_ir(ir)
  except IRValidationError:return
  self.assertNotEqual(audit(b or self.bundles[0],ir,ir.alignments).status,'pass')
 def test_all_eight_original_cases_complete_three_gates(self):
  for front,evidence,program,pa,export,ea in self.prepared:
   self.assertIsNotNone(program,evidence.diagnostics);self.assertIsNotNone(export,evidence.diagnostics);self.assertIsNotNone(ea,evidence.diagnostics)
   self.assertEqual((front.status,evidence.status,pa.status,ea['status']),('extracted','pass','pass','pass'),evidence.diagnostics)
   self.assertEqual(front.rule_receipt.selected_plugin,'cooperative_variance_std')
 def test_independent_cpu_value_and_collective_path_all_eight(self):
  for front,evidence,program,pa,export,ea in self.prepared:
   self.assertEqual(evidence.status,'pass',evidence.diagnostics)
   self.assertIn('candidate_values',{x.id for x in evidence.lines})
 def test_variance_denominator_must_be_n_minus_one(self):
  n=next(n for n in self.ir.nodes if n.id=='variance_divide');expr=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=4096.0)))
  self.rejected(replace(self.ir,nodes=tuple(replace(x,expression=expr) if x.id==n.id else x for x in self.ir.nodes)))
 def test_mean_must_use_exact_reciprocal_of_n(self):
  n=next(n for n in self.ir.nodes if n.id=='mean_value');expr=replace(n.expression,args=(n.expression.args[0],Expr('const','fp32',value=2.0/4096)))
  self.rejected(replace(self.ir,nodes=tuple(replace(x,expression=expr) if x.id==n.id else x for x in self.ir.nodes)))
 def test_centered_square_depends_on_actual_mean(self):
  n=next(n for n in self.ir.nodes if n.id=='p2_centered_square');sub=replace(n.expression.args[0],args=(n.expression.args[0].args[0],Expr('const','fp32',value=0.0)));expr=replace(n.expression,args=(sub,sub))
  self.rejected(replace(self.ir,nodes=tuple(replace(x,expression=expr) if x.id==n.id else x for x in self.ir.nodes)))
 def test_tile_carry_is_required(self):
  b=self.bundles[2];ir=self.prepared[2][0].execution_ir
  self.rejected(replace(ir,dependencies=tuple(d for d in ir.dependencies if d.id!='p1_row_carry_dep')),b)
 def test_second_pass_zero_seed_occurs_outside_tile_loop(self):
  b=self.bundles[2];ir=self.prepared[2][0].execution_ir;nodes={n.id:n for n in ir.nodes};loop=nodes['p2_source_tile_loop'];self.assertNotIn('initialize_variance_row',loop.children)
  bad=replace(loop,children=loop.children+('initialize_variance_row',));self.rejected(replace(ir,nodes=tuple(bad if n.id==loop.id else n for n in ir.nodes)),b)
 def test_barriers_are_rounds_not_thread_multiples(self):
  n=next(n for n in self.ir.nodes if n.id=='p1_workspace_ready_0');bad=replace(n,work=replace(n.work,domains=('threads',)))
  self.rejected(replace(self.ir,nodes=tuple(bad if x.id==n.id else x for x in self.ir.nodes)))
 def test_std_requires_whole_public_sqrt_node(self):
  b=self.bundles[4];ir=self.prepared[4][0].execution_ir;self.rejected(replace(ir,nodes=tuple(n for n in ir.nodes if n.id!='output_sqrt')),b)
 def test_native_cfg_and_sources_are_retained(self):
  for b,(front,*_) in zip(self.bundles,self.prepared):
   raw=b.artifact('llvm').payload
   self.assertEqual(len(front.execution_ir.native_functions),1)
   self.assertTrue(any('fdiv' in n.expression_syntax for n in front.execution_ir.native_functions[0].instructions))
   self.assertTrue(all(fn.source.sha256 for fn in front.execution_ir.native_functions for fn in fn.instructions))
