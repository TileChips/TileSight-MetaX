"""Real BatchNorm inference archives and independent evidence-audit mutations."""
import json
import unittest
from dataclasses import replace

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig
from tilesight.c500_prediction.compiler_frontend.batch_norm_audit import audit
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import IRValidationError, validate_ir
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare


class BatchNormInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign = ROOT / 'run/ts_c500_v1_m2_full_20261104_04910626'
        rows = {r['case']: r for r in json.loads((campaign / 'case_selection.json').read_text())['cases']}
        cls.cases = [f'107_batch_norm_inference_{shape}_{dtype}'
                     for shape in ('s1', 's2') for dtype in ('d1', 'd2')]
        cls.bundles = [real_bundle(rows[name]) for name in cls.cases]
        cls.frontend = FrontendConfig(schema='ts-c500.frontend/2.0')
        cls.builder = BuildConfig(cost_policy_version=POLICY_M2, projection_rules=RULES_M2)
        cls.prepared = [prepare(bundle, cls.frontend, cls.builder) for bundle in cls.bundles]
        cls.ir = cls.prepared[0][0].execution_ir

    def rejected(self, ir, bundle=None):
        try:
            validate_ir(ir)
        except IRValidationError:
            return
        self.assertNotEqual(audit(bundle or self.bundles[0], ir, ir.alignments).status, 'pass')

    def test_four_original_configurations_complete_all_cpu_gates(self):
        for case, prepared in zip(self.cases, self.prepared):
            front, evidence, built, program_audit, exported, export_audit = prepared
            self.assertEqual(front.rule_receipt.selected_plugin, 'batch_norm_inference', case)
            self.assertEqual(front.execution_ir.frontend_version, 'compiled-batch-norm-inference/1')
            self.assertEqual((front.status, evidence.status, built.status, program_audit.status,
                              exported.status, export_audit['status']),
                             ('extracted', 'pass', 'built', 'pass', 'exported', 'pass'), case)

    def test_wrong_public_output_alias_is_rejected(self):
        buffers = tuple(replace(b, alias_of='public_x') if b.id == 'y' else b
                        for b in self.ir.buffers)
        self.rejected(replace(self.ir, buffers=buffers))

    def test_wrong_public_stride_is_rejected(self):
        buffers = tuple(replace(b, strides=tuple(Expr('const', 'i64', value=1)
                                                 for _ in b.strides))
                        if b.id == 'public_x' else b for b in self.ir.buffers)
        self.rejected(replace(self.ir, buffers=buffers))

    def test_wrong_affine_sign_is_rejected(self):
        nodes = tuple(replace(n, expression=replace(n.expression.args[0], op='sub'))
                      if n.id == 'apply_affine_value' else n for n in self.ir.nodes)
        self.rejected(replace(self.ir, nodes=nodes))

    def test_shift_shared_offset_is_rejected(self):
        buffers = tuple(replace(b, byte_offset=Expr('const', 'i64', value=0))
                        if b.id == 'shift' else b for b in self.ir.buffers)
        self.rejected(replace(self.ir, buffers=buffers))

    def test_shared_barrier_cannot_be_multiplied_by_threads(self):
        barrier = next(n for n in self.ir.nodes if n.id == 'shared_parameters_ready')
        changed = replace(barrier, work=replace(barrier.work, domains=('threads',)))
        self.rejected(replace(self.ir, nodes=tuple(changed if n.id == barrier.id else n
                                                   for n in self.ir.nodes)))

    def test_native_graph_instruction_must_map_exactly_once(self):
        native = self.ir.native_functions[0]
        changed = replace(native, instructions=native.instructions[:-1])
        self.rejected(replace(self.ir, native_functions=(changed,)))


if __name__ == '__main__':
    unittest.main()
