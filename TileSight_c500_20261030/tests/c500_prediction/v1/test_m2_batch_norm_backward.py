"""Real backward archives and targeted source/IR rejection cases."""
import json
import unittest
from dataclasses import replace

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig, audit_evidence
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare


class BatchNormBackwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign = ROOT / 'run/ts_c500_v1_m2_full_20261104_04910626'
        rows = {r['case']: r for r in json.loads((campaign / 'case_selection.json').read_text())['cases']}
        cls.cases = [f'094_batch_norm_bwd_{shape}_{dtype}'
                     for shape in ('s1', 's2') for dtype in ('d1', 'd2')]
        cls.bundles = [real_bundle(rows[name]) for name in cls.cases]
        cls.frontend = FrontendConfig(schema='ts-c500.frontend/2.0')
        cls.builder = BuildConfig(cost_policy_version=POLICY_M2, projection_rules=RULES_M2)
        cls.prepared = [prepare(bundle, cls.frontend, cls.builder) for bundle in cls.bundles]
        cls.ir = cls.prepared[0][0].execution_ir

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundles[0], ir, ir.alignments)
        self.assertNotEqual(result.status, 'pass', result)
        self.assertTrue(result.diagnostics)

    def changed_source(self, bundle, artifact_id, old, new):
        artifacts = []
        for artifact in bundle.artifacts:
            if artifact.id == artifact_id:
                self.assertIn(old, artifact.payload)
                artifact = replace(artifact, payload=artifact.payload.replace(old, new, 1))
            artifacts.append(artifact)
        return replace(bundle, artifacts=tuple(artifacts))

    def test_four_original_configs_complete_cpu_prepare_gates(self):
        for case, prepared in zip(self.cases, self.prepared):
            front, evidence, built, program_audit, exported, export_audit = prepared
            self.assertEqual(front.rule_receipt.selected_plugin, 'batch_norm_training_backward', case)
            self.assertEqual(front.execution_ir.frontend_version,
                             'compiled-batch-norm-training-backward/1', case)
            self.assertEqual((front.status, evidence.status, built.status, program_audit.status,
                              export_audit['status']), ('extracted', 'pass', 'built', 'pass', 'pass'), case)
            self.assertIn('def build_program', exported.source)
            self.assertIn('def build_variant', exported.source)

    def test_public_dy_cannot_be_rebound_to_x(self):
        bundle = self.changed_source(self.bundles[0], 'wrapper_kernel_leaf',
            '            self._to_channel_major(grad_out),\n            self._to_channel_major(x),',
            '            self._to_channel_major(x),\n            self._to_channel_major(x),')
        result = audit_evidence(bundle, self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, 'pass')
        self.assertTrue(result.diagnostics)

    def test_grad_x_cannot_alias_an_input(self):
        buffers = tuple(replace(b, alias_of='grad_out') if b.id == 'grad_x' else b
                        for b in self.ir.buffers)
        self.rejected(replace(self.ir, buffers=buffers))

    def test_backward_math_cannot_change_to_subtraction(self):
        node = next(n for n in self.ir.nodes if n.id == 'accumulate_grad_weight')
        self.rejected(replace(self.ir, nodes=tuple(
            replace(n, expression=replace(n.expression, op='sub')) if n.id == node.id else n
            for n in self.ir.nodes)))

    def test_output_address_space_cannot_change(self):
        node = next(n for n in self.ir.nodes if n.id == 'load_output_x')
        address = replace(node.address, space='shared')
        self.rejected(replace(self.ir, nodes=tuple(
            replace(n, address=address) if n.id == node.id else n for n in self.ir.nodes)))

    def test_barrier_round_cannot_be_thread_scaled(self):
        node = next(n for n in self.ir.nodes if n.kind == 'sync' and n.sync and n.sync.kind == 'barrier')
        changed = replace(node, work=replace(node.work, domains=('threads',)))
        self.rejected(replace(self.ir, nodes=tuple(changed if n.id == node.id else n
                                                   for n in self.ir.nodes)))

    def test_maca_must_match_tir_formula(self):
        bundle = self.changed_source(self.bundles[0], 'compile_input',
            'do_xhat_frag[0] = (do_xhat_frag[0] + (go_val * x_hat));',
            'do_xhat_frag[0] = (do_xhat_frag[0] - (go_val * x_hat));')
        result = audit_evidence(bundle, self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, 'pass')
        self.assertTrue(result.diagnostics)

    def test_maca_output_must_use_both_gradient_reductions(self):
        bundle = self.changed_source(self.bundles[0], 'compile_input',
            '- sum_do[0]) - (x_hat_1 * sum_do_xhat[0]',
            '- sum_do_xhat[0]) - (x_hat_1 * sum_do_xhat[0]')
        result = audit_evidence(bundle, self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, 'pass')
        self.assertTrue(result.diagnostics)

    def test_actual_and_generated_maca_must_agree(self):
        bundle = self.changed_source(self.bundles[0], 'generated',
            'grad_weight[((int)blockIdx.x)] = sum_do_xhat[0];',
            'grad_weight[((int)blockIdx.x)] = sum_do[0];')
        result = audit_evidence(bundle, self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, 'pass')
        self.assertTrue(result.diagnostics)

    def test_ir_retains_two_tile_carries_and_separate_serial_domains(self):
        self.assertEqual(self.ir.dependencies[0].kind, 'carry')
        self.assertEqual(self.ir.dependencies[1].kind, 'carry')
        self.assertEqual({d.id: d.extent.value for d in self.ir.domains},
                         {'threads': 128, 'reduce_tiles': 64, 'output_tiles': 64})


if __name__ == '__main__':
    unittest.main()
