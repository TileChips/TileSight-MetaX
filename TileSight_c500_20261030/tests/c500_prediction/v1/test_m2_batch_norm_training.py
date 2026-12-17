"""Real BatchNorm training archives, independent IR gate and macro/domain negatives."""
import json
import unittest
from dataclasses import replace

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig, audit_evidence
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare


class BatchNormTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        campaign = ROOT / 'run/ts_c500_v1_m2_full_20261104_04910626'
        rows = {r['case']: r for r in json.loads((campaign / 'case_selection.json').read_text())['cases']}
        cls.cases = [f'093_batch_norm_fwd_{shape}_{dtype}'
                     for shape in ('s1', 's2') for dtype in ('d1', 'd2')]
        cls.bundles = [real_bundle(rows[name]) for name in cls.cases]
        cls.frontend = FrontendConfig(schema='ts-c500.frontend/2.0')
        cls.builder = BuildConfig(cost_policy_version=POLICY_M2, projection_rules=RULES_M2)
        cls.prepared = [prepare(bundle, cls.frontend, cls.builder) for bundle in cls.bundles]
        cls.ir = cls.prepared[0][0].execution_ir

    def changed(self, node_id, **fields):
        return replace(self.ir, nodes=tuple(replace(n, **fields) if n.id == node_id else n
                                             for n in self.ir.nodes))

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundles[0], ir, ir.alignments)
        self.assertNotEqual(result.status, 'pass', result)
        self.assertTrue(result.diagnostics)

    def modified_source(self, bundle, artifact_id, old, new):
        changed = []
        for artifact in bundle.artifacts:
            if artifact.id == artifact_id:
                self.assertIn(old, artifact.payload)
                artifact = replace(artifact, payload=artifact.payload.replace(old, new, 1))
            changed.append(artifact)
        return replace(bundle, artifacts=tuple(changed))

    def test_four_original_configurations_complete_all_cpu_gates(self):
        for case, prepared in zip(self.cases, self.prepared):
            front, evidence, built, program_audit, exported, export_audit = prepared
            self.assertEqual(front.rule_receipt.selected_plugin, 'batch_norm_training_forward', case)
            self.assertEqual(front.execution_ir.frontend_version,
                             'compiled-batch-norm-training-forward/1', case)
            self.assertEqual((front.status, evidence.status, built.status, program_audit.status,
                              exported.status, export_audit['status']),
                             ('extracted', 'pass', 'built', 'pass', 'exported', 'pass'), case)
            self.assertIn('def build_program', exported.source)
            self.assertIn('def build_variant', exported.source)

    def test_public_output_cannot_alias_input(self):
        buffers = tuple(replace(b, alias_of='public_x', byte_offset=Expr('const','i64',value=0))
                        if b.id == 'y' else b for b in self.ir.buffers)
        self.rejected(replace(self.ir, buffers=buffers))

    def test_population_variance_cannot_be_replaced_by_centered_pass(self):
        node = next(n for n in self.ir.nodes if n.id == 'compute_population_variance')
        self.rejected(self.changed(node.id, expression=replace(node.expression, op='add')))

    def test_reduction_tile_domain_cannot_be_doubled(self):
        domains = tuple(replace(d, extent=Expr('const','i64',value=128)) if d.id == 'reduce_tiles' else d
                        for d in self.ir.domains)
        self.rejected(replace(self.ir, domains=domains))

    def test_collective_barrier_round_is_not_thread_scaled(self):
        node = next(n for n in self.ir.nodes if n.kind == 'sync' and n.sync and n.sync.kind == 'barrier')
        changed = replace(node, work=replace(node.work, domains=('threads',)))
        self.rejected(replace(self.ir, nodes=tuple(changed if n.id == node.id else n for n in self.ir.nodes)))

    def test_thread_zero_running_update_guard_is_required(self):
        node = next(n for n in self.ir.nodes if n.id == 'thread_zero_running_stat_update')
        self.rejected(self.changed(node.id, condition=Expr('const','bool',value=True)))

    def test_second_sqrt_kindof_wrapper_is_not_dropped(self):
        node = next(n for n in self.ir.nodes if n.id == 'sqrtf_output_classification')
        self.rejected(self.changed(node.id, native_support=None))

    def test_tir_population_math_must_match_lowered_sources(self):
        bundle = self.bundles[0]
        changed = []
        for artifact in bundle.artifacts:
            if artifact.role == 'tir':
                payload = artifact.payload.replace('sq_result[0] / T.float32(8192.0)',
                                                    'sq_result[0] + T.float32(8192.0)', 1)
                self.assertNotEqual(payload, artifact.payload)
                artifact = replace(artifact, payload=payload)
            changed.append(artifact)
        self.rejected(self.ir, replace(bundle, artifacts=tuple(changed)))

    def test_private_statistics_outputs_are_channel_fp32_views(self):
        bundle = self.modified_source(
            self.bundles[0], 'wrapper_kernel_leaf',
            'mean_out = torch.empty(self.C, device=x.device, dtype=torch.float32)',
            'mean_out = torch.empty(x.numel(), device=x.device, dtype=torch.float32)')
        self.rejected(self.ir, bundle)

    def test_public_channel_dispatch_must_reach_kernel_constructor(self):
        bundle = self.modified_source(
            self.bundles[0], 'wrapper_operator_leaf',
            'C = x.shape[1]', 'C = x.shape[2]')
        self.rejected(self.ir, bundle)


if __name__ == '__main__':
    unittest.main()
