"""Real archive, IR, independent audit and official Program gates."""
import json
import unittest
from dataclasses import replace

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig
from tilesight.c500_prediction.compiler_frontend.normalization_audit import audit
from tilesight.c500_prediction.execution_ir.validation import validate_ir, IRValidationError
from tilesight.c500_prediction.program_builder.api import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP, RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare


class CooperativeNormalizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = {r['case']: r for r in json.loads(
            (ROOT / 'run/ts_c500_v1_m2_full_20261104_04910626/case_selection.json').read_text())['cases']}
        names = ('077_logsumexp_s1_d1', '077_logsumexp_s1_d2',
                 '078_softmax_s1_d1', '078_softmax_s2_d2',
                 '079_log_softmax_s1_d1', '079_log_softmax_s1_d2')
        cls.bundles = [real_bundle(rows[name]) for name in names]
        cls.prepared = [prepare(
            bundle,
            FrontendConfig(schema='ts-c500.frontend/2.0'),
            BuildConfig(cost_policy_version=POLICY_GROUP, projection_rules=RULES_GROUP))
            for bundle in cls.bundles]
        cls.irs = [record[0].execution_ir for record in cls.prepared]

    def test_real_cases_pass_extraction_evidence_program_and_export(self):
        for front, evidence, program, program_audit, exported, export_audit in self.prepared:
            self.assertEqual(front.status, 'extracted')
            expected = {'077': 'logsumexp', '078': 'softmax', '079': 'log_softmax'}[
                front.execution_ir.case_id[:3]]
            self.assertEqual(front.rule_receipt.selected_plugin, expected)
            self.assertEqual(evidence.status, 'pass', evidence.diagnostics)
            self.assertEqual(program.status, 'built')
            self.assertEqual(program_audit.status, 'pass', program_audit.diagnostics)
            self.assertEqual(exported.status, 'exported')
            self.assertEqual(export_audit['status'], 'pass')

    def test_public_input_and_output_have_separate_backing_roots(self):
        for ir in self.irs:
            buffers = {b.id: b for b in ir.buffers}
            self.assertEqual(buffers['x'].alias_of, 'public_x')
            self.assertEqual(buffers['y'].alias_of, 'public_y')
            self.assertNotEqual(buffers['public_x'].id, buffers['public_y'].id)
            self.assertIsNone(buffers['public_x'].alias_of)
            self.assertIsNone(buffers['public_y'].alias_of)

    def test_wrong_public_alias_is_rejected_by_independent_audit(self):
        bundle = self.bundles[0]
        ir = self.irs[0]
        bad = replace(ir, buffers=tuple(
            replace(b, alias_of='public_x') if b.id == 'y' else b for b in ir.buffers))
        self.assertNotEqual(audit(bundle, bad, bad.alignments).status, 'pass')

    def test_wrong_output_formula_is_rejected(self):
        bundle = self.bundles[3]
        ir = self.irs[3]
        node = next(n for n in ir.nodes if n.id == 'output_element_value')
        wrong = replace(node, expression=replace(node.expression, op='add'))
        bad = replace(ir, nodes=tuple(wrong if n.id == node.id else n for n in ir.nodes))
        self.assertNotEqual(audit(bundle, bad, bad.alignments).status, 'pass')

    def test_wrong_physical_store_space_is_rejected(self):
        bundle = self.bundles[3]
        ir = self.irs[3]
        node = next(n for n in ir.nodes if n.id == 'output_shared_to_global')
        wrong_address = replace(node.address, buffer='x', space='global')
        wrong = replace(node, address=wrong_address, buffer_reads=('x',))
        bad = replace(ir, nodes=tuple(wrong if n.id == node.id else n for n in ir.nodes))
        self.assertNotEqual(audit(bundle, bad, bad.alignments).status, 'pass')

    def test_barriers_count_rounds_once_and_exclude_participant_lanes(self):
        for ir in self.irs:
            barriers = [n for n in ir.nodes if n.sync and n.sync.kind == 'barrier']
            self.assertEqual(len(barriers), 10 if 'logsumexp' in ir.case_id else 12)
            for node in barriers:
                self.assertEqual(node.work.unit, 'barrier_rounds')
                self.assertNotIn('threads', node.work.domains)
                self.assertEqual(node.sync.participants, ('threads',))
            tiles = next(d.extent.value for d in ir.domains if d.id == 'source_tiles')
            expected = (10 if 'logsumexp' in ir.case_id else 12) * tiles
            self.assertEqual(sum(n.work.actual_executions.value for n in barriers), expected)

    def test_schema_rejects_barrier_thread_multiplier(self):
        ir = self.irs[0]
        node = next(n for n in ir.nodes if n.id == 'before_max_collective')
        wrong = replace(node, work=replace(node.work, domains=('threads', 'source_tiles')))
        bad = replace(ir, nodes=tuple(wrong if n.id == node.id else n for n in ir.nodes))
        with self.assertRaises(IRValidationError):
            validate_ir(bad)

    def test_unmapped_extra_compute_is_rejected(self):
        bundle = self.bundles[0]
        ir = self.irs[0]
        extra = replace(next(n for n in ir.nodes if n.id == 'logsumexp_output_value'),
                        id='unmapped_extra_compute')
        bad = replace(ir, nodes=ir.nodes + (extra,))
        self.assertNotEqual(audit(bundle, bad, bad.alignments).status, 'pass')


if __name__ == '__main__':
    unittest.main()
