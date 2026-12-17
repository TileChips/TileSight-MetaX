"""Focused tests for all four original MaxPool2d compiler configurations."""
import unittest
from dataclasses import replace
from itertools import count

from test_m2_padded_average2d import CAMPAIGN, load_bundle
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence,
)
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.api import audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.unified_workflow.batch import selected


SELECTION = "pool_remaining_selection_r01.json"
TARGETS = {
    "144_max_pool2d_s1_d1", "144_max_pool2d_s1_d2",
    "144_max_pool2d_s2_d1", "144_max_pool2d_s2_d2",
}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_M2, cost_policy_version=POLICY_M2)


class MaxPool2dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [row for row in rows if row["case"] in TARGETS]
        if {row["case"] for row in cls.rows} != TARGETS:
            raise AssertionError("selection does not retain the exact four original cases")
        cls.bundles = [load_bundle(row) for row in cls.rows]
        cls.results = [prepare(bundle, FRONT, BUILD) for bundle in cls.bundles]
        cls.irs = [item[0].execution_ir for item in cls.results]
        cls.bundle = cls.bundles[0]
        cls.ir = cls.irs[0]
        cls.built = cls.results[0][2]

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundle, ir, ir.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics)

    def test_all_original_configs_pass_static_frontend_and_program_gates(self):
        for row, bundle, result in zip(self.rows, self.bundles, self.results):
            front, evidence_audit, built, program_audit, exported, export_audit = result
            self.assertEqual(bundle.status, "ready", bundle.diagnostics)
            self.assertEqual(front.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(front.execution_ir.case_id, row["case"])
            self.assertEqual(evidence_audit.status, "pass", evidence_audit.diagnostics)
            self.assertEqual(program_audit.status, "pass", program_audit.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_domains_carries_masked_edges_and_work_units_are_explicit(self):
        for row, ir in zip(self.rows, self.irs):
            domains = {d.id: (d.kind, d.extent.value) for d in ir.domains}
            self.assertEqual(domains["threads"], ("threads", 256))
            self.assertEqual(domains["horizontal_outputs"], ("serial", 2))
            self.assertEqual(domains["output_rows"], ("serial", 4))
            self.assertEqual(len(ir.dependencies), 2)
            self.assertEqual({d.loop for d in ir.dependencies},
                             {"horizontal_tap_loop", "vertical_tap_loop"})
            load = next(n for n in ir.nodes if n.id == "load_pool_tap")
            self.assertEqual(load.work.unit, "bytes")
            self.assertEqual(load.work.domains, ("threads", "stage_rows", "stage_columns"))
            if "_s1_" in row["case"]:
                self.assertTrue(hasattr(load.work.actual_executions, "reason"))
                self.assertIn("edge predicates", load.work.actual_executions.reason)
            else:
                self.assertEqual(load.work.actual_executions.value,
                                 256 * domains["stage_rows"][1] * domains["stage_columns"][1])
            syncs = [n for n in ir.nodes if n.kind == "sync"]
            self.assertEqual(syncs, [])

    def test_public_output_roots_mask_addresses_and_math_are_audited(self):
        changed = []
        changed.append(replace(self.ir, buffers=tuple(
            replace(b, alias_of="public_x") if b.id == "public_out" else b
            for b in self.ir.buffers)))
        changed.append(replace(self.ir, nodes=tuple(
            replace(n, address=replace(n.address, mask=Expr("const", "bool", value=True)))
            if n.id == "load_pool_tap" else n
            for n in self.ir.nodes)))
        update = next(n for n in self.ir.nodes if n.id == "update_vertical_max")
        condition = replace(update.expression.args[0], args=(
            update.expression.args[0].args[0],
            replace(update.expression.args[0].args[1], op="lt")))
        changed.append(replace(self.ir, nodes=tuple(
            replace(n, expression=replace(n.expression, args=(condition, *n.expression.args[1:])))
            if n.id == update.id else n for n in self.ir.nodes)))
        changed.append(replace(self.ir, domains=tuple(
            replace(d, extent=Expr("const", "i64", value=128))
            if d.id == "threads" else d for d in self.ir.domains)))
        for ir in changed:
            self.rejected(ir)

    def test_program_mutations_of_load_engine_and_unmapped_compute_are_rejected(self):
        from tilesight.modeling.program.contract import Compute, Load, Loop, Sequence

        next_id = count()

        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_maxpool_compute_" + str(next(next_id)))
                                      for child in children if isinstance(child, Compute))
                return replace(node, children=children)
            if isinstance(node, Loop):
                return replace(node, body=transform(node.body, mode))
            if mode == "engine" and isinstance(node, Load) and node.op_id == "load_pool_tap":
                return replace(node, engine="tma")
            return node

        for mode in ("engine", "extra"):
            program = replace(self.built.program, launches=tuple(
                replace(launch, body=transform(launch.body, mode))
                for launch in self.built.program.launches))
            result = audit_program(self.ir, replace(self.built, program=program))
            self.assertNotEqual(result.status, "pass", result)


if __name__ == "__main__":
    unittest.main()
