"""Real-archive static gates for adaptive MaxPool2d value+index outputs."""
import unittest
from dataclasses import replace

from test_m1 import ROOT
from test_m2_padded_average2d import BUILD, FRONT, load_bundle
from tilesight.c500_prediction.compiler_frontend.api import audit_evidence, extract
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.unified_workflow.batch import selected

CAMPAIGN = ROOT / "run/ts_c500_v1_m2_full_20261104_04910626"
SELECTION = "pool_remaining_selection_r01.json"
TARGETS = {
    "150_adaptive_max_pool2d_s1_d1", "150_adaptive_max_pool2d_s1_d2",
    "150_adaptive_max_pool2d_s2_d1", "150_adaptive_max_pool2d_s2_d2",
}


class AdaptiveMaxPool2dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = [row for row in selected(CAMPAIGN, SELECTION) if row["case"] in TARGETS]
        if {row["case"] for row in rows} != TARGETS:
            raise AssertionError("selection must contain the four pinned original adaptive cases")
        cls.rows = rows
        cls.bundles = [load_bundle(row) for row in rows]
        if any(bundle.status != "ready" for bundle in cls.bundles):
            raise AssertionError([bundle.diagnostics for bundle in cls.bundles])

    def test_all_four_original_cases_pass_static_ir_program_and_export(self):
        for bundle in self.bundles:
            front, evidence, built, program, exported, export_audit = prepare(bundle, FRONT, BUILD)
            self.assertEqual(front.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(front.execution_ir.frontend_version,
                             "compiled-adaptive-max-pool2d-indices/1")
            self.assertEqual(evidence.status, "pass", evidence.diagnostics)
            self.assertEqual(program.status, "pass", program.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_wrong_alias_shape_and_shared_address_are_rejected(self):
        bundle = self.bundles[0]
        ir = extract(bundle, FRONT).execution_ir
        mutations = []

        mutations.append(replace(ir, buffers=tuple(
            replace(buffer, alias_of="public_x", byte_offset=Expr("const", "i64", value=0))
            if buffer.id == "out" else buffer for buffer in ir.buffers)))
        mutations.append(replace(ir, buffers=tuple(
            replace(buffer, shape=tuple(Expr("const", "i64", value=1) for _ in buffer.shape))
            if buffer.id == "public_out" else buffer for buffer in ir.buffers)))
        mutations.append(replace(ir, nodes=tuple(
            replace(node, address=replace(node.address, indices=(Expr("const", "i64", value=0), *node.address.indices[1:])))
            if node.id == "stage_four_input_planes" else node for node in ir.nodes)))
        mutations.append(replace(ir, nodes=tuple(
            replace(node, destination_address=replace(node.destination_address, buffer="out"))
            if node.id == "store_adaptive_index" else node for node in ir.nodes)))

        for candidate in mutations:
            with self.subTest(case=bundle.identity.case_id, mutation=len(mutations)):
                report = audit_evidence(bundle, candidate, candidate.alignments)
                self.assertEqual(report.status, "failed", report)
                self.assertTrue(any(item.severity == "error" for item in report.diagnostics))

    def test_s2_active_lane_and_collective_round_mutations_are_rejected(self):
        bundle = next(b for b in self.bundles if b.identity.case_id.endswith("s2_d1"))
        ir = extract(bundle, FRONT).execution_ir
        mutations = []
        mutations.append(replace(ir, nodes=tuple(
            replace(node, condition=Expr("lt", "bool", (
                Expr("add", "i64", (Expr("mul", "i64", (
                    Expr("symbol", "i64", symbol="output_chunk"),
                    Expr("const", "i64", value=128))),
                    Expr("symbol", "i64", symbol="tx"))),
                Expr("const", "i64", value=256))))
            if node.id == "active_output_lane" else node for node in ir.nodes)))
        mutations.append(replace(ir, nodes=tuple(
            replace(node, work=replace(node.work,
                                       actual_executions=Expr("const", "i64", value=128)))
            if node.id == "shared_tile_ready" else node for node in ir.nodes)))
        for candidate in mutations:
            report = audit_evidence(bundle, candidate, candidate.alignments)
            self.assertEqual(report.status, "failed", report)
            self.assertTrue(any(item.severity == "error" for item in report.diagnostics))

