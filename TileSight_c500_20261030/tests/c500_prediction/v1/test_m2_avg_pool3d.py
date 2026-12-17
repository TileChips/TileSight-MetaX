"""CPU-only real-archive checks for both admitted AvgPool3d execution paths."""
import unittest
from dataclasses import replace
from itertools import count

from test_m2_padded_average2d import CAMPAIGN, load_bundle
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence, extract,
)
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.api import audit_program, build
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.unified_workflow.batch import selected

SELECTION = "pool_remaining_selection_r01.json"
TARGETS = {f"148_avg_pool3d_s{s}_d{d}" for s in (1, 2) for d in (1, 2)}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_M2, cost_policy_version=POLICY_M2)


class AvgPool3dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [r for r in rows if r["case"] in TARGETS]
        if {r["case"] for r in cls.rows} != TARGETS:
            raise AssertionError("all four original AvgPool3d archives must remain selected")
        cls.bundles = [load_bundle(r) for r in cls.rows]
        cls.fronts = [extract(b, FRONT) for b in cls.bundles]
        cls.irs = [f.execution_ir for f in cls.fronts]
        cls.by_case = {r["case"]: (r, b, f.execution_ir)
                       for r, b, f in zip(cls.rows, cls.bundles, cls.fronts)}

    def test_all_archives_complete_prepare_and_value_audit(self):
        for bundle in self.bundles:
            front, evidence, built, program, exported, export_audit = prepare(bundle, FRONT, BUILD)
            self.assertEqual(front.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(evidence.status, "pass", evidence.diagnostics)
            self.assertEqual(built.status, "built")
            self.assertEqual(program.status, "pass", program.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_wide_and_padded_domains_are_distinct(self):
        by_name = {r["case"]: ir for r, ir in zip(self.rows, self.irs)}
        wide = by_name["148_avg_pool3d_s1_d1"]
        padded = by_name["148_avg_pool3d_s2_d1"]
        self.assertEqual({d.id: d.extent.value for d in wide.domains}, {
            "threads": 256, "native_output_values": 4, "depth_taps": 2,
            "height_taps": 2, "width_taps": 2, "vector_words": 8,
        })
        self.assertEqual({d.id: d.extent.value for d in padded.domains}, {
            "threads": 256, "depth_taps": 2, "height_taps": 3, "width_taps": 3,
        })
        transfer = next(n for n in wide.nodes if n.id == "load_pool_vector_word")
        self.assertEqual((transfer.work.per_invocation.value, transfer.work.unit), (2, "bytes"))
        self.assertEqual(transfer.work.domains, ("threads", "depth_taps", "height_taps", "vector_words"))
        masked = next(n for n in padded.nodes if n.id == "load_pool_tap")
        self.assertEqual(masked.address.mask.op, "and")
        self.assertTrue(hasattr(masked.work.actual_executions, "reason"))
        divisor = next(n for n in padded.nodes if n.id == "normalize_pool_average").expression.args[1]
        self.assertEqual(divisor.op, "cast")
        self.assertEqual(divisor.args[0].op, "max")

    def test_alias_address_divisor_and_guard_mutations_fail_independent_audit(self):
        _, wide_bundle, wide = self.by_case["148_avg_pool3d_s1_d1"]
        _, padded_bundle, padded = self.by_case["148_avg_pool3d_s2_d1"]
        bad_alias = replace(wide, buffers=tuple(
            replace(b, alias_of="public_x") if b.id == "out" else b for b in wide.buffers))
        load = next(n for n in wide.nodes if n.id == "load_pool_vector_word")
        bad_address = replace(wide, nodes=tuple(
            replace(n, address=replace(n.address, indices=(n.address.indices[0],) * 4))
            if n.id == load.id else n for n in wide.nodes))
        divisor = next(n for n in wide.nodes if n.id == "normalize_pool_average")
        wrong_divisor = replace(divisor, expression=Expr("div", "fp32", (
            divisor.expression.args[0], Expr("const", "fp32", value=4.0))))
        bad_divisor = replace(wide, nodes=tuple(
            wrong_divisor if n.id == divisor.id else n for n in wide.nodes))
        guard = next(n for n in padded.nodes if n.id == "valid_tap_guard")
        bad_guard = replace(padded, nodes=tuple(
            replace(n, condition=Expr("const", "bool", value=True)) if n.id == guard.id else n
            for n in padded.nodes))
        for bundle, changed in ((wide_bundle, bad_alias), (wide_bundle, bad_address),
                                (wide_bundle, bad_divisor), (padded_bundle, bad_guard)):
            result = audit_evidence(bundle, changed, changed.alignments)
            self.assertNotEqual(result.status, "pass", result)
            self.assertTrue(result.diagnostics)

    def test_compiler_source_hash_conflict_and_program_mutations_are_rejected(self):
        row, bundle, ir = self.by_case["148_avg_pool3d_s1_d1"]
        changed = replace(bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace("T.float32(8.0)", "T.float32(7.0)", 1))
            if a.id == "tir" else a for a in bundle.artifacts))
        if changed.artifact("tir").payload == bundle.artifact("tir").payload:
            changed = replace(bundle, artifacts=tuple(
                replace(a, payload=a.payload + "\n# altered fixture\n") if a.id == "tir" else a
                for a in bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed, ir, ir.alignments).status, "pass")

        built = build(ir, BUILD)
        from tilesight.modeling.program.contract import Compute, Load, Loop, Sequence
        serial = count()

        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_avgpool_compute_" + str(next(serial)))
                                      for child in children if isinstance(child, Compute))
                return replace(node, children=children)
            if isinstance(node, Loop):
                return replace(node, body=transform(node.body, mode))
            if mode == "engine" and isinstance(node, Load):
                return replace(node, engine="tma")
            return node

        for mode in ("engine", "extra"):
            program = replace(built.program, launches=tuple(
                replace(launch, body=transform(launch.body, mode)) for launch in built.program.launches))
            audit = audit_program(ir, replace(built, program=program))
            self.assertNotEqual(audit.status, "pass", audit)


if __name__ == "__main__":
    unittest.main()
