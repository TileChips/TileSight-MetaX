"""Focused real-archive tests for the MaxPool3d scalar-tile family."""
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


SELECTION = "pool_max3d_selection_r04.json"
TARGETS = {
    "145_max_pool3d_s1_d1", "145_max_pool3d_s1_d2",
    "145_max_pool3d_s2_d1", "145_max_pool3d_s2_d2",
}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_M2, cost_policy_version=POLICY_M2)


class MaxPool3dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [r for r in rows if r["case"] in TARGETS]
        if {r["case"] for r in cls.rows} != TARGETS:
            raise AssertionError("selection must retain all 378 identities and the four target archives")
        cls.bundles = [load_bundle(r) for r in cls.rows]
        if any(b.status != "ready" for b in cls.bundles):
            raise AssertionError([b.diagnostics for b in cls.bundles])
        cls.fronts = [extract(b, FRONT) for b in cls.bundles]
        cls.irs = [f.execution_ir for f in cls.fronts]
        cls.ir = cls.irs[0]
        cls.bundle = cls.bundles[0]
        cls.built = build(cls.ir, BUILD)

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundle, ir, ir.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics)

    def test_four_original_configurations_pass_source_program_and_export_gates(self):
        for bundle in self.bundles:
            front, evidence_audit, built, program_audit, exported, export_audit = prepare(
                bundle, FRONT, BUILD)
            self.assertEqual(front.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(evidence_audit.status, "pass", evidence_audit.diagnostics)
            self.assertEqual(program_audit.status, "pass", program_audit.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_window_domains_carry_and_missing_invocation_fields_are_explicit(self):
        expected = {
            "145_max_pool3d_s1_d1": ((1, 2, 2), (1, 2, 2), 16, 112),
            "145_max_pool3d_s1_d2": ((1, 2, 2), (1, 2, 2), 16, 112),
            "145_max_pool3d_s2_d1": ((2, 2, 2), (2, 2, 2), 8, 56),
            "145_max_pool3d_s2_d2": ((2, 2, 2), (2, 2, 2), 8, 56),
        }
        for row, ir in zip(self.rows, self.irs):
            case = row["case"]
            window, stride, depth, spatial = expected[case]
            domains = {d.id: d.extent.value for d in ir.domains}
            self.assertEqual(domains, {"threads": 128, "native_output_tiles": 4,
                                       "depth_window": window[0], "height_window": 2,
                                       "width_window": 2})
            self.assertEqual({d.loop for d in ir.dependencies}, {"pool_depth_loop"})
            self.assertEqual(ir.dependencies[0].kind, "carry")
            detail = next(d.message for d in ir.diagnostics
                          if d.code == "MAXPOOL3D_INVOCATION_FIELDS_UNKNOWN")
            self.assertIn("kernel_size", detail)
            self.assertIn("ceil_mode", detail)
            # Each CTA owns 128 threads × four native serial output tiles.
            output_spatial = spatial // 2
            self.assertEqual(ir.stages[0].grid[0].value,
                             depth * output_spatial * output_spatial)

    def test_public_output_roots_shapes_strides_and_aliases_are_checked(self):
        mutations = (
            replace(self.ir, buffers=tuple(
                replace(b, alias_of="public_x") if b.id == "public_out" else b
                for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(
                replace(b, shape=(Expr("const", "i64", value=1),) * 5) if b.id == "public_out" else b
                for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(
                replace(b, strides=(Expr("const", "i64", value=1),) * 5) if b.id == "public_x" else b
                for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(
                replace(b, alias_of="public_out") if b.id == "public_x" else b
                for b in self.ir.buffers)),
        )
        for changed in mutations:
            self.rejected(changed)

    def test_source_window_math_address_and_parallel_mapping_mutations_are_rejected(self):
        load = next(n for n in self.ir.nodes if n.id == "load_pool_tap")
        wrong_address = replace(load.address, indices=(load.address.indices[0],
                                Expr("const", "i64", value=0), *load.address.indices[2:]))
        changed_address = replace(self.ir, nodes=tuple(
            replace(n, address=wrong_address) if n.id == load.id else n for n in self.ir.nodes))
        update = next(n for n in self.ir.nodes if n.id == "update_pool_max")
        wrong_compare = replace(update.expression.args[0].args[1], op="lt")
        wrong_condition = replace(update.expression.args[0], args=(
            update.expression.args[0].args[0], wrong_compare))
        wrong_update = replace(update, expression=replace(update.expression,
                                 args=(wrong_condition, *update.expression.args[1:])))
        changed_math = replace(self.ir, nodes=tuple(
            wrong_update if n.id == update.id else n for n in self.ir.nodes))
        changed_tile = replace(self.ir, domains=tuple(
            replace(d, extent=Expr("const", "i64", value=5))
            if d.id == "native_output_tiles" else d for d in self.ir.domains))
        changed_participants = replace(self.ir, domains=tuple(
            replace(d, extent=Expr("const", "i64", value=64))
            if d.id == "threads" else d for d in self.ir.domains))
        for changed in (changed_address, changed_math, changed_tile, changed_participants):
            self.rejected(changed)

    def test_execution_count_cannot_be_relabelled_or_multiplied(self):
        load = next(n for n in self.ir.nodes if n.id == "load_pool_tap")
        work = replace(load.work, actual_executions=Expr("const", "i64", value=128 * 4))
        changed = replace(self.ir, nodes=tuple(
            replace(n, work=work) if n.id == load.id else n for n in self.ir.nodes))
        self.rejected(changed)

    def test_tir_and_c_source_conflicts_are_rejected(self):
        tir = self.bundle.artifact("tir")
        self.assertIn('T.float32(-1.0)', tir.payload)
        changed_tir = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace('T.float32(-1.0)', 'T.float32(-0.5)', 1))
            if a.id == "tir" else a for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_tir, self.ir, self.ir.alignments).status, "pass")

        maca = self.bundle.artifact("compile_input")
        self.assertIn("run < v", maca.payload)
        changed_maca = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace("run < v", "run <= v", 1))
            if a.id == "compile_input" else a for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_maca, self.ir, self.ir.alignments).status, "pass")

    def test_official_program_actual_load_engine_and_unmapped_compute_are_rejected(self):
        from tilesight.modeling.program.contract import Compute, Load, Loop, Sequence

        next_id = count()

        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_pool_compute_" + str(next(next_id)))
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
