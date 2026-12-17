"""Original AdaptiveLayerNorm archive gates and family-specific anti-regressions."""
import json
import tempfile
import unittest
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

from test_m1 import ROOT, real_bundle
from test_m2_spatial_repair import repin
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence, extract,
)
from tilesight.c500_prediction.compiler_frontend.parsers.static import UnsupportedSyntax
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import IRValidationError, validate_ir
from tilesight.c500_prediction.program_builder.api import audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP, RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare


CAMPAIGN = ROOT / "run/ts_c500_v1_m2_full_20261104_04910626"
CASES = tuple(f"103_adaptive_layer_norm_{shape}_{dtype}"
              for shape in ("s1", "s2") for dtype in ("d1", "d2"))
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILDER = BuildConfig(cost_policy_version=POLICY_GROUP, projection_rules=RULES_GROUP)


def rewrite(value, predicate, update):
    if isinstance(value, tuple):
        return tuple(rewrite(item, predicate, update) for item in value)
    if isinstance(value, list):
        return [rewrite(item, predicate, update) for item in value]
    if isinstance(value, dict):
        return {key: rewrite(item, predicate, update) for key, item in value.items()}
    if is_dataclass(value):
        if predicate(value):
            return update(value)
        return replace(value, **{field.name: rewrite(getattr(value, field.name), predicate, update)
                                for field in fields(value) if field.init})
    return value


class AdaptiveLayerNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = {row["case"]: row for row in json.loads((CAMPAIGN / "case_selection.json").read_text())["cases"]}
        cls.cases = CASES
        cls.bundles = [real_bundle(rows[name]) for name in CASES]
        cls.prepared = [prepare(bundle, FRONT, BUILDER) for bundle in cls.bundles]
        cls.irs = [prepared[0].execution_ir for prepared in cls.prepared]
        cls.ir = cls.irs[0]

    def changed(self, ir, node_id, **updates):
        return replace(ir, nodes=tuple(replace(node, **updates) if node.id == node_id else node
                                       for node in ir.nodes))

    def rejected(self, ir, bundle=None):
        try:
            validate_ir(ir)
        except IRValidationError:
            return
        result = audit_evidence(bundle or self.bundles[0], ir, ir.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics, result)

    def test_all_four_original_dtype_and_tile_domains_complete_cpu_workflow(self):
        for case, prepared in zip(self.cases, self.prepared):
            frontend, evidence, built, program_audit, exported, export_audit = prepared
            self.assertEqual(frontend.rule_receipt.selected_plugin, "adaptive_layer_norm", case)
            self.assertEqual(frontend.execution_ir.fixture_kind, "compiler_extraction", case)
            self.assertEqual((frontend.status, evidence.status, built.status, program_audit.status,
                              exported.status, export_audit["status"]),
                             ("extracted", "pass", "built", "pass", "exported", "pass"), case)
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_route_uses_compiler_structure_not_case_label(self):
        bundle = self.bundles[0]
        renamed = replace(bundle, identity=replace(bundle.identity, case_id="renamed_case"))
        frontend = extract(renamed, FRONT)
        self.assertEqual(frontend.rule_receipt.selected_plugin, "adaptive_layer_norm")

    def test_output_alias_to_input_rejected(self):
        self.rejected(replace(self.ir, buffers=tuple(
            replace(buf, alias_of="x") if buf.id == "y" else buf for buf in self.ir.buffers)))

    def test_public_input_shape_and_stride_rejected(self):
        for field, values in (("shape", (Expr("const", "i64", value=1024), Expr("const", "i64", value=1151))),
                              ("strides", (Expr("const", "i64", value=1), Expr("const", "i64", value=1)))):
            changed = replace(self.ir, buffers=tuple(replace(buf, **{field: values}) if buf.id == "x" else buf
                                                     for buf in self.ir.buffers))
            self.rejected(changed)

    def test_tir_input_guard_mask_is_required(self):
        node = next(n for n in self.ir.nodes if n.id == "load_active_x_half2")
        self.rejected(self.changed(self.ir, node.id,
                                   address=replace(node.address, mask=Expr("const", "bool", value=True))))

    def test_padding_false_arm_must_write_zero_to_shared_tile(self):
        node = next(n for n in self.ir.nodes if n.id == "write_padded_zero_half2")
        wrong_mask = replace(node.destination_address, mask=Expr("const", "bool", value=True))
        self.rejected(self.changed(self.ir, node.id, destination_address=wrong_mask))
        wrong_target = replace(node.destination_address, buffer="x")
        self.rejected(self.changed(self.ir, node.id, destination_address=wrong_target))

    def test_padding_half2_pack_retains_both_zero_lanes(self):
        broken = replace(self.ir, buffers=tuple(
            replace(buf, shape=(Expr("const", "i64", value=1),)) if buf.id == "padding_zero" else buf
            for buf in self.ir.buffers))
        self.rejected(broken)

    def test_s2_shared_copy_target_and_output_address_are_exact(self):
        ir = self.irs[2]
        node = next(n for n in ir.nodes if n.id == "copy_shared_to_x_local")
        wrong = replace(node.destination_address, buffer="scale_local")
        self.rejected(self.changed(ir, node.id, destination_address=wrong), self.bundles[2])
        store = next(n for n in ir.nodes if n.id == "store_output")
        self.rejected(self.changed(ir, store.id,
                                   destination_address=replace(store.destination_address, buffer="x")),
                      self.bundles[2])

    def test_wrong_mean_denominator_and_padded_variance_correction_rejected(self):
        mean = next(n for n in self.ir.nodes if n.id == "compute_mean")
        expr = replace(mean.expression, args=(mean.expression.args[0], Expr("const", "fp32", value=1153.0)))
        self.rejected(self.changed(self.ir, mean.id, expression=expr))
        rstd = next(n for n in self.ir.nodes if n.id == "compute_rstd")
        self.rejected(self.changed(self.ir, rstd.id, expression=replace(rstd.expression, op="sqrt")))

    def test_per_element_affine_and_storage_cast_rejected(self):
        output = next(n for n in self.ir.nodes if n.id == "output_affine_value")
        self.rejected(self.changed(self.ir, output.id, buffer_writes=("x",)))
        bad = replace(output.expression.args[0], op="sub")
        self.rejected(self.changed(self.ir, output.id, expression=replace(output.expression, args=(bad,))))

    def test_second_carry_or_barrier_cannot_be_removed(self):
        self.rejected(replace(self.ir, dependencies=tuple(
            edge for edge in self.ir.dependencies if edge.loop != "p2_private_loop")))
        missing = replace(self.ir, nodes=tuple(n for n in self.ir.nodes if n.id != "second_reduction_ready"))
        self.rejected(missing)

    def test_fresh_hash_consistent_tir_conflict_is_rejected(self):
        original = self.bundles[0]
        tir = original.artifact("tir").payload
        self.assertIn("T.float32(1152.0)", tir)
        changed_tir = tir.replace("T.float32(1152.0)", "T.float32(1153.0)", 1)
        with tempfile.TemporaryDirectory(prefix="c500_adaptive_tir_conflict_", dir="/tmp") as tmp:
            bundle, _ = repin(original, Path(tmp), tir=changed_tir)
            self.assertEqual(bundle.status, "ready", bundle.diagnostics)
            try:
                frontend = extract(bundle, FRONT)
            except UnsupportedSyntax:
                return
            self.assertNotEqual(frontend.status, "extracted", frontend)

    def test_program_memory_space_engine_and_unmapped_compute_rejected(self):
        frontend, evidence, built, program_audit, _exported, _export_audit = self.prepared[0]
        from tilesight.modeling.program.contract import Compute, Load, Sequence

        wrong_space = rewrite(built.program,
            lambda item: isinstance(item, Load) and item.op_id == "load_active_x_half2",
            lambda item: replace(item, source="register"))
        self.assertNotEqual(audit_program(frontend.execution_ir, replace(built, program=wrong_space)).status,
                            "pass")

        wrong_engine = rewrite(built.program,
            lambda item: isinstance(item, Load) and item.op_id == "load_active_x_half2",
            lambda item: replace(item, engine="cp_async"))
        self.assertNotEqual(audit_program(frontend.execution_ir, replace(built, program=wrong_engine)).status,
                            "pass")

        inserted = [False]
        def add_compute(item):
            if isinstance(item, Sequence) and not inserted[0]:
                compute = next((child for child in item.children if isinstance(child, Compute)), None)
                if compute is not None:
                    inserted[0] = True
                    return replace(item, children=item.children + (replace(compute, op_id="unmapped_compute"),))
            return item
        extra = rewrite(built.program, lambda item: isinstance(item, Sequence) and
                         any(isinstance(child, Compute) for child in item.children), add_compute)
        self.assertTrue(inserted[0])
        self.assertNotEqual(audit_program(frontend.execution_ir, replace(built, program=extra)).status, "pass")


if __name__ == "__main__":
    unittest.main()
