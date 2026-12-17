"""Directed M2 gates for the original fused residual RMS/LayerNorm domains."""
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
from tilesight.c500_prediction.execution_ir.validation import IRValidationError
from tilesight.c500_prediction.program_builder.api import audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP, RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare


CAMPAIGN = ROOT / "run/ts_c500_v1_m2_full_20261104_04910626"
FRONTEND = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILDER = BuildConfig(cost_policy_version=POLICY_GROUP, projection_rules=RULES_GROUP)
CASES = tuple(f"{family}_{shape}_{dtype}"
              for family in ("091_fused_add_rms_norm", "092_fused_add_layer_norm")
              for shape in ("s1", "s2") for dtype in ("d1", "d2"))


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


class FusedAddNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = {row["case"]: row for row in
                json.loads((CAMPAIGN / "case_selection.json").read_text())["cases"]}
        cls.bundles = {name: real_bundle(rows[name]) for name in CASES}
        # Representatives exercise both math families and opposite dtype/N
        # contracts. The same directed invocation then prepares all eight
        # selected originals in the campaign's guarded prepare stage.
        cls.prepared = {}
        for name in (CASES[0], CASES[-1]):
            cls.prepared[name] = prepare(cls.bundles[name], FRONTEND, BUILDER)

    def test_real_representatives_pass_all_preanalysis_stages(self):
        for case, result in self.prepared.items():
            frontend, evidence, built, program_audit, exported, export_audit = result
            self.assertEqual(frontend.rule_receipt.selected_plugin,
                             "fused_add_rms_norm" if case.startswith("091") else "fused_add_layer_norm")
            self.assertEqual(frontend.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual((frontend.status, evidence.status, built.status,
                              program_audit.status, exported.status, export_audit["status"]),
                             ("extracted", "pass", "built", "pass", "exported", "pass"), case)
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)
        rms_program = self.prepared[CASES[0]][2].program
        projection = json.loads(dict(rms_program.launches[0].metadata)["resource_projection_json"])
        self.assertEqual(projection[0]["rule_id"], "m2.shared_layout_gap/1")
        self.assertEqual(projection[0]["reserved_layout_gap_bytes"], 12)

    def _reject_evidence(self, case, ir):
        bundle = self.bundles[case]
        try:
            result = audit_evidence(bundle, ir, ir.alignments)
        except IRValidationError:
            return
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics, result)

    def test_evidence_audit_rejects_alias_math_and_missing_collective(self):
        rms = self.prepared[CASES[0]][0].execution_ir
        wrong_alias = replace(rms, buffers=tuple(
            replace(buffer, alias_of="x") if buffer.id == "y" else buffer
            for buffer in rms.buffers))
        self._reject_evidence(CASES[0], wrong_alias)

        target = next(node for node in rms.nodes if node.id == "storage_residual_add")
        wrong_math = replace(rms, nodes=tuple(
            replace(node, expression=replace(node.expression, op="sub")) if node.id == target.id else node
            for node in rms.nodes))
        self._reject_evidence(CASES[0], wrong_math)

        layer = self.prepared[CASES[-1]][0].execution_ir
        missing = replace(layer, nodes=tuple(node for node in layer.nodes if node.id != "second_private_ready"))
        self._reject_evidence(CASES[-1], missing)

    def test_program_audit_rejects_space_engine_and_unmapped_compute(self):
        from tilesight.modeling.program.contract import Compute, Load, Sequence

        frontend, _evidence, built, _audit, _exported, _export_audit = self.prepared[CASES[0]]
        ir = frontend.execution_ir
        wrong_space = rewrite(built.program,
            lambda item: isinstance(item, Load) and item.op_id == "load_x_tile",
            lambda item: replace(item, source="smem"))
        self.assertNotEqual(audit_program(ir, replace(built, program=wrong_space)).status, "pass")

        wrong_engine = rewrite(built.program,
            lambda item: isinstance(item, Load) and item.op_id == "load_x_tile",
            lambda item: replace(item, engine="cp_async"))
        self.assertNotEqual(audit_program(ir, replace(built, program=wrong_engine)).status, "pass")

        inserted = [False]
        def add_unmapped(item):
            if isinstance(item, Sequence) and not inserted[0]:
                compute = next((child for child in item.children if isinstance(child, Compute)), None)
                if compute is not None:
                    inserted[0] = True
                    return replace(item, children=item.children +
                                   (replace(compute, op_id="unmapped_compute"),))
            return item
        extra = rewrite(built.program, lambda item: isinstance(item, Sequence) and
                        any(isinstance(child, Compute) for child in item.children), add_unmapped)
        self.assertTrue(inserted[0])
        self.assertNotEqual(audit_program(ir, replace(built, program=extra)).status, "pass")

    def test_fresh_rehashed_tir_math_conflict_is_rejected(self):
        original = self.bundles[CASES[-1]]
        source = original.artifact("tir").payload
        self.assertIn("T.float32(8192.0)", source)
        changed = source.replace("T.float32(8192.0)", "T.float32(8193.0)", 1)
        with tempfile.TemporaryDirectory(prefix="c500_fused_norm_tir_conflict_", dir="/tmp") as tmp:
            bundle, _ref = repin(original, Path(tmp), tir=changed)
            self.assertEqual(bundle.status, "ready", bundle.diagnostics)
            with self.assertRaises(UnsupportedSyntax):
                extract(bundle, FRONTEND)

    def test_route_uses_public_compiler_structure(self):
        original = self.bundles[CASES[0]]
        renamed = replace(original, identity=replace(original.identity, case_id="synthetic_case_label"))
        result = extract(renamed, FRONTEND)
        self.assertEqual(result.rule_receipt.selected_plugin, "fused_add_rms_norm")


if __name__ == "__main__":
    unittest.main()
