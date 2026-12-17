"""Real archive, family-domain and anti-regression tests for padded GroupNorm."""
import json
import unittest
from dataclasses import replace
from pathlib import Path

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence, extract,
)
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP, RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare


CAMPAIGN = ROOT / "run/ts_c500_v1_m2_full_20261104_04910626"


def alter_expr(expr, old, new):
    if expr is None:
        return None
    if expr.op == "const" and expr.value == old:
        return replace(expr, value=new)
    return replace(expr, args=tuple(alter_expr(arg, old, new) for arg in expr.args))


class PaddedGroupNormTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = json.loads((CAMPAIGN / "case_selection.json").read_text())["cases"]
        selected = [next(row for row in rows if row["case"] == name)
                    for name in ("095_group_norm_fwd_s2_d1", "095_group_norm_fwd_s2_d2")]
        cls.bundles = [real_bundle(row) for row in selected]
        cls.front_config = FrontendConfig(schema="ts-c500.frontend/2.0")
        cls.irs = [extract(bundle, cls.front_config).execution_ir for bundle in cls.bundles]
        cls.ir = cls.irs[0]

    def changed(self, ir, node_id, **fields):
        return replace(ir, nodes=tuple(replace(node, **fields) if node.id == node_id else node
                                       for node in ir.nodes))

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundles[0], ir, ir.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics)

    def test_both_real_dtypes_complete_build_audit_and_export(self):
        config = BuildConfig(projection_rules=RULES_GROUP, cost_policy_version=POLICY_GROUP)
        for bundle in self.bundles:
            frontend, evidence_audit, built, program_audit, exported, export_audit = prepare(
                bundle, self.front_config, config)
            self.assertEqual(frontend.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(evidence_audit.status, "pass")
            self.assertEqual(program_audit.status, "pass")
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_wrong_mean_denominator_rejected(self):
        node = next(n for n in self.ir.nodes if n.id == "compute_mean")
        expression = replace(node.expression, args=(node.expression.args[0], Expr("const", "fp32", value=8192.0)))
        self.rejected(self.changed(self.ir, "compute_mean", expression=expression))

    def test_padding_mask_and_zero_destination_rejected(self):
        node = next(n for n in self.ir.nodes if n.id == "write_zero_padding_vector")
        bad = replace(node.destination_address, mask=Expr("const", "bool", value=True))
        self.rejected(self.changed(self.ir, node.id, destination_address=bad))

    def test_missing_padding_correction_rejected(self):
        node = next(n for n in self.ir.nodes if n.id == "compute_rstd")
        self.rejected(self.changed(self.ir, node.id,
                                   expression=alter_expr(node.expression, 1920.0, 0.0)))

    def test_wrong_output_channel_divisor_rejected(self):
        node = next(n for n in self.ir.nodes if n.id == "output_weight_scalar_load")
        address = replace(node.address, indices=(alter_expr(node.address.indices[0], 784, 768),))
        self.rejected(self.changed(self.ir, node.id, address=address))

    def test_output_cannot_alias_input(self):
        self.rejected(replace(self.ir, buffers=tuple(
            replace(buf, alias_of="public_x") if buf.id == "y" else buf for buf in self.ir.buffers)))

    def test_missing_barrier_rejected(self):
        nodes = tuple(replace(node, children=tuple(child for child in node.children
                                                   if child != "input_reduction_ready"))
                      if node.id == "thread_region" else node
                      for node in self.ir.nodes if node.id != "input_reduction_ready")
        self.rejected(replace(self.ir, nodes=nodes))

    def test_missing_carry_rejected(self):
        self.rejected(replace(self.ir, dependencies=tuple(
            edge for edge in self.ir.dependencies if edge.loop != "p1_private_loop")))

    def test_tir_disagreement_with_maca_llvm_rejected(self):
        bundle = self.bundles[0]
        changed = []
        for artifact in bundle.artifacts:
            if artifact.role == "tir":
                payload = artifact.payload.replace(
                    "T.float32(1920.0) * mean_val[i] * mean_val[i]",
                    "T.float32(1919.0) * mean_val[i] * mean_val[i]", 1)
                self.assertNotEqual(payload, artifact.payload)
                artifact = replace(artifact, payload=payload)
            changed.append(artifact)
        result = audit_evidence(replace(bundle, artifacts=tuple(changed)), self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, "pass")
        self.assertTrue(result.diagnostics)


if __name__ == "__main__":
    unittest.main()
