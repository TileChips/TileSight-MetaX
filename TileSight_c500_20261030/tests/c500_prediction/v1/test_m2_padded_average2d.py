"""Focused true-archive contract tests for the four admitted AvgPool2d cases."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_m1 import ROOT
from tilesight.c500_prediction.compiler_frontend.evidence import (
    ArtifactRequest, EvidenceIdentity, EvidenceRef, LocationRef, ManifestRef,
)
from tilesight.c500_prediction.compiler_frontend.reader import read_evidence
from tilesight.c500_prediction.compiler_frontend.api import (
    FrontendConfig, audit_evidence, extract,
)
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.program_builder.api import audit_program, build
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY_M2, RULES_M2
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.unified_workflow.batch import selected


CAMPAIGN = ROOT / "run/ts_c500_v1_m2_full_20261104_04910626"
SELECTION = "pool_avg2d_selection_r01.json"
TARGETS = {
    "147_avg_pool2d_s1_d1", "147_avg_pool2d_s1_d2",
    "147_avg_pool2d_s2_d1", "147_avg_pool2d_s2_d2",
}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_M2, cost_policy_version=POLICY_M2)


def load_bundle(row):
    root = ROOT / row["archive_root"]
    overlay_root = CAMPAIGN / "evidence_overlays"
    allowed = (str(root), *row.get("additional_allowed_roots", ()), str(overlay_root))
    ref = EvidenceRef(
        EvidenceIdentity(row["case"], row["selected_evidence"], None, row["admission"]),
        str(root), allowed,
        (ManifestRef(str(ROOT / row["manifest"]), row["manifest_sha256"], str(root)),),
        (LocationRef(str(ROOT / row["locations"]), row["locations_sha256"], str(root)),),
        tuple(ArtifactRequest(**request) for request in row["artifact_requests"]),
    )
    return read_evidence(ref)


class PaddedAverage2dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [row for row in rows if row["case"] in TARGETS]
        if {row["case"] for row in cls.rows} != TARGETS:
            raise AssertionError("selection does not contain the four pinned AvgPool2d archives")
        cls.bundles = [load_bundle(row) for row in cls.rows]
        if any(bundle.status != "ready" for bundle in cls.bundles):
            raise AssertionError([bundle.diagnostics for bundle in cls.bundles])
        cls.fronts = [extract(bundle, FRONT) for bundle in cls.bundles]
        cls.irs = [front.execution_ir for front in cls.fronts]
        cls.ir = cls.irs[0]
        cls.bundle = cls.bundles[0]
        cls.built = build(cls.ir, BUILD)

    def rejected(self, ir, bundle=None):
        result = audit_evidence(bundle or self.bundle, ir, ir.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics)

    def test_all_four_original_configs_pass_extract_audits_and_export(self):
        for bundle in self.bundles:
            front, evidence_audit, built, program_audit, exported, export_audit = prepare(
                bundle, FRONT, BUILD)
            self.assertEqual(front.execution_ir.fixture_kind, "compiler_extraction")
            self.assertEqual(evidence_audit.status, "pass", evidence_audit.diagnostics)
            self.assertEqual(program_audit.status, "pass", program_audit.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_real_window_domains_unknown_mask_count_and_carries_are_retained(self):
        for ir, row in zip(self.irs, self.rows):
            window = 3 if "_s1_" in row["case"] else 5
            self.assertEqual({d.id: d.extent.value for d in ir.domains},
                             {"threads": 256, "kh_domain": window, "kw_domain": window})
            self.assertEqual({d.loop for d in ir.dependencies},
                             {"window_height_loop", "window_width_loop"})
            self.assertTrue(all(d.kind == "carry" and d.distance == 1 for d in ir.dependencies))
            for key in ("load_pool_input", "promote_pool_input", "accumulate_pool_sum"):
                work = next(n.work for n in ir.nodes if n.id == key)
                self.assertEqual(work.domains, ("threads", "kh_domain", "kw_domain"))
                self.assertTrue(hasattr(work.actual_executions, "reason"))
                self.assertIn("CTA edge", work.actual_executions.reason)

    def test_public_output_must_be_distinct_and_views_must_match_source(self):
        for change in (
            replace(self.ir, buffers=tuple(replace(b, alias_of="public_x") if b.id == "public_out" else b for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, shape=(Expr("const", "i64", value=1),) * 4) if b.id == "public_x" else b for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, strides=(Expr("const", "i64", value=1),) * 4) if b.id == "public_x" else b for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, alias_of="public_out") if b.id == "public_x" else b for b in self.ir.buffers)),
        ):
            self.rejected(change)

    def test_semantic_expression_mask_address_and_domain_mutations_are_rejected(self):
        divisor = next(n for n in self.ir.nodes if n.id == "normalize_pool_average")
        wrong_divisor = replace(divisor.expression, args=(divisor.expression.args[0],
                                Expr("const", "fp32", value=8.0)))
        changed_divisor = replace(self.ir, nodes=tuple(
            replace(n, expression=wrong_divisor) if n.id == divisor.id else n for n in self.ir.nodes))
        load = next(n for n in self.ir.nodes if n.id == "load_pool_input")
        changed_address = replace(load.address, indices=(load.address.indices[0],
                                load.address.indices[1], Expr("const", "i64", value=0)))
        changed_load = replace(self.ir, nodes=tuple(
            replace(n, address=changed_address) if n.id == load.id else n for n in self.ir.nodes))
        changed_loop = replace(self.ir, domains=tuple(
            replace(d, extent=Expr("const", "i64", value=2)) if d.id == "kw_domain" else d
            for d in self.ir.domains))
        changed_mask = replace(self.ir, nodes=tuple(
            replace(n, condition=Expr("const", "bool", value=True)) if n.id == "pool_boundary_guard" else n
            for n in self.ir.nodes))
        for change in (changed_divisor, changed_load, changed_loop, changed_mask):
            self.rejected(change)

    def test_masked_source_activity_cannot_be_relabelled_as_exact_full_loop_count(self):
        load = next(n for n in self.ir.nodes if n.id == "load_pool_input")
        work = replace(load.work, actual_executions=Expr("const", "i64", value=256 * 9))
        changed = replace(self.ir, nodes=tuple(
            replace(n, work=work) if n.id == load.id else n for n in self.ir.nodes))
        self.rejected(changed)

    def test_source_conflict_between_TIR_and_compiled_contract_is_rejected(self):
        tir = self.bundle.artifact("tir")
        old = "T.float32(9.0)"
        self.assertIn(old, tir.payload)
        changed_artifacts = tuple(replace(a, payload=a.payload.replace(old, "T.float32(8.0)", 1))
                                  if a.id == "tir" else a for a in self.bundle.artifacts)
        changed_bundle = replace(self.bundle, artifacts=changed_artifacts)
        result = audit_evidence(changed_bundle, self.ir, self.ir.alignments)
        self.assertNotEqual(result.status, "pass")
        self.assertTrue(any("template conflict" in d.message for d in result.diagnostics), result.diagnostics)

    def test_official_program_storage_engine_and_unmapped_compute_are_rejected(self):
        from itertools import count
        from tilesight.modeling.program.contract import Compute, Load, Loop, Sequence

        extra_ids = count()
        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_extra_compute_" + str(next(extra_ids)))
                                      for child in children if isinstance(child, Compute))
                return replace(node, children=children)
            if isinstance(node, Loop):
                return replace(node, body=transform(node.body, mode))
            if mode == "engine" and isinstance(node, Load) and node.op_id.endswith("load_pool_input"):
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
