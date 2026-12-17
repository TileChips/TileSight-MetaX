"""Real-archive contract tests for shared-staged AvgPool1d."""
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
from tilesight.c500_prediction.program_builder.lowering import POLICY_GROUP, RULES_GROUP
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.unified_workflow.batch import selected


SELECTION = "pool_remaining_selection_r01.json"
TARGETS = {f"146_avg_pool1d_s{s}_d{d}" for s in (1, 2) for d in (1, 2)}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_GROUP, cost_policy_version=POLICY_GROUP)


class AvgPool1dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [r for r in rows if r["case"] in TARGETS]
        if {r["case"] for r in cls.rows} != TARGETS:
            raise AssertionError("selection must preserve all four original AvgPool1d identities")
        cls.bundles = [load_bundle(row) for row in cls.rows]
        if any(bundle.status != "ready" for bundle in cls.bundles):
            raise AssertionError([bundle.diagnostics for bundle in cls.bundles])
        cls.fronts = [extract(bundle, FRONT) for bundle in cls.bundles]
        cls.irs = [front.execution_ir for front in cls.fronts]
        cls.bundle = cls.bundles[0]
        cls.ir = cls.irs[0]
        cls.built = build(cls.ir, BUILD)

    def rejected(self, changed, bundle=None):
        report = audit_evidence(bundle or self.bundle, changed, changed.alignments)
        self.assertNotEqual(report.status, "pass", report)
        self.assertTrue(report.diagnostics)

    def test_four_real_cases_pass_extract_independent_audit_and_export(self):
        for bundle in self.bundles:
            front, evidence_audit, built, program_audit, exported, export_audit = prepare(
                bundle, FRONT, BUILD)
            self.assertEqual(front.status, "extracted")
            self.assertEqual(front.execution_ir.frontend_version, "compiled-avg-pool1d-shared-stage/1")
            self.assertEqual(evidence_audit.status, "pass", evidence_audit.diagnostics)
            self.assertEqual(built.status, "built")
            self.assertEqual(program_audit.status, "pass", program_audit.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)
            self.assertTrue(any(line.id == "complete_sources_and_cpu_edge_witness"
                                for line in evidence_audit.lines))

    def test_original_shapes_domains_shared_bytes_and_unknown_invocation_fields(self):
        profiles = {
            "146_avg_pool1d_s1_d1": ((4, 128, 4096), 2048, 3, 2, 1, 32, 4, 64),
            "146_avg_pool1d_s1_d2": ((4, 128, 4096), 2048, 3, 2, 1, 32, 4, 64),
            "146_avg_pool1d_s2_d1": ((2, 256, 32000), 8000, 5, 4, 2, 48, 6, 96),
            "146_avg_pool1d_s2_d2": ((2, 256, 32000), 8000, 5, 4, 2, 48, 6, 96),
        }
        for row, ir in zip(self.rows, self.irs):
            public, out_l, taps, stride, padding, shared_words, groups, shared_bytes = profiles[row["case"]]
            buffers = {buffer.id: buffer for buffer in ir.buffers}
            self.assertEqual(tuple(x.value for x in buffers["public_x"].shape), public)
            self.assertEqual(tuple(x.value for x in buffers["x"].shape), (public[0] * public[1], public[2]))
            self.assertEqual(tuple(x.value for x in buffers["public_out"].shape), (public[0], public[1], out_l))
            self.assertEqual(buffers["x"].alias_of, "public_x")
            self.assertEqual(buffers["out"].alias_of, "public_out")
            self.assertEqual(buffers["tile"].space, "shared")
            self.assertEqual(tuple(x.value for x in buffers["tile"].shape), (shared_words,))
            domains = {domain.id: domain for domain in ir.domains}
            self.assertEqual(domains["threads"].extent.value, 128)
            self.assertEqual(domains["loader_threads"].extent.value, groups)
            self.assertEqual(domains["stage_vector"].extent.value, 8)
            self.assertEqual(domains["output_lanes"].extent.value, 8)
            self.assertEqual(domains["kernel_taps"].extent.value, taps)
            self.assertEqual(ir.stages[0].grid[0].value, out_l // 8)
            self.assertEqual(ir.stages[0].block[0].value, 128)
            resources = {resource.name: resource for resource in ir.resources}
            self.assertEqual(resources["dynamic_shared_memory_bytes"].fact.value, shared_bytes)
            self.assertEqual(sum(node.sync is not None and node.sync.kind == "barrier" for node in ir.nodes), 2)
            self.assertEqual(ir.diagnostics[0].code, "AVGPOOL1D_INVOCATION_FIELDS_UNKNOWN")
            self.assertEqual(taps, 3 if stride == 2 else 5)

    def test_public_binding_address_and_collective_mutations_are_rejected(self):
        changes = (
            replace(self.ir, buffers=tuple(replace(b, alias_of="public_x") if b.id == "out" else b
                                           for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, space="global") if b.id == "tile" else b
                                           for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, shape=(Expr("const", "i64", value=1),) * 3)
                                           if b.id == "public_out" else b for b in self.ir.buffers)),
            replace(self.ir, domains=tuple(replace(d, extent=Expr("const", "i64", value=16))
                                           if d.id == "loader_threads" else d for d in self.ir.domains)),
            replace(self.ir, nodes=tuple(replace(n, condition=Expr("const", "bool", value=True))
                                         if n.id == "edge_group_bounds" else n for n in self.ir.nodes)),
            replace(self.ir, nodes=tuple(replace(n, address=replace(n.address, space="global"))
                                         if n.id == "load_pool_tap" else n for n in self.ir.nodes)),
            replace(self.ir, nodes=tuple(replace(n, work=replace(n.work, domains=("threads",)))
                                         if n.id == "edge_fill_barrier" else n for n in self.ir.nodes)),
            replace(self.ir, nodes=tuple(n for n in self.ir.nodes if n.id != "edge_fill_barrier")),
        )
        for changed in changes:
            self.rejected(changed)

    def test_compiler_evidence_drift_and_cross_layer_conflicts_are_rejected(self):
        original = self.bundle.artifact("tir")
        self.assertIn("for k in range(3)", original.payload)
        changed_tir = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace("for k in range(3)", "for k in range(4)", 1))
            if a.id == "tir" else a for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_tir, self.ir, self.ir.alignments).status, "pass")

        original_maca = self.bundle.artifact("compile_input")
        self.assertIn("blockIdx.x", original_maca.payload)
        changed_maca = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace("< 8", "< 9", 1)) if a.id == "compile_input" else a
            for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_maca, self.ir, self.ir.alignments).status, "pass")

    def test_program_load_engine_and_unmapped_compute_are_rejected(self):
        from tilesight.modeling.program.contract import Compute, Load, Sequence

        serial = count()

        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_avg_compute_" + str(next(serial)))
                                      for child in children if isinstance(child, Compute))
                return replace(node, children=children)
            if mode == "engine" and isinstance(node, Load):
                return replace(node, engine="tma")
            return node

        for mode in ("engine", "extra"):
            program = replace(self.built.program, launches=tuple(
                replace(launch, body=transform(launch.body, mode)) for launch in self.built.program.launches))
            report = audit_program(self.ir, replace(self.built, program=program))
            self.assertNotEqual(report.status, "pass", report)


if __name__ == "__main__":
    unittest.main()
