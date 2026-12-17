"""Real-archive tests for MaxPool1d row-reduce and its 16-lane groups."""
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


SELECTION = "pool_max1d_selection_r01.json"
TARGETS = {"143_max_pool1d_s2_d1", "143_max_pool1d_s2_d2"}
FRONT = FrontendConfig(schema="ts-c500.frontend/2.0")
BUILD = BuildConfig(projection_rules=RULES_GROUP, cost_policy_version=POLICY_GROUP)


class MaxPool1dTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = selected(CAMPAIGN, SELECTION)
        cls.rows = [r for r in rows if r["case"] in TARGETS]
        if {r["case"] for r in cls.rows} != TARGETS:
            raise AssertionError("selection must retain all 378 identities and both Pool archives")
        cls.bundles = [load_bundle(r) for r in cls.rows]
        if any(b.status != "ready" for b in cls.bundles):
            raise AssertionError([b.diagnostics for b in cls.bundles])
        cls.fronts = [extract(b, FRONT) for b in cls.bundles]
        cls.irs = [f.execution_ir for f in cls.fronts]
        cls.bundle = cls.bundles[0]
        cls.ir = cls.irs[0]
        cls.built = build(cls.ir, BUILD)

    def rejected(self, changed, bundle=None):
        result = audit_evidence(bundle or self.bundle, changed, changed.alignments)
        self.assertNotEqual(result.status, "pass", result)
        self.assertTrue(result.diagnostics)

    def test_both_real_dtype_cases_pass_full_preparation_gates(self):
        for bundle in self.bundles:
            front, evidence_audit, built, program_audit, exported, export_audit = prepare(
                bundle, FRONT, BUILD)
            self.assertEqual(front.status, "extracted")
            self.assertEqual(front.execution_ir.frontend_version, "compiled-max-pool1d-rowreduce/1")
            self.assertEqual(evidence_audit.status, "pass", evidence_audit.diagnostics)
            self.assertEqual(built.status, "built")
            self.assertEqual(program_audit.status, "pass", program_audit.diagnostics)
            self.assertEqual(export_audit["status"], "pass")
            self.assertIn("def build_program", exported.source)
            self.assertIn("def build_variant", exported.source)

    def test_original_shapes_and_parallel_serial_domains_are_separate(self):
        expected_dtype = {"143_max_pool1d_s2_d1": "fp16", "143_max_pool1d_s2_d2": "bf16"}
        for row, ir in zip(self.rows, self.irs):
            buffers = {b.id: b for b in ir.buffers}
            domains = {d.id: d for d in ir.domains}
            self.assertEqual(buffers["public_x"].storage_dtype, expected_dtype[row["case"]])
            self.assertEqual(tuple(x.value for x in buffers["public_x"].shape), (64, 256, 128))
            self.assertEqual(tuple(x.value for x in buffers["public_out"].shape), (64, 256, 1))
            self.assertEqual(buffers["x"].alias_of, "public_x")
            self.assertEqual(buffers["out"].alias_of, "public_out")
            self.assertEqual({k: v.extent.value for k, v in domains.items()}, {
                "threads": 128, "source_output_groups": 8, "source_reduce_values": 128,
                "values_per_thread": 8, "reduction_lanes": 16, "max_fold": 8, "nan_fold": 8,
            })
            self.assertEqual(sum(n.exchange is not None for n in ir.nodes), 10)
            self.assertEqual(sum(n.sync is not None and n.sync.kind == "barrier" for n in ir.nodes), 0)
            diag = next(d.message for d in ir.diagnostics if d.code == "MAXPOOL1D_INVOCATION_FIELDS_UNKNOWN")
            self.assertIn("kernel_size", diag)
            self.assertIn("ceil_mode", diag)

    def test_public_alias_addresses_and_work_domains_reject_mutations(self):
        mutations = (
            replace(self.ir, buffers=tuple(replace(b, alias_of="public_x")
                                           if b.id == "out" else b for b in self.ir.buffers)),
            replace(self.ir, buffers=tuple(replace(b, shape=(Expr("const", "i64", value=1),) * 3)
                                           if b.id == "public_out" else b for b in self.ir.buffers)),
            replace(self.ir, domains=tuple(replace(d, extent=Expr("const", "i64", value=64))
                                           if d.id == "threads" else d for d in self.ir.domains)),
            replace(self.ir, domains=tuple(replace(d, extent=Expr("const", "i64", value=16))
                                           if d.id == "values_per_thread" else d for d in self.ir.domains)),
            replace(self.ir, nodes=tuple(replace(n, work=replace(n.work, domains=("threads",)))
                                         if n.id == "shuffle_max_0" else n for n in self.ir.nodes)),
        )
        for changed in mutations:
            self.rejected(changed)

    def test_native_exchange_masks_carries_and_nan_math_reject_mutations(self):
        first = next(n for n in self.ir.nodes if n.id == "shuffle_max_0")
        bad_exchange = replace(first.exchange, control=first.exchange.control ^ 4)
        changed_exchange = replace(self.ir, nodes=tuple(
            replace(n, exchange=bad_exchange) if n.id == first.id else n for n in self.ir.nodes))
        nan = next(n for n in self.ir.nodes if n.id == "classify_pool_nan")
        changed_nan = replace(self.ir, nodes=tuple(
            replace(n, expression=Expr("const", "fp32", value=0.0))
            if n.id == nan.id else n for n in self.ir.nodes))
        selected = next(n for n in self.ir.nodes if n.id == "select_nan_and_round")
        changed_select = replace(self.ir, nodes=tuple(
            replace(n, expression=Expr("cast", "fp16", (Expr("load", "fp32", (Expr("const", "i64", value=0),), buffer="best"),)))
            if n.id == selected.id else n for n in self.ir.nodes))
        changed_carry = replace(self.ir, dependencies=tuple(
            replace(d, value="seen_carry") if d.id == "local_max_carry" else d
            for d in self.ir.dependencies))
        for changed in (changed_exchange, changed_nan, changed_select, changed_carry):
            self.rejected(changed)

    def test_compiler_layer_conflicts_are_rejected(self):
        tir = self.bundle.artifact("tir")
        self.assertIn("T.reduce", tir.payload)
        changed_tir = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace('"max", 1, T.bool(True)', '"min", 1, T.bool(True)', 1))
            if a.id == "tir" else a for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_tir, self.ir, self.ir.alignments).status, "pass")
        maca = self.bundle.artifact("compile_input")
        self.assertIn("threadIdx.x) % 16", maca.payload)
        changed_maca = replace(self.bundle, artifacts=tuple(
            replace(a, payload=a.payload.replace("threadIdx.x) % 16", "threadIdx.x) % 8", 1))
            if a.id == "compile_input" else a for a in self.bundle.artifacts))
        self.assertNotEqual(audit_evidence(changed_maca, self.ir, self.ir.alignments).status, "pass")

    def test_program_load_engine_and_unmapped_compute_are_rejected(self):
        from tilesight.modeling.program.contract import Compute, Load, Sequence

        serial = count()

        def transform(node, mode):
            if isinstance(node, Sequence):
                children = tuple(transform(child, mode) for child in node.children)
                if mode == "extra":
                    children += tuple(replace(child, op_id="unmapped_pool_compute_" + str(next(serial)))
                                      for child in children if isinstance(child, Compute))
                return replace(node, children=children)
            if mode == "engine" and isinstance(node, Load):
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
