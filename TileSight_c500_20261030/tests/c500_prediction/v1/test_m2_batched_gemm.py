"""Real rank-three BMM evidence and official Program contracts, CPU only."""
import hashlib
import json
import unittest
from dataclasses import fields, is_dataclass, replace

from test_m1 import ROOT, real_bundle
from tilesight.c500_prediction.compiler_frontend.api import FrontendConfig, audit_evidence, extract
from tilesight.c500_prediction.program_builder.api import audit_program
from tilesight.c500_prediction.program_builder.contracts import BuildConfig
from tilesight.c500_prediction.program_builder.lowering import POLICY, RULES
from tilesight.c500_prediction.unified_workflow.api import prepare
from tilesight.c500_prediction.execution_ir.schema import Expr
from tilesight.c500_prediction.execution_ir.validation import IRValidationError

CAMPAIGN = ROOT / "run/ts_c500_v1_m2_continuation_20261103_e3a1b908"


def replace_node(ir, ident, **changes):
    found = False
    nodes = []
    for node in ir.nodes:
        if node.id == ident:
            found = True
            node = replace(node, **changes)
        nodes.append(node)
    if not found:
        raise KeyError(ident)
    return replace(ir, nodes=tuple(nodes))


def replace_program_op(value, op_id, **changes):
    if isinstance(value, tuple):
        return tuple(replace_program_op(x, op_id, **changes) for x in value)
    if isinstance(value, list):
        return [replace_program_op(x, op_id, **changes) for x in value]
    if not is_dataclass(value):
        return value
    if getattr(value, "op_id", None) == op_id:
        return replace(value, **changes)
    updates = {}
    for field in fields(value):
        old = getattr(value, field.name)
        new = replace_program_op(old, op_id, **changes)
        if new is not old:
            updates[field.name] = new
    return replace(value, **updates) if updates else value


def rehash_artifact(bundle, role, payload):
    artifacts = []
    for artifact in bundle.artifacts:
        if artifact.role == role:
            digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            receipt = replace(artifact.receipt, sha256=digest)
            artifact = replace(artifact, payload=payload, receipt=receipt)
        artifacts.append(artifact)
    return replace(bundle, artifacts=tuple(artifacts))


class BatchedGemmTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = {row["case"]: row for row in json.loads((CAMPAIGN / "case_selection.json").read_text())["cases"]}
        cls.names = [f"114_batched_gemm_{size}_{dtype}"
                     for size in ("s1", "s2") for dtype in ("d1", "d2")]
        cls.bundles = [real_bundle(rows[name]) for name in cls.names]
        cls.frontend = [extract(bundle, FrontendConfig(schema="ts-c500.frontend/2.0"))
                        for bundle in cls.bundles]
        cls.irs = [result.execution_ir for result in cls.frontend]
        config = BuildConfig(projection_rules=RULES, cost_policy_version=POLICY)
        cls.prepared = [prepare(bundle, build_config=config) for bundle in cls.bundles]

    def rejected_evidence(self, ir, bundle=0):
        try:
            audit = audit_evidence(self.bundles[bundle], ir, ir.alignments)
        except IRValidationError:
            return
        self.assertNotEqual(audit.status, "pass")

    def test_four_real_evidence_program_and_export_paths_pass(self):
        for name, bundle, ir, result in zip(self.names, self.bundles, self.irs, self.prepared):
            _, evidence_audit, built, program_audit, exported, export_audit = result
            self.assertEqual(bundle.status, "ready", name)
            self.assertEqual(ir.fixture_kind, "compiler_extraction", name)
            self.assertEqual(ir.rule_versions, ("m1.matrix_batched_nn/2",), name)
            self.assertEqual(evidence_audit.status, "pass", name)
            self.assertEqual(built.status, "built", name)
            self.assertEqual(program_audit.status, "pass", name)
            self.assertEqual(exported.status, "exported", name)
            self.assertEqual(export_audit["status"], "pass", name)

    def test_public_alias_shape_and_stride_mutations_rejected(self):
        ir = self.irs[0]
        bad_shape = replace(ir, buffers=tuple(replace(buffer, shape=(Expr("const", "i64", value=1),) + buffer.shape[1:])
                                              if buffer.id == "a" else buffer for buffer in ir.buffers))
        self.rejected_evidence(bad_shape)
        stage = ir.stages[0]
        bindings = tuple(replace(binding, actual="a") if binding.position == 2 else binding
                         for binding in stage.bindings)
        self.rejected_evidence(replace(ir, stages=(replace(stage, bindings=bindings),)))
        load = next(node for node in ir.nodes if node.id == "load_matrix_a_initial")
        bad_address = replace_node(ir, load.id, address=replace(load.address, buffer="b"))
        self.rejected_evidence(bad_address)

    def test_wrong_output_dtype_and_matrix_carry_rejected(self):
        ir = self.irs[0]
        rounding = next(node for node in ir.nodes if node.id == "round_matrix")
        self.rejected_evidence(replace_node(ir, rounding.id,
                                            expression=replace(rounding.expression, dtype="fp32")))
        self.rejected_evidence(replace(ir, dependencies=tuple(d for d in ir.dependencies
                                                              if d.id != "batched_k_accumulator_carry")))
        matrix = next(node for node in ir.nodes if node.id == "matrix_contract_loop")
        self.rejected_evidence(replace_node(ir, matrix.id, matrix=replace(matrix.matrix, k=32)))

    def test_barrier_rounds_are_collectives_not_thread_work(self):
        ir = self.irs[2]
        barrier = next(node for node in ir.nodes if node.id == "matrix_ready_loop")
        mutated = replace_node(ir, barrier.id,
                               work=replace(barrier.work,
                                            actual_executions=Expr("const", "i64", value=256)))
        self.rejected_evidence(mutated, 2)

    def test_tir_mma_conflict_and_maca_barrier_mutation_rejected(self):
        bundle, ir = self.bundles[0], self.irs[0]
        tir = bundle.artifact("tir").payload
        source_expr = "T.bool(False), T.bool(False), 64, 128, 64"
        self.assertIn(source_expr, tir)
        conflicting_tir = tir.replace(source_expr, "T.bool(False), T.bool(True), 64, 128, 64", 1)
        self.assertNotEqual(conflicting_tir, tir)
        self.assertNotEqual(audit_evidence(rehash_artifact(bundle, "tir", conflicting_tir), ir,
                                           ir.alignments).status, "pass")
        maca = bundle.artifact("compile_input").payload
        changed_maca = maca.replace("__builtin_mxc_mma_16x16x16f16", "__builtin_mxc_mma_unregistered", 1)
        self.assertNotEqual(audit_evidence(rehash_artifact(bundle, "compile_input", changed_maca), ir,
                                           ir.alignments).status, "pass")

    def test_program_actual_memory_space_engine_and_extra_compute_rejected(self):
        ir = self.irs[0]
        built = self.prepared[0][2]
        bad_space = replace_program_op(built.program, "load_matrix_a_initial", source="register")
        self.assertNotEqual(audit_program(ir, replace(built, program=bad_space)).status, "pass")
        bad_engine = replace_program_op(built.program, "load_matrix_a_initial", engine="cp_async")
        self.assertNotEqual(audit_program(ir, replace(built, program=bad_engine)).status, "pass")
        bad_matrix = replace_program_op(built.program, "matrix_contract_loop", engine="cuda")
        self.assertNotEqual(audit_program(ir, replace(built, program=bad_matrix)).status, "pass")
        rogue = next(site.op for site in built.program.op_sites() if site.op.op_id == "zero_acc")
        rogue = replace(rogue, op_id="unmapped_compute")
        program = built.program
        launch = program.launches[0]
        body = replace(launch.body, children=launch.body.children + (rogue,))
        program = replace(program, launches=(replace(launch, body=body),))
        self.assertNotEqual(audit_program(ir, replace(built, program=program)).status, "pass")


if __name__ == "__main__":
    unittest.main()
