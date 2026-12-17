"""CPU-only regression tests for compiled scans; never run analyze or timings."""
import copy
import ast
import inspect
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

COPY = Path(__file__).resolve().parents[2]
ROOT = COPY.parent
sys.path.insert(0, str(COPY))
from tilesight.c500_prediction.reduction_v2.family_scan import extract, build, bounded_cpu_check, audit_program
from tilesight.c500_prediction.reduction_v2.common import walk_ops
from tilesight import program_to_snapshot, program_from_snapshot


def cases():
    result = []
    for op in ("074_cumsum", "075_cumprod"):
        result += sorted((ROOT / "run/150Test_TS_predict_20261030" / op).glob(op + "_s*"))
    return [x / "prediction_current" for x in result]


def changed_fixture(base, rel, change):
    temp = tempfile.TemporaryDirectory()
    out = Path(temp.name)
    facts = extract(base)
    for s in facts["sources"].values():
        dst = out / s["file"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / s["file"], dst)
    path = out / rel
    old = path.read_text()
    new = change(old)
    assert new != old
    path.write_text(new)
    return temp, out


class TestCompiledScanV2(unittest.TestCase):
    def test_all_eight_evidence_counts_and_cpu_reference(self):
        found = cases()
        self.assertEqual(len(found), 8)
        for base in found:
            with self.subTest(case=base.parent.name):
                f = extract(base)
                th, t, n = f["threads"], f["tile"], f["tiles"]
                self.assertEqual(th, 128)
                self.assertEqual(t, 128)
                self.assertEqual(f["shape"][1], t * n)
                self.assertEqual(f["work_audit"]["fp32_prefix_scalar_instances"], n * t * th)
                self.assertEqual(f["work_audit"]["native_barriers"], n * 2)
                self.assertEqual(f["work_audit"]["smem_input_read_issued_bytes"], n * t * th * 2)
                self.assertEqual(f["target_ir"]["input_i64_loads"], 32)
                self.assertEqual(f["resources"]["dynamic_shared_memory_bytes"], 544)
                self.assertEqual(len(f["target_ir"]["math_chain"]), 128)
                self.assertGreater(f["target_ir"]["output_thread_guard"], f["target_ir"]["math_chain"][-1]["line"])
                self.assertEqual(bounded_cpu_check(f)["status"], "PASS")

    def test_all_eight_official_builder_and_snapshot_work(self):
        for base in cases():
            with self.subTest(case=base.parent.name):
                p, info = build(base)
                s = program_to_snapshot(p)
                self.assertEqual(program_to_snapshot(program_from_snapshot(s)), s)
                f = info["facts"]
                ops = list(walk_ops(s))
                prefix = [(o, ls) for o, ls in ops if o.get("op_id") == "prefix_carry"]
                self.assertEqual(len(prefix), 1)
                o, loops = prefix[0]
                self.assertEqual([l["trip_count"] for l in loops], [f["tiles"], f["prefix_steps"]])
                self.assertEqual(o["spec"]["operations"][0]["count"], f["threads"])
                barriers = [(o, ls) for o, ls in ops if o["type"] == "Sync"]
                self.assertEqual(len(barriers), 2)
                self.assertEqual(sum(math.prod(l["trip_count"] for l in ls) for _, ls in barriers), f["work_audit"]["native_barriers"])
                allocs = {a["name"]: a for a in info["allocations"] if "name" in a}
                self.assertEqual(allocs["tile_f32"]["shape"], [128, 128])
                self.assertEqual(allocs["out_f32"]["shape"], [128, 128])
                self.assertEqual(allocs["shared_in"]["shape"], [1, 136])
                self.assertEqual(allocs["acc"]["shape"], [128, 1])

    def test_tir_wrong_cast_dtype_rejected(self):
        base = cases()[0]
        tmp, out = changed_fixture(base, "source/evidence/compilation/jit_00/tir.py", lambda s: s.replace('T.Cast("float32", shared_in', 'T.Cast("float16", shared_in'))
        with tmp:
            with self.assertRaises(ValueError):
                extract(out)

    def test_actual_tile_drift_rejected(self):
        base = cases()[0]
        def change(s):
            a = json.loads(s)
            a["resources"]["block_x"] = 256
            return json.dumps(a)
        tmp, out = changed_fixture(base, "source/evidence/actual_configuration.json", change)
        with tmp:
            with self.assertRaises(ValueError):
                extract(out)

    def test_cxx_barrier_deleted_rejected(self):
        tmp, out = changed_fixture(cases()[0], "source/evidence/compilation/compile_00/compile_input.maca", lambda s: s.replace("__syncthreads();", "", 1))
        with tmp:
            with self.assertRaises(ValueError):
                extract(out)

    def test_llvm_math_wrong_but_self_consistent_snapshot_not_trusted(self):
        # Changing every LLVM add to mul is structurally consistent as a chain,
        # but must disagree with independently parsed TIR/CXX semantics.
        tmp, out = changed_fixture(cases()[0], "source/ir/compile_00/kernel.ll", lambda s: s.replace("fadd contract float", "fmul contract float"))
        with tmp:
            with self.assertRaises(ValueError):
                extract(out)

    def test_llvm_broken_carry_rejected(self):
        tmp, out = changed_fixture(cases()[0], "source/ir/compile_00/kernel.ll", lambda s: s.replace("fadd contract float %add48, %7", "fadd contract float %6, %7", 1))
        with tmp:
            with self.assertRaises(ValueError):
                extract(out)

    def test_loop_and_binding_changes_rejected(self):
        for rel, fn in (
            ("source/evidence/compilation/jit_00/tir.py", lambda s: s.replace("for j in range(128):", "for j in range(64):")),
            ("source/evidence/compilation/jit_00/tir.py", lambda s: s.replace("x = T.match_buffer(x_handle", "x = T.match_buffer(y_handle")),
            ("source/evidence/compilation/jit_00/tir.py", lambda s: s.replace("T.float32(0.0)", "T.float32(1.0)")),
            ("source/evidence/compilation/jit_00/generated_host.cpp", lambda s: s.replace("[0].v_ptr) = x;", "[0].v_ptr) = y;")),
            ("source/evidence/compilation/compile_00/compile_input.maca", lambda s: s.replace("tile_idx < 32", "tile_idx < 16")),
            ("source/ir/compile_00/kernel.ll", lambda s: s.replace("%cmp57 = icmp eq i32 %1, 0", "%cmp57 = icmp eq i32 %1, 1")),
        ):
            with self.subTest(file=rel):
                tmp, out = changed_fixture(cases()[0], rel, fn)
                with tmp:
                    with self.assertRaises(ValueError):
                        extract(out)

    def test_independent_audit_all_eight(self):
        for base in cases():
            with self.subTest(case=base.parent.name):
                p, _ = build(base)
                audit = audit_program(base, p)
                self.assertEqual(audit["status"], "PASS")
                self.assertTrue(audit["independent_of_builder"])
                self.assertTrue(audit["cpu"]["FP32_state_bitwise"])
                self.assertEqual(audit["cpu"]["replica_threads_executed"], 2)
        source = ast.parse(inspect.getsource(audit_program))
        forbidden = {"build", "Emitter", "plan", "construct"}
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in forbidden for n in ast.walk(source)))

    def test_wrong_but_self_consistent_program_rejected(self):
        base = cases()[0]
        p, _ = build(base)
        snapshot = program_to_snapshot(p)
        def prefix_op(s):
            return next(o for o, _ in walk_ops(s) if o["op_id"] == "prefix_carry")
        def set_active(s):
            node = prefix_op(s)
            meta = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
            meta["active_threads"] = 1
            node["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
        def loop_drift(s):
            _, loops = next((o, ds) for o, ds in walk_ops(s) if o["op_id"] == "prefix_carry")
            loops[-1]["trip_count"] *= 2
        def math_drift(s):
            prefix_op(s)["spec"]["operations"][0]["op_class"] = "mul"
        def work_drift(s):
            prefix_op(s)["spec"]["operations"][0]["count"] *= 2
        def dependency_drift(s):
            prefix_op(s)["reads"] = ["acc", "out_f32"]
        def constant_drift(s):
            node = next(o for o, _ in walk_ops(s) if o["op_id"] == "carry_init")
            meta = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
            meta["constant"] = 1
            node["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
        for name, mutator in (("loop", loop_drift), ("math", math_drift), ("work", work_drift),
                              ("active", set_active), ("input-dependency", dependency_drift), ("constant", constant_drift)):
            with self.subTest(error=name):
                wrong = copy.deepcopy(snapshot)
                mutator(wrong)
                # Official snapshot contract can be valid while native semantics
                # are wrong. No construct() expected snapshot is used by audit.
                program_from_snapshot(wrong)
                with self.assertRaises(ValueError):
                    audit_program(base, wrong)

    def test_program_deleted_nodes_barrier_endpoint_cast_csr(self):
        base = cases()[0]
        p, _ = build(base)
        snapshot = program_to_snapshot(p)
        def nodes(s, name):
            return next(o for o, _ in walk_ops(s) if o["op_id"] == name)
        def drop(s, name):
            def descend(n):
                if isinstance(n, dict):
                    if n.get("type") == "Sequence":
                        n["children"] = [c for c in n["children"] if c.get("op_id") != name]
                    if isinstance(n.get("body"), dict) and n["body"].get("op_id") == name:
                        n["body"] = {"type": "Sequence", "name": None, "children": []}
                    for value in n.values():
                        descend(value)
                elif isinstance(n, list):
                    for value in n:
                        descend(value)
            descend(s)
        mutations = {
            "delete-math": lambda s: drop(s, "prefix_carry"),
            "delete-input-cast": lambda s: drop(s, "input_to_fp32"),
            "delete-output-cast": lambda s: drop(s, "output_from_fp32"),
            "delete-barrier": lambda s: drop(s, "input_ready"),
            "wrong-barrier": lambda s: nodes(s, "input_ready").__setitem__("sync_kind", "wait"),
            "wrong-SMEM-endpoint": lambda s: nodes(s, "input_shared_broadcast_i64")["metadata"].__setitem__("physical_source", "shared_out"),
            "wrong-cast-count": lambda s: nodes(s, "output_from_fp32")["spec"]["operations"][0].__setitem__("count", 2),
            "delete-CSR": lambda s: drop(s, "rounding_csr_restore"),
            "duplicate-CSR-work": lambda s: nodes(s, "rounding_csr_restore")["spec"]["operations"][0].__setitem__("count", 2),
            "delete-packing": lambda s: drop(s, "output_pack_step_0"),
        }
        for name, mutate in mutations.items():
            with self.subTest(error=name):
                wrong = copy.deepcopy(snapshot)
                mutate(wrong)
                with self.assertRaises(ValueError):
                    audit_program(base, wrong)

    def test_consistent_wrong_native_view_and_CSR_primitive_rejected(self):
        base = cases()[0]
        p, _ = build(base)
        snapshot = program_to_snapshot(p)
        def node(s, name):
            return next(o for o, _ in walk_ops(s) if o["op_id"] == name)
        def consistent_output_view(s):
            op = node(s, "output_from_fp32")
            meta = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
            meta["operand_views"] = {"out_f32": "[0,0]"}
            op["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
            for arg in op["spec"]["operands"]:
                arg["index_map"]["native_index_binding_json"] = json.dumps(meta["operand_views"])
        def wrong_CSR_primitive(s):
            node(s, "rounding_csr_get")["spec"]["operations"][0]["op_class"] = "assign"
        def wrong_CSR_dtype(s):
            node(s, "rounding_csr_get")["spec"]["operations"][0]["dtype"] = "fp32"
        def wrong_pack_stage(s):
            a = node(s, "output_pack_step_0")["spec"]["operations"][0]
            b = node(s, "output_pack_step_1")["spec"]["operations"][0]
            a["op_class"], b["op_class"] = b["op_class"], a["op_class"]
        def wrong_CSR_constant(s):
            op = node(s, "rounding_csr_set_rne")
            meta = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
            meta["csr_value"] = 1
            op["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
        def wrong_packing_units(s):
            node(s, "output_pack_step_0")["spec"]["operations"][0]["semantic_flops_per_op"] = 1
        for name, mutate in (("self-consistent-view", consistent_output_view), ("CSR-primitive", wrong_CSR_primitive),
                              ("CSR-dtype", wrong_CSR_dtype), ("packing-order-with-identical-counts", wrong_pack_stage),
                              ("CSR-constant", wrong_CSR_constant), ("packing-units", wrong_packing_units)):
            with self.subTest(error=name):
                wrong = copy.deepcopy(snapshot)
                mutate(wrong)
                program_from_snapshot(wrong)
                with self.assertRaises(ValueError):
                    audit_program(base, wrong)


if __name__ == "__main__":
    unittest.main()
