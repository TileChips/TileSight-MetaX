"""CPU-only tests for the eight compiled argreduce adapters.

Run from project root with project run-python, PYTHONPATH=TileSight_c500_20261030.
No analyze, target timing, executable/pickle, or device operation is used.
"""
from __future__ import annotations
import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from tilesight import program_to_snapshot
from . import family_arg as arg
from .common import walk_ops

PROJECT = Path(__file__).resolve().parents[4]
CASES = [f"{operator}_s{shape}_d{dtype}" for operator in ("066_argmax", "067_argmin")
         for shape in (1, 2) for dtype in (1, 2)]


class ArgreduceStructureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(os.environ.get("ARG_EVIDENCE_ROOT", PROJECT / "run/150Test_TS_predict_20261030"))
        cls.bases = {case: root / case.rsplit("_s", 1)[0] / case / "prediction_current" for case in CASES}
        cls.built = {case: arg.build(base) for case, base in cls.bases.items()}

    def test_all_eight_official_build_roundtrip_and_independent_review(self):
        for case, (program, info) in self.built.items():
            with self.subTest(case=case):
                self.assertEqual(arg.audit_program(self.bases[case], program)["status"], "PASS")
                self.assertEqual(info["work_audit"]["barriers_per_CTA"], 200 if "_s1_" in case else 8)
                self.assertIn("unknown", info["facts"]["actual_early_exit_iterations"])
                self.assertTrue(any("upper-bound" in value for value in info["limitations"]))
                if "argmin" in case:
                    self.assertEqual(info["facts"]["target_ir_negations_per_thread"], 33)
                json.dumps(info, allow_nan=False)

    def test_candidate_cpu_dataflow_against_source_and_independent_reference(self):
        for case, (program, _) in self.built.items():
            with self.subTest(case=case):
                result = arg.cpu_program_probe(self.bases[case], program)
                self.assertEqual(result["status"], "PASS")
                self.assertEqual(len(result["examples"]), 6)
                self.assertEqual(result["native_tile"], 4096)

    def test_wrong_but_self_consistent_work_rejected(self):
        case = CASES[0]
        base = self.bases[case]
        original = program_to_snapshot(self.built[case][0])
        for fault in ("max_to_min", "count_twice", "remove_shared", "bad_input", "no_sync", "wrong_loop"):
            bad = copy.deepcopy(original)
            nodes = {node["op_id"]: node for node, _ in walk_ops(bad["launches"][0]["body"])}
            if fault == "max_to_min":
                for node in nodes.values():
                    if node["type"] == "Compute":
                        for work in node["spec"]["operations"]:
                            if work["op_class"] == "max":
                                work["op_class"] = "min"
            elif fault == "count_twice":
                nodes["local_extreme_step"]["spec"]["operations"][0]["count"] *= 2
            elif fault == "remove_shared":
                nodes["nan_scan_shared_load"]["source"] = "register"
            elif fault == "bad_input":
                nodes["local_extreme_step"]["reads"] = ["tile_extreme_clear"]
            elif fault == "no_sync":
                nodes["nan_scan_complete"]["type"] = "RemovedSync"
            else:
                def wrong(x):
                    if isinstance(x, dict):
                        if x.get("loop_id") == "index_serial_full_bound":
                            x["trip_count"] //= 2
                        for v in x.values():
                            wrong(v)
                    elif isinstance(x, list):
                        for v in x:
                            wrong(v)
                wrong(bad)
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                arg.audit_snapshot(base, bad)

    def test_ordered_direction_and_integer_flops_rejected(self):
        case = CASES[0]
        for fault in ("reverse_order", "integer_flops"):
            bad = copy.deepcopy(program_to_snapshot(self.built[case][0]))
            nodes = {node["op_id"]: node for node, _ in walk_ops(bad["launches"][0]["body"])}
            if fault == "reverse_order":
                node = nodes["row_take_tile_predicate"]
                info = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
                info["strict_relation"] = "tile<row"
                node["spec"]["attrs"]["execution_evidence_json"] = json.dumps(info)
            else:
                nodes["index_search_loop_control"]["spec"]["operations"][0]["semantic_flops_per_op"] = 1
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                arg.audit_snapshot(self.bases[case], bad)

    def test_all_source_nodes_endpoints_and_index_views(self):
        case = CASES[0]
        original = program_to_snapshot(self.built[case][0])
        for fault in ("delete_final_store", "store_one_byte", "shuffle_without_reads", "search_wrong_identity",
                      "constant_rv_view", "shuffle_wrong_mask", "last_hit_instead_first", "reordered_nodes"):
            bad = copy.deepcopy(original)
            nodes = {node["op_id"]: node for node, _ in walk_ops(bad["launches"][0]["body"])}
            if fault == "delete_final_store":
                bad["launches"][0]["body"]["children"] = [node for node in bad["launches"][0]["body"]["children"]
                                                               if node.get("op_id") != "thread0_index_to_global"]
            elif fault == "store_one_byte":
                nodes["thread0_index_to_global"]["bytes"] = 1
            elif fault == "shuffle_without_reads":
                nodes["allreduce_exchange_intrinsic_0"]["reads"] = []
            elif fault == "search_wrong_identity":
                nodes["index_scan_shared_load"]["reads"] = ["workspace"]
                nodes["index_scan_shared_load"]["metadata"]["physical_source"] = "workspace"
            elif fault == "constant_rv_view":
                node = nodes["local_extreme_step"]
                meta = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
                meta["operand_views"]["x_f32_frag"] = "[tx,0]"
                node["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
                operand = next(x for x in node["spec"]["operands"] if x["name"] == "x_f32_frag")
                binding = json.loads(operand["index_map"]["native_index_binding_json"])
                binding["x_f32_frag"] = "[tx,0]"
                operand["index_map"]["native_index_binding_json"] = json.dumps(binding)
            elif fault in ("shuffle_wrong_mask", "last_hit_instead_first"):
                name = "allreduce_exchange_intrinsic_0" if fault == "shuffle_wrong_mask" else "index_first_equal_latch"
                node = nodes[name]
                meta = json.loads(node["spec"]["attrs"]["execution_evidence_json"])
                meta["logical_xor_mask" if fault == "shuffle_wrong_mask" else "first_hit_latched"] = 1 if fault == "shuffle_wrong_mask" else False
                node["spec"]["attrs"]["execution_evidence_json"] = json.dumps(meta)
            else:
                bad["launches"][0]["body"]["children"][0:2] = reversed(bad["launches"][0]["body"]["children"][0:2])
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                arg.audit_snapshot(self.bases[case], bad)

    def test_auditor_does_not_call_builder(self):
        case = CASES[0]
        snapshot = program_to_snapshot(self.built[case][0])
        with patch.object(arg, "build", side_effect=AssertionError("builder called")), patch(
            "tilesight.c500_prediction.reduction_v2.common.Emitter", side_effect=AssertionError("Emitter called")
        ):
            self.assertEqual(arg.audit_snapshot(self.bases[case], snapshot)["status"], "PASS")

    def test_removing_any_execution_node_is_rejected(self):
        for case in (CASES[0], CASES[4]):
            original = program_to_snapshot(self.built[case][0])
            names = [n["op_id"] for n, _ in walk_ops(original)]
            for missing in names:
                bad = copy.deepcopy(original)
                def prune(x):
                    if isinstance(x, dict):
                        for key,value in list(x.items()):
                            if isinstance(value,list):
                                x[key] = [v for v in value if not (isinstance(v,dict) and v.get("op_id") == missing)]
                            elif isinstance(value,dict) and value.get("op_id") == missing:
                                x[key] = {"type":"Sequence","name":None,"children":[]}
                            prune(x[key])
                    elif isinstance(x,list):
                        for value in x:
                            prune(value)
                prune(bad)
                with self.subTest(case=case, removed=missing), self.assertRaises((ValueError,KeyError)):
                    arg.audit_snapshot(self.bases[case],bad)

    def test_target_ir_drift_is_rejected(self):
        case = CASES[4]
        original = self.bases[case]
        required = ["source/case_identity.json", "source/evidence/actual_configuration.json",
                    "source/evidence/inputs.json", "source/evidence/invocation.json",
                    arg.CPP, arg.TIR, arg.IR, arg.HOST]
        with tempfile.TemporaryDirectory(prefix="arg_v2_test_") as d:
            base = Path(d)
            for rel in required:
                p = base / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original / rel, p)
            ir = base / arg.IR
            ir.write_text(ir.read_text().replace(" = fneg ", " = fpos ", 1))
            with self.assertRaises(ValueError):
                arg.extract(base)


if __name__ == "__main__":
    unittest.main(verbosity=2)
