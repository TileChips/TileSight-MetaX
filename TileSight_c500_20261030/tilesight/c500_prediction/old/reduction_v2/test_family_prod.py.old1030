"""CPU regression tests for the four compiled reduce-prod adapters."""
import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(PROJECT / "TileSight_c500_20261030"))

from tilesight import program_from_snapshot, program_to_snapshot
from tilesight.c500_prediction.reduction_v2.family_prod import (
    extract, build, audit_program, cpu_program_check,
)


def nodes(x):
    if isinstance(x, dict):
        yield x
        for value in x.values():
            yield from nodes(value)
    elif isinstance(x, list):
        for value in x:
            yield from nodes(value)


class ProdAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for suffix in ("s1_d1", "s1_d2", "s2_d1", "s2_d2"):
            name = "063_reduce_prod_" + suffix
            base = PROJECT / "run/150Test_TS_predict_20261030/063_reduce_prod" / name / "prediction_current"
            p, info = build(base)
            cls.cases[suffix] = (base, program_to_snapshot(p), info)

    def test_four_native_domains_precision_and_normalized_work(self):
        for suffix, (base, snapshot, info) in self.cases.items():
            with self.subTest(case=suffix):
                f = extract(base)
                self.assertEqual(f["threads"], 256)
                self.assertEqual(f["private_slots"], 8)
                self.assertEqual(f["work_per_cta"]["global_store_bytes"], 2)
                self.assertEqual(f["work_per_cta"]["cta_barrier"], 1 if suffix.startswith("s1") else 33)
                self.assertEqual(f["work_per_cta"]["shuffle_scalar_issue"], 1280)
                self.assertEqual(f["work_per_cta"]["shuffle_rounds"], 5)
                self.assertEqual(f["work_per_cta"]["shuffle_multiply"], 1032)
                self.assertEqual(f["work_per_cta"]["llvm_normalized_fp32_multiply"], 4879 if suffix.startswith("s1") else 35599)
                self.assertEqual(f["ir"]["loop_unroll_factor"], None if suffix.startswith("s1") else 4 if suffix.endswith("d1") else 2)

    def test_official_snapshot_roundtrip_independent_audit_and_program_cpu(self):
        for suffix, (base, snapshot, info) in self.cases.items():
            with self.subTest(case=suffix):
                self.assertEqual(program_to_snapshot(program_from_snapshot(snapshot)), snapshot)
                self.assertEqual(audit_program(base, snapshot)["status"], "PASS")
                self.assertEqual(cpu_program_check(base, snapshot)["status"], "PASS")

    def test_self_consistent_builder_error_is_rejected(self):
        for suffix, (base, snapshot, info) in self.cases.items():
            for fault in ("cast_count", "wrong_arithmetic", "wrong_input", "output256", "thread0_mask", "buffer_dtype", "delete_shuffle", "delete_load", "wrong_loop", "extra_sync", "issue_weight100", "wrong_issue_unit", "wrong_engine"):
                with self.subTest(case=suffix, fault=fault):
                    bad = copy.deepcopy(snapshot)
                    byid = {x["op_id"]: x for x in nodes(bad) if "op_id" in x and x.get("type") in ("Compute", "Load", "Store", "Sync")}
                    if fault == "cast_count":
                        byid["input_convert"]["spec"]["operations"][0]["count"] *= 2
                    elif fault == "wrong_arithmetic":
                        byid["slot_accumulate"]["spec"]["operations"][0]["op_class"] = "add"
                    elif fault == "wrong_input":
                        byid["slot_accumulate"]["reads"] = ["slots", "slots"]
                    elif fault == "output256":
                        byid["thread0_output_store"]["bytes"] *= 256
                    elif fault == "thread0_mask":
                        op = byid["shuffle_multiply_4"]
                        evidence = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
                        evidence["active_threads"] = 256
                        op["spec"]["attrs"]["execution_evidence_json"] = json.dumps(evidence)
                    elif fault == "buffer_dtype":
                        bad["launches"][0]["buffers"][0]["dtype"] = "fp64"
                    elif fault in ("delete_shuffle", "delete_load"):
                        name = "shuffle_round_4" if fault == "delete_shuffle" else "thread0_load_next_partial"
                        for container in nodes(bad):
                            if container.get("type") == "Sequence":
                                container["children"] = [x for x in container["children"] if x.get("op_id") != name]
                    elif fault == "wrong_loop":
                        loop = next(x for x in nodes(bad) if x.get("loop_id") == "serial_private_fold")
                        loop["trip_count"] = 14
                    elif fault == "extra_sync":
                        bad["launches"][0]["body"]["children"].append(copy.deepcopy(byid["partial_reduction_ready"]))
                    elif fault == "issue_weight100":
                        byid["slot_accumulate"]["spec"]["operations"][0]["issue_equivalent_flops_per_op"] = 100.0
                    elif fault == "wrong_issue_unit":
                        byid["slot_accumulate"]["spec"]["operations"][0]["attrs"]["issue_unit"] = "sfu_op"
                    elif fault == "wrong_engine":
                        byid["slot_accumulate"]["spec"]["operations"][0]["engine"] = "tensor"
                    # Audit a candidate which a consistently wrong builder could
                    # reproduce byte for byte.  No expected Program construction.
                    with self.assertRaises((ValueError, KeyError)):
                        audit_program(base, bad)

    def test_wrong_phi_constant_is_rejected(self):
        base, snapshot, _ = self.cases["s2_d1"]
        bad = copy.deepcopy(snapshot)
        op = next(x for x in nodes(bad) if x.get("op_id") == "initialize_slots" and x.get("type") == "Compute")
        evidence = json.loads(op["spec"]["attrs"]["execution_evidence_json"])
        evidence["initial_value"] = 2.0
        op["spec"]["attrs"]["execution_evidence_json"] = json.dumps(evidence)
        with self.assertRaises(ValueError):
            audit_program(base, bad)

    def _copy_static(self, original, dest):
        facts = extract(original)
        for item in list(facts["source_files"].values()) + [{"file": "source/case_identity.json"}]:
            target = dest / item["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original / item["file"], target)

    def test_wrong_tir_math_cast_condition_and_sync_are_rejected(self):
        base, _, _ = self.cases["s1_d1"]
        for old, new in (("slots[c] = slots[c] *", "slots[c] = slots[c] +"),
                         ('T.Cast("float32", held[c])', 'T.Cast("float16", held[c])'),
                         ("tx % 32 == 0", "tx % 64 == 0"),
                         ('T.tvm_storage_sync("shared")', 'T.evaluate(0)')):
            with self.subTest(change=new), tempfile.TemporaryDirectory() as tmp:
                dest = Path(tmp)
                self._copy_static(base, dest)
                tir = dest / "source/evidence/compilation/jit_00/tir.py"
                text = tir.read_text()
                self.assertIn(old, text)
                tir.write_text(text.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    extract(dest)

    def test_target_function_scope_rejects_outside_module_string(self):
        base, _, _ = self.cases["s1_d1"]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            self._copy_static(base, dest)
            ir = dest / "source/ir/compile_00/kernel.ll"
            text = ir.read_text()
            text = text.replace("@llvm.mxc.bsm.bpermute(", "@wrong.exchange(", 1)
            text += "\n; @llvm.mxc.bsm.bpermute( exists outside actual target function\n"
            ir.write_text(text)
            with self.assertRaises(ValueError):
                extract(dest)


if __name__ == "__main__":
    unittest.main()
