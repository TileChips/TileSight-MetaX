"""Read-only verifier tests; no model analysis, device access or target timing."""
import hashlib
import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tilesight.c500_prediction.reduction_v2.verify import (
    _check_files, historical_path, verify_freeze, write_receipt, verify_run,
)


def put(root, name, value):
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value) if isinstance(value, dict) else value)
    return p


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class VerifierTests(unittest.TestCase):
    def test_external_sha_mandatory_wrong_sha_and_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = put(root, "Program.snapshot.json", {"value": "frozen"})
            freeze = put(root, "input_freeze.json", {"files": {"Program.snapshot.json": sha(data)}})
            before = {str(p): p.read_bytes() for p in (data, freeze)}
            for value in (None, "", "0" * 64):
                with self.assertRaises(ValueError):
                    verify_freeze(root, "input_freeze.json", value)
            result, receipt = verify_freeze(root, "input_freeze.json", sha(freeze))
            self.assertEqual(receipt["files"], 1)
            self.assertEqual({str(p): p.read_bytes() for p in (data, freeze)}, before)
            data.write_text("drift")
            with self.assertRaises(ValueError):
                verify_freeze(root, "input_freeze.json", sha(freeze))

    def test_historical_prefix_and_exact_index_mapping(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = put(root, "op/case/history/prior/prediction_current/Program.json", "original")
            old_index = put(root, "runs/new/previous_global_index.original.json", "old index")
            mapping = {"file_mappings": {"current_prediction_index.json": "runs/new/previous_global_index.original.json"},
                       "prefix_mappings": {"op/case/prediction_current/": "op/case/history/prior/prediction_current/"}}
            files = {"op/case/prediction_current/Program.json": sha(old), "current_prediction_index.json": sha(old_index)}
            old_bytes = old.read_bytes()
            r = _check_files(root, files, mapping=mapping, project=root, exp=root)
            self.assertEqual(r, {"files": 2, "historical_names_remapped": 2})
            self.assertEqual(old.read_bytes(), old_bytes)
            self.assertEqual(historical_path("other/unmodified", mapping), "other/unmodified")

    def test_symlink_traversal_mode_and_size_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = put(root, "value", "abc")
            for mapping in ({"../value": sha(p)}, {"/value": sha(p)},
                            {"value": {"sha256": sha(p), "mode": 0}},
                            {"value": {"sha256": sha(p), "bytes": 999}}):
                with self.assertRaises(ValueError):
                    _check_files(root, mapping)
            (root / "link").symlink_to(p)
            with self.assertRaises(ValueError):
                _check_files(root, {"link": sha(p)})

    def test_receipt_cannot_overwrite_or_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            frozen = put(root, "input_freeze.json", {"files": {"a": "unchanged"}})
            original = frozen.read_bytes()
            for path in ("input_freeze.json", "current_prediction_index.json", "../receipt.json"):
                with self.assertRaises(ValueError):
                    write_receipt(root, path, {"status": "PASS"})
            p = write_receipt(root, "postfreeze/verification_receipt.json", {"status": "PASS"})
            self.assertEqual(json.loads(p.read_text())["status"], "PASS")
            with self.assertRaises(ValueError):
                write_receipt(root, "postfreeze/verification_receipt.json", {"status": "FAIL"})
            self.assertEqual(frozen.read_bytes(), original)

    def test_verify_run_refuses_unfrozen_or_wrong_campaign_without_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "run/experiment"
            meta = exp / "runs/newrun"
            meta.mkdir(parents=True)
            p = put(meta, "campaign_freeze.json", {"files_root": "experiment", "files": {}})
            before = {str(x.relative_to(root)): x.read_bytes() for x in root.rglob("*") if x.is_file()}
            for external in (None, "0" * 64, sha(p)):
                with self.assertRaises(ValueError):
                    verify_run(exp, "newrun", external, project_root=root)
            self.assertEqual(before, {str(x.relative_to(root)): x.read_bytes() for x in root.rglob("*") if x.is_file()})


if __name__ == "__main__":
    unittest.main()
