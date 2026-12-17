"""Run with python -B cases/test_replay.py from the offline delivery root."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import replay


class FrozenSpaces(unittest.TestCase):
    def test_two_spaces_preserve_intersection(self):
        base = replay.index(replay.BASE)
        rows = replay.index(replay.REP)
        shared = {v["baseline_case"]: v for v in rows.values() if "baseline_case" in v}
        self.assertEqual(len(shared), 89)
        self.assertEqual(sum(base[k]["prediction_us"] != v["prediction_us"]
                             for k, v in shared.items()), 5)
        self.assertEqual(set(r["sequence"] for r in rows.values()), set(range(1, 199)))
        index = json.loads((replay.CASES / replay.REP / "index.json").read_bytes())
        self.assertEqual(len(index["public_ops"]), 180)
        self.assertEqual(set(rows), {c for ids in index["public_ops"].values() for c in ids})

    def test_all_representative_inputs(self):
        rows = replay.index(replay.REP)
        for case, row in rows.items():
            folder = replay.safe_path(replay.CASES / replay.REP, case)
            manifest = row["manifest"]
            for name, key in (("program_snapshot", "program_sha256"),
                              ("configuration", "configuration_sha256")):
                path = folder / (name + ".json")
                self.assertFalse(path.is_symlink())
                self.assertEqual(replay.sha(path), manifest[key])
            replay.checked(folder / "prediction.json", row["prediction_sha256"])
            replay.checked(folder / "analysis_result.json.gz", row["analysis_sha256"])
            if row["perfetto_sha256"]:
                replay.checked(folder / "perfetto.json.gz", row["perfetto_sha256"])

    def test_reject_corruption_and_type_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_bytes(b'{"a":1}')
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                replay.checked(path, hashlib.sha256(b'{"a":2}').hexdigest())
        for value in (True, 1.0):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                replay.compare({"a": 1}, {"a": value}, "fixture")


if __name__ == "__main__":
    unittest.main()
