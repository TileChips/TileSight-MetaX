"""Focused path/hash/routing checks; no prediction or target runtime imports."""
from pathlib import Path
import hashlib
import tempfile
import unittest
from sharelib import Bundle, safe_path
from reproduce import expected_member


class ShareBoundaryTests(unittest.TestCase):
    def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative in ("../escape", "/absolute", "a/../../escape", "a\\escape"):
                with self.subTest(relative=relative), self.assertRaises(ValueError):
                    safe_path(root, relative)

    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "link").symlink_to(root.parent, target_is_directory=True)
            with self.assertRaises(ValueError):
                safe_path(root, "link/escape")

    def test_case_content_drift_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "object").write_bytes(b"wrong")
            digest = hashlib.sha256(b"right").hexdigest()
            bundle = Bundle.__new__(Bundle)
            bundle.root = root
            bundle.contents = {digest: {"path": "object", "encoding": "raw", "bytes": 5}}
            with self.assertRaises(ValueError):
                bundle.data(digest)

    def test_all_latest_routes(self):
        bundle = Bundle()
        formal = bundle.select("formal_current378")
        self.assertEqual(len(formal), 378)
        self.assertTrue(all(row["version"] == "formal_current378" for row in formal))

    def test_unknown_version_and_excluded_case_rejected(self):
        bundle = Bundle()
        with self.assertRaises(ValueError):
            bundle.select("invented")
        with self.assertRaises(ValueError):
            bundle.select("formal_current378", ["118_gemm_fp8_s1_d1"])

    def test_materialize_inside_bundle_rejected(self):
        bundle = Bundle()
        case = bundle.select(cases=["001_add_s1_d1"])[0]
        with self.assertRaises(ValueError):
            bundle.materialize(case, bundle.root / "forbidden_output")

    def test_all_frozen_output_members_resolve_without_missing_data(self):
        bundle = Bundle()
        for summary in bundle.packages.values():
            package = bundle.package(summary)
            names = ("program_snapshot.json", "configuration.json", "analysis_result.json", "prediction.json", "perfetto.json")
            for name in names:
                member = expected_member(package, name)
                self.assertIn(member, package["files"])
                self.assertIn(package["files"][member], bundle.contents)

    def test_current_measurement_overlay_is_routed_for_all_cases(self):
        bundle = Bundle()
        self.assertEqual(bundle.routes["formal_current_measurement_baseline_id"], "measurement_l2_20261109_71d0ec89")
        for summary in bundle.packages.values():
            package = bundle.package(summary)
            self.assertIsInstance(package["prediction_bytes_unchanged"], bool)
            self.assertEqual(package["measurement_baseline_id"], "measurement_l2_20261109_71d0ec89")
            self.assertIn("measurement_current/measurement.json", package["files"])
            self.assertIn("comparison_current/comparison.json", package["files"])


if __name__ == "__main__":
    unittest.main()
