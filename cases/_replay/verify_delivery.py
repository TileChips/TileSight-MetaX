"""Check the standalone delivery, current measurement binding and content graph."""
from pathlib import Path
import json

from sharelib import Bundle, read_json, safe_path, sha


def main():
    bundle = Bundle()
    replay = Path(__file__).resolve().parent
    inventory = read_json(replay / "DELIVERY_MANIFEST.json.gz")
    for name, record in inventory["files"].items():
        path = safe_path(bundle.root, name)
        if not path.is_file() or path.stat().st_size != record["bytes"] or sha(path) != record["sha256"]:
            raise ValueError("delivery file differs: " + name)
    for item in read_json(replay / "indexes/source_checkpoint.json")["files"]:
        path = safe_path(bundle.root, item["path"])
        if not path.is_file() or sha(path) != item["sha256"]:
            raise ValueError("expanded source differs: " + item["path"])

    index = replay / "indexes/formal_current_index.original.json"
    if sha(index) != bundle.routes["formal_current_index_sha256"]:
        raise ValueError("formal index anchor differs")
    current = {row["case"]: row for row in read_json(index)["cases"]}
    summaries = bundle.select()
    if len(summaries) != 378 or len(current) != 378 or set(current) != {s["case"] for s in summaries}:
        raise ValueError("formal case set differs")
    bindings = {
        "prediction_sha256": "prediction.json",
        "input_freeze_sha256": "input_freeze.json",
        "output_freeze_sha256": "output_freeze.json",
        "measurement_freeze_sha256": "measurement_current/measurement_freeze.json",
        "comparison_freeze_sha256": "comparison_current/comparison_freeze.json",
    }
    refs = 0
    required = set()
    for summary in summaries:
        package = bundle.package(summary)
        row = current[summary["case"]]
        if package["case"] != row["case"] or package["measurement_baseline_id"] != row["measurement_baseline_id"]:
            raise ValueError("formal measurement binding differs: " + summary["case"])
        case_bindings = bindings.copy()
        if row.get("package_freeze_schema") in {"c500.norm40.r7-rollback/1", "c500.conv22.publication/1", "c500.norm40.publication/1", "c500.reduction79.r7.publication/1"}:
            del case_bindings["comparison_freeze_sha256"]
            case_bindings["package_freeze_sha256"] = "package_freeze.json"
            case_bindings["analysis_result_sha256"] = "analysis_result.json"
            publication = json.loads(bundle.data(package["files"]["package_freeze.json"]))
            for field, member in (("comparison_sha256", "comparison_current/comparison.json"),
                                  ("measurement_sha256", "measurement_current/measurement.json"),
                                  ("frozen_candidate_manifest", "output_freeze.json")):
                if publication[field] != package["files"][member]:
                    raise ValueError("normalization publication binding differs: " + summary["case"])
        for key, member in case_bindings.items():
            if row[key] != package["files"][member]:
                raise ValueError("formal member binding differs: " + summary["case"] + "/" + member)
        required.update(package["files"].values())
        refs += len(package["files"])
    if required != bundle.contents.keys():
        raise ValueError("content graph differs")
    for digest in required:
        bundle.data(digest)
    print(json.dumps(dict(status="pass", cases=len(current), references=refs, unique_contents=len(required),
                          formal_index_sha256=sha(index))))


if __name__ == "__main__":
    main()
