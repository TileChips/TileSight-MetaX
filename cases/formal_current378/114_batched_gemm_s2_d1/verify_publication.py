"""Verify a formal GEMM timeline package without running prediction."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def check(base, files):
    for name, expected in files.items():
        relative = Path(name)
        assert not relative.is_absolute() and ".." not in relative.parts
        assert sha(base / relative) == expected, name


def verify(base, expected):
    assert sha(base/"publication_freeze.json") == expected
    freeze = read(base/"publication_freeze.json")
    check(base, freeze["files"])
    manifest = read(base/"publication_manifest.json")
    check(base, manifest["files"])
    for name, target in manifest["links"].items():
        assert os.readlink(base/name) == target and (base/name).exists(), name
    inputs = read(base/"input_freeze.json")
    check(base, inputs["files"])
    outputs = read(base/"output_freeze.json")
    assert outputs["input_freeze_sha256"] == sha(base/"input_freeze.json")
    check(base, outputs["files"])
    check(base/"replay", outputs["files"])
    archive = read(base/"archive_freeze.json")
    check(base, archive["files"])
    comparison = read(base/"current_comparison/comparison_freeze.json")
    check(base/"current_comparison", comparison["files"])
    assert comparison["prediction_sha256"] == sha(base/"prediction.json")
    assert comparison["measurement_freeze_sha256"] == sha(base/"measurement_current/measurement_freeze.json")
    assert sha(base/"dependency_locations.json") == manifest["files"]["dependency_locations.json"]
    location = read(base/"dependency_locations.json")
    assert sha(Path(location["previous_current"])/"publication_freeze.json") == archive["previous_publication_sha256"]
    return {"status":"pass", "case":manifest["case"], "input_members":len(inputs["files"]),
            "output_members":len(outputs["files"]), "publication_sha256":expected}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(__file__).absolute().parent)
    parser.add_argument("--publication-freeze-sha256")
    args = parser.parse_args()
    print(json.dumps(verify(args.base, args.publication_freeze_sha256 or sha(args.base/"publication_freeze.json"))))
