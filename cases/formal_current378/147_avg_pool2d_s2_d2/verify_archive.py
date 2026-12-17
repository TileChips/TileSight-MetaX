"""Verify a published Pool147 s2 package without running analysis."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import os
import sys

SCIENCE = (
    "analysis_result.json", "configuration.json", "perfetto.json",
    "prediction.json", "program_snapshot.json",
)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_hashes(base, entries):
    for name, digest in entries.items():
        rel = Path(name)
        assert not rel.is_absolute() and ".." not in rel.parts, name
        assert sha(base / rel) == digest, (base, name)


def verify_sums(base, count, pin):
    manifest = base / "SHA256SUMS"
    assert sha(manifest) == pin, manifest
    lines = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    files = {Path(name).as_posix(): digest for digest, name in lines}
    assert len(files) == len(lines) == count, manifest
    verify_hashes(base, files)
    return files


def verify_candidate(base, suffix, count, pin):
    assert sha(base/"artifact_manifest.json")==pin
    files=read(base/"artifact_manifest.json")["files"]
    assert len(files)==count
    verify_hashes(base, files)
    for name in ('analysis_result.json','prediction.json','perfetto.json'):
        assert files["primary/"+name]==files["replay/"+name]
    return files


def verify(base, pin):
    base = Path(base).resolve(strict=True)
    assert sha(base / "publication_freeze.json") == pin
    frozen = read(base / "publication_freeze.json")
    verify_hashes(base, frozen["files"])
    manifest = read(base / "publication_manifest.json")
    verify_hashes(base, manifest["files"])
    for name, target in manifest["links"].items():
        assert os.readlink(base / name) == target and (base / name).exists(), name

    case = manifest["case"]
    archive = read(base / "archive_freeze.json")
    payload = base / "frozen_candidate"
    assert payload.is_dir() and not payload.is_symlink()
    verify_candidate(payload, case.removeprefix("147_avg_pool2d_"),
                     archive["candidate_files"], archive["candidate_manifest_sha256"])
    verify_hashes(base, archive["local_files"])
    for name in ('analysis_result.json','prediction.json','perfetto.json'):
        assert (base / name).resolve(strict=True) == payload / "primary" / name
    assert read(base / "output_freeze.json") == {k:sha(payload/"replay"/k) for k in ('analysis_result.json','prediction.json','perfetto.json')}

    routes = read(base / "dependency_locations.json")
    assert Path(routes["original_run"]).resolve(strict=True) == payload
    assert Path(routes["version_anchor"]).resolve(strict=True) == base
    registry = read(routes["version_registry"])
    assert Path(registry["physical_location"]).resolve(strict=True) == base
    assert registry["original_archive_freeze_sha256"] == sha(base / "archive_freeze.json")
    history = Path(routes["old_history"])
    assert sha(history / "archive_freeze.json") == archive["previous_archive_sha256"]
    assert Path(routes["previous_version_anchor"]).resolve(strict=True) == history
    closure = read(base / "shared_model_closure.json")
    assert sha(closure["archive"]) == closure["archive_sha256"]
    verify_hashes(base, closure["runtime_members"])
    assert sha(base / "artifact_locations.json") == read(base / "local_evidence_selection.json")["locations_sha256"]

    comparison = read(base / "current_comparison/comparison_freeze.json")
    verify_hashes(base / "current_comparison", comparison["files"])
    assert sha(base / "measurement_current/measurement_freeze.json") == comparison["measurement_freeze_sha256"]
    assert sha(base / "prediction.json") == comparison["prediction_sha256"]
    return {"status": "pass", "case": case, "publication_freeze_sha256": pin,
            "candidate_files": archive["candidate_files"], "independent_replay_pairs": 3,
            "previous_version": str(history)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path(sys.argv[0]).absolute().parent)
    parser.add_argument("--publication-freeze-sha256")
    args = parser.parse_args()
    pin = args.publication_freeze_sha256 or sha(args.base / "publication_freeze.json")
    print(json.dumps(verify(args.base, pin), sort_keys=True))
