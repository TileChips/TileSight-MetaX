"""Verify the latest-only distribution manifest, content hashes and 378 routes."""
from pathlib import Path
import argparse
import hashlib
import json
import stat
import tarfile
from sharelib import Bundle, safe_path, sha


SOURCE = "TileSight_c500_20261030"


def verify_archive(path, expected):
    seen = set()
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            row = expected.get(member.name)
            if row is None or member.name in seen or not member.isreg():
                raise ValueError(f"unexpected member in {path.name}: {member.name}")
            if "bytes" in row and (member.size, member.mode) != (row["bytes"], row["mode"]):
                raise ValueError(f"member metadata differs in {path.name}: {member.name}")
            with archive.extractfile(member) as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                    raise ValueError(f"member content differs in {path.name}: {member.name}")
            seen.add(member.name)
    if seen != expected.keys():
        raise ValueError("source checkpoint file set mismatch")
    return len(seen)


def verify_source(root):
    checkpoint = json.loads((root / "cases/_replay/indexes/source_checkpoint.json").read_bytes())
    expected = {row["path"]: row for row in checkpoint["files"]}
    seen = set()
    tree = root / SOURCE
    if tree.is_symlink() or not tree.is_dir():
        raise ValueError("missing source directory")
    for path in tree.rglob("*"):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise ValueError("unexpected source symlink: " + name)
        if path.is_dir():
            continue
        row = expected.get(name)
        if not row or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != row["mode"] or sha(path) != row["sha256"]:
            raise ValueError("expanded source differs: " + name)
        seen.add(name)
    if seen != expected.keys():
        raise ValueError("source checkpoint file set mismatch")
    return len(seen)


def verify_contract_archive(root):
    directory = root / "Tilesight_c500_compiler_frontend"
    expected = {}
    for line in (directory / "contracts.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).parent != Path(directory.name) / "contracts" or name in expected:
            raise ValueError("invalid compiler contract member: " + name)
        expected[name] = {"sha256": digest}
    return verify_archive(directory / (directory.name + ".tar.gz"), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-sha256", help="external SHA256 trust anchor for SHARE_MANIFEST.json")
    parser.add_argument("--full", action="store_true", help="also verify the TS source tree and compiler-contract archive and all original content hashes")
    parser.add_argument("--expanded-source", action="store_true", help="compare the source tree with its checkpoint")
    args = parser.parse_args()
    bundle = Bundle()
    manifest_path = bundle.root / "SHARE_MANIFEST.json"
    if args.manifest_sha256 and sha(manifest_path) != args.manifest_sha256:
        raise ValueError("distribution manifest external anchor mismatch")
    manifest = json.loads(manifest_path.read_text())
    for relative, expected in manifest["files"].items():
        path = safe_path(bundle.root, relative)
        if path.is_symlink() or not path.is_file() or path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            raise ValueError("distribution file drift: " + relative)
    formal = bundle.select("formal_current378")
    if len(formal) != 378 or len(bundle.packages) != 378:
        raise ValueError("version routing count mismatch")
    if len({row["case"] for row in formal}) != 378:
        raise ValueError("duplicate case")
    references = 0
    current = json.loads((bundle.root / "reference/current/formal_current_index.original.json").read_text())
    if bundle.routes["formal_current_index_sha256"] != "05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68":
        raise ValueError("formal current index anchor mismatch")
    if sha(bundle.root / "reference/current/formal_current_index.original.json") != bundle.routes["formal_current_index_sha256"]:
        raise ValueError("formal index bytes drift")
    current_by_case = {row["case"]: row for row in current["cases"]}
    published_indexes = {"c500.norm40.r7-rollback/1": "05a9190034add4b323aed558e5f1c4fb08c874b32a1cf5060a994c90f0101d68", "c500.conv22.publication/1": "28aca9f617a8a10dcefbe710fc0665c5e394afa59d6a6dfed86db72ce181fa46", "c500.norm40.publication/1": "52772c66a27ab28b3741a72658a1cb26775f642d7244c8c3b7228c7664c883c0",
                         "c500.reduction79.r7.publication/1": "f72bb103e31714338a378b9e892fdf2c8aa8d9fe9c437f3de8146b5031c13ac4"}
    for summary in bundle.packages.values():
        package = bundle.package(summary)
        if package["input_freeze_sha256"] != summary["input_freeze_sha256"]:
            raise ValueError("case input anchor mismatch")
        for digest in package["files"].values():
            if digest not in bundle.contents:
                raise ValueError("missing content object: " + digest)
            references += 1
        row = current_by_case[summary["case"]]
        if package["source_current_index_sha256"] != bundle.routes["formal_current_index_sha256"]:
            raise ValueError("case current index mismatch: " + summary["case"])
        schema = row.get("package_freeze_schema")
        source_index = published_indexes.get(schema, row.get("prediction_source_index_sha256"))
        if package["prediction_source_index_sha256"] != source_index:
            raise ValueError("case prediction source mismatch: " + summary["case"])
        if package["files"]["prediction.json"] != row["prediction_sha256"]:
            raise ValueError("case prediction drift: " + summary["case"])
        for readable, member in (("actual_configuration.json", "static_evidence/evidence/actual_configuration.json"),
                                 ("prediction.json", "prediction.json"), ("perfetto.json", "perfetto.json")):
            if sha(bundle.root / "cases/formal_current378" / summary["case"] / readable) != package["files"][member]:
                raise ValueError("browsable case drift: " + summary["case"] + "/" + readable)
        case_dir = (bundle.root / summary["package"]).parent
        for name in ("program.py", "program_snapshot.json"):
            digest = package["files"][name]
            record = bundle.contents[digest]
            raw = case_dir / name
            compressed = case_dir / (name + ".gz")
            if raw.exists() == compressed.exists():
                raise ValueError("expected one top-level representation: " + str(raw))
            if compressed.exists():
                if record["encoding"] != "gzip" or bundle.root / record["path"] != compressed:
                    raise ValueError("compressed Program object routing mismatch: " + str(compressed))
                bundle.data(digest)
            elif raw.is_symlink() or sha(raw) != digest:
                raise ValueError("top-level Program content mismatch: " + str(raw))
        for member in ("measurement_current/measurement.json", "measurement_current/measurement_freeze.json",
                       "comparison_current/comparison.json",
                       ("package_freeze.json" if schema in published_indexes else "comparison_current/comparison_freeze.json"),
                       "measurement_publication.json"):
            if member not in package["files"]:
                raise ValueError("missing current measurement member: " + summary["case"] + "/" + member)
    contract_count = verify_contract_archive(bundle.root) if args.full else None
    expanded_count = verify_source(bundle.root) if args.full or args.expanded_source else None
    if args.full:
        for digest in bundle.contents:
            bundle.data(digest)
    print(json.dumps({"status": "pass", "distribution_files": len(manifest["files"]), "scientific_packages": 378,
                      "formal_current_cases": 378, 
                      "expanded_source_files_checked": expanded_count,
                      "archived_compiler_contracts_checked": contract_count,
                      "input_output_references": references,
                      "all_content_original_hashes_checked": bool(args.full), "manifest_sha256": sha(manifest_path)}))


if __name__ == "__main__":
    main()
