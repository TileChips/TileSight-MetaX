"""Read-only freeze verification. This module never builds or analyzes a Program.

Scientific outputs (including historical comparison files) are opaque hash
inputs.  Only manifests, indexes and verification receipts are decoded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import sys


ALLOWED = frozenset(f"{op}_s{s}_d{d}" for op in (
    "063_reduce_prod", "066_argmax", "067_argmin", "074_cumsum", "075_cumprod")
    for s in (1, 2) for d in (1, 2))
HISTORICAL = (
    ("campaign", "run/150Test_TS_predict_20261030/runs/coverage_20261030_04f16b96/campaign_freeze.json",
     "55fc4820d7bc1ee09ba067208d56f5f63b448685ce066bff5660f1e29a466782", "experiment"),
    ("comparison", "run/150Test_TS_predict_20261030/runs/compare_20261031_7b83c91a/comparison_freeze.json",
     "ba9ed61c49606c91969315a81c9d705697f4c6773814994957e42cccfdadd20a", "project"),
    ("reduction_audit", "run/reduction_audit_20261031_a8d5d97e/audit_freeze.json",
     "e70630ce86b347c85664a04da1742dae392ed97976305c975fa5f499d5989b99", "project"),
)


def _need(condition, message):
    if not condition:
        raise ValueError("reduction-v2 verify: " + message)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _digest(value):
    value = value.get("sha256") if isinstance(value, dict) else value
    _need(isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value), "invalid/missing SHA256")
    return value


def _relative(name):
    p = PurePosixPath(str(name))
    _need(bool(p.parts) and not p.is_absolute() and ".." not in p.parts,
          "unsafe relative path: " + str(name))
    return p


def _inside(root, name):
    root = Path(root).resolve()
    p = _relative(name)
    current = root
    for part in p.parts:
        current = current / part
        _need(not current.is_symlink(), "symlink in frozen path: " + str(current))
    _need(current.resolve().is_relative_to(root), "frozen path escapes root")
    return current


def historical_path(name, mapping):
    """Map historical logical names; historical JSON itself is never edited."""
    _relative(name)
    files, prefixes = mapping.get("file_mappings", {}), mapping.get("prefix_mappings", {})
    for old, new in list(files.items()) + list(prefixes.items()):
        _relative(old)
        _relative(new)
    if name in files:
        return files[name]
    for prefix, replacement in sorted(prefixes.items(), key=lambda x: -len(x[0])):
        _need(prefix.endswith("/") and replacement.endswith("/"), "historical prefix must end in slash")
        if name.startswith(prefix):
            return replacement + name[len(prefix):]
    return name


def _check_files(root, files, *, mapping=None, project=None, exp=None):
    _need(isinstance(files, dict) and bool(files), "manifest must have a nonempty explicit file map")
    count, remapped = 0, 0
    root = Path(root).resolve()
    for original, expected in files.items():
        name = original
        if mapping:
            if root == Path(exp).resolve():
                name = historical_path(name, mapping)
            elif root == Path(project).resolve():
                prefix = str(Path(exp).resolve().relative_to(root)) + "/"
                if name.startswith(prefix):
                    name = prefix + historical_path(name[len(prefix):], mapping)
        p = _inside(root, name)
        _need(p.is_file() and stat.S_ISREG(p.stat().st_mode), "frozen file missing: " + str(p))
        _need(_sha(p) == _digest(expected), "frozen hash drift: " + str(p))
        if isinstance(expected, dict):
            if "mode" in expected:
                _need(stat.S_IMODE(p.stat().st_mode) == expected["mode"], "file mode drift: " + str(p))
            if "bytes" in expected:
                _need(p.stat().st_size == expected["bytes"], "file size drift: " + str(p))
        count += 1
        remapped += name != original
    return {"files": count, "historical_names_remapped": remapped}


def verify_freeze(base, filename, external_sha256):
    """External SHA is required before a freeze's contents are trusted."""
    p = _inside(base, filename)
    expected = _digest(external_sha256)
    _need(p.is_file() and _sha(p) == expected, "external freeze SHA mismatch: " + str(p))
    freeze = _read(p)
    checked = _check_files(base, freeze.get("files"))
    return freeze, {"sha256": expected, **checked}


def _pass(value):
    return value.get("status") == "PASS" or (isinstance(value.get("family"), dict)
                                             and value["family"].get("status") == "PASS")


def _baseline(project, copy_root):
    manifest = copy_root / "provenance/baseline_manifest.json"
    baseline = _read(manifest)
    files = baseline["files"]
    _need(len(files) == 179 and len({x["path"] for x in files}) == 179, "expected immutable 179-file baseline")
    original = project / "src/TileSight_75428c41b7a1"
    for row in files:
        src, dst = _inside(original, row["path"]), _inside(copy_root, row["path"])
        for p in (src, dst):
            _need(p.is_file() and _sha(p) == row["sha256"], "179 baseline hash drift: " + str(p))
            _need(stat.S_IMODE(p.stat().st_mode) == row["mode"], "179 baseline mode drift: " + str(p))
            _need(p.stat().st_size == row["size"], "179 baseline size drift: " + str(p))
        a, b = src.stat(), dst.stat()
        _need((a.st_dev, a.st_ino) != (b.st_dev, b.st_ino), "baseline source/copy share inode: " + row["path"])
    return {"status": "PASS", "files_each": 179, "copies_checked": 2,
            "hash_mode_size_equal": True, "independent_source_copy_inodes": True,
            "mtime_scope": "mtime and historical inode numbers are provenance; not treated as content after physical migration"}


def verify_run(output_root, run_id, freeze_sha256, *, project_root=None, freeze_file="campaign_freeze.json"):
    """Verify an existing complete 20-case delivery without modifying any file.

    Returns a receipt.  It does not publish, refresh manifests, write indexes,
    load target runtimes, rebuild Programs, run analyze or decode timing values.
    """
    exp = Path(output_root).resolve()
    project = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[4]
    copy_root = project / "TileSight_c500_20261030"
    _need(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9_-]+", run_id), "unsafe run_id")
    meta = _inside(exp, "runs/" + run_id)
    total_path = _inside(meta, freeze_file)
    external = _digest(freeze_sha256)
    _need(total_path.is_file() and _sha(total_path) == external, "external campaign freeze SHA mandatory/mismatch")
    total = _read(total_path)
    _need(total.get("files_root") == "experiment", "total freeze files_root must be experiment")
    total_files = total.get("files")
    _need(isinstance(total_files, dict) and bool(total_files), "empty total freeze")
    required_meta = {"index.json", "input_index.json", "input_freeze_manifest.json", "code_manifest.json",
                     "old_code_seal.json", "previous20_seal.json", "previous_global_index.original.json",
                     "run_identity.json", "fixed_policy.json", "source_index.json"}
    _need({"runs/" + run_id + "/" + n for n in required_meta}.issubset(total_files),
          "total freeze does not authenticate all required stage indexes/seals")
    _need("current_prediction_index.json" in total_files, "total freeze must authenticate current global index")
    checked_total = _check_files(exp, total_files)
    mapping_path = meta / "historical_path_mapping.json"
    published = mapping_path.exists()
    mapping = _read(mapping_path) if published else {"file_mappings": {}, "prefix_mappings": {}}
    required_published = {"historical_path_mapping.json", "publication_receipt.json"}
    if published:
        _need({"runs/" + run_id + "/" + n for n in required_published}.issubset(total_files),
              "publication metadata is not externally frozen")
        _need(mapping.get("run_id") == run_id and mapping.get("historical_freezes_resigned") is False,
              "invalid historical mapping scope")
    watch = {str(total_path): external}
    for name in required_meta | required_published:
        p = meta / name
        if p.exists():
            watch[str(p)] = _sha(p)
    watch[str(exp / "current_prediction_index.json")] = _sha(exp / "current_prediction_index.json")
    index = _read(meta / "index.json")
    rows = index["cases"]
    _need(len(rows) == 20 and {x["case"] for x in rows} == ALLOWED, "index must name exact authorized20")
    _need(index.get("success") == 20 and index.get("failed") == 0, "new run is not complete20 success")
    input_rows = _read(meta / "input_index.json")
    _need(len(input_rows) == 20 and {x["case"] for x in input_rows} == ALLOWED, "input index set differs")
    inputs_by_case = {x["case"]: x for x in input_rows}
    previous = _read(meta / "previous_global_index.original.json")
    _need(len(previous["cases"]) == 378, "previous full index missing378")
    current = _read(exp / "current_prediction_index.json")
    _need(len(current["cases"]) == 378 and len({x["case"] for x in current["cases"]}) == 378,
          "current global index is not unique378")
    previous_rows = {x["case"]: x for x in previous["cases"]}
    current_rows = {x["case"]: x for x in current["cases"]}
    _need(set(previous_rows) == set(current_rows), "current case set changed")
    _need(all(current_rows[k] == v for k, v in previous_rows.items() if k not in ALLOWED),
          "untouched358 case dictionaries changed")
    checks = []
    for row in rows:
        case, op = row["case"], row["operator"]
        expected_archive = op + "/" + case + "/runs/" + run_id
        _need(row["status"] == "success" and row.get("verified") is True, "case not verified success: " + case)
        _need(case.startswith(op + "_s") and row["archive"] == expected_archive, "wrong case/archive identity")
        _need(inputs_by_case[case]["archive"] == expected_archive
              and inputs_by_case[case]["input_sha256"] == row["input_sha256"], "input/output source association mismatch")
        base = _inside(exp, expected_archive)
        for name in ("input_freeze.json", "output_freeze.json", "archive_freeze.json"):
            _need(expected_archive + "/" + name in total_files, "case freeze not authenticated by total freeze")
        inp, input_check = verify_freeze(base, "input_freeze.json", row["input_sha256"])
        out, output_check = verify_freeze(base, "output_freeze.json", row["output_sha256"])
        arc, archive_check = verify_freeze(base, "archive_freeze.json", row["archive_sha256"])
        _need(inp["case"] == case and out["input_sha256"] == row["input_sha256"], "case freeze linkage mismatch")
        _need(arc["input_sha256"] == row["input_sha256"] and arc["output_sha256"] == row["output_sha256"],
              "archive/input/output association mismatch")
        for name in ("input_freeze.json", "output_freeze.json", "archive_freeze.json"):
            watch[str(base / name)] = _sha(base / name)
        for name in ("independent_audit.json", "CPU_check.json", "migration_receipt.json"):
            _need(name in arc["files"] and _pass(_read(base / name)), "missing/failing frozen verification receipt")
        migration = _read(base / "migration_receipt.json")
        _need(all(migration.get(k) is True for k in ("rebuild_snapshot_equal", "AnalysisResult_equal", "configuration_semantic_equal")),
              "migration does not prove independent reconstruction/configuration/replay")
        guard = migration.get("read_guard", {})
        _need(guard.get("forbidden_timing_files_attempts") == 0 and guard.get("GPU_import_attempts") == 0,
              "migration read/runtime guard recorded forbidden activity")
        if published:
            current_rel = op + "/" + case + "/prediction_current"
            _need(current_rows[case]["run_id"] == run_id and current_rows[case]["current_package"] == current_rel,
                  "published index does not select this case/run")
            pub = _inside(exp, current_rel)
            _need(_sha(pub / "archive_freeze.json") == row["archive_sha256"], "published archive authority differs")
            _check_files(pub, arc["files"])
            for name in list(arc["files"]) + ["archive_freeze.json"]:
                a, b = (base / name).stat(), (pub / name).stat()
                _need((a.st_dev, a.st_ino) != (b.st_dev, b.st_ino), "published copy shares artifact inode")
        checks.append({"case": case, "status": "PASS", "input": input_check, "output": output_check,
                       "archive": archive_check, "published_physical_copy_checked": published})
    old_code = _check_files(copy_root, _read(meta / "old_code_seal.json"))
    new_code = _check_files(copy_root, _read(meta / "code_manifest.json"))
    baseline = _baseline(project, copy_root)
    old20 = _check_files(exp, _read(meta / "previous20_seal.json"), mapping=mapping,
                         project=project, exp=exp)
    historical = []
    for label, filename, expected, scope in HISTORICAL:
        p = _inside(project, filename)
        _need(p.is_file() and _sha(p) == expected, "trusted historical freeze drift: " + label)
        old_freeze = _read(p)
        result = _check_files(exp if scope == "experiment" else project, old_freeze["files"],
                              mapping=mapping, project=project, exp=exp)
        historical.append({"name": label, "sha256": expected, **result})
        watch[str(p)] = expected
    for name, expected in watch.items():
        _need(_sha(Path(name)) == expected, "manifest/index changed during read-only verification: " + name)
    return {"status": "PASS", "run_id": run_id, "campaign_freeze_sha256": external,
            "case_count": 20, "cases": checks, "total_freeze": checked_total,
            "published": published, "retained_case_dictionaries": 358,
            "historical20": old20, "old_code": old_code, "new_code": new_code,
            "baseline179": baseline, "historical_anchors": historical,
            "read_only": True, "watched_manifests_indexes": len(watch), "watched_bytes_unchanged": True,
            "manifests_refreshed": False, "historical_freezes_resigned": False,
            "analysis_or_rebuild_run": False,
            "timing_scope": "scientific outputs opaque hashes only; no target timing values parsed or compared",
            "limits": "hash/integrity/receipt verification; does not rerun or newly certify archived mathematical/device tests"}


def write_receipt(meta, filename, receipt):
    """Explicit new receipt only; never overwrite a frozen artifact or index."""
    meta = Path(meta).resolve()
    p = _inside(meta, filename)
    relative = p.relative_to(meta)
    _need(relative.parts[0] in ("receipts", "postfreeze") and p.suffix == ".json",
          "new receipt must be under run/receipts or run/postfreeze")
    _need(not p.exists(), "receipt already exists; refusing overwrite")
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x") as stream:
        stream.write(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--freeze-sha256", required=True)
    parser.add_argument("--freeze-file", default="campaign_freeze.json")
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--receipt", help="new relative path under run/receipts or run/postfreeze")
    args = parser.parse_args()
    try:
        receipt = verify_run(args.output_root, args.run_id, args.freeze_sha256,
                             project_root=args.project_root, freeze_file=args.freeze_file)
        if args.receipt:
            write_receipt(args.output_root / "runs" / args.run_id, args.receipt, receipt)
        print(json.dumps(receipt, ensure_ascii=False, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"status": "FAIL", "run_id": args.run_id, "reason": str(exc),
                          "manifests_refreshed": False, "read_only": True}), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
