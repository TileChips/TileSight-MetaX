"""Transactional publication of the authorized 20 structural revisions.

Only explicit publish() mutates an experiment.  The immutable runs remain the
source of truth; no freeze is refreshed or resigned.  Old current packages are
renamed intact into history, and new current packages are physical copies.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat

_ALLOWED = {f"{op}_s{s}_d{d}" for op in ("063_reduce_prod", "066_argmax", "067_argmin", "074_cumsum", "075_cumprod")
            for s in (1, 2) for d in (1, 2)}
_REQUIRED = ("input_freeze.json", "output_freeze.json", "archive_freeze.json", "Program.snapshot.json",
             "configuration.json", "AnalysisResult.json", "Perfetto.json", "prediction.json", "report.md",
             "independent_audit.json", "CPU_check.json", "migration_receipt.json")


def _require(condition, message):
    if not condition:
        raise ValueError("publication: " + message)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()


def _relative(root, path):
    root, path = Path(root).resolve(), Path(path)
    _require(not path.is_symlink(), "symlink forbidden: " + str(path))
    _require(path.resolve().is_relative_to(root), "path escapes experiment: " + str(path))
    return path


def _inside(root, rel):
    pure = PurePosixPath(str(rel))
    _require(not pure.is_absolute() and ".." not in pure.parts and bool(pure.parts), "unsafe relative path " + str(rel))
    return _relative(root, Path(root).joinpath(*pure.parts))


def _tree(path):
    """Hash/mode manifest; reject links and non-regular artifacts before copying."""
    path = Path(path)
    _require(path.is_dir() and not path.is_symlink(), "package is not a physical directory " + str(path))
    result = {}
    for p in sorted(path.rglob("*")):
        _require(not p.is_symlink(), "package symlink forbidden " + str(p))
        mode = p.stat().st_mode
        _require(stat.S_ISREG(mode) or stat.S_ISDIR(mode), "non-regular package artifact " + str(p))
        if p.is_file():
            result[str(p.relative_to(path))] = {"sha256": _sha(p), "mode": stat.S_IMODE(mode), "bytes": p.stat().st_size}
    return result


def _check_freeze(base, filename, external):
    p = base / filename
    _require(_sha(p) == external, "external SHA mismatch " + str(p))
    f = _read(p)
    _require(isinstance(f.get("files"), dict), "freeze has no explicit file map " + str(p))
    for name, expected in f["files"].items():
        path = _inside(base, name)
        _require(path.is_file() and not path.is_symlink(), "frozen artifact missing " + str(path))
        digest = expected.get("sha256") if isinstance(expected, dict) else expected
        _require(_sha(path) == digest, "frozen artifact drift " + str(path))


def _pass(receipt):
    if receipt.get("status") == "PASS":
        return True
    family = receipt.get("family")
    return isinstance(family, dict) and family.get("status") == "PASS"


def historical_path(path: str, mapping: dict) -> str:
    """Resolve a historical frozen name without changing that historical JSON."""
    if path in mapping["file_mappings"]:
        return mapping["file_mappings"][path]
    for prefix, replacement in sorted(mapping["prefix_mappings"].items(), key=lambda x: -len(x[0])):
        if path.startswith(prefix):
            return replacement + path[len(prefix):]
    return path


def publish(exp: Path, meta: Path, records: list) -> dict:
    exp, meta = Path(exp).resolve(), Path(meta).resolve()
    _relative(exp, meta)
    _require(meta.parent == exp / "runs" and meta.is_dir(), "metadata must be existing experiment/runs/<run_id>")
    run_id = meta.name
    receipt_path = meta / "publication_receipt.json"
    _require(not receipt_path.exists(), "run has already been published; refusing a second publication")
    for reserved in ("historical_path_mapping.json", ".current_prediction_index.publish.tmp"):
        _require(not (meta / reserved).exists(), "publication metadata already exists, refusing overwrite: " + reserved)
    old_index_path = exp / "current_prediction_index.json"
    old_index_bytes = old_index_path.read_bytes()
    old_index_sha = hashlib.sha256(old_index_bytes).hexdigest()
    old_index = json.loads(old_index_bytes)
    _require(old_index.get("run_id") != run_id, "global index already names this run")
    old_rows = old_index["cases"]
    _require(len(old_rows) == 378 and len({r["case"] for r in old_rows}) == 378, "expected unique original 378-case index")
    _require(len(records) == 20 and {r["case"] for r in records} == _ALLOWED, "exact authorized 20-case set is required")
    previous_path = meta / "previous_global_index.original.json"
    if previous_path.exists():
        _require(previous_path.read_bytes() == old_index_bytes, "existing previous index does not match current original bytes")
    previous_rows = {r["case"]: r for r in old_rows}
    staged, mapping, updates = [], {
        "schema": "reduction-v2.historical-prefix-mapping.v1", "run_id": run_id,
        "previous_global_index_sha256": old_index_sha,
        "file_mappings": {"current_prediction_index.json": str(previous_path.relative_to(exp))},
        "prefix_mappings": {}, "historical_freezes_resigned": False,
        "scope": "Resolve changed current-package/report/index paths only; all old immutable runs and freezes remain byte-identical.",
    }, {}
    # Read-only preflight validates every candidate before writing/staging any
    # current package, report or global index. Failed runs cannot consume success.
    for supplied in records:
        r = dict(supplied)
        case, operator = r["case"], r["operator"]
        _require(case.startswith(operator + "_s") and case in previous_rows and previous_rows[case]["operator"] == operator,
                 "operator/case identity mismatch " + case)
        _require(r.get("status") == "success" and r.get("verified") is True, "candidate not verified success " + case)
        _require(math.isfinite(r["prediction_us"]) and r["prediction_us"] > 0, "non-positive/non-finite prediction " + case)
        expected_archive = str(PurePosixPath(operator, case, "runs", run_id))
        _require(r["archive"] == expected_archive, "new archive must be this case and run " + case)
        base = _inside(exp, r["archive"])
        for name in _REQUIRED:
            _require((base / name).is_file(), "missing complete package artifact " + str(base / name))
        for name, key in (("input_freeze.json", "input_sha256"), ("output_freeze.json", "output_sha256"), ("archive_freeze.json", "archive_sha256")):
            _check_freeze(base, name, r[key])
        paths = r.get("verification_paths", [])
        _require(set(paths) >= {"independent_audit.json", "CPU_check.json", "migration_receipt.json"}, "verification paths not explicit " + case)
        for name in paths:
            _require(_pass(_read(_inside(base, name))), "verification receipt did not PASS " + case + ": " + name)
        migration = _read(base / "migration_receipt.json")
        _require(migration.get("rebuild_snapshot_equal") is True and migration.get("AnalysisResult_equal") is True,
                 "independent migration rebuild/replay not proved " + case)
        prediction = _read(base / "prediction.json")
        predicted = prediction.get("kernel_body_us", prediction.get("prediction_us"))
        _require(predicted == r["prediction_us"], "record/prediction numeric mismatch " + case)
        case_dir = exp / operator / case
        current = case_dir / "prediction_current"
        old_current_manifest = _tree(current)
        new_manifest = _tree(base)
        history = case_dir / "history" / ("before_" + run_id)
        stage = case_dir / (".publication_" + run_id + ".staging")
        _require(not history.exists() and not stage.exists(), "history/staging already exists, manual recovery required " + case)
        report = case_dir / "prediction_report.md"
        _require(not report.is_symlink(), "report symlink forbidden " + case)
        old_report_hash = _sha(report) if report.exists() else None
        current_rel, history_rel = str(current.relative_to(exp)), str(history.relative_to(exp))
        mapping["prefix_mappings"][current_rel + "/"] = history_rel + "/prediction_current/"
        if report.exists():
            mapping["file_mappings"][str(report.relative_to(exp))] = history_rel + "/prediction_report.md"
        r.update({"run_id": run_id, "current_package": current_rel,
                  "case_report": str(report.relative_to(exp)), "history": history_rel,
                  "source_previous_prediction": dict(previous_rows[case]),
                  "source_archive": previous_rows[case]["archive"],
                  "comparison_status": r.get("comparison_status", "pending"),
                  "model_scope": r.get("model_scope", "compiled structural revision with fixed disclosed cost assumptions; not physical-cost/native-equivalence certification")})
        updates[case] = r
        staged.append({"case": case, "base": base, "case_dir": case_dir, "current": current,
                       "report": report, "history": history, "stage": stage,
                       "old_manifest": old_current_manifest, "new_manifest": new_manifest,
                       "old_report_hash": old_report_hash, "committed": False})
    # Freeze the old index bytes before the first publication mutation. Existing
    # preparation-time snapshot is checked above, never overwritten.
    if not previous_path.exists():
        with previous_path.open("xb") as f:
            f.write(old_index_bytes)
    _require(_sha(previous_path) == old_index_sha, "previous global index write verification failed")
    try:
        for item in staged:
            stage = item["stage"]
            stage.mkdir()
            shutil.copytree(item["base"], stage / "new_current", copy_function=shutil.copy2)
            shutil.copy2(item["base"] / "report.md", stage / "new_report.md")
            _require(_tree(stage / "new_current") == item["new_manifest"], "physical copied package differs " + item["case"])
            # No source file inode is shared by either hard links or symlinks.
            for rel in item["new_manifest"]:
                a, b = (item["base"] / rel).stat(), (stage / "new_current" / rel).stat()
                _require((a.st_dev, a.st_ino) != (b.st_dev, b.st_ino), "hardlinked new package artifact " + rel)
        _require(old_index_path.read_bytes() == old_index_bytes, "concurrent global index change")
        for item in staged:
            _require(_tree(item["current"]) == item["old_manifest"], "concurrent old package drift " + item["case"])
            if item["old_report_hash"] is not None:
                _require(_sha(item["report"]) == item["old_report_hash"], "concurrent root report drift " + item["case"])
        for item in staged:
            item["history"].mkdir(parents=True)
            # Rename preserves old bytes/attributes and keeps the complete former
            # current package in history. No old freeze or JSON is rewritten.
            os.replace(item["current"], item["history"] / "prediction_current")
            item["committed"] = True
            if item["report"].exists():
                os.replace(item["report"], item["history"] / "prediction_report.md")
            os.replace(item["stage"] / "new_current", item["current"])
            os.replace(item["stage"] / "new_report.md", item["report"])
            _require(_tree(item["history"] / "prediction_current") == item["old_manifest"], "old current history mismatch " + item["case"])
            _require(_tree(item["current"]) == item["new_manifest"], "published current mismatch " + item["case"])
        new_index = dict(old_index)
        new_index.update({"run_id": run_id, "previous_run_id": old_index.get("run_id"),
                          "previous_global_index_sha256": old_index_sha,
                          "structural_revision_count": 20,
                          "candidate_total": 378, "success_count": 378,
                          "partial_prediction_delivery": False,
                          "comparison_status": "see_case_records",
                          "historical_mapping": str((meta / "historical_path_mapping.json").relative_to(exp)),
                          "statement": "378 current predictions: 20 structural revisions and 358 preserved results; fixed assumptions remain, no complete native-cost certification."})
        new_index["cases"] = [updates.get(r["case"], r) for r in old_rows]
        _require(all(new == old for old, new in zip(old_rows, new_index["cases"]) if old["case"] not in updates), "untouched 358 index dictionaries changed")
        new_index["current_primary_groups"] = dict(Counter(r.get("primary_group", "baseline") for r in new_index["cases"]))
        new_index["current_assumption_tags"] = dict(Counter(t for r in new_index["cases"] for t in r.get("assumption_tags", [])))
        index_bytes = _json_bytes(new_index)
        mapping_path = meta / "historical_path_mapping.json"
        _require(not mapping_path.exists(), "historical mapping path already exists")
        with mapping_path.open("xb") as f:
            f.write(_json_bytes(mapping))
        receipt = {"status": "PASS", "run_id": run_id, "published_cases": sorted(updates),
                   "published_count": 20, "retained_count": 358, "current_count": 378,
                   "previous_global_index_sha256": old_index_sha,
                   "global_index_sha256": hashlib.sha256(index_bytes).hexdigest(),
                   "historical_mapping": str(mapping_path.relative_to(exp)),
                   "historical_mapping_sha256": _sha(mapping_path),
                   "old_packages_bytes_modes_unchanged": True,
                   "new_packages_physical_copies": True, "untouched_case_dictionaries_unchanged": True,
                   "old_freezes_resigned": False,
                   "source_runs_unchanged": True}
        # Metadata is ready before atomically switching the globally visible index.
        index_stage = meta / ".current_prediction_index.publish.tmp"
        with index_stage.open("xb") as f:
            f.write(index_bytes)
        os.replace(index_stage, old_index_path)
        with receipt_path.open("xb") as f:
            f.write(_json_bytes(receipt))
        for item in staged:
            item["stage"].rmdir()
        return receipt
    except BaseException:
        # Restore all visible current packages/reports and the old global index.
        # Leave original immutable candidate runs intact for diagnosis/retry.
        for item in reversed(staged):
            if item["committed"]:
                if item["current"].exists():
                    shutil.rmtree(item["current"])
                os.replace(item["history"] / "prediction_current", item["current"])
                if (item["history"] / "prediction_report.md").exists():
                    if item["report"].exists():
                        item["report"].unlink()
                    os.replace(item["history"] / "prediction_report.md", item["report"])
                elif item["old_report_hash"] is None and item["report"].exists():
                    item["report"].unlink()
                item["history"].rmdir()
            elif item["history"].exists():
                item["history"].rmdir()
            if item["stage"].exists():
                shutil.rmtree(item["stage"])
        if old_index_path.read_bytes() != old_index_bytes:
            old_index_path.write_bytes(old_index_bytes)
        for name in ("historical_path_mapping.json", "publication_receipt.json", ".current_prediction_index.publish.tmp"):
            p = meta / name
            if p.exists():
                p.unlink()
        raise
