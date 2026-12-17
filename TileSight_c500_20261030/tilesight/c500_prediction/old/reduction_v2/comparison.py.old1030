"""Post-freeze offline comparison for exactly twenty structural revisions.

Import and input admission never read target timings.  compare_run first verifies
all twenty immutable prediction archives and their before_target_comparison
markers, then reads the already-frozen historical comparison/MCPTI records.
No analysis, fitting, sampling, GPU runtime or historical mutation occurs.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from decimal import Decimal, localcontext
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import statistics
import traceback

LEGACY_RUN = "compare_20261031_7b83c91a"
LEGACY_SHA = "ba9ed61c49606c91969315a81c9d705697f4c6773814994957e42cccfdadd20a"
ALLOWED = {f"{op}_s{s}_d{d}" for op in ("063_reduce_prod", "066_argmax", "067_argmin", "074_cumsum", "075_cumprod")
           for s in (1, 2) for d in (1, 2)}
TIMING_FILES = ("result.json", "backend.json", "samples.csv", "mcpti_activity.json")
ALIGNMENT = ("actual_configuration.json", "inputs.json", "resolved_kernels.json", "source_hashes.json",
             "compilation/jit_00/tir.py", "compilation/compile_00/compile_input.maca", "compilation/compile_00/kernel.mcbin")


def _require(value, message):
    if not value:
        raise ValueError("comparison: " + message)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text())


def _dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _require(not path.exists(), "refusing to overwrite comparison artifact " + str(path))
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def _inside(root, rel):
    p = PurePosixPath(str(rel))
    _require(not p.is_absolute() and ".." not in p.parts and bool(p.parts), "unsafe evidence path " + str(rel))
    result = Path(root).joinpath(*p.parts)
    _require(not result.is_symlink() and result.resolve().is_relative_to(Path(root).resolve()), "evidence escapes root " + str(rel))
    return result


def _check(base, freeze_name, external):
    path = base / freeze_name
    _require(_sha(path) == external, "external freeze SHA mismatch " + str(path))
    freeze = _read(path)
    _require(isinstance(freeze.get("files"), dict), "freeze file map missing " + str(path))
    for name, value in freeze["files"].items():
        expected = value["sha256"] if isinstance(value, dict) else value
        p = _inside(base, name)
        _require(p.is_file() and _sha(p) == expected, "frozen file drift " + str(p))
    return freeze


def _ape(predicted, measured):
    _require(math.isfinite(predicted) and math.isfinite(measured) and predicted > 0 and measured > 0,
             "non-positive/non-finite prediction or target")
    return abs(predicted - measured) / measured * 100


def _summary(rows):
    _require(bool(rows), "cannot summarize an empty set")
    values = [_ape(x["predicted_us"], x["measured_core_MCPTI_P50_us"]) for x in rows]
    with localcontext() as ctx:
        ctx.prec = 60
        independent = sum(abs(Decimal(str(r["predicted_us"])) - Decimal(str(r["measured_core_MCPTI_P50_us"])))
                          / Decimal(str(r["measured_core_MCPTI_P50_us"])) * 100 for r in rows) / Decimal(len(rows))
    mape = statistics.mean(values)
    _require(math.isclose(mape, float(independent), rel_tol=1e-12, abs_tol=1e-11), "independent Decimal MAPE disagreement")
    return {"cases": len(rows), "MAPE_percent": mape, "median_APE_percent": statistics.median(values),
            "APE_le20_count": sum(v <= 20 for v in values), "overprediction_count": sum(r["predicted_us"] > r["measured_core_MCPTI_P50_us"] for r in rows),
            "Decimal_MAPE_percent": str(independent), "Decimal_crosscheck": "PASS"}


def _groups(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return [{"group": k, **_summary(v)} for k, v in sorted(groups.items())]


def _csv(path, rows):
    _require(bool(rows) and not path.exists(), "empty/reused CSV destination " + str(path))
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()} for row in rows)


def _admit(exp, meta):
    """Only reads new frozen predictions/static code; no target/legacy access."""
    records = _read(meta / "index.json")["cases"]
    _require(len(records) == 20 and {r["case"] for r in records} == ALLOWED, "exact authorized twenty are required")
    admitted = []
    for row in records:
        _require(row.get("status") == "success" and row.get("verified") is True, "not a verified prediction " + row["case"])
        _require(row["archive"] == f"{row['operator']}/{row['case']}/runs/{meta.name}", "case/run archive binding mismatch")
        base = _inside(exp, row["archive"])
        _require(not (base / "comparison").exists() and not (base / "measurement_evidence").exists()
                 and not (base / "comparison_freeze.json").exists(), "comparison attempt already exists " + row["case"])
        inp = _check(base, "input_freeze.json", row["input_sha256"])
        out = _check(base, "output_freeze.json", row["output_sha256"])
        archive = _check(base, "archive_freeze.json", row["archive_sha256"])
        _require(out.get("before_target_comparison") is True, "prediction was not frozen before target comparison " + row["case"])
        _require(out.get("input_sha256") == row["input_sha256"] and archive.get("input_sha256") == row["input_sha256"]
                 and archive.get("output_sha256") == row["output_sha256"], "input/output/archive anchor association mismatch")
        q = _read(base / "prediction.json")
        _require(q.get("case") == row["case"] and q.get("status") == "success" and q.get("kernel_body_us") == row["prediction_us"]
                 and math.isfinite(row["prediction_us"]) and row["prediction_us"] > 0, "prediction association/unit/value mismatch")
        support = _read(base / "model_support.json")
        _require(support.get("program_contract_and_independent_audit") == "PASS", "new independent audit did not PASS")
        _require(_read(base / "migration_receipt.json").get("status") == "PASS", "new independent replay did not PASS")
        admitted.append({"row": row, "base": base, "prediction": q, "support": support})
    return admitted


def _native_measurement(root, legacy_row, frozen_sources):
    """Recheck only selected historical MCPTI core samples, never run a kernel."""
    directory = _inside(root, legacy_row["measurement_evidence"])
    sources = {}
    for name in (*TIMING_FILES, *ALIGNMENT):
        p = directory / name
        key = str(p.relative_to(root))
        _require(key in frozen_sources and _sha(p) == frozen_sources[key], "legacy measurement-source hash drift " + key)
        sources[key] = frozen_sources[key]
    r, b = _read(directory / "result.json"), _read(directory / "backend.json")
    _require(r["case_id"] == legacy_row["case"] and r["status"] == "PASS" and r["measurement_status"] == "measured_native_mcpti", "historical target is not matching MCPTI PASS")
    _require(r["warmup"] == 500 and r["sample_count"] == 100 and r["dropped_records"] == 0, "MCPTI timing protocol mismatch")
    _require(b["source"] == "direct native MCPTI ActivityKernel8 start/end" and not b["cuda_events_used"] and not b["torch_profiler_used"], "MCPTI collection backend mismatch")
    with (directory / "samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    _require(len(samples) == 100, "historical sample count differs from 100")
    times, keys = [], []
    for x in samples:
        elapsed = (int(x["end_ns"]) - int(x["start_ns"])) / 1000
        _require(x["name"] in r["core_activity_names"] and elapsed > 0
                 and math.isclose(elapsed, float(x["duration_us"]), rel_tol=1e-12, abs_tol=1e-10), "sample is not matching core duration/us")
        times.append(elapsed)
        keys.append((x["name"], int(x["start_ns"]), int(x["end_ns"]), int(x["correlation_id"])))
    raw = _read(directory / "mcpti_activity.json")
    _require(raw["error"] == "", "historical MCPTI backend error")
    core = [x for x in raw["records"] if x["name"] in r["core_activity_names"]]
    _require(len(core) == 100 and Counter(keys) == Counter((x["name"], x["start_ns"], x["end_ns"], x["correlation_id"]) for x in core), "samples/raw native MCPTI activity mismatch")
    p50 = statistics.median(times)
    _require(math.isclose(p50, r["p50_us"], rel_tol=1e-12, abs_tol=1e-10)
             and math.isclose(p50, legacy_row["measured_core_MCPTI_P50_us"], rel_tol=1e-12, abs_tol=1e-10), "P50 differs from frozen historical comparison")
    return directory, p50, sources


def compare_run(exp: Path, meta: Path) -> dict:
    exp, meta = Path(exp).resolve(), Path(meta).resolve()
    _require(meta.parent == exp / "runs", "metadata must be experiment/runs/<run_id>")
    output = meta / "comparison"
    _require(not output.exists(), "refusing to reuse a previous comparison attempt")
    # All twenty output freezes must pass before any target source is opened.
    admitted = _admit(exp, meta)
    output.mkdir()
    admission = {"status": "PASS", "all20_output_freezes_verified_before_target_read": True,
                 "before_target_comparison_marker_all20": True, "at_UTC": datetime.now(timezone.utc).isoformat(),
                 "cases": [{"case": x["row"]["case"], "input_sha256": x["row"]["input_sha256"],
                            "output_sha256": x["row"]["output_sha256"], "archive_sha256": x["row"]["archive_sha256"]} for x in admitted]}
    _dump(output / "admission.json", admission)
    original_hashes = {}
    try:
        root = exp.parent.parent
        legacy = exp / "runs" / LEGACY_RUN
        # The first target access is below, after complete twenty-case admission.
        old_freeze = _check(root, str((legacy / "comparison_freeze.json").relative_to(root)), LEGACY_SHA)
        old_rows = _read(legacy / "per_case.json")
        _require(len(old_rows) == 378 and len({r["case"] for r in old_rows}) == 378, "legacy comparison must contain 378 unique cases")
        old_by_case = {r["case"]: r for r in old_rows}
        frozen_sources = _read(legacy / "input_manifest.json")["files"]
        source_dir = output / "sources"
        source_dir.mkdir()
        for name in ("per_case.json", "input_manifest.json", "comparison_freeze.json", "verification.json"):
            p = legacy / name
            original_hashes[str(p.relative_to(root))] = _sha(p)
            shutil.copy2(p, source_dir / (name.removesuffix(".json") + ".original.json"))
        revised, per_case_freezes = [], []
        for item in admitted:
            row, base, prediction, support = item["row"], item["base"], item["prediction"], item["support"]
            previous = old_by_case[row["case"]]
            _require(previous["operator"] == row["operator"] and previous["category"] == "Reduction", "legacy case/operator/category pairing mismatch")
            measured_dir, measured, sources = _native_measurement(root, previous, frozen_sources)
            original_hashes.update(sources)
            for name in ALIGNMENT:
                frozen = base / "source/evidence" / name
                measured_source = measured_dir / name
                _require(frozen.is_file() and _sha(frozen) == _sha(measured_source), "new Program/static evidence differs from measured implementation: " + row["case"] + "/" + name)
            target_dir, case_cmp = base / "measurement_evidence", base / "comparison"
            target_dir.mkdir()
            case_cmp.mkdir()
            for name in TIMING_FILES:
                shutil.copy2(measured_dir / name, target_dir / name)
                _require(_sha(target_dir / name) == _sha(measured_dir / name), "local timing copy differs")
            _dump(case_cmp / "prior_comparison.original.json", previous)
            new_ape = _ape(row["prediction_us"], measured)
            exact_path = support.get("actual_data_dependent_path_known") is True
            record = {**previous, "predicted_us": row["prediction_us"], "APE_percent": new_ape,
                      "signed_error_percent": (row["prediction_us"] / measured - 1) * 100,
                      "previous_predicted_us": previous["predicted_us"], "previous_APE_percent": previous["APE_percent"],
                      "APE_change_percentage_points": new_ape - previous["APE_percent"],
                      "APE_improved": new_ape < previous["APE_percent"],
                      "primary_group": prediction.get("primary_group", "mixed"), "assumption_tags": prediction.get("assumption_tags", []),
                      "prediction_package": str(base.relative_to(root)), "prediction_run": meta.name,
                      "prediction_input_sha256": row["input_sha256"], "prediction_output_sha256": row["output_sha256"],
                      "prediction_archive_sha256": row["archive_sha256"], "comparison_status": "completed",
                      "measurement_evidence": "measurement_evidence/", "historical_measurement_source": previous["measurement_evidence"],
                      "raw_core_samples_rechecked": 100, "native_collection_backend": "MCPTI ActivityKernel8",
                      "actual_data_dependent_path_known": exact_path,
                      "data_dependent_policy": support.get("data_dependent_policy"),
                      "model_path_scope": "compiled serial structure with explicit full-bound search work; original early-exit path unknown" if not exact_path else "compiled structural domain; physical costs remain assumed",
                      "causal_attribution_limit": "Program structure and fixed independent cost policy changed together; error change cannot be attributed entirely to structure.",
                      "physical_cost_verified": False, "no_target_fitting": True}
            _dump(case_cmp / "comparison.json", record)
            files = {str(p.relative_to(base)): _sha(p) for directory in (case_cmp, target_dir) for p in sorted(directory.rglob("*")) if p.is_file()}
            _dump(base / "comparison_freeze.json", {"schema": "reduction-v2.case-comparison-freeze.v1", "files": files,
                  "prediction_input_sha256": row["input_sha256"], "prediction_output_sha256": row["output_sha256"],
                  "prediction_archive_sha256": row["archive_sha256"], "legacy_comparison_sha256": LEGACY_SHA,
                  "scope": "independent post-output comparison appendix only; original prediction input/output/archive freezes are unchanged"})
            per_case_freezes.append({"case": row["case"], "path": str((base / "comparison_freeze.json").relative_to(exp)), "sha256": _sha(base / "comparison_freeze.json")})
            revised.append(record)
        revised.sort(key=lambda r: r["case"])
        replacements = {r["case"]: r for r in revised}
        merged = [replacements.get(r["case"], r) for r in old_rows]
        before20 = [old_by_case[r["case"]] for r in revised]
        _require(len(merged) == 378 and all(new == old for old, new in zip(old_rows, merged) if old["case"] not in replacements), "unselected 358 comparison rows changed")
        summary = {"run_id": meta.name, "new_cases": 20, "retained_cases": 358, "combined_cases": 378,
                   "before20": _summary(before20), "after20": _summary(revised), "before378": _summary(old_rows), "after378": _summary(merged),
                   "improved_cases20": sum(r["APE_improved"] for r in revised),
                   "unknown_original_early_exit_path_cases": sum(not r["actual_data_dependent_path_known"] for r in revised),
                   "raw_MCPTI_samples_rechecked_this_run": 2000, "historical_37800_sample_alignment_reused": True,
                   "legacy_comparison_run": LEGACY_RUN, "legacy_comparison_sha256": LEGACY_SHA,
                   "prediction_outputs_frozen_before_targets": True, "no_new_measurements": True, "no_target_fitting": True,
                   "causal_attribution_limit": "Structure and fixed independent costs were revised together. This comparison does not isolate their individual effects or certify full-bound predictions as exact original paths."}
        before_by_op = {r["group"]: r for r in _groups(before20, "operator")}
        after_by_op = _groups(revised, "operator")
        op_delta = [{"operator": r["group"], "cases": r["cases"], "before_MAPE_percent": before_by_op[r["group"]]["MAPE_percent"],
                     "after_MAPE_percent": r["MAPE_percent"], "before_APE_le20_count": before_by_op[r["group"]]["APE_le20_count"],
                     "after_APE_le20_count": r["APE_le20_count"]} for r in after_by_op]
        tables = {"per_case20": revised, "merged378": merged, "by_operator20_before_after": op_delta,
                  "by_category378": _groups(merged, "category"), "by_operator378": _groups(merged, "operator")}
        for name, values in tables.items():
            _dump(output / (name + ".json"), values)
            _csv(output / (name + ".csv"), values)
        _dump(output / "summary.json", summary)
        _dump(output / "comparison_index.json", {"run_id": meta.name, "case_comparison_freezes": per_case_freezes,
              "cases": [{"case": r["case"], "comparison": str((exp / next(x["row"]["archive"] for x in admitted if x["row"]["case"] == r["case"]) / "comparison/comparison.json").relative_to(exp))} for r in revised],
              "merged_comparison": str((output / "merged378.json").relative_to(exp)), "unselected358_unchanged": True})
        _dump(output / "artifact_locations.json", {"legacy_sources": {str((legacy / n).relative_to(root)): str((source_dir / (n.removesuffix('.json') + '.original.json')).relative_to(output))
              for n in ("per_case.json", "input_manifest.json", "comparison_freeze.json", "verification.json")},
              "historical_JSON_paths_preserved": True, "old_full_freeze_copy_scope": "historical anchor retained; not all original378 raw timing sources are duplicated; selected20 raw core timings are local"})
        for item in admitted:
            r, b = item["row"], item["base"]
            for filename, key in (("input_freeze.json", "input_sha256"), ("output_freeze.json", "output_sha256"), ("archive_freeze.json", "archive_sha256")):
                _check(b, filename, r[key])
        for name, expected in original_hashes.items():
            _require(_sha(_inside(root, name)) == expected, "read-only source drift after comparison " + name)
        _dump(output / "source_manifest.json", {"files": original_hashes, "scope": "old comparison inputs and selected20 original MCPTI timing/static alignment evidence; unchanged after comparison"})
        lines = ["# 20项结构修订后的冻结预测比较", "", "所有20项预测输入、输出及独立重放先冻结，随后读取历史MCPTI核心活动P50；本轮无新测量、目标拟合或GPU执行。", "",
                 "|算子|case数|旧MAPE|新MAPE|", "|---|---:|---:|---:|"]
        for r in op_delta:
            lines.append(f"|{r['operator']}|{r['cases']}|{r['before_MAPE_percent']:.6f}%|{r['after_MAPE_percent']:.6f}%|")
        lines += ["", f"20项MAPE：{summary['before20']['MAPE_percent']:.6f}% → {summary['after20']['MAPE_percent']:.6f}%。",
                  f"合并378项MAPE：{summary['before378']['MAPE_percent']:.6f}% → {summary['after378']['MAPE_percent']:.6f}%；其他358条比较记录保持原字典。", "",
                  "结构与固定独立成本政策同时发生变化，误差变化不能全部归因于结构。argmax/argmin为明确的full-bound搜索工作模型；原完整输入已授权删除，不能认证原始early-break精确路径。LLVM结构不证明最终ISA、真实延迟或物理成本。", "",
                  "本轮仅复核20×100=2000个核心活动；原37800样本全量对齐作为可信历史结论引用，并未重新执行全量核查。"]
        (output / "REPORT.md").write_text("\n".join(lines) + "\n")
        _dump(output / "verification.json", {"status": "PASS", "all20_frozen_before_target_read": True, "new20_original_alignment_fields": len(ALIGNMENT) * 20,
              "native_MCPTI_core_samples_rechecked": 2000, "old_and_new_prediction_freezes_unchanged": True,
              "historical_source_hashes_unchanged": True, "unselected358_comparison_dicts_unchanged": True,
              "independent_Decimal_MAPE": "PASS", "new_measurement_or_target_fit": False})
        files = {str(p.relative_to(exp)): _sha(p) for p in sorted(output.rglob("*")) if p.is_file()}
        files.update({x["path"]: x["sha256"] for x in per_case_freezes})
        _dump(output / "comparison_freeze.json", {"schema": "reduction-v2.comparison-freeze.v1", "files": files,
              "file_scope": "relative to experiment root", "case_comparison_freezes": per_case_freezes,
              "legacy_comparison_sha256": LEGACY_SHA, "prediction_outputs_frozen_before_targets": True,
              "scope": "derived post-freeze comparison and local selected timing evidence; no old freeze resigned"})
        return {"status": "PASS", "run_id": meta.name, "cases": 20, "combined_cases": 378,
                "summary": summary, "comparison_report": str((output / "REPORT.md").relative_to(exp)),
                "comparison_freeze": str((output / "comparison_freeze.json").relative_to(exp)),
                "comparison_sha256": _sha(output / "comparison_freeze.json"), "case_comparison_freezes": per_case_freezes}
    except BaseException as error:
        _dump(output / "failure.json", {"status": "FAILED", "type": type(error).__name__, "reason": str(error),
              "traceback": traceback.format_exc(), "comparison_success_reused": False, "old_science_mutated": False})
        raise
