#!/usr/bin/env python3
"""Publish the verified R8 launch-option candidates with history and hash checks."""
import argparse
import fcntl
import json
from pathlib import Path
import os
import statistics
import sys

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[1]
EXP = ROOT / "run/150Test_TS_predict_20261030"
INDEX = EXP / "current_prediction_index.json"
CANDIDATES = RUN.with_name("ts_c500_r8_launch_20261125_d9ac8a17")
RELEASE = RUN.name.removeprefix("ts_c500_")
VERSION = CANDIDATES.name.removeprefix("ts_c500_")
HISTORY_INDEX = EXP / "history" / ("before_publish_" + RELEASE) / INDEX.name
GLOBAL_REPORT = EXP / "current_prediction_report.md"
SCHEMA = "ts-c500.r8-launch-publication/1"
BASE = ROOT / "run/ts_c500_direction2_publish_20261121_9b622df1/code"
sys.path.insert(0, str(BASE))
from common import check, dump, event, exchange, link, load, move, obj, sha, tree, writers
from preflight import old_verify

SCIENCE = ("analysis_result.json", "prediction.json", "perfetto.json")
INHERITED = (
    "alignment.json", "architecture_provenance.json", "artifact_locations.json", "build_configuration.json",
    "builder_receipt.json", "code", "context_bandwidth.json", "evidence_audit.json", "evidence_manifest.json",
    "execution_fact_to_ir.json", "execution_ir.json", "export_audit.json", "input_selection.original.json",
    "input_sources.json", "local_evidence_selection.json", "measured_budget.json", "measurement_evidence",
    "model_support.json", "node_mapping.json", "origin.json", "parameterization.json", "program_audit.json",
    "projections.json", "retained_scopes.json", "rule_receipt.json", "selection.json", "shared_model_closure.json",
    "source_mapping.json", "stage_receipt.json", "static_evidence", "unknowns.json",
    "billing_view.json", "cache_plan.json", "cache_policy.json", "cache_program_audit.json", "cache_source_audit.json",
    "compiled_contraction_audit.json", "compiled_contraction_contract.json", "ir_change_receipt.json", "native_value_audit.json",
)


def verify_candidates():
    lines = (CANDIDATES / "FILES.sha256").read_text().splitlines()
    for entry in lines:
        digest, filename = entry.split("  ", 1)
        assert sha(ROOT / filename) == digest, filename
    return len(lines)


def measurement(row, pointer):
    assert pointer.resolve(strict=True) == Path(row["measurement_package"]).resolve(strict=True)
    freeze = pointer / "measurement_freeze.json"
    assert sha(freeze) == row["measurement_freeze_sha256"]
    f = load(freeze)
    assert sha(pointer / "measurement.json") == f["measurement_sha256"]
    assert sha(pointer / "configuration_alignment.json") == f["configuration_alignment_sha256"]
    m = load(pointer / "measurement.json")
    assert m["case"] == row["case"] and m["baseline_id"] == row["measurement_baseline_id"]
    assert m["core_kernel_P50_us"] == row["measurement_core_P50_us"]


def audit_routes(original, audit):
    release_cases = {r["case"]: r for r in audit["cases"]}
    assert len(release_cases) == 50
    routes = []
    for row in original["cases"]:
        r = release_cases.get(row["case"])
        if r is None:
            continue
        cur = EXP / row["current_package"]
        folder = cur.parent
        old_registry = EXP / row["version_registry"]
        old_anchor = old_registry.with_suffix("")
        stage = RUN / "staging" / row["case"]
        assert cur.is_dir() and not cur.is_symlink()
        assert old_anchor.resolve(strict=True) == cur
        assert Path(load(old_registry)["physical_location"]).resolve(strict=True) == cur
        old_verify(cur, row["publication_freeze_sha256"])
        measurement(row, cur / "measurement_current")
        src = Path(r["destination"])
        assert src.parent == folder / "runs" and src.name == CANDIDATES.name
        assert str(cur) == r["published_package"] and row["prediction_us"] == r["baseline_us"]
        assert sha(cur / "input_freeze.json") == r["published_input_freeze_sha256"]
        for name in SCIENCE:
            assert sha(src / "cpu" / name) == sha(src / "replay" / name)
        assert sha(cur / "configuration.json") == sha(src / "baseline_configuration.json")
        assert sha(cur / "program_snapshot.json") == sha(src / "program_snapshot.json")
        history = folder / "history" / ("before_publish_" + RELEASE) / cur.name
        fresh = old_anchor.with_name(VERSION)
        assert all(not os.path.lexists(p) for p in (history.parent, fresh, fresh.with_suffix(".json"), stage))
        routes.append(dict(row=row, case=row["case"], audit=r, current=cur, source=src, history=history,
                           old_anchor=old_anchor, old_registry=old_registry, anchor=fresh,
                           registry=fresh.with_suffix(".json"), report=folder / "prediction_report.md", stage=stage))
    assert len(routes) == len(release_cases)
    return routes


def prepare(route, original, original_sha):
    row, cur, hist, source, stage = (route[k] for k in ("row", "current", "history", "source", "stage"))
    stage.mkdir(parents=True)
    overlay = stage / "current"
    overlay.mkdir()
    files, links = {}, {}

    def projected(name, target, checked_from=None):
        target = str(target)
        (overlay / name).symlink_to(target)
        links[name] = target
        resolved = Path(checked_from if checked_from is not None else target)
        if resolved.is_file():
            files[name] = sha(resolved)

    def record(name, obj_):
        dump(overlay / name, obj_)
        files[name] = sha(overlay / name)
        return files[name]

    for name in SCIENCE:
        projected(name, source / "cpu" / name)
    for name in ("configuration.json", "input_freeze.json", "program_snapshot.json", "program.py", "launch_binding.json"):
        projected(name, source / name)
    for name in INHERITED:
        if (cur / name).exists():
            projected(name, hist / name, cur / name)
    projected("frozen_candidate", source)
    projected("measurement_current", row["measurement_package"])
    projected("replay", source / "replay")
    projected("execution_receipt.json", source / "cpu/execution_receipt.json")
    projected("verify_publication.py", Path(__file__).resolve())
    projected("verify_archive.py", Path(__file__).resolve())
    comparison = load(source / "comparison.json")
    pred, ape, p50 = (comparison[k] for k in ("prediction_us", "APE_percent", "p50_us"))
    old_cmp = load(cur / "current_comparison/comparison.json")
    old_cmp.pop("prediction_package_freeze_sha256", None)
    comparison_dir = overlay / "current_comparison"
    comparison_dir.mkdir()
    cmp_source = dict(old_cmp, publication=RELEASE, prediction_us=pred, APE_percent=ape,
                     prediction_field="core_launch.total_s", core_launch=comparison["core_launch"],
                     relative_error_percent=(pred - p50) / p50 * 100,
                     prediction_minus_measurement_us=pred - p50, old_APE_percent=row["APE_percent"],
                     old_measurement_core_P50_us=p50, prediction_unchanged=False,
                     prediction_sha256=files["prediction.json"], prediction_source_index_sha256=original_sha,
                     old_comparison_kept_unchanged=str((hist / "current_comparison").relative_to(EXP)))
    cmp_source.pop("APE_decimal", None)
    cmp_pin = record("current_comparison/comparison.json", cmp_source)
    body = (f'# {row["case"]} 正式 R8 预测\n\n'
            f'核心 Activity P50 {p50:.9f} µs，核心 launch 的 total_s {pred:.9f} µs，APE {ape:.6f}%。\n\n'
            f'核体 {comparison["kernel_body_us"]:.9f} µs，单次 launch 补差 {comparison["launch_overhead_us"]:.9f} µs。\n'
            f'候选和独立重放逐字节一致。原方向 2 档案位于 {hist}。\n')
    for name in ("publication_report.md", "current_comparison/report.md"):
        (overlay / name).write_text(body)
        files[name] = sha(overlay / name)
    (stage / "prediction_report.md").write_text(body)
    cmp_freeze = record("current_comparison/comparison_freeze.json", dict(
        schema="c500.measurement-comparison-freeze/1", baseline_id=row["measurement_baseline_id"],
        measurement_freeze_sha256=row["measurement_freeze_sha256"], prediction_sha256=files["prediction.json"],
        files={"comparison.json": cmp_pin, "report.md": files["current_comparison/report.md"]}))
    for name, target in {"comparison.json": "current_comparison/comparison.json",
                         "comparison_current": "current_comparison", "report.md": "publication_report.md",
                         "measurement_report.md": "current_comparison/report.md"}.items():
        projected(name, target, overlay / target)
    input_sha = files["input_freeze.json"]
    output_sha = record("output_freeze.json", dict(status="frozen", input_freeze_sha256=input_sha,
                                                   files={n: files[n] for n in SCIENCE}))
    record("replay_receipt.json", dict(independent_process=True, replay_equal_pairs=3,
                                       files={n: sha(source / "replay" / n) for n in SCIENCE}))
    archive_sha = record("archive_freeze.json", dict(files={n: files[n] for n in (*SCIENCE, "configuration.json",
                     "input_freeze.json", "output_freeze.json", "program_snapshot.json")},
                     verified_candidate_archive_sha256=sha(source / "archive_freeze.json")))
    for name, value in (("input_freeze.sha256", input_sha), ("archive_freeze.sha256", archive_sha)):
        (overlay / name).write_text(value + "\n")
        files[name] = sha(overlay / name)
    record("dependency_locations.json", dict(case=row["case"], original_run=str(source),
        version_anchor=str(route["anchor"]), version_registry=str(route["registry"]), old_history=str(hist),
        measurement_package=row["measurement_package"], source_archive_sha256=sha(source / "archive_freeze.json"),
        frozen_model_source=str(CANDIDATES / "frozen_ts" / route["audit"]["code_id"])))
    record("publication_report.json", dict(case=row["case"], publication_id=RELEASE, status="published",
         prediction_us=pred, APE_percent=ape, measurement_core_P50_us=p50, prediction_field="core_launch.total_s"))
    record("artifact_manifest.json", dict(case=row["case"], files={n: files[n] for n in (*SCIENCE,
         "program_snapshot.json", "configuration.json", "current_comparison/comparison.json")}))
    manifest = record("publication_manifest.json", dict(case=row["case"], files=files.copy(), links=links))
    package = record("package_freeze.json", dict(schema=SCHEMA, status="frozen", manifest="publication_manifest.json",
        manifest_sha256=manifest, original_archive_freeze_sha256=archive_sha,
        original_input_freeze_sha256=input_sha, original_output_freeze_sha256=output_sha))
    measurement_base = original["measurement_baseline"]
    measured = record("measurement_publication.json", dict(schema="c500.current-measurement-overlay-freeze/1",
        baseline_id=row["measurement_baseline_id"], measurement_freeze_sha256=row["measurement_freeze_sha256"],
        comparison_freeze_sha256=cmp_freeze, prediction_sha256=files["prediction.json"],
        prediction_package_freeze_sha256=package, measurement_index_sha256=measurement_base["index_sha256"],
        baseline_freeze_sha256=measurement_base["baseline_freeze_sha256"], prediction_changed=True,
        prediction_source_publication=RELEASE, source_prediction_index_sha256=original_sha))
    published = record("publication_freeze.json", dict(schema=SCHEMA, status="frozen", manifest_sha256=manifest,
        package_freeze_sha256=package, measurement_publication_sha256=measured))
    registry = load(route["old_registry"])
    dump(stage / "old_registry.json", dict(registry, physical_location=str(hist), relocation_publication=RELEASE,
        previous_registry_original_object=str(hist.parent / "previous_routing" / route["old_registry"].name)))
    dump(stage / "new_registry.json", dict(schema="ts-c500.version-location/2", case=row["case"], version=VERSION,
        physical_location=str(cur), publication_id=RELEASE, original_archive_freeze_sha256=archive_sha))
    return dict(row, history=str(hist.relative_to(EXP)),
        history_previous_versions=list(dict.fromkeys(row.get("history_previous_versions", []) + [row["history"]])),
        original_run=str(source.relative_to(EXP)), run_id=VERSION, version_registry=str(route["registry"].relative_to(EXP)),
        prediction_us=pred, APE_percent=ape, prediction_field="core_launch.total_s", core_launch=comparison["core_launch"],
        kernel_launch_s=route["audit"]["kernel_launch_s"], host_dispatch_s=0.0,
        numeric_cost_calibration="independent_microbenchmark_context_override_and_r8_launch",
        scope=row["scope"] + " | R8 launch correction once per measured core launch",
        prediction_sha256=files["prediction.json"], prediction_source_index_sha256=original_sha,
        archive_sha256=archive_sha, input_freeze_sha256=input_sha, output_freeze_sha256=output_sha,
        comparison_freeze_sha256=cmp_freeze, publication_freeze_sha256=published, package_freeze_sha256=package,
        package_freeze_schema=SCHEMA, measurement_publication_freeze_sha256=measured,
        previous_comparison=dict(prediction_us=row["prediction_us"], APE_percent=row["APE_percent"],
            measurement_core_P50_us=p50, comparison_package=str((hist / "current_comparison").relative_to(EXP)),
            comparison_freeze_sha256=row["comparison_freeze_sha256"]))


def verify(base, pin):
    base = Path(base).resolve(strict=True)
    assert sha(base / "publication_freeze.json") == pin
    freeze = load(base / "publication_freeze.json")
    for name, field in (("publication_manifest", "manifest_sha256"), ("package_freeze", "package_freeze_sha256"),
                        ("measurement_publication", "measurement_publication_sha256")):
        assert sha(base / (name + ".json")) == freeze[field]
    manifest = load(base / "publication_manifest.json")
    for name, digest in manifest["files"].items():
        assert sha(base / name) == digest, (base, name)
    for rel, target in manifest["links"].items():
        assert os.readlink(base / rel) == target and (base / rel).exists(), (base, rel)
    registry = load(load(base / "dependency_locations.json")["version_registry"])
    assert Path(registry["physical_location"]).resolve(strict=True) == base
    assert registry["original_archive_freeze_sha256"] == sha(base / "archive_freeze.json")
    pred = load(base / "prediction.json")
    compare = load(base / "current_comparison/comparison.json")
    conf = load(base / "configuration.json")["options"]
    name, launch = next(iter(load(base / "analysis_result.json")["launches"]))
    assert name == pred["core_launch"] == compare["core_launch"]
    assert launch["launch_overhead_s"] == conf["kernel_launch_s"] and launch["host_dispatch_s"] == conf["host_dispatch_s"] == 0
    assert launch["kernel_body_s"] + launch["launch_overhead_s"] == launch["total_s"]
    assert launch["total_s"] * 1e6 == pred["prediction_us"] == compare["prediction_us"]
    for name in SCIENCE:
        assert sha(base / name) == sha(base / "replay" / name)
    return {"status": "pass", "case": manifest["case"], "replay_pairs": 3, "prediction_us": pred["prediction_us"]}


def summary_for(rows, changed):
    apes = sorted(row["APE_percent"] for row in rows)
    for row in rows:
        assert abs(row["APE_percent"] - 100 * abs(row["prediction_us"] / row["measurement_core_P50_us"] - 1)) < 1e-9

    def pct(p):
        offset = p * (len(apes) - 1)
        i = int(offset)
        return apes[i] + (apes[i + 1] - apes[i]) * (offset - i)

    def family(lo, hi):
        return statistics.mean(r["APE_percent"] for r in rows if lo <= int(r["operator"].split("_")[0]) <= hi)

    affected = [row["APE_percent"] for row in changed.values()]
    return dict(MAPE_percent=statistics.mean(apes), geomean_APE_percent=statistics.geometric_mean(apes),
                median_APE_percent=pct(.5), p25_APE_percent=pct(.25), p75_APE_percent=pct(.75),
                p90_APE_percent=pct(.90), p95_APE_percent=pct(.95),
                APE_le20_count=sum(a <= 20 for a in apes), APE_gt50_count=sum(a > 50 for a in apes),
                APE_gt100_count=sum(a > 100 for a in apes),
                overprediction_count=sum(r["prediction_us"] > r["measurement_core_P50_us"] for r in rows),
                Elementwise192_MAPE_percent=family(1, 60), Reduction80_MAPE_percent=family(61, 84),
                r8_launch_cases=len(changed), R8_50_MAPE_percent=statistics.mean(affected),
                R8_50_geomean_APE_percent=statistics.geometric_mean(affected))


def publish():
    with (EXP / ".current_publication.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        audit = load(CANDIDATES / "AUDIT50.json")
        old_sha = audit["index_sha256"]
        assert sha(INDEX) == old_sha and not HISTORY_INDEX.parent.exists()
        source_files = verify_candidates()
        original = load(INDEX)
        routes = audit_routes(original, audit)
        assert not writers([INDEX, GLOBAL_REPORT] + [r[k] for r in routes for k in ("current", "source", "old_registry")])
        inventory = {r["case"]: tree(r["current"]) for r in routes}
        previous_index = obj(INDEX)
        changed = {r["case"]: prepare(r, original, old_sha) for r in routes}
        rows = [changed.get(r["case"], r) for r in original["cases"]]
        stats = summary_for(rows, changed)
        updated = dict(original, cases=rows, publish_id=RELEASE, prediction_publish_id=RELEASE,
                       run_id=original["run_id"] + "_r8_launch50", prediction_changed_cases=sorted(changed),
                       previous_global_index_sha256=old_sha, previous_global_index_history=str(HISTORY_INDEX),
                       migration_map=str(RUN / "MIGRATION_MAP.json"),
                       comparison_summary={**original["comparison_summary"], **stats},
                       r8_launch_publication=dict(cases=sorted(changed), source=str(CANDIDATES),
                           prediction_field="core_launch.total_s", kernel_launch_s=audit["probe"]["constant_us"] * 1e-6,
                           host_dispatch_s=0.0))
        assert sum(before != after for before, after in zip(original["cases"], rows, strict=True)) == 50
        dump(RUN / "staging" / INDEX.name, updated)
        dump(RUN / "MIGRATION_MAP.json", {"publication_id": RELEASE, "old_index": str(HISTORY_INDEX), "cases": [
            {key: str(r[key]) for key in ("case", "current", "source", "history", "anchor", "registry")} for r in routes]})
        dump(RUN / "CONTINUATION_INPUTS378.json", dict(index=str(INDEX), publication_id=RELEASE, cases=[
            dict(case=r["case"], current_package=str(EXP/r["current_package"]), version_registry=r.get("version_registry"),
                 model_revision=r["model_revision"], prediction_field=r.get("prediction_field", "core_launch.kernel_body_s"),
                 selection=str(EXP/r["current_package"]/"local_evidence_selection.json"),
                 artifact_locations=str(EXP/r["current_package"]/"artifact_locations.json")) for r in rows]))
        report = RUN / "PREDICTIONS378.md"
        report.write_text('# 当前 378 项正式预测\n\n'
             f'R8 的 50 项使用核心 launch 的 total_s。全量 MAPE {stats["MAPE_percent"]:.6f}%，'
             f'几何平均 APE {stats["geomean_APE_percent"]:.6f}%。\n\n'
             '| Case | 预测 µs | 正式 P50 µs | APE % |\n|---|---:|---:|---:|\n' +
             ''.join(f'| [{r["case"]}]({EXP/r["current_package"]}) | {r["prediction_us"]:.6f} | '
                     f'{r["measurement_core_P50_us"]:.6f} | {r["APE_percent"]:.6f} |\n' for r in rows))
        reverted = RUN / "staging/reverted_links"
        reverted.mkdir()
        undo = []
        with (RUN / "PUBLISH_JOURNAL.jsonl").open("x") as journal:
            def rename(a, b):
                move(journal, a, b, RELEASE)
                undo.append((move, b, a))

            def symlink(a, target):
                link(journal, a, target)
                undo.append((move, a, reverted / str(len(undo))))

            def swap(a, b):
                exchange(journal, a, b, RELEASE)
                undo.append((exchange, a, b))

            try:
                proof_count = old_objects = 0
                for r in routes:
                    history, cur, stage = r["history"], r["current"], r["stage"]
                    routing = history.parent / "previous_routing"
                    routing.mkdir(parents=True)
                    for key in ("old_anchor", "old_registry", "report"):
                        rename(r[key], routing / r[key].name)
                    rename(cur, history)
                    symlink(r["old_anchor"], history)
                    rename(stage / "old_registry.json", r["old_registry"])
                    rename(stage / "current", cur)
                    symlink(r["anchor"], cur)
                    rename(stage / "new_registry.json", r["registry"])
                    rename(stage / "prediction_report.md", r["report"])
                    old_objects += check(history, inventory[r["case"]])
                    old_verify(history, r["row"]["publication_freeze_sha256"])
                    proof_count += verify(cur, changed[r["case"]]["publication_freeze_sha256"])["replay_pairs"]
                assert proof_count == 150 and sha(INDEX) == old_sha
                for r in rows:
                    cur = EXP / r["current_package"]
                    measurement(r, cur / "measurement_current")
                    if r["case"] in changed:
                        assert sha(cur / "prediction.json") == r["prediction_sha256"]
                assert verify_candidates() == source_files
                HISTORY_INDEX.parent.mkdir()
                rename(GLOBAL_REPORT, HISTORY_INDEX.parent / "previous_current_prediction_report.md")
                symlink(GLOBAL_REPORT, report)
                staged_index = RUN / "staging" / INDEX.name
                swap(staged_index, INDEX)
                rename(staged_index, HISTORY_INDEX)
                assert obj(HISTORY_INDEX) == previous_index and load(INDEX) == updated
                receipt = dict(status="committed", cases=50, unchanged_rows=328, measurement_bindings=378,
                               old_objects_preserved=old_objects, replay_pairs=proof_count, candidate_files=source_files,
                               old_index_sha256=old_sha, new_index_sha256=sha(INDEX), comparison_summary=stats,
                               source_publish=original["publish_id"])
                dump(RUN / "PUBLISH_COMMIT.json", receipt)
                event(journal, dict(state="committed", index_sha256=receipt["new_index_sha256"]))
            except BaseException:
                for op, a, b in reversed(undo):
                    op(journal, a, b, "rollback")
                assert sha(INDEX) == old_sha
                event(journal, dict(state="rolled_back"))
                raise
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--publication-freeze-sha256")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.publish:
        publish()
    else:
        print(json.dumps(verify(args.base, args.publication_freeze_sha256), ensure_ascii=False))
