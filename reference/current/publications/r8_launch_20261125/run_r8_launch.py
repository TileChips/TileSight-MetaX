#!/usr/bin/env python3
"""Replay the collaborator's R8 list with the published TileSight launch option."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

RUN = Path(__file__).resolve().parent
PROJECT = RUN.parents[1]
ROOT = PROJECT / "run/150Test_TS_predict_20261030"
INDEX = ROOT / "current_prediction_index.json"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    return sha(path.read_bytes())


def load(path):
    return json.loads(path.read_bytes())


def dump(path, value):
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        out.write("\n")


def archive_bytes(path, data):
    if path.exists():
        assert path.read_bytes() == data, path
        return
    with path.open("xb") as stream:
        stream.write(data)


def close(a, b, tolerance=1e-9):
    return math.isclose(a, b, rel_tol=0.0, abs_tol=tolerance)


def read_workbook(path):
    with ZipFile(path) as book:
        assert book.testzip() is None
        sheet = ET.fromstring(book.read("xl/worksheets/sheet1.xml"))
        strings = []
        if "xl/sharedStrings.xml" in book.namelist():
            strings = ["".join(t.text or "" for t in s.iter(NS + "t"))
                       for s in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        rows = []
        for row in sheet.find(NS + "sheetData"):
            values = {}
            for cell in row:
                key = re.match("[A-Z]+", cell.get("r")).group()
                value = cell.findtext(NS + "v")
                if cell.get("t") == "s":
                    value = strings[int(value)]
                if cell.get("t") == "inlineStr":
                    value = "".join(t.text or "" for t in cell.iter(NS + "t"))
                values[key] = value
            rows.append(values)
    assert [rows[0][k] for k in "AHIKM"] == [
        "case", "实测核心P50 (µs)", "预测核心耗时 (µs)", "绝对百分比误差 APE", "校准方法"]
    assert len(rows) == 51 and len({r["A"] for r in rows[1:]}) == 50
    assert all(r["M"] == "R8" for r in rows[1:])
    assert Counter(r["B"].split(" / ")[0] for r in rows[1:]) == {
        "Elementwise": 16, "Reduction": 34}
    return rows[1:]


def workbook_binding(text):
    threads = int(re.search(r"threads=(\d+)", text)[1])
    grid, block = re.search(r"grid=\(([^)]+)\); block=\(([^)]+)\)", text).groups()
    npt_field = re.search(r"num_per_thread=(\d+|未设置)", text)[1]
    npt = None if npt_field == "未设置" else int(npt_field)
    return threads, tuple(map(int, grid.split(","))), tuple(map(int, block.split(","))), npt


def prepare(workbook, probe_package):
    original_index = INDEX.read_bytes()
    index_sha = sha(original_index)
    entries = {e["case"]: e for e in json.loads(original_index)["cases"]}
    assert len(entries) == 378
    with ZipFile(probe_package) as package:
        data = package.read("r8_constant.json")
        checksum = next(line.split()[0] for line in package.read("SHA256SUMS.txt").decode().splitlines()
                        if line.split()[-1].removeprefix("./") == "r8_constant.json")
        assert sha(data) == checksum
    probe = json.loads(data)
    delta_s = probe["constant_us"] * 1e-6
    assert probe["constant_us"] == probe["probe_p50_us"] - probe["modeled_write_service_us"]
    archive_bytes(RUN / "r8_constant.json", data)
    archive_bytes(RUN / "source_workbook.xlsx", workbook.read_bytes())
    rows = read_workbook(RUN / "source_workbook.xlsx")
    payloads = []
    for row in rows:
        case = row["A"]
        item = entries[case]
        current = (ROOT / item["current_package"]).resolve(strict=True)
        assert current.is_relative_to(ROOT) and current.name == "prediction_current"
        assert item["measurement_baseline_id"] == probe["baseline"]
        assert item["measurement_scope"] == "configured core kernel device activity P50"
        assert file_sha(current / "input_freeze.json") == item["input_freeze_sha256"], case
        freeze = load(current / "input_freeze.json")
        for rel, checksum in freeze["files"].items():
            path = (current / rel).resolve(strict=True)
            assert path.is_relative_to(current) and file_sha(path) == checksum, (case, rel)
        assert file_sha(current / "output_freeze.json") == item["output_freeze_sha256"], case
        assert file_sha(current / "prediction.json") == item["prediction_sha256"], case
        old_prediction = load(current / "prediction.json")
        assert old_prediction["case"] == case
        actual_path = current / "static_evidence/evidence/actual_configuration.json"
        actual = load(actual_path)
        threads, grid, block, npt = workbook_binding(row["F"])
        assert (threads, grid, block, npt) == workbook_binding(row["G"]), case
        resources = actual["resources"]
        assert tuple(resources[f"grid_{k}"] for k in "xyz") == grid, case
        assert tuple(resources[f"block_{k}"] for k in "xyz") == block, case
        assert math.prod(block) == threads == actual["threads"] and npt == actual["num_per_thread"], case
        measure = current / "measurement_current"
        assert file_sha(measure / "measurement_freeze.json") == item["measurement_freeze_sha256"], case
        mfreeze = load(measure / "measurement_freeze.json")
        assert file_sha(measure / "measurement.json") == mfreeze["measurement_sha256"]
        assert file_sha(measure / "configuration_alignment.json") == mfreeze["configuration_alignment_sha256"]
        alignment = load(measure / "configuration_alignment.json")
        assert alignment["status"] == "pass" and alignment["case"] == case
        assert alignment["local_actual_configuration_sha256"] == file_sha(actual_path)
        m = load(measure / "measurement.json")
        p50, old_us, old_ape = float(row["H"]), float(row["I"]), 100 * float(row["K"])
        assert case == m["case"] and p50 == m["core_kernel_P50_us"] == item["measurement_core_P50_us"]
        baseline = old_prediction["kernel_body_us"]
        assert baseline == item["prediction_us"] and close(old_us, baseline + probe["constant_us"])
        assert close(old_ape, 100 * abs(old_us - p50) / p50)
        config = load(current / "configuration.json")
        for field in ("options", "options_canonical"):
            assert config[field]["kernel_launch_s"] == config[field]["host_dispatch_s"] == 0
            config[field]["kernel_launch_s"] = delta_s
        code = {name.removeprefix("code/ts/"): h for name, h in freeze["files"].items()
                if name.startswith("code/ts/")}
        assert code and "tilesight/__init__.py" in code
        code_id = sha(json.dumps(code, sort_keys=True).encode())[:16]
        dest = current.parent / "runs" / RUN.name
        assert not dest.exists(), dest
        record = {
            "case": case, "family": row["B"].split(" / ")[0], "destination": str(dest),
            "published_package": str(current), "published_input_freeze_sha256": item["input_freeze_sha256"],
            "core_launch": old_prediction["core_launch"], "baseline_us": baseline,
            "collaborator_r8_us": old_us, "collaborator_ape_percent": old_ape,
            "p50_us": p50, "measurement_baseline_id": m["baseline_id"],
            "backend": m["backend"], "reported_samples": m["samples_reported"],
            "raw_samples_local": m["raw_samples_local"],
            "explicit_planned_config_verified": actual["explicit_planned_config_verified"],
            "configuration_changed_from_plan": actual["configuration_changed_from_plan"],
            "grid": grid, "block": block, "threads": threads, "num_per_thread": npt,
            "code_id": code_id, "kernel_launch_s": delta_s,
        }
        payloads.append((current, measure, actual_path, config, code, dest, record))

    for current, measure, actual, config, code, dest, record in payloads:
        code_dir = RUN / "frozen_ts" / record["code_id"]
        if not code_dir.exists():
            for rel, checksum in code.items():
                path = code_dir / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(current / "code/ts" / rel, path)
                assert file_sha(path) == checksum
            dump(code_dir / "SOURCE_FILES.json", code)
        else:
            assert load(code_dir / "SOURCE_FILES.json") == code
        dest.mkdir(parents=True)
        bindings = {
            "baseline_configuration.json": current / "configuration.json",
            "baseline_analysis_result.json": current / "analysis_result.json",
            "published_input_freeze.json": current / "input_freeze.json",
            "program.py": current / "program.py",
            "program_snapshot.json": current / "program_snapshot.json",
            "program_audit.json": current / "program_audit.json",
            "configuration_reader.py": current / "bandwidth_cpu_worker.py",
            "actual_configuration.json": actual,
            "measurement_evidence/measurement.json": measure / "measurement.json",
            "measurement_evidence/measurement_freeze.json": measure / "measurement_freeze.json",
            "measurement_evidence/configuration_alignment.json": measure / "configuration_alignment.json",
        }
        for rel, source in bindings.items():
            dst = dest / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dst)
        dump(dest / "configuration.json", config)
        # Prediction freeze omits target P50. It is consumed by the offline comparison only.
        dump(dest / "launch_binding.json", {key: record[key] for key in
             ("case", "core_launch", "grid", "block", "threads", "code_id", "kernel_launch_s")})
        names = [rel for rel in bindings if not rel.startswith("measurement_evidence/")]
        names.extend(("configuration.json", "launch_binding.json"))
        dump(dest / "input_freeze.json", {
            "case": record["case"], "files": {rel: file_sha(dest / rel) for rel in names},
            "r8_constant_sha256": sha(data), "source_manifest_sha256": file_sha(code_dir / "SOURCE_FILES.json"),
        })
        dump(dest / "artifact_locations.json", {
            "inputs": {k: {"published_path": str(v), "sha256": file_sha(dest / k)} for k, v in bindings.items()},
            "model_source": str(code_dir), "published_static_evidence": str(current / "static_evidence"),
            "measurement_baseline_id": record["measurement_baseline_id"],
        })
    assert INDEX.read_bytes() == original_index
    dump(RUN / "AUDIT50.json", {
        "index_sha256": index_sha, "workbook_sha256": file_sha(RUN / "source_workbook.xlsx"),
        "probe_package_sha256": file_sha(probe_package), "probe": probe,
        "cases": [item[-1] for item in payloads],
    })
    print("Prepared", len(payloads), "case runs")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(case_run, stage):
    freeze = load(case_run / "input_freeze.json")
    for rel, checksum in freeze["files"].items():
        assert file_sha(case_run / rel) == checksum, rel
    b = load(case_run / "launch_binding.json")
    ts = RUN / "frozen_ts" / b["code_id"]
    assert file_sha(ts / "SOURCE_FILES.json") == freeze["source_manifest_sha256"]
    for rel, checksum in load(ts / "SOURCE_FILES.json").items():
        assert file_sha(ts / rel) == checksum, rel
    assert file_sha(RUN / "r8_constant.json") == freeze["r8_constant_sha256"]
    assert b["kernel_launch_s"] == load(RUN / "r8_constant.json")["constant_us"] * 1e-6
    reader = load_module(case_run / "configuration_reader.py", "frozen_configuration_reader")
    sys.meta_path.insert(0, reader.CPUOnlyImports())
    sys.path.insert(0, str(ts))
    import tilesight
    from tilesight import analyze, program_to_snapshot
    from tilesight.modeling.program import perfetto_trace

    assert Path(tilesight.__file__).resolve().is_relative_to(ts)
    profile = load_module(ts / "tools/c500_profile.py", "frozen_c500_profile")
    arch, provenance = profile.load_c500()
    program = load_module(case_run / "program.py", "frozen_case_program").build_program()
    canonical = reader.canonical
    assert canonical(program_to_snapshot(program)) == canonical(load(case_run / "program_snapshot.json"))
    launch, = program.launches
    # Static exports preserve bx/by/bz even when TS reports a flattened grid.
    axes = {axis.name: axis.extent for axis in launch.work_axes}
    geometry = (tuple(axes["b" + dim] for dim in "xyz")
                if launch.grid is None and {"bx", "by", "bz"} <= axes.keys()
                else launch.physical_grid)
    assert launch.name == b["core_launch"] and geometry == tuple(b["grid"]), (b["case"], geometry)
    assert launch.threads == b["threads"] == math.prod(b["block"])
    base_options, base_context = reader.configuration(load(case_run / "baseline_configuration.json"), arch)
    options, context = reader.configuration(load(case_run / "configuration.json"), arch)
    assert base_options.kernel_launch_s == base_options.host_dispatch_s == 0.0
    assert options == replace(base_options, kernel_launch_s=b["kernel_launch_s"])
    assert asdict(context) == asdict(base_context)
    control = analyze(program, arch, options=base_options, context=base_context).to_snapshot()
    assert canonical(control) == canonical(load(case_run / "baseline_analysis_result.json")), b["case"]
    result = analyze(program, arch, options=options, context=context)
    snap = result.to_snapshot()
    assert list(result.launches) == [b["core_launch"]]
    value = result.launches[b["core_launch"]]
    old = dict(control["launches"])[b["core_launch"]]
    assert value.kernel_body_s == old["kernel_body_s"], (b["case"], value.kernel_body_s, old["kernel_body_s"])
    assert value.launch_overhead_s == b["kernel_launch_s"] and value.host_dispatch_s == 0.0
    assert close(value.total_s - value.kernel_body_s, b["kernel_launch_s"], 1e-18)
    prediction = {
        "case": b["case"], "core_launch": b["core_launch"], "prediction_field": "core_launch.total_s",
        "prediction_us": value.total_s * 1e6, "kernel_body_us": value.kernel_body_s * 1e6,
        "launch_overhead_us": value.launch_overhead_s * 1e6, "host_dispatch_us": 0.0,
        "prediction_uses_measured_latency": False,
    }
    target = case_run / stage
    target.mkdir()
    for name, data in (("analysis_result.json", snap), ("prediction.json", prediction),
                       ("perfetto.json", perfetto_trace(result))):
        dump(target / name, data)
    dump(target / "execution_receipt.json", {
        "case": b["case"], "control_full_analysis_identical": True,
        "input_freeze_sha256": file_sha(case_run / "input_freeze.json"),
        "tilesight_import": tilesight.__file__, "architecture": provenance,
        "cpu_only": True, "stage": stage,
    })
    print(f'{stage} {b["case"]} {prediction["prediction_us"]:.9f} us')


def batch():
    cases = load(RUN / "AUDIT50.json")["cases"]
    def run(record):
        folder = Path(record["destination"])
        for stage in ("cpu", "replay"):
            if (folder / stage / "execution_receipt.json").is_file():
                continue
            cmd = [sys.executable, "-IB", str(Path(__file__)), "evaluate", str(folder), stage]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f'{record["case"]} {stage}\n{r.stdout}{r.stderr}')
            print(r.stdout.strip(), flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(run, cases))


def stats(ape):
    return {"cases": len(ape), "MAPE_percent": statistics.mean(ape),
            "geomean_APE_percent": statistics.geometric_mean(ape) if all(ape) else 0.0,
            "median_APE_percent": statistics.median(ape)}


def collect():
    audit = load(RUN / "AUDIT50.json")
    assert file_sha(INDEX) == audit["index_sha256"], "published baseline changed during replay"
    rows = []
    for rec in audit["cases"]:
        folder = Path(rec["destination"])
        primary, replay = folder / "cpu", folder / "replay"
        output_names = ("analysis_result.json", "prediction.json", "perfetto.json")
        for name in output_names:
            assert file_sha(primary / name) == file_sha(replay / name), (rec["case"], name)
        prediction = load(primary / "prediction.json")
        delta = prediction["prediction_us"] - rec["collaborator_r8_us"]
        ape = 100 * abs(prediction["prediction_us"] - rec["p50_us"]) / rec["p50_us"]
        assert close(delta, 0.0) and close(ape, rec["collaborator_ape_percent"])
        row = {key: rec[key] for key in ("case", "family", "core_launch", "p50_us", "baseline_us",
                                        "collaborator_r8_us", "collaborator_ape_percent",
                                        "explicit_planned_config_verified", "configuration_changed_from_plan")}
        row.update(prediction_us=prediction["prediction_us"], kernel_body_us=prediction["kernel_body_us"],
                   launch_overhead_us=prediction["launch_overhead_us"], APE_percent=ape,
                   difference_us=delta, APE_difference_pp=ape - rec["collaborator_ape_percent"],
                   candidate_path=str(folder))
        rows.append(row)
        base = Path(rec["published_package"])
        assert file_sha(base / "input_freeze.json") == rec["published_input_freeze_sha256"]
        assert file_sha(base / "configuration.json") == file_sha(folder / "baseline_configuration.json")
        assert file_sha(base / "analysis_result.json") == file_sha(folder / "baseline_analysis_result.json")
        dump(folder / "comparison.json", {**row, "measurement_baseline_id": rec["measurement_baseline_id"],
             "measurement_scope": "configured core kernel device activity P50",
             "backend": rec["backend"], "raw_samples_local": rec["raw_samples_local"]})
        (folder / "report.md").write_text(
            f'# {rec["case"]}\n\n'
            f'候选读取核心 launch 的 total_s。核体 {row["kernel_body_us"]:.9f} µs，'
            f'launch 开销 {row["launch_overhead_us"]:.9f} µs，'
            f'实测 P50 {row["p50_us"]:.9f} µs，APE {ape:.6f}%。\n\n'
            f'CPU 与独立重放的 AnalysisResult、预测和 Perfetto 逐字节一致。\n',
            encoding="utf-8")
        names = ["configuration.json", "input_freeze.json", "comparison.json",
                 "measurement_evidence/measurement_freeze.json", "report.md"]
        names.extend(f"{stage}/{name}" for stage in ("cpu", "replay")
                     for name in (*output_names, "execution_receipt.json"))
        dump(folder / "archive_freeze.json", {name: file_sha(folder / name) for name in names})
    with (RUN / "COMPARISON50.csv").open("x", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    published = load(INDEX)["cases"]
    replacements = {r["case"]: r["APE_percent"] for r in rows}
    summary = {
        "candidate_cases": len(rows), "identical_replay_pairs": len(rows) * 3,
        "published_index_sha256": audit["index_sha256"], "launch_delta_us": audit["probe"]["constant_us"],
        "max_prediction_difference_us": max(abs(r["difference_us"]) for r in rows),
        "max_APE_difference_pp": max(abs(r["APE_difference_pp"]) for r in rows),
        "by_family": {},
        "published_378": stats([r["APE_percent"] for r in published]),
        "candidate_378_on_local_baseline": stats([replacements.get(r["case"], r["APE_percent"])
                                                  for r in published]),
    }
    for family in ("Elementwise", "Reduction", "All"):
        selected = [r for r in rows if family == "All" or r["family"] == family]
        summary["by_family"][family] = {
            "candidate": stats([r["APE_percent"] for r in selected]),
            "collaborator": stats([r["collaborator_ape_percent"] for r in selected]),
        }
    dump(RUN / "SUMMARY.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("workbook", type=Path)
    prep.add_argument("probe_package", type=Path)
    cpu = sub.add_parser("evaluate")
    cpu.add_argument("case_run", type=Path)
    cpu.add_argument("stage", choices=("cpu", "replay"))
    sub.add_parser("batch")
    sub.add_parser("collect")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.workbook, args.probe_package)
    elif args.action == "evaluate":
        evaluate(args.case_run, args.stage)
    elif args.action == "batch":
        batch()
    else:
        collect()


if __name__ == "__main__":
    main()
