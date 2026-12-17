#!/usr/bin/env python3
"""Use only one case's frozen model closure for the independent measured-read-budget experiment."""

import argparse
from dataclasses import asdict
import hashlib
import importlib.abc
import importlib.util
import json
import math
import os
from pathlib import Path
import sys

PROJECT = Path("/data/c500/c500_learning")
VENVS = PROJECT / ".venvs/c500-20261025"
LEVELS = ("ddr", "l2")


def read(path):
    return json.loads(path.read_bytes())


def canonical(value):
    normalized = json.loads(json.dumps(value, allow_nan=False))
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CPUOnlyImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] in {"torch", "tileops", "tilelang", "tvm", "tvm_ffi"}:
            raise ImportError(f"CPU evaluation does not import {fullname}")


def isolate(base, output):
    sys.meta_path.insert(0, CPUOnlyImports())

    def audit(event, values):
        if event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"}:
            raise PermissionError("CPU evaluation runs in a single process")
        if event == "open" and values and isinstance(values[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(values[0])).resolve()
            if path.is_relative_to(PROJECT) and not any(
                path.is_relative_to(root) for root in (base, output, VENVS)
            ):
                raise PermissionError(f"worktree data outside the frozen closure: {path}")
            if path.is_relative_to(base / "measurement_evidence"):
                raise PermissionError("measurement evidence is read only by offline comparison")
            if (path.is_relative_to(base) and not path.is_relative_to(output)
                    and values[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT)):
                raise PermissionError(f"frozen bundle is read-only during evaluation: {path}")
        if event == "ctypes.dlopen" and values and values[0] and "/run/" in str(values[0]):
            raise PermissionError("archived GPU binaries are outside CPU evaluation")

    sys.addaudithook(audit)


def configuration(data, arch):
    from tilesight.modeling.program.options import Context, LatencyEntry, LatencyTable, Options, TrafficAssumption
    from tilesight.modeling.program.traffic import Traffic

    option_fields = dict(data["options"])
    option_defaults = Options()
    option_fields["search_config"] = type(option_defaults.search_config)(**option_fields["search_config"])
    option_fields["throughput_fallback"] = type(option_defaults.throughput_fallback)(
        **option_fields["throughput_fallback"]
    )
    options = Options(**option_fields)
    context_fields = dict(data["context"])
    context_fields["latency_table"] = LatencyTable(
        tuple(LatencyEntry(**entry) for entry in data["context"]["latency_table"]["entries"])
    )
    context_fields["traffic_assumptions"] = tuple(
        (name, TrafficAssumption(**{**value, "traffic": Traffic(**value["traffic"])}))
        for name, value in data["context"]["traffic_assumptions"]
    )
    context = Context(**context_fields)
    reconstructed = {
        "options": asdict(options), "context": asdict(context),
        "options_canonical": options.canonical(), "context_canonical": context.canonical(),
        "architecture": vars(arch),
    }
    assert canonical(reconstructed) == canonical(data), "typed configuration differs from the published snapshot"
    return options, context


def check_inputs(base, expected):
    assert sha(base / "input_freeze.json") == expected
    freeze = read(base / "input_freeze.json")
    for relative, digest in freeze["files"].items():
        path = (base / relative).resolve(strict=True)
        assert path.is_relative_to(base) and sha(path) == digest, relative
    return freeze


def check_services(baseline, candidate, old_util, new_util):
    assert baseline.get("cache") == candidate.get("cache"), "cache projection changed"
    old_ops = dict(baseline["ops"])
    new_ops = dict(candidate["ops"])
    assert old_ops.keys() == new_ops.keys()
    counts = {"ddr": 0, "l2": 0, "other": 0}
    for name, old in old_ops.items():
        new = new_ops[name]
        for field in ("count", "executed_bytes", "executed_flops", "kind", "traffic_total"):
            assert old[field] == new[field], (name, field)
        assert len(old["cost_groups"]) == len(new["cost_groups"])
        for a, b in zip(old["cost_groups"], new["cost_groups"]):
            assert a["count"] == b["count"] and a["traffic_per_execution"] == b["traffic_per_execution"]
            original = dict(a["service_s"])
            revised = dict(b["service_s"])
            assert original.keys() == revised.keys()
            for level, value in original.items():
                scale = old_util[level] / new_util[level] if level in LEVELS else 1.0
                assert math.isclose(revised[level], value * scale, rel_tol=1e-12, abs_tol=1e-18), (name, level)
                counts[level if level in LEVELS else "other"] += 1
    return counts


def run(base, output, expected, replay):
    freeze = check_inputs(base, expected)
    sys.path.insert(0, str(base / "code/ts"))
    isolate(base, output)
    import tilesight
    from tilesight import analyze, program_to_snapshot
    from tilesight.modeling.program import perfetto_trace

    exported = load_module(base / "program.py", "frozen_case_program")
    program = exported.build_program()
    assert canonical(program_to_snapshot(program)) == canonical(read(base / "program_snapshot.json"))
    profile = load_module(base / "code/ts/tools/c500_profile.py", "frozen_c500_profile")
    arch, provenance = profile.load_c500()
    ratio = read(base / "measured_budget.json")
    assert arch.sm_count == ratio["total_AP"] == 104
    old_config = read(base / "published_configuration.original.json")
    new_config = read(base / "configuration.json")
    old_options, old_context = configuration(old_config, arch)
    options, context = configuration(new_config, arch)
    assert options == old_options
    assert dict(context.max_util) == {
        k: ratio["util"][k] if k in LEVELS else v
        for k, v in old_context.max_util
    }
    assert asdict(context) == {**asdict(old_context), "max_util": context.max_util}
    for level in LEVELS:
        assert getattr(arch, f"{level}_bandwidth") == ratio["architecture_budget_Bps"][level]
        assert ratio["util"][level] == min(1.0, ratio["total_budget_Bps"][level] / getattr(arch, f"{level}_bandwidth"))
    if not replay:
        baseline = analyze(program, arch, options=old_options, context=old_context).to_snapshot()
        baseline_sha = hashlib.sha256(canonical(baseline)).hexdigest()
        if baseline_sha != freeze["published_analysis_canonical_sha256"]:
            write(output / "control_analysis_result.json", baseline)
            raise ValueError("control analyze differs from the published AnalysisResult")
    result = analyze(program, arch, options=options, context=context)
    candidate = result.to_snapshot()
    launch, launch_result = next(iter(result.launches.items()))
    assert len(result.launches) == 1 and launch == ratio["core_launch"]
    launch_data = dict(candidate["launches"])[launch]
    assert launch_data["active_sms"] == ratio["active_AP"]
    assert launch_data["residency"] == ratio["residency"]
    proof = None if replay else check_services(baseline, candidate, dict(old_context.max_util), dict(context.max_util))

    predict_us = launch_result.kernel_body_s * 1e6
    assert math.isfinite(predict_us) and predict_us > 0
    prediction = {
        "schema": "ts-c500.measured-read-budget.prediction/1", "case": freeze["case"], "core_launch": launch,
        "kernel_body_us": predict_us, "experiment": "active_AP_threads_peak_read_budget",
        "prediction_uses_measured_latency": False,
    }
    for path, value in {
        "analysis_result.json": candidate,
        "prediction.json": prediction,
        "perfetto.json": perfetto_trace(result),
    }.items():
        write(output / path, value)
    imported = sorted({
        str(Path(module.__file__).resolve().relative_to(base / "code/ts"))
        for name, module in sys.modules.items()
        if (name == "tilesight" or name.startswith("tilesight.")) and getattr(module, "__file__", None)
    })
    assert imported and Path(tilesight.__file__).resolve().is_relative_to(base / "code/ts")
    write(output / "execution_receipt.json", {
        "case": freeze["case"], "input_sha256": expected, "replay": replay,
        "control_full_analysis_identical": not replay, "verified_service_groups": proof,
        "import_paths_relative_to_frozen_code": imported,
        "architecture_source_sha256": provenance["architecture_sha256"],
        "configuration_sha256": sha(base / "configuration.json"),
        "program_snapshot_sha256": sha(base / "program_snapshot.json"),
    })
    print(f"{freeze['case']} {predict_us:.9f} us", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    run(args.base.resolve(strict=True), args.output.resolve(strict=True), args.input_sha256, args.replay)
