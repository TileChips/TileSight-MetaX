"""Reproduce frozen C500 predictions; formal_current378 is the default."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import datetime
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import uuid
from sharelib import Bundle, sha


def expected_member(package, name):
    if package.get("package_format") == "formal_current_embedded_runtime":
        member = "replay/" + name
        if member not in package["files"]:
            raise ValueError("missing formal frozen output member: " + member)
        return member
    # The early18 freeze includes root outputs AND retained attempt outputs;
    # root is authoritative there. R20 lists only attempt-relative outputs.
    if name in package["frozen_outputs"]:
        return name
    matches = [path for path in package["frozen_outputs"] if Path(path).name == name]
    if len(matches) > 1:
        raise ValueError("ambiguous frozen output member: " + name)
    return matches[0] if matches else name


def preflight():
    versions = {}
    for distribution in ("numpy", "scipy", "ml-dtypes", "Cython", "tileops", "tilelang"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError("missing required distribution metadata: " + distribution + "; see cases/_replay/README.md, do not fabricate dist-info")
    if sys.version_info < (3, 11):
        raise RuntimeError("Python >=3.11 required by historical hash workers; validated Python is 3.12.11")
    return versions


def run_one(bundle, summary, run_dir):
    started = time.monotonic()
    area = run_dir / summary["case"]
    area.mkdir(parents=True, exist_ok=False)
    base = area / "package"
    output = area / "output"
    result = {"case": summary["case"], "scientific_version": summary["version"], "status": "failed"}
    try:
        package = bundle.materialize(summary, base)
        formal = True
        group = "formal"
        worker = "formal_cpu_worker.py"
        command = [sys.executable, str(Path(__file__).resolve().with_name(worker)), "--package", str(base), "--output", str(output),
                   "--entry", package["entry"], "--input-sha256", package["input_freeze_sha256"], "--bundle-root", str(bundle.root)]
        environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
        with (area / "stdout.log").open("w") as stdout, (area / "stderr.log").open("w") as stderr:
            process = subprocess.run(command, stdout=stdout, stderr=stderr, env=environment, cwd=area, timeout=600)
        result["exit_code"] = process.returncode
        if process.returncode != 0:
            raise RuntimeError("frozen worker exit " + str(process.returncode))
        if group == "formal":
            pairs = [(name, output / name) for name in ("program_snapshot.json", "configuration.json", "analysis_result.json", "prediction.json", "perfetto.json")]
        elif group == "calibration":
            pairs = [(name, base / ("replay_" + name)) for name in ("program_snapshot.json", "configuration.json", "analysis_result.json", "prediction.json", "perfetto.json")]
        else:
            attempt = json.loads((output / "attempt_receipt.json").read_text())
            if attempt["status"] != "success":
                raise RuntimeError("frozen worker reported failure: " + str(attempt))
            pairs = [(name, output / name) for name in ("AnalysisResult.json", "Perfetto.json", "prediction.json")]
        checks = {}
        for expected_name, actual_path in pairs:
            member = expected_member(package, expected_name)
            expected = json.loads(bundle.data(package["files"][member]))
            actual = json.loads(actual_path.read_text())
            checks[expected_name] = actual == expected
        if not all(checks.values()):
            raise RuntimeError("full frozen output mismatch: " + str(checks))
        guard = json.loads(((base if group == "calibration" else output) / "portable_cpu_guard.json").read_text())
        if group == "formal":
            official_guard = guard.get("official_guard", {})
            if (official_guard.get("status") != "pass"
                    or official_guard.get("frontend_imports")
                    or official_guard.get("target_runtime_imports")
                    or not guard["all_TS_imports_from_restored_frozen_runtime"]):
                raise RuntimeError("formal CPU/import guard failed")
        elif any(guard["events"].values()) or not guard["all_TS_imports_from_restored_frozen_runtime"]:
            raise RuntimeError("CPU/import guard failed")
        frozen = json.loads((base / "input_freeze.json").read_text())
        if package["entry"] == "conv_cpu_worker.py":
            freeze_root, freeze_files = base / "frozen_candidate/inputs", frozen["frozen_ts_inputs"]
        elif package["entry"] == "reduction_r7_cpu_worker.py":
            freeze_root, freeze_files = base / "frozen_candidate/inputs", frozen
        elif package["entry"] == "norm40_cpu_worker.py":
            freeze_root = base / "frozen_candidate/inputs"
            freeze_files = {**frozen.get("raw", {}), **frozen["inputs"]}
        elif package["entry"] == "pool_cpu_worker.py":
            freeze_root, freeze_files = base / "frozen_candidate", frozen["local"]
        elif package["entry"] == "pool32_cpu_worker.py":
            freeze_root, freeze_files = base / "frozen_candidate", frozen
        elif "r8_constant_sha256" in frozen:
            freeze_root, freeze_files = base / "frozen_candidate", frozen["files"]
        else:
            freeze_root, freeze_files = base, frozen["files"]
        if not all(sha(freeze_root / name) == digest for name, digest in freeze_files.items()):
            raise RuntimeError("frozen inputs changed")
        result.update(status="pass", complete_outputs_equal=checks, frozen_input_members_unchanged=len(freeze_files),
                      input_freeze_sha256=package["input_freeze_sha256"], actual_TS_from_frozen_runtime=True,
                      no_GPU_JIT_measurement=True)
    except Exception as error:
        result["error"] = str(error)
        if (area / "stderr.log").exists():
            result["stderr_tail"] = (area / "stderr.log").read_text()[-4000:]
    result["elapsed_s"] = time.monotonic() - started
    (area / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("formal_current378",), default="formal_current378")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", action="append")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 16:
        parser.error("--jobs must be 1..16")
    bundle = Bundle()
    selected = bundle.select(args.version, args.case)
    work = args.work_dir.resolve()
    if work.is_relative_to(bundle.root) or bundle.root.is_relative_to(work):
        parser.error("--work-dir must be separate from the bundle")
    versions = preflight()
    run_dir = work / (args.version + "_" + datetime.datetime.now().strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    print(json.dumps({"status": "started", "cases": len(selected), "run_dir": str(run_dir), "environment_versions": versions}), flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, bundle, summary, run_dir) for summary in selected]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            if result["status"] != "pass" or len(results) % 20 == 0 or len(results) == len(selected):
                print(json.dumps({"completed": len(results), "planned": len(selected), "passed": sum(row["status"] == "pass" for row in results), "case": result["case"], "status": result["status"], "error": result.get("error")}), flush=True)
    receipt = {"status": "pass" if all(row["status"] == "pass" for row in results) else "failed", "requested_version": args.version,
               "planned": len(selected), "passed": sum(row["status"] == "pass" for row in results), "environment_versions": versions,
               "results": sorted(results, key=lambda row: row["case"]), "target_latency_used_to_fit": False}
    (run_dir / "REPLAY_ACCEPTANCE.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "planned": len(selected), "passed": receipt["passed"], "receipt": str(run_dir / "REPLAY_ACCEPTANCE.json")}), flush=True)
    raise SystemExit(receipt["status"] != "pass")


if __name__ == "__main__":
    main()
