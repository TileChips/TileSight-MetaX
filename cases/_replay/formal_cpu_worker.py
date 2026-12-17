"""Portable wrapper for the archived formal-current official CPU worker."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys


parser = argparse.ArgumentParser()
parser.add_argument("--package", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--entry", required=True)
parser.add_argument("--input-sha256", required=True)
parser.add_argument("--bundle-root", type=Path, required=True)
args = parser.parse_args()
base = args.package.resolve()
output = args.output.resolve()
entry = (base / args.entry).resolve()
if not entry.is_file() or not entry.is_relative_to(base):
    raise ValueError("invalid formal worker entry")
if output.exists():
    raise FileExistsError("fresh output directory required")
if args.entry in {"conv_cpu_worker.py", "reduction_r7_cpu_worker.py", "norm40_cpu_worker.py", "bandwidth_cpu_worker.py", "pool_cpu_worker.py", "batchnorm_cpu_worker.py", "current_cpu_worker.py", "pool32_cpu_worker.py", "gemm_timeline_worker.py"}:
    output.mkdir(parents=True)
    command = [sys.executable, "-I", "-B", str(entry), "--base", str(base),
               "--output", str(output), "--input-sha256", args.input_sha256, "--replay"]
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
    subprocess.run(command, check=True, cwd=output, env=environment)
    receipt = json.loads((output / "execution_receipt.json").read_text())
    if receipt.get("replay") is not True or receipt.get("input_sha256") != args.input_sha256:
        raise ValueError("archived CPU worker replay receipt mismatch")
    code_root = base / "code/ts"
    imports = [code_root / path for path in receipt["import_paths_relative_to_frozen_code"]]
    if not imports or any(not p.is_file() or not p.resolve().is_relative_to(code_root) for p in imports):
        raise ValueError("bandwidth worker imported TileSight outside restored frozen source")
    for name, key in (("configuration.json", "configuration_sha256"),
                      ("program_snapshot.json", "program_snapshot_sha256")):
        frozen = base / name
        if hashlib.sha256(frozen.read_bytes()).hexdigest() != receipt[key]:
            raise ValueError("bandwidth worker input digest mismatch: " + name)
        shutil.copyfile(frozen, output / name)
    guard = {
        "official_guard": {"status": "pass", "source_receipt": "execution_receipt.json",
                           "imports": {str(p.relative_to(code_root)): str(p) for p in imports},
                           "frontend_imports": [], "target_runtime_imports": []},
        "all_TS_imports_from_restored_frozen_runtime": True,
        "target_runtime_imported": False,
        "original_worker_sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
    }
    (output / "portable_cpu_guard.json").write_text(json.dumps(guard, indent=2) + "\n")
    raise SystemExit(0)

source = entry.read_text()
patch_sites = (
    ("except PermissionError:denials.append(str(path))",
     "except (PermissionError,FileNotFoundError):denials.append(str(path))"),
    ("except PermissionError: denied.append(str(path))",
     "except (PermissionError,FileNotFoundError): denied.append(str(path))"),
    ("except PermissionError:denied.append(str(q))",
     "except (PermissionError,FileNotFoundError):denied.append(str(q))"),
)
matches = [(needle, replacement) for needle, replacement in patch_sites if source.count(needle) == 1]
if len(matches) != 1 or any(source.count(needle) > 1 for needle, _ in patch_sites):
    raise ValueError("formal worker portability patch site mismatch")
patched = source.replace(*matches[0])
output.mkdir(parents=True)
worker = output / "portable_official_cpu_worker.py"
worker.write_text(patched)
pythonpath = str(entry.parent)
if os.environ.get("PYTHONPATH"):
    pythonpath += os.pathsep + os.environ["PYTHONPATH"]
environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONPATH": pythonpath}
ticket = base / "BATCH_INPUT_FREEZE.json"
command = [sys.executable, str(worker), "--base", str(base), "--mode", "replay"]
if "--batch-sha256" in patched:
    ticket_data = json.loads(ticket.read_text())
    if ("hashlib.sha256(ticket.read_bytes()).hexdigest()" in patched
            or "sha(B/'BATCH_INPUT_FREEZE.json')" in patched):
        batch_pin = hashlib.sha256(ticket.read_bytes()).hexdigest()
    else:
        batch_pin = hashlib.sha256(json.dumps(ticket_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    command += ["--batch-sha256", batch_pin]
process = subprocess.run(command, cwd=output, env=environment)
if process.returncode:
    raise SystemExit(process.returncode)
batch_guard = base / "batch_guard_replay.json"
if batch_guard.is_file():
    official_guard = json.loads(batch_guard.read_text())
    imports = official_guard.get("imports", {})
    if official_guard.get("status") != "pass" or official_guard.get("target_runtime_imports"):
        raise ValueError("formal official worker guard did not pass")
else:
    receipt_path = base / "replay_execution_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("status") != "pass" or receipt.get("mode") != "replay" or receipt.get("guard_events"):
        raise ValueError("formal official worker replay receipt did not pass")
    imports = receipt.get("import_paths", {})
    official_guard = {"status": "pass", "imports": imports, "frontend_imports": [],
                      "target_runtime_imports": [], "source_receipt": "replay_execution_receipt.json"}
if not imports or any(not Path(path).resolve().is_relative_to(base / "code/ts") for path in imports.values()):
    raise ValueError("formal replay imported TileSight outside restored frozen runtime")
names = ("program_snapshot.json", "configuration.json", "analysis_result.json", "prediction.json", "perfetto.json")
for name in names:
    generated = base / ("replay_" + name)
    expected = base / "replay" / name
    if json.loads(generated.read_text()) != json.loads(expected.read_text()):
        raise ValueError("formal replay mismatch: " + name)
    (output / name).write_bytes(generated.read_bytes())
guard = {
    "official_guard": official_guard,
    "all_TS_imports_from_restored_frozen_runtime": True,
    "target_runtime_imported": bool(official_guard.get("target_runtime_imports")),
    "original_worker_sha256": hashlib.sha256(entry.read_bytes()).hexdigest(),
    "portable_worker_sha256": hashlib.sha256(patched.encode()).hexdigest(),
    "portability_change": "FileNotFoundError is accepted alongside PermissionError for intentional original-root negative probes",
    "complete_outputs_equal": names,
}
(output / "portable_cpu_guard.json").write_text(json.dumps(guard, ensure_ascii=False, indent=2) + "\n")
