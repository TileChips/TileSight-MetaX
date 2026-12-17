"""CPU worker wrapper: frozen scripts run with no GPU runtime or source writes."""
from pathlib import Path
import argparse
import importlib.abc
import json
import os
import runpy
import sys


parser = argparse.ArgumentParser()
parser.add_argument("--package", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--group", choices=("predict18", "coverage", "r20", "calibration"), required=True)
parser.add_argument("--entry", required=True)
parser.add_argument("--input-sha256", required=True)
parser.add_argument("--bundle-root", type=Path, required=True)
args = parser.parse_args()
base = args.package.resolve()
output = args.output.resolve()
if output.exists():
    raise FileExistsError("fresh output directory required")
entry = base / args.entry
if not entry.resolve().is_relative_to(base) or not entry.is_file():
    raise ValueError("invalid worker entry")
events = {"runtime_import_attempts": [], "outside_output_write_attempts": [], "process_attempts": []}
sys.dont_write_bytecode = True
os.nice(10)


class NoRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "tileops", "tilelang", "tvm", "tvm_ffi"}:
            events["runtime_import_attempts"].append(fullname)
            raise ImportError("CPU replay prohibits target runtime: " + fullname)
        return None


def allowed_write(value):
    if not isinstance(value, (str, bytes, os.PathLike)):
        return
    path = Path(os.fsdecode(value)).resolve()
    allowed = path == output or path.is_relative_to(output)
    if args.group == "calibration":
        allowed = allowed or path == base or path.is_relative_to(base)
    if not allowed:
        events["outside_output_write_attempts"].append(str(path))
        raise PermissionError("write outside new replay output: " + str(path))


def audit(event, values):
    if event == "open" and values:
        mode = values[1] if len(values) > 1 else None
        flags = values[2] if len(values) > 2 else 0
        if isinstance(mode, str) and any(letter in mode for letter in "wax+") or isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND):
            allowed_write(values[0])
    elif event in {"os.mkdir", "os.remove", "os.rmdir", "os.chmod", "os.utime", "os.truncate"} and values:
        allowed_write(values[0])
    elif event in {"os.rename", "os.link", "os.symlink"} and len(values) > 1:
        allowed_write(values[0])
        allowed_write(values[1])
    elif event in {"subprocess.Popen", "os.system", "os.exec", "os.posix_spawn"}:
        events["process_attempts"].append(event)
        raise PermissionError("nested process/compiler prohibited")
    elif event == "ctypes.dlopen" and values and values[0] and "executable.so" in str(values[0]):
        raise PermissionError("archived target executable prohibited")


sys.meta_path.insert(0, NoRuntime())
sys.addaudithook(audit)
if args.group == "calibration":
    sys.argv = [str(entry), "--mode", "replay", "--input-sha256", args.input_sha256]
else:
    sys.argv = [str(entry)] + ([] if args.group == "predict18" else ["predict"])
    sys.argv += ["--output", str(output), "--input-sha256", args.input_sha256]
    for denied in (
        args.bundle_root,
        Path("/data/c500/c500_learning/TileSight_c500_20261030"),
        Path("/data/c500/c500_learning/src/TileSight_75428c41b7a1"),
        Path("/data/c500/c500_learning/TileOPs-Metax_20f4badf6919"),
        Path("/data/c500/c500_learning/run/150TestCASES_C500_20261029"),
        Path("/data/c500/c500_learning/run/150Test_TS_predict_20261030"),
    ):
        sys.argv += ["--deny-root", str(denied)]
try:
    runpy.run_path(str(entry), run_name="__main__")
finally:
    receipt_root = base if args.group == "calibration" else output
    receipt_root.mkdir(parents=True, exist_ok=True)
    imported = {
        name: str(Path(module.__file__).resolve())
        for name, module in sys.modules.items()
        if (name == "tilesight" or name.startswith("tilesight.")) and getattr(module, "__file__", None)
    }
    local = bool(imported) and all(Path(path).is_relative_to(base / "code/TileSight") for path in imported.values())
    receipt = {"events": events, "actual_TS_imports": imported, "all_TS_imports_from_restored_frozen_runtime": local, "target_runtime_imported": False}
    (receipt_root / "portable_cpu_guard.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
