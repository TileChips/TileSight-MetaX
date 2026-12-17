"""Replay the formal GEMM timeline on the pinned shared TileSight runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import sys


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def evaluate(base, output, pin, replay):
    frozen = base / "input_freeze.json"
    assert sha(frozen.read_bytes()) == pin
    freeze = read(frozen)
    for relative, expected in freeze["files"].items():
        path = base / relative
        assert path.is_file() and sha(path.read_bytes()) == expected, relative

    runtime = (base / "code/ts").resolve()
    helper = runpy.run_path(str(base / "timeline_configuration_reader.py"))
    sys.path.insert(0, str(runtime))
    helper["isolate"](base, output)
    import tilesight
    from tilesight.modeling.program import perfetto_trace

    profile = runpy.run_path(str(runtime / "tools/c500_profile.py"))
    architecture, _ = profile["load_c500"]()
    options, context = helper["configuration"](read(base / "configuration.json"), architecture)
    snapshot = read(base / "program_snapshot.json")
    program = tilesight.program_from_snapshot(snapshot)
    canonical = helper["canonical"]
    assert canonical(tilesight.program_to_snapshot(program)) == canonical(snapshot)
    result = tilesight.analyze(program, architecture, options=options, context=context)
    assert not result.diagnostics.unsupported
    prediction_path = base / "timeline_prediction.original.json"
    prediction = read(prediction_path)
    launch, = program.launches
    assert launch.name == prediction["core_launch"]
    latency_field = freeze["prediction_field"]
    assert latency_field in ("kernel_body_s", "total_s")
    latency = getattr(result.launches[launch.name], latency_field) * 1e6
    assert latency == prediction.get("prediction_us", prediction["kernel_body_us"])

    outputs = {
        "analysis_result.json": canonical(result.to_snapshot()),
        "perfetto.json": canonical(perfetto_trace(result)),
        "prediction.json": prediction_path.read_bytes(),
        "configuration.json": (base / "configuration.json").read_bytes(),
        "program_snapshot.json": (base / "program_snapshot.json").read_bytes(),
    }
    if replay:
        expected = read(base / "output_freeze.json")["files"]
        assert {name: sha(data) for name, data in outputs.items()} == expected

    for name, data in outputs.items():
        (output / name).write_bytes(data)
    imports = sorted(str(Path(module.__file__).resolve().relative_to(runtime))
                     for name, module in sys.modules.items()
                     if (name == "tilesight" or name.startswith("tilesight.")) and getattr(module, "__file__", None))
    assert imports and all("code/ts/" + path in freeze["files"] for path in imports), imports
    (output / "execution_receipt.json").write_text(json.dumps({
        "replay": replay, "input_sha256": pin,
        "prediction_us": latency, "import_paths_relative_to_frozen_code": imports,
        "configuration_sha256": sha(outputs["configuration.json"]),
        "program_snapshot_sha256": sha(outputs["program_snapshot.json"]),
    }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    evaluate(args.base.resolve(), args.output.resolve(), args.input_sha256, args.replay)
