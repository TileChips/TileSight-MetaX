"""Prepare normalized C500 calibration inputs, using case-local independent probe batches.

python -I -B tools/prepare_c500_normalization.py INPUTS OUTPUT [--baseline]
The result can be passed directly to tools/replay_c500_frozen.py.
"""

import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
from math import prod
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_c500_frozen import restore_configuration
import tilesight as ts
from tilesight.modeling.program.device_probe import DeviceProbeRegion, ProbeTerm


def _batches(root, spec):
    """One median per arm per independent batch, all in native integer ns."""
    medians = []
    levels = spec["levels"]
    if len(spec["files"]) != 3 or len({f["file"] for f in spec["files"]}) != 3:
        raise ValueError("expected three distinct raw probe batches")
    for entry in spec["files"]:
        path = (root / entry["file"]).resolve()
        if not path.is_relative_to(root.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError("invalid raw probe path or SHA256")
        arms = {n: [] for n in levels}
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                arm = int(row[spec["column"]])
                if arm not in arms:
                    if spec["column"] == "arm" and levels == [0]:
                        continue
                    raise ValueError("unexpected arm in paired probe")
                if spec["column"] == "arm" and arm == 0 and int(row["repeats"]) != 0:
                    raise ValueError("nonempty control arm")
                span = int(row["end_ns"]) - int(row["start_ns"])
                if span <= 0:
                    raise ValueError("invalid activity interval")
                arms[arm].append(span)
        if any(len(values) != 100 for values in arms.values()):
            raise ValueError("expected 100 target activities for every selected arm")
        medians.append(tuple(median(arms[n]) for n in levels))
    return tuple(medians)


def prepare(inputs, *, baseline=False):
    read = lambda name: json.loads((inputs / name).read_bytes())
    program = ts.program_from_snapshot(read("base_program_snapshot.json"))
    arch, options, context = restore_configuration(read("base_configuration.json"))
    method = read("method.json")
    launch, = program.launches
    if (prod(launch.physical_grid), launch.threads, launch.name) != (
        method["grid_ctas"], method["threads"], method["launch"]
    ):
        raise ValueError("configuration differs from calibration geometry")
    coverage = None if baseline else method.get("coverage")
    if coverage:
        terms = []
        for spec in coverage["terms"]:
            terms.append(ProbeTerm(
                name=spec["name"], method=spec["method"], op_ids=spec["op_ids"],
                levels=spec["levels"], loop_ids=spec.get("loop_ids", ()),
                batch_ns=_batches(inputs, spec), sample_sha256=tuple(f["sha256"] for f in spec["files"]),
            ))
        probe = DeviceProbeRegion(coverage["scope"], method["grid_ctas"], method["threads"], tuple(terms))
        program = replace(program, launches=(replace(launch, device_probe=probe),))
    if not baseline and method.get("empty"):
        if options.kernel_launch_s or options.host_dispatch_s:
            raise ValueError("empty activity would duplicate an existing launch charge")
        empty_ns = median(batch[0] for batch in _batches(inputs, method["empty"]))
        options = replace(options, kernel_launch_s=empty_ns / 1e9)
    cap = method.get("interleave_upper")
    if cap is not None and (not coverage or coverage["scope"] != "full_body"):
        if context.residency(launch.name) is not None:
            raise ValueError("existing residency override conflicts with the R7 preparation")
        options = replace(options, resident_sharing="r7_interleaved")
        context = replace(context, residency_overrides={launch.name: cap})
        program = ts.prepare_r7_program(program, arch, options=options, context=context)
    return ts.program_to_snapshot(program), dict(architecture=vars(arch), options=asdict(options),
        context=asdict(context), options_canonical=options.canonical(), context_canonical=context.canonical())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    program, config = prepare(args.inputs, baseline=args.baseline)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, value in (("program_snapshot.json", program), ("configuration.json", config)):
        with (args.output / name).open("x") as out:
            json.dump(value, out, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            out.write("\n")


if __name__ == "__main__":
    main()

