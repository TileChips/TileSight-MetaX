"""Run CPU TS.analyze using a case's program_snapshot.json and configuration.json.

Usage: python -I -B tools/replay_c500_frozen.py FROZEN_INPUT_DIR NEW_OUTPUT_DIR
"""

import argparse
import json
from pathlib import Path
import sys

LIBRARY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LIBRARY))

from tilesight.c500_prediction.backend import load_frozen, run
from tilesight.c500_prediction.backend.replay import restore_configuration
from tilesight.modeling.program import perfetto_trace


def analyze_case(inputs):
    return run(load_frozen(inputs)).analysis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, help="a new directory")
    args = parser.parse_args()
    result = analyze_case(args.inputs)
    prediction = {
        "total_us": result.program.total_s * 1e6,
        "launches": {name: {"kernel_body_us": launch.kernel_body_s * 1e6,
                            "total_us": launch.total_s * 1e6}
                     for name, launch in result.launches.items()},
        "input_digest": result.input_digest,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, value in (("analysis_result", result.to_snapshot()),
                        ("prediction", prediction), ("perfetto", perfetto_trace(result))):
        with (args.output / (name + ".json")).open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
            output.write("\n")
    print(json.dumps(prediction, sort_keys=True))


if __name__ == "__main__":
    main()
