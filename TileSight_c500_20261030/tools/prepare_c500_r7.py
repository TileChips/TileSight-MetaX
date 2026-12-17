"""Prepare a frozen CTA ordering from a base Program snapshot and its effective configuration.

Usage: python -I -B tools/prepare_c500_r7.py FROZEN_INPUT_DIR NEW_PROGRAM_JSON
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_c500_frozen import restore_configuration
import tilesight as ts


def prepare_case(inputs):
    base = ts.program_from_snapshot(json.loads((inputs / "base_program_snapshot.json").read_bytes()))
    arch, options, context = restore_configuration(json.loads((inputs / "configuration.json").read_bytes()))
    return ts.prepare_r7_program(base, arch, options=options, context=context)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path, help="a new JSON file")
    args = parser.parse_args()
    prepared = ts.program_to_snapshot(prepare_case(args.inputs))
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(prepared, output, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()

