"""Restore exact historical case bytes without requiring the original project."""
from pathlib import Path
import argparse
import json
from sharelib import Bundle, safe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", choices=("formal_current378",), default="formal_current378")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", action="append")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--work-dir", type=Path, required=True)
    args = parser.parse_args()
    bundle = Bundle()
    summaries = bundle.select(args.version, args.case)
    for summary in summaries:
        destination = args.work_dir.resolve() / summary["version"] / summary["case"]
        package = bundle.materialize(summary, destination)
        print(json.dumps({"status": "restored", "case": summary["case"], "package": str(destination), "input_freeze_sha256": package["input_freeze_sha256"]}), flush=True)


if __name__ == "__main__":
    main()
