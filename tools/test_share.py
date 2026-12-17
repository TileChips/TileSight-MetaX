"""Compatibility entry point for the standalone replay tools."""
from pathlib import Path
import runpy
import sys

if __name__ == "__main__":
    replay = Path(__file__).resolve().parents[1] / "cases/_replay"
    sys.path.insert(0, str(replay))
    runpy.run_path(str(replay / Path(__file__).name), run_name="__main__")
